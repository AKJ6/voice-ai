"""Resolve a clip's real-world start time so relative event timestamps can be
mapped onto a wall clock.

The ``/events`` timeline reports each event's offset **in seconds from the start
of the clip** (``start``/``end``). To correlate those with databases, scoreboards,
sensor streams or other cameras, we also need *when the clip itself began* on a
real clock. That anchor — ``clip_start_time`` — is resolved here, then every
event's absolute time is simply ``clip_start_time + event.start``.

The anchor is sourced in priority order (see :func:`resolve_clip_start`):

  1. ``recording_metadata``    — when the content was *recorded* (e.g. a camera's
                                 QuickTime ``com.apple.quicktime.creationdate``).
  2. ``creation_metadata``     — the container's ``creation_time`` (when the file
                                 was written/muxed).
  3. ``upload_time_estimate``  — neither tag present: estimate the clip start as
                                 ``request_received_time - media_duration``.

Metadata is read with ``ffprobe`` (already a project dependency via ffmpeg), so
this works for both audio and video uploads without adding a Python package.
"""

import json
import os
import re
import subprocess
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv

load_dotenv()  # so DEFAULT_TIMEZONE is read when this module is used standalone

# Tags that denote when the content was *recorded* (priority 1). Matched
# case-insensitively against both format-level and stream-level tags.
_RECORDING_TAGS = (
    "com.apple.quicktime.creationdate",
    "datetimeoriginal",
    "date_recorded",
    "recorded_date",
    "recording_date",
)

# Tag that denotes when the *file* was created/muxed (priority 2).
_CREATION_TAGS = ("creation_time",)

# Source labels, surfaced to the client as ``timestamp_source``.
SOURCE_RECORDING = "recording_metadata"
SOURCE_CREATION = "creation_metadata"
SOURCE_UPLOAD_ESTIMATE = "upload_time_estimate"
# Live-stream anchor was not supplied by the client, so it's the moment the
# stream connected (in the configured timezone) — the streaming counterpart of
# SOURCE_UPLOAD_ESTIMATE.
SOURCE_STREAM_ESTIMATE = "stream_start_estimate"

# Matches a trailing numeric UTC offset without a colon (e.g. ``+0000``) so it
# can be normalised to ``+00:00`` for parsing.
_OFFSET_NO_COLON = re.compile(r"([+-]\d{2})(\d{2})$")

# A whole value that is *only* a fixed offset, e.g. ``+05:30`` / ``-0800`` / ``Z``.
_FIXED_OFFSET = re.compile(r"^([+-])(\d{2}):?(\d{2})$")


def default_timezone() -> timezone | ZoneInfo:
    """The timezone to assume when a timestamp carries no offset of its own.

    Read from ``DEFAULT_TIMEZONE`` in ``.env`` (default ``UTC``). Accepts either
    an IANA name (``America/New_York``, ``Asia/Kolkata``) or a fixed UTC offset
    (``+05:30``, ``-0800``, ``Z``). Falls back to UTC if unset or unrecognised.

    This governs both how *naive* values are interpreted — metadata tags written
    without an offset, and the upload-time ``now()`` capture — and the zone the
    emitted ``absolute_*`` times are rendered in (see :func:`to_iso`).
    """
    name = (os.environ.get("DEFAULT_TIMEZONE") or "UTC").strip()
    if not name or name.upper() in ("UTC", "Z"):
        return timezone.utc
    m = _FIXED_OFFSET.match(name)
    if m:
        sign = 1 if m.group(1) == "+" else -1
        return timezone(sign * timedelta(hours=int(m.group(2)), minutes=int(m.group(3))))
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        return timezone.utc


def _ffprobe(path: str) -> dict:
    """Return ffprobe's JSON for ``path`` (format + streams), or ``{}`` on failure."""
    try:
        out = subprocess.run(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                path,
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if out.returncode != 0 or not out.stdout:
            return {}
        return json.loads(out.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        # ffprobe missing, unreadable file, malformed JSON — degrade gracefully.
        return {}


def _collect_tags(probe: dict) -> dict:
    """Merge format-level and stream-level tags into one lower-cased-key dict.

    Format tags take precedence over stream tags; the original (cased) values
    are preserved — only the keys are lower-cased for case-insensitive lookup.
    """
    tags: dict[str, str] = {}
    for stream in probe.get("streams", []) or []:
        for k, v in (stream.get("tags") or {}).items():
            tags.setdefault(k.lower(), v)
    for k, v in (probe.get("format", {}).get("tags") or {}).items():
        tags[k.lower()] = v  # format tags win over stream tags
    return tags


def _parse_dt(value: str | None) -> datetime | None:
    """Parse a media-metadata datetime into a timezone-aware UTC ``datetime``.

    Handles the common shapes ffprobe emits — ``2026-06-19T14:00:00.000000Z``,
    ``2026-06-19T14:00:00+0000``, ``2026-06-19 14:00:00``. A value with an
    explicit offset is honoured; a *naive* value (no offset) is interpreted in
    the configured :func:`default_timezone` (``DEFAULT_TIMEZONE`` in ``.env``,
    UTC by default). Returns ``None`` if the value is empty or unparseable.
    """
    if not value:
        return None
    v = value.strip()
    if not v:
        return None
    # Normalise "+0000" -> "+00:00" so fromisoformat accepts the offset.
    v = _OFFSET_NO_COLON.sub(r"\1:\2", v)
    # Some BWF/EXIF tags use a space (or nothing) between date and time.
    candidates = [v, v.replace(" ", "T", 1)]
    for cand in candidates:
        try:
            dt = datetime.fromisoformat(cand)
        except ValueError:
            continue
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=default_timezone())
        return dt.astimezone(timezone.utc)
    return None


def _media_duration(probe: dict) -> float | None:
    """Best-effort clip duration in seconds from ffprobe output."""
    dur = probe.get("format", {}).get("duration")
    if dur is None:
        for stream in probe.get("streams", []) or []:
            if stream.get("duration") is not None:
                dur = stream["duration"]
                break
    try:
        return float(dur) if dur is not None else None
    except (TypeError, ValueError):
        return None


def resolve_clip_start(
    path: str,
    request_received_time: datetime,
    duration: float | None = None,
) -> tuple[datetime, str]:
    """Resolve the clip's real-world start time and the source it came from.

    Priority: recording metadata -> file creation metadata -> upload-time
    estimate (``request_received_time - media_duration``). Always returns a
    timezone-aware UTC ``datetime`` plus one of the ``SOURCE_*`` labels, so the
    caller can anchor every relative event timestamp to a real clock.

    ``duration`` may be supplied if the caller already knows it; otherwise it is
    read from ffprobe for the upload-time estimate.
    """
    probe = _ffprobe(path)
    tags = _collect_tags(probe)

    for key in _RECORDING_TAGS:
        dt = _parse_dt(tags.get(key))
        if dt is not None:
            return dt, SOURCE_RECORDING

    for key in _CREATION_TAGS:
        dt = _parse_dt(tags.get(key))
        if dt is not None:
            return dt, SOURCE_CREATION

    # Fallback: the upload just arrived, so the clip started roughly its own
    # duration ago. Without a known duration the best estimate is the receive
    # time itself (offset 0).
    if duration is None:
        duration = _media_duration(probe)
    start = request_received_time
    if duration is not None:
        start = request_received_time - timedelta(seconds=duration)
    return start.astimezone(timezone.utc), SOURCE_UPLOAD_ESTIMATE


def resolve_stream_start(
    started_at: "str | datetime | None",
    request_received_time: datetime,
) -> tuple[datetime, str]:
    """Resolve a *live stream's* real-world start time and its source.

    The streaming counterpart of :func:`resolve_clip_start`. A live WebSocket has
    no media file to ``ffprobe``, so the "recording metadata" is whatever start
    timestamp the client chooses to send (analogous to a camera's recorded-at
    tag): if present and parseable it wins (``SOURCE_RECORDING``). Otherwise the
    stream is anchored to when it connected — ``request_received_time``, captured
    in the configured :func:`default_timezone` — and reported as
    ``SOURCE_STREAM_ESTIMATE``.

    Either way every per-event ``absolute_*`` time is rendered in
    ``DEFAULT_TIMEZONE`` by :func:`annotate_absolute`/:func:`to_iso`, exactly as
    ``/events`` does — so live and batch timestamps are identical in shape and
    zone. ``started_at`` accepts an ISO 8601 string (offset honoured; naive values
    interpreted in ``DEFAULT_TIMEZONE``) or a ``datetime``.
    """
    if started_at is not None:
        dt = started_at if isinstance(started_at, datetime) else _parse_dt(started_at)
        if dt is not None:
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=default_timezone())
            return dt.astimezone(timezone.utc), SOURCE_RECORDING
    return request_received_time.astimezone(timezone.utc), SOURCE_STREAM_ESTIMATE


def to_iso(dt: datetime) -> str:
    """Format a datetime as ISO 8601 with millisecond precision in the configured
    timezone (``DEFAULT_TIMEZONE``).

    The instant is converted into :func:`default_timezone` and rendered with an
    explicit offset, e.g. ``2026-06-19T15:27:49.888+05:30`` for ``Asia/Kolkata``.
    A zero offset (UTC) is written as ``Z`` — ``2026-06-19T09:57:49.888Z``. Either
    way the value is unambiguous and round-trips through any ISO 8601 parser.
    """
    dt = dt.astimezone(default_timezone())
    base = dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}"
    offset = dt.utcoffset()
    if offset is None or offset == timedelta(0):
        return base + "Z"
    total = int(offset.total_seconds())
    sign = "+" if total >= 0 else "-"
    total = abs(total)
    return f"{base}{sign}{total // 3600:02d}:{total % 3600 // 60:02d}"


def annotate_absolute(
    events: list[dict], clip_start: datetime, source: str
) -> list[dict]:
    """Add ``absolute_start``/``absolute_end``/``timestamp_source`` to each event.

    Absolute times are ISO 8601 in the configured timezone (see :func:`to_iso`).
    The existing relative ``start``/``end`` (seconds from clip start) are left
    untouched — absolute times are *added alongside* them, so clients that only
    read relative timestamps keep working. An event with no relative time gets a
    ``None`` absolute time (it still reports the source).
    """
    for ev in events:
        rel_start, rel_end = ev.get("start"), ev.get("end")
        ev["absolute_start"] = (
            to_iso(clip_start + timedelta(seconds=rel_start))
            if rel_start is not None
            else None
        )
        ev["absolute_end"] = (
            to_iso(clip_start + timedelta(seconds=rel_end))
            if rel_end is not None
            else None
        )
        ev["timestamp_source"] = source
    return events
