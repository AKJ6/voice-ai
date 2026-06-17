import json
import os
import re

# Map a transcript (+ whistle blows) onto a chronological list of recognized
# events. Spoken commands are matched against the regex sets in regx.json
# (e.g. "stop the game" -> stop_game); whistle blows come from the detector.
# Every event carries the timestamp of *when* it occurred, and the final list is
# sorted by time so it reads in the order things happened in the audio:
#
#     "stop the game"  [whistle]  "start the game"
#         -> Stop game {t0}, Whistle detected {t1}, Start game {t2}
#
# It is fully config-driven: add a new "<name>_patterns" set to regx.json and a
# new "<name>" event type appears automatically, no code change here.

# regx.json lives at the project root, one level above this package.
_PATTERNS_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "regx.json"
)
_SUFFIX = "_patterns"

# Splits a segment into whitespace-delimited words, keeping each word's char
# span so a regex match can be mapped back onto word indices (see
# _interpolate_timestamps).
_WORD = re.compile(r"\S+")

# Compiled patterns are cached per path so regx.json is read+compiled once.
_cache: dict[str, dict] = {}


def _event_name(set_name: str) -> str:
    """`start_game_patterns` -> `start_game` (the event id)."""
    return set_name[: -len(_SUFFIX)] if set_name.endswith(_SUFFIX) else set_name


def load_patterns(path: str = _PATTERNS_PATH) -> dict:
    """Load and compile every regex set from regx.json (cached, case-insensitive).

    Returns ``{set_name: {"event", "regexes"}}``.
    """
    if path in _cache:
        return _cache[path]
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    compiled = {}
    for set_name, patterns in raw.items():
        compiled[set_name] = {
            "event": _event_name(set_name),
            "regexes": [re.compile(p, re.IGNORECASE) for p in patterns],
        }
    _cache[path] = compiled
    return compiled


def _interpolate_timestamps(seg: dict, match_span: tuple[int, int]):
    """*Estimate* a command's timestamp inside a coarse segment by char position.

    Whisper gives one ``start``/``end`` for the whole segment, not per word, so a
    segment like "... stop the game start the game" tags *both* commands with the
    full span. We approximate a constant speaking rate **per character** — longer
    words take proportionally longer to pronounce than short ones — and spread
    the segment's duration over the words' character counts (spaces excluded)::

        seconds_per_char = duration / total_characters
        command_start = seg_start + chars_before_command     * seconds_per_char
        command_end   = seg_start + chars_until_command_end  * seconds_per_char

    The returned timestamps are ESTIMATES, not measured word timings. This is a
    fallback for when word-level timestamps are unavailable (whisper-tiny
    hallucinates if asked for them); transcribers that return real word timings
    (Cartesia, Deepgram) feed tight per-phrase segments and skip this. The whole
    estimate is isolated in this one function — swap it for real word timestamps
    (e.g. Faster-Whisper ``word_timestamps=True``) without touching callers.

    Falls back to the segment's own span if timing or words are missing.
    """
    seg_start, seg_end = seg.get("start"), seg.get("end")
    spans = [m.span() for m in _WORD.finditer(seg.get("text") or "")]
    total = len(spans)
    # Per-word character counts (span length excludes the surrounding spaces).
    lengths = [end - start for start, end in spans]
    total_chars = sum(lengths)
    if seg_start is None or seg_end is None or total_chars == 0:
        return seg_start, seg_end

    m_start, m_end = match_span
    # First word the match reaches into, and the last word it still covers.
    start_idx = next((i for i, (_, we) in enumerate(spans) if we > m_start), 0)
    end_idx = next(
        (i for i in range(total - 1, -1, -1) if spans[i][0] < m_end), total - 1
    )

    # Cumulative characters before the command and through its last word.
    chars_before = sum(lengths[:start_idx])
    chars_until_end = sum(lengths[: end_idx + 1])

    seconds_per_char = (seg_end - seg_start) / total_chars
    cmd_start = seg_start + chars_before * seconds_per_char
    cmd_end = seg_start + chars_until_end * seconds_per_char
    return round(cmd_start, 3), round(cmd_end, 3)


def _command_events(
    segments: list[dict], path: str = _PATTERNS_PATH, interpolate: bool = False
) -> list[dict]:
    """Match each transcript segment's text against the regex sets.

    Each segment is ``{start, end, text}``. For every pattern set whose regex
    hits the segment text, emit one event. By default the event carries the whole
    segment's span; with ``interpolate=True`` (used for Whisper, whose segments
    are coarse 30 s windows) the command's span is estimated from the matched
    words' position within the segment — see :func:`_interpolate_timestamps`.
    """
    sets = load_patterns(path)
    events = []
    for seg in segments or []:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        for spec in sets.values():
            # First matching regex (patterns are ordered specific-first, so this
            # yields the tightest match span to interpolate against).
            match = next(
                (m for m in (rx.search(text) for rx in spec["regexes"]) if m), None
            )
            if match is None:
                continue
            if interpolate:
                start, end = _interpolate_timestamps(seg, match.span())
            else:
                start, end = seg.get("start"), seg.get("end")
            events.append({"event": spec["event"], "start": start, "end": end})
    return events


def _whistle_events(whistle: dict | None) -> list[dict]:
    """Turn the whistle detector's blows into timeline events."""
    events = []
    for ev in (whistle or {}).get("events", []):
        events.append(
            {
                "event": "whistle",
                "start": ev.get("start"),
                "end": ev.get("end"),
            }
        )
    return events


def build_timeline(
    segments: list[dict],
    whistle: dict | None,
    path: str = _PATTERNS_PATH,
    interpolate: bool = False,
) -> list[dict]:
    """Merge command matches and whistle blows into one time-sorted timeline.

    ``interpolate=True`` estimates each command's timestamp from its word
    position within the segment instead of using the whole segment span — used
    for Whisper, whose segments are coarse 30 s windows (see
    :func:`_command_events`).

    Events with no start time (shouldn't normally happen) sort to the end.
    """
    events = _command_events(segments, path, interpolate) + _whistle_events(whistle)
    events.sort(key=lambda e: (e.get("start") is None, e.get("start") or 0.0))
    return events
