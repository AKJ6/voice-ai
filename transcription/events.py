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


def _command_events(segments: list[dict], path: str = _PATTERNS_PATH) -> list[dict]:
    """Match each transcript segment's text against the regex sets.

    Each segment is ``{start, end, text}``. For every pattern set whose regex
    hits the segment text, emit one event carrying that segment's timestamp.
    """
    sets = load_patterns(path)
    events = []
    for seg in segments or []:
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        for spec in sets.values():
            if any(rx.search(text) for rx in spec["regexes"]):
                events.append(
                    {
                        "event": spec["event"],
                        "start": seg.get("start"),
                        "end": seg.get("end"),
                    }
                )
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
    segments: list[dict], whistle: dict | None, path: str = _PATTERNS_PATH
) -> list[dict]:
    """Merge command matches and whistle blows into one time-sorted timeline.

    Events with no start time (shouldn't normally happen) sort to the end.
    """
    events = _command_events(segments, path) + _whistle_events(whistle)
    events.sort(key=lambda e: (e.get("start") is None, e.get("start") or 0.0))
    return events
