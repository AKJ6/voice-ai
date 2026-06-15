# Group word-level transcription segments into phrase/sentence-level segments.
#
# Cartesia, Deepgram and Whisper all return one entry per *word*. That's noisy
# to consume — what you usually want is a timestamp per spoken phrase. So we
# merge consecutive words into a single segment and only start a new one when
# there's a real pause (silence gap) between them: words spoken back-to-back
# share one start/end; a gap longer than PHRASE_GAP_S splits the phrase.

# Inter-word silence (seconds) above which a new phrase begins. Natural pauses
# between sentences are typically ~0.5-1.0 s, while words inside a phrase run
# almost gaplessly. Raise it to merge more aggressively, lower it to split more.
PHRASE_GAP_S = 0.7


def group_into_phrases(words: list[dict], max_gap: float = PHRASE_GAP_S) -> list[dict]:
    """Merge per-word segments into phrases, splitting on pauses > ``max_gap``.

    Each input word is ``{"start", "end", "text"}`` (start/end may be ``None``).
    Returns the same shape, one entry per phrase, with ``text`` the words joined
    by spaces, ``start`` the first word's start and ``end`` the last word's end.
    """
    phrases: list[dict] = []
    current: dict | None = None

    for word in words:
        text = (word.get("text") or "").strip()
        if not text:
            continue
        start, end = word.get("start"), word.get("end")

        # Start a new phrase on the first word, or when the silence since the
        # current phrase's last word exceeds the threshold.
        gap = None
        if current is not None and start is not None and current["end"] is not None:
            gap = start - current["end"]

        if current is None or (gap is not None and gap > max_gap):
            if current is not None:
                phrases.append(current)
            current = {"start": start, "end": end, "text": text}
        else:
            current["text"] = f"{current['text']} {text}"
            if end is not None:
                current["end"] = end
            if current["start"] is None:
                current["start"] = start

    if current is not None:
        phrases.append(current)
    return phrases
