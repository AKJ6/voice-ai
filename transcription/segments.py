# Group word-level transcription segments into phrase/sentence-level segments.
#
# Cartesia, Deepgram and Whisper all return one entry per *word*. That's noisy
# to consume — what you usually want is a timestamp per spoken phrase. So we
# merge consecutive words into a single segment and start a new one on either of
# two boundaries:
#
#   1. a real pause — silence between two words longer than PHRASE_GAP_S, and
#   2. a sentence end — a word ending in '.', '!' or '?'.
#
# The pause rule alone isn't enough: some backends (notably Cartesia's
# ink-whisper) emit *gapless* word timestamps — each word's start equals the
# previous word's end — so the pause split never fires and the whole utterance
# collapses into one segment. Splitting on sentence-ending punctuation (which
# these backends do return, e.g. "game.") restores per-sentence segments.

import re

# Inter-word silence (seconds) above which a new phrase begins. Natural pauses
# between sentences are typically ~0.5-1.0 s, while words inside a phrase run
# almost gaplessly. Raise it to merge more aggressively, lower it to split more.
PHRASE_GAP_S = 0.7

# A word that ends a sentence: terminal '.', '!' or '?', allowing trailing
# quotes/brackets (e.g. game." or done!). Abbreviations like "Mr." will also
# match — acceptable here, where over-splitting is harmless.
_SENTENCE_END = re.compile(r"[.!?]['\")\]]*$")


def group_into_phrases(words: list[dict], max_gap: float = PHRASE_GAP_S) -> list[dict]:
    """Merge per-word segments into phrases.

    A new phrase begins on a pause longer than ``max_gap`` **or** right after a
    word that ends a sentence (``. ! ?``) — the latter handles backends whose
    word timestamps are gapless, where the pause rule alone would yield a single
    segment for the whole utterance.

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

        # A sentence-ending word closes the phrase so the next word starts a new
        # one — the boundary the pause rule misses on gapless-timestamp backends.
        if _SENTENCE_END.search(text):
            phrases.append(current)
            current = None

    if current is not None:
        phrases.append(current)
    return phrases
