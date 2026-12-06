"""Text canonicalization: filler stripping, digit-context ASR homophones, and normalization."""

from __future__ import annotations

import re
from dataclasses import dataclass

_MULTI_SPACE_RE = re.compile(r"\s+")
_UNICODE_DASH_RE = re.compile(r"[\u2010-\u2015\u2212]+")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\ufeff]")
_SENTENCE_PUNCT_RE = re.compile(r"[.!?;:/]+")
_DANGLING_PUNCT_SPACE_RE = re.compile(r"\s+([,.;:!?])")
_LEADING_PUNCT_RE = re.compile(r"(?:^[,;\s]+|[,;\s]+(?=[,;]))")

# Standalone conversational fillers (do not strip meaningful "like" in "would you like")
_FILLER_PHRASES_RE = re.compile(
    r"\b(?:uh+|um+|erm+|hmm+|ah+|er+|you\s+know|i\s+mean)\b",
    re.IGNORECASE,
)
_COMMA_LIKE_FILLER_RE = re.compile(r",\s*like\s*,", re.IGNORECASE)

_HOMOPHONE_MAP: dict[str, str] = {
    "oh": "0",
    "won": "1",
    "to": "2",
    "too": "2",
    "for": "4",
    "ate": "8",
}
_DIGIT_WORD_OR_NUM = {
    "zero", "oh", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "double", "triple",
}

_TOKEN_SPLIT_RE = re.compile(r"(\d+(?:\.\d+)?|[A-Za-z']+|[.,!?;:\-/]+|\s+|[^\s\da-zA-Z'.,!?;:\-/]+)")


def _is_digit_neighbor(tok: str) -> bool:
    low = tok.lower()
    return tok.isdigit() or low in _DIGIT_WORD_OR_NUM


def _map_digit_homophones(text: str) -> str:
    """Replace ASR homophones (oh/won/to/too/for/ate) only inside digit contexts."""
    parts = _TOKEN_SPLIT_RE.findall(text)
    if not parts:
        return text

    # Indices of non-whitespace tokens (keep punctuation so sentence punct breaks spans, commas don't)
    word_indices = [idx for idx, p in enumerate(parts) if p.strip() and not _SENTENCE_PUNCT_RE.fullmatch(p)]

    # Group into contiguous spans of (digit | homophone | ',' | '-')
    n = len(word_indices)
    i = 0
    while i < n:
        p_idx = word_indices[i]
        tok = parts[p_idx]
        low = tok.lower()
        if not (_is_digit_neighbor(tok) or low in _HOMOPHONE_MAP):
            i += 1
            continue

        span_positions: list[int] = []
        j = i
        while j < n:
            t = parts[word_indices[j]]
            t_low = t.lower()
            if t in (",", "-"):
                if j + 1 < n:
                    nxt = parts[word_indices[j + 1]]
                    if _is_digit_neighbor(nxt) or nxt.lower() in _HOMOPHONE_MAP:
                        j += 1
                        continue
                break
            if _is_digit_neighbor(t) or t_low in _HOMOPHONE_MAP:
                span_positions.append(word_indices[j])
                j += 1
                continue
            break

        # Trim trailing/leading ambiguous homophones (to/too/for) only when not backed by >=2 genuine digits
        genuine_pre = sum(1 for idx_p in span_positions if _is_digit_neighbor(parts[idx_p]))
        if genuine_pre < 2:
            while span_positions and parts[span_positions[-1]].lower() in ("to", "too", "for"):
                span_positions.pop()
            while span_positions and parts[span_positions[0]].lower() in ("to", "too", "for"):
                span_positions.pop(0)
        else:
            while span_positions and parts[span_positions[-1]].lower() in ("to", "too", "for"):
                span_positions.pop()

        genuine_digits = sum(1 for idx_p in span_positions if _is_digit_neighbor(parts[idx_p]))
        strong_homophones = sum(1 for idx_p in span_positions if parts[idx_p].lower() in ("oh", "won", "ate"))
        if len(span_positions) >= 2 and (genuine_digits >= 1 or strong_homophones >= 2):
            for idx_p in span_positions:
                w_low = parts[idx_p].lower()
                if w_low in _HOMOPHONE_MAP:
                    parts[idx_p] = _HOMOPHONE_MAP[w_low]

        i = max(i + 1, j)

    return "".join(parts)


@dataclass(frozen=True, slots=True)
class CanonicalText:
    """Original and canonicalized text representations for a single turn."""

    raw: str
    canonical: str


_HAS_HOMOPHONE_RE = re.compile(r"\b(?:oh|won|to|too|for|ate)\b", re.IGNORECASE)
_HAS_FILLER_RE = re.compile(r"\b(?:uh+|um+|erm+|hmm+|ah+|er+|you\s+know|i\s+mean|like)\b", re.IGNORECASE)


def canonicalize_text(text: str) -> CanonicalText:
    """Canonicalize utterance text while preserving decimals, %, currency, and sentence marks."""
    if not text:
        return CanonicalText(raw="", canonical="")

    cleaned = _ZERO_WIDTH_RE.sub("", text)
    cleaned = _UNICODE_DASH_RE.sub("-", cleaned)
    cleaned = cleaned.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    cleaned = cleaned.lower()
    if _HAS_FILLER_RE.search(cleaned):
        cleaned = _COMMA_LIKE_FILLER_RE.sub(",", cleaned)
        cleaned = _FILLER_PHRASES_RE.sub(" ", cleaned)
    if _HAS_HOMOPHONE_RE.search(cleaned):
        cleaned = _map_digit_homophones(cleaned)
    # Clean dangling punctuation spaces produced by filler removal
    cleaned = _DANGLING_PUNCT_SPACE_RE.sub(r"\1", cleaned)
    cleaned = _LEADING_PUNCT_RE.sub("", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return CanonicalText(raw=text, canonical=cleaned)
