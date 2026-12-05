"""Spoken number, digit-run, and unit-aware quantity normalizers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

_DIGIT_WORDS: dict[str, str] = {
    "zero": "0",
    "oh": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}

_MULTIPLIER_WORDS: dict[str, int] = {
    "double": 2,
    "triple": 3,
}

_UNITS: dict[str, int] = {
    "zero": 0,
    "oh": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_SCALES: dict[str, int] = {
    "hundred": 100,
    "thousand": 1_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "million": 1_000_000,
    "millions": 1_000_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
    "billion": 1_000_000_000,
    "billions": 1_000_000_000,
}

_CURRENCY_PREFIX_TOKENS = {"rs", "inr", "usd", "aud", "eur", "gbp", "$", "₹"}
_CURRENCY_SUFFIX_TOKENS = {"rupees", "rupee", "dollars", "dollar", "inr", "usd", "rs"}

_DIGIT_TOKEN_RE = re.compile(r"\d+|[A-Za-z]+|[%$₹.,\-/]")
_NUM_TOKEN_RE = re.compile(r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?|[A-Za-z]+|[%$₹.,\-/]")
_DIGIT_BRIDGE_FILLERS = {"uh", "um", "erm", "hmm", "ah", "er", "then", "next"}
_HAS_DIGIT_RUN_CUE_RE = re.compile(
    r"\d|\b(?:zero|one|two|three|four|five|six|seven|eight|nine)\b",
    re.IGNORECASE,
)
_HAS_NUM_CUE_RE = re.compile(
    r"\d|\b(?:zero|oh|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|"
    r"forty|fifty|sixty|seventy|eighty|ninety|half)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class DigitRun:
    """Contiguous sequence of collapsed spoken and numeric digits."""

    digits: str
    start_char: int
    end_char: int
    raw: str


@dataclass(frozen=True, slots=True)
class ParsedQuantity:
    """Normalized numeric quantity with unit and billing/rate period."""

    raw: str
    value: float
    kind: Literal["rate", "amount"]
    unit: Literal["percent", "bps", "currency", "number"]
    rate_pct: float | None
    annualized_pct: float | None
    period: Literal["annual", "monthly", "unspecified"]
    start_char: int
    end_char: int


def extract_digit_runs(text: str) -> list[DigitRun]:
    """Collapse spoken digits ('double four'), grouped digits, and mixed forms into digit runs."""
    if not text or not _HAS_DIGIT_RUN_CUE_RE.search(text):
        return []

    tokens = [(m.group(0), m.start(), m.end()) for m in _DIGIT_TOKEN_RE.finditer(text)]
    runs: list[DigitRun] = []

    i = 0
    n = len(tokens)
    while i < n:
        tok, start_c, end_c = tokens[i]
        low = tok.lower()

        # Quick skip if token cannot start a digit run
        if not (tok.isdigit() or low in _DIGIT_WORDS or low in _MULTIPLIER_WORDS):
            i += 1
            continue

        digits_parts: list[str] = []
        run_start = start_c
        run_end = end_c
        j = i
        has_non_oh_digit = False

        while j < n:
            t, s_c, e_c = tokens[j]
            t_low = t.lower()

            # Allow hyphens, commas, periods (when followed by whitespace/filler), or fillers inside digit runs
            if t in ("-", ",", ".") or t_low in _DIGIT_BRIDGE_FILLERS:
                if t == "." and j > 0 and j + 1 < n and tokens[j - 1][2] == s_c and tokens[j + 1][1] == e_c:
                    # Decimal like "12.5" -> do not collapse into digit run "125"
                    break
                k = j + 1
                while k < n and (tokens[k][0] in ("-", ",", ".") or tokens[k][0].lower() in _DIGIT_BRIDGE_FILLERS):
                    k += 1
                if k < n:
                    nxt, _, _ = tokens[k]
                    nxt_low = nxt.lower()
                    if nxt.isdigit() or nxt_low in _DIGIT_WORDS or nxt_low in _MULTIPLIER_WORDS:
                        j = k
                        continue
                break

            if t.isdigit():
                digits_parts.append(t)
                run_end = e_c
                has_non_oh_digit = True
                j += 1
                continue

            if t_low in _MULTIPLIER_WORDS and j + 1 < n:
                mult = _MULTIPLIER_WORDS[t_low]
                nxt, _, nxt_e = tokens[j + 1]
                nxt_low = nxt.lower()
                if nxt_low in _DIGIT_WORDS:
                    digits_parts.append(_DIGIT_WORDS[nxt_low] * mult)
                    run_end = nxt_e
                    has_non_oh_digit = True
                    j += 2
                    continue
                if nxt.isdigit() and len(nxt) == 1:
                    digits_parts.append(nxt * mult)
                    run_end = nxt_e
                    has_non_oh_digit = True
                    j += 2
                    continue
                break

            if t_low in _DIGIT_WORDS:
                # Avoid treating standalone "oh" in natural prose ("oh hi") as a digit run
                if t_low == "oh" and not digits_parts:
                    has_next_digit = False
                    if j + 1 < n:
                        nxt, _, _ = tokens[j + 1]
                        nxt_low = nxt.lower()
                        has_next_digit = nxt.isdigit() or nxt_low in _DIGIT_WORDS or nxt_low in _MULTIPLIER_WORDS
                    if not has_next_digit:
                        break
                digits_parts.append(_DIGIT_WORDS[t_low])
                run_end = e_c
                if t_low != "oh":
                    has_non_oh_digit = True
                j += 1
                continue

            break

        if digits_parts and has_non_oh_digit:
            joined = "".join(digits_parts)
            runs.append(
                DigitRun(
                    digits=joined,
                    start_char=run_start,
                    end_char=run_end,
                    raw=text[run_start:run_end],
                )
            )
            i = j
        else:
            i += 1

    return runs


def _parse_number_span(tokens: list[tuple[str, int, int]], start_idx: int) -> tuple[float, int] | None:
    """Parse a numeric expression (words, decimals, fractions, Indian/Western scales) from start_idx."""
    n = len(tokens)
    i = start_idx

    # Handle "half a <scale/unit>" e.g. "half a percent", "half a lakh"
    if i < n and tokens[i][0].lower() == "half":
        if i + 1 < n and tokens[i + 1][0].lower() == "a":
            i += 2
        else:
            i += 1
        val = 0.5
        if i < n and tokens[i][0].lower() in _SCALES:
            val *= _SCALES[tokens[i][0].lower()]
            i += 1
        return val, i

    total = 0.0
    current = 0.0
    consumed = False
    saw_numeric_base = False
    saw_tens = False
    prev_single_digit = False

    while i < n:
        tok = tokens[i][0]
        low = tok.lower()

        if tok == "-" and consumed:
            # Hyphenated number like "twenty-five"
            if i + 1 < n and (tokens[i + 1][0].lower() in _UNITS or tokens[i + 1][0].lower() in _TENS):
                i += 1
                continue
            break

        # Numeric literal (int, comma-grouped, or decimal)
        if re.fullmatch(r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?", tok):
            if saw_numeric_base and current == 0.0:
                break
            current += float(tok.replace(",", ""))
            consumed = True
            saw_numeric_base = True
            prev_single_digit = False
            i += 1
            continue

        if low in _UNITS:
            val = _UNITS[low]
            if val < 10 and prev_single_digit and not saw_tens:
                # Two or more adjacent single-digit words without scale/tens: digit sequence ("two five" -> 25)
                current = current * 10.0 + val
            else:
                current += val
            consumed = True
            saw_numeric_base = True
            prev_single_digit = val < 10 and not saw_tens
            i += 1
            continue

        if low in _TENS:
            current += _TENS[low]
            consumed = True
            saw_numeric_base = True
            saw_tens = True
            prev_single_digit = False
            i += 1
            continue

        if low in _SCALES:
            if not consumed:
                break
            scale = _SCALES[low]
            if scale == 100:
                current = (current if current != 0.0 else 1.0) * 100.0
            else:
                total += (current if current != 0.0 else 1.0) * scale
                current = 0.0
            saw_tens = False
            prev_single_digit = False
            i += 1
            continue

        # Decimal spoken as "point <digits>"
        if low == "point" and consumed and i + 1 < n:
            frac_digits: list[str] = []
            k = i + 1
            while k < n:
                ftok = tokens[k][0].lower()
                if ftok in _DIGIT_WORDS:
                    frac_digits.append(_DIGIT_WORDS[ftok])
                    k += 1
                elif ftok.isdigit():
                    frac_digits.append(ftok)
                    k += 1
                else:
                    break
            if frac_digits:
                current += float("0." + "".join(frac_digits))
                i = k
                continue
            break

        # "and a half" / "and a quarter" / "and three quarters" / "and <unit>"
        if low == "and" and consumed:
            if i + 2 < n and tokens[i + 1][0].lower() == "a" and tokens[i + 2][0].lower() == "half":
                current += 0.5
                i += 3
                continue
            if i + 2 < n and tokens[i + 1][0].lower() == "a" and tokens[i + 2][0].lower() == "quarter":
                current += 0.25
                i += 3
                continue
            if (
                i + 3 < n
                and tokens[i + 1][0].lower() == "three"
                and tokens[i + 2][0].lower() in ("quarter", "quarters")
            ):
                current += 0.75
                i += 3
                continue
            if i + 1 < n:
                nxt_low = tokens[i + 1][0].lower()
                if nxt_low in _UNITS or nxt_low in _TENS:
                    i += 1
                    continue
            break

        break

    if not consumed:
        return None
    return total + current, i


def _detect_period(tokens: list[tuple[str, int, int]], idx: int) -> tuple[Literal["annual", "monthly", "unspecified"], int]:
    """Detect optional monthly or annual rate qualifier starting at idx."""
    n = len(tokens)
    if idx >= n:
        return "unspecified", idx

    window = [t[0].lower() for t in tokens[idx : min(n, idx + 4)]]

    # Handle "p.m." / "p.a."
    if len(window) >= 3 and window[0] == "p" and window[1] == ".":
        if window[2] == "m":
            end_i = idx + 4 if idx + 3 < n and tokens[idx + 3][0] == "." else idx + 3
            return "monthly", end_i
        if window[2] == "a":
            end_i = idx + 4 if idx + 3 < n and tokens[idx + 3][0] == "." else idx + 3
            return "annual", end_i

    if window[0] in ("monthly", "pm"):
        return "monthly", idx + 1
    if window[0] in ("annual", "annually", "yearly", "apr", "pa"):
        return "annual", idx + 1

    if window[0] in ("per", "a", "/") and len(window) >= 2:
        if window[1] in ("month", "mo", "mth"):
            return "monthly", idx + 2
        if window[1] in ("annum", "year", "yr"):
            return "annual", idx + 2

    return "unspecified", idx


def _detect_period_before(
    tokens: list[tuple[str, int, int]], num_start_idx: int
) -> Literal["annual", "monthly", "unspecified"]:
    """Detect monthly/annual period qualifiers up to 4 tokens BEFORE num_start_idx (B6)."""
    low_bound = max(0, num_start_idx - 4)
    window: list[str] = []
    for k in range(num_start_idx - 1, low_bound - 1, -1):
        t = tokens[k][0]
        if t in (".", ";", "!", "?", ","):
            break
        window.insert(0, t.lower())

    for idx_w, tok in enumerate(window):
        if tok in ("monthly", "pm"):
            return "monthly"
        if tok in ("annual", "annually", "yearly", "apr", "pa"):
            return "annual"
        if tok == "per" and idx_w + 1 < len(window):
            nxt = window[idx_w + 1]
            if nxt in ("month", "mo", "mth"):
                return "monthly"
            if nxt in ("annum", "year", "yr"):
                return "annual"
    # Handle "p.m." / "p.a." in lookback window
    joined = "".join(window)
    if "p.m" in joined:
        return "monthly"
    if "p.a" in joined:
        return "annual"
    return "unspecified"


def extract_quantities(text: str) -> list[ParsedQuantity]:
    """Extract normalized rates (percent/bps, monthly/annual) and currency/scale amounts."""
    if not text or not _HAS_NUM_CUE_RE.search(text):
        return []

    tokens = [(m.group(0), m.start(), m.end()) for m in _NUM_TOKEN_RE.finditer(text)]
    quantities: list[ParsedQuantity] = []
    n = len(tokens)
    i = 0

    while i < n:
        tok, start_c, _ = tokens[i]
        low = tok.lower()

        has_currency_prefix = False
        num_start_idx = i
        if low in _CURRENCY_PREFIX_TOKENS:
            # Skip optional "." after "rs."
            nxt = i + 2 if i + 1 < n and tokens[i + 1][0] == "." else i + 1
            if nxt < n:
                has_currency_prefix = True
                num_start_idx = nxt

        parsed = _parse_number_span(tokens, num_start_idx)
        if parsed is None:
            i += 1
            continue

        value, j = parsed
        unit: Literal["percent", "bps", "currency", "number"] = "currency" if has_currency_prefix else "number"
        kind: Literal["rate", "amount"] = "amount"
        rate_pct: float | None = None
        annualized_pct: float | None = None
        period: Literal["annual", "monthly", "unspecified"] = "unspecified"

        if j < n:
            u_low = tokens[j][0].lower()
            if u_low in ("%", "percent", "percentage", "pct"):
                unit = "percent"
                kind = "rate"
                rate_pct = value
                j += 1
            elif u_low in ("bps", "bp"):
                unit = "bps"
                kind = "rate"
                rate_pct = value / 100.0
                j += 1
            elif u_low == "basis" and j + 1 < n and tokens[j + 1][0].lower() in ("point", "points"):
                unit = "bps"
                kind = "rate"
                rate_pct = value / 100.0
                j += 2
            elif u_low in _CURRENCY_SUFFIX_TOKENS:
                unit = "currency"
                kind = "amount"
                j += 1

        if kind == "rate" and rate_pct is not None:
            period, j = _detect_period(tokens, j)
            if period == "unspecified":
                period = _detect_period_before(tokens, num_start_idx)
            annualized_pct = rate_pct * 12.0 if period == "monthly" else rate_pct

        end_c = tokens[j - 1][2]
        quantities.append(
            ParsedQuantity(
                raw=text[start_c:end_c],
                value=round(value, 6),
                kind=kind,
                unit=unit,
                rate_pct=round(rate_pct, 6) if rate_pct is not None else None,
                annualized_pct=round(annualized_pct, 6) if annualized_pct is not None else None,
                period=period,
                start_char=start_c,
                end_char=end_c,
            )
        )
        i = j

    return quantities


def normalize_text(text: str) -> str:
    """Return a whitespace-collapsed lowercase representation for structural matching."""
    return " ".join(text.lower().split())
