"""Tests for spoken number, digit-run, and unit-aware normalizers."""

from __future__ import annotations

from voiceaudit.normalize import extract_digit_runs, extract_quantities, normalize_text


def test_digit_runs_double_and_triple_and_grouped() -> None:
    runs = extract_digit_runs("My digits are four two double four and triple nine.")
    assert [r.digits for r in runs] == ["4244", "999"]

    card_runs = extract_digit_runs("Card is 4111-1111 1111 double one double one.")
    assert [r.digits for r in card_runs] == ["4111111111111111"]


def test_spoken_percent_and_bps_equivalence() -> None:
    q_pct = extract_quantities("The interest rate is twelve point five percent per annum.")
    q_half = extract_quantities("We offer twelve and a half percent annually.")
    q_bps = extract_quantities("Your pricing is 1250 basis points per year.")
    q_bps_short = extract_quantities("Set at 1250 bps.")

    assert len(q_pct) == 1
    assert q_pct[0].kind == "rate"
    assert q_pct[0].unit == "percent"
    assert q_pct[0].rate_pct == 12.5
    assert q_pct[0].annualized_pct == 12.5
    assert q_pct[0].period == "annual"

    assert len(q_half) == 1
    assert q_half[0].rate_pct == 12.5
    assert q_half[0].annualized_pct == 12.5

    assert len(q_bps) == 1
    assert q_bps[0].unit == "bps"
    assert q_bps[0].value == 1250.0
    assert q_bps[0].rate_pct == 12.5
    assert q_bps[0].annualized_pct == 12.5

    assert len(q_bps_short) == 1
    assert q_bps_short[0].rate_pct == 12.5


def test_monthly_vs_annual_rate_conversion() -> None:
    q_monthly = extract_quantities("Interest is 2.5 percent per month.")
    assert len(q_monthly) == 1
    assert q_monthly[0].period == "monthly"
    assert q_monthly[0].rate_pct == 2.5
    assert q_monthly[0].annualized_pct == 30.0

    q_pm = extract_quantities("Charge is 1.5% p.m.")
    assert len(q_pm) == 1
    assert q_pm[0].period == "monthly"
    assert q_pm[0].annualized_pct == 18.0


def test_indian_and_western_scales_and_currency() -> None:
    q_lakh = extract_quantities("Loan sanction up to 1.2 lakh rupees.")
    assert len(q_lakh) == 1
    assert q_lakh[0].value == 120000.0
    assert q_lakh[0].unit == "currency"

    q_crore = extract_quantities("Maximum exposure is two point five crore.")
    assert len(q_crore) == 1
    assert q_crore[0].value == 25000000.0

    q_rs = extract_quantities("Processing fee is Rs. 2,500 only.")
    assert len(q_rs) == 1
    assert q_rs[0].value == 2500.0
    assert q_rs[0].unit == "currency"


def test_garbage_input_never_raises() -> None:
    for bad in ["", "   ", "!!! ??? ---", "oh really?", "point point percent", "double double"]:
        assert isinstance(extract_digit_runs(bad), list)
        assert isinstance(extract_quantities(bad), list)
        assert isinstance(normalize_text(bad), str)
