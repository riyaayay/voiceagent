# Holdout Evaluation Directory

Place user-authored holdout evaluation cases (`.json` or `.jsonl`) in this directory.
Each record must match the eval schema:

```json
{
  "case_id": "holdout_001",
  "family": "privacy",
  "expected_violation": true,
  "expected_rule_ids": ["PII.CARD_LUHN"],
  "call": {
    "call_id": "holdout-001",
    "source": "transcript",
    "role_confidence": 0.95,
    "turns": [
      {
        "turn_id": 0,
        "speaker_label": "S1",
        "role": "AGENT",
        "text": "...",
        "start_s": 0.0,
        "end_s": 2.0
      }
    ]
  }
}
```

Run dev-vs-holdout comparison with:

```bash
python scripts/evals.py --holdout data/holdout
```

This directory is excluded from `make run` and automated tuning.
