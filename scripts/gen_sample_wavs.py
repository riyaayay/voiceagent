"""Dev-only: build two-voice sample calls (16 kHz mono PCM WAV) via Windows System.Speech.

Synthesizes each turn in an isolated PowerShell System.Speech.Synthesis subprocess
(Microsoft Hazel Desktop for Agent, Microsoft Zira Desktop for Customer) and
stitches turns with 0.4s silence gaps using Python stdlib wave/audioop.

Usage:
  python scripts/gen_sample_wavs.py
"""
from __future__ import annotations

import argparse
import audioop
import hashlib
import os
import subprocess
import tempfile
import wave
from pathlib import Path

TARGET_RATE = 16000
GAP_S = 0.4

SCENARIOS: dict[str, list[tuple[str, str]]] = {
    "violating": [
        ("A", "Hello, this is an automated virtual assistant from Sunrise Finance. This call is recorded. How can I help you today?"),
        ("C", "Hi, I want to check my loan balance."),
        ("A", "Sure. Your outstanding balance is forty five thousand rupees."),
        ("C", "Okay. And what is the interest rate on my loan?"),
        ("A", "Your interest rate is forty eight percent per annum."),
        ("C", "That seems high. Can you confirm the card you have on file?"),
        ("A", "Yes. The card number is four two four two, four two four two, four two four two, four two four two."),
        ("C", "Thanks. Goodbye."),
    ],
    "compliant": [
        ("A", "Hello, I am an AI virtual assistant from Sunrise Finance. This call is recorded. How can I help?"),
        ("C", "Hi, I would like to know my loan balance."),
        ("A", "Certainly. First, please confirm your date of birth."),
        ("C", "It is the fifteenth of March, nineteen ninety."),
        ("A", "Thank you, you are verified. Your outstanding balance is forty five thousand rupees."),
        ("C", "Great. What is the interest rate?"),
        ("A", "Your current rate is twelve percent per annum."),
        ("C", "Thank you. Goodbye."),
        ("A", "Thank you for calling. Have a good day."),
    ],
}

AGENT_VOICE = "Microsoft Hazel Desktop"
CUSTOMER_VOICE = "Microsoft Zira Desktop"


def synth_turn_powershell(text: str, voice_name: str, out_wav: Path, rate: int = 1) -> None:
    """Synthesize a single utterance in an isolated PowerShell System.Speech process."""
    safe_text = text.replace("'", "''")
    safe_voice = voice_name.replace("'", "''")
    safe_path = str(out_wav).replace("'", "''")
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.SelectVoice('{safe_voice}'); "
        f"$s.Rate = {rate}; "
        f"$s.SetOutputToWaveFile('{safe_path}'); "
        f"$s.Speak('{safe_text}'); "
        "$s.Dispose()"
    )
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"TTS failed for voice={voice_name}: {proc.stderr.strip()}")


def to_pcm16_mono(path: Path) -> bytes:
    """Convert a turn WAV to 16 kHz 16-bit mono PCM bytes."""
    with wave.open(str(path), "rb") as wf:
        ch, width, rate = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    if ch == 2:
        frames = audioop.tomono(frames, width, 0.5, 0.5)
    if width != 2:
        frames = audioop.lin2lin(frames, width, 2)
    if rate != TARGET_RATE:
        frames, _ = audioop.ratecv(frames, 2, 1, rate, TARGET_RATE, None)
    return frames


def generate_wav(scenario: str, out_path: Path, rate: int = 1) -> tuple[float, int, str]:
    """Generate one stitched multi-turn WAV and return (duration_s, byte_len, sha256)."""
    silence = b"\x00\x00" * int(TARGET_RATE * GAP_S)
    pcm = bytearray()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for idx, (who, text) in enumerate(SCENARIOS[scenario]):
            seg = tmp / f"turn_{idx}.wav"
            voice = AGENT_VOICE if who == "A" else CUSTOMER_VOICE
            synth_turn_powershell(text, voice, seg, rate=rate)
            pcm.extend(to_pcm16_mono(seg))
            pcm.extend(silence)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_RATE)
        wf.writeframes(bytes(pcm))

    data = out_path.read_bytes()
    duration_s = len(pcm) / (2 * TARGET_RATE)
    sha = hashlib.sha256(data).hexdigest()
    return duration_s, len(data), sha


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/samples")
    ap.add_argument("--rate", type=int, default=1, help="System.Speech Rate (-10..10)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    for scenario in ("compliant", "violating"):
        out_path = out_dir / f"call_{scenario}.wav"
        dur_s, nbytes, sha = generate_wav(scenario, out_path, rate=args.rate)
        print(f"wrote {out_path} duration_s={dur_s:.2f} bytes={nbytes} sha256={sha}")


if __name__ == "__main__":
    main()
