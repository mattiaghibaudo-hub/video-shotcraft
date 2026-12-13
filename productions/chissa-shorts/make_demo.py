#!/usr/bin/env python3
"""Audio SEGNAPOSTO per provare la pipeline senza il brano vero: beat boom-bap a 90 bpm
+ voce sintetica (Piper) che legge righe scritte apposta. Non è la canzone.

    python3 make_demo.py   ->  audio/demo.wav + audio/demo_testo.txt
"""
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

SR = 44100
BPM = 90
BAR = 4 * 60 / BPM
VOICE = Path(__file__).resolve().parents[1] / "red-bucket-boy/motioncomic/voices/it_IT-riccardo-x_low.onnx"
HERE = Path(__file__).parent

LINES = [
    "Giro a vuoto per la città che dorme",
    "conto i passi sotto un cielo senza forme",
    "chissà domani cosa resta di noi",
    "chissà se ci pensi quando spegni i fari",
    "piastrelle fredde e il portatile acceso",
    "scrivo strofe che non hanno peso",
    "chissà domani cosa resta di noi",
    "chissà se ci pensi quando spegni i fari",
    "amici sul divano e nessuno parla",
    "la notte è lunga ma non so fermarla",
    "chissà domani cosa resta di noi",
    "chissà se ci pensi quando spegni i fari",
]


def tone(f, d, decay, sr=SR):
    t = np.arange(int(d * sr)) / sr
    return np.sin(2 * np.pi * f * t) * np.exp(-t * decay)


def beat(total):
    out = np.zeros(int(total * SR))
    rng = np.random.default_rng(0)
    q = 60 / BPM
    t = np.arange(int(0.25 * SR)) / SR
    kick = np.sin(2 * np.pi * (45 + 90 * np.exp(-t * 30)) * t) * np.exp(-t * 9)
    snare = rng.standard_normal(len(t)) * np.exp(-t * 18) * 0.5 + tone(190, 0.25, 25) * 0.4
    hat = rng.standard_normal(int(0.05 * SR)) * np.exp(-np.arange(int(0.05 * SR)) / SR * 90) * 0.18
    hat = np.diff(hat, prepend=0)

    def add(sig, at, g=1.0):
        i = int(at * SR)
        j = min(len(out), i + len(sig))
        if i < len(out):
            out[i:j] += sig[: j - i] * g

    chords = [(220.0, 261.6, 329.6), (174.6, 220.0, 261.6), (196.0, 246.9, 293.7), (164.8, 207.7, 246.9)]
    b = 0
    while b * BAR < total:
        t0 = b * BAR
        drums = b >= 1
        for k in range(4):
            if drums:
                add(kick, t0 + k * q, 0.9 if k in (0, 2) else 0)
                if k == 2:
                    add(kick, t0 + k * q + q * 0.75, 0.5)
                add(snare, t0 + k * q, 0.6 if k in (1, 3) else 0)
            for h in (0, 0.5):
                add(hat, t0 + (k + h) * q, 1.0 if drums else 0.3)
        n = int(BAR * SR)
        tt = np.arange(n) / SR
        pad = sum(np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(4 * np.pi * f * tt) for f in chords[b % 4])
        env = np.minimum(1, tt / 0.4) * np.minimum(1, (BAR - tt) / 0.4)
        add(pad * env * 0.05, t0)
        b += 1
    return out


def main():
    (HERE / "audio").mkdir(exist_ok=True)
    total = BAR * (len(LINES) + 3)
    mix = beat(total)
    with tempfile.TemporaryDirectory() as td:
        for i, line in enumerate(LINES):
            p = Path(td) / f"l{i}.wav"
            subprocess.run(["piper", "--model", str(VOICE), "--output_file", str(p), "--length_scale", "0.85"],
                           input=line.encode(), capture_output=True, check=True)
            q = Path(td) / f"l{i}r.wav"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(p), "-ar", str(SR), "-ac", "1", str(q)], check=True)
            w = wave.open(str(q))
            v = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
            at = int((2 + i) * BAR * SR + 0.1 * SR)
            mix[at:at + len(v)] += v[: len(mix) - at] * 0.9
    mix = mix / np.abs(mix).max() * 0.9
    with wave.open(str(HERE / "audio/demo.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((mix * 32767).astype(np.int16).tobytes())
    (HERE / "audio/demo_testo.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")
    print(f"audio/demo.wav  {total:.1f}s")


if __name__ == "__main__":
    main()
