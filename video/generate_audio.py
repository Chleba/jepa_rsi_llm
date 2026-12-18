#!/usr/bin/env python3
"""Synthesize a studio-grade 58-second stereo 48kHz cinematic electronic soundtrack
for the Breadwen-35B-A3B launch video using pure NumPy.

Timed precisely to the 7 scene transitions:
  0.0s  Scene 1: Hook & Hero Mascot Reveal
  7.0s  Scene 2: INTACT-JEPA Mid-Layer Peak (Blocks 4-6)
 15.0s  Scene 3: 100% On-Policy RSI on 1x RTX 5090
 24.0s  Scene 4: Full Matilda-24 Paired Benchmarks (n=2,396)
 35.0s  Scene 5: Multi-Domain Mastery (Code, 3D, Systems, Merge)
 44.0s  Scene 6: Run Locally at 260 tok/s (Terminal Typing)
 52.0s  Scene 7: Outro & Open-Weights Links
 58.0s  End
"""

from __future__ import annotations

import argparse
import math
import wave
from pathlib import Path
import numpy as np

SR = 48000
DURATION = 58.0
SCENE_CUTS = [0.0, 7.0, 15.0, 24.0, 35.0, 44.0, 52.0]


def midi_to_hz(m: float) -> float:
    return 440.0 * (2.0 ** ((m - 69.0) / 12.0))


def one_pole_lowpass(x: np.ndarray, cutoff_hz: float) -> np.ndarray:
    """Fast vectorized FFT low-pass filter for warm analog sheen."""
    freqs = np.fft.rfftfreq(len(x), d=1.0 / SR)
    spec = np.fft.rfft(x)
    # Smooth 2-pole Butterworth-like rolloff
    H = 1.0 / (1.0 + (freqs / max(cutoff_hz, 20.0)) ** 4)
    return np.fft.irfft(spec * H, n=len(x))


def add_stereo_delay(sig_l: np.ndarray, sig_r: np.ndarray, delay_s: float = 0.333, feedback: float = 0.32, wet: float = 0.28):
    d = int(delay_s * SR)
    out_l = sig_l.copy()
    out_r = sig_r.copy()
    tap_l = sig_l.copy()
    tap_r = sig_r.copy()
    gain = wet
    for _ in range(4):
        if d >= len(sig_l):
            break
        shifted_l = np.zeros_like(sig_l)
        shifted_r = np.zeros_like(sig_r)
        # Ping-pong cross delay
        shifted_l[d:] = tap_r[:-d] * gain
        shifted_r[d:] = tap_l[:-d] * gain
        out_l += shifted_l
        out_r += shifted_r
        tap_l, tap_r = shifted_l, shifted_r
        gain *= feedback
    return out_l, out_r


def synth_soundtrack(out_wav: Path) -> None:
    n = int(SR * DURATION)
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(42)

    L = np.zeros(n, dtype=np.float64)
    R = np.zeros(n, dtype=np.float64)

    # 1. Lush warm evolving chord pads (D minor 9 -> Bb maj7 -> F maj7 -> C add9)
    # 8-second harmonic cycle matching cinematic AI keynote pacing
    chords = [
        (0.0, 7.0, [50, 57, 60, 64, 69]),     # Dm9
        (7.0, 15.0, [46, 53, 57, 62, 65]),    # Bbmaj7
        (15.0, 24.0, [48, 55, 60, 62, 67]),   # Cadd9 -> lift
        (24.0, 35.0, [50, 57, 62, 64, 69]),   # Dm9 triumphant
        (35.0, 44.0, [46, 53, 57, 60, 65]),   # Bbmaj9
        (44.0, 52.0, [45, 52, 57, 60, 64]),   # Am7 (sleek terminal groove)
        (52.0, 58.0, [50, 57, 62, 66, 69]),   # Dmaj9 (bright hopeful resolution!)
    ]

    pad_l = np.zeros(n, dtype=np.float64)
    pad_r = np.zeros(n, dtype=np.float64)
    for t0, t1, notes in chords:
        i0 = int(t0 * SR)
        i1 = min(n, int((t1 + 0.8) * SR))
        tt = (np.arange(i1 - i0) / SR)
        dur = (i1 - i0) / SR
        env = np.minimum(1.0, tt / 1.1) * np.minimum(1.0, np.maximum(0.0, (dur - tt) / 1.1))
        env = env ** 1.2
        c_l = np.zeros(i1 - i0, dtype=np.float64)
        c_r = np.zeros(i1 - i0, dtype=np.float64)
        for idx, m in enumerate(notes):
            f = midi_to_hz(m)
            # Detuned lush chorus pair
            ph1 = 2.0 * math.pi * (f * 0.997) * tt + idx * 0.7
            ph2 = 2.0 * math.pi * (f * 1.003) * tt + idx * 1.3
            ph3 = 2.0 * math.pi * (f * 2.0) * tt + idx * 0.4
            w1 = 0.65 * np.sin(ph1) + 0.20 * np.sin(2 * ph1) + 0.08 * np.sin(3 * ph1)
            w2 = 0.65 * np.sin(ph2) + 0.20 * np.sin(2 * ph2) + 0.08 * np.sin(3 * ph2)
            shimmer = 0.12 * np.sin(ph3) * (0.5 + 0.5 * np.sin(2.0 * math.pi * 0.25 * tt + idx))
            pan = 0.25 + 0.5 * (idx / max(1, len(notes) - 1))
            c_l += (w1 * (1.0 - pan) + w2 * pan + shimmer * 0.5) / len(notes)
            c_r += (w2 * (1.0 - pan) + w1 * pan + shimmer * 0.5) / len(notes)
        pad_l[i0:i1] += c_l * env * 0.26
        pad_r[i0:i1] += c_r * env * 0.26

    pad_l = one_pole_lowpass(pad_l, 1600.0)
    pad_r = one_pole_lowpass(pad_r, 1600.0)
    L += pad_l
    R += pad_r

    # 2. Deep cinematic sub-bass pulse (90 BPM -> 0.6667s quarter notes, subtle breathing)
    beat = 60.0 / 90.0
    bass_roots = [
        (0.0, 7.0, 38), (7.0, 15.0, 34), (15.0, 24.0, 36),
        (24.0, 35.0, 38), (35.0, 44.0, 34), (44.0, 52.0, 33), (52.0, 58.0, 38),
    ]
    sub = np.zeros(n, dtype=np.float64)
    for t0, t1, root in bass_roots:
        i0 = int(t0 * SR)
        i1 = min(n, int(t1 * SR))
        tt = np.arange(i1 - i0) / SR
        f = midi_to_hz(root)
        # Gentle sidechain pulse starting at Scene 2 (7s) through Scene 6 (52s)
        if 7.0 <= t0 < 52.0:
            pulse = 0.55 + 0.45 * (1.0 - np.exp(-((tt % beat) / 0.14)))
        else:
            pulse = np.ones_like(tt)
        fade = np.minimum(1.0, tt / 0.35) * np.minimum(1.0, np.maximum(0.0, (t1 - t0 - tt) / 0.35))
        sub[i0:i1] += (0.85 * np.sin(2.0 * math.pi * f * tt) + 0.25 * np.sin(4.0 * math.pi * f * tt)) * pulse * fade * 0.24
    L += sub
    R += sub

    # 3. Shimmering glass-bell arpeggio (D minor pentatonic / D major finale)
    arp_l = np.zeros(n, dtype=np.float64)
    arp_r = np.zeros(n, dtype=np.float64)
    step = beat / 2.0  # 8th notes = 0.3333s
    arp_patterns = [
        (2.0, 7.0, [69, 74, 76, 81]),
        (7.0, 15.0, [65, 69, 74, 77, 81, 74]),
        (15.0, 24.0, [67, 72, 74, 79, 81, 74]),
        (24.0, 35.0, [69, 74, 76, 81, 86, 81, 76, 74]),
        (35.0, 44.0, [65, 69, 72, 77, 81, 77, 72, 69]),
        (44.0, 52.0, [64, 69, 72, 76, 81, 76]),
        (52.0, 56.5, [69, 74, 78, 81, 86]),
    ]
    for t0, t1, pat in arp_patterns:
        cur = t0
        k = 0
        while cur < t1:
            note = pat[k % len(pat)]
            i0 = int(cur * SR)
            note_len = min(int(0.85 * SR), n - i0)
            if note_len <= 10:
                break
            tt = np.arange(note_len) / SR
            f = midi_to_hz(note)
            env = np.minimum(1.0, tt / 0.008) * np.exp(-tt * 5.2)
            # Crystalline FM bell tone
            mod = 0.45 * np.exp(-tt * 9.0) * np.sin(2.0 * math.pi * f * 2.0 * tt)
            tone = np.sin(2.0 * math.pi * f * tt + mod) * env * 0.11
            pan = 0.25 + 0.5 * ((k % 5) / 4.0)
            arp_l[i0:i0 + note_len] += tone * (1.0 - pan)
            arp_r[i0:i0 + note_len] += tone * pan
            cur += step
            k += 1

    arp_l, arp_r = add_stereo_delay(arp_l, arp_r, delay_s=beat * 0.75, feedback=0.36, wet=0.35)
    L += arp_l
    R += arp_r

    # 4. Soft rhythmic electronic pulse kick & crisp hi-hat tick (Scenes 2–6, 7s–52s)
    perc = np.zeros(n, dtype=np.float64)
    t_beat = 7.0
    b_idx = 0
    while t_beat < 52.0:
        i0 = int(t_beat * SR)
        # Soft sub-kick on beats 0, 2 (gentle heartbeat, not club EDM)
        if b_idx % 2 == 0:
            klen = min(int(0.22 * SR), n - i0)
            tt = np.arange(klen) / SR
            freq_env = 46.0 + 75.0 * np.exp(-tt * 28.0)
            phase = 2.0 * math.pi * np.cumsum(freq_env) / SR
            perc[i0:i0 + klen] += np.sin(phase) * np.exp(-tt * 14.0) * 0.24
        # Tiny crisp air-tick on off-beats
        if b_idx % 2 == 1:
            hlen = min(int(0.045 * SR), n - i0)
            tt = np.arange(hlen) / SR
            noise = rng.standard_normal(hlen) * np.exp(-tt * 85.0) * 0.035
            perc[i0:i0 + hlen] += noise
        t_beat += beat
        b_idx += 1
    L += perc
    R += perc

    # 5. Cinematic whoosh risers & soft sub-boom impacts on scene transitions
    for cut in SCENE_CUTS[1:]:
        # Pre-cut air riser (0.7s leading into cut)
        r0 = max(0, int((cut - 0.75) * SR))
        r1 = min(n, int((cut + 0.18) * SR))
        if r1 > r0:
            tt = np.arange(r1 - r0) / SR
            peak = 0.75
            env = np.where(tt < peak, (tt / peak) ** 2.4, np.exp(-(tt - peak) * 16.0))
            noise = one_pole_lowpass(rng.standard_normal(r1 - r0), 2200.0)
            swirl = np.sin(2.0 * math.pi * (120.0 + 480.0 * (tt / max(tt[-1], 1e-3))) * tt) * 0.15
            whoosh = (noise * 0.09 + swirl * 0.05) * env
            L[r0:r1] += whoosh * 0.9
            R[r0:r1] += whoosh * 1.1

        # Deep warm impact bloom right at cut
        c0 = int(cut * SR)
        c1 = min(n, int((cut + 0.9) * SR))
        if c1 > c0:
            tt = np.arange(c1 - c0) / SR
            f_env = 42.0 + 50.0 * np.exp(-tt * 10.0)
            ph = 2.0 * math.pi * np.cumsum(f_env) / SR
            boom = np.sin(ph) * np.exp(-tt * 4.5) * 0.28
            L[c0:c1] += boom
            R[c0:c1] += boom

    # 6. Subtle mechanical keyboard ticks during Scene 6 terminal typing (44.6s - 49.4s)
    for kt in np.arange(44.6, 49.3, 0.085):
        if rng.random() < 0.22:
            continue
        i0 = int(kt * SR)
        klen = min(int(0.018 * SR), n - i0)
        tt = np.arange(klen) / SR
        click = (np.sin(2.0 * math.pi * 2400.0 * tt) * 0.4 + rng.standard_normal(klen) * 0.6) * np.exp(-tt * 280.0) * 0.045
        L[i0:i0 + klen] += click * 0.85
        R[i0:i0 + klen] += click * 1.15

    # 7. Master fade-in (0.8s), fade-out (2.6s), soft tape saturation & normalize to -1.5 dBFS
    fade_in = np.minimum(1.0, t / 0.8)
    fade_out = np.minimum(1.0, np.maximum(0.0, (DURATION - t) / 2.6)) ** 1.4
    L = np.tanh(L * fade_in * fade_out * 1.15)
    R = np.tanh(R * fade_in * fade_out * 1.15)

    peak = max(float(np.max(np.abs(L))), float(np.max(np.abs(R))), 1e-6)
    scale = 0.84 / peak
    stereo = np.stack([L * scale, R * scale], axis=-1)
    pcm = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    print(f"[audio] Synthesized {DURATION:.1f}s stereo 48kHz soundtrack -> {out_wav} ({out_wav.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/home/chleba/Documents/jepa_rsi_llm/video/assets/soundtrack.wav")
    args = p.parse_args()
    synth_soundtrack(Path(args.out))
