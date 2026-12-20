#!/usr/bin/env python3
"""Make fake trials in the real file format to dry-run features.py and analyze.py without hardware.

Built-in "physics" (so the analysis has something true to find):
  * weak shakes keep the start face 55% of the time, medium 20%, strong never (pure random)
  * --audio-leak > 0 adds a faint tone to the last settling click whose pitch depends on the
    result face. With 0 (default) the sound carries no information about the result.

  python make_synthetic.py --n 600 --out data_synthetic
  python analyze.py --data data_synthetic
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np

from common import HERE, LEVELS, new_trial_dir, save_imu, save_meta, write_wav

KEEP = {"weak": 0.55, "medium": 0.20, "strong": 0.0}
SHAKE_HZ = {"weak": 2.5, "medium": 4.0, "strong": 6.0}
SHAKE_G = {"weak": 0.5, "medium": 1.5, "strong": 3.0}
HIT_RATE = {"weak": 8, "medium": 20, "strong": 35}


def click(x: np.ndarray, sr: int, t: float, amp: float, rng, tau: float = 0.003) -> None:
    i = int(t * sr)
    n = min(int(6 * tau * sr), len(x) - i)
    if i < 0 or n <= 0:
        return
    tt = np.arange(n) / sr
    x[i:i + n] += amp * rng.standard_normal(n) * np.exp(-tt / tau)


def one_trial(out: Path, rng, sr: int, leak: float) -> None:
    level = LEVELS[rng.integers(3)]
    start = int(rng.integers(1, 7))
    result = start if rng.random() < KEEP[level] else int(rng.integers(1, 7))
    pre, shake_dur, settle = 0.3, rng.uniform(1.5, 3.0), 1.6
    t_start = 1000.0 + rng.uniform(0, 100)
    slam = t_start + pre + shake_dur
    t_stop = slam + settle

    # IMU at 500 Hz
    t = np.arange(t_start - 0.1, t_stop + 0.1, 1 / 500)
    a = np.zeros((len(t), 3))
    g = np.zeros((len(t), 3))
    a[:, 2] = 1.0
    on = (t >= t_start + pre) & (t < slam)
    ph = 2 * np.pi * SHAKE_HZ[level] * (t - t_start) + rng.uniform(0, 6.28)
    a[on, 0] += SHAKE_G[level] * np.sin(ph[on])
    a[on, 1] += 0.3 * SHAKE_G[level] * np.sin(ph[on] + 1.0)
    g[on, 1] += 150 * SHAKE_G[level] * np.cos(ph[on])
    hits = np.sort(rng.uniform(t_start + pre, slam, rng.poisson(HIT_RATE[level] * shake_dur)))
    for h in hits:
        m = (t >= h) & (t < h + 0.01)
        a[m, rng.integers(2)] += rng.uniform(0.2, 0.8) * np.exp(-(t[m] - h) / 0.002)
    m = np.abs(t - slam) < 0.01
    a[m, 2] += 6.0 * np.exp(-((t[m] - slam) / 0.003) ** 2)
    rest = t > slam + 0.05
    tilt = rng.normal(0, 0.03, 2)
    a[rest, 0] += tilt[0]
    a[rest, 1] += tilt[1]
    a += rng.normal(0, 0.01, a.shape)
    g += rng.normal(0, 0.5, g.shape)

    # audio
    audio_t0 = t_start - 0.1
    x = rng.normal(0, 0.002, int((t_stop - audio_t0 + 0.1) * sr))
    for h in hits:
        click(x, sr, h - audio_t0, rng.uniform(0.05, 0.2), rng)
    click(x, sr, slam - audio_t0, 0.6, rng, tau=0.005)
    tt, amp = slam, 0.3
    for _ in range(int(rng.integers(2, 8))):
        tt += rng.uniform(0.04, 0.25)
        amp *= rng.uniform(0.5, 0.9)
        if tt > t_stop - 0.1:
            break
        click(x, sr, tt - audio_t0, amp, rng)
    if leak > 0:
        i = int((tt - audio_t0) * sr)
        n = min(int(0.03 * sr), len(x) - i)
        k = np.arange(n) / sr
        x[i:i + n] += leak * 0.1 * np.sin(2 * np.pi * (2000 + 150 * result) * k) * np.exp(-k / 0.01)

    d = new_trial_dir(out)
    write_wav(d / "audio.wav", x, sr)
    save_imu(d / "imu.csv", np.column_stack([t, a, g]))
    save_meta(d, {
        "id": d.name, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "synthetic": True,
        "level": level, "n_dice": 1, "start_face": start, "result_face": result, "label_source": "synthetic",
        "t_start": t_start, "t_stop": t_stop, "audio_t0": audio_t0, "audio_sr": sr, "channels": ["audio", "imu"],
    })


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=600)
    p.add_argument("--out", default=str(HERE / "data_synthetic"))
    p.add_argument("--sr", type=int, default=16000)
    p.add_argument("--audio-leak", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        if not a.overwrite:
            raise SystemExit(f"{out} is not empty (use --overwrite)")
        shutil.rmtree(out)
    rng = np.random.default_rng(a.seed)
    for i in range(a.n):
        one_trial(out, rng, a.sr, a.audio_leak)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{a.n}")
    print(f"wrote {a.n} trials to {out}")


if __name__ == "__main__":
    main()
