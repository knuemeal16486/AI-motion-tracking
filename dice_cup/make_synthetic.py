#!/usr/bin/env python3
"""Make fake trials in the real file format to dry-run features.py and analyze.py without hardware.

Each trial gets a sound file and a small top-down video of a cup (a bright disk) being shaken.
Built-in "physics" (so the analysis has something true to find):
  * weak shakes keep the start face 55% of the time, medium 20%, strong never (pure random)
  * --audio-leak > 0 adds a faint tone to the last settling click whose pitch depends on the
    result face. With 0 (default) the sound carries no information about the result.
  * --video-leak > 0 makes the cup's last swing before the slam point in a direction that
    depends on the result face. With 0 (default) the video carries no information either.

  python make_synthetic.py --n 600 --out data_synthetic
  python analyze.py --data data_synthetic
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from common import HERE, LEVELS, new_trial_dir, save_meta, write_wav

KEEP = {"weak": 0.55, "medium": 0.20, "strong": 0.0}
SHAKE_HZ = {"weak": 2.5, "medium": 4.0, "strong": 6.0}
SHAKE_PX = {"weak": 6, "medium": 14, "strong": 24}  # shake amplitude in a 160x120 frame
HIT_RATE = {"weak": 8, "medium": 20, "strong": 35}


def click(x: np.ndarray, sr: int, t: float, amp: float, rng, tau: float = 0.003) -> None:
    i = int(t * sr)
    n = min(int(6 * tau * sr), len(x) - i)
    if i < 0 or n <= 0:
        return
    tt = np.arange(n) / sr
    x[i:i + n] += amp * rng.standard_normal(n) * np.exp(-tt / tau)


def one_trial(out: Path, rng, sr: int, fps: int, audio_leak: float, video_leak: float) -> None:
    level = LEVELS[rng.integers(3)]
    start = int(rng.integers(1, 7))
    result = start if rng.random() < KEEP[level] else int(rng.integers(1, 7))
    pre, shake_dur, settle = 0.3, rng.uniform(1.5, 3.0), 1.6
    t_start = 1000.0 + rng.uniform(0, 100)
    slam = t_start + pre + shake_dur
    t_stop = slam + settle
    hits = np.sort(rng.uniform(t_start + pre, slam, rng.poisson(HIT_RATE[level] * shake_dur)))

    # video: cup seen from above, shaken along a random direction, then put down
    d = new_trial_dir(out)
    ts = np.arange(t_start, t_stop, 1.0 / fps)
    ts = ts + rng.normal(0, 0.002, len(ts))  # capture jitter
    home = np.array([80.0, 60.0]) + rng.normal(0, 5, 2)
    ang0 = rng.uniform(0, np.pi)
    axis = np.array([np.cos(ang0), np.sin(ang0)])
    ph0 = rng.uniform(0, 2 * np.pi)
    lift = np.array([0.0, -10.0])  # the cup is lifted a little while shaking
    final_dir = np.array([np.cos(result * np.pi / 3), np.sin(result * np.pi / 3)])
    writer = cv2.VideoWriter(str(d / "cup_video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120))
    for t in ts:
        pos = home.copy()
        if t_start + pre <= t < slam:
            env = min(1.0, (t - t_start - pre) / 0.3)
            pos += lift * env + axis * SHAKE_PX[level] * np.sin(2 * np.pi * SHAKE_HZ[level] * (t - t_start) + ph0)
            if video_leak > 0 and t > slam - 0.3:
                pos += final_dir * video_leak * 25 * (t - (slam - 0.3)) / 0.3
        frame = np.full((120, 160, 3), 35, np.uint8)
        cv2.circle(frame, (int(pos[0]), int(pos[1])), 18, (200, 200, 200), -1)
        cv2.circle(frame, (int(pos[0]) - 5, int(pos[1]) - 5), 4, (120, 120, 120), -1)  # texture for the flow
        frame = cv2.add(frame, rng.integers(0, 8, frame.shape, dtype=np.uint8))
        writer.write(frame)
    writer.release()
    np.savetxt(d / "cup_frames.csv", ts, fmt="%.6f")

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
    if audio_leak > 0:
        i = int((tt - audio_t0) * sr)
        n = min(int(0.03 * sr), len(x) - i)
        k = np.arange(n) / sr
        x[i:i + n] += audio_leak * 0.1 * np.sin(2 * np.pi * (2000 + 150 * result) * k) * np.exp(-k / 0.01)
    write_wav(d / "audio.wav", x, sr)

    save_meta(d, {
        "id": d.name, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "synthetic": True,
        "level": level, "n_dice": 1, "start_face": start, "result_face": result, "label_source": "synthetic",
        "t_start": t_start, "t_stop": t_stop, "audio_t0": audio_t0, "audio_sr": sr,
        "channels": ["audio", "cup_video"],
    })


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=600)
    p.add_argument("--out", default=str(HERE / "data_synthetic"))
    p.add_argument("--sr", type=int, default=16000)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--audio-leak", type=float, default=0.0)
    p.add_argument("--video-leak", type=float, default=0.0)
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
        one_trial(out, rng, a.sr, a.fps, a.audio_leak, a.video_leak)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{a.n}")
    print(f"wrote {a.n} trials to {out}")


if __name__ == "__main__":
    main()
