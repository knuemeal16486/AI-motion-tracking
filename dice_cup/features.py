#!/usr/bin/env python3
"""Turn one recorded trial into a flat dict of numbers for analyze.py. Camera and sound only.

Groups (by name prefix)
  audio_  rattling during the shake, and the final impacts while the die settles
  video_  how the cup moved on camera: shake speed and rhythm, its last swing, the stop
  start_  the face that was up before shaking (only to test "weak shake keeps the start face")
  meta_   shake level the operator chose

Everything is lined up on the slam: the moment the cup hits the table, found from the sound
(the last loud impact) and, without sound, from the video (when the cup stops moving).

Print one trial:  python features.py data/trials/0001
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from common import FACES, LEVELS, load_frame_times, load_meta, read_wav

SLAM_LOUDNESS = 0.6     # the slam is the last impact at least this loud relative to the loudest
SETTLE_BEFORE = 0.25    # seconds of audio kept before the slam
SETTLE_AFTER = 1.25     # ... and after it, while the die stops
FLOW_SIZE = (160, 120)  # optical flow runs on frames shrunk to this size
FLOW_MIN_PX = 0.5       # pixels moving less than this per frame count as still
N_MELS = 32
N_CHUNKS = 4
FEATURES_VERSION = 3

# ----------------------------------------------------------------------------- signal helpers
def mel_filterbank(sr: int, n_fft: int, n_mels: int, fmin: float = 50.0, fmax: float | None = None) -> np.ndarray:
    fmax = fmax or sr / 2
    mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)  # noqa: E731
    inv = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)  # noqa: E731
    pts = inv(np.linspace(mel(fmin), mel(fmax), n_mels + 2))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    fb = np.zeros((n_mels, len(freqs)))
    for i in range(n_mels):
        lo, mid, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)), 0, None)
    return fb


def log_mel(x: np.ndarray, sr: int, n_fft: int = 1024, hop: int = 256, n_mels: int = N_MELS) -> np.ndarray:
    """(frames, n_mels) log power."""
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    idx = np.arange(0, len(x) - n_fft + 1, hop)
    frames = np.stack([x[i:i + n_fft] for i in idx]) * np.hanning(n_fft)
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    return np.log(power @ mel_filterbank(sr, n_fft, n_mels).T + 1e-10)


def envelope(x: np.ndarray, sr: int, frame_s: float = 0.005) -> tuple[np.ndarray, float]:
    """RMS per frame and the frame length in seconds."""
    n = max(1, int(sr * frame_s))
    m = len(x) // n
    if m == 0:
        return np.zeros(0), frame_s
    return np.sqrt(np.mean(x[:m * n].reshape(m, n) ** 2, axis=1)), n / sr


def peaks(env: np.ndarray, frame_s: float, ratio: float = 6.0, min_gap_s: float = 0.015) -> np.ndarray:
    """Frame indices of impacts: local maxima well above the median level."""
    if len(env) < 3:
        return np.zeros(0, dtype=int)
    th = np.median(env) * ratio + 1e-4
    cand = np.where((env[1:-1] > th) & (env[1:-1] >= env[:-2]) & (env[1:-1] > env[2:]))[0] + 1
    gap = max(1, int(min_gap_s / frame_s))
    kept: list[int] = []
    for c in cand:
        if kept and c - kept[-1] < gap:
            if env[c] > env[kept[-1]]:
                kept[-1] = c
        else:
            kept.append(int(c))
    return np.array(kept, dtype=int)


def centroid(x: np.ndarray, sr: int) -> float:
    if len(x) < 16:
        return float("nan")
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), 1.0 / sr)
    return float((spec * f).sum() / (spec.sum() + 1e-12))


def dominant_freq(t: np.ndarray, y: np.ndarray, fmin: float = 0.5, fmax: float = 15.0) -> float:
    if len(t) < 32 or t[-1] - t[0] < 0.5:
        return float("nan")
    grid = np.arange(t[0], t[-1], 1 / 200.0)
    yy = np.interp(grid, t, y)
    yy = yy - yy.mean()
    spec = np.abs(np.fft.rfft(yy * np.hanning(len(yy))))
    f = np.fft.rfftfreq(len(yy), 1 / 200.0)
    band = (f >= fmin) & (f <= fmax)
    return float(f[band][np.argmax(spec[band])]) if band.any() else float("nan")


# ----------------------------------------------------------------------------- slam
def find_slam(meta: dict, audio: np.ndarray | None, sr: int | None, track: dict | None) -> tuple[float, str]:
    """Time the cup hit the table: the last loud impact in the sound, else when the video goes still."""
    t_start, t_stop = meta["t_start"], meta["t_stop"]
    if audio is not None and sr and len(audio):
        env, fs = envelope(audio, sr)
        t_env = meta["audio_t0"] + (np.arange(len(env)) + 0.5) * fs
        inside = (t_env >= t_start) & (t_env <= t_stop)
        pk = peaks(env, fs)
        pk = pk[inside[pk]]
        if len(pk):
            loud = pk[env[pk] >= SLAM_LOUDNESS * env[pk].max()]
            return float(t_env[loud[-1]]), "audio"
    if track is not None and len(track["t"]) > 5:
        moving = np.where(track["area"] > 0.01)[0]
        if len(moving):
            return float(track["t"][moving[-1]]), "video"
    return float(t_stop - 1.0), "guess"


# ----------------------------------------------------------------------------- feature groups
def audio_features(meta: dict, x: np.ndarray, sr: int, slam: float) -> dict:
    f: dict[str, float] = {}
    t0 = meta["audio_t0"]

    def seg(a: float, b: float) -> np.ndarray:
        return x[max(0, int((a - t0) * sr)):max(0, int((b - t0) * sr))]

    # Settle window: the slam plus everything the die does until it stops.
    settle = seg(slam - SETTLE_BEFORE, slam + SETTLE_AFTER)
    mel = log_mel(settle, sr)
    for k, chunk in enumerate(np.array_split(mel, N_CHUNKS)):
        m = chunk.mean(axis=0) if len(chunk) else np.full(N_MELS, np.nan)
        for b in range(N_MELS):
            f[f"audio_mel_c{k}_b{b:02d}"] = float(m[b])

    env, fs = envelope(settle, sr)
    pk = peaks(env, fs)
    pk_t = pk * fs - SETTLE_BEFORE  # seconds relative to the slam
    after = pk_t[pk_t > 0.01]
    f["audio_settle_hits"] = float(len(after))
    f["audio_settle_time"] = float(after[-1]) if len(after) else 0.0
    ioi = np.diff(after)
    f["audio_settle_ioi_mean"] = float(ioi.mean()) if len(ioi) else float("nan")
    f["audio_settle_ioi_min"] = float(ioi.min()) if len(ioi) else float("nan")
    post_env = env[int(SETTLE_BEFORE / fs):]
    f["audio_settle_energy"] = float(np.log((post_env ** 2).sum() + 1e-10))
    if len(post_env) > 10:
        tt = np.arange(len(post_env)) * fs
        f["audio_decay_slope"] = float(np.polyfit(tt, np.log(post_env + 1e-6), 1)[0])
    win = int(0.02 * sr)
    slam_i = int(SETTLE_BEFORE * sr)
    f["audio_slam_centroid"] = centroid(settle[slam_i:slam_i + win], sr)
    for n, ti in enumerate(after[::-1][:3]):  # last three impacts, newest first
        i = int((ti + SETTLE_BEFORE) * sr)
        f[f"audio_last{n + 1}_centroid"] = centroid(settle[i:i + win], sr)
        f[f"audio_last{n + 1}_level"] = float(np.log(env[min(len(env) - 1, int((ti + SETTLE_BEFORE) / fs))] + 1e-6))

    # Shake window: how often the die rattles against the cup.
    shake = seg(meta["t_start"], slam - 0.3)
    env_s, fs_s = envelope(shake, sr)
    pk_s = peaks(env_s, fs_s)
    dur = len(shake) / sr
    f["audio_shake_hits"] = float(len(pk_s))
    f["audio_shake_hit_rate"] = float(len(pk_s) / dur) if dur > 0.2 else float("nan")
    f["audio_shake_rms"] = float(np.log(np.sqrt(np.mean(shake ** 2)) + 1e-6)) if len(shake) else float("nan")
    return f


def video_track(trial: Path) -> dict | None:
    """Per-frame cup motion from dense optical flow: velocity (px/s) of the moving pixels."""
    vid, ts = trial / "cup_video.mp4", load_frame_times(trial)
    if ts is None or not vid.exists():
        return None
    import cv2

    cap = cv2.VideoCapture(str(vid))
    rows, prev, prev_t = [], None, None
    for t in ts:
        ok, frame = cap.read()
        if not ok:
            break
        cur = cv2.cvtColor(cv2.resize(frame, FLOW_SIZE), cv2.COLOR_BGR2GRAY)
        if prev is not None and t > prev_t:
            flow = cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 2, 9, 2, 5, 1.1, 0)
            mag = np.hypot(flow[..., 0], flow[..., 1])
            moving = mag > FLOW_MIN_PX
            dt = t - prev_t
            if moving.sum() >= 20:
                vx, vy = flow[..., 0][moving].mean() / dt, flow[..., 1][moving].mean() / dt
            else:
                vx = vy = 0.0
            rows.append((t, vx, vy, float(moving.mean())))
        prev, prev_t = cur, t
    cap.release()
    if len(rows) < 5:
        return None
    arr = np.array(rows)
    return {"t": arr[:, 0], "vx": arr[:, 1], "vy": arr[:, 2], "area": arr[:, 3],
            "speed": np.hypot(arr[:, 1], arr[:, 2])}


def video_features(meta: dict, track: dict, slam: float) -> dict:
    f: dict[str, float] = {}
    t, vx, vy, sp, area = track["t"], track["vx"], track["vy"], track["speed"], track["area"]

    shake = (t >= meta["t_start"]) & (t < slam - 0.15) & (area > 0.01)
    if shake.sum() > 5:
        ts = t[shake]
        f["video_shake_dur"] = float(slam - ts[0])
        f["video_shake_speed_rms"] = float(np.sqrt(np.mean(sp[shake] ** 2)))
        f["video_shake_area"] = float(area[shake].mean())
        main = vx if np.var(vx[shake]) >= np.var(vy[shake]) else vy  # the axis the hand shakes along
        f["video_shake_freq"] = dominant_freq(ts, main[shake])
        sign = np.sign(main[shake])
        f["video_shake_reversals"] = float(np.sum(sign[1:] * sign[:-1] < 0) / max(ts[-1] - ts[0], 1e-3))

    pre = (t >= slam - 0.4) & (t < slam)  # the last swing before the slam
    if pre.sum() >= 2:
        mx, my = float(vx[pre].mean()), float(vy[pre].mean())
        f["video_pre_vx"], f["video_pre_vy"] = mx, my
        f["video_pre_speed"] = float(sp[pre].mean())
        ang = np.arctan2(my, mx)
        f["video_pre_dir_cos"], f["video_pre_dir_sin"] = float(np.cos(ang)), float(np.sin(ang))
        last = np.where(pre)[0][-1]
        f["video_last_vx"], f["video_last_vy"] = float(vx[last]), float(vy[last])

    before = (t >= slam - 0.15) & (t < slam)
    after = (t > slam + 0.05) & (t < slam + 0.25)
    if before.any() and after.any():
        f["video_slam_decel"] = float(sp[before].max() - sp[after].mean())

    post = (t > slam + 0.1) & (t < slam + 1.0)  # cup wobble / hand still on the cup
    if post.any():
        f["video_post_area"] = float(area[post].mean())
        f["video_post_speed"] = float(sp[post].mean())
    return f


# ----------------------------------------------------------------------------- entry points
def compute(trial: Path) -> dict:
    meta = load_meta(trial)
    audio, sr = (read_wav(trial / "audio.wav") if (trial / "audio.wav").exists() else (None, None))
    track = video_track(trial)
    slam, src = find_slam(meta, audio, sr, track)

    f: dict[str, float] = {"meta_level": float(LEVELS.index(meta.get("level", "medium")))}
    start = meta.get("start_face")
    for face in FACES:
        f[f"start_is_{face}"] = float(start == face) if start in FACES else float("nan")
    if audio is not None and len(audio):
        f.update(audio_features(meta, audio, sr, slam))
    if track is not None:
        f.update(video_features(meta, track, slam))
    f["_slam_from_" + src] = 1.0  # bookkeeping, not used as a feature
    return f


def get_features(trial: Path, refresh: bool = False) -> dict:
    """Cached compute(): features.json is rebuilt when the trial or this code version changes."""
    cache = trial / "features.json"
    sources = [p for p in trial.iterdir() if p.name != "features.json"]
    if cache.exists() and not refresh:
        data = json.loads(cache.read_text())
        if data.get("version") == FEATURES_VERSION and cache.stat().st_mtime >= max(p.stat().st_mtime for p in sources):
            return data["features"]
    feats = compute(trial)
    cache.write_text(json.dumps({"version": FEATURES_VERSION, "features": feats}, allow_nan=True))
    return feats


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python features.py data/trials/0001")
    for k, v in compute(Path(sys.argv[1])).items():
        if not k.startswith("audio_mel_"):
            print(f"{k:28s} {v:.4g}")
