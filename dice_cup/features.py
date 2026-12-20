#!/usr/bin/env python3
"""Turn one recorded trial into a flat dict of numbers for analyze.py.

Groups (by name prefix)
  audio_  rattling during the shake, and the final impacts while the die settles
  imu_    how the cup was shaken, its last swing, the slam, and its tilt afterwards
  video_  motion energy of the optional cup camera
  start_  the face that was up before shaking (only to test "weak shake keeps the start face")
  meta_   shake level the operator chose

Everything is lined up on the slam: the moment the cup hits the table.

Print one trial:  python features.py data/trials/0001
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from common import FACES, LEVELS, load_imu, load_meta, read_wav

SLAM_G = 2.5            # |a| - 1 g above this counts as a hard impact on the cup
SETTLE_BEFORE = 0.25    # seconds of audio kept before the slam
SETTLE_AFTER = 1.25     # ... and after it, while the die stops
N_MELS = 32
N_CHUNKS = 4
FEATURES_VERSION = 2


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
def find_slam(meta: dict, imu: np.ndarray | None, audio: np.ndarray | None, sr: int | None) -> tuple[float, str]:
    """Time the cup hit the table: the last hard impact on the IMU, else the loudest audio moment."""
    t_start, t_stop = meta["t_start"], meta["t_stop"]
    if imu is not None and len(imu) > 10:
        t = imu[:, 0]
        dev = np.abs(np.linalg.norm(imu[:, 1:4], axis=1) - 1.0)
        inside = (t >= t_start) & (t <= t_stop)
        hard = np.where(inside & (dev > SLAM_G))[0]
        if len(hard):
            near = np.where(np.abs(t - t[hard[-1]]) < 0.05)[0]
            return float(t[near[np.argmax(dev[near])]]), "imu"
        if inside.any():
            idx = np.where(inside)[0]
            return float(t[idx[np.argmax(dev[idx])]]), "imu_max"
    if audio is not None and sr:
        env, fs = envelope(audio, sr)
        if len(env):
            return float(meta["audio_t0"] + (np.argmax(env) + 0.5) * fs), "audio"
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


def imu_features(meta: dict, imu: np.ndarray, slam: float) -> dict:
    f: dict[str, float] = {}
    t, a, g = imu[:, 0], imu[:, 1:4], imu[:, 4:7]
    amag = np.linalg.norm(a, axis=1)
    dev = np.abs(amag - 1.0)
    gmag = np.linalg.norm(g, axis=1)

    shake = (t >= meta["t_start"]) & (t < slam - 0.3)
    if shake.sum() > 10:
        f["imu_shake_dur"] = float(t[shake][-1] - t[shake][0])
        f["imu_shake_acc_rms"] = float(np.sqrt(np.mean(dev[shake] ** 2)))
        f["imu_shake_gyro_rms"] = float(np.sqrt(np.mean(gmag[shake] ** 2)))
        # |a| oscillates at twice the shake rate, so use the axis that moves most.
        main_axis = int(np.argmax(a[shake].var(axis=0)))
        f["imu_shake_freq"] = dominant_freq(t[shake], a[shake, main_axis])
        # Dice hitting the cup wall: sharp spikes on top of the slow hand motion.
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.002
        w = max(3, int(0.05 / dt))
        hp = np.abs(amag - np.convolve(amag, np.ones(w) / w, mode="same"))
        f["imu_shake_hits"] = float(len(peaks(hp[shake], dt, ratio=4.0, min_gap_s=0.02)))

    pre = (t >= slam - 0.5) & (t < slam - 0.02)  # the last swing before the slam
    if pre.sum() > 5:
        for k, name in enumerate("xyz"):
            f[f"imu_pre_a{name}"] = float(a[pre, k].mean())
            f[f"imu_pre_g{name}"] = float(g[pre, k].mean())
        f["imu_pre_gyro_rms"] = float(np.sqrt(np.mean(gmag[pre] ** 2)))

    near = np.abs(t - slam) < 0.05
    if near.any():
        f["imu_slam_peak"] = float(dev[near].max())

    jitter = (t > slam + 0.02) & (t < slam + 0.6)  # die settling, felt through the cup
    if jitter.sum() > 5:
        f["imu_post_jitter"] = float(np.std(amag[jitter]))
        f["imu_post_gyro_rms"] = float(np.sqrt(np.mean(gmag[jitter] ** 2)))

    rest = (t > slam + 0.3) & (t < slam + 1.0)
    if rest.sum() > 5:
        ax, ay, az = a[rest].mean(axis=0)
        f["imu_rest_roll"] = float(np.degrees(np.arctan2(ay, az)))
        f["imu_rest_pitch"] = float(np.degrees(np.arctan2(-ax, np.hypot(ay, az))))
    return f


def video_features(trial: Path, slam: float) -> dict:
    vid, ts_path = trial / "cup_video.mp4", trial / "cup_frames.csv"
    if not (vid.exists() and ts_path.exists()):
        return {}
    import cv2

    ts = np.loadtxt(ts_path, ndmin=1)
    cap = cv2.VideoCapture(str(vid))
    energy, prev = [], None
    for _ in range(len(ts)):
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.cvtColor(cv2.resize(frame, (160, 120)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        energy.append(0.0 if prev is None else float(np.mean(np.abs(small - prev))))
        prev = small
    cap.release()
    n = len(energy)
    if n < 5:
        return {}
    ts, e = ts[:n], np.array(energy)
    f: dict[str, float] = {}
    for name, m in {"shake": ts < slam - 0.3, "pre": (ts >= slam - 0.5) & (ts < slam),
                    "post": (ts > slam + 0.05) & (ts < slam + 1.0)}.items():
        f[f"video_motion_{name}"] = float(e[m].mean()) if m.any() else float("nan")
    return f


# ----------------------------------------------------------------------------- entry points
def compute(trial: Path) -> dict:
    meta = load_meta(trial)
    imu = load_imu(trial / "imu.csv")
    audio, sr = (read_wav(trial / "audio.wav") if (trial / "audio.wav").exists() else (None, None))
    slam, src = find_slam(meta, imu, audio, sr)

    f: dict[str, float] = {"meta_level": float(LEVELS.index(meta.get("level", "medium")))}
    start = meta.get("start_face")
    for face in FACES:
        f[f"start_is_{face}"] = float(start == face) if start in FACES else float("nan")
    if audio is not None and len(audio):
        f.update(audio_features(meta, audio, sr, slam))
    if imu is not None and len(imu) > 10:
        f.update(imu_features(meta, imu, slam))
    f.update(video_features(trial, slam))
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
