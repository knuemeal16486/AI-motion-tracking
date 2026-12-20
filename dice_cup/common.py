"""Shared paths, file formats and small helpers for the dice-cup experiment.

One trial = one folder under <data>/trials/NNNN/ holding
  meta.json          labels and timing (all times are the Mac's time.monotonic() seconds)
  audio.wav          mono int16 microphone recording
  imu.csv            t, ax, ay, az (g), gx, gy, gz (deg/s) from the cup's MPU6050
  cup_video.mp4      optional second camera filming the cup
  cup_frames.csv     optional capture time of each video frame
  features.json      cache written by features.py
"""
from __future__ import annotations

import json
import os
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE / "data"
LEVELS = ["weak", "medium", "strong"]
FACES = [1, 2, 3, 4, 5, 6]

# MPU6050 set to +-16 g and +-2000 deg/s by firmware/cup_imu/cup_imu.ino
ACC_LSB_PER_G = 2048.0
GYRO_LSB_PER_DPS = 16.4
IMU_HEADER = "t,ax,ay,az,gx,gy,gz"


def opposite(face: int) -> int:
    """Opposite faces of a standard die add up to 7."""
    return 7 - face


def axis_of(face: int) -> int:
    """Which of the three face pairs (1-6, 2-5, 3-4) points up and down: 1, 2 or 3."""
    return min(face, 7 - face)


# ----------------------------------------------------------------------------- trials
def trials_dir(data: str | Path) -> Path:
    return Path(data) / "trials"


def list_trials(data: str | Path) -> list[Path]:
    root = trials_dir(data)
    if not root.exists():
        return []
    return sorted(d for d in root.iterdir() if (d / "meta.json").exists())


def new_trial_dir(data: str | Path) -> Path:
    root = trials_dir(data)
    root.mkdir(parents=True, exist_ok=True)
    ids = [int(d.name) for d in root.iterdir() if d.is_dir() and d.name.isdigit()]
    d = root / f"{(max(ids) + 1 if ids else 1):04d}"
    d.mkdir()
    return d


def load_meta(trial: Path) -> dict:
    return json.loads((trial / "meta.json").read_text(encoding="utf-8"))


def save_meta(trial: Path, meta: dict) -> None:
    tmp = trial / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, trial / "meta.json")


def is_labelled(meta: dict) -> bool:
    return meta.get("result_face") in FACES and not meta.get("discarded", False)


# ----------------------------------------------------------------------------- audio
def write_wav(path: Path, x: np.ndarray, sr: int) -> None:
    pcm = (np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sr))
        w.writeframes(pcm.tobytes())


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"{path}: only 16-bit WAV is supported")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


# ----------------------------------------------------------------------------- imu
def save_imu(path: Path, arr: np.ndarray) -> None:
    np.savetxt(path, arr, delimiter=",", header=IMU_HEADER, comments="", fmt="%.6f")


def load_imu(path: Path) -> np.ndarray | None:
    """(N, 7) array: t, ax, ay, az [g], gx, gy, gz [deg/s]. None if missing or empty."""
    if not path.exists():
        return None
    arr = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return arr if arr.size else None
