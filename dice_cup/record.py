#!/usr/bin/env python3
"""Record dice-cup trials: microphone + cup IMU (+ optional cup video), labelled by a top camera.

Per trial
  READY      die on the table, top camera reads the start face
  SPACE  ->  RECORDING   cover the die with the cup, shake, slam the cup down
  SPACE  ->  REVEAL      lift the cup, top camera reads the result
  ENTER  save with the camera's reading    1-6  save with that face    X  discard

Any time: L cycle shake level, R select the reading area, Q / Esc quit.

  python record.py --list-audio
  python record.py --camera 0 --audio-device 2 --level weak
  python record.py --serial /dev/cu.usbserial-0001      # IMU over USB instead of Wi-Fi
"""
from __future__ import annotations

import argparse
import shutil
import threading
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from common import DEFAULT_DATA, FACES, LEVELS, list_trials, load_meta, new_trial_dir, save_imu, save_meta, write_wav
from die_reader import DieReader
from imu_link import ImuReceiver

WINDOW = "Dice cup recorder"
FONT = cv2.FONT_HERSHEY_SIMPLEX
YELLOW, NAVY, GREEN, RED, GRAY = (24, 197, 245), (61, 33, 20), (90, 190, 60), (70, 70, 225), (170, 170, 170)


class AudioRecorder:
    """Keeps the input stream open; record() / stop() only toggle capture, so no start-up delay."""

    def __init__(self, sr: int, device):
        import sounddevice as sd

        self.sr = sr
        self.blocks: list[np.ndarray] = []
        self.t0: float | None = None
        self.level = 0.0
        self.capturing = False
        self.stream = sd.InputStream(samplerate=sr, channels=1, dtype="float32", device=device, callback=self._cb)
        self.stream.start()

    def _cb(self, indata, frames, tinfo, status) -> None:
        now = time.monotonic()
        x = indata[:, 0].copy()
        self.level = float(np.sqrt(np.mean(x ** 2)))
        if not self.capturing:
            return
        if self.t0 is None:
            adc = getattr(tinfo, "inputBufferAdcTime", 0.0)
            cur = getattr(tinfo, "currentTime", 0.0)
            # Map the ADC timestamp of this block onto time.monotonic(); fall back to arrival time.
            self.t0 = now - (cur - adc) if adc and cur else now - frames / self.sr
        self.blocks.append(x)

    def record(self) -> None:
        self.blocks, self.t0, self.capturing = [], None, True

    def stop(self) -> tuple[float | None, np.ndarray]:
        self.capturing = False
        return self.t0, (np.concatenate(self.blocks) if self.blocks else np.zeros(0, np.float32))

    def close(self) -> None:
        self.stream.stop()
        self.stream.close()


class CupCamera:
    """Optional second camera filming the cup; frames are written only while recording."""

    def __init__(self, index: int):
        self.cap = cv2.VideoCapture(index)
        self.cap.set(cv2.CAP_PROP_FPS, 60)
        self.latest: np.ndarray | None = None
        self.writer = None
        self.times: list[float] = []
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while self.running:
            ok, frame = self.cap.read()
            t = time.monotonic()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.latest = frame
                if self.writer is not None:
                    self.writer.write(frame)
                    self.times.append(t)

    def record(self, trial: Path) -> None:
        with self.lock:
            frame = self.latest
            if frame is None:
                return
            h, w = frame.shape[:2]
            fps = self.cap.get(cv2.CAP_PROP_FPS) or 30
            self.writer = cv2.VideoWriter(str(trial / "cup_video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            self.times = []

    def stop(self, trial: Path) -> None:
        with self.lock:
            if self.writer is None:
                return
            self.writer.release()
            self.writer = None
            np.savetxt(trial / "cup_frames.csv", np.array(self.times), fmt="%.6f")

    def close(self) -> None:
        self.running = False
        self.cap.release()


def put(img, msg, y, color=NAVY, scale=0.6, x=16, thick=1):
    cv2.putText(img, msg, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--camera", type=int, default=0, help="top-down camera that reads the die")
    p.add_argument("--no-camera", action="store_true", help="enter every result with keys 1-6")
    p.add_argument("--cup-camera", type=int, default=None, help="optional camera filming the cup")
    p.add_argument("--audio-device", default=None, help="input name or index (see --list-audio)")
    p.add_argument("--list-audio", action="store_true")
    p.add_argument("--sr", type=int, default=48000)
    p.add_argument("--no-audio", action="store_true")
    p.add_argument("--udp", type=int, default=4210)
    p.add_argument("--serial", default=None, help="read the IMU from this serial port instead of UDP")
    p.add_argument("--no-imu", action="store_true")
    p.add_argument("--level", choices=LEVELS, default="medium")
    p.add_argument("--max-seconds", type=float, default=15.0, help="stop recording automatically after this")
    p.add_argument("--target", type=int, default=800, help="trial goal shown on screen")
    a = p.parse_args()

    if a.list_audio:
        import sounddevice as sd
        print(sd.query_devices())
        return

    data = Path(a.data)
    device = int(a.audio_device) if a.audio_device and a.audio_device.isdigit() else a.audio_device
    audio = None if a.no_audio else AudioRecorder(a.sr, device)
    imu = None if a.no_imu else ImuReceiver(udp_port=a.udp, serial_port=a.serial).start()
    cam = None if a.no_camera else cv2.VideoCapture(a.camera)
    cupcam = CupCamera(a.cup_camera) if a.cup_camera is not None else None
    reader = DieReader()

    counts = Counter(load_meta(d).get("level", "medium") for d in list_trials(data)
                     if load_meta(d).get("result_face") in FACES)
    level = a.level
    state = "ready"
    trial: Path | None = None
    pending: dict = {}
    msg, msg_color = "", NAVY

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        while True:
            frame = None
            if cam is not None:
                ok, frame = cam.read()
                if not ok:
                    frame = None
            if frame is None:
                frame = np.full((480, 640, 3), 40, np.uint8)
                face = None
            else:
                face, frame = reader.update(frame)

            now = time.monotonic()
            if state == "recording" and now - pending["t_start"] > a.max_seconds:
                state, msg = "stop", "auto-stopped"

            # ---------------------------------------------------------------- stop recording
            if state == "stop":
                t_stop = time.monotonic()
                pending["t_stop"] = t_stop
                if audio:
                    pending["audio_t0"], pending["audio"] = audio.stop()
                if imu:
                    pending["imu"] = imu.get_between(pending["t_start"] - 0.2, t_stop + 0.1)
                if cupcam:
                    cupcam.stop(trial)
                reader.reset()
                state = "reveal"

            # ---------------------------------------------------------------- draw
            h = 540
            view = cv2.resize(frame, (int(frame.shape[1] * h / frame.shape[0]), h))
            panel = np.full((h, 440, 3), (239, 248, 251), np.uint8)
            title = {"ready": "READY", "recording": "RECORDING", "reveal": "REVEAL"}[state]
            put(panel, title, 40, RED if state == "recording" else NAVY, 1.1, thick=2)
            put(panel, f"level: {level}   (L)", 80)
            total = sum(counts.values())
            put(panel, f"saved: {total}/{a.target}  " + " ".join(f"{lv[0]}{counts[lv]}" for lv in LEVELS), 110)
            put(panel, f"camera reads: {face or '-'}", 150, GREEN if face else GRAY, 0.8, thick=2)
            if audio:
                lv = min(1.0, audio.level * 20)
                cv2.rectangle(panel, (16, 175), (16 + int(300 * lv), 190), GREEN, -1)
                put(panel, "mic", 188, NAVY, 0.5, x=325)
            if imu:
                s = imu.latest()
                txt = imu.error or (f"imu {imu.rate():.0f} Hz  |a| {np.linalg.norm(s[1:4]):.2f} g" if s is not None
                                    else "imu: no data")
                put(panel, txt, 215, RED if imu.error or s is None else NAVY, 0.5)
            if cupcam and cupcam.latest is not None:
                thumb = cv2.resize(cupcam.latest, (200, 150))
                panel[230:380, 220:420] = thumb
            y = 250
            if state == "ready":
                for line in ["start face: " + str(face or "not read"), "", "SPACE  start recording",
                             "R  reading area", "Q  quit"]:
                    put(panel, line, y)
                    y += 26
            elif state == "recording":
                put(panel, f"{now - pending['t_start']:.1f} s", y, RED, 1.0, thick=2)
                for line in ["cover, shake, slam", "SPACE  stop"]:
                    y += 32
                    put(panel, line, y)
            else:
                for line in ["lift the cup", f"ENTER  save as {face}" if face else "ENTER  (no reading yet)",
                             "1-6  save as that face", "X  discard"]:
                    put(panel, line, y)
                    y += 26
            if msg:
                put(panel, msg, h - 20, msg_color, 0.6, thick=2)
            cv2.imshow(WINDOW, np.hstack([view, panel]))

            # ---------------------------------------------------------------- keys
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("l") and state != "recording":
                level = LEVELS[(LEVELS.index(level) + 1) % len(LEVELS)]
            elif k == ord("r") and cam is not None and state != "recording":
                ok, raw = cam.read()
                if ok:
                    r = cv2.selectROI("select reading area", raw, False)
                    cv2.destroyWindow("select reading area")
                    reader.roi = tuple(int(v) for v in r) if r[2] and r[3] else None
                    reader.reset()
            elif k == ord(" ") and state == "ready":
                trial = new_trial_dir(data)
                pending = {"start_face": reader.stable, "t_start": time.monotonic()}
                if audio:
                    audio.record()
                if cupcam:
                    cupcam.record(trial)
                state, msg = "recording", ""
            elif k == ord(" ") and state == "recording":
                state = "stop"
            elif state == "reveal" and (k == 13 or ord("1") <= k <= ord("6")):
                manual = k != 13
                result = k - ord("0") if manual else reader.stable
                if result is None:
                    msg, msg_color = "no stable reading: press 1-6", RED
                    continue
                meta = {
                    "id": trial.name, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "level": level, "n_dice": 1,
                    "start_face": pending.get("start_face"), "result_face": int(result),
                    "label_source": "manual" if manual else "camera", "camera_face": reader.stable,
                    "t_start": pending["t_start"], "t_stop": pending["t_stop"], "channels": [],
                }
                if audio and pending.get("audio") is not None and len(pending["audio"]):
                    write_wav(trial / "audio.wav", pending["audio"], a.sr)
                    meta.update(audio_t0=pending["audio_t0"], audio_sr=a.sr)
                    meta["channels"].append("audio")
                if imu and len(pending.get("imu", [])):
                    save_imu(trial / "imu.csv", pending["imu"])
                    meta["channels"].append("imu")
                if (trial / "cup_video.mp4").exists():
                    meta["channels"].append("cup_video")
                save_meta(trial, meta)
                counts[level] += 1
                msg, msg_color = f"saved {trial.name}: {result}", GREEN
                state, trial, pending = "ready", None, {}
                reader.reset()
            elif k == ord("x") and state == "reveal":
                shutil.rmtree(trial, ignore_errors=True)
                msg, msg_color = "discarded", RED
                state, trial, pending = "ready", None, {}
                reader.reset()
    finally:
        if state in ("recording", "reveal") and trial is not None:
            shutil.rmtree(trial, ignore_errors=True)  # unsaved trial
        if audio:
            audio.close()
        if imu:
            imu.stop()
        if cupcam:
            cupcam.close()
        if cam is not None:
            cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
