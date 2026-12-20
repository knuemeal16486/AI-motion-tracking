#!/usr/bin/env python3
"""Receive the cup IMU stream (firmware/cup_imu) over UDP or USB serial.

Each sample is stamped on the Mac's time.monotonic() clock: ESP32 micros() plus an
offset estimated as the smallest (arrival - device time) seen in the last 10 s, so
Wi-Fi delay jitter does not shift samples.

Check the link:  python imu_link.py            (UDP port 4210)
                 python imu_link.py --serial /dev/cu.usbserial-0001
"""
from __future__ import annotations

import argparse
import socket
import threading
import time
from collections import deque

import numpy as np

from common import ACC_LSB_PER_G, GYRO_LSB_PER_DPS


class ImuReceiver:
    def __init__(self, udp_port: int | None = 4210, serial_port: str | None = None,
                 baud: int = 921600, keep_s: float = 60.0, offset_window_s: float = 10.0):
        self.udp_port, self.serial_port, self.baud = udp_port, serial_port, baud
        self.samples: deque = deque(maxlen=int(keep_s * 500))
        self.lock = threading.Lock()
        self.offset_window_s = offset_window_s
        self._cands: deque = deque()  # (arrival, arrival - device_s)
        self._last_us: int | None = None
        self._wrap = 0
        self._running = False
        self.error: str | None = None

    # ------------------------------------------------------------------ public
    def start(self) -> "ImuReceiver":
        self._running = True
        target = self._run_serial if self.serial_port else self._run_udp
        threading.Thread(target=target, daemon=True).start()
        return self

    def stop(self) -> None:
        self._running = False

    def get_between(self, t0: float, t1: float) -> np.ndarray:
        """Samples with t0 <= t <= t1 as (N, 7): t, ax, ay, az [g], gx, gy, gz [deg/s]."""
        with self.lock:
            rows = [s for s in self.samples if t0 <= s[0] <= t1]
        if not rows:
            return np.zeros((0, 7))
        arr = np.array(rows, dtype=float)
        arr[:, 1:4] /= ACC_LSB_PER_G
        arr[:, 4:7] /= GYRO_LSB_PER_DPS
        return arr

    def rate(self) -> float:
        """Samples received in the last second."""
        now = time.monotonic()
        with self.lock:
            return float(sum(1 for s in reversed(self.samples) if s[0] > now - 1.0)) if self.samples else 0.0

    def latest(self) -> np.ndarray | None:
        with self.lock:
            if not self.samples:
                return None
            s = np.array(self.samples[-1], dtype=float)
        s[1:4] /= ACC_LSB_PER_G
        s[4:7] /= GYRO_LSB_PER_DPS
        return s

    # ------------------------------------------------------------------ input
    def _run_udp(self) -> None:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("", self.udp_port))
            sock.settimeout(0.5)
        except OSError as e:
            self.error = f"UDP {self.udp_port}: {e}"
            return
        while self._running:
            try:
                data, _ = sock.recvfrom(8192)
            except socket.timeout:
                continue
            self._handle(data.decode("ascii", errors="ignore").splitlines(), time.monotonic())
        sock.close()

    def _run_serial(self) -> None:
        try:
            import serial  # pyserial
            ser = serial.Serial(self.serial_port, self.baud, timeout=0.5)
        except Exception as e:  # noqa: BLE001 - report any open failure in the UI
            self.error = f"serial {self.serial_port}: {e}"
            return
        while self._running:
            line = ser.readline()
            if line:
                self._handle([line.decode("ascii", errors="ignore")], time.monotonic())
        ser.close()

    def _handle(self, lines: list[str], arrival: float) -> None:
        parsed = []
        for line in lines:
            if not line.startswith("I,"):
                continue
            parts = line.strip().split(",")
            if len(parts) != 8:
                continue
            try:
                us = int(parts[1])
                vals = [int(p) for p in parts[2:]]
            except ValueError:
                continue
            if self._last_us is not None and us < self._last_us - (1 << 31):
                self._wrap += 1 << 32  # micros() wraps every ~71 min
            self._last_us = us
            parsed.append(((us + self._wrap) / 1e6, vals))
        if not parsed:
            return
        # Smallest recent (arrival - device time) = device clock + minimum transport delay.
        self._cands.append((arrival, arrival - parsed[-1][0]))
        while self._cands and self._cands[0][0] < arrival - self.offset_window_s:
            self._cands.popleft()
        offset = min(c for _, c in self._cands)
        with self.lock:
            for dev_s, vals in parsed:
                self.samples.append((dev_s + offset, *vals))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--udp", type=int, default=4210)
    p.add_argument("--serial", default=None, help="serial port instead of UDP")
    a = p.parse_args()
    rx = ImuReceiver(udp_port=a.udp, serial_port=a.serial).start()
    print("Waiting for samples... (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(0.5)
            if rx.error:
                print("ERROR:", rx.error)
                return
            s = rx.latest()
            if s is None:
                print("  no data yet")
                continue
            amag = float(np.linalg.norm(s[1:4]))
            print(f"  {rx.rate():5.0f} Hz | a = ({s[1]:+.2f}, {s[2]:+.2f}, {s[3]:+.2f}) g  |a| = {amag:.2f} g"
                  f" | gyro = ({s[4]:+7.1f}, {s[5]:+7.1f}, {s[6]:+7.1f}) deg/s")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
