#!/usr/bin/env python3
"""Read the top face of a die from a top-down camera (OpenCV only, no training).

Works best with a white die with dark (black or red) pips on a plain dark background,
camera straight above the table. The die is the bright square blob; its pips are the
round holes inside that blob.

Try it:  python die_reader.py              (webcam 0, R = select reading area)
         python die_reader.py --image die.jpg
"""
from __future__ import annotations

import argparse
from collections import Counter, deque

import cv2
import numpy as np


def find_dice(frame: np.ndarray) -> list[dict]:
    """All die-like blobs: [{'face': n, 'box': 4x2 points, 'pips': [(x, y)], 'area': a}]."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, hier = cv2.findContours(bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return []
    hier = hier[0]
    img_area = bw.shape[0] * bw.shape[1]
    dice = []
    for i, c in enumerate(contours):
        if hier[i][3] != -1:  # holes are handled with their parent
            continue
        area = cv2.contourArea(c)
        if not img_area * 0.002 < area < img_area * 0.5:
            continue
        rect = cv2.minAreaRect(c)
        w, h = rect[1]
        if min(w, h) == 0 or max(w, h) / min(w, h) > 1.5 or area / (w * h) < 0.6:
            continue
        face_area = w * h
        pips = []
        j = hier[i][2]  # first hole
        while j != -1:
            ha = cv2.contourArea(contours[j])
            per = cv2.arcLength(contours[j], True)
            if per > 0 and 0.004 * face_area < ha < 0.12 * face_area and 4 * np.pi * ha / per ** 2 > 0.55:
                m = cv2.moments(contours[j])
                if m["m00"]:
                    pips.append((m["m10"] / m["m00"], m["m01"] / m["m00"]))
            j = hier[j][0]
        if 1 <= len(pips) <= 6:
            dice.append({"face": len(pips), "box": cv2.boxPoints(rect), "pips": pips, "area": area})
    return dice


class DieReader:
    """Single-die reader with a vote over recent frames, so one bad frame does not count."""

    def __init__(self, history: int = 15, agree: int = 10):
        self.roi: tuple[int, int, int, int] | None = None  # x, y, w, h in frame pixels
        self.hist: deque = deque(maxlen=history)
        self.agree = agree

    def reset(self) -> None:
        self.hist.clear()

    @property
    def stable(self) -> int | None:
        votes = Counter(f for f in self.hist if f)
        if not votes:
            return None
        face, n = votes.most_common(1)[0]
        return face if n >= self.agree else None

    def update(self, frame: np.ndarray) -> tuple[int | None, np.ndarray]:
        """Returns (stable face or None, frame with the reading drawn on it)."""
        x0, y0 = 0, 0
        crop = frame
        if self.roi:
            x0, y0, w, h = self.roi
            crop = frame[y0:y0 + h, x0:x0 + w]
        dice = find_dice(crop) if crop.size else []
        best = max(dice, key=lambda d: d["area"]) if dice else None
        self.hist.append(best["face"] if best else None)

        out = frame.copy()
        if self.roi:
            cv2.rectangle(out, (x0, y0), (x0 + self.roi[2], y0 + self.roi[3]), (200, 200, 200), 1)
        for d in dice:
            col = (90, 190, 60) if d is best else (160, 160, 160)
            box = (d["box"] + (x0, y0)).astype(int)
            cv2.drawContours(out, [box], 0, col, 2)
            for px, py in d["pips"]:
                cv2.circle(out, (int(px + x0), int(py + y0)), 4, (24, 197, 245), -1)
            cx, cy = box.min(axis=0)
            cv2.putText(out, str(d["face"]), (int(cx), int(cy) - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)
        return self.stable, out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--image", default=None)
    a = p.parse_args()
    if a.image:
        img = cv2.imread(a.image)
        if img is None:
            raise SystemExit(f"cannot read {a.image}")
        print([d["face"] for d in find_dice(img)])
        return
    cap = cv2.VideoCapture(a.camera)
    reader = DieReader()
    while True:
        ok, frame = cap.read()
        if not ok:
            raise SystemExit("camera read failed")
        face, out = reader.update(frame)
        cv2.putText(out, f"face: {face or '-'}   R: area  Q: quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (24, 197, 245), 2)
        cv2.imshow("die reader", out)
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("r"):
            r = cv2.selectROI("die reader", frame, False)
            reader.roi = tuple(int(v) for v in r) if r[2] and r[3] else None
            reader.reset()


if __name__ == "__main__":
    main()
