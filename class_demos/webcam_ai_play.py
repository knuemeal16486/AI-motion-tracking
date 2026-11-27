#!/usr/bin/env python3
"""Webcam AI Play: classroom demos with YOLOv8 (runs offline after setup).

Keys
  1 Object hunt    2 Skeleton    3 Pose copy    4 Squat race
  5 Hand vote      6 Pixels      F fullscreen   M mirror   Q / Esc quit
Each mode shows its own keys at the bottom of the screen.
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"
WINDOW = "Webcam AI Play"
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Colours (BGR)
YELLOW = (24, 197, 245)
NAVY = (61, 33, 20)
PAPER = (239, 248, 251)
GREEN = (90, 190, 60)
GRAY = (160, 160, 160)
RED = (70, 70, 225)
BLUE = (230, 160, 40)

# Objects for the hunt. All are COCO classes that yolov8n.pt knows.
HUNT_TARGETS = ["bottle", "cup", "cell phone", "book", "backpack", "banana", "scissors", "spoon"]

# COCO keypoints: 0 nose, 1-4 eyes/ears, 5/6 shoulders, 7/8 elbows, 9/10 wrists,
# 11/12 hips, 13/14 knees, 15/16 ankles (odd = person's left).
SKELETON = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16), (0, 1), (0, 2), (1, 3), (2, 4)]
KP_CONF = 0.5


# ----------------------------------------------------------------------------- helpers
def pick_device() -> str:
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "0"
    except Exception:
        pass
    return "cpu"


def load_model(name: str) -> YOLO:
    """Load a model from class_demos/models, downloading it there the first time."""
    MODELS_DIR.mkdir(exist_ok=True)
    path = MODELS_DIR / name
    if not path.exists():
        YOLO(name)  # downloads into the current folder
        if Path(name).exists():
            shutil.move(name, path)
    return YOLO(str(path) if path.exists() else name)


def text(img, msg, org, scale=1.0, fg=NAVY, bg=YELLOW, thick=2, pad=10):
    """Draw text on a filled box. Returns the box's bottom-right corner."""
    (w, h), base = cv2.getTextSize(msg, FONT, scale, thick)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x, y), (x + w + 2 * pad, y + h + base + 2 * pad), bg, -1)
    cv2.putText(img, msg, (x + pad, y + pad + h), FONT, scale, fg, thick, cv2.LINE_AA)
    return x + w + 2 * pad, y + h + base + 2 * pad


def text_center(img, msg, y, scale, fg=NAVY, bg=YELLOW, thick=3, pad=16):
    (w, _), _ = cv2.getTextSize(msg, FONT, scale, thick)
    text(img, msg, ((img.shape[1] - w) // 2 - pad, y), scale, fg, bg, thick, pad)


def joint_angle(a, b, c) -> float:
    """Angle at b (degrees) between b->a and b->c."""
    ba, bc = a - b, c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def people(result):
    """List of (keypoints xy [17,2], confidences [17], box xyxy) for each person."""
    kps = result.keypoints
    if kps is None or kps.xy is None or len(kps.xy) == 0:
        return []
    xy = kps.xy.cpu().numpy()
    conf = kps.conf.cpu().numpy() if kps.conf is not None else np.ones(xy.shape[:2])
    boxes = result.boxes.xyxy.cpu().numpy()
    return list(zip(xy, conf, boxes))


def draw_skeleton(img, xy, conf, line=(230, 200, 140), dot=YELLOW, thick=6, radius=9):
    for a, b in SKELETON:
        if conf[a] >= KP_CONF and conf[b] >= KP_CONF:
            cv2.line(img, tuple(map(int, xy[a])), tuple(map(int, xy[b])), line, thick, cv2.LINE_AA)
    for i in range(17):
        if conf[i] >= KP_CONF:
            cv2.circle(img, tuple(map(int, xy[i])), radius, dot, -1, cv2.LINE_AA)


# ----------------------------------------------------------------------------- modes
class Mode:
    title = ""
    help = ""
    model = None  # "det" | "pose" | None
    imgsz = 640

    def __init__(self, app):
        self.app = app

    def process(self, frame):
        return frame

    def on_key(self, key):
        pass


class ObjectHunt(Mode):
    title = "1 Object hunt: find it fast!"
    help = "SPACE next object"
    model = "det"

    def __init__(self, app):
        super().__init__(app)
        self.target = None
        self.next_target()

    def next_target(self):
        choices = [t for t in HUNT_TARGETS if t != self.target]
        self.target = random.choice(choices)
        self.start, self.found_at, self.streak = time.time(), None, 0

    def process(self, frame):
        r = self.app.infer("det", frame, conf=0.35)
        out = r.plot(line_width=3)
        names = [r.names[int(c)] for c in r.boxes.cls.cpu().numpy()]
        confs = r.boxes.conf.cpu().numpy()
        seen = any(n == self.target and c >= 0.5 for n, c in zip(names, confs))
        self.streak = self.streak + 1 if seen else 0
        if self.found_at is None and self.streak >= 3:  # 3 frames in a row = really found
            self.found_at = time.time()
        s = self.app.scale
        if self.found_at is None:
            text_center(out, f"Find: {self.target.upper()}!   {time.time() - self.start:4.1f} s", int(70 * s), 1.6 * s)
        else:
            text_center(out, f"FOUND! {self.target} in {self.found_at - self.start:.1f} s", int(70 * s), 1.6 * s,
                        fg=PAPER, bg=GREEN)
        text(out, f"Objects on screen: {len(names)}", (20 * s, out.shape[0] - 120 * s), 0.9 * s)
        return out

    def on_key(self, key):
        if key == ord(" "):
            self.next_target()


class Skeleton(Mode):
    title = "2 Skeleton: AI follows your body"
    help = "B dots only (17 dots)"
    model = "pose"

    def __init__(self, app):
        super().__init__(app)
        self.dots_only = False

    def process(self, frame):
        r = self.app.infer("pose", frame)
        out = np.full_like(frame, NAVY) if self.dots_only else frame.copy()
        s = self.app.scale
        ppl = people(r)
        for xy, conf, _ in ppl:
            draw_skeleton(out, xy, conf, thick=int(6 * s), radius=int(10 * s))
        if self.dots_only and ppl:
            xy, conf, _ = ppl[0]
            wrists = [i for i in (9, 10) if conf[i] >= KP_CONF]
            if wrists:
                i = min(wrists, key=lambda k: xy[k][1])  # the higher hand
                x, y = map(int, xy[i])
                cv2.circle(out, (x, y), int(18 * s), BLUE, -1, cv2.LINE_AA)
                text(out, f"Hand: x = {x}, y = {y}", (x + 24 * s, y - 24 * s), 1.0 * s)
            text(out, "AI sees you as 17 dots", (20 * s, 90 * s), 1.2 * s)
        return out

    def on_key(self, key):
        if key == ord("b"):
            self.dots_only = not self.dots_only


# Target poses in screen coordinates (x to the right, y down; shoulder width = 1).
# L/R mean screen-left / screen-right, so mirroring never mixes them up.
BASE = {"L_sho": (-0.5, 0), "R_sho": (0.5, 0), "L_hip": (-0.35, 1.6), "R_hip": (0.35, 1.6),
        "L_kne": (-0.35, 2.6), "R_kne": (0.35, 2.6), "L_ank": (-0.35, 3.6), "R_ank": (0.35, 3.6),
        "L_elb": (-0.6, 0.8), "R_elb": (0.6, 0.8), "L_wri": (-0.65, 1.6), "R_wri": (0.65, 1.6)}
POSES = {
    "T-pose": {"L_elb": (-1.3, 0), "R_elb": (1.3, 0), "L_wri": (-2.1, 0), "R_wri": (2.1, 0)},
    "Hands up": {"L_elb": (-0.7, -0.8), "R_elb": (0.7, -0.8), "L_wri": (-0.8, -1.6), "R_wri": (0.8, -1.6)},
    "One arm up": {"R_elb": (0.6, -0.8), "R_wri": (0.7, -1.6)},
    "Star jump": {"L_elb": (-1.1, -0.6), "R_elb": (1.1, -0.6), "L_wri": (-1.7, -1.2), "R_wri": (1.7, -1.2),
                  "L_kne": (-0.75, 2.5), "R_kne": (0.75, 2.5), "L_ank": (-1.1, 3.4), "R_ank": (1.1, 3.4)},
    "Hands on hips": {"L_elb": (-1.1, 0.8), "R_elb": (1.1, 0.8), "L_wri": (-0.5, 1.5), "R_wri": (0.5, 1.5)},
}
SEGMENTS = [("sho", "elb"), ("elb", "wri"), ("hip", "kne"), ("kne", "ank")]
PAIRS = {"sho": (5, 6), "elb": (7, 8), "wri": (9, 10), "hip": (11, 12), "kne": (13, 14), "ank": (15, 16)}


def pose_points(name):
    pts = dict(BASE)
    pts.update(POSES[name])
    return {k: np.array(v, dtype=float) for k, v in pts.items()}


def person_points(xy, conf):
    """Model keypoints renamed to screen sides (L = smaller x)."""
    left_first = xy[5][0] <= xy[6][0]
    pts = {}
    for part, (a, b) in PAIRS.items():
        l, r = (a, b) if left_first else (b, a)
        pts[f"L_{part}"] = (xy[l], conf[l])
        pts[f"R_{part}"] = (xy[r], conf[r])
    return pts


def pose_segments(name):
    """Arms always count; legs count only when the pose changes them (standing legs would give free points)."""
    legs = any(k[2:] in ("kne", "ank") for k in POSES[name])
    return SEGMENTS if legs else SEGMENTS[:2]


def pose_score(target, pts, segments=SEGMENTS) -> float:
    total = 0.0
    for side in "LR":
        for a, b in segments:
            (pa, ca), (pb, cb) = pts[f"{side}_{a}"], pts[f"{side}_{b}"]
            if ca < 0.4 or cb < 0.4:
                continue  # a missing joint scores 0
            v = pb - pa
            t = target[f"{side}_{b}"] - target[f"{side}_{a}"]
            cos = np.dot(v, t) / (np.linalg.norm(v) * np.linalg.norm(t) + 1e-6)
            angle = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
            total += max(0.0, 1.0 - angle / 90.0)  # same direction = 1, 45 deg off = 0.5, 90 deg = 0
    return 100.0 * total / (2 * len(segments))


def draw_target(img, target, box):
    x0, y0, w, h = box
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), NAVY, -1)
    pts = np.array(list(target.values()))
    lo, hi = pts.min(0) - [0, 0.9], pts.max(0)
    k = 0.8 * min(w / (hi[0] - lo[0] + 1e-6), h / (hi[1] - lo[1] + 1e-6))
    off = np.array([x0 + w / 2, y0 + h * 0.1]) - np.array([(lo[0] + hi[0]) / 2, lo[1]]) * k
    P = {n: tuple((p * k + off).astype(int)) for n, p in target.items()}
    head = (int((P["L_sho"][0] + P["R_sho"][0]) / 2), int(P["L_sho"][1] - 0.55 * k))
    cv2.circle(img, head, int(0.3 * k), YELLOW, -1, cv2.LINE_AA)
    lines = [("L_sho", "R_sho"), ("L_hip", "R_hip"), ("L_sho", "L_hip"), ("R_sho", "R_hip")]
    lines += [(f"{s}_{a}", f"{s}_{b}") for s in "LR" for a, b in SEGMENTS]
    for a, b in lines:
        cv2.line(img, P[a], P[b], YELLOW, max(3, int(0.12 * k)), cv2.LINE_AA)


class PoseCopy(Mode):
    title = "3 Pose copy: match the pose!"
    help = "SPACE next pose   R reset best"
    model = "pose"

    def __init__(self, app):
        super().__init__(app)
        self.names = list(POSES)
        self.i = 0
        self.best = 0.0
        self.smooth = 0.0

    def process(self, frame):
        r = self.app.infer("pose", frame)
        out = frame.copy()
        s = self.app.scale
        name = self.names[self.i]
        target = pose_points(name)
        ppl = people(r)
        score = 0.0
        if ppl:
            # the biggest (closest) person plays
            xy, conf, _ = max(ppl, key=lambda p: (p[2][2] - p[2][0]) * (p[2][3] - p[2][1]))
            draw_skeleton(out, xy, conf, thick=int(5 * s), radius=int(8 * s))
            score = pose_score(target, person_points(xy, conf), pose_segments(name))
        self.smooth = 0.7 * self.smooth + 0.3 * score
        self.best = max(self.best, self.smooth)
        H, W = out.shape[:2]
        pw, ph = int(W * 0.24), int(H * 0.55)
        draw_target(out, target, (W - pw - int(20 * s), int(90 * s), pw, ph))
        text(out, f"Copy: {name}", (W - pw - int(20 * s), int(100 * s) + ph), 1.0 * s)
        colour = GREEN if self.smooth >= 80 else (YELLOW if self.smooth >= 60 else RED)
        fg = PAPER if colour != YELLOW else NAVY
        text(out, f"Score {self.smooth:3.0f}", (20 * s, 90 * s), 2.0 * s, fg=fg, bg=colour, thick=4)
        text(out, f"Best {self.best:3.0f}", (20 * s, 200 * s), 1.1 * s)
        if self.smooth >= 80:
            text(out, "Great!", (20 * s, 280 * s), 1.4 * s, fg=PAPER, bg=GREEN, thick=3)
        return out

    def on_key(self, key):
        if key == ord(" "):
            self.i = (self.i + 1) % len(self.names)
            self.best = self.smooth = 0.0
        elif key == ord("r"):
            self.best = 0.0


class SquatRace(Mode):
    title = "4 Squat race: first to the goal wins!"
    help = "R reset   + / - change goal"
    model = "pose"
    DOWN, UP = 100.0, 160.0  # knee angle: below DOWN = squat, above UP = standing

    def __init__(self, app):
        super().__init__(app)
        self.goal = 10
        self.reset()

    def reset(self):
        self.count = [0, 0]
        self.down = [False, False]
        self.ema = [None, None]
        self.winner = None

    @staticmethod
    def knee(xy, conf):
        angles = [joint_angle(xy[h], xy[k], xy[a])
                  for h, k, a in ((11, 13, 15), (12, 14, 16))
                  if min(conf[h], conf[k], conf[a]) >= KP_CONF]
        return float(np.mean(angles)) if angles else None

    def process(self, frame):
        r = self.app.infer("pose", frame)
        out = frame.copy()
        s = self.app.scale
        # up to 2 players, ordered left to right on the screen
        ppl = sorted(people(r), key=lambda p: (p[2][2] - p[2][0]) * (p[2][3] - p[2][1]), reverse=True)[:2]
        ppl.sort(key=lambda p: p[2][0])
        for i, (xy, conf, box) in enumerate(ppl):
            draw_skeleton(out, xy, conf, thick=int(5 * s), radius=int(8 * s))
            a = self.knee(xy, conf)
            if a is not None and self.winner is None:
                self.ema[i] = a if self.ema[i] is None else 0.6 * self.ema[i] + 0.4 * a
                if self.ema[i] < self.DOWN and not self.down[i]:
                    self.down[i] = True
                elif self.ema[i] > self.UP and self.down[i]:
                    self.down[i] = False
                    self.count[i] += 1
                    if self.count[i] >= self.goal:
                        self.winner = i
            x1, y1 = int(box[0]), int(box[1])
            label = f"P{i + 1}: {self.count[i]}"
            text(out, label, (x1, max(0, y1 - 110 * s)), 2.2 * s, thick=5)
            if a is not None:
                state = "DOWN" if self.down[i] else "UP"
                text(out, f"knee {a:3.0f} deg  {state}", (x1, max(0, y1 - 30 * s)), 0.8 * s, fg=PAPER, bg=NAVY)
        text(out, f"Goal: {self.goal} squats   (half squats do not count)", (20 * s, 90 * s), 0.9 * s)
        if self.winner is not None:
            text_center(out, f"PLAYER {self.winner + 1} WINS!", int(out.shape[0] * 0.42), 2.4 * s,
                        fg=PAPER, bg=GREEN, thick=5)
        return out

    def on_key(self, key):
        if key == ord("r"):
            self.reset()
        elif key in (ord("+"), ord("=")):
            self.goal += 1
        elif key in (ord("-"), ord("_")):
            self.goal = max(1, self.goal - 1)


class HandVote(Mode):
    title = "5 Hand vote: AI counts raised hands"
    help = "SPACE freeze / unfreeze result"
    model = "pose"
    imgsz = 960  # a bigger picture finds people further away

    def __init__(self, app):
        super().__init__(app)
        self.frozen = None

    @staticmethod
    def raised(xy, conf) -> bool:
        if min(conf[5], conf[6]) < KP_CONF:
            return False
        width = abs(xy[5][0] - xy[6][0]) + 1e-6
        line = xy[0][1] if conf[0] >= KP_CONF else (xy[5][1] + xy[6][1]) / 2 - 0.5 * width
        return any(conf[w] >= 0.4 and xy[w][1] < line for w in (9, 10))  # a wrist above the head

    def process(self, frame):
        s = self.app.scale
        if self.frozen is not None:
            out, up, total = self.frozen
            out = out.copy()
            text_center(out, f"RESULT: {up} of {total} raised their hand", int(out.shape[0] * 0.45), 1.6 * s,
                        fg=PAPER, bg=GREEN, thick=4)
            return out
        r = self.app.infer("pose", frame, imgsz=self.imgsz)
        out = frame.copy()
        ppl = people(r)
        up = 0
        for xy, conf, box in ppl:
            yes = self.raised(xy, conf)
            up += yes
            colour = GREEN if yes else GRAY
            cv2.rectangle(out, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), colour, int(5 * s))
            if yes:
                text(out, "YES", (box[0], box[1]), 0.9 * s, fg=PAPER, bg=GREEN)
        text(out, f"Hands up: {up} / {len(ppl)}", (20 * s, 90 * s), 1.8 * s, thick=4)
        self.last = (out, up, len(ppl))
        return out

    def on_key(self, key):
        if key == ord(" "):
            self.frozen = None if self.frozen is not None else getattr(self, "last", None)


class Pixels(Mode):
    title = "6 Pixels: a computer sees only numbers"
    help = "Click or W/A/S/D to move the magnifier"
    N = 10  # 10 x 10 pixels in the magnifier

    def __init__(self, app):
        super().__init__(app)
        self.pos = None

    def process(self, frame):
        s = self.app.scale
        H, W = frame.shape[:2]
        if self.pos is None:
            self.pos = [W // 2, H // 2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        out = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        n = self.N
        x = int(np.clip(self.pos[0] - n // 2, 0, W - n))
        y = int(np.clip(self.pos[1] - n // 2, 0, H - n))
        cv2.rectangle(out, (x - 2, y - 2), (x + n + 1, y + n + 1), YELLOW, 2)
        patch = gray[y:y + n, x:x + n]
        side = int(min(H * 0.8, W * 0.48))
        cell = side // n
        x0, y0 = W - side - int(20 * s), (H - side) // 2
        cv2.line(out, (x + n, y), (x0, y0), YELLOW, 2, cv2.LINE_AA)
        cv2.line(out, (x + n, y + n), (x0, y0 + cell * n), YELLOW, 2, cv2.LINE_AA)
        for j in range(n):
            for i in range(n):
                v = int(patch[j, i])
                p1 = (x0 + i * cell, y0 + j * cell)
                cv2.rectangle(out, p1, (p1[0] + cell - 2, p1[1] + cell - 2), (v, v, v), -1)
                fg = NAVY if v > 140 else PAPER
                (tw, th), _ = cv2.getTextSize(str(v), FONT, cell / 90, 2)
                cv2.putText(out, str(v), (p1[0] + (cell - tw) // 2, p1[1] + (cell + th) // 2), FONT, cell / 90, fg, 2,
                            cv2.LINE_AA)
        text(out, "0 = black   255 = white", (20 * s, 90 * s), 1.0 * s)
        return out

    def on_key(self, key):
        step = 10
        moves = {ord("w"): (0, -step), ord("s"): (0, step), ord("a"): (-step, 0), ord("d"): (step, 0)}
        if key in moves and self.pos is not None:
            self.pos[0] += moves[key][0]
            self.pos[1] += moves[key][1]

    def on_mouse(self, x, y):
        self.pos = [x, y]


MODES = [ObjectHunt, Skeleton, PoseCopy, SquatRace, HandVote, Pixels]
MENU = "1 Hunt  2 Skeleton  3 Pose copy  4 Squats  5 Vote  6 Pixels  |  F full screen  M mirror  Q quit"


# ----------------------------------------------------------------------------- app
class App:
    def __init__(self, args):
        self.args = args
        self.device = pick_device()
        print(f"[info] device: {self.device}")
        self.models = {"det": load_model("yolov8n.pt"), "pose": load_model("yolov8n-pose.pt")}
        self.mirror = not args.no_mirror
        self.fullscreen = False
        self.scale = 1.0
        self.modes = {}
        self.mode = self.get_mode(args.mode - 1)

    def get_mode(self, i):
        cls = MODES[i]
        if cls not in self.modes:
            self.modes[cls] = cls(self)
        return self.modes[cls]

    def infer(self, kind, frame, conf=0.4, imgsz=None):
        return self.models[kind].predict(frame, device=self.device, conf=conf, verbose=False,
                                         imgsz=imgsz or 640)[0]

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and hasattr(self.mode, "on_mouse"):
            self.mode.on_mouse(x, y)

    def frames(self):
        if self.args.image:
            img = cv2.imread(self.args.image)
            if img is None:
                sys.exit(f"Cannot read image: {self.args.image}")
            while True:
                yield img.copy()
        cap = cv2.VideoCapture(self.args.camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.args.height)
        if not cap.isOpened():
            sys.exit("Cannot open the webcam. On macOS, allow camera access for Terminal / VS Code "
                     "(System Settings > Privacy & Security > Camera), then try again.")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
        cap.release()

    def run(self):
        if not self.args.save:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.setMouseCallback(WINDOW, self.on_mouse)
        last = time.time()
        fps = 0.0
        for frame in self.frames():
            if self.mirror and not self.args.image:
                frame = cv2.flip(frame, 1)
            self.scale = frame.shape[0] / 720
            out = self.mode.process(frame)
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
            last = now
            s = self.scale
            text(out, self.mode.title, (0, 0), 1.0 * s, fg=PAPER, bg=NAVY)
            text(out, f"{fps:4.1f} fps", (out.shape[1] - 170 * s, 0), 0.7 * s, fg=PAPER, bg=NAVY)
            text(out, f"{self.mode.help}   |   {MENU}", (0, out.shape[0] - 46 * s), 0.6 * s, fg=PAPER, bg=NAVY)
            if self.args.save:
                cv2.imwrite(self.args.save, out)
                print(f"[ok] saved {self.args.save}")
                return
            cv2.imshow(WINDOW, out)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if ord("1") <= key <= ord(str(len(MODES))):
                self.mode = self.get_mode(key - ord("1"))
            elif key == ord("f"):
                self.fullscreen = not self.fullscreen
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL)
            elif key == ord("m"):
                self.mirror = not self.mirror
            elif key != 255:
                self.mode.on_key(key)
        cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    p.add_argument("--mode", type=int, default=1, choices=range(1, len(MODES) + 1), help="mode to start in")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--no-mirror", action="store_true", help="do not flip the picture like a mirror")
    p.add_argument("--download", action="store_true", help="download the models for offline use, then exit")
    p.add_argument("--image", help="use a still image instead of the webcam (for testing)")
    p.add_argument("--save", help="with --image: save one processed frame to this file and exit")
    args = p.parse_args()
    if args.download:
        for name in ("yolov8n.pt", "yolov8n-pose.pt"):
            load_model(name)
        print(f"[ok] models saved in {MODELS_DIR}")
        return
    App(args).run()


if __name__ == "__main__":
    main()
