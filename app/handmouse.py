"""Hand Mouse: use your hand as the mouse, through the webcam."""
import atexit
import json
import os
import queue
import sys
import threading
import time
import traceback
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
DATA = os.path.join(os.environ.get("APPDATA", HERE), "HandMouse")
os.makedirs(DATA, exist_ok=True)
if sys.stdout is None or sys.stderr is None or "--log" in sys.argv:
    sys.stdout = sys.stderr = open(os.path.join(DATA, "log.txt"), "w", encoding="utf-8", buffering=1)

# The hand tracker's package also loads audio and plotting parts we don't ship.
for _name in ("sounddevice", "matplotlib", "matplotlib.pyplot"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
sys.modules["matplotlib"].pyplot = sys.modules["matplotlib.pyplot"]

import tkinter as tk

import cv2
import numpy as np

import winmouse
from gestures import DEFAULTS as ENGINE_DEFAULTS, Engine, Setup, Sorter

DEFAULTS = dict(ENGINE_DEFAULTS, version=3, camera=0, icon=True, all_monitors=False, pill=True, mirror=True,
                swap=False, setup=False)            # setup: the wizard was finished or skipped
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def load_cfg():
    cfg = dict(DEFAULTS)
    try:
        with open(os.path.join(DATA, "settings.json"), encoding="utf-8") as f:
            saved = json.load(f)
        if saved.get("version") not in (2, 3):              # from the one-hand version
            saved = {k: v for k, v in saved.items() if k in ("camera", "icon", "pill", "all_monitors", "double")}
        # version 3 only added settings, so everything saved by version 2 is kept
        cfg.update({k: v for k, v in saved.items()
                    if k in cfg and k != "version" and type(v) in (type(cfg[k]), int, float)})
    except (OSError, ValueError):
        pass
    return cfg


def save_cfg(cfg):
    try:
        with open(os.path.join(DATA, "settings.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=1)
    except OSError:
        pass


class Camera:
    """Always hands out the newest frame so the cursor never lags behind."""

    def __init__(self, index, video=None):
        self.video, self.cap = video, None
        if video:
            self.cap = cv2.VideoCapture(video)
            self.period = 1 / (self.cap.get(cv2.CAP_PROP_FPS) or 24)
        else:
            for api in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
                cap = cv2.VideoCapture(index, api)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                    if any(cap.read()[0] for _ in range(10)):
                        self.cap = cap
                        break
                cap.release()
        self.ok = self.cap is not None and self.cap.isOpened()
        self.frame, self.t, self.dead = None, 0, False
        self.cond = threading.Condition()
        self.run = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        if self.ok:
            self.thread.start()

    def _loop(self):
        bad, nxt = 0, time.perf_counter()
        while self.run:
            ok, f = self.cap.read()
            if not ok:
                bad += 1
                if self.video or bad > 60:
                    break
                time.sleep(0.02)
                continue
            bad = 0
            if self.video:
                nxt += self.period
                time.sleep(max(0, nxt - time.perf_counter()))
            with self.cond:
                self.frame, self.t = f, time.perf_counter()
                self.cond.notify()
        with self.cond:
            self.dead = True
            self.cond.notify()

    def next(self):
        with self.cond:
            if self.frame is None and not self.dead:
                self.cond.wait(1.0)
            f, t, self.frame = self.frame, self.t, None
            return f, t

    def close(self):
        self.run = False
        if self.ok:
            self.thread.join(2)
        if self.cap is not None:
            self.cap.release()


class Recorder:
    """--record: what the tracker saw, for tools\\replay.py. Landmarks only, never the picture."""

    def __init__(self):
        folder = os.path.join(DATA, "recordings")
        os.makedirs(folder, exist_ok=True)
        self.path = os.path.join(folder, time.strftime("%Y-%m-%d_%H-%M-%S") + ".json")
        self.file = open(self.path, "w", encoding="utf-8")
        self.file.write("[")
        self.cfg = None

    def add(self, t, aspect, hands, cfg, skip):
        """skip: the engine didn't get this frame (setup, or the real mouse in use)."""
        frame = {"t": round(t, 4), "aspect": round(aspect, 4)}
        for side in ("left", "right"):
            frame[side] = None if hands[side] is None else hands[side].round(5).tolist()
        if skip:
            frame["skip"] = True
        if cfg != self.cfg:                                 # settings can change on the way
            frame["cfg"] = self.cfg = dict(cfg)
        self.file.write((",\n" if self.file.tell() > 1 else "") + json.dumps(frame))

    def close(self):
        self.file.write("]")
        self.file.close()


class Worker(threading.Thread):
    """Camera -> hand tracking -> gestures -> mouse."""

    def __init__(self, cfg, events, video=None):
        super().__init__(daemon=True)
        self.cfg, self.events, self.video = cfg, events, video
        self.stop_flag = threading.Event()
        self.recenter_at = None
        self.view, self.state, self.fps = None, "none", 0.0
        self.tags, self.scroll_dir, self.seen = [], 0, (False, False)
        self.setup = None                       # the wizard, while it runs

    def say(self, kind, value=None):
        if "--log" in sys.argv:
            print(f"{time.perf_counter():.2f}", kind, value)
        self.events.put((kind, value))

    def run(self):
        cam = mouse = cursor = engine = tracker = recorder = None
        try:
            self.say("status", "Starting the camera…")
            import mediapipe as mp
            from mediapipe.tasks.python import BaseOptions, vision
            with open(os.path.join(HERE, "hand.task"), "rb") as f:
                model = f.read()
            tracker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=model),
                running_mode=vision.RunningMode.VIDEO, num_hands=2,
                min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5))
            cam = Camera(self.cfg["camera"], self.video)
            if not cam.ok:
                self.say("error", "No camera found. Close other apps that use it, check the camera button "
                                  "on the right, and allow camera access for desktop apps in Windows Settings.")
                return
            mouse = winmouse.Mouse(self.cfg, lambda e: self.say("gesture", e))
            cursor = winmouse.HandCursor(os.path.join(HERE, "grab.cur"))
            engine = Engine(mouse, winmouse.screen(self.cfg["all_monitors"]), self.cfg)
            sorter, swap = Sorter(), self.cfg["swap"]
            if "--record" in sys.argv:
                recorder = Recorder()
            self.say("running")
            t0, last_ms, last_t, stale = time.perf_counter(), -1, None, 0
            while not self.stop_flag.is_set():
                frame, t = cam.next()
                if frame is None:
                    stale += 1
                    if cam.dead or stale > 5:
                        if not self.video:
                            self.say("error", "The camera stopped sending pictures. Unplug it or close other "
                                              "apps that use it, then press Start.")
                        return
                    continue
                stale = 0
                h, w = frame.shape[:2]
                if w > 640:
                    frame = cv2.resize(frame, (640, round(h * 640 / w)), interpolation=cv2.INTER_AREA)
                # From here on the picture is like a mirror: your right hand is on the
                # right. A camera that already mirrors its picture needs "swap".
                if not self.cfg["swap"]:
                    frame = cv2.flip(frame, 1)
                if swap != self.cfg["swap"]:
                    swap, sorter = self.cfg["swap"], Sorter()
                    engine.reset()
                h, w = frame.shape[:2]
                engine.aspect = w / h
                ms = max(int((t - t0) * 1000), last_ms + 1)
                last_ms = ms
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = tracker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ms)
                # The tracker names hands for an unmirrored picture, so turn it round.
                found = [(np.array([(p.x * w / h, p.y) for p in lm]),
                          "left" if side[0].category_name == "Right" else "right")
                         for lm, side in zip(res.hand_landmarks, res.handedness)]
                hands = sorter(t, found)
                main = self.cfg["hand"]
                mover, actor = hands[main], hands["left" if main == "right" else "right"]
                self._center(mover, t, w / h)
                engine.set_screen(winmouse.screen(self.cfg["all_monitors"]))
                engine.apply_cfg()
                if mouse.took_over:                       # real mouse wins
                    mouse.took_over = False
                    engine.reset()
                engine.home = winmouse.cursor_pos()
                setup = self.setup
                if setup:
                    engine.reset()                        # nothing moves or clicks meanwhile
                    setup.update(t, mover, actor)
                    state, self.scroll_dir = "setup", 0
                    if setup.done:
                        self.setup = None
                        self.say("setup", setup.result())
                elif mouse.yielding:
                    state, self.scroll_dir = "yield", 0
                else:
                    engine.update(t, mover, actor)
                    state = engine.state
                    self.scroll_dir = (engine.rate > 0) - (engine.rate < 0) if state == "scroll" else 0
                if recorder:
                    recorder.add(t, w / h, hands, self.cfg, state in ("setup", "yield"))
                if state in ("none", "ready", "yield", "setup"):
                    mouse.park()
                icon = None
                if self.cfg["icon"] and state not in ("none", "ready", "yield", "setup"):
                    icon = "grab" if state == "drag" else "hand"
                cursor.show(icon)
                self.state = state
                if last_t:
                    self.fps += 0.1 * (1 / max(t - last_t, 1e-3) - self.fps)
                last_t = t
                self.seen = (mover is not None, actor is not None)
                self._draw(rgb, mover, actor, engine, state)
        except Exception:
            traceback.print_exc()
            self.say("error", "Something went wrong. Details are in " + os.path.join(DATA, "log.txt"))
        finally:
            if engine:
                engine.reset()
            if mouse:
                mouse.stop()
            winmouse.restore_cursors()
            if recorder:
                recorder.close()
            if cam:
                cam.close()
            if tracker:
                tracker.close()
            self.view, self.state = None, "none"
            self.say("stopped")

    def _center(self, pts, t, aspect):
        if self.recenter_at is None or t < self.recenter_at:
            return
        if pts is None:
            if t > self.recenter_at + 4:
                self.recenter_at = None
                self.say("centered", False)
            return
        c = pts[[0, 5, 9, 13, 17]].mean(0)
        self.cfg["cx"] = float(np.clip(c[0] / aspect, 0.2, 0.8))
        drop = Engine.DESK_DROP if self.cfg["desk"] else 0.0    # box() adds it again
        self.cfg["cy"] = float(np.clip(c[1] - drop, 0.3, 0.7))
        self.recenter_at = None
        self.say("centered", True)

    def _draw(self, rgb, mover, actor, engine, state):
        h, w = rgb.shape[:2]
        cx, cy, bw, bh = engine.box()
        a, b = (int((cx - bw / 2) * h), int((cy - bh / 2) * h)), (int((cx + bw / 2) * h), int((cy + bh / 2) * h))
        cv2.rectangle(rgb, a, b, (255, 255, 255), 1, cv2.LINE_AA)
        grey, tags, mirror = (150, 150, 150), [], self.cfg["mirror"]
        busy = state in ("push", "close", "drag", "scroll")
        for pts, role, col in ((mover, "moves", (255, 214, 10)),
                               (actor, "clicks", (255, 140, 66) if busy else (110, 190, 255))):
            if pts is None:
                continue
            if state in ("none", "ready", "yield"):
                col = grey
            q = [(int(x * h), int(y * h)) for x, y in pts]
            for i, j in BONES:
                cv2.line(rgb, q[i], q[j], col, 2, cv2.LINE_AA)
            for p in q:
                cv2.circle(rgb, p, 3, (255, 255, 255), -1, cv2.LINE_AA)
            x = q[0][0] / w
            tags.append((x if mirror else 1 - x, min(q[0][1] / h + 0.07, 0.95), role))
        self.tags = tags
        self.view = rgb if mirror else np.ascontiguousarray(rgb[:, ::-1])


# ---- window ------------------------------------------------------------
BG, CARD, LINE, TEXT, DIM, HOT, RED = "#17181c", "#212329", "#33363e", "#f3f3f1", "#a3a6ae", "#ffd60a", "#ff8a65"
# {m} is the hand that moves the cursor, {c} the one that clicks
GESTURES = [
    ("move", "Move", "{m} hand open, move it"),
    ("precise", "Precision", "{m} thumb on index tip, others open"),
    ("left", "Left click", "{c} palm: push at the camera, pull back"),
    ("double", "Double click", "Push twice within a second"),
    ("right", "Right click", "{c} hand: fold 4 fingers, thumb out"),
    ("middle", "Middle click", "{c} fist, thumb in, then open"),
    ("grab", "Drag", "Keep that fist and move your {m2} hand"),
    ("up", "Scroll up", "Both fists, raise them and hold"),
    ("down", "Scroll down", "Both fists, lower them and hold"),
    ("side1", "Side button 1", "{m} fist, {c2} palm push"),
    ("side2", "Side button 2", "{m} fist, {c2} fingers fold, thumb out"),
]
STATE_TEXT = {"none": "Show your open {m2} hand", "ready": "Show your open {m2} hand", "move": "Moving",
              "precise": "Precision", "setup": "Setting up",
              "push": "Click", "close": "Closing…", "drag": "Dragging", "scroll": "Scroll: raise or lower both fists",
              "fist": "Cursor held", "yield": "Real mouse in use"}

# Setup wizard: title, what to do
SETUP_STEPS = [
    ("Show both hands", "Raise both hands, palms open and facing the camera, fingers straight. Keep them there."),
    ("Push 3 times", "Push your {c2} palm at the camera, then pull it back. Do it the way you'd like to click."),
    ("Right click 3 times", "With your {c2} hand, fold your 4 fingers and stick the thumb OUT. "
                            "Hold it for a second, then open your hand."),
    ("Fist 3 times", "Make a {c2} fist with the thumb IN, tucked over your fingers. "
                     "Hold it for a second, then open your hand."),
]
SETUP_HINTS = {"both": "I need to see both hands, open.", "unseen": "I can't see your {c2} hand.",
               "further": "Almost. Push a bit further toward the camera.", "back": "Pull your hand back after each push.",
               "hold": "Hold it a little longer before opening."}
SETUP_UNSURE = {"fist": "Your open hand and your fist looked too much alike.",
                "thumb": "Thumb out and thumb in looked too much alike."}


class App:
    def __init__(self, video=None, autostart=False):
        self.cfg, self.events, self.worker, self.video = load_cfg(), queue.Queue(), None, video
        winmouse.dpi_aware()
        self.root = r = tk.Tk()
        self.s = s = max(1.0, r.winfo_fpixels("1i") / 96)
        r.title("Hand Mouse")
        r.configure(bg=BG)
        r.resizable(False, False)
        try:
            r.iconbitmap(os.path.join(HERE, "icon.ico"))
        except tk.TclError:
            pass
        self.flash, self.photo, self.error = {}, None, ""
        self.vars, self.setup_view = {}, None
        self._build()
        self._build_pill()
        r.protocol("WM_DELETE_WINDOW", self.close)
        winmouse.hotkey(lambda: self.events.put(("hotkey", None)))
        r.update_idletasks()
        x = (r.winfo_screenwidth() - r.winfo_width()) // 2
        y = max(0, (r.winfo_screenheight() - r.winfo_height()) // 2 - int(30 * s))
        r.geometry(f"+{x}+{y}")
        self.tick()
        if autostart:
            r.after(300, self.toggle)

    def px(self, n):
        return int(round(n * self.s))

    def font(self, size, bold=False):
        return ("Segoe UI", -self.px(size), "bold" if bold else "normal")

    def label(self, parent, text, size=13, color=TEXT, bold=False, **k):
        return tk.Label(parent, text=text, font=self.font(size, bold), fg=color, bg=parent["bg"], **k)

    def outlined(self, x, y, anchor, size):
        """White text with a dark edge, readable on any picture."""
        e = self.px(1.5)
        ids = []
        for dx, dy, col in ((-e, -e, BG), (e, -e, BG), (-e, e, BG), (e, e, BG), (0, e, BG), (0, 0, "#ffffff")):
            ids.append((self.canvas.create_text(x + dx, y + dy, anchor=anchor, fill=col,
                                                font=self.font(size, True)), dx, dy))
        return ids

    def put(self, ids, text, x=None, y=None, color=None):
        for i, dx, dy in ids:
            self.canvas.itemconfigure(i, text=text)
            if x is not None:
                self.canvas.coords(i, x + dx, y + dy)
        if color:
            self.canvas.itemconfigure(ids[-1][0], fill=color)

    def words(self, text):
        m = self.cfg["hand"]
        c = "left" if m == "right" else "right"
        return text.format(m=m.title(), c=c.title(), m2=m, c2=c)

    def button(self, parent, text, cmd, main=False):
        b = tk.Button(parent, text=text, command=cmd, font=self.font(15 if main else 13, main), relief="flat", bd=0,
                      bg=HOT if main else LINE, fg="#17181c" if main else TEXT, cursor="hand2",
                      activebackground="#ffe45c" if main else "#444852", activeforeground="#17181c" if main else TEXT,
                      padx=self.px(14), pady=self.px(9 if main else 6), highlightthickness=0)
        return b

    def _build(self):
        p = self.px
        left = tk.Frame(self.root, bg=BG)
        left.grid(row=0, column=0, padx=(p(20), p(10)), pady=p(20), sticky="n")
        right = self.right = tk.Frame(self.root, bg=BG)
        right.grid(row=0, column=1, padx=(p(10), p(20)), pady=p(20), sticky="n")

        self.vw, self.vh = p(480), p(270)
        self.canvas = tk.Canvas(left, width=self.vw, height=self.vh, bg=CARD, highlightthickness=0)
        self.canvas.pack()
        self.img = self.canvas.create_image(self.vw // 2, self.vh // 2)
        self.hint = self.canvas.create_text(self.vw // 2, self.vh // 2, fill=DIM, font=self.font(15),
                                            width=p(380), justify="center")
        # LEFT / RIGHT and the hand names are drawn over the picture
        self.side_l = self.outlined(p(14), p(10), "nw", 22)
        self.side_r = self.outlined(self.vw - p(14), p(10), "ne", 22)
        self.tag_items = [self.outlined(0, 0, "center", 13) for _ in range(2)]
        row = tk.Frame(left, bg=BG)
        row.pack(fill="x", pady=(p(10), p(10)))
        self.status = self.label(row, "Off", 15, bold=True)
        self.status.pack(side="left")
        self.rate = self.label(row, "", 12, DIM)
        self.rate.pack(side="right")
        self.go = self.button(left, "Start", self.toggle, True)
        self.go.pack(fill="x")
        row = tk.Frame(left, bg=BG)
        row.pack(fill="x", pady=(p(10), 0))
        self.center_btn = self.button(row, "Set my resting spot", self.recenter)
        self.center_btn.pack(side="left")
        self.button(row, "Redo setup", self.start_setup).pack(side="left", padx=(p(6), 0))
        self.label(row, "Ctrl + Alt + H starts and stops\nit from any app", 12, DIM, justify="right").pack(side="right")

        grid = tk.Frame(left, bg=BG)
        grid.pack(fill="x", pady=(p(12), 0))
        grid.columnconfigure((0, 1), weight=1, uniform="a")
        for i, (key, text) in enumerate((("mirror", "Mirror camera"), ("swap", "Swap left and right"),
                                         ("icon", "Hand cursor icon"), ("double", "Double click on 2 pushes"),
                                         ("pill", "Small status label"), ("all_monitors", "Use all monitors"),
                                         ("desk", "Elbows on desk"))):
            var = tk.BooleanVar(value=bool(self.cfg[key]))
            c = tk.Checkbutton(grid, text=text, variable=var, font=self.font(13), fg=TEXT, bg=BG, selectcolor=CARD,
                               activebackground=BG, activeforeground=TEXT, bd=0, highlightthickness=0,
                               command=lambda k=key, v=var: self.set(k, bool(v.get())))
            c.grid(row=i // 2, column=i % 2, sticky="w")
        self.label(left, "If LEFT and RIGHT on the picture don't match your hands, turn on "
                         "Swap left and right.", 12, DIM, justify="left", wraplength=p(470)
                   ).pack(anchor="w", pady=(p(4), 0))

        card = tk.Frame(right, bg=CARD)
        card.pack(fill="x")
        self.rows = {}
        for key, name, how in GESTURES:
            f = tk.Frame(card, bg=CARD)
            f.pack(fill="x")
            a = tk.Label(f, text=name, font=self.font(13, True), fg=TEXT, bg=CARD, width=11, anchor="w")
            a.pack(side="left", padx=(p(12), p(4)), pady=p(4))
            b = tk.Label(f, text=how, font=self.font(13), fg=DIM, bg=CARD, anchor="w")
            b.pack(side="left", fill="x", expand=True, padx=(0, p(12)))
            self.rows[key] = (f, a, b)

        opts = tk.Frame(right, bg=BG)
        opts.pack(fill="x", pady=(p(12), 0))
        opts.columnconfigure(1, weight=1)
        self.slider(opts, 0, "Hand travel", "reach", 50, 130, "small", "large")
        self.slider(opts, 1, "Steadiness", "smoothing", 0, 100, "quick", "steady")
        self.slider(opts, 2, "Push to click", "push", 20, 90, "firm push", "light push")
        self.slider(opts, 3, "Scroll speed", "scroll", 1, 20, "slow", "fast")

        row = tk.Frame(right, bg=BG)
        row.pack(fill="x", pady=(p(10), 0))
        self.label(row, "Cursor hand").pack(side="left")
        self.hand_btns = {}
        for side in ("left", "right"):
            b = self.button(row, side.title(), lambda v=side: self.set_hand(v))
            b.configure(pady=p(2), padx=p(10))
            b.pack(side="left", padx=(p(6), 0))
            self.hand_btns[side] = b
        self.cam_btn = self.button(row, "", self.next_camera)
        self.cam_btn.configure(pady=p(2), padx=p(10))
        self.cam_btn.pack(side="right")
        row = tk.Frame(right, bg=BG)
        row.pack(fill="x", pady=(p(8), 0))
        self.label(row, "Cursor style").pack(side="left")
        self.style_btns = {}
        for style in ("direct", "accelerated"):
            b = self.button(row, style.title(), lambda v=style: self.set_style(v))
            b.configure(pady=p(2), padx=p(10))
            b.pack(side="left", padx=(p(6), 0))
            self.style_btns[style] = b
        self.show_choices()

        # the wizard covers the right half while it runs
        self.setup_frame = tk.Frame(self.root, bg=CARD)
        body = tk.Frame(self.setup_frame, bg=CARD)
        body.pack(fill="both", expand=True, padx=p(20), pady=p(20))
        self.setup_step = self.label(body, "", 13, DIM)
        self.setup_title = self.label(body, "", 22, bold=True)
        self.setup_text = self.label(body, "", 15, justify="left", wraplength=p(300))
        self.setup_bar = tk.Canvas(body, height=p(8), bg=LINE, highlightthickness=0)
        self.setup_fill = self.setup_bar.create_rectangle(0, 0, 0, p(8), fill=HOT, width=0)
        self.setup_count = self.label(body, "", 15, bold=True)
        self.setup_hint = self.label(body, "", 13, HOT, justify="left", wraplength=p(300))
        for x, gap in ((self.setup_step, 0), (self.setup_title, 4), (self.setup_text, 10)):
            x.pack(anchor="w", pady=(p(gap), 0))
        self.setup_bar.pack(fill="x", pady=(p(20), 0))
        for x in (self.setup_count, self.setup_hint):
            x.pack(anchor="w", pady=(p(8), 0))
        self.setup_btn = self.button(body, "", self.end_setup)
        self.setup_btn.pack(side="bottom", anchor="w")

    def slider(self, parent, row, name, key, lo, hi, a, b):
        p = self.px
        self.label(parent, name).grid(row=row, column=0, sticky="w")
        f = tk.Frame(parent, bg=BG)
        f.grid(row=row, column=1, sticky="e", pady=p(3))
        self.label(f, a, 12, DIM).pack(side="left")
        v = self.vars[key] = tk.IntVar(value=int(self.cfg[key]))
        tk.Scale(f, from_=lo, to=hi, orient="horizontal", variable=v, showvalue=False, length=p(150), width=p(12),
                 sliderlength=p(20), bg=HOT, troughcolor=LINE, activebackground="#ffe45c", bd=0,
                 highlightthickness=0, sliderrelief="flat",
                 command=lambda x, k=key: self.set(k, int(float(x)))).pack(side="left", padx=p(8))
        self.label(f, b, 12, DIM, width=8, anchor="w").pack(side="left")

    def _build_pill(self):
        t = self.pill = tk.Toplevel(self.root, bg=BG)
        t.overrideredirect(True)
        t.attributes("-topmost", True)
        t.attributes("-alpha", 0.88)
        self.pill_text = tk.Label(t, text="", font=self.font(14, True), fg=TEXT, bg=BG, padx=self.px(14), pady=self.px(7))
        self.pill_text.pack()
        t.update_idletasks()
        try:                                        # clicks pass straight through it
            u = winmouse.user32
            hwnd = u.GetParent(t.winfo_id()) or t.winfo_id()
            u.SetWindowLongW(hwnd, -20, u.GetWindowLongW(hwnd, -20) | 0x80000 | 0x20 | 0x80 | 0x8000000)
        except Exception:
            traceback.print_exc()
        t.withdraw()
        self.pill_on = False

    # ---- settings
    def set(self, key, value):
        self.cfg[key] = value
        save_cfg(self.cfg)

    def set_hand(self, side):
        self.cfg["cx"], self.cfg["cy"] = (0.72 if side == "right" else 0.28), 0.56
        self.set("hand", side)
        self.show_choices()

    def set_style(self, style):
        self.set("style", style)
        self.show_choices()

    # ---- setup wizard
    def start_setup(self):
        if not self.worker:
            self.toggle(setup=True)
            return
        self.worker.setup = Setup(self.cfg)
        self.show_setup()

    def show_setup(self):
        self.setup_view = "run"
        self.setup_btn.configure(text="Skip setup", bg=LINE, fg=TEXT)
        self.setup_frame.place(in_=self.right, x=0, y=0, relwidth=1, relheight=1)
        self.setup_frame.lift()
        self.root.deiconify()                   # it may have been started with the hotkey

    def hide_setup(self):
        self.setup_view = None
        self.setup_frame.place_forget()

    def end_setup(self):
        """Skip or Done button. Skipping leaves every setting as it was."""
        if self.worker:
            self.worker.setup = None
        self.set("setup", True)
        self.hide_setup()

    def finish_setup(self, result):
        if self.setup_view != "run":            # skipped at the very last moment
            return
        changes, unsure = result
        self.cfg.update(changes)
        save_cfg(self.cfg)
        self.vars["push"].set(self.cfg["push"])
        self.setup_view = "done"
        self.setup_step.configure(text="Setup finished")
        self.setup_title.configure(text="Almost everything is set" if unsure else "All set")
        self.setup_text.configure(text="Hand Mouse now knows your hands, and it's on. Push to click was set "
                                       "for you; you can still change it with its slider.")
        self.setup_bar.coords(self.setup_fill, 0, 0, self.setup_bar.winfo_width(), self.px(8))
        self.setup_count.configure(text="")
        self.setup_hint.configure(text="\n".join([SETUP_UNSURE[u] for u in unsure] + [
            "I kept the old setting for that. Redo setup to try again."]) if unsure else "")
        self.setup_btn.configure(text="Done", bg=HOT, fg="#17181c")

    def _setup(self, w):
        """Refresh the wizard while it runs."""
        s = w.setup if w else None
        if self.setup_view != "run" or s is None or s.done:
            return
        n = s.step
        self.setup_step.configure(text=f"Setup, step {n + 1} of {len(SETUP_STEPS)}")
        self.setup_title.configure(text=SETUP_STEPS[n][0])
        self.setup_text.configure(text=self.words(SETUP_STEPS[n][1]))
        self.setup_bar.coords(self.setup_fill, 0, 0, int(self.setup_bar.winfo_width() * s.progress), self.px(8))
        self.setup_count.configure(text=f"{s.count} of {s.REPS}" if n else "")
        self.setup_hint.configure(text=self.words(SETUP_HINTS.get(s.hint, "")) if w.view is not None else "")

    def next_camera(self):
        self.set("camera", (int(self.cfg["camera"]) + 1) % 4)
        self.show_choices()
        if self.worker:
            self.stop()
            self.error = "Camera changed. Press Start."

    def show_choices(self):
        for side, b in self.hand_btns.items():
            on = side == self.cfg["hand"]
            b.configure(bg=HOT if on else LINE, fg="#17181c" if on else TEXT)
        for style, b in self.style_btns.items():
            on = style == self.cfg["style"]
            b.configure(bg=HOT if on else LINE, fg="#17181c" if on else TEXT)
        for key, name, how in GESTURES:
            self.rows[key][2].configure(text=self.words(how))
        self.cam_btn.configure(text=f"Camera {int(self.cfg['camera']) + 1}  (change)")

    def recenter(self):
        if self.worker:
            self.worker.recenter_at = time.perf_counter() + 3
            self.center_until = time.perf_counter() + 3
        else:
            self.error = "Press Start first, then set your resting spot."

    # ---- running
    def toggle(self, setup=False):
        if self.worker:
            self.stop()
        else:
            self.error = ""
            self.worker = Worker(self.cfg, self.events, self.video)
            if setup or not (self.cfg["setup"] or self.video):      # first start
                self.worker.setup = Setup(self.cfg)
                self.show_setup()
            self.worker.start()
            self.go.configure(text="Stop")

    def stop(self):
        w = self.worker
        if w:
            w.stop_flag.set()

    def tick(self):
        now = time.perf_counter()
        while True:
            try:
                kind, val = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "gesture":
                self.flash["grab" if val == "drop" else val] = now + 0.7
            elif kind == "hotkey":
                self.toggle()
            elif kind == "error":
                self.error = val
            elif kind == "centered":
                save_cfg(self.cfg)
                self.error = "" if val else "I couldn't see your hand. Try again."
            elif kind == "setup":
                self.finish_setup(val)
            elif kind == "stopped":
                self.hide_setup()
                if self.worker:
                    self.worker.join(3)
                self.worker = None
                self.go.configure(text="Start")
        w = self.worker
        state = w.state if w else "none"
        hidden = self.root.state() == "iconic"
        if w and w.view is not None and not hidden:
            v = w.view
            k = min(self.vw / v.shape[1], self.vh / v.shape[0])
            v = cv2.resize(v, (int(v.shape[1] * k), int(v.shape[0] * k)))
            self.photo_size = v.shape[1], v.shape[0]
            ppm = b"P6 %d %d 255 " % (v.shape[1], v.shape[0]) + v.tobytes()
            self.photo = tk.PhotoImage(data=ppm, format="PPM")
            self.canvas.itemconfigure(self.img, image=self.photo)
            self.canvas.itemconfigure(self.hint, text="")
            self._labels(w)
        elif not w or w.view is None:
            self.canvas.itemconfigure(self.img, image="")
            self._labels(None)
            self.canvas.itemconfigure(self.hint, text=self.error or (
                "Starting the camera…" if w else "Press Start, then raise an open palm."))
        self._setup(w)
        left = getattr(self, "center_until", 0) - now
        running = bool(w and w.view is not None)
        status = self._status(w, state)
        text = status if running else "Starting…" if w else "Off"
        if running and left > 0:
            text = f"Hold your hand where it's comfortable… {int(left) + 1}"
        elif running and self.error:
            text = self.error
        self.status.configure(text=text, fg=TEXT if w else DIM)
        self.rate.configure(text=f"{'Recording, ' if '--record' in sys.argv else ''}{w.fps:.0f} fps" if running else "",
                            fg=RED if running and 0 < w.fps < 18 else DIM)
        for key, (f, a, b) in self.rows.items():
            on = self.flash.get(key, 0) > now or (key == state and key in ("move", "precise")) or (key == "grab" and state == "drag") \
                or (w is not None and w.scroll_dir == {"up": 1, "down": -1}.get(key))
            for x, fg in ((f, None), (a, TEXT), (b, DIM)):
                bg = HOT if on else CARD
                if x["bg"] != bg:
                    x.configure(bg=bg)
                    if fg:
                        x.configure(fg="#17181c" if on else fg)
        self._pill(running, state, status, now)
        self.root.after(40, self.tick)

    def _status(self, w, state):
        if w and state == "scroll" and w.scroll_dir:
            return "Scrolling up" if w.scroll_dir > 0 else "Scrolling down"
        if w and state in ("move", "precise") and not w.seen[1]:
            return self.words(STATE_TEXT[state] + ". Raise your {c2} hand to click")
        return self.words(STATE_TEXT.get(state, ""))

    def _labels(self, w):
        """Which side of the picture is which, and what each hand does."""
        names = ("LEFT", "RIGHT") if self.cfg["mirror"] else ("RIGHT", "LEFT")
        self.put(self.side_l, names[0] if w else "")
        self.put(self.side_r, names[1] if w else "")
        tags = w.tags if w else []
        pw, ph = self.photo_size if w else (self.vw, self.vh)
        for n, ids in enumerate(self.tag_items):
            if n < len(tags):
                x, y, role = tags[n]
                self.put(ids, role, self.vw / 2 + (x - 0.5) * pw, self.vh / 2 + (y - 0.5) * ph, HOT if role == "moves" else "#8fd0ff")
            else:
                self.put(ids, "")

    def _pill(self, running, state, status, now):
        show = running and self.cfg["pill"]
        if show:
            recent = [k for k, t in self.flash.items() if t > now and k != "grab"]
            names = {k: n for k, n, _ in GESTURES}
            text = names[recent[0]] if recent else status
            if self.pill_text["text"] != text or not self.pill_on:
                self.pill_text.configure(text=text, fg=HOT if recent or state == "drag" else TEXT)
                self.pill.update_idletasks()
                w, h = self.pill.winfo_reqwidth(), self.pill.winfo_reqheight()
                sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
                self.pill.geometry(f"{w}x{h}+{(sw - w) // 2}+{sh - h - self.px(64)}")
        if show != self.pill_on:
            self.pill_on = show
            self.pill.deiconify() if show else self.pill.withdraw()

    def close(self):
        save_cfg(self.cfg)
        if self.worker:
            self.stop()
            self.worker.join(4)
        winmouse.restore_cursors()
        self.root.destroy()


def main():
    atexit.register(winmouse.restore_cursors)
    mutex = winmouse.kernel32.CreateMutexW(None, False, "HandMouseApp")
    if winmouse.ctypes.get_last_error() == 183:
        winmouse.user32.MessageBoxW(None, "Hand Mouse is already open.", "Hand Mouse", 0x40)
        return
    video = sys.argv[sys.argv.index("--video") + 1] if "--video" in sys.argv else None
    App(video, "--start" in sys.argv or video is not None).root.mainloop()
    del mutex


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        winmouse.user32.MessageBoxW(None, "Hand Mouse couldn't open.\n\n" + traceback.format_exc()[-900:],
                                    "Hand Mouse", 0x10)
