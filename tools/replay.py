"""Feed a recording made with  HandMouse.exe --record  through the gesture engine
and print what it detects. Needs Python with numpy, or the bundled one:

  runtime\\python.exe tools\\replay.py                 newest recording
  runtime\\python.exe tools\\replay.py file.json       that recording
  runtime\\python.exe tools\\replay.py --check         self-check, no recording needed
"""
import glob
import json
import math
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app"))
from gestures import DEFAULTS, Engine, Setup

SCREEN = (0, 0, 1920, 1080)


class Log:
    """Stands in for the mouse and notes what the engine asks for."""

    def __init__(self):
        self.t, self.events, self.pos, self.way = 0.0, [], None, 0

    def add(self, what):
        self.events.append((self.t, what))

    def move(self, x, y):
        self.pos = (float(x), float(y))

    def click(self, button, n):
        self.add("double click" if n == 2 else button + " click")

    def press(self):
        self.add("drag")

    def release(self):
        self.add("drop")

    def scroll(self, speed):
        way = (speed > 0) - (speed < 0)
        if way != self.way:
            self.way = way
            self.add({1: "scroll up", -1: "scroll down", 0: "scroll stop"}[way])


def load(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    try:
        return json.loads(text)
    except ValueError:                          # the app was killed: drop the unfinished frame
        return json.loads(text.rsplit(",\n", 1)[0] + "]")


def replay(frames):
    log, cfg = Log(), dict(DEFAULTS)
    engine, precise, t0 = Engine(log, SCREEN, cfg), False, None
    for f in frames:
        t0 = f["t"] if t0 is None else t0
        log.t = f["t"] - t0
        cfg.update(f.get("cfg", {}))
        engine.apply_cfg()
        engine.aspect = f["aspect"]
        if f.get("skip"):
            engine.reset()
            continue
        main = cfg["hand"]
        engine.update(f["t"], f[main], f["left" if main == "right" else "right"])
        if engine.precise != precise:
            precise = engine.precise
            log.add("precision on" if precise else "precision off")
    return log


# ---- self-check ---------------------------------------------------------
# finger reach, thumb tip in palm widths from the wrist
SHAPES = {"open": (1.36, (-1.15, -1.35)), "fist": (0.7, (-0.1, -0.85)),
          "out": (0.45, (-1.25, -0.9)), "pinch": (1.36, None)}


def make_hand(x, y, shape="open", size=0.1):
    """21 landmarks of a simple hand, its palm centre at x, y."""
    reach, thumb = SHAPES[shape]
    p = np.zeros((21, 2))
    for n, base in enumerate(((-0.5, -1.0), (-0.17, -1.2), (0.17, -1.17), (0.5, -1.0))):
        base = np.array(base)
        tip = base * 1.55 * (0.95 if shape == "pinch" and n == 0 else reach)
        p[5 + 4 * n: 9 + 4 * n] = base, base * 1.55, (base * 1.55 + tip) / 2, tip
    p[4] = p[8] + (-0.1, 0.05) if thumb is None else thumb
    p[1:4] = [p[4] * k for k in (0.3, 0.55, 0.8)]
    return (p - p[[0, 5, 9, 13, 17]].mean(0)) * size + (x, y)


class Script:
    """Writes a pretend recording at 30 frames per second."""

    def __init__(self, **cfg):
        self.t, self.frames, self.cfg = 0.0, [], dict(DEFAULTS, setup=True, **cfg)
        self.m, self.a = [1.25, 0.55, "open"], [0.5, 0.55, "open"]

    def hold(self, seconds, move=(0, 0), raise_a=0.0, push=0.0):
        """Keep the current shapes; move = travel of the steering hand."""
        n = max(round(seconds * 30), 1)
        x, y, a_y = self.m[0], self.m[1], self.a[1]
        for i in range(1, n + 1):
            k = i / n
            self.m[:2] = x + move[0] * k, y + move[1] * k
            self.a[1] = a_y - raise_a * k
            size = 0.1 * (1 + push * math.sin(math.pi * k))
            f = {"t": self.t, "aspect": 16 / 9, "right": make_hand(*self.m).tolist(),
                 "left": make_hand(*self.a, size=size).tolist()}
            if not self.frames:
                f["cfg"] = self.cfg
            self.frames.append(f)
            self.t += 1 / 30
        return self

    def shape(self, m=None, a=None, seconds=0.5):
        self.m[2], self.a[2] = m or self.m[2], a or self.a[2]
        return self.hold(seconds)

    def events(self):
        # through JSON, exactly like a real recording
        return [e for _, e in replay(json.loads(json.dumps(self.frames))).events]


def travel(style, seconds, pinch=False, dx=-0.15):
    """How far the cursor goes when the steering hand moves by dx."""
    s = Script(style=style).hold(0.6)
    if pinch:
        s.shape(m="pinch")
    before = replay(s.frames).pos
    s.hold(seconds, move=(dx, 0)).hold(0.5)
    return abs(replay(s.frames).pos[0] - before[0])


def check():
    for style in ("direct", "accelerated"):
        new = lambda **k: Script(style=style, **k).hold(1)
        assert new().hold(0.5, move=(-0.2, 0)).events() == []
        assert new().hold(0.5, push=0.5).hold(0.5).events() == ["left click"]
        assert new().hold(0.35, push=0.5).hold(0.3).hold(0.35, push=0.5).hold(0.5).events() \
            == ["left click", "double click"]
        assert new().shape(a="out").shape(a="open").events() == ["right click"]
        assert new().shape(a="fist").shape(a="open").events() == ["middle click"]
        assert new().shape(a="fist").hold(0.5, move=(-0.2, 0)).shape(a="open").events() == ["drag", "drop"]
        for lift, way in ((0.2, "scroll up"), (-0.2, "scroll down")):
            s = new().shape(m="fist", a="fist").hold(0.4, move=(0, -lift), raise_a=lift).hold(0.5)
            assert s.shape(m="open", a="open").events() == [way, "scroll stop"]
        assert new().shape(m="fist").hold(0.5, push=0.5).hold(0.5).events() == ["side1 click"]
        assert new().shape(m="fist").shape(a="out").shape(a="open").events() == ["side2 click"]

        # pinch: no fist, no click of its own, and the other hand still clicks normally
        assert new().shape(m="pinch").shape(m="open").events() == ["precision on", "precision off"]
        assert new().shape(m="pinch").hold(0.5, push=0.5).hold(0.5).events() == ["precision on", "left click"]
        assert new().shape(m="fist").shape(m="pinch").hold(0.5, push=0.5).hold(0.5).events() \
            == ["precision on", "left click"]
        assert new().shape(m="pinch").shape(a="fist").hold(0.5, move=(-0.2, 0)).shape(a="open").events() \
            == ["precision on", "drag", "drop"]
        assert 0.2 < travel(style, 0.5, pinch=True) / travel(style, 0.5) < 0.3
    s = Script()
    s.m[2] = "pinch"
    assert replay(s.hold(1).frames).pos is None, "a pinch must not take control"

    # accelerated: the same hand travel goes further when it is fast, and starts without a jump
    assert travel("accelerated", 0.15) > 2 * travel("accelerated", 2.5)
    assert replay(Script(style="accelerated").hold(1).frames).pos == (960, 540)

    # elbows on desk: smaller, lower box that stays in the picture
    boxes = [Engine(Log(), SCREEN, dict(DEFAULTS, desk=d, cy=0.7)).box() for d in (False, True)]
    assert boxes[1][1] > boxes[0][1] and boxes[1][2] < boxes[0][2] and boxes[1][1] + boxes[1][3] / 2 <= 0.951

    # setup: all steps in a row, then the measured settings have to work for the same hands
    def wizard(out_as="out"):
        s = Script().hold(3.5)
        for _ in range(3):
            s.hold(0.6, push=0.3).hold(0.8)
        s.hold(1.5)
        for shape in (out_as, "fist"):
            for _ in range(3):
                s.shape(a=shape, seconds=0.8).shape(a="open", seconds=0.6)
            s.hold(1.5)
        setup = Setup(DEFAULTS)
        for f in s.frames:
            setup.update(f["t"], f["right"], f["left"])
        assert setup.done, (setup.step, setup.count, setup.hint)
        return setup.result()
    got, unsure = wizard()
    assert not unsure and got["cut_fist"] < got["cut_open"], got
    s = Script(**{k: v for k, v in got.items() if k != "setup"}).hold(1)
    s.hold(0.5, push=0.3).hold(0.5).shape(a="out").shape(a="open").shape(a="fist").shape(a="open")
    assert s.events() == ["left click", "right click", "middle click"]
    got, unsure = wizard(out_as="fist")         # same shape twice: say so and keep the old cutoff
    assert unsure == ["thumb"] and "cut_thumb" not in got
    print("Self-check passed.")


def main():
    if "--check" in sys.argv:
        return check()
    files = sys.argv[1:] or sorted(glob.glob(os.path.join(os.environ.get("APPDATA", ""), "HandMouse", "recordings", "*.json")))
    if not files:
        sys.exit("No recordings yet. Start the app with  HandMouse.exe --record  first.")
    frames = load(files[-1])
    print(files[-1])
    log = replay(frames)
    for t, what in log.events:
        print(f"{t:8.2f} s  {what}")
    length = frames[-1]["t"] - frames[0]["t"] if frames else 0
    print(f"{len(frames)} frames, {length:.0f} s, {len(log.events)} events")


if __name__ == "__main__":
    main()
