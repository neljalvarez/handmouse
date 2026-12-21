"""Hand Mouse gesture engine (two hands).

Pure logic, no Windows or camera code. Feed it one frame at a time with
update(t, mover, actor): landmarks of the hand that steers the cursor and of the
hand that presses the buttons, or None when a hand isn't visible.

Landmarks: 21 rows of (x, y) in units of the frame HEIGHT, as in a mirror
(moving your hand right increases x).

  steering hand         other hand                        result
  open, moving          anything relaxed                  move the cursor
  open                  push at the camera                left click (twice = double)
  open                  fold 4 fingers, thumb out         right click
  open and still        fist with thumb in, then open     middle click
  open and moving       fist with thumb in, held          drag, open to drop
  fist                  fist, both move up / down         scroll up / down
  fist                  push at the camera                side button 1 (back)
  fist                  fold 4 fingers, thumb out         side button 2 (forward)
"""
import math
from collections import deque

import numpy as np

FINGERS = ((8, 6), (12, 10), (16, 14), (20, 18))


class Hand:
    """Measurements of one hand in one frame."""

    def __init__(self, t, p):
        self.t = t
        d = lambda a, b: float(np.hypot(*(p[a] - p[b])))
        self.w = max(d(5, 17), 1e-4)            # palm width
        self.l = max(d(0, 9), 1e-4)             # palm length
        c = p[[0, 5, 9, 13, 17]].mean(0)
        self.x, self.y = float(c[0]), float(c[1])
        ext = [d(a, 0) / max(d(b, 0), 1e-4) for a, b in FINGERS]
        self.reach = sum(ext) / 4               # about 1.36 open, 0.7 fist, 0.45 folded
        tip = float(p[0, 1] - p[[8, 12, 16, 20], 1].mean()) / max(self.w, self.l)
        self.up = sum(e > 1.12 for e in ext) >= 3 and tip > 1.2
        self.fist = sum(e < 0.98 for e in ext) >= 3
        self.thumb = d(4, 17) / self.w          # thumb tip to little finger knuckle

    @property
    def thumb_out(self):
        return self.thumb > 1.22 and self.reach < 0.6


class OneEuro:
    """Steady when the hand is still, responsive when it moves."""

    def __init__(self, cutoff, beta):
        self.cutoff, self.beta, self.v, self.dv, self.t = cutoff, beta, None, 0.0, None

    def __call__(self, t, v):
        if self.v is None or t - self.t > 0.4:
            self.v, self.dv, self.t = v, np.zeros_like(v), t
            return v
        dt = max(t - self.t, 1e-3)
        a = lambda fc: 1 / (1 + 1 / (2 * math.pi * fc * dt))
        self.dv = self.dv + a(1.5) * ((v - self.v) / dt - self.dv)
        fc = self.cutoff + self.beta * float(np.hypot(*self.dv))
        self.v = self.v + a(fc) * (v - self.v)
        self.t = t
        return self.v


class Engine:
    DRAG_MOVE = 0.035      # cursor hand moves this far (frame heights) = drag
    LOST_DROP = 0.5        # a hand missing this long while dragging = drop
    DEAD, TURN = 0.07, 0.16    # scroll: rest zone, and distance to reverse

    def __init__(self, out, screen, cfg):
        self.out, self.cfg = out, cfg
        self.aspect = 16 / 9                    # of the camera picture
        self.set_screen(screen)
        self.act = "wait"
        self.reset()

    # ---- setup ---------------------------------------------------------
    def set_screen(self, screen):
        self.sx, self.sy, self.sw, self.sh = screen

    def reset(self):
        if self.act == "drag":
            self.out.release()
        self.out.scroll(0)
        self.filter = OneEuro(*self._smooth())
        self.mode = "none"                      # steering hand: none, ready, on
        self.mode_t = 0.0
        self.act = "wait"                       # other hand: wait, idle, fold, grip, drag, scroll, push
        self.act_t = 0.0
        self.m_seen = self.a_seen = -9.0
        self.m_hist = deque(maxlen=60)
        self.a_hist = deque(maxlen=90)
        self.track = deque(maxlen=150)           # (t, cursor)
        self.offset = np.zeros(2)
        self.last_map = self.cursor = None
        self.frozen = True
        self.m_fist = False
        self.last_click, self.click_pos = -9.0, np.zeros(2)
        self.scroll_dir, self.rate = 0, 0.0

    def _smooth(self):
        s = self.cfg["smoothing"] / 100.0
        return 3.0 * (0.16 ** s), 5.0 * (0.45 ** s)

    def apply_cfg(self):
        self.filter.cutoff, self.filter.beta = self._smooth()

    @property
    def state(self):
        """What to show the user."""
        if self.act in ("drag", "scroll", "push"):
            return self.act
        if self.mode != "on":
            return self.mode
        if self.act in ("fold", "grip"):
            return "close"
        return "fist" if self.m_fist else "move"

    # ---- cursor --------------------------------------------------------
    def box(self):
        """Area of the picture that covers the whole screen: cx, cy, w, h."""
        bw = min(0.70 * self.cfg["reach"] / 100.0, 0.5 * self.aspect)
        return self.cfg["cx"] * self.aspect, self.cfg["cy"], bw, bw * 0.5625

    def _map(self, h):
        cx, cy, bw, bh = self.box()
        p = self.filter(h.t, np.array([h.x, h.y]))
        return np.array([self.sx + ((p[0] - cx) / bw + 0.5) * self.sw,
                         self.sy + ((p[1] - cy) / bh + 0.5) * self.sh])

    def _anchor(self, m):
        """Continue from where the cursor is instead of jumping to the hand."""
        self.offset = self.cursor - m if self.cursor is not None else np.zeros(2)
        self.last_map = m

    def _follow(self, t, m):
        if self.last_map is not None:
            step = float(np.hypot(*(m - self.last_map)))
            self.offset = self.offset * max(0.0, 1 - step / (0.35 * self.sw))
        self.last_map = m
        c = m + self.offset
        self.cursor = np.array([min(max(c[0], self.sx), self.sx + self.sw - 1),
                                min(max(c[1], self.sy), self.sy + self.sh - 1)])
        self.track.append((t, self.cursor))
        self.out.move(*self.cursor)

    def _rewind(self, t, back):
        """Where the cursor was before the gesture itself shook the hand."""
        c = self.cursor
        while self.track:
            tt, c = self.track[-1]
            if tt <= t - back:
                break
            self.track.pop()
        if c is not None:
            self.cursor = c
            self.out.move(*c)

    # ---- main step -----------------------------------------------------
    def update(self, t, mover, actor):
        m = self._steer(t, mover)
        a = None
        if actor is not None:
            a = Hand(t, np.asarray(actor, float)[:, :2])
            self.a_seen = t
            self.a_hist.append(a)
        self._press(t, a, m)
        if m is None:
            return
        hand = self.m_hist[-1]
        if self.mode != "on" or not hand.up or self.act in ("push", "fold", "grip", "scroll"):
            self.frozen = True
            return
        if self.frozen:
            self.frozen = False
            self._anchor(m)
        self._follow(t, m)

    def _steer(self, t, pts):
        """Steering hand. Returns the mapped point, or None if not visible."""
        if pts is None:
            if t - self.m_seen > 0.5 and self.act not in ("drag", "scroll"):
                self.mode, self.m_fist = "none", False
            self.frozen = True
            return None
        h = Hand(t, np.asarray(pts, float)[:, :2])
        self.m_seen = t
        self.m_hist.append(h)
        m = self._map(h)
        if self.mode == "none" and h.up:
            self.mode, self.mode_t = "ready", t
        elif self.mode == "ready":
            if not h.up:
                self.mode = "none"
            elif t - self.mode_t > 0.15:        # a raised open palm takes control
                self.mode, self.cursor, self.frozen = "on", None, True
                self.track.clear()
        if self.mode == "on":
            recent = [x.fist for x in list(self.m_hist)[-2:]]
            if h.fist and all(recent) and not self.m_fist:
                self.m_fist = True
                if self.act != "scroll":
                    self._rewind(t, 0.15)
            elif h.up:
                self.m_fist = False
        return m

    # ---- the other hand ------------------------------------------------
    def _go(self, act, t):
        self.act, self.act_t = act, t

    def _press(self, t, a, m):
        if a is None:
            gone = t - self.a_seen
            if self.act == "scroll":
                self._scroll(t, None)
            elif self.act == "drag":
                if gone > self.LOST_DROP:
                    self.out.release()
                    self._go("wait", t)
            elif gone > 0.3 and self.act != "wait":
                self._go("wait", t)
            return
        if self.act == "drag" and t - self.m_seen > 3 * self.LOST_DROP:
            self.out.release()
            self._go("wait", t)
        getattr(self, "_a_" + self.act)(t, a, m)

    def _open_for(self, t, span, hist=None):
        """Has the hand been open for the last `span` seconds (2+ frames)?"""
        n = 0
        for h in reversed(self.a_hist if hist is None else hist):
            if not h.up:
                return False
            n += 1
            if n >= 2 and t - h.t >= span:
                return True
        return False

    def _a_wait(self, t, a, m):
        """After every gesture the hand has to open before the next one."""
        if self._open_for(t, 0.06):
            self.a_hist.clear()
            self.a_hist.append(a)
            self._go("idle", t)

    def _a_idle(self, t, a, m):
        if self.mode != "on":
            return
        if a.fist:
            self.shape = []
            self._go("fold", t)
            return
        if not a.up:
            return
        ref = [h for h in self.a_hist if 0.08 <= t - h.t <= 0.8 and h.up]
        if len(ref) < 4:
            return
        w0, l0 = (np.percentile([getattr(h, k) for h in ref], 25) for k in "wl")
        gw, gl = a.w / w0, a.l / l0
        need = 1.38 - 0.30 * self.cfg["push"] / 100.0        # 1.38 firm .. 1.08 light
        if gw > need and gl > 1.02 and gw * gl > need ** 1.5:
            self.push_w = w0
            self._rewind(t, 0.15)
            if self.m_fist:
                self.out.click("side1", 1)
            else:
                self._push_click(t)
            self._go("push", t)

    def _push_click(self, t):
        """Second push soon after the first = double click on the same spot."""
        quick, n = t - self.last_click, 1
        if self.cursor is None:
            return
        if self.cfg["double"] and quick < 1.2 and np.hypot(*(self.cursor - self.click_pos)) < 0.12 * self.sw:
            self.cursor = self.click_pos
            self.out.move(*self.cursor)
            n = 2 if quick > 0.45 else 1        # faster ones Windows pairs itself
            self.last_click = -9.0
        else:
            self.last_click, self.click_pos = t, self.cursor
        self.out.click("left", n)

    def _a_push(self, t, a, m):
        if (a.up and a.w / self.push_w < 1.1) or t - self.act_t > 1.6:
            self.a_hist.clear()                 # near-camera sizes would skew the next push
            self.a_hist.append(a)
            self._go("idle", t)

    def _a_fold(self, t, a, m):
        """Fingers just closed: thumb out or thumb in?"""
        if t - self.act_t > 0.04 and a.fist:
            self.shape.append((t, a.thumb_out))
        outs = [o for _, o in self.shape]
        kind = None
        if len(self.shape) >= 2:
            run = [tt for tt, o in self.shape if o == outs[-1]]
            if len(set(outs[-3:])) == 1 and t - run[0] >= 0.06:
                kind = outs[-1]
            elif t - self.act_t > 0.35:
                kind = sum(outs) * 2 > len(outs)
        if kind is None:
            if self._open_for(t, 0.03):         # too quick to judge: ignore
                self._go("wait", t)
            return
        if kind:
            self._rewind(t, 0.15)
            self.out.click("side2" if self.m_fist else "right", 1)
            self._go("wait", t)
        else:
            self.grip_from = None
            self._go("grip", t)

    def _a_grip(self, t, a, m):
        """Fist, thumb in. Both fists = scroll, cursor hand moves = drag,
        opened again without moving = middle click."""
        if self.m_fist:
            self.anchor_y = {"a": a.y, "m": self.m_hist[-1].y}
            self.scroll_dir, self.rate = 0, 0.0
            self._before_raise(t, a)
            self._go("scroll", t)
            return
        if self._open_for(t, 0.03):
            if t - self.act_t < 2.0 and self.mode == "on":
                self.out.click("middle", 1)
            self._go("wait", t)
            return
        h = self.m_hist[-1] if self.m_hist else None
        if m is None or h is None or not h.up:
            return
        if self.grip_from is None:
            self.grip_from = (m, h.x, h.y)
            return
        m0, x0, y0 = self.grip_from
        if math.hypot(h.x - x0, h.y - y0) > self.DRAG_MOVE and h.reach > 1.25:
            self.out.press()
            self._anchor(m0)
            self.frozen = False
            self._go("drag", t)

    def _before_raise(self, t, a):
        """Both hands were raised or lowered together to get ready: put the
        cursor back where it was, so the right thing scrolls."""
        past = [h for h in self.a_hist if t - h.t < 2.2]
        if not past or abs(past[0].y - a.y) < 0.08:
            return
        still = [h.t for h in past if abs(h.y - past[0].y) < 0.03]
        self._rewind(t, t - still[-1])

    def _a_drag(self, t, a, m):
        if self._open_for(t, 0.03):
            self.out.release()
            self._go("wait", t)

    def _a_scroll(self, t, a, m):
        self._scroll(t, a)

    def _scroll(self, t, a):
        """Both fists work like a joystick: further from where they closed
        scrolls faster. Opening them stops."""
        mh = self.m_hist[-1] if t - self.m_seen < 1e-6 else None
        a_open = a is not None and self._open_for(t, 0.2)
        m_open = mh is not None and self._open_for(t, 0.2, self.m_hist)
        # a fast blurred hand can look open for a frame or two, so wait until it settles
        for hist, flag in ((self.a_hist, a_open), (self.m_hist, m_open)):
            ys = [h.y for h in hist if t - h.t <= 0.25]
            if flag and max(ys) - min(ys) > 0.12:
                return
        both = a is not None and mh is not None and a.up and mh.up and self._open_for(t, 0.1) \
            and self._open_for(t, 0.1, self.m_hist)
        if a_open or m_open or both:
            self._end_scroll(t)
            return
        if a is None and mh is None:
            # raised out of the picture: keep going for a moment
            gone = t - max(self.a_seen, self.m_seen)
            high = min(self.a_hist[-1].y, self.m_hist[-1].y) < 0.35
            if gone > (2.5 if self.scroll_dir > 0 and high else 0.3):
                self._end_scroll(t)
            return
        d = [self.anchor_y[k] - h.y for k, h in (("a", a), ("m", mh)) if h is not None and not h.up]
        if not d:
            return
        d = sum(d) / len(d)                     # positive = hands went up
        way = 1 if d > 0 else -1
        size = abs(d)
        if size < self.DEAD or (self.scroll_dir and way != self.scroll_dir and size < self.TURN):
            self.rate = 0.0
        else:
            self.scroll_dir = way
            self.rate = way * self.cfg["scroll"] * min(0.3 + (size - self.DEAD) / 0.2, 1.8)
        self.out.scroll(self.rate)

    def _end_scroll(self, t):
        self.rate = 0.0
        self.out.scroll(0)
        self._go("wait", t)


class Sorter:
    """Decides which detected hand is your left and which is your right, and
    keeps that steady from frame to frame."""

    def __init__(self):
        self.last = {}

    def __call__(self, t, hands):
        """hands: list of (points, looks_like) with looks_like 'left'/'right'.
        Returns {'left': points or None, 'right': ...}."""
        def cost(side, hand):
            pts, looks = hand
            c = 0.0 if looks == side else 0.25
            if side in self.last and t - self.last[side][0] < 0.5:
                c += min(float(np.hypot(*(pts[9] - self.last[side][1]))), 0.6)
            elif any(t - v[0] < 0.5 for v in self.last.values()):
                c += 0.2                        # more likely the one we were following
            return c
        hands = hands[:2]
        if len(hands) == 2 and np.hypot(*(hands[0][0][9] - hands[1][0][9])) < 0.12:
            # the same hand found twice (happens when it is blurred): keep the
            # copy nearest to where a hand just was
            hands = [min(hands, key=lambda h: min(cost("left", h), cost("right", h)))]
        if len(hands) == 2:
            a = cost("left", hands[0]) + cost("right", hands[1])
            b = cost("left", hands[1]) + cost("right", hands[0])
            got = {"left": hands[0][0], "right": hands[1][0]} if a <= b else \
                  {"left": hands[1][0], "right": hands[0][0]}
        elif hands:
            side = min(("left", "right"), key=lambda s: cost(s, hands[0]))
            got = {side: hands[0][0]}
        else:
            got = {}
        for s, p in got.items():
            self.last[s] = (t, p[9].copy())
        return {"left": got.get("left"), "right": got.get("right")}
