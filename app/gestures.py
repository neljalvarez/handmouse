"""Hand Mouse gesture engine (two hands).

Pure logic, no Windows or camera code. Feed it one frame at a time with
update(t, mover, actor): landmarks of the hand that steers the cursor and of the
hand that presses the buttons, or None when a hand isn't visible.

Landmarks: 21 rows of (x, y) in units of the frame HEIGHT, as in a mirror
(moving your hand right increases x).

  steering hand         other hand                        result
  open, moving          anything relaxed                  move the cursor
  pinch, rest open      anything relaxed                  move it at 1/4 speed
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
# Settings the engine reads. The cut_ values are what Setup measures per person.
DEFAULTS = dict(hand="right", cx=0.72, cy=0.56, reach=100, smoothing=50, push=60, scroll=6, double=True,
                style="direct", desk=False, cut_open=1.12, cut_fist=0.98, cut_thumb=1.22, cut_fold=0.6)


class Hand:
    """Measurements of one hand in one frame."""

    def __init__(self, t, p, cfg):
        self.t = t
        d = lambda a, b: float(np.hypot(*(p[a] - p[b])))
        self.w = max(d(5, 17), 1e-4)            # palm width
        self.l = max(d(0, 9), 1e-4)             # palm length
        c = p[[0, 5, 9, 13, 17]].mean(0)
        self.x, self.y = float(c[0]), float(c[1])
        ext = [d(a, 0) / max(d(b, 0), 1e-4) for a, b in FINGERS]
        self.reach = sum(ext) / 4               # about 1.36 open, 0.7 fist, 0.45 folded
        tip = float(p[0, 1] - p[[8, 12, 16, 20], 1].mean()) / max(self.w, self.l)
        order = sorted(ext)
        self.open3, self.fist3 = order[1], order[2]     # what 3 of the 4 fingers reach at least / at most
        self.up = self.open3 > cfg["cut_open"] and tip > 1.2
        self.fist = self.fist3 < cfg["cut_fist"]
        self.thumb = d(4, 17) / self.w          # thumb tip to little finger knuckle
        self.thumb_out = self.thumb > cfg["cut_thumb"] and self.reach < cfg["cut_fold"]
        # Pinch: thumb on index tip. The other three must be open, so it can never be a fist.
        self.gap = d(4, 8) / max(self.w, self.l)
        self.pinch = self.gap < 0.42 and min(ext[1:]) > cfg["cut_open"]
        self.free = self.up or self.pinch       # steering hand may move the cursor


def push_strength(a, ref):
    """How much bigger the palm looks than in the frames before, and its width then."""
    w0, l0 = (np.percentile([getattr(h, k) for h in ref], 25) for k in "wl")
    gw, gl = a.w / w0, a.l / l0
    return min(gw, (gw * gl) ** (2 / 3)) if gl > 1.02 else 1.0, w0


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
    PRECISE = 0.25         # cursor speed while pinching
    DESK_DROP, DESK_SIZE = 0.14, 0.7    # elbows on desk: box lower and smaller

    def __init__(self, out, screen, cfg):
        self.out, self.cfg = out, cfg
        self.aspect = 16 / 9                    # of the camera picture
        self.home = None                        # where the real cursor is (accelerated style starts there)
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
        self.m_fist = self.precise = False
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
        return "fist" if self.m_fist else "precise" if self.precise else "move"

    # ---- cursor --------------------------------------------------------
    def box(self):
        """Area of the picture that covers the whole screen: cx, cy, w, h."""
        bw = min(0.70 * self.cfg["reach"] / 100.0, 0.5 * self.aspect)
        cy = self.cfg["cy"]
        if self.cfg["desk"]:
            bw *= self.DESK_SIZE
            cy = min(cy + self.DESK_DROP, 0.95 - bw * 0.5625 / 2)
        return self.cfg["cx"] * self.aspect, cy, bw, bw * 0.5625

    def _map(self, h):
        cx, cy, bw, bh = self.box()
        p = self.filter(h.t, np.array([h.x, h.y]))
        return np.array([self.sx + ((p[0] - cx) / bw + 0.5) * self.sw,
                         self.sy + ((p[1] - cy) / bh + 0.5) * self.sh])

    def _anchor(self, t, m):
        """Continue from where the cursor is instead of jumping to the hand."""
        if self.cursor is None:
            middle = (self.sx + self.sw / 2, self.sy + self.sh / 2)
            self.cursor = m if self.cfg["style"] == "direct" else np.array(self.home or middle, float)
        self.offset = self.cursor - m
        self.last_map, self.last_t = m, t

    def _gain(self, t, d):
        """Accelerated style: slow hand = precise, fast hand = crosses the screen."""
        if self.cfg["style"] == "direct":
            return 1.0
        _, _, bw, bh = self.box()
        speed = math.hypot(d[0] / self.sw * bw, d[1] / self.sh * bh) / max(t - self.last_t, 1e-3)
        return float(np.interp(speed, (0.1, 1.0), (0.4, 2.5)))     # speed in frame heights per second

    def _follow(self, t, m):
        d = m - self.last_map
        relative = self.precise or self.cfg["style"] != "direct"
        if relative:
            c = self.cursor + d * self._gain(t, d) * (self.PRECISE if self.precise else 1.0)
        else:
            self.offset = self.offset * max(0.0, 1 - float(np.hypot(*d)) / (0.35 * self.sw))
            c = m + self.offset
        self.last_map, self.last_t = m, t
        self.cursor = np.array([min(max(c[0], self.sx), self.sx + self.sw - 1),
                                min(max(c[1], self.sy), self.sy + self.sh - 1)])
        if relative:
            self.offset = self.cursor - m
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
            a = Hand(t, np.asarray(actor, float)[:, :2], self.cfg)
            self.a_seen = t
            self.a_hist.append(a)
        self._press(t, a, m)
        if m is None:
            return
        hand = self.m_hist[-1]
        if self.mode != "on" or not hand.free or self.act in ("push", "fold", "grip", "scroll"):
            self.frozen = True
            return
        if self.frozen:
            self.frozen = False
            self._anchor(t, m)
        self._follow(t, m)

    def _steer(self, t, pts):
        """Steering hand. Returns the mapped point, or None if not visible."""
        if pts is None:
            if t - self.m_seen > 0.5 and self.act not in ("drag", "scroll"):
                self.mode, self.m_fist, self.precise = "none", False, False
            self.frozen = True
            return None
        h = Hand(t, np.asarray(pts, float)[:, :2], self.cfg)
        self.m_seen = t
        self.m_hist.append(h)
        m = self._map(h)
        if self.mode == "none" and h.up and not h.pinch:
            self.mode, self.mode_t = "ready", t
        elif self.mode == "ready":
            if not h.up or h.pinch:
                self.mode = "none"
            elif t - self.mode_t > 0.15:        # a raised open palm takes control
                self.mode, self.cursor, self.frozen = "on", None, True
                self.track.clear()
        if self.mode == "on":
            last2 = list(self.m_hist)[-2:]
            self.precise = h.pinch and (self.precise or all(x.pinch and x.gap < 0.28 for x in last2))
            recent = [x.fist for x in last2]
            if h.fist and all(recent) and not self.m_fist:
                self.m_fist = True
                if self.act != "scroll":
                    self._rewind(t, 0.15)
            elif h.free:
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
            if not (h.up if hist is None else h.free):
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
        strength, w0 = push_strength(a, ref)
        if strength > 1.38 - 0.30 * self.cfg["push"] / 100.0:        # 1.38 firm .. 1.08 light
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
        if m is None or h is None or not h.free:
            return
        if self.grip_from is None:
            self.grip_from = (t, m, h.x, h.y)
            return
        t0, m0, x0, y0 = self.grip_from
        if math.hypot(h.x - x0, h.y - y0) > self.DRAG_MOVE \
                and (self.precise or h.reach > self.cfg["cut_open"] + 0.13):
            self.out.press()
            self._anchor(t0, m0)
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
        both = a is not None and mh is not None and a.up and mh.free and self._open_for(t, 0.1) \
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
        d = [self.anchor_y[k] - h.y for k, h in (("a", a), ("m", mh))
             if h is not None and not (h.up if k == "a" else h.free)]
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


class Setup:
    """The first-run wizard: watches a few samples of each gesture and works out
    this person's settings. Feed it frames like the Engine; it never clicks."""
    STEPS = ("open", "push", "right", "middle")
    OPEN_TIME, REPS, PAUSE = 1.5, 3, 1.2       # PAUSE: time to read the next step

    def __init__(self, cfg):
        self.cfg = dict(cfg)
        self.step, self.count, self.hint = 0, 0, ""
        self.held, self.t, self.start = 0.0, None, 0.0
        self.open, self.pushes, self.shapes = [], [], {"right": [], "middle": []}
        self._next_try()

    @property
    def done(self):
        return self.step == len(self.STEPS)

    @property
    def progress(self):
        """0 to 1 within this step."""
        return min(self.held / self.OPEN_TIME, 1.0) if self.step == 0 else self.count / self.REPS

    def _next_try(self):
        self.hist, self.buf = deque(maxlen=90), []
        self.peak, self.base, self.armed = 1.0, None, False

    def _next_step(self, t):
        self.step, self.count, self.hint, self.start = self.step + 1, 0, "", t
        self._next_try()

    def update(self, t, mover, actor):
        if self.done:
            return
        dt, self.t = 0.0 if self.t is None else min(t - self.t, 0.1), t
        hands = [None if p is None else Hand(t, np.asarray(p, float)[:, :2], self.cfg) for p in (mover, actor)]
        kind = self.STEPS[self.step]
        if kind == "open":
            self._open(t, dt, hands)
        elif t - self.start < self.PAUSE:
            return
        elif hands[1] is None:
            self.hint = "unseen"
        else:
            if self.hint == "unseen":
                self.hint = ""
            (self._push if kind == "push" else self._close)(t, hands[1])

    def _open(self, t, dt, hands):
        # looser than Hand.up, because this person's cutoffs aren't known yet
        good = [h for h in hands if h is not None and h.reach > 1.0]
        self.hint = "" if len(good) == 2 else "both"
        if len(good) < 2:
            return
        self.open += good
        self.held += dt
        if self.held >= self.OPEN_TIME:
            self.flat = float(np.median([h.reach for h in self.open[1::2]]))
            self._next_step(t)

    def _counted(self, t):
        self.count, self.hint = self.count + 1, ""
        if self.count == self.REPS:
            self._next_step(t)

    def _push(self, t, a):
        if self.base is not None:                       # a push is under way
            self.peak = max(self.peak, min(a.w / self.base[0], (a.w * a.l / self.base[1]) ** (2 / 3)))
            back = a.w / self.base[0] < 1 + (self.peak - 1) * 0.4
            if back or t - self.base[2] > 2.5:
                peak = self.peak
                self._next_try()
                if not back:
                    self.hint = "back"
                elif peak < 1.17:                       # weaker than the lightest setting can catch
                    self.hint = "further"
                else:
                    self.pushes.append(peak)
                    self._counted(t)
            return
        if a.reach < self.flat - 0.3:
            self.hist.clear()
            return
        self.hist.append(a)
        ref = [h for h in self.hist if 0.08 <= t - h.t <= 0.8]
        if len(ref) >= 4:
            strength, w0 = push_strength(a, ref)
            if strength > 1.08:
                self.base = w0, w0 * float(np.percentile([h.l for h in ref], 25)), t
                self.peak = strength

    def _close(self, t, a):
        if a.reach < self.flat - 0.3:
            if self.armed:
                self.buf.append(a)
        elif a.reach > self.flat - 0.15:
            buf, self.buf, self.armed = self.buf, [], True
            if not buf:
                return
            t0, t1 = buf[0].t, buf[-1].t
            steady = [h for h in buf if t0 + 0.12 <= h.t <= t1 - 0.08]     # not while closing or opening
            if t1 - t0 >= 0.4 and len(steady) >= 3:
                self.shapes[self.STEPS[self.step]] += steady
                self._counted(t)
            else:
                self.hint = "hold"

    def result(self):
        """(settings to change, names of the ones that couldn't be told apart).
        Those keep the value they had."""
        out, unsure = {"setup": True}, []
        pick = lambda hs, k, q: float(np.percentile([getattr(h, k) for h in hs], q))
        right, middle = self.shapes["right"], self.shapes["middle"]
        # the weakest push should still click, at two thirds of its size
        need = 1 + (min(self.pushes) - 1) * 0.65
        out["push"] = int(min(max((1.38 - need) / 0.30 * 100, 20), 90))
        # cutoffs sit where the standard ones do between a typical open hand and fist
        lo, hi = pick(right + middle, "fist3", 90), pick(self.open, "open3", 10)
        if hi - lo > 0.2:
            out["cut_fist"] = min(max(lo + 0.42 * (hi - lo), 0.85), 1.08)
            out["cut_open"] = min(max(lo + 0.64 * (hi - lo), out["cut_fist"] + 0.06), 1.2)
        else:
            unsure.append("fist")
        t_in, t_out = pick(middle, "thumb", 85), pick(right, "thumb", 15)
        f_out, f_in = pick(right, "reach", 85), pick(middle, "reach", 15)
        if t_out - t_in > 0.12 or f_in - f_out > 0.12:
            # a measure that doesn't separate the two shapes must not block right clicks
            thumb = (t_in + t_out) / 2 if t_out - t_in > 0.12 else t_out - 0.1
            fold = (f_in + f_out) / 2 if f_in - f_out > 0.08 else max(f_out + 0.08, DEFAULTS["cut_fold"])
            out["cut_thumb"], out["cut_fold"] = min(max(thumb, 0.7), 1.8), min(max(fold, 0.4), 0.95)
        else:
            unsure.append("thumb")
        return out, unsure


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
