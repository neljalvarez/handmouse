"""Windows side: cursor movement, buttons, wheel, cursor icon, hotkey."""
import ctypes
import os
import threading
import time
from ctypes import wintypes as wt

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
ULONG_PTR = ctypes.c_size_t


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wt.LONG), ("dy", wt.LONG), ("mouseData", wt.DWORD),
                ("dwFlags", wt.DWORD), ("time", wt.DWORD), ("dwExtraInfo", ULONG_PTR)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wt.DWORD), ("mi", MOUSEINPUT)]


user32.SendInput.argtypes = [wt.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
user32.LoadImageW.restype = wt.HANDLE
user32.LoadImageW.argtypes = [wt.HINSTANCE, ctypes.c_void_p, wt.UINT, ctypes.c_int, ctypes.c_int, wt.UINT]
user32.CopyImage.restype = wt.HANDLE
user32.CopyImage.argtypes = [wt.HANDLE, wt.UINT, ctypes.c_int, ctypes.c_int, wt.UINT]
user32.SetSystemCursor.argtypes = [wt.HANDLE, wt.DWORD]
user32.SystemParametersInfoW.argtypes = [wt.UINT, wt.UINT, ctypes.c_void_p, wt.UINT]

MOVE, LDOWN, LUP, WHEEL = 0x1, 0x2, 0x4, 0x800
# button: down flag, up flag, data
BUTTONS = {"left": (0x2, 0x4, 0), "right": (0x8, 0x10, 0), "middle": (0x20, 0x40, 0),
           "side1": (0x80, 0x100, 1), "side2": (0x80, 0x100, 2)}
ABSOLUTE, VIRTUALDESK = 0x8000, 0x4000


def dpi_aware():
    try:
        user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        user32.SetProcessDPIAware()


def desktop():
    g = user32.GetSystemMetrics
    return g(76), g(77), g(78), g(79)


def screen(all_monitors):
    if all_monitors:
        return desktop()
    return 0, 0, user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)


def cursor_pos():
    p = wt.POINT()
    return (p.x, p.y) if user32.GetCursorPos(ctypes.byref(p)) else None


def _send(flags, x=0, y=0, data=0):
    i = INPUT(0, MOUSEINPUT(int(x), int(y), data & 0xFFFFFFFF, flags, 0, 0))
    user32.SendInput(1, ctypes.byref(i), ctypes.sizeof(INPUT))


def _send_move(px, py):
    vx, vy, vw, vh = desktop()
    _send(MOVE | ABSOLUTE | VIRTUALDESK,
          ((px - vx) * 65536 + 32768) // max(vw, 1), ((py - vy) * 65536 + 32768) // max(vh, 1))


# ---- cursor icon -------------------------------------------------------
IDC_HAND = 32649
REPLACED = (32512, 32513, 32649)       # arrow, text beam, link hand
SPI_SETCURSORS = 0x57


def restore_cursors():
    user32.SystemParametersInfoW(SPI_SETCURSORS, 0, None, 0)


class HandCursor:
    """Shows Windows' own hand cursor everywhere, and a closed hand on a drag."""

    def __init__(self, grab_file):
        self.grab_file, self.kind = grab_file, None
        restore_cursors()                                  # clean up after a crash
        # private copy, because the link hand itself is replaced while dragging
        shared = user32.LoadImageW(None, IDC_HAND, 2, 0, 0, 0x8000)
        self.hand = user32.CopyImage(shared, 2, 0, 0, 0) if shared else None
        size = user32.GetSystemMetrics(13) or 32
        self.grab = user32.LoadImageW(None, ctypes.c_wchar_p(grab_file), 2, size, size, 0x10) \
            if os.path.exists(grab_file) else None

    def show(self, kind):
        """kind: 'hand', 'grab' or None for the normal Windows cursors."""
        if kind == self.kind:
            return
        self.kind = kind
        src = {"hand": self.hand, "grab": self.grab or self.hand}.get(kind)
        if not src:
            restore_cursors()
            return
        for cid in REPLACED:
            c = user32.CopyImage(src, 2, 0, 0, 0)          # SetSystemCursor eats it
            if c:
                user32.SetSystemCursor(c, cid)


# ---- mouse -------------------------------------------------------------
class Mouse:
    """Receives engine commands. A 120 Hz thread glides the cursor between
    camera frames, plays smooth scrolling, and backs off if the real mouse moves."""

    def __init__(self, cfg, on_event):
        self.cfg, self.on_event = cfg, on_event
        self.lock = threading.RLock()
        self.target = self.cur = self.sent = None
        self.held = False
        self.wheel = self.speed = 0.0
        self.yield_until = 0.0
        self.took_over = False
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    @property
    def yielding(self):
        return time.perf_counter() < self.yield_until

    def stop(self):
        self.running = False
        self.thread.join(1)
        with self.lock:
            if self.held:
                _send(LUP)
                self.held = False

    def park(self):
        """No hand in view: stop steering."""
        with self.lock:
            self.target = self.cur = self.sent = None
            self.speed = 0.0

    def _loop(self):
        last = time.perf_counter()
        ctypes.WinDLL("winmm").timeBeginPeriod(1)
        try:
            while self.running:
                time.sleep(1 / 120)
                now = time.perf_counter()
                dt, last = now - last, now
                with self.lock:
                    self._glide(now, dt)
                    self._roll(dt)
        finally:
            ctypes.WinDLL("winmm").timeEndPeriod(1)

    def _glide(self, now, dt):
        if self.target is None:
            return
        real = cursor_pos()
        if real is None:                                   # UAC / lock screen
            return
        if self.sent and max(abs(real[0] - self.sent[0]), abs(real[1] - self.sent[1])) > 14:
            self.yield_until = now + 1.0                   # you grabbed the mouse
            self.took_over = True
            self.speed = 0.0
            self.target = self.cur = self.sent = None
            return
        if self.cur is None:
            self.cur = [float(real[0]), float(real[1])]
        k = 1 - 2.718281828 ** (-dt / 0.028)
        self.cur[0] += (self.target[0] - self.cur[0]) * k
        self.cur[1] += (self.target[1] - self.cur[1]) * k
        self._put(round(self.cur[0]), round(self.cur[1]))

    def _put(self, x, y):
        if (x, y) != self.sent:
            _send_move(x, y)
            self.sent = (x, y)

    def _roll(self, dt):
        """Turn the wheel at a steady speed while both fists are away from rest."""
        if not self.speed:
            self.wheel = 0.0
            return
        self.wheel += self.speed * 120 * dt
        if abs(self.wheel) >= 30:                          # quarter notches = smooth
            step = int(self.wheel / 30) * 30
            _send(WHEEL, data=step)
            self.wheel -= step

    # engine callbacks
    def move(self, x, y):
        with self.lock:
            if not self.yielding:
                self.target = (float(x), float(y))

    def _land(self):
        """Be exactly on the target before pressing a button."""
        if self.target:
            self.cur = list(self.target)
            self._put(round(self.cur[0]), round(self.cur[1]))

    def click(self, button, n):
        with self.lock:
            if self.yielding:
                return
            self._land()
            dn, up, data = BUTTONS[button]
            for _ in range(n):
                _send(dn, data=data)
                time.sleep(0.02)
                _send(up, data=data)
                time.sleep(0.03)
        self.on_event("double" if n == 2 else button)

    def press(self):
        with self.lock:
            if self.yielding:
                return
            self._land()
            _send(LDOWN)
            self.held = True
        self.on_event("grab")

    def release(self):
        with self.lock:
            if not self.held:
                return
            if not self.yielding:
                self._land()
            _send(LUP)
            self.held = False
        self.on_event("drop")

    def scroll(self, speed):
        """Wheel notches per second, up positive. 0 stops."""
        with self.lock:
            self.speed = 0.0 if self.yielding else speed


# ---- global hotkey -----------------------------------------------------
def hotkey(callback):
    """Ctrl + Alt + H from any program."""
    def loop():
        if not user32.RegisterHotKey(None, 1, 0x4000 | 0x2 | 0x1, 0x48):
            return
        msg = wt.MSG()
        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == 0x0312:
                callback()
    threading.Thread(target=loop, daemon=True).start()
