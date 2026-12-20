"""
Tricky Doors — bilgisayara (Steam/Windows) kurulu sürümü elsiz yöneten arayüz.

Ne yapar:
  - Oyunu kendisi başlatır (steam://rungameid/2552850 veya verilen .exe yolu).
  - Pencereyi başlığından bulur, öne getirir, istemci (client) alanını SABİT boyuta getirir.
  - Ekran görüntüsünü yalnız oyunun istemci alanından alır (mss) ve hep aynı mantıksal boyuta
    (varsayılan 1600x900) ölçekler -> kalibrasyon pencere boyutundan/monitörden bağımsız.
  - Tıklamaları Windows API ile (SetCursorPos + SendInput) gönderir; ek paket gerektirmez.
  - Oyun kapanır/çökerse is_alive() False döner, ensure_running() yeniden açar.
  - FAILSAFE: siz fareyi oynatırsanız (ajanın koyduğu yerden uzaklaştırırsanız) ajan durur.
    Acil durdurma: fareyi ekranın sol-üst köşesine götürün ya da Ctrl+C.

Gereksinim: Windows, Python 3.10+, `pip install mss opencv-python numpy`.
ÖNEMLİ: Windows ekran ölçeklendirmesi (%125, %150) koordinatları kaydırır; bu modül
süreç DPI farkındalığını açarak bunu düzeltir. Yine de mümkünse oyunu PENCERE modunda çalıştırın.
"""
from __future__ import annotations
import ctypes, os, subprocess, sys, time
from ctypes import wintypes
from typing import Optional, Tuple
import numpy as np
import cv2

from interface.device import Device

STEAM_APPID = 2552850


class AgentInterrupted(Exception):
    """Kullanıcı fareyi oynattı -> güvenli durdurma."""


if sys.platform == 'win32':
    user32 = ctypes.WinDLL('user32', use_last_error=True)
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)   # per-monitor DPI aware
    except Exception:
        try: user32.SetProcessDPIAware()
        except Exception: pass

    INPUT_MOUSE = 0
    MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP = 0x0002, 0x0004

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [('dx', wintypes.LONG), ('dy', wintypes.LONG), ('mouseData', wintypes.DWORD),
                    ('dwFlags', wintypes.DWORD), ('time', wintypes.DWORD), ('dwExtraInfo', ctypes.c_size_t)]

    class INPUT(ctypes.Structure):
        class _U(ctypes.Union):
            _fields_ = [('mi', MOUSEINPUT)]
        _anonymous_ = ('u',)
        _fields_ = [('type', wintypes.DWORD), ('u', _U)]


def _mouse(flag: int):
    inp = INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(0, 0, 0, flag, 0, 0))
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))


class WindowsGame(Device):
    def __init__(self, title: str = 'Tricky Doors', logical_size: Tuple[int, int] = (1600, 900),
                 window_client_size: Optional[Tuple[int, int]] = (1600, 900), exe_path: Optional[str] = None,
                 launch: bool = True, failsafe: bool = True):
        if sys.platform != 'win32':
            raise RuntimeError('WindowsGame yalnız Windows\'ta çalışır. Diğer sistemlerde PCDevice kullanın.')
        import mss
        self.sct = mss.mss()
        self.title = title.lower()
        self.W, self.H = logical_size
        self.client_size = window_client_size
        self.exe_path = exe_path
        self.failsafe = failsafe
        self.hwnd = None
        self._last_cursor: Optional[Tuple[int, int]] = None
        if launch:
            self.ensure_running()
        else:
            self.hwnd = self._find_window()

    # ---------------- pencere yönetimi ----------------
    def _find_window(self):
        found = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def cb(hwnd, _):
            if user32.IsWindowVisible(hwnd):
                n = user32.GetWindowTextLengthW(hwnd)
                if n:
                    buf = ctypes.create_unicode_buffer(n + 1)
                    user32.GetWindowTextW(hwnd, buf, n + 1)
                    if self.title in buf.value.lower() and 'steam' not in buf.value.lower():
                        found.append(hwnd)
            return True
        user32.EnumWindows(cb, 0)
        return found[0] if found else None

    def is_alive(self) -> bool:
        return bool(self.hwnd) and bool(user32.IsWindow(self.hwnd))

    def launch(self):
        print('[WIN] oyun başlatılıyor...')
        if self.exe_path:
            subprocess.Popen([self.exe_path], cwd=os.path.dirname(self.exe_path))
        else:
            os.startfile(f'steam://rungameid/{STEAM_APPID}')

    def ensure_running(self, timeout: float = 120):
        self.hwnd = self._find_window()
        if self.hwnd:
            self._prepare_window(); return
        self.launch()
        t0 = time.time()
        while time.time() - t0 < timeout:
            time.sleep(2)
            self.hwnd = self._find_window()
            if self.hwnd:
                time.sleep(8)               # yükleme ekranı / logo
                self._prepare_window()
                print('[WIN] oyun penceresi hazır')
                return
        raise RuntimeError('Oyun penceresi bulunamadı (başlık doğru mu? title= parametresi)')

    def _prepare_window(self):
        user32.ShowWindow(self.hwnd, 9)                      # SW_RESTORE
        if self.client_size:
            cw, ch = self.client_size
            wr, cr = wintypes.RECT(), wintypes.RECT()
            user32.GetWindowRect(self.hwnd, ctypes.byref(wr)); user32.GetClientRect(self.hwnd, ctypes.byref(cr))
            bw = (wr.right - wr.left) - cr.right; bh = (wr.bottom - wr.top) - cr.bottom
            user32.SetWindowPos(self.hwnd, 0, 40, 40, cw + bw, ch + bh, 0x0004)   # SWP_NOZORDER
        self.focus()

    def focus(self):
        # Windows bazen SetForegroundWindow'u reddeder; ALT tuşu hilesi ile izin alınır
        user32.keybd_event(0x12, 0, 0, 0); user32.keybd_event(0x12, 0, 2, 0)
        user32.SetForegroundWindow(self.hwnd)
        time.sleep(0.2)

    def _client_rect(self) -> Tuple[int, int, int, int]:
        cr = wintypes.RECT(); user32.GetClientRect(self.hwnd, ctypes.byref(cr))
        pt = wintypes.POINT(0, 0); user32.ClientToScreen(self.hwnd, ctypes.byref(pt))
        return pt.x, pt.y, cr.right, cr.bottom

    # ---------------- Device arayüzü ----------------
    def screenshot(self) -> np.ndarray:
        if not self.is_alive():
            self.ensure_running()
        x, y, w, h = self._client_rect()
        if w < 50 or h < 50:                                # simge durumuna küçültülmüş
            self._prepare_window(); x, y, w, h = self._client_rect()
        shot = np.array(self.sct.grab({'left': x, 'top': y, 'width': w, 'height': h}))
        img = cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)
        return cv2.resize(img, (self.W, self.H), interpolation=cv2.INTER_AREA) if (w, h) != (self.W, self.H) else img

    def _to_screen(self, x: float, y: float) -> Tuple[int, int]:
        cx, cy, w, h = self._client_rect()
        return int(cx + x * w / self.W), int(cy + y * h / self.H)

    def _check_failsafe(self):
        if not self.failsafe:
            return
        pt = wintypes.POINT(); user32.GetCursorPos(ctypes.byref(pt))
        if pt.x <= 2 and pt.y <= 2:
            raise AgentInterrupted('Fare sol-üst köşede: acil durdurma')
        if self._last_cursor and (abs(pt.x - self._last_cursor[0]) > 25 or abs(pt.y - self._last_cursor[1]) > 25):
            raise AgentInterrupted('Kullanıcı fareyi oynattı: ajan durduruldu')

    def _move(self, sx: int, sy: int):
        user32.SetCursorPos(sx, sy); self._last_cursor = (sx, sy)

    def tap(self, x, y):
        self._check_failsafe()
        guard = getattr(self, "input_guard", None)
        if guard:
            guard()
        elif user32.GetForegroundWindow() != self.hwnd:
            self.focus()
        sx, sy = self._to_screen(x, y)
        self._move(sx, sy); time.sleep(0.04)
        if guard:
            guard()
        _mouse(MOUSEEVENTF_LEFTDOWN); time.sleep(0.06); _mouse(MOUSEEVENTF_LEFTUP)

    def drag(self, x1, y1, x2, y2, ms: int = 300):
        self._check_failsafe()
        a, b = self._to_screen(x1, y1), self._to_screen(x2, y2)
        guard = getattr(self, "input_guard", None)
        if guard:
            guard()
        self._move(*a); time.sleep(0.05)
        if guard:
            guard()
        _mouse(MOUSEEVENTF_LEFTDOWN)
        steps = max(8, ms // 15)
        try:
            for i in range(1, steps + 1):
                if guard and not guard.cloud_ready():
                    break
                self._move(int(a[0] + (b[0] - a[0]) * i / steps), int(a[1] + (b[1] - a[1]) * i / steps))
                time.sleep(ms / 1000 / steps)
        finally:
            _mouse(MOUSEEVENTF_LEFTUP)
        if guard:
            guard()

    def back(self):
        # ESC tuşu (oyun menüsünde geri / popup kapatma)
        user32.keybd_event(0x1B, 0, 0, 0); user32.keybd_event(0x1B, 0, 2, 0)

    def restart(self):
        print('[WIN] oyun yeniden başlatılıyor')
        if self.is_alive():
            user32.PostMessageW(self.hwnd, 0x0010, 0, 0)   # WM_CLOSE
            time.sleep(5)
        self.hwnd = None
        self.ensure_running()
