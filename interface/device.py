"""
Oyunla iletişim katmanı. Üç arka uç (backend):

  ADBDevice     : Android emülatör/telefon (BlueStacks, LDPlayer, gerçek cihaz). Tam otomasyon.
                  Gereksinim: Android platform-tools kurulu, `adb devices` cihazı görüyor.
  PCDevice      : Steam sürümü, pencereyi ekranda yakalar (mss) ve pyautogui ile tıklar.
  ManualDevice  : Hocanın izin verdiği mod. Ekran görüntüsünü siz yüklersiniz, AI aksiyonu
                  söyler, siz oyunda uygularsınız. Demo yedeği olarak da kullanılır.

Hepsi aynı arayüzü sunar: screenshot() -> BGR numpy, tap(x, y), drag(x1,y1,x2,y2), back().
Koordinatlar her zaman "ekran görüntüsü pikseli" cinsindendir; ölçekleme burada halledilir.
"""
from __future__ import annotations
import subprocess, time, os
from typing import Optional, Tuple
import numpy as np
import cv2


class Device:
    def screenshot(self) -> np.ndarray: raise NotImplementedError
    def tap(self, x: int, y: int): raise NotImplementedError
    def drag(self, x1, y1, x2, y2, ms: int = 300): raise NotImplementedError
    def back(self): pass
    def wait(self, s: float = 0.8): time.sleep(s)


class ADBDevice(Device):
    def __init__(self, serial: Optional[str] = None, adb: str = 'adb'):
        self.base = [adb] + (['-s', serial] if serial else [])
        out = subprocess.run(self.base + ['shell', 'wm', 'size'], capture_output=True, text=True).stdout
        # "Physical size: 1600x900"
        w, h = out.strip().split(':')[-1].strip().split('x')
        self.w, self.h = int(w), int(h)

    def screenshot(self) -> np.ndarray:
        png = subprocess.run(self.base + ['exec-out', 'screencap', '-p'], capture_output=True).stdout
        img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError('ADB ekran görüntüsü alınamadı')
        return img

    def tap(self, x: int, y: int):
        subprocess.run(self.base + ['shell', 'input', 'tap', str(int(x)), str(int(y))])

    def drag(self, x1, y1, x2, y2, ms: int = 300):
        subprocess.run(self.base + ['shell', 'input', 'swipe', *map(lambda v: str(int(v)), (x1, y1, x2, y2)), str(ms)])

    def back(self):
        subprocess.run(self.base + ['shell', 'input', 'keyevent', '4'])


class PCDevice(Device):
    """Steam/Windows: oyun penceresinin ekran bölgesi (left, top, width, height)."""
    def __init__(self, region: Tuple[int, int, int, int]):
        import mss, pyautogui  # pip install mss pyautogui
        self.sct = mss.mss(); self.pag = pyautogui
        self.left, self.top, self.w, self.h = region
        self.pag.PAUSE = 0.05

    def screenshot(self) -> np.ndarray:
        shot = self.sct.grab({'left': self.left, 'top': self.top, 'width': self.w, 'height': self.h})
        return cv2.cvtColor(np.array(shot), cv2.COLOR_BGRA2BGR)

    def tap(self, x, y):
        self.pag.click(self.left + x, self.top + y)

    def drag(self, x1, y1, x2, y2, ms=300):
        self.pag.moveTo(self.left + x1, self.top + y1)
        self.pag.dragTo(self.left + x2, self.top + y2, duration=ms / 1000, button='left')


class ManualDevice(Device):
    """
    Yarı-otomatik mod. screenshot(): data/screens/current.png dosyasını okur
    (siz oyundan alıp buraya kopyalarsınız). tap(): yapılacak aksiyonu ekrana yazar ve
    sizin uygulayıp yeni ekran görüntüsünü koymanızı bekler (Enter).
    """
    def __init__(self, path: str = 'data/screens/current.png'):
        self.path = path

    def screenshot(self) -> np.ndarray:
        while not os.path.exists(self.path):
            input(f'Ekran görüntüsünü {self.path} olarak kaydedip Enter\'a basın...')
        img = cv2.imread(self.path)
        return img

    def tap(self, x, y):
        print(f'>>> AKSİYON: ({int(x)}, {int(y)}) noktasına TIKLA. Uygulayıp yeni ekran görüntüsünü kaydedin.')
        input('Enter...')

    def drag(self, x1, y1, x2, y2, ms=300):
        print(f'>>> AKSİYON: ({int(x1)},{int(y1)}) -> ({int(x2)},{int(y2)}) SÜRÜKLE.')
        input('Enter...')

    def wait(self, s=0.0):
        pass
