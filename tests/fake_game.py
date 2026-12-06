"""
Sahte Tricky Doors: ajanı gerçek oyun olmadan test etmek için küçük bir simülasyon.
3 sahne: oda -> (kapı) -> koridor -> (kilitli kapı: anahtar gerekir) -> ÇIKIŞ.
Anahtar odadaki çekmecede. Envanter şeridi gerçek oyundaki gibi alt kısımda.

Çalıştır: python tests/fake_game.py   -> ajan bölümü bitirirse "🎉" basar ve adım sayısını yazar.
Bu dosya aynı zamanda demo yedeğidir: emülatör çökerse bunu gösterin.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2, random
from interface.device import Device
from perception.screen import LayoutConfig
from agent.explorer import Explorer

W, H = 1600, 900
L = LayoutConfig()


class FakeGame(Device):
    def __init__(self):
        self.scene = 'room'; self.inv = []; self.selected = None
        self.drawer_open = False; self.door_unlocked = False; self.done = False
        self.taps = 0

    # --- çizim ---
    def screenshot(self):
        img = np.zeros((H, W, 3), np.uint8)
        rng = np.random.default_rng({"room": 1, "hall": 2, "exit": 3}[self.scene])
        img[:] = rng.integers(40, 90, 3)            # sahneye özgü arka plan
        for _ in range(25):                           # sahneye özgü doku (hash stabil olsun)
            x, y = rng.integers(0, W), rng.integers(0, 780)
            cv2.circle(img, (int(x), int(y)), int(rng.integers(10, 60)), tuple(int(v) for v in rng.integers(30, 120, 3)), -1)
        if self.scene == 'room':
            cv2.rectangle(img, (300, 500), (520, 700), (40, 80, 160), -1)      # çekmece
            if self.drawer_open:
                cv2.rectangle(img, (300, 560), (520, 700), (20, 40, 90), -1)
                if 'key' not in self.inv: cv2.circle(img, (410, 630), 25, (0, 220, 255), -1)  # anahtar
            cv2.rectangle(img, (1100, 200), (1300, 700), (60, 120, 60), -1)    # kapı -> koridor
        elif self.scene == 'hall':
            cv2.rectangle(img, (700, 150), (950, 700), (90, 40, 40), -1)       # kilitli kapı
            cv2.circle(img, (900, 430), 20, (0, 0, 255) if not self.door_unlocked else (0, 255, 0), -1)
            cv2.rectangle(img, (50, 300), (200, 700), (60, 120, 60), -1)       # geri -> oda
        elif self.scene == 'exit':
            cv2.putText(img, 'EPISODE COMPLETE 100%', (350, 450), 1, 5, (255, 255, 255), 6)
        # HUD: envanter
        cv2.rectangle(img, (200, 790), (1400, 890), (25, 25, 25), -1)
        for i, it in enumerate(self.inv):
            cx = 200 + i * 120 + 60
            cv2.circle(img, (cx, 840), 30, (0, 220, 255), -1)
            if self.selected == it: cv2.circle(img, (cx, 840), 36, (255, 255, 255), 3)
        return img

    # --- oyun mantığı ---
    def tap(self, x, y):
        self.taps += 1
        if 790 <= y <= 890 and 200 <= x <= 1400:          # envanter
            idx = (x - 200) // 120
            self.selected = self.inv[idx] if idx < len(self.inv) else None
            return
        if self.scene == 'room':
            if 300 <= x <= 520 and 500 <= y <= 700:
                if self.drawer_open and 'key' not in self.inv and abs(x - 410) < 60 and abs(y - 630) < 60:
                    self.inv.append('key')
                else:
                    self.drawer_open = True
            elif 1100 <= x <= 1300 and 200 <= y <= 700:
                self.scene = 'hall'
        elif self.scene == 'hall':
            if 700 <= x <= 950 and 150 <= y <= 700:
                if self.door_unlocked:
                    self.scene = 'exit'; self.done = True
                elif self.selected == 'key':
                    self.door_unlocked = True; self.inv.remove('key'); self.selected = None
            elif 50 <= x <= 200 and 300 <= y <= 700:
                self.scene = 'room'
        self.selected = None if not (790 <= y <= 890) else self.selected

    def drag(self, *a, **k): pass
    def wait(self, s=0): pass
    def back(self): pass


if __name__ == '__main__':
    random.seed(0)
    game = FakeGame()
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tmp:
        ex = Explorer(game, L, os.path.join(tmp, 'graph.json'), screens_dir=tmp)
        ok = ex.run(max_steps=600, goal_check=lambda img: game.done)
        print('BİTTİ' if ok else 'BİTMEDİ', '| toplam tıklama:', game.taps, '| sahne sayısı:', len(ex.kg.scenes))
