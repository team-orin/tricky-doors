"""
Otopilot uçtan uca testi: sahte oyuna ana menü, bölüm kartı, rastgele popup ve bir ÇÖKME eklenir.
Otopilot hiçbir insan girdisi olmadan bölümü açmalı, popup'ları kapatmalı, çökmeden kurtulmalı,
bölümü bitirip yüzdeyi kaydetmeli.
"""
import sys, os, json, shutil, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, cv2
from fake_game import FakeGame, L
import agent.autopilot as AP


class FakePCGame(FakeGame):
    def __init__(self):
        super().__init__()
        self.mode = 'menu'; self.alive = True; self.popup = False; self.n = 0; self.crashed_once = False
        self.percent = 0

    def is_alive(self): return self.alive
    def restart(self):
        print('   [fake] yeniden başlatıldı'); self.alive = True; self.mode = 'menu'

    def screenshot(self):
        if self.mode == 'menu':
            img = np.full((900, 1600, 3), (120, 60, 30), np.uint8)
            cv2.rectangle(img, (600, 300), (1000, 600), (200, 200, 200), -1)
            cv2.putText(img, 'EP 3', (690, 470), 1, 5, (0, 0, 0), 6)
            cv2.putText(img, f'{self.percent}%', (720, 560), 1, 3, (0, 0, 0), 4)
            return img
        img = super().screenshot()
        if self.popup:
            cv2.rectangle(img, (500, 250), (1100, 650), (230, 230, 230), -1)
            cv2.rectangle(img, (1040, 260), (1090, 310), (0, 0, 200), -1)   # X düğmesi
            cv2.line(img, (1048, 268), (1082, 302), (255, 255, 255), 5); cv2.line(img, (1082, 268), (1048, 302), (255, 255, 255), 5)
        return img

    def tap(self, x, y):
        if self.mode == 'menu':
            if 600 <= x <= 1000 and 300 <= y <= 600: self.mode = 'game'
            return
        if self.popup:
            if 1040 <= x <= 1090 and 260 <= y <= 310: self.popup = False
            return
        self.n += 1
        if self.n % 37 == 0: self.popup = True                       # ara sıra popup
        if self.n == 60 and not self.crashed_once:                  # bir kez çöker
            self.crashed_once = True; self.alive = False; print('   [fake] OYUN ÇÖKTÜ'); return
        super().tap(x, y)
        if self.done: self.percent = 100

    def back(self):
        if self.mode == 'game': self.mode = 'menu'


if __name__ == '__main__':
    tmp = tempfile.mkdtemp(); cwd = os.getcwd(); os.chdir(tmp)
    os.makedirs('data/templates/menu'); os.makedirs('data/templates/popups'); os.makedirs('data/episodes'); os.makedirs('data/screens')
    g = FakePCGame()
    menu = g.screenshot()
    cv2.imwrite('data/templates/menu/episode_03.png', menu[320:450, 620:980])
    g.mode = 'game'; g.done = True; g.scene = 'exit'
    cv2.imwrite('data/templates/menu/episode_complete.png', g.screenshot()[380:470, 340:1260])
    g.popup = True; cv2.imwrite('data/templates/popups/close_x.png', g.screenshot()[255:315, 1035:1095])
    g = FakePCGame()
    ap = AP.Autopilot(g, L)
    res = ap.run([3], steps=800, minutes=5)
    r = json.load(open('data/results.json'))
    print(json.dumps(r, indent=1))
    os.chdir(cwd); shutil.rmtree(tmp)
    print('OTOPİLOT', 'BAŞARILI' if res.get(3) == 100 and g.crashed_once else 'BAŞARISIZ')
