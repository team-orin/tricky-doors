"""
OTOPİLOT — insan müdahalesi olmadan çoklu bölüm koşusu.

  python main.py autopilot --episodes 3,4,5 --vlm --steps 600 --minutes 45

Döngü (her bölüm için):
  1. Oyun açık değilse aç (WindowsGame.ensure_running).
  2. Ana menü -> bölüm kartını bul (şablon; yoksa VLM 'locate') -> tıkla.
  3. Explorer'ı çalıştır. Her adımdan önce pre_step():
       - oyun çöktüyse yeniden başlat ve bölüme geri dön (oyun ilerlemeyi kendisi kaydeder),
       - popup/diyalog/reklam varsa kapat (kapatma şablonları; yoksa ESC),
       - aynı ekranda çok uzun takılı kaldıysa ESC.
  4. Bölüm bitti şablonu görülürse ya da adım/süre bütçesi dolarsa -> menüye dön.
  5. Bölüm seçim ekranındaki % değerini oku (OCR -> yoksa VLM) -> data/results.json'a 'test' olarak yaz.

Bir kerelik hazırlık (DEV bölümlerinde, ödev kuralına uygun): data/templates/menu/ ve
data/templates/popups/ klasörlerine birkaç küçük şablon kesin (tools/calibrate.py, 's' tuşu):
  menu/play.png               ana menüdeki oyna düğmesi
  menu/episode_03.png ...     bölüm kartları (yoksa VLM bulur)
  menu/episode_complete.png   bölüm sonu ekranının ayırt edici bir parçası
  menu/home.png               oyun içindeki menü/ev düğmesi
  popups/close_*.png          popup kapatma (X) düğmeleri
Hiç şablon yoksa da çalışır: VLM devreye girer (daha yavaş).
"""
from __future__ import annotations
import json, os, time, glob, re
from typing import Dict, List, Optional, Tuple
import numpy as np
import cv2

from perception.screen import LayoutConfig, change_ratio
from agent.explorer import Explorer
from agent.minigame_runner import MiniGameRunner


def _load_templates(folder: str) -> Dict[str, np.ndarray]:
    out = {}
    for f in glob.glob(os.path.join(folder, '*.png')):
        img = cv2.imread(f)
        if img is not None:
            out[os.path.splitext(os.path.basename(f))[0]] = img
    return out


def find_template(img: np.ndarray, tpl: np.ndarray, thr: float = 0.82) -> Optional[Tuple[int, int]]:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); t = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY)
    if t.shape[0] >= g.shape[0] or t.shape[1] >= g.shape[1]:
        return None
    _, mx, _, loc = cv2.minMaxLoc(cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED))
    return (loc[0] + t.shape[1] // 2, loc[1] + t.shape[0] // 2) if mx >= thr else None


class Autopilot:
    def __init__(self, device, layout: LayoutConfig, advisor=None, results_path: str = 'data/results.json',
                 percent_regions: Optional[Dict[str, List[int]]] = None):
        self.dev = device
        self.layout = layout
        self.advisor = advisor
        self.results_path = results_path
        self.menu = _load_templates('data/templates/menu')
        self.popups = _load_templates('data/templates/popups')
        self.percent_regions = percent_regions or {}   # {"3": [x,y,w,h]} bölüm kartında % yazısının kutusu
        self.current_episode: Optional[int] = None
        self._same_screen_count = 0
        self._last_img: Optional[np.ndarray] = None

    # ---------------- yardımcılar ----------------
    def _wait_stable(self, timeout: float = 6.0) -> np.ndarray:
        """Animasyon/yükleme bitene kadar bekle (iki ardışık kare neredeyse aynı)."""
        prev = self.dev.screenshot(); t0 = time.time()
        while time.time() - t0 < timeout:
            time.sleep(0.5)
            cur = self.dev.screenshot()
            if change_ratio(prev, cur) < 0.002:
                return cur
            prev = cur
        return prev

    def _find(self, img, key: str, vlm_desc: Optional[str] = None) -> Optional[Tuple[int, int]]:
        if key in self.menu:
            p = find_template(img, self.menu[key])
            if p: return p
        if vlm_desc and self.advisor:
            try:
                return self.advisor.locate(img, vlm_desc)
            except Exception as e:
                print('[AP] VLM locate hata', e)
        return None

    # ---------------- menü ----------------
    def go_to_menu(self, tries: int = 6):
        for _ in range(tries):
            img = self._wait_stable()
            if self._find(img, 'play') or any(k.startswith('episode_') and find_template(img, v) for k, v in self.menu.items()):
                return True
            p = self._find(img, 'home', 'oyun içindeki ana menüye dönüş / ev / menü düğmesi')
            if p: self.dev.tap(*p)
            else: self.dev.back()
            time.sleep(1.5)
        return False

    def open_episode(self, ep: int, max_scroll: int = 8) -> bool:
        self.go_to_menu()
        img = self._wait_stable()
        p = self._find(img, 'play', 'oyunu başlatan OYNA / PLAY düğmesi')
        if p:
            self.dev.tap(*p); img = self._wait_stable()
        for i in range(max_scroll):
            p = self._find(img, f'episode_{ep:02d}', f'{ep}. bölümün (episode {ep}) kartı veya kapısı')
            if p:
                from evaluation.metrics import current
                if current() and str(ep) in self.percent_regions:
                    self._initial_percent = self._ocr_percent(img, ep)
                self.dev.tap(*p); time.sleep(1.0)
                img = self._wait_stable(10)
                # bölüm detay ekranında "oyna/devam" düğmesi olabilir
                q = self._find(img, 'continue', 'bölümü başlatan / devam ettiren düğme')
                if q: self.dev.tap(*q); self._wait_stable(10)
                self.current_episode = ep
                print(f'[AP] bölüm {ep} açıldı')
                return True
            # kartlar yatay listelenir: sağdan sola kaydır
            W, H = self.layout.width, self.layout.height
            self.dev.drag(int(W * 0.8), H // 2, int(W * 0.2), H // 2, 500)
            img = self._wait_stable()
        print(f'[AP] bölüm {ep} bulunamadı')
        return False

    # ---------------- adım öncesi kontrol (Explorer.pre_step) ----------------
    def pre_step(self, img: np.ndarray) -> bool:
        # 1) çökme
        if hasattr(self.dev, 'is_alive') and not self.dev.is_alive():
            self.dev.restart()
            if self.current_episode: self.open_episode(self.current_episode)
            return True
        # 2) popup kapatma
        for name, tpl in self.popups.items():
            p = find_template(img, tpl, 0.85)
            if p:
                print(f'[AP] popup kapatıldı ({name})'); self.dev.tap(*p); time.sleep(0.8)
                return True
        # 3) takılma: ekran 25 adım boyunca hiç değişmediyse ESC
        if self._last_img is not None and change_ratio(self._last_img, img) < 0.0005:
            self._same_screen_count += 1
        else:
            self._same_screen_count = 0
        self._last_img = img
        if self._same_screen_count >= 25:
            self._same_screen_count = 0
            self.dev.back(); time.sleep(1)
            return True
        return False

    def episode_complete(self, img: np.ndarray) -> bool:
        return 'episode_complete' in self.menu and find_template(img, self.menu['episode_complete'], 0.8) is not None

    # ---------------- skor okuma ----------------
    def read_percent(self, ep: int) -> Optional[float]:
        self.go_to_menu()
        img = self._wait_stable()
        # bölüm kartı görünür olana kadar kaydır
        for _ in range(8):
            if self._find(img, f'episode_{ep:02d}') or not self.menu: break
            W, H = self.layout.width, self.layout.height
            self.dev.drag(int(W * 0.8), H // 2, int(W * 0.2), H // 2, 500); img = self._wait_stable()
        cv2.imwrite(f'data/screens/score_ep{ep:02d}.png', img)   # kanıt (rapora koyun)
        pct = self._ocr_percent(img, ep)
        if pct is not None:
            return pct
        if self.advisor:
            try:
                return self.advisor.read_percent(img, ep)
            except Exception as e:
                print('[AP] VLM yüzde hata', e)
        return None

    def _ocr_percent(self, img, ep):
        reg = self.percent_regions.get(str(ep))
        if reg:
            try:
                import pytesseract
                x, y, w, h = reg
                crop = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
                crop = cv2.threshold(cv2.resize(crop, None, fx=3, fy=3), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
                txt = pytesseract.image_to_string(crop, config='--psm 7 -c tessedit_char_whitelist=0123456789%')
                m = re.search(r'(\d{1,3})', txt)
                if m and int(m.group(1)) <= 100: return float(m.group(1))
            except Exception as e:
                print('[AP] OCR hata', e)
        return None

    def _record(self, ep: int, pct: Optional[float], graph: str, extra: dict):
        from evaluation.metrics import emit
        initial = getattr(self,"_initial_percent",None)
        gain = pct-initial if initial is not None and pct is not None else None
        emit("Episodes", episode=ep, percent=pct, start=initial, gain=gain,
             completion_s=extra.get("seconds") if extra.get("finished") else None, **extra)
        r = json.load(open(self.results_path)) if os.path.exists(self.results_path) else {'episodes': {}}
        key = f'ep{ep:02d}'
        r['episodes'].setdefault(key, {})
        r['episodes'][key].update({'split': 'test', 'percent': pct if pct is not None else 0, 'graph': graph,
                                   'autopilot': True, **extra})
        json.dump(r, open(self.results_path, 'w'), indent=2)

    # ---------------- ana döngü ----------------
    def run(self, episodes: List[int], steps: int = 600, minutes: float = 45):
        summary = {}
        for ep in episodes:
            self._initial_percent = None
            print(f'\n========== BÖLÜM {ep} ==========')
            t0 = time.time()
            if not self.open_episode(ep):
                self._record(ep, None, '', {'error': 'episode_not_found'}); continue
            graph = f'data/episodes/ep{ep:02d}_graph.json'
            mg = MiniGameRunner(f'data/episodes/ep{ep:02d}.json', advisor=self.advisor)
            ex = Explorer(self.dev, self.layout, graph, advisor=self.advisor, minigame_detector=mg,
                          screens_dir=f'data/screens/ep{ep:02d}', pre_step=self.pre_step)
            done = ex.run(max_steps=steps, goal_check=self.episode_complete, max_seconds=minutes * 60)
            if done:
                time.sleep(3)
            pct = 100.0 if done else self.read_percent(ep)
            if done and self.menu:   # bittiyse de ekrandan teyit al
                read = self.read_percent(ep); pct = read if read is not None else pct
            self._record(ep, pct, graph, {'steps': ex.step_no, 'seconds': round(time.time() - t0),
                                          'scenes': len(ex.kg.scenes), 'finished': bool(done)})
            summary[ep] = pct
            print(f'[AP] bölüm {ep}: %{pct}')
        vals = [v for v in summary.values() if v is not None]
        print('\nSONUÇ:', summary, '| ortalama: %.1f' % (sum(vals) / len(vals) if vals else 0))
        return summary
