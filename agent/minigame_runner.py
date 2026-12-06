"""
Mini-oyun köprüsü: ekranı tanı -> parse et -> çöz -> tıkla.

Tanıma: data/templates/minigames/<tip>_<ad>.png şablonları (mini-oyunun köşe/çerçeve/başlık
parçası) ile template matching. Her bölümde yeni bir mini-oyun gördüğünüzde çerçevesinden
küçük bir kırpıntı alıp buraya koyun; parametrelerini (satır/sütun/tahta) data/episodes/epN.json'a yazın.

Beklenen JSON kaydı örneği (data/episodes/ep01.json):
{
  "minigames": {
    "lights_bonfire": {"type": "lights", "rows": 3, "cols": 3, "board": [620, 250, 360, 360]},
    "pipes_cellar":   {"type": "pipes",  "rows": 4, "cols": 4, "board": [560, 200, 480, 480],
                       "open_edges": [[0,0,8],[3,3,2]]},
    "slide_portrait": {"type": "sliding","rows": 3, "cols": 3, "board": [600, 220, 400, 400],
                       "preview": [1100, 220, 200, 200]}
  }
}
"""
from __future__ import annotations
import json, os
from typing import Dict, Optional
import numpy as np
import cv2

from solvers import sliding, pipes, lights_out, maze
from perception import minigame_parsers as MP


class MiniGameRunner:
    AUTO_TYPES = {'sliding', 'pipes', 'lights'}   # ekrandan otomatik parse edebildiğimiz tipler

    def __init__(self, episode_json: str, templates_dir: str = 'data/templates/minigames', match_thr: float = 0.8,
                 advisor=None):
        self.episode_json = episode_json
        self.cfg = json.load(open(episode_json)).get('minigames', {}) if os.path.exists(episode_json) else {}
        self.advisor = advisor                     # vlm.advisor.Advisor -> otomatik mini-oyun tanıma
        self.auto: Dict[str, dict] = {}            # sahne_id -> {cfg..., 'fp': parmak izi}
        self.failed: Dict[str, int] = {}           # sahne_id -> başarısız deneme sayısı
        self.templates: Dict[str, np.ndarray] = {}
        if os.path.isdir(templates_dir):
            for f in os.listdir(templates_dir):
                if f.endswith('.png'):
                    self.templates[f[:-4]] = cv2.imread(os.path.join(templates_dir, f))
        self.thr = match_thr
        self.last: Optional[str] = None

    # ---------- elsiz mod: VLM ile otomatik kayıt ----------
    def auto_register(self, scene_id: str, img: np.ndarray, fp) -> Optional[dict]:
        """Yeni sahne açıldığında bir kez çağrılır. VLM 'bu bir mini-oyun' derse kaydı otomatik oluşturur."""
        if self.advisor is None or self.detect_templates(img):
            return None
        d = self.advisor.describe_minigame(img)
        if not d.get('is_minigame') or d.get('type') not in self.AUTO_TYPES:
            return None
        H, W = img.shape[:2]
        if d.get('board_pct'):
            x, y, w, h = d['board_pct']
            board = [int(x * W / 100), int(y * H / 100), int(w * W / 100), int(h * H / 100)]
            # VLM kutusunu görüntüden kenar analiziyle hassaslaştır
            from perception import minigame_parsers as MP
            refined = MP.detect_board(img)
            if refined and abs(refined[0] - board[0]) < 0.08 * W and abs(refined[1] - board[1]) < 0.08 * H:
                board = list(refined)
        else:
            from perception import minigame_parsers as MP
            b = MP.detect_board(img)
            if b is None:
                return None
            board = list(b)
        cfg = {'type': d['type'], 'rows': int(d.get('rows') or 3), 'cols': int(d.get('cols') or 3),
               'board': board, 'fp': fp, 'rule': d.get('rule', '')}
        self.auto[scene_id] = cfg
        self.cfg[f'auto_{scene_id}'] = cfg
        print(f'[MG auto] {scene_id}: {cfg["type"]} {cfg["rows"]}x{cfg["cols"]} tahta={board}')
        self._persist()
        return cfg

    def _persist(self):
        """Otomatik bulunan mini-oyunları JSON'a yaz (sonraki koşularda VLM çağrısı gerekmez)."""
        try:
            data = json.load(open(self.episode_json)) if os.path.exists(self.episode_json) else {}
            data.setdefault('minigames', {})
            for k, v in self.cfg.items():
                if k.startswith('auto_'):
                    data['minigames'][k] = v
            os.makedirs(os.path.dirname(self.episode_json) or '.', exist_ok=True)
            json.dump(data, open(self.episode_json, 'w'), indent=1)
        except Exception as e:
            print('[MG] kayıt hatası', e)

    def detect(self, img: np.ndarray) -> Optional[str]:
        name = self.detect_templates(img)
        if name:
            return name
        # otomatik kayıtlı mini-oyun sahneleri: parmak izi eşleşmesi
        from perception import screen as P
        for k, c in self.cfg.items():
            if 'fp' in c and self.failed.get(k, 0) < 2:
                fp = P.fingerprint(img, P.LayoutConfig())
                if P.same_scene(c['fp'], fp, tol=0.05):
                    self.last = k
                    return k
        return None

    def mark_failed(self, name: Optional[str] = None):
        name = name or self.last
        if name:
            self.failed[name] = self.failed.get(name, 0) + 1

    def detect_templates(self, img: np.ndarray) -> Optional[str]:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        for name, t in self.templates.items():
            tg = cv2.cvtColor(t, cv2.COLOR_BGR2GRAY)
            if tg.shape[0] >= g.shape[0] or tg.shape[1] >= g.shape[1]:
                continue
            s = cv2.minMaxLoc(cv2.matchTemplate(g, tg, cv2.TM_CCOEFF_NORMED))[1]
            if s >= self.thr and name in self.cfg:
                self.last = name
                return name
        return None

    def solve_and_play(self, img: np.ndarray, dev) -> bool:
        name = self.last or self.detect(img)
        if not name:
            return False
        c = self.cfg[name]; t = c['type']; R, C = c.get('rows', 0), c.get('cols', 0)
        board = tuple(c['board']) if 'board' in c else MP.detect_board(img)
        if board is None:
            print('[MG] tahta bulunamadı'); return False
        print(f'[MG] {name} ({t}) çözülüyor...')

        if t == 'lights':
            state = MP.parse_lights(img, board, R, C)
            presses = lights_out.solve(state, target=c.get('target'))
            if presses is None: return False
            for (r, cc) in presses:
                dev.tap(*MP.cell_center(board, R, C, r, cc)); dev.wait(0.35)
            return True

        if t == 'pipes':
            grid, rot = MP.parse_pipes(img, board, R, C)
            oe = {tuple(e) for e in c.get('open_edges', [])}
            clicks = pipes.solve(grid, rot, oe)
            if clicks is None: print('[MG] boru CSP çözümsüz, parse hatası olabilir:', grid); return False
            for r in range(R):
                for cc in range(C):
                    for _ in range(clicks[r][cc]):
                        dev.tap(*MP.cell_center(board, R, C, r, cc)); dev.wait(0.3)
            return True

        if t == 'sliding':
            cells = MP.split_cells(img, board, R, C)
            # boş hücre: en düşük varyans
            empty = min(((r, cc) for r in range(R) for cc in range(C)), key=lambda p: cells[p[0]][p[1]].std())
            if 'preview' in c:
                px, py, pw, ph = c['preview']
                state = MP.match_to_preview(cells, img[py:py + ph, px:px + pw], empty)
            else:
                state = MP.sliding_image_order(cells, empty)
            clicks = sliding.solve(state)
            if clicks is None: print('[MG] kaydırmalı: çözümsüz/parse hatası', state); return False
            for (r, cc) in clicks:
                dev.tap(*MP.cell_center(board, R, C, r, cc)); dev.wait(0.25)
            return True

        if t == 'maze':
            path = maze.solve(c['grid'], c.get('mode', 'step'))
            if path is None: return False
            # oklar JSON'da: "arrows": {"U":[x,y],...}  ya da sürükleme
            arrows = c.get('arrows')
            for d in path:
                if arrows:
                    dev.tap(*arrows[d])
                else:
                    cx, cy = MP.cell_center(board, 1, 1, 0, 0); dx, dy = {'U': (0, -120), 'D': (0, 120), 'L': (-120, 0), 'R': (120, 0)}[d]
                    dev.drag(cx, cy, cx + dx, cy + dy)
                dev.wait(0.4)
            return True

        if t == 'scripted':
            # Çözümü deterministik olup ekrandan parse edilmesi anlamsız bulmacalar (ör. sabit şifre
            # başka bir sahnedeki ipucundan geliyor): aksiyon listesi JSON'da verilir.
            for (x, y) in c['clicks']:
                dev.tap(x, y); dev.wait(0.3)
            return True
        print('[MG] bilinmeyen tip', t)
        return False
