"""
Macera katmanı ajanı: bilinmeyen bir durum uzayında KEŞİF + PLANLAMA.

Model (sunumda böyle anlatın):
  Durum  s = (sahne_id, envanter_kümesi, açılmış_olaylar)
  Aksiyon a ∈ { TIKLA(sahne, nokta), KULLAN(eşya, sahne, nokta), GERİ, GİT(sahne) }
  Geçiş fonksiyonu bilinmiyor -> ajan onu deneyerek öğrenir ve bir BİLGİ GRAFI (KnowledgeGraph)
  olarak kaydeder. Graf yeterince dolunca hedefe (çıkış) BFS ile plan yapılır.

Keşif stratejisi (frontier-based / curiosity):
  1. Mevcut sahnede denenmemiş aday noktaları (perception.candidate_points, VLM önerileri) dene.
  2. Her tıklamadan sonra ekranı karşılaştır:
       - Sahne hash'i çok değişti  -> yeni sahne/yakın-plan: kaydet, oraya geç (DFS gibi).
       - Envanter değişti          -> eşya alındı: sahneyi 'eşya kaynağı' olarak işaretle.
       - Küçük bölgesel değişim    -> etkileşimli nokta (hotspot). Daha sonra eşya denemek için sakla.
       - Mini-oyun şablonu eşleşti -> solvers/ ile çöz.
       - Hiçbir şey yok            -> 'ölü nokta', bir daha deneme.
  3. Sahnedeki tüm adaylar bitince: elindeki her eşyayı bilinen hotspot'larda dene
     (öncelik: VLM'in "bu eşya buraya uyar" dediği çiftler; yoksa en yeni eşya x en yeni hotspot).
  4. Sahnede yapacak iş kalmadıysa GERİ ya da en az ziyaret edilen komşu sahneye GİT.
  5. Yeni eşya alınınca daha önce 'kilitli' olarak işaretlenen hotspot'lar yeniden frontier'a döner.

Bu yapı iki şeyi aynı anda sağlar: dersteki arama yöntemleri (BFS/DFS/frontier) ve
ölçülebilir ilerleme (oyunun % göstergesi + grafın büyümesi).
"""
from __future__ import annotations
import json, os, time, random
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Tuple, Optional, Set
import numpy as np
import cv2

from interface.device import Device
from perception import screen as P
from perception.screen import LayoutConfig, InventoryReader

Point = Tuple[int, int]


@dataclass
class Hotspot:
    point: Point
    kind: str = 'unknown'          # 'dead' | 'hotspot' | 'portal' | 'item' | 'minigame' | 'locked'
    leads_to: Optional[str] = None  # portal ise hedef sahne id
    tried_items: List[str] = field(default_factory=list)
    changed_regions: int = 0


@dataclass
class Scene:
    id: str
    fingerprint: List[int]
    hotspots: Dict[str, Hotspot] = field(default_factory=dict)  # key = f"{x},{y}"
    untried: List[Point] = field(default_factory=list)
    salient: List[Point] = field(default_factory=list)   # en göze çarpan ilk 20 aday (eşya hedefi adayları)
    visits: int = 0
    parent: Optional[str] = None
    thumbnail: Optional[str] = None


class KnowledgeGraph:
    def __init__(self, path: str):
        self.path = path
        self.scenes: Dict[str, Scene] = {}
        self.events: List[dict] = []   # tam aksiyon günlüğü (demo + analiz için)
        if os.path.exists(path):
            self.load()

    def find_scene(self, fp: List[int], tol: float = 0.03) -> Optional[Scene]:
        best, bd = None, 1e9
        for s in self.scenes.values():
            d = P.scene_distance(s.fingerprint, fp)
            if d < bd: best, bd = s, d
        return best if bd <= tol else None

    def add_scene(self, fp: List[int], parent: Optional[str]) -> Scene:
        sid = f'S{len(self.scenes):02d}'
        s = Scene(id=sid, fingerprint=fp, parent=parent)
        self.scenes[sid] = s
        return s

    def log(self, **ev):
        ev['t'] = time.time(); self.events.append(ev)

    def save(self):
        data = {'scenes': {k: asdict(v) for k, v in self.scenes.items()}, 'events': self.events[-5000:]}
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, 'w') as f:
            json.dump(data, f, indent=1)

    def load(self):
        with open(self.path) as f:
            data = json.load(f)
        for k, v in data['scenes'].items():
            hs = {hk: Hotspot(**hv) for hk, hv in v.pop('hotspots').items()}
            for h in hs.values(): h.point = tuple(h.point)
            v['untried'] = [tuple(p) for p in v['untried']]; v['salient'] = [tuple(p) for p in v.get('salient', [])]
            self.scenes[k] = Scene(hotspots=hs, **v)
        self.events = data.get('events', [])

    def frontier_size(self) -> int:
        return sum(len(s.untried) for s in self.scenes.values()) + \
               sum(1 for s in self.scenes.values() for h in s.hotspots.values() if h.kind in ('hotspot', 'locked'))


class Explorer:
    def __init__(self, device: Device, layout: LayoutConfig, graph_path: str,
                 advisor=None, minigame_detector=None, screens_dir: str = 'data/screens/run',
                 pre_step=None):
        self.pre_step = pre_step                  # callable(img)->bool: popup/reklam/çökme yakalayıcı (autopilot)
        self.dev = device
        self.layout = layout
        self.kg = KnowledgeGraph(graph_path)
        self.inv = InventoryReader(layout)
        self.advisor = advisor                    # vlm.advisor.Advisor veya None
        self.mg = minigame_detector               # agent.minigame_runner.MiniGameRunner veya None
        self.screens_dir = screens_dir
        os.makedirs(screens_dir, exist_ok=True)
        self.cur: Optional[Scene] = None
        self.inventory: List[str] = []
        self.step_no = 0

    # ---------------- algı yardımcıları ----------------
    def observe(self) -> Tuple[np.ndarray, Scene, List[str]]:
        img = self.dev.screenshot()
        fp = P.fingerprint(img, self.layout)
        scene = self.kg.find_scene(fp)
        if scene is None:
            scene = self.kg.add_scene(fp, self.cur.id if self.cur else None)
            scene.untried = self._candidates(img); scene.salient = scene.untried[:20]
            scene.thumbnail = os.path.join(self.screens_dir, f'{scene.id}.png')
            cv2.imwrite(scene.thumbnail, img)
            self.kg.log(type='new_scene', scene=scene.id, parent=scene.parent)
            print(f'[+] Yeni sahne {scene.id} (aday nokta: {len(scene.untried)})')
            self._on_new_scene(scene, img)
        scene.visits += 1
        items = [self.inv.item_id(h) for _, _, h in self.inv.read(img)]
        return img, scene, items

    def _on_new_scene(self, scene: Scene, img: np.ndarray):
        """Yeni sahnede bir kez: mini-oyun mu? (VLM ile otomatik tanıma, elle JSON gerekmez)."""
        if self.mg and hasattr(self.mg, 'auto_register'):
            try:
                self.mg.auto_register(scene.id, img, scene.fingerprint)
            except Exception as e:
                print('[MG auto] hata:', e)

    def _candidates(self, img: np.ndarray) -> List[Point]:
        pts = P.candidate_points(img, self.layout)
        if self.advisor:
            try:
                sugg = self.advisor.suggest_hotspots(img)   # [(x,y,label)]
                pts = [(x, y) for x, y, _ in sugg] + pts
            except Exception as e:
                print('[VLM hata]', e)
        return pts

    # ---------------- aksiyonlar ----------------
    def _tap_and_classify(self, scene: Scene, img_before: np.ndarray, pt: Point, item: Optional[str] = None) -> str:
        self.step_no += 1
        if item is not None:
            # eşyayı seç (envanterde tıkla) sonra hedefe tıkla
            slot = next((c for _, c, h in self.inv.read(img_before) if self.inv.item_id(h) == item), None)
            if slot is None:
                return 'noitem'
            self.dev.tap(*slot); self.dev.wait(0.3)
        self.dev.tap(*pt)
        self.dev.wait(1.0)   # animasyonlar için
        img_after = self.dev.screenshot()
        ratio = P.change_ratio(img_before, img_after, self.layout)
        inv_before = {self.inv.item_id(h) for *_, h in self.inv.read(img_before)}
        inv_after = {self.inv.item_id(h) for *_, h in self.inv.read(img_after)}
        fp_after = P.fingerprint(img_after, self.layout)

        if self.mg and self.mg.detect(img_after):
            kind = 'minigame'
        elif inv_after - inv_before:
            kind = 'item'
        elif not P.same_scene(scene.fingerprint, fp_after):
            kind = 'portal'   # sahne değişti (yeni oda / yakın plan / popup)
        elif ratio >= 0.0015:
            kind = 'hotspot'
        else:
            kind = 'dead'
        key = f'{pt[0]},{pt[1]}'
        h = scene.hotspots.setdefault(key, Hotspot(point=pt))
        if item is not None:
            h.tried_items.append(item)
            if kind != 'dead' or inv_after != inv_before:   # görsel değişim VEYA eşya tüketildi = işe yaradı
                kind = 'consumed' if inv_after != inv_before else kind
                self.kg.log(type='item_used', item=item, scene=scene.id, point=pt, result=kind)
                print(f'    ✔ {item} -> {pt} işe yaradı ({kind})')
                h.kind = 'hotspot_consumed' if inv_after != inv_before else kind
                scene.untried.insert(0, pt)   # eşya işe yaradıysa aynı noktayı düz tıklamayla tekrar dene (kapı açıldı vb.)
            return kind
        if kind == 'dead' and pt in scene.salient:
            kind = 'dead_important'   # göze çarpan ama tepkisiz nokta: muhtemelen kilitli -> eşya denenecek
        regions = P.diff_regions(img_before, img_after)
        h.kind = kind; h.changed_regions = len(regions)
        if kind == 'hotspot':
            # Merak: değişen bölgelerin merkezlerini hemen dene (çekmece açıldı -> içindeki eşya göründü)
            for (x, y, w, hh) in regions[:6]:
                c = (int(x + w / 2), int(y + hh / 2))
                if f'{c[0]},{c[1]}' not in scene.hotspots and c not in scene.untried:
                    scene.untried.insert(0, c)
        if kind == 'portal':
            tgt = self.kg.find_scene(fp_after)
            if tgt is None:
                tgt = self.kg.add_scene(fp_after, scene.id); tgt.untried = self._candidates(img_after); tgt.salient = tgt.untried[:20]
                tgt.thumbnail = os.path.join(self.screens_dir, f'{tgt.id}.png'); cv2.imwrite(tgt.thumbnail, img_after)
                print(f'[+] Yeni sahne {tgt.id} (aday nokta: {len(tgt.untried)})')
                self._on_new_scene(tgt, img_after)
            h.leads_to = tgt.id
        self.kg.log(type='tap', scene=scene.id, point=pt, result=kind, ratio=round(ratio, 4))
        if kind != 'dead':
            print(f'  step {self.step_no}: {scene.id} {pt} -> {kind} (Δ={ratio:.3f})')
        return kind

    # ---------------- ana döngü ----------------
    def run(self, max_steps: int = 400, goal_check=None, max_seconds: float = 1e9):
        """goal_check(img) -> True ise bölüm bitti (örn. 'Episode complete' ekranı şablonu)."""
        t0 = time.time()
        while self.step_no < max_steps and time.time() - t0 < max_seconds:
            if self.pre_step:
                raw = self.dev.screenshot()
                if goal_check and goal_check(raw):
                    print('🎉 Bölüm tamamlandı!'); self.kg.save(); return True
                if self.pre_step(raw):       # popup kapatıldı / oyun yeniden başlatıldı
                    self.step_no += 1
                    continue
            img, scene, items = self.observe()
            self.cur = scene
            self.inventory = items
            if goal_check and goal_check(img):
                print('🎉 Bölüm tamamlandı!'); self.kg.save(); return True

            # 0) mini-oyun açıksa çöz
            if self.mg and self.mg.detect(img):
                ok = self.mg.solve_and_play(img, self.dev)
                self.kg.log(type='minigame', scene=scene.id, ok=ok)
                if not ok:
                    if hasattr(self.mg, 'mark_failed'): self.mg.mark_failed()
                    self.dev.tap(*self.layout.back_button); self.dev.wait()
                continue

            # 1) denenmemiş nokta varsa dene
            if scene.untried:
                pt = scene.untried.pop(0)
                kind = self._tap_and_classify(scene, img, pt)
                if kind == 'portal':
                    # yeni yere geçtik; observe() yeni sahneyi kaydeder
                    pass
                self.kg.save()
                continue

            # 2) eşya x hotspot kombinasyonları
            pair = self._next_item_pair(scene, items)
            if pair:
                item, pt = pair
                self._tap_and_classify(scene, img, pt, item=item)
                self.kg.save()
                continue

            # 3) bu sahnede iş kalmadı: geri dön veya en az ziyaret edilen portala git
            portals = [h for h in scene.hotspots.values() if h.kind == 'portal']
            if portals and random.random() < 0.6:
                h = min(portals, key=lambda h: self.kg.scenes.get(h.leads_to or '', Scene('', 0)).visits)
                self.dev.tap(*h.point)
            else:
                self.dev.tap(*self.layout.back_button)
            self.dev.wait()
            self.step_no += 1
        self.kg.save()
        print(f'Adım limiti doldu. Sahne: {len(self.kg.scenes)}, frontier: {self.kg.frontier_size()}')
        return False

    def _next_item_pair(self, scene: Scene, items: List[str]) -> Optional[Tuple[str, Point]]:
        targets = [h for h in scene.hotspots.values() if h.kind in ('hotspot', 'locked', 'dead_important')]
        if not targets or not items:
            return None
        pairs = [(it, h) for it in items for h in targets if it not in h.tried_items]
        if not pairs:
            return None
        if self.advisor:
            try:
                ranked = self.advisor.rank_item_targets(items, [h.point for h in targets])
                for it, pt in ranked:
                    h = scene.hotspots.get(f'{pt[0]},{pt[1]}')
                    if h and it not in h.tried_items:
                        return it, pt
            except Exception as e:
                print('[VLM hata]', e)
        it, h = pairs[-1]   # varsayılan: en yeni eşya x en son keşfedilen hotspot
        return it, h.point

    # ---------------- planlama (graf dolduktan sonra) ----------------
    def plan_to_scene(self, target: str) -> Optional[List[Tuple[str, Point]]]:
        """BFS: mevcut sahneden hedef sahneye portal tıklamaları dizisi."""
        from collections import deque
        start = self.cur.id
        q = deque([start]); parent = {start: None}
        while q:
            s = q.popleft()
            if s == target:
                path = []
                while parent[s]:
                    ps, pt = parent[s]; path.append((ps, pt)); s = ps
                return path[::-1]
            for h in self.kg.scenes[s].hotspots.values():
                if h.kind == 'portal' and h.leads_to and h.leads_to not in parent:
                    parent[h.leads_to] = (s, h.point); q.append(h.leads_to)
        return None
