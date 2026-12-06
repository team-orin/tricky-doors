"""
Algı katmanı — ekran görüntüsünden 'durum' çıkarma.

Temel araçlar:
  fingerprint(img)        : sahnenin algısal özeti (pHash). Aynı sahne -> aynı/yakın hash.
                            Oda (sahne) tanıma ve 'yeni sahne mi?' kararı buradan.
  changed(a, b)           : tıklama bir şey değiştirdi mi? (küçük animasyon/parıltı farkını yok sayar)
  diff_regions(a, b)      : değişen bölgelerin kutuları (eşya alındı / kapı açıldı / popup çıktı)
  InventoryReader         : alt şeritteki eşyaları slot slot okur, her eşyaya kararlı bir kimlik verir.
  LayoutConfig            : envanter şeridi, geri/ileri okları, ipucu düğmesi gibi sabit UI bölgeleri.
                            !!! Bunları kendi emülatör çözünürlüğünüze göre bir kez kalibre edin (calibrate.py).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
import numpy as np
import cv2

Box = Tuple[int, int, int, int]  # x, y, w, h


@dataclass
class LayoutConfig:
    width: int = 1600
    height: int = 900
    inventory_bar: Box = (200, 790, 1200, 100)      # alt eşya şeridi
    inventory_slots: int = 10
    hud_mask: List[Box] = field(default_factory=lambda: [(200, 790, 1200, 100), (0, 0, 120, 120), (1480, 0, 120, 120)])
    back_button: Tuple[int, int] = (800, 870)       # sahneden geri çıkma (ok)
    hint_button: Tuple[int, int] = (1540, 60)       # ipucu (KULLANMAYIN — AI çözüyor)
    popup_close_threshold: float = 0.55             # ekranın %55'i değişirse yakın-plan/popup sayılır

    def mask(self, img: np.ndarray) -> np.ndarray:
        m = img.copy()
        for (x, y, w, h) in self.hud_mask:
            m[y:y + h, x:x + w] = 0
        return m


def phash(img: np.ndarray, hash_size: int = 8) -> int:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (hash_size * 4, hash_size * 4), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(g)[:hash_size, :hash_size]
    med = np.median(dct[1:, 1:])
    bits = (dct > med).flatten()
    return int(''.join('1' if b else '0' for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count('1')


# ---- Sahne parmak izi: küçük gri küçük resim (thumbnail). pHash'ten daha kararlı: ----
# Aynı odada küçük bir değişiklik (çekmece açıldı) -> küçük mesafe; farklı oda -> büyük mesafe.
THUMB = (32, 18)

def fingerprint(img: np.ndarray, layout: 'LayoutConfig') -> List[int]:
    g = cv2.cvtColor(layout.mask(img), cv2.COLOR_BGR2GRAY)
    t = cv2.resize(g, THUMB, interpolation=cv2.INTER_AREA)
    return [int(v) for v in t.flatten()]


def scene_distance(f1: List[int], f2: List[int]) -> float:
    """0 = aynı, 1 = tamamen farklı. Ortalama mutlak fark / 255."""
    a, b = np.asarray(f1, np.float32), np.asarray(f2, np.float32)
    return float(np.abs(a - b).mean() / 255.0)


def same_scene(f1: List[int], f2: List[int], tol: float = 0.03) -> bool:
    return scene_distance(f1, f2) <= tol


def change_ratio(a: np.ndarray, b: np.ndarray, layout: Optional[LayoutConfig] = None, thresh: int = 35) -> float:
    if layout:
        a, b = layout.mask(a), layout.mask(b)
    ga = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), (7, 7), 0)
    gb = cv2.GaussianBlur(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), (7, 7), 0)
    d = cv2.absdiff(ga, gb)
    return float((d > thresh).mean())


def changed(a: np.ndarray, b: np.ndarray, layout: Optional[LayoutConfig] = None, min_ratio: float = 0.0015) -> bool:
    """Ekranın en az %0.15'i anlamlı değiştiyse 'bir şey oldu'. Küçük parıltı animasyonları filtrelenir."""
    return change_ratio(a, b, layout) >= min_ratio


def diff_regions(a: np.ndarray, b: np.ndarray, min_area: int = 400) -> List[Box]:
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY); gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    d = cv2.threshold(cv2.absdiff(ga, gb), 35, 255, cv2.THRESH_BINARY)[1]
    d = cv2.dilate(d, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(d, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [cv2.boundingRect(c) for c in cnts if cv2.contourArea(c) >= min_area]


class InventoryReader:
    """Envanter şeridini eşit slotlara böler; dolu slotları hash'ler. Eşya kimliği = pHash (gruplanmış)."""
    def __init__(self, layout: LayoutConfig):
        self.layout = layout
        self.known: Dict[int, str] = {}   # hash -> isim (VLM veya kullanıcı etiketleyebilir)

    def read(self, img: np.ndarray) -> List[Tuple[int, Tuple[int, int], int]]:
        """Dönüş: [(slot_index, (merkez_x, merkez_y), item_hash)] sadece dolu slotlar."""
        x, y, w, h = self.layout.inventory_bar
        bar = img[y:y + h, x:x + w]
        sw = w // self.layout.inventory_slots
        items = []
        for i in range(self.layout.inventory_slots):
            slot = bar[:, i * sw:(i + 1) * sw]
            if slot.std() < 12:        # boş slot: düz arka plan
                continue
            items.append((i, (x + i * sw + sw // 2, y + h // 2), phash(slot)))
        return items

    def item_id(self, h: int) -> str:
        for kh, name in self.known.items():
            if hamming(kh, h) <= 8:
                return name
        name = f'item_{len(self.known)}'
        self.known[h] = name
        return name


def candidate_points(img: np.ndarray, layout: LayoutConfig, step: int = 100) -> List[Tuple[int, int]]:
    """
    Keşif için tıklanacak aday noktalar. İki kaynak birleştirilir:
      1. Düzenli grid (hiçbir şeyi kaçırmamak için).
      2. Kenar/doygunluk yoğun 'ilginç' bölgeler (nesne olma ihtimali yüksek) — önce bunlar denenir.
    VLM varsa (vlm/advisor.py) onun önerdiği nesneler listenin en başına eklenir.
    """
    H, W = img.shape[:2]
    masked = layout.mask(img)
    gray = cv2.cvtColor(masked, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 160)
    hsv = cv2.cvtColor(masked, cv2.COLOR_BGR2HSV)
    sal = cv2.GaussianBlur(edges.astype(np.float32) + 0.5 * hsv[:, :, 1], (31, 31), 0)
    pts = []
    for y in range(step // 2, H - layout.inventory_bar[3], step):
        for x in range(step // 2, W, step):
            pts.append((float(sal[y, x]), (x, y)))
    pts.sort(reverse=True)
    return [p for _, p in pts]
