"""
Gizli nesne sahnesi: aranan nesnelerin küçük görsellerini (ikon şeridi veya hazır şablon)
sahnede template matching ile bul. Çok ölçekli arama + NMS.
Çıktı: [(isim, (x,y), skor)] -> tıklanacak merkezler.
"""
import cv2
import numpy as np
from typing import Dict, List, Tuple


def find_objects(scene_bgr: np.ndarray, templates: Dict[str, np.ndarray],
                 scales=(0.6, 0.8, 1.0, 1.2, 1.5), threshold: float = 0.72) -> List[Tuple[str, Tuple[int, int], float]]:
    gray = cv2.cvtColor(scene_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.Canny(gray, 50, 150)  # kenar tabanlı eşleşme renk/aydınlatma farkına dayanıklı
    found = []
    for name, tpl in templates.items():
        tg = cv2.Canny(cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY), 50, 150)
        best = (None, -1.0)
        for s in scales:
            t = cv2.resize(tg, None, fx=s, fy=s)
            if t.shape[0] >= gray.shape[0] or t.shape[1] >= gray.shape[1]:
                continue
            res = cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED)
            _, mx, _, loc = cv2.minMaxLoc(res)
            if mx > best[1]:
                best = ((loc[0] + t.shape[1] // 2, loc[1] + t.shape[0] // 2), mx)
        if best[0] is not None and best[1] >= threshold:
            found.append((name, best[0], float(best[1])))
    return found
