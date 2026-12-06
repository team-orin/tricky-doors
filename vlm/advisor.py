"""
İLERİ YÖNTEM (dersin dışı): Görsel-Dil Modeli (VLM) danışmanı.

Rolü: Keşif ajanına ÖNCELİK vermek. Ajan VLM olmadan da çalışır (grid tarama), ama VLM ile
  - "ekrandaki tıklanabilir nesneler nerede?"  -> aday noktaları sıralar (keşif 5-10x hızlanır)
  - "envanterdeki X eşyası bu sahnede nereye uyar?" -> eşya×hotspot denemelerini azaltır
  - mini-oyunun ne tür olduğunu ve kurallarını sözle özetler (tanımadığımız bulmacada insan ipucu gibi)

Sunumda basit açıklama: "VLM bir 'sezgisel (heuristic) fonksiyon' gibi davranır: hangi
aksiyonun daha umut verici olduğunu puanlar; ama sonucu doğrulayan şey hâlâ ekran farkı ve
arama algoritmasıdır. Yani A*'daki h(n) gibi — yanlış olabilir, ama aramayı hızlandırır."

Seçenekler:
  A) OpenAI-uyumlu API (OpenAI gpt-4o, Google Gemini OpenAI-uyumlu uç, OpenRouter...) -> OPENAI_API_KEY
  B) Yerel açık model: Ollama + qwen2.5-vl (ücretsiz):  `ollama run qwen2.5vl:7b`  ve base_url='http://localhost:11434/v1'
Çıktı her zaman JSON; ajan yüzde koordinatlarını piksele çevirir.
"""
from __future__ import annotations
import base64, json, os, re
from typing import List, Tuple
import cv2
import numpy as np


class Advisor:
    def __init__(self, model: str = 'gpt-4o-mini', base_url: str | None = None, api_key: str | None = None):
        from openai import OpenAI  # pip install openai
        self.client = OpenAI(base_url=base_url, api_key=api_key or os.getenv('OPENAI_API_KEY', 'ollama'))
        self.model = model

    def _ask(self, img: np.ndarray, prompt: str) -> dict:
        h, w = img.shape[:2]
        small = cv2.resize(img, (min(1024, w), int(h * min(1024, w) / w)))
        b64 = base64.b64encode(cv2.imencode('.jpg', small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode()
        r = self.client.chat.completions.create(
            model=self.model, temperature=0,
            messages=[{'role': 'user', 'content': [
                {'type': 'text', 'text': prompt + '\nSADECE geçerli JSON döndür, başka metin yazma.'},
                {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{b64}'}}]}])
        txt = r.choices[0].message.content
        txt = re.sub(r'^```(json)?|```$', '', txt.strip(), flags=re.M)
        return json.loads(txt)

    def suggest_hotspots(self, img: np.ndarray, k: int = 12) -> List[Tuple[int, int, str]]:
        h, w = img.shape[:2]
        data = self._ask(img, (
            'Bu bir point-and-click kaçış oyunu (Tricky Doors) sahnesi. Oyuncunun tıklamasının '
            f'bir şey yapabileceği en olası {k} nesneyi/bölgeyi listele: alınabilir eşyalar, kapılar, '
            'çekmeceler, kilitler, geçitler, anormal detaylar. Alt eşya şeridini sayma. '
            'Format: {"objects":[{"label":str,"x_pct":0-100,"y_pct":0-100,"why":str}]}'))
        return [(int(o['x_pct'] * w / 100), int(o['y_pct'] * h / 100), o['label']) for o in data.get('objects', [])]

    def rank_item_targets(self, items: List[str], targets: List[Tuple[int, int]], img: np.ndarray | None = None):
        """VLM'e sahne + hedef noktalar + eşya listesini verip (eşya, nokta) çiftlerini umut sırasına koydurur."""
        if img is None:
            return [(it, t) for it in items for t in targets]
        vis = img.copy()
        for i, (x, y) in enumerate(targets):
            cv2.circle(vis, (x, y), 18, (0, 0, 255), 3); cv2.putText(vis, str(i), (x + 20, y), 1, 1.8, (0, 0, 255), 2)
        data = self._ask(vis, (
            f'Sahnedeki kırmızı numaralı noktalar etkileşimli bölgeler. Envanterdeki eşyalar: {items} '
            '(alt şeritte soldan sağa). Hangi eşya hangi noktaya en çok uyar? En umut verici 6 çifti sırala. '
            'Format: {"pairs":[{"item":str,"target":int,"why":str}]}'))
        out = []
        for p in data.get('pairs', []):
            if p['item'] in items and 0 <= p['target'] < len(targets):
                out.append((p['item'], targets[p['target']]))
        return out

    def describe_minigame(self, img: np.ndarray) -> dict:
        return self._ask(img, (
            'Bu ekran bir kaçış oyununun sahnesi. Ekranda ızgara/tahta tabanlı bir bulmaca mini-oyunu açık mı? '
            'Açıksa türünü şu listeden seç: sliding (kaydırmalı parçalar), pipes (döndürülen boru parçaları), '
            'lights (basınca kendisi ve komşuları açılıp kapanan düğmeler), maze, hanoi, combo, rotate_rings, other. '
            'Tahtanın satır/sütun sayısını ve tahtanın ekrandaki kutusunu yüzde olarak ver. '
            'Format: {"is_minigame":bool,"type":str,"rows":int,"cols":int,"rule":str,"board_pct":[x,y,w,h]}'))

    def locate(self, img: np.ndarray, what: str):
        """Serbest metinle bir UI öğesinin yerini bul (menü navigasyonu, popup kapatma). -> (x,y) | None"""
        h, w = img.shape[:2]
        d = self._ask(img, f'Ekranda şunu bul: "{what}". Yoksa found=false. '
                           'Format: {"found":bool,"x_pct":0-100,"y_pct":0-100}')
        if not d.get('found'):
            return None
        return int(d['x_pct'] * w / 100), int(d['y_pct'] * h / 100)

    def read_percent(self, img: np.ndarray, episode: int):
        d = self._ask(img, f'Bu bölüm seçim ekranında {episode}. bölümün tamamlanma yüzdesi kaç? '
                           'Format: {"percent":number|null}')
        return d.get('percent')
