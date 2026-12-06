"""
Değerlendirme: Ödev metnine birebir uygun metrik.
  - Her hedef bölüm için oyunun gösterdiği tamamlanma yüzdesi girilir (ekrandan okunur veya elle).
  - Genel performans = hedeflenen N bölümün yüzdelerinin ORTALAMASI.
  - Geliştirme (dev) bölümleri ile test bölümleri ayrı tutulur; raporda yalnız test ortalaması kullanılır.
Ayrıca ajan günlüğünden (knowledge graph) yardımcı metrikler: sahne sayısı, adım sayısı, mini-oyun başarı oranı.
Kullanım: python -m evaluation.evaluate results.json
"""
import json, sys, os
from statistics import mean

def summarize(results_path: str) -> dict:
    r = json.load(open(results_path))
    dev = {k: v for k, v in r['episodes'].items() if v.get('split') == 'dev'}
    test = {k: v for k, v in r['episodes'].items() if v.get('split') == 'test'}
    out = {
        'dev_episodes': list(dev), 'test_episodes': list(test),
        'dev_mean_pct': mean(v['percent'] for v in dev.values()) if dev else None,
        'test_mean_pct': mean(v['percent'] for v in test.values()) if test else None,  # <- RAPORLANACAK SKOR
    }
    for k, v in r['episodes'].items():
        kg = v.get('graph')
        if kg and os.path.exists(kg):
            g = json.load(open(kg)); ev = g.get('events', [])
            mg = [e for e in ev if e['type'] == 'minigame']
            v['scenes'] = len(g['scenes']); v['steps'] = sum(1 for e in ev if e['type'] == 'tap')
            v['minigame_success'] = (sum(e['ok'] for e in mg) / len(mg)) if mg else None
    out['per_episode'] = r['episodes']
    return out

if __name__ == '__main__':
    print(json.dumps(summarize(sys.argv[1] if len(sys.argv) > 1 else 'data/results.json'), indent=2, ensure_ascii=False))
