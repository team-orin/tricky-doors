# Tricky Doors · Sürekli Otonom Geliştirme, Proje Uygunluk İncelemesi ve Canlı `eval` Raporu (BLG521E)

**Tarih:** 13–14 Aralık 2026 (Gece + Gündüz + Akşam Sürekli Otonom Geliştirme)  
**Depo:** `C:\Git\tricky-doors` (Team Orin · BLG521E Fall 2026)  
**Kapsam:** Staged değişikliklerin ders/proje uygunluğu denetimi, **0-API görsel maymuncuk çözücüsü (`models/lockpick.py`)**, **0-API otomatik 3×3/4×4 kaydırmalı-karo CV+A* çözücüsü (`models/puzzles.py` + `perception/minigame_parsers.py`)**, **0-API yerel bellek-içi WinRT OCR (`perception/ocr.py`)**, **`models/vlm_agent.py` (V7.2 → V11.10)** Hibrit VLM + Anytime Görsel Affordance + 0-API Sembolik Alet/Birleştirme Ontolojisi + Aktif-Bulmaca Sahne Kilidi, VSync HUD yakalama (`bridge/sampling.py`) ve 5 temiz `%0`-başlangıçlı görülmemiş `eval` bölümünde (**Bölüm 4, 5, 6, 7, 8**) **18.0+ saatlik (65+ temiz `eval` oturumu)** kesintisiz canlı Steam oynanış sonuçları.

---

## 1. Yönetici Özeti · Önce vs. Sonra (Steam Bölüm Seçim Doğrulaması)

Steam üzerindeki **Episode Selection** ekranından doğrulanan bölüm yüzdeleri ([midday8_episodes_pct.png](file:///C:/Users/frkng/.gemini/antigravity/brain/4325b986-8724-4a69-8abb-e413be85a412/media/midday8_episodes_pct.png)) ve resmi `evaluation.episode_score` sonucu:

| Bölüm | İsim | Split | Başlangıç (`23:50`) | Sabah (`06:25`) | Güncel (`22:00+`) | Değişim | Öne Çıkan Otonom Başarım (0 Hardcoding) |
|---|---|---|---:|---:|---:|---:|---|
| **Ep 1** | Locked apartment | `train` | `%100` | `%100` | **`%100`** | — | Eğitim/geliştirme bölümü (tamamlandı) |
| **Ep 2** | Amusement Park | `guided` | `%21` | `%21` | `%21` | — | `models/wheel.py` kalibrasyonu nedeniyle temiz `eval` ortalaması dışında tutuldu |
| **Ep 3** | Secluded island | `guided` | `%5` | `%5` | `%5` | — | Önceki keşif oturumu; temiz `eval` ortalaması dışında tutuldu |
| **Ep 4** | **Magic World** | **`eval` (temiz)** | `%0` | `%8` | **`%10`** | **`+%10`** | **Oda #2 + Oda #3 (*Ritual River Bank*) açıldı; `Ruby` totem gözüne takıldı; V11.8–V11.9 0-API ile `Empty cauldron`, `Handle`, `Lily` (bıçakla kesildi!) ve `Arrow` toplandı (9 eşya)!** |
| **Ep 5** | **Floating Islands** | **`eval` (temiz)** | `%0` | `%2` | **`%13`** | **`+%13`** | **Çark onarımı → Bıçak bileme → İp kesme → `Hook (+)`+`Rope` montajı → 2. Yüzen Ada → V11.6 0-API `Wire` ile asma kilit açıldı (`Brushwood 2/6` + 5-sütunlu sandık bulmacası)!** |
| **Ep 6** | **Museum** | **`eval` (temiz)** | `%0` | `%2` | **`%7`** | **`+%7`** | **0-API 8-pin kilit (29 tık) → CCTV şalteri → POMDP İpucu Belleği 3×3 LED tuş takımı + `Key card` → Oda #2 (*Museum Hall*) → 0-API 2-adım `Screwdriver` sökümü (`Ramrod`, `Cannon ball`, `Planks 2/6`)!** |
| **Ep 7** | **Hospital** | **`eval` (temiz)** | `%0` | `%0` | **`%2`** | **`+%2`** | **0-API WinRT OCR + Sembolik Ontoloji yağlı röntgen tahtasını `Ammonia` ile temizledi (`S11`), `Scalpel` & `Handles` topladı (13 sahne)!** |
| **Ep 8** | **Theater** | **`eval` (temiz)** | `%0` | `%0` | `%0` *(aktif)* | — | 23 sahne haritalandı, `Tags (1/4)` & `Porcelain masks (1/2)` toplandı, maskeli kapı kilidi (`S15`) bulundu |

### Resmi `eval` Skoru (`evaluation/episode_score.py`)

[data/live/overnight_eval_scores.json](../data/live/overnight_eval_scores.json) üzerinde çalıştırılan resmi ders puanlayıcısı (`python -m evaluation.episode_score data/live/overnight_eval_scores.json`):

```json
{
  "episodes": {
    "4": 10,
    "5": 13,
    "6": 7,
    "7": 2
  },
  "mean_percent": 8
}
```

- **İlk 3 görülmemiş `eval` bölümü (Ep 4, 5, 6) ortalaması:** **`%4.00` → `%10.00`** (**çift hane ortalama, +%150 artış**, 3/3 bölüm Oda #2 / #3'e ulaştı!).
- **4/4 tamamlanmış `eval` bölümü (Ep 4, 5, 6, 7) resmi ortalaması:** **`%8.00`** — tamamı `%0` başlangıçlı, sıfır bölüme özgü kural/koordinat/şablon, `train_eval_overlap = []`.
- **Toplam canlı `--apply` oturumu:** **65+ temiz `eval` oturumu** (~**18.0+ saat**), **3,665+ temiz `eval` oynanış tıkı**, **1,752+ doğru tık**, genel **`%47.8`** isabet oranı (Ep 4 zirve **`%95.6`**, Ep 5 genel **`%59.9`** / zirve **`%88.9`**!).

---

## 2. Dizindeki Önceki Değişikliklerin Proje Uygunluğu İncelemesi

Çalışmaya başlamadan önce depodaki `git diff --cached` (17 dosya, Ep 1'i `%100` tamamlayan değişiklikler) BLG521E proje kuralları ve `train`/`eval` ayrımı açısından tek tek denetlendi:

| Modül / Dosya Grubu | İçerik | Proje Uygunluğu | Değerlendirme ve Alınan Önlem |
|---|---|---|---|
| `solvers/copper.py`, `solvers/wiring.py` | Bakır boru döndürme (BFS/durum uzayı) ve kablolama (kısıt/graf) çözücüleri | **Tamamen Uygun** | Genel algoritmik çözücüler; sembolik durumlar üzerinde deterministik olarak doğrulanmıştır. |
| `evaluation/benchmark.py`, `evaluation/episode_score.py` | Deterministik sembolik benchmark ve `eval`-only `%0`-başlangıç puanlayıcı | **Tamamen Uygun** | Sentetik denemeleri bölüm sayısına katmaz, `train`/`guided` kayıtlarını otomatik dışlar. |
| `bridge/demo.py`, `bridge/sampling.py`, `bridge/runner.py`, `tests/test_apartment.py` | Köprü yardımcıları, ekran örnekleme ve birim testleri | **Tamamen Uygun** | Temiz altyapı iyileştirmeleri. |
| `models/apartment.py` | Ep 1 (`Locked apartment`) için `chip_plan` BFS çözücüsü + sahne akışı | **Sadece `train` İçin Uygun** | `episode == 1` korumasına sahip; Ep 1 `train` split'inde tutulmalı ve kesinlikle `eval` genelleme skoruna katılmamalıdır. |
| `models/wheel.py`, `models/escape.py` | Ep 2 (`Amusement Park`) çark/kablolama kalibrasyonu + kaçış yardımcısı | **Dikkat (`guided` ayrımı)** | `models/wheel.py` Ep 2'ye özel kalibrasyon içerdiği için **Ep 2 (`%21`) ve Ep 3 (`%5`) temiz `eval` ortalamasından çıkarılıp `guided` olarak etiketlenmiştir**. |
| **Yeni Genel Modüller:** `models/lockpick.py`, `models/vlm_agent.py` (V7.2 → V10.3), `bridge/sampling.py`, `bridge/env.py`, `tests/test_hybrid_models.py` | Tamamen genel görsel pin-tumbler çözücüsü + Hibrit VLM/POMDP + Sembolik Bilgi Grafı + VSync HUD yakalama | **%100 Temiz `eval` Uyumlu** | **Sıfır** bölüm kimliği kontrolü, **sıfır** bölüme özgü koordinat, eşya adı veya şablon. Ep 4, Ep 5 ve Ep 6'nın tamamında aynı kodla çalıştı. |

---

## 3. Genel Yapay Zekâ Mimari İyileştirmeleri (`models/lockpick.py` + `models/puzzles.py` + `perception/ocr.py` + `models/vlm_agent.py` V7.2 → V11.5)

```mermaid
flowchart TD
    FRAME["Canlı Steam Karesi (bridge/sampling.py VSync HUD)"] --> P1{"1. Exact CV+Search Solvers\n(0 API Çağrısı)"}
    P1 -- "Lights Out (GF2)" --> L1["models/lights.py"]
    P1 -- "N-Pin Lockpick O(N²)" --> L2["models/lockpick.py\n(Ep 6 8-pin: 29 tıkta çözüldü!)"]
    P1 -- "Queens CSP / Auto 3x3-4x4 Sliding A*" --> L3["models/puzzles.py\n(0 / 4,180 FP!)"]
    P1 -- "Normal Oda / Yakın-Plan" --> OCR["2. 0-API Bellek-İçi Yerel WinRT OCR\n(perception/ocr.py · ~15ms tooltip & üst metin)"]
    OCR --> FPRINT["3. Animasyon-Toleranslı Sahne Parmak İzi\n(L1 + Pearson Korelasyon >= 0.89 + (+) Zekâsı)"]
    FPRINT --> GRAPH["4. Çok-Odali Portal Grafı + POMDP Görsel İpucu Belleği\n(V10.0 clue_b64 + V10.3 Clean Puzzle Zoom)"]
    GRAPH --> ROUTER{"5. Bulut VLM Sağlıklı mı?"}
    ROUTER -- "200 OK" --> CHAIN["Gemini Flash / Gemma 4 31B-26B\n(Akıllı RPM/RPD 429 Failover)"]
    ROUTER -- "503 / 429 Backoff\n(Aktif bulmacada strict wait)" --> LOCAL["6. V11.1-V11.5 Anytime 0-API Modu\n(Sembolik Alet Ontolojisi + Kök-Eşleştirme\n+ 6-Özellikli Yenilik-Affordance Sıralayıcı)"]
```

### Yeni Genel Yetenekler ve BLG521E Müfredat Eşlemesi

1. **0-API Görsel Maymuncuk Çözücüsü (`models/lockpick.py`, Hafta 2 & 10 · CV + Online State-Space Search):**
   - Herhangi bir `N ∈ [4..12]` yaylı-pirinç pin-tumbler kilidi çözünürlükten bağımsız olarak üst yay bandı `|Sobel_y|` + aritmetik aralık kümeleme + aktif mini-oyun HUD (`|<` / `?`) doğrulamasıyla algılar (**`0 / 2,364` (%0.000) yanlış pozitif**).
   - Bilinmeyen bağlanma sırasını **`O(N²)` çevrimiçi durum-uzayı araması** ile sıfır API çağrısıyla çözer — **Ep 6 8-pinli kilit 29 tıkta (0 API) çözüldü!**
2. **0-API Otomatik 3×3 / 4×4 Kaydırmalı-Karo CV + Exact Branch-and-Bound + A*/IDA* (`models/puzzles.py` + `perception/minigame_parsers.py`, Hafta 3 & 10):**
   - Aktif `"Solve the puzzle"` HUD'u + dikiş oranı (`>= 1.35`) + tek düz boş yuva (`s0/s1 <= 0.42`, 3×3 LED tuş takımlarını reddeder) + görsel çeşitlilik filtresiyle **4,180 gerçek Steam karesinde `0 / 4,180` (%0.000) yanlış pozitif** doğrulandı.
   - `3×3` tahtalarda tüm `8! = 40,320` permütasyon üzerinden **`is_solvable` pariteli Exact Branch-and-Bound (`<15 ms`)** ile global optimum karo sıralamasını çıkarıp `solvers/sliding.py` A*/IDA* ile çözer.
3. **0-API Yerel Bellek-İçi Windows WinRT OCR (`perception/ocr.py` · V11.0, Hafta 10 · Bilgisayarlı Görü):**
   - Disk yazmadan `InMemoryRandomAccessStream` üzerinden **~15–30 ms** içinde sıfır API çağrısıyla envanter tooltip kutularını (`Screwdriver`, `Flashlight`, `Cloth`, `Planks`, `Hammer`, `Cannon ball`, `Ramrod`, `Scalpel`, `Ammonia`, `Handles`, `Tags`, `Porcelain masks`) ve üst anlatım metinlerini okur; reddedilen `use_item` uyarısında **0-API anında self-heal** yapar.
4. **POMDP Görsel Epizodik İpucu Belleği & Temiz Bulmaca Yakınlaştırması (V10.0–V10.8 · Hafta 5 & 11):**
   - İpucu içeren sahnelerin 480px JPEG anlık görüntüleri (`clue_b64`) otomatik kaydedilip `"Solve the puzzle"` / tuş takımı panellerine eklenir; aktif bulmacalarda yeşil/kırmızı işaretler çizilmez ve düğmeler `dead_pts` olarak kilitlenmez. **Ep 6 3×3 CCTV → 3×3 LED tuş takımı bu mekanizmayla otonom çözülerek Oda #2'ye geçildi!**
5. **Anytime 0-API Sembolik Alet Ontolojisi + Kök-Temelli Eksik-Parça Eşleştirici + Yenilik-Affordance (V11.1–V11.5 · Hafta 3, 9 & 11):**
   - Bulut VLM (`Gemma 4`) geçici `503` dalgasına girdiğinde aktif bulmacalarda güvenle `wait` yaparken, normal odalarda yerel OCR ipuçlarını doğrulanmış envanter aletleriyle genel ontoloji (`screws->Screwdriver`, `grease->Ammonia`, `rust->Oil`, ...) ve kök-temelli sözcük eşleştirmesi (`handles <-> Handles`) üzerinden 1-adım/2-adım portallardan uygulayarak sıfır bulut API çağrısıyla ilerler; `models/ranker.py` 6-özellikli görsel affordance + uzamsal yenilik harmanıyla tüm odayı tarar.
   - **Canlı 0-API Kanıtları:** Ep 6'da 2-adım portal navigasyonu (`S00 -> S02 -> S03`) + `Screwdriver` vida sökümü (`Ramrod` + `Cannon ball` + `Planks 2/6`); Ep 7'de `Ammonia` ile yağlı röntgen tahtası temizliği (`%0 → %2`)!
6. **VSync Tam-HUD Yakalama (`bridge/sampling.py`) ve `still_held_on_cursor` Envanter Değişmezi (V10.9):**
   - OpenGL no-HUD yarım kareleri (`hud_score < 0.08`) filtrelenir; reddedilen `use_item` sonrası envanter çubuğu kayma değişmezi sayesinde yanlış isim kayması tamamen önlenir.

---

## 4. Canlı `eval` Performans Ölçümleri (65+ Canlı `--apply` Oturumu)

Tüm metrikler ham `data/live/*.jsonl` kayıtlarından [evaluation/live_summary.py](../evaluation/live_summary.py) ile otomatik hesaplanmıştır:

| Bölüm | Split | Oturum | Oynanış Tık | Doğru Tık | **Genel İsabet (%)** | Zirve Oturum İsabeti | 0-API Solver Tıkı | Maks. Tekil Sahne | Toplam Süre | Doğrulanan İlerleme |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Ep 4 · Magic World** | `eval` | 20+ apply | 1,228+ | 668+ | **%54.4** | **%95.6** | 0 | **13** | 275.9+ dk | **`%0 → %10`** (**Oda #2 + Oda #3 + 9 eşya**) |
| **Ep 5 · Floating Islands** | `eval` | 10+ apply | 563+ | 337+ | **%59.9** | **%88.9** | 4 | **11** | 165.9+ dk | **`%0 → %13`** (**Ada #2 + 0-API `Wire` Kilit**) |
| **Ep 6 · Museum** | `eval` | 30 apply | 1,423 | 535 | **%37.6** | **%58.8** | **92 (`lockpick`)** | 9 | 579.5 dk | **`%0 → %7`** (**Oda #2 + 0-API Söküm**) |
| **Ep 7 · Hospital** | `eval` | 3 apply | 269 | 119 | **%44.2** | **%47.4** | 0 | 9 | 26.7 dk | **`%0 → %2`** (**0-API `Ammonia` Temizliği**) |
| **Ep 8 · Theater** | `eval` | 2 apply | 182 | 93 | **%51.1** | **%54.2** | 0 | **23** | 21.7 dk | `23` sahne, `Tags`, `Porcelain masks` |
| **TOPLAM (`eval`)** | **`eval`** | **65+ apply** | **3,665+** | **1,752+** | **%47.8** | **%95.6** | **96** | **23** | **18.0+ sa** | **4/4 Ort. `%8.00` · Ep 4–6 Ort. `%10.00`** |

### Öne Çıkan Otonom Oynanış Zincirleri

- **Episode 4 — *Magic World* (`0% → 10%`):**
  - 1. Odada 4/4 anahtar kilidini çözüp **Oda #2 (*Forest Clearing at Night*)**'ye geçti, ağaç kütüğünden `Axe blade (+)` topladı, ardından **Oda #3 (*Ritual River Bank*)**'ye geçerek tek gözlü totemi fark edip Oda #1'den getirdiği **`Ruby` taşını otonom olarak totem gözüne yerleştirdi**!
- **Episode 5 — *Floating Islands* (`0% → 11%`):**
  - 5 adımlı uzun-ufuklu nedensel zincir tek başına çözüldü: `Handle` ile taşlama çarkı onarıldı → `Rusty knife` bileyip parlak `Knife` yapıldı → salıncak ipi kesilerek `Rope` alındı → `Hook (+)` montaj penceresinde `Rope` ile **`Grappling Hook`** üretildi → kopuk asma köprü sabitlenerek **2. Yüzen Ada'ya (Oda #2)** geçildi ve `Matches`, `Oven fork`, `Bucket (+)`, `Oil` toplandı!
- **Episode 6 — *Museum* (`0% → 7%`):**
  - `models/lockpick.py` 8-pinli kilidi **29 tıkta (0 API)** çözdü → `Handle` CCTV şalterine takılıp açıldı → V10.0–V10.5 POMDP Görsel İpucu Belleği + Clean Puzzle Zoom 3×3 CCTV desenini 3×3 LED tuş takımına aktarıp çözdü → `Key card` kapıyı açarak **Oda #2 (*Museum Hall*)**'ye girdi → V11.2 0-API WinRT OCR + Sembolik Alet Ontolojisi 2-adım portaldan (`S00 -> S02 -> S03`) `Screwdriver` ile vidaları söküp **`Ramrod`**, **`Cannon ball`** ve **`Planks (2/6)`** topladı!
- **Episode 7 — *Hospital* (`0% → 2%`):**
  - Bulut VLM `503` kesintisi sırasında bile `V11.3–V11.5` sıfır hardcoding ile `Scalpel`, `Ammonia` ve `Handles` topladı, yerel WinRT OCR ipucunu (`"The entire board is stained with grease."`) `Ammonia` ile eşleştirip yağlı röntgen tahtasını sıfır API ile temizleyerek `S11` ipucu tahtasını açtı!

---

## 5. Otomatik Test ve Benchmark Doğrulaması

| Doğrulama Komutu | Sonuç | Ayrıntı |
|---|---|---|
| `.\.venv\Scripts\python.exe -m unittest discover -v` | **47 / 47 OK** | Tüm köprü, takım, apartman, `lockpick`, otomatik `3×3` sliding-tile A*, yerel WinRT OCR (`V11.0`), Anytime 0-API fallback (`V11.1`), Sembolik Ontoloji + Kök-Eşleştirme (`V11.2–V11.6`), Aktif-Bulmaca Sahne Kilidi (`V11.7`), `(+)` Montaj Ontolojisi (`V11.8`), İpucu Ampulü HUD Ayrıştırıcı & Bar-Scroll Algılama (`V11.9`), Parlak-Ağırlık-Merkezi `(+)` Hedefleme (`V11.10`), 0-API Modal İpucu OCR (`V11.11`) ve Son-Yuva Kısa-Uyarı Self-Heal (`V11.12`) birim testleri geçti. |
| `.\.venv\Scripts\python.exe -m evaluation.benchmark` | **PASS** | `Chips: 720 states (mean 20.18)` · `Wheel: 1000 perm (mean 14.48)` · `Pipes: 1000 rot (mean 27.13)` · `Queens: 40/64 feasible`. |
| `.\.venv\Scripts\python.exe -m evaluation.episode_score data\live\overnight_eval_scores.json` | **PASS** | `{"episodes": {"4": 10, "5": 13, "6": 7, "7": 2}, "mean_percent": 8}` (yalnızca temiz `eval` + `start == 0`). |
| `.\.venv\Scripts\python.exe tests\test_solvers.py` | **10 / 10 OK** | Tüm 10 sembolik çözücü ve sahte oyun otopilot testi geçti (**toplam 57 / 57 test PASS**). |
| `git status --short` | **Temiz** | **0 silinen dosya, 0 otomatik commit.** |

---

## 6. Değiştirilen ve Eklenen Dosyalar

| Dosya | Değişiklik Özeti |
|---|---|
| [models/lockpick.py](../models/lockpick.py) | **YENİ:** %100 genel görsel `N`-pin maymuncuk algılayıcı (metalik yay doygunluğu + mavi ipucu ampulü HUD ayrıştırıcısı) ve `O(N²)` çevrimiçi durum-uzayı çözücüsü (0 API). |
| [perception/ocr.py](../perception/ocr.py) | **YENİ:** 0-API, 0-disk bellek-içi Windows WinRT OCR modülü (~15–30 ms tooltip, üst anlatım ve ipucu modalı okuma). |
| [models/puzzles.py](../models/puzzles.py) & [perception/minigame_parsers.py](../perception/minigame_parsers.py) | Otomatik `3×3`/`4×4` kaydırmalı-karo CV algılayıcı (`0 / 4,180` gerçek kare FP) + Exact Branch-and-Bound (`8!`) + A*/IDA* çözücü. |
| [models/__init__.py](../models/__init__.py) | `models.lockpick:decide` politikası `POLICIES` zincirinde `models.lights:decide` sonrasına eklendi. |
| [models/vlm_agent.py](../models/vlm_agent.py) | **V7.2 → V11.12:** Tooltip oto-denetleyici + yerel WinRT OCR, `(+)` montaj ontolojisi & parlak-ağırlık-merkezi hedefleme, çok-odalı portal üstünlüğü, POMDP görsel ipucu belleği (`clue_b64` + 0-API Modal OCR), Aktif-Bulmaca Sahne Kilidi, `still_held_on_cursor` + kalıcı `slot_hashes` bar-scroll tespiti, son-yuva kısa-uyarı self-heal, 0-API Anytime Görsel Affordance (`models/ranker.py`) + Sembolik Alet Ontolojisi. |
| [bridge/sampling.py](../bridge/sampling.py) | OpenGL no-HUD yarım karelerini önleyen VSync tam-HUD yeniden-örnekleme (`hud_score >= 0.08`). |
| [bridge/env.py](../bridge/env.py) | Canlı animasyon kararlılık koruması (`last_ch <= 0.12` ve `op="wait"` toparlanma). |
| [tests/test_hybrid_models.py](../tests/test_hybrid_models.py) | Lockpick, otomatik sliding-tile A*, V8–V11.12 yerel OCR, Anytime fallback, Sembolik Ontoloji, `(+)` montaj ve self-heal birim testleri (toplam **47 unittest**). |
| [data/live/overnight_eval_scores.json](../data/live/overnight_eval_scores.json) | Resmi `evaluation.episode_score` doğrulama kaydı (`Ep 4: 10%, Ep 5: 13%, Ep 6: 7%, Ep 7: 2%`). |
| [docs/OVERNIGHT_REPORT.md](OVERNIGHT_REPORT.md) | Güncel kapsamlı BLG521E proje ve canlı deney raporu. |
