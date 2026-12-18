# Tricky Doors · Hibrit Yapay Zekâ Mimarisi ve Kullanım Rehberi

Bu belge, `C:\Git\tricky-doors` deposunda Team Orin'in `main.py live` köprüsü için geliştirilen **hibrit yapay zekâ politika zincirini**, performans ölçüm aracını, canlı Steam denemelerinden elde edilen sonuçları ve çalıştırma komutlarını özetler.

---

## 1. Mimari ve Karar Zinciri

Her adımda [models/__init__.py](../models/__init__.py) içindeki `POLICIES` listesi öncelik sırasıyla çağrılır. Bir politika kendi kapsamı dışındaki bir sahne gördüğünde `None` döndürerek sözü sıradaki politikaya bırakır; ilk geçerli karar [bridge/schema.py](../bridge/schema.py) doğrulamasından geçirilerek uygulanır.

```mermaid
flowchart LR
    OBS["Canlı Kare (bgr) + Gözlem (obs)"] --> L["1. models.lights\nLights-Out CV + GF(2) Gauss"]
    L -- None --> P["2. models.puzzles\n8-Queens / Pipes / Sliding"]
    P -- None --> V["3. models.vlm_agent\nGemini VLM + Semantik Oda Tarayıcı\n+ Sembolik Bilgi Grafı"]
    V -- "None (API yok / TRICKY_VLM=0)" --> E["4. models.explorer_policy\nCLAHE Saliency + Çevrimiçi SGD\n+ Kalıcı Bilgi Grafı + BFS"]
    E -- None --> R["5. models.ranker\n6-Öznitelikli Görsel Dikkat\n+ Tekrar Cezası"]
    L -- tap --> VAL["bridge.schema.validate\n(HUD & Reserved Güvenliği)"]
    P -- tap/wait --> VAL
    V -- tap/drag --> VAL
    E -- tap --> VAL
    R -- tap --> VAL
    VAL --> ENV["bridge.env + WindowsGame / Mock"]
```

### BLG521E Ders İçeriği Eşlemesi

| Bileşen | Kullanılan YZ Yöntemleri |
|---|---|
| [models/lights.py](../models/lights.py) | Bilgisayarlı Görü (çok-eşikli kontur, 1B 2-means parlaklık ayrımı, 2B Sobel ızgara oranı) + `GF(2)` doğrusal cebir çözücüsü |
| [models/puzzles.py](../models/puzzles.py) | Kısıt Sağlama (CSP), A* / IDA* arama, geri izleme (backtracking) ve iki turlu çevrimiçi sabit taş keşfi |
| [models/vlm_agent.py](../models/vlm_agent.py) | Görsel-Dil Modeli (Transformer VLM), Tek-Atış Semantik Sınır Planlama (Automated Planning), Bilgi Temsili ve Çıkarım (KRR) |
| [models/explorer_policy.py](../models/explorer_policy.py) | Çevrimiçi Öğrenme, Bilgi Grafı + Genişlik Öncelikli Arama (BFS), iki aşamalı envanter aksiyon planlayıcısı |
| [models/ranker.py](../models/ranker.py) | 6-öznitelikli görsel dikkat çıkarımı + çevrimiçi L2-düzenlileştirilmiş lojistik SGD (`OnlineAffordanceModel`) |

---

## 2. Eklenen ve Güncellenen Modüller

### `models/lights.py` · Lights-Out Canlı Çözücü
- `3×3`, `4×4` ve `5×5` boyutlu Lights-Out tahtalarını ekran görüntüsünden otomatik tespit eder (`locate`).
- Çoklu kontur + parlak hücre zarfı, hücre içi varyans, 2B Sobel kenar dikiş oranı ve `GF(2)` çözülebilirlik kontrolü ile normal macera odalarında yanlış pozitif üretmez.
- Oturum bazlı sıkışma kara listesi ile etkisiz kalan yanlış tahta adaylarını devre dışı bırakır.

### `models/puzzles.py` · Sekiz Vezir ve Kayıtlı Mini-Oyunlar
- `8×8` satranç tahtalarını otomatik tespit eder (`locate_queens`), açık/koyu kare paritesiyle öz-kalibreli taş okuma (`parse_queens`) yapar.
- İki turlu (`kaynak → hedef`) durum makinesiyle taşınmayan sabit vezirleri çevrimiçi keşfeder ve `solvers.queens.solve` ile çözer.
- `data/episodes/epNN.json` içinde tanımlı kalibre mini-oyunlarda `pipes` (CSP), `sliding` (A*) ve `lights` çözücülerini otomatik devreye alır.

### `models/vlm_agent.py` · Hibrit Gemini VLM + Semantik Oda Tarayıcı (V6)
- **Tek-Atış Semantik Oda Tarayıcı (`_scan_room_frontier`):** Yeni bir ana odaya girildiğinde tek bir görsel taramayla odadaki tüm anlamlı nesneleri (kapılar, çekmeceler, dolaplar, sandıklar, şişeler, raflar, tablolar, halı köşeleri, pencereler) `0..1000` koordinatlarıyla haritalar.
- **Görsel Katmanlar (Visual Set-of-Mark):**
  - `50` / `100` birimlik koordinat cetveli ve `S0..S6` envanter etiketleri,
  - Etkisiz olduğu doğrulanan noktalarda **kırmızı `×`**,
  - Tükenmiş yakın-plan portallarında **turuncu `P:SXX!`**, açık portallarda **camgöbeği `P:SXX`**,
  - Henüz incelenmemiş semantik oda nesnelerinde **yeşil numaralı `[1]..[K]`** işaretleri,
  - Çerçeveli yakın-plan modallarında 50-birim cetvelli **2. büyütülmüş yüksek çözünürlüklü kare** (`_annotate_closeup_zoom`).
- **Hızlı Makro Kuyruk (`backup_taps`):** Ana odada tek API çağrısıyla 2 yedek hedef sıraya alınır; sahne değişimi, eşya toplama, yerel değişim veya yeni üst anlatı metni algılandığı anda kuyruk durdurulup VLM'e dönülür.
- **Sağlamlık ve Döngü Korumaları:**
  - Çok-noktalı portal kaydı ve tükenmiş portal engelleme,
  - Yakın-plan boş tık sınırı (`modal_dry_streak >= 4` → otomatik `↺` geri çıkışı),
  - Lokal ROI + envanter farkı ile eşya tüketimi doğrulama,
  - Başarısız `use_item` sonrası imleçte kalan eşyayı otomatik yuvaya bırakma + reddetme metni algılandığında kendi kendini iyileştirme (`[VLM-HEAL]`),
  - Üçlü model zinciri (`gemini-3-flash-preview` → `gemini-3.5-flash-lite` → `gemini-3.1-flash-lite`) ve `HTTP 429` kota soğutma (`_MODEL_COOLDOWN`),
  - Ek bağımlılık gerektirmez (yalnızca standart Python `urllib`), `.env` dosyası veya `.env/` klasöründen anahtarı okur.

### `models/explorer_policy.py` ve `models/ranker.py` · Yerel Yedek Politika (Baseline B)
- API anahtarı yoksa veya `TRICKY_VLM=0` ise devreye girer.
- `ranker.py`: CIELAB merkez-çevre renk kontrastı, Sobel kenar enerjisi, Shi-Tomasi köşe yoğunluğu, HSV doygunluk, parlaklık kontrastı ve konumsal öncelikten oluşan 6 öznitelik çıkarır; `OnlineAffordanceModel` ağırlıklarını `train` oturumlarında günceller (`data/live/affordance_weights.json`), `eval` ve `simulated` oturumlarında dondurur.
- `explorer_policy.py`: CLAHE + 2B NMS nesne önerileri, MMR uzamsal çeşitlilik, yakın-plan modal tespiti, imleç/üst anlatı/envanter ipucu maskeleme, iki adımlı envanter kullanımı, `↺` geri düğmesi kaçışı, BFS portal navigasyonu ve kalıcı Bilgi Grafı (`data/live/graphs/`).

### `bridge/env.py` · Canlı Çizim Yırtılması Koruması
- Steam'de Tricky Doors'un OpenGL/DWM ön-tampon güncellemesi sırasında `mss` yakalamalarının 1–2 karelik ara-katman (HUD çizilmeden önceki kare) yakalaması kaynaklı sahte `Scene changed during inference` kesintilerini önlemek için canlı modda (`delay > 0`) kısa bir doğrulama okuması eklenmiştir. Gerçek sahne/pencere değişikliklerinde hata vermeye devam eder.

### `evaluation/live_summary.py` · Sunum İçin Performans Değerlendirme Aracı
- Bir veya birden fazla `data/live/*.jsonl` oturumunu analiz eder ve şu metrikleri üretir:
  - Toplam tık, oynanış tıkı (envanter UI hariç), doğru/etkili tık, **isabet oranı (`%`)**, boş tık,
  - Tıklama kırılımı: `portal` (sahne/yakın-plan açılışı), `item_pickup` (imleç-çubuk sızması filtrelenmiş), `local_change`, `back_exit`, `inventory_ui`, `dead`,
  - Keşfedilen tekil sahne sayısı, süre (sn), tık başına süre, politika dağılımı,
  - `train` ve `eval` bölümlerinin çakışmadığının otomatik denetimi,
  - `--markdown` ile sunum slaytlarına doğrudan kopyalanabilir tablo çıktısı.

---

## 3. Yapılandırma ve Çalıştırma

### Ortam Değişkenleri

| Değişken | Varsayılan | Açıklama |
|---|---|---|
| `GEMINI_API_KEY` (veya `GOOGLE_API_KEY`) | `.env` / `.env/*.txt` | Gemini VLM politikasını etkinleştirir; yoksa yerel `explorer_policy` çalışır. |
| `TRICKY_VLM` | etkin (anahtar varsa) | `0` yapıldığında VLM kapatılır ve saf yerel Baseline B çalışır. |
| `TRICKY_GEMINI_MODEL` | `gemini-3-flash-preview` | Birincil Gemini modelini seçer (429/503 durumunda zincirdeki diğer modele geçer). |
| `TRICKY_MEMORY_TAG` | boş | Sembolik hafıza/iz kayıtlarına etiket ekler (`ep01_train_<tag>_vlm_memory.json`). |
| `TRICKY_NO_PERSIST` | `0` | `1` yapıldığında kalıcı hafıza dosyası okunmaz/yazılmaz. |

### Temel Komutlar (PowerShell)

```powershell
cd C:\Git\tricky-doors
$py = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"

# 1. Önizleme (fareye dokunmaz)
& $py main.py live --episode 1 --frames --steps 1

# 2. Hibrit Gemini VLM ile canlı oynatma (geliştirme: train, değerlendirme: eval)
& $py main.py live --episode 1 --apply --split train --frames --steps 60
& $py main.py live --episode 2 --apply --split eval --frames --steps 60

# 3. Baseline B (%100 yerel CV/Arama, API kapalı) ile karşılaştırma
$env:TRICKY_VLM = "0"
& $py main.py live --episode 2 --apply --split eval --frames --steps 60
Remove-Item Env:TRICKY_VLM

# 4. Performans özeti ve sunum Markdown tablosu
& $py -m evaluation.live_summary data\live --markdown
& $py -m evaluation.live_summary data\live\<oturum1>.jsonl data\live\<oturum2>.jsonl --markdown
```

---

## 4. Canlı Bölüm 1 Performans Ölçümleri

Geliştirme bölümü olan **Bölüm 1 (`Locked apartment`, `--split train`)** üzerinde elde edilen karşılaştırmalı sonuçlar (`Bölüm 2–25` temiz `--split eval` değerlendirmesi için `%0` olarak korunmuştur):

| Bölüm | Model / İterasyon | Oynanış Tık | Doğru Tık | İsabet (%) | Sahne | Portal | Eşya + | Yerel Etki | Geri | Boş Tık | Süre (sn) | Gözlenen İlerleme |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Ep 1 | **Local CV/Search (Baseline B)** | 80 | 0 | **0.0%** | 1 | 0 | 0 | 0 | 0 | 80 | 138.7 | `%0` — karanlık oda ipucunu okuyamadı |
| Ep 1 | **Hybrid VLM v1** | 27 | 12 | **44.4%** | 4 | 6 | 1 | 1 | 4 | 15 | 117.2 | Elektrik panosu açıldı, `Broom` toplandı |
| Ep 1 | **Hybrid VLM v2** (+ portal & dead-use) | 46 | 18 | **39.1%** | 2 | 9 | 0 | 0 | 9 | 28 | 264.6 | `Broom` ile örümcek ağları temizlendi |
| Ep 1 | **Hybrid VLM v4-a** (+ 50-birim ızgara + ROI) | 26 | 13 | **50.0%** | 2 | 6 | 1 | 1 | 5 | 13 | 147.0 | `Chips (1/5)` toplandı, şalterle **ışıklar açıldı (`%2`)** |
| Ep 1 | **Hybrid VLM v4-b** (aydınlık oda) | 32 | 20 | **62.5%** | 4 | 8 | 1 | 3 | 8 | 12 | 163.2 | `Rope` toplandı; şömine, akvaryum, kilitli kapı keşfedildi |
| Ep 1 | **Hybrid VLM v5.1** (+ SoM + zoom + makro) | 96 | 38 | **39.6%** | 5 | 17 | 1 | 13 | 7 | 58 | 602.0 | Halı altından `Match` + `Chips (2/5)`, koltuktan `Chips (3/5)` |
| Ep 1 | **Hybrid VLM v6** (+ semantik oda tarayıcı) | 30 | 20 | **66.7%** | 6 | 6 | 1 | 7 | 6 | 10 | 128.7 | 20 nesne haritalandı, `Sleeping pills` toplandı |

### Kısa Analiz
- **Yerel Baseline vs. Hibrit VLM:** Yalnızca görsel dikkat kullanan yerel ajan karanlık odada *"The room is dark."* anlatısını anlayamadığı için `%0.0` isabette kalırken, Hibrit VLM çok adımlı bir bulmaca zincirini (pano → örümcek ağı ipucu → `Broom` → temizlik → `Chips` → şalter → ışıklar → `Rope`, `Match`, `Chips 3/5`, `Sleeping pills`) otonom olarak yürüttü.
- **V6 Semantik Tarayıcı Etkisi:** OpenCV tabanlı gürültülü kenar noktaları yerine tek-atış semantik nesne haritası kullanıldığında isabet oranı **`%66.7`** seviyesine yükseldi, yakın-planlarda gereksiz tıklama ve portal döngüleri ortadan kalktı.
- **Mevcut Sınırlar:** Oyunun kaba ilerleme yüzdesi (`%2`) yalnızca büyük kilometre taşlarıyla (ışıkların açılması, yeni odaya geçiş, mini-oyun tamamlanması) artmaktadır; daha yüksek tamamlanma yüzdeleri için uzun soluklu (150+ adım) çalıştırma ve üst seviye kota destekli Gemini Flash/Pro modelleri hız ve muhakeme kalitesini doğrudan artıracaktır.

---

## 5. Test Doğrulaması

Yeni eklenen [tests/test_hybrid_models.py](../tests/test_hybrid_models.py) dosyası tüm yeni bileşenleri çevrimdışı olarak doğrular:

```powershell
& $py -m unittest discover -v
& $py tests/test_solvers.py
```

- `unittest discover`: **27/27 OK** (10 ekip/köprü testi + 17 yeni hibrit model testi: Lights-Out, 8-Queens sabit taş keşfi, Pipes, Ranker çevrimiçi SGD, Explorer uçtan uca kaçış, modal/imleç maskeleme, VLM loop-guard, portal hafızası, sınır koruyucu, envanter isim kilidi, `live_summary`).
- `tests/test_solvers.py`: **10/10 OK**.
