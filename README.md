# Tricky Doors · Team Orin

Bu proje, bir yapay zekâ modelinin Steam’de açık olan Tricky Doors oyununu görmesini ve fareyle oynamasını sağlar. Model her adımda **oyun görüntüsünü ve o ana ait gözlemi** alır. Karşılığında **tek bir hamle** önerir. Program hamleyi denetler, istenirse oyunda uygular ve yeni görüntüyü modele iletir.

## Örnek dashboard

Python kurmadan incelemek için depoyu **Code → Download ZIP** ile indirin, ZIP’i çıkarın ve [docs/v0.1.4/dashboard.html](docs/v0.1.4/dashboard.html) dosyasını tarayıcıda açın. GitHub, HTML dosyasının kaynak kodunu gösterir. Görseller ve Excel bağlantıları için klasör yapısını koruyun.

[![Örnek oturumun performans paneli](docs/v0.1.4/preview.png)](docs/v0.1.4/README.md)

**01-live** oturumunda 46 tıklamanın ve 54 Gemini isteğinin ölçümleri bulunur. Sağ üstten **02-fireplace** oturumunu seçip **Hamleler** sekmesini açarak dört tıklamanın önce, hedef ve sonra görüntülerini inceleyebilirsiniz.

[Örnek veri açıklaması](docs/v0.1.4/README.md) · [Karşılaştırmalı Excel](docs/v0.1.4/all_sessions.xlsx) · [118 kayıtlık arşiv özeti](docs/v0.1.4/archive_summary.csv)

Açık oyun penceresini modele bağlamak için `python main.py live` komutunu çalıştırın. **Varsayılan olarak yalnızca öneriler gösterilir.** Hamleleri oyunda uygulamak için `--apply` ekleyin.

[Kurulum](#kurulum) · [Spyder ile çalıştırma](#spyder-ile-çalıştırma) · [İlk deneme](#ilk-deneme) · [Proje ve dosya yapısı](#proje-ve-dosya-yapısı) · [Model seçimi](#model-seçimi) · [Steam üzerinde oynatma](#steam-üzerinde-oynatma) · [Yeni model ekleme](#yeni-model-ekleme)

## Kurulum

Windows’ta Git ve Python 3.10 veya üzeri gerekir. Simülasyonu çalıştırmak için Steam gerekmez. GitHub’da bu deponun sayfasında **Code → HTTPS** seçeneğinden adresi kopyalayın. PowerShell’de aşağıdaki komutları sırayla çalıştırın. İlk komut adresi sorar.

```powershell
$adres = Read-Host "Deponun HTTPS adresini yapıştırın"
git clone $adres tricky-doors
cd tricky-doors
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
& $py -m pip install -r requirements.txt
& $py main.py --version
```

Aşağıdaki komutları proje klasöründe çalıştırın. Yeni bir PowerShell penceresi açarsanız `$py` ve `$env:PYTHONUTF8` değişkenlerini yeniden tanımlayın. Modelinizin ek bağımlılıklarını da aynı sanal ortama kurun. Yerel kullanım için aynı PowerShell oturumunda `$env:TRICKY_VLM = "0"` ayarlayın.

## Spyder ile çalıştırma

Kurulumdan sonra [run_spyder.py](run_spyder.py) dosyasını Spyder'da açın ve **F5** tuşuna basın. Parametre girmeniz veya Spyder yorumlayıcısını değiştirmeniz gerekmez. Başlatıcı projenin `.venv` ortamını kullanır ve çıktıyı IPython konsoluna aktarır. `main.py` parametresiz çalıştırıldığında yardım metnini gösterir.

- **Oyun açıkken** istediğiniz bölüme girin. `EPISODE` değerini bu bölümün numarasına ayarlayın. **F5 varsayılan olarak gerçek fareyi kullanır ve en fazla 1.000 karar uygular.**
- **Oyun olmadan** denemek için `MOCK = True` ve `POLICY = None` kullanın.
- **Model seçmek** için örneğin `POLICY = "models.apartment:decide"` yazın. Canlı modda `None` varsayılan sırayı kullanır.
- **Sadece öneriyi görmek** için `APPLY = False` ve `STEPS = 1` kullanın. `STEPS` karar sayısını sınırlar. Canlı uygulama sırasında oyun penceresini ön planda tutun.

Değişiklikleri kaydedip tekrar F5'e basın. Görüntü kaydı ve dış model kullanımı başlangıçta kapalıdır.


## İlk deneme

Program, `--mock` seçeneğiyle bellekte basit bir oda çizer. Örneğin çekmeceye tıklanınca odanın durumu değişir ve sonraki görüntüde çekmece açık görünür. Böylece modelin aldığı veriyi ve ürettiği hamleyi oyunu açmadan kontrol edebilirsiniz.

Örnek modelin simülasyonda nerede tıklayacağını görmek için şu komutu çalıştırın.

```powershell
& $py main.py live --mock --policy experiments.demo:decide
```

Terminalde `PREVIEW`, görüntü boyutu ve `tap` önerisi görünür. [Örnek model](experiments/demo.py) gözlemdeki ilk aday noktayı seçer. Aynı hamleyi simülasyonda uygulamak için şu komutu kullanın.

```powershell
& $py main.py live --mock --policy experiments.demo:decide --apply --steps 1
```

İki komut da gerçek fareyi kullanmaz. `experiments.demo` yalnızca simülasyonda hamle önerir.

## Proje ve dosya yapısı

`main.py live` bir kare alır, gözlem hazırlar ve seçilen politikaları sırayla çağırır. **Politika**, ekrandaki durumu yorumlayarak bir eylem önerir. **Çözücü**, belirli bir bulmacanın kurallarıyla çalışır. Örneğin `models/apartment.py` renkli taşları ve rayları okur. `solvers/chips.py` bu dizilim için hamleleri hesaplar. Politika ilk hamleyi ekran koordinatına çevirir. Sonraki kararda güncel kare okunur.

| Yol | Görevi |
|---|---|
| `main.py`, `VERSION`, `requirements.txt` | Komut satırı, sürüm ve temel Python bağımlılıkları. |
| `interface/device.py`, `interface/windows_game.py` | Aygıt arayüzü, Windows oyun penceresi, görüntü yakalama ve fare hareketleri. |
| `bridge/runner.py`, `env.py`, `schema.py` | Karar döngüsü, ortam bağlantısı ve hamle doğrulama. |
| `bridge/sampling.py`, `layout.json`, `demo.py` | Görüntü seçimi, arayüz bölgeleri ve simülasyon. |
| `perception/screen.py`, `ocr.py`, `minigame_parsers.py` | Sahne farkı, metin okuma ve bulmaca hücrelerini ayırma. |
| `models/` | Görüntüyü eyleme çeviren politikalar ve vezir tanımada kullanılan `queens.csv` örnekleri. |
| `solvers/` | Arama, kısıt çözme ve bulmacaya özgü durum geçişleri. |
| `agent/autopilot.py`, `explorer.py`, `minigame_runner.py` | Ayrı otopilot döngüsü, keşif ve mini oyun yönetimi. |
| `vlm/advisor.py` | İsteğe bağlı görsel dil modeli bağlantısı. |
| `experiments/` | Simülasyon, alternatif keşif yaklaşımları ve kayıt temelli deneyler. |
| `data/episodes/`, `data/live/` | Bölüm ayarları ve çalıştırma sırasında üretilen yerel oturum kayıtları. |
| `evaluation/`, `tests/`, `tools/` | Politika karşılaştırmaları, tekrar oynatma, otomatik testler ve yardımcı araçlar. |

## Model seçimi

[Varsayılan sıra](models/__init__.py) aşağıdaki ilk sekiz satırdır. `None` döndüren politika sırayı bir sonrakine bırakır. `stop` ise geçerli bir karardır ve oturumu durdurur. Tek bir politikayı denemek için `--policy` ile aşağıdaki adı verin. Birden fazla `--policy` kullanırsanız karar sırasını komuttaki sıra belirler.

| Politika | Nasıl çalışır? |
|---|---|
| `models.lights:decide` | Işık tablosunu algılar ve açık/kapalı durumları GF(2) üzerinde doğrusal denklemlerle çözer. |
| `models.lockpick:decide` | Kilit pimlerinin durumlarını izler ve geri bildirimden doğru basma sırasını öğrenir. |
| `models.apartment:decide` | Birinci bölümde vezirler için geri izleme, renkli taşlar için genişlik öncelikli arama (BFS), bakır borular için dönüş maliyetine göre yol arama kullanır. |
| `models.escape:decide` | Birinci bölümde buzlu pencere ve envanter durumuna göre eşya kullanımını planlar. |
| `models.puzzles:decide` | Vezir tahtasını veya bölüm ayarlarıyla tanımlanmış boru, kaydırma ve ışık tablolarını ilgili çözücüye yönlendirir. |
| `models.vlm_agent:decide` | Gemini yapılandırılmışsa sahne ve envanterden hedef önerir. Çevrimdışı kullanımda kapatın. |
| `models.explorer_policy:decide` | Denenmemiş hedefleri, ziyaret edilen sahneleri ve eşya denemelerini izler. Bilinen sahneler arasında BFS ile rota arar. |
| `models.ranker:decide` | Görsel belirginlik, yenilik ve önceki tıklamaların sonuçlarından öğrenilen puanla adayları sıralar. |
| `models.wheel:decide` | Açıkça seçildiğinde renkli bağlantıları okur ve yer değiştirecek parçaları sırayla seçer. |

PowerShell’de çevrimdışı örnekler için `TRICKY_VLM=0` kullanın. Aşağıdaki ilk komut yalnızca daire politikasını, ikinci komut önce daire sonra genel keşif politikasını dener. İkisi de önizlemedir.

```powershell
$env:TRICKY_VLM = "0"
& $py main.py live --episode 1 --policy models.apartment:decide
& $py main.py live --episode 1 --policy models.apartment:decide --policy models.explorer_policy:decide
```

Gemini kullanacaksanız `GEMINI_API_KEY` veya `GOOGLE_API_KEY` değerini yerel ortamda tanımlayıp `TRICKY_VLM=1` ayarlayın ve `--policy models.vlm_agent:decide` seçin. Bu modda oyun görüntüleri dış servise gönderilebilir ve API maliyeti oluşabilir. Anahtarları Git’e eklemeyin. `ranker.py` için isteğe bağlı görsel danışmanın adresi ve modeli `TRICKY_VLM_URL` ve `TRICKY_VLM_MODEL` ile ayarlanır.

### Çözücü dosyaları

- `search.py` ortak BFS ve en kısa yol işlevlerini sağlar. `maze.py` labirentte yol bulur. `chips.py` boş yuvaya bağlı taşları kullanarak hedefe uzaklığı hesaplar.
- `queens.py` satır ve çapraz çakışmalarını eler. `lights_out.py` ikili ışık durumlarını, `sliding.py` kayan parçaları, `hanoi.py` disk taşıma sırasını çözer.
- `pipes.py` ve `copper.py` boru bağlantılarıyla, `wiring.py` renkli bağlantı düzeniyle, `combo_lock.py` kombinasyon kilitleriyle, `hidden_object.py` gizli nesne hedefleriyle ilgilenir.
- `solvers/islands/` altında `bird_dials.py` kadranları, `bridges.py` kesişen yolları, `mills.py` yönlü rayları ve `panels.py` kayan panelleri işler.

### Deneysel politikalar ve değerlendirme

`experiments/demo.py` örnek odayı, `external.py` harici yerel model bağlantısını, `local_hybrid.py` çevrimdışı karar akışını sağlar. `coverage_search.py` yeni bölgeleri araştırır. `case_memory.py` geçmiş görüntülerden benzer örnekler getirir. `trajectory.py` kayıtlı hamle dizilerinden daha kısa rota çıkarır. Bu modüller varsayılan politika zincirinde yer almaz.

Aynı hamle bütçesiyle iki taş yerleşimini karşılaştırmak için aşağıdaki komutları kullanın. `evaluation/compare_chips.py` her başlangıç için yöntem, başarı, hamle ve tekrar sayısını CSV’ye yazar. `evaluation/apartment_replay.py` kayıtlı karelerde politika kararlarını denetler.

```powershell
& $py -m evaluation.compare_chips regular.csv
& $py -m evaluation.compare_chips crossed.csv --crossed
```

## Model girdileri

Program her turda `decide(obs, bgr)` fonksiyonunu çağırır. İki girdi de aynı oyun görüntüsüne aittir.

### Oyun görüntüsü · `bgr`

`bgr`, NumPy türü `uint8` olan bir görüntü dizisidir. Steam’de oyunun çizildiği alan **kendi çözünürlüğünde** alınır. Tam ekran veya pencere modunda çalışabilirsiniz.

| 1920 × 1080 tam ekranda | Değer |
|---|---|
| Görüntü boyutu, `bgr.shape` | `(1080, 1920, 3)` — yükseklik, genişlik, kanal sayısı |
| Oyun alanı, `obs["size"]` | `[1920, 1080]` — genişlik, yükseklik |
| Görüntünün merkezindeki piksel | `bgr[540, 960]` |
| Aynı noktaya tıklamak için | `"xy": [960, 540]` |

Kanallar mavi, yeşil ve kırmızı sırasındadır. Model RGB bekliyorsa `rgb = bgr[:, :, ::-1].copy()` kullanın. Görüntüyü model için küçültür veya kırparsanız bulduğunuz hedefi orijinal görüntünün koordinatlarına geri çevirin.

### Oyun gözlemi · `obs`

| Alan | İçerik |
|---|---|
| `id` | Bu gözlemin kimliği. Hamleye aynen kopyalanır. |
| `size` | Oyun alanının genişliği ve yüksekliği. |
| `candidates` | Olası tıklama noktaları. Her biri `[x, y]` biçimindedir. Her nokta bir nesneye karşılık gelmeyebilir. |
| `candidates_uv` | Aynı noktaların 0–1 aralığındaki koordinatları. |
| `inventory` | Dolu olduğu tahmin edilen eşya yuvaları. Her kayıtta yuva numarası (`slot`), merkez (`xy`, `uv`) ve oturuma özgü eşya kimliği (`item`) bulunur. |
| `scene` | Görüntünün farklı bölgelerine ait görsel özetler. Sahneleri karşılaştırmak için kullanılabilir. |
| `previous` | İlk turda `None`. Daha sonra önceki kararı veren model (`policy`), hamle (`action`) ve değişen piksellerin oranı (`change`). |
| `episode`, `split`, `simulated` | Bölüm etiketi, kayıt grubu ve simülasyon bilgisi. |
| `version`, `timestamp` | Gözlem biçiminin sürümü ve gözlem zamanı. Projenin sürümü [VERSION](VERSION) dosyasında tutulur. |

## Model çıktıları

Model her çağrıda **bir Python sözlüğü veya `None`** döndürür. Aşağıdaki örneklerde `k = obs["id"]`.

| Çıktı | Programın yapacağı işlem |
|---|---|
| `{"id": k, "op": "tap", "xy": [x, y]}` | Belirtilen noktaya bir kez tıklar. |
| `{"id": k, "op": "drag", "xy": [x, y], "to": [a, b]}` | Fareyi ilk noktada basılı tutar, ikinci noktaya taşır ve bırakır. |
| `{"id": k, "op": "wait"}` | Bu turu bekleyerek geçirir. Sonraki tur için yeni görüntü alır. |
| `None` | Aynı turda sıradaki modele danışır. Hiçbir model hamle önermezse oturum biter. |
| `{"id": k, "op": "stop"}` | Diğer modellere danışmadan oturumu bitirir. |

Koordinatlar Python `int` türünde olmalı. Sol üst köşe `(0, 0)`, sağ alt köşe `(genişlik - 1, yükseklik - 1)` konumundadır. Pencerenin masaüstündeki konumunu eklemeyin. Model 0–1 aralığında konum üretiyorsa `bridge.schema.pixels(u, v, obs["size"])` ile piksele çevirin.

Hamle sözlüğüne puan veya açıklama gibi ek alanlar koymayın. Bir eşyayı kullanmak için önce envanterdeki yuvasına tıklayın. Sonraki gözlemde seçimi kontrol edip hedefe ikinci bir `tap` gönderin.

## Yeni model ekleme

### Örnek 1 · Tıklama noktalarını puanlama

[models/ranker.py](models/ranker.py) dosyasını `models/secici.py` adıyla kopyalayın. Kopyadaki `score` fonksiyonunu aşağıdakiyle değiştirin. Bu örnek, görüntünün merkezine en yakın adayı seçer.

```python
def score(obs, rgb):
    h, w = rgb.shape[:2]
    return [
        -((x - w / 2) ** 2 + (y - h / 2) ** 2)
        for x, y in obs["candidates"]
    ]
```

`decide`, görüntüyü RGB’ye dönüştürür ve `score(obs, rgb)` fonksiyonunu çağırır. Dönen listede her aday için aynı sırada bir sonlu sayı bulunmalıdır. En yüksek puanlı nokta `tap` hamlesine çevrilir.

```powershell
& $py main.py live --mock --policy models.secici:decide
```

Kendi modelinizi bağlarken merkez uzaklığı hesabını modelin tahminiyle değiştirin. Ağırlıkları modül yüklenirken bir kez okuyun. Sahneyi tanımıyorsanız veya tahmine güvenmiyorsanız `None` döndürün. Merkeze yakınlık örneği yalnızca bağlantıyı denemek içindir.

### Örnek 2 · Bulmaca tahtasını çözücüye verme

[models/lights.py](models/lights.py) içindeki `locate(obs, bgr)`, ışık tahtasını tanıdığında `((x, y, genişlik, yükseklik), satır_sayısı, sütun_sayısı)` döndürmelidir. Tahta görünmüyorsa `None` döndürür.

Örneğin `((400, 100, 300, 300), 3, 3)` döndüğünde program dokuz hücreyi okur ve açık/kapalı durumlarını ışık çözücüsüne verir. Çözücü orta hücreyi seçerse bu hücrenin merkezi `[550, 250]` olarak hesaplanır. `decide` o noktaya bir `tap` önerir. Sonraki turda tahta yeniden okunur.

### Modeli çağrı sırasına ekleme

`--policy models.secici:decide` ifadesi, `models/secici.py` içindeki `decide` fonksiyonunu seçer. Modeliniz hedefi doğrudan buluyorsa puanlama örneğini kullanmadan kendi `decide(obs, bgr)` fonksiyonunuzu yazabilirsiniz.

Modeli her çalıştırmada kullanmak için [models/__init__.py](models/__init__.py) içindeki `POLICIES` listesine ekleyin. Örneğin önce ışık tahtasını aramak, bulunamazsa genel modele danışmak için şu sırayı kullanın.

```python
POLICIES = ["models.lights:decide", "models.secici:decide"]
```

İlk `None` dışı karar seçilir. Komutta `--policy` belirtirseniz varsayılan liste yerine yalnızca belirttiğiniz modeller çağrılır. Birden fazla model için seçeneği istediğiniz sırayla tekrarlayın.

## Steam üzerinde oynatma

1. Steam’de Tricky Doors’u açın ve oynamak istediğiniz bölüme girin. Oyun alanını kapatan pencereleri ve Steam katmanını kapatın.
2. Varsayılan politikaların önerisini inceleyin. `--episode` kayıt için bölüm numarasını belirtir. Oyunda bölüm seçmez.

   ```powershell
   & $py main.py live --episode 1
   ```

3. Önerilen hedefi doğruladıktan sonra tek hamle uygulayın.

   ```powershell
   & $py main.py live --episode 1 --apply --steps 1
   ```

4. Art arda en fazla beş karar için `--steps 5` kullanın. Her adımda yeni görüntü alınır. Oturumu kesmek için terminalde **Ctrl+C** kullanın.

**Önizleme ve uygulama ayrı oturumlardır.** İkinci komut güncel görüntü üzerinden yeniden karar verir. Sahne değiştiyse öneri de değişebilir. `abstain` görürseniz tüm modeller `None` döndürmüştür.

### Hamle oyuna nasıl ulaşır?

Modelin oyun motoruna doğrudan bağlanması gerekmez. Program Windows üzerinden fare girdisi gönderir.

1. [Karar döngüsü](bridge/runner.py) modelleri çağırır ve ilk öneriyi seçer.
2. [Hamle denetimi](bridge/schema.py) gözlem kimliğini, işlem türünü, koordinatları ve engellenen bölgeleri kontrol eder.
3. [Oyun ortamı](bridge/env.py) sahneyi yeniden kontrol eder. `--apply` açıksa [Windows sürücüsü](interface/windows_game.py) hedefi masaüstü konumuna çevirip fare hareketini uygular.
4. Görüntü sabitlenince program yeni gözlemi oluşturur. Model önceki hamlenin sonucunu `obs["previous"]` ve yeni görüntüyle birlikte değerlendirebilir.

Oyun odağı kaybolursa veya pencerenin boyutu değişirse oturumu yeniden başlatın. [Yerleşim ayarları](bridge/layout.json) pencereye göre ölçeklenir. Farklı en-boy oranlarında envanter ve ipucu düğmesinin konumunu kontrol edin.

## Kayıtlar ve testler

Her oturum `data/live/` altında bir JSONL dosyası oluşturur. Simülasyon kayıtları `data/live/mock/` altındadır. Görüntüleri PNG olarak saklamak için `--frames` ekleyin. Dosya yolu `observation.frame` alanında bulunur.

- `observation` modelin aldığı gözlemdir.
- `proposal` önizlemede modelin önerdiği hamledir.
- `decision` programın seçtiği işlemdir. Önizlemede yalnızca bekleme veya durma kaydedilir.

Bir hamlenin sonucunu bulmak için sonraki gözlemdeki `previous.action.id` ile önceki gözlemin `id` değerini eşleştirin. `change` görüntü farkını ölçer. Bölüm başarısını oyunun gösterdiği tamamlanma yüzdesiyle değerlendirin.

Eğitim ve değerlendirme kayıtlarında farklı bölümler kullanın. `--split train` ve `--split eval` için `--episode` ve `--apply` gerekir.

```powershell
& $py -m unittest discover -s tests -t .
& $py tests/test_solvers.py
& $py main.py solve lights "[[1]]"
& $py main.py --help
```

İlk iki komut oyun bağlantısını, örnek modelleri, çözücüleri ve simülasyonları test eder. Üçüncü komut tek hücreli ışık bulmacası için `[(0, 0)]` döndürür.

**Otopilot hakkında** · `main.py autopilot` kendi keşif ajanını kullanır ve `--apply` beklemeden oyunu kontrol eder. `models/` altındaki modellerle oynamak için `main.py live` kullanın.

## Otomatik performans ölçümü

Mevcut sanal ortamı güncellemek için proje kökünde PowerShell ile şu komutu çalıştırın.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`run_spyder.py` ile F5 ve `main.py` alt komutları aynı ölçüm katmanını kullanır. Yardım ve sürüm sorguları oturum açmaz. Oyun olmadan güvenli deneme için aşağıdaki komutu kullanabilirsiniz.

```powershell
.\.venv\Scripts\python.exe main.py live --mock --policy experiments.demo:decide --apply --steps 3
```

Her oturumun klasörü konsolda görünür. Varsayılan konum `data/metrics/<tarih-saat-komut-kimlik>/`. Değiştirmek için `TRICKY_METRICS_DIR` ortam değişkenini ayarlayın.

- `evaluation/metrics.py` oturumu yönetir. `events.jsonl` çalışma sırasında satır satır yazılır. Ctrl+C ile kontrollü çıkışta işlemin bitmesini bekleyin. Süreci zorla kapatmak son dosyaların üretilmesini engelleyebilir.
- `evaluation/metric_export.py` kapanışta `metrics.xlsx`, dolu tablolar için CSV ve uygun seriler için SVG grafikler oluşturur. `summary.csv` süreyi, girişleri, karar gecikmelerini, işlemci kullanımını ve örneklenen en yüksek RAM değerini özetler. Süreler saniye, gecikmeler milisaniye, bellek MiB cinsindendir.
- `policies.csv` çağrı ve önerileri, `decisions.csv` seçilen kararları, `inputs.csv` aygıta gönderilen girişleri gösterir. Önizleme fare hareketi sayılmaz. Mock girişleri sanaldır. Piksel değişimi tek başına bölüm ilerlemesi anlamına gelmez.
- Arama çalışırsa `layers.csv` BFS derinliğine göre durum sayılarını, `queens.csv` aday ve çıkmaz sayılarını verir. Önbellekten okuma yeni arama değildir. Gemini çağrılarında yalnızca servis bildirirse token sayıları alınır.
- `python -m evaluation.historical` kayıtlı deneylerin özetini çevrimdışı olarak `data/metrics/historical/` altında yeniden üretir. Yeni oturumlar otomatik olarak bu veri kümesine katılmaz.

## v0.1.4 • Performans paneli

`run_spyder.py` ile F5 ve `main.py` üzerinden çalıştırılan görevler aynı ölçüm katmanını kullanır. Komut bittiğinde veya kontrollü olarak kesildiğinde `data/metrics/dashboard.html` ve ilgili oturumdaki `dashboard.html` güncellenir. HTML dosyasını tarayıcıda doğrudan açın. İnternet ve web sunucusu gerekmez. Çalışma sırasında olaylar `events.jsonl` dosyasına yazılır. İşlemi zorla kapatırsanız son raporlar oluşmayabilir.

| Spyder ayarı | Etkisi |
|---|---|
| `OPEN_DASHBOARD = True` | Gerçek live oturumundan sonra tarayıcıyı açar. Terminalde otomatik açmayı kapatmak için `$env:TRICKY_DASHBOARD_OPEN="0"` kullanın. |
| `SAVE_EVIDENCE = True` | Dokunma ve sürükleme önerilerinde önce, hedef ve varsa sonra karelerini en fazla 960 piksel genişlikte JPEG olarak saklar. Kapatmak için terminalde `$env:TRICKY_EVIDENCE="0"` kullanın. `SAVE_FRAMES` tam PNG kaydı için ayrı ayardır. |
| `START_PERCENT = None` | Doğrulanmış bir başlangıç yüzdesi biliyorsanız sayı girin. Terminal karşılığı `live --start-percent 55`. Yeni deneyde değeri kontrol edin. |
| `MOCK = True`, `USE_VLM = False` | Oyun ve dış API kullanmadan deneme yapın. `APPLY=True` ve `MOCK=False` gerçek fareyi kullanır. VLM açıksa görüntüler dış servise gidebilir. |

### Paneli yeniden üretme

PowerShell'de proje kökünde çalıştırın.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py main.py dashboard --open
& $py main.py dashboard --root data/metrics/archive --legacy data/live
& $py main.py dashboard --open
```

İkinci komut doğrudan `data/live` altındaki eski JSONL dosyalarını ayrı bir arşive alır. Tek bir JSONL yolu da verilebilir. Son komut ana paneldeki arşiv bağlantısını etkinleştirir. Eski kayıtlarda geçen süre ilk ve son gözlem arasındadır. Yalnızca sonraki gözlemin doğruladığı işlemler sayılır. Aynı deney arşivde ve normal ölçümlerde bulunabilir. Bu iki grubun toplamlarını birleştirmeyin. Sahne ve eylem türü varsa VLM kayıtlarından gözlem kimliğiyle eşleştirilir. Geçmiş kareler yerel PNG dosyalarına bağlıdır. Projeyi taşırsanız arşivi yeniden üretin.

- `evaluation/analytics.py` oranları, arama ve bulmaca özetlerini hesaplar. `evaluation/dashboard.py` eski kayıtları, inceleme dosyalarını, Excel ve ısı haritasını işler. `evaluation/dashboard.html` çevrimdışı arayüz şablonudur.
- `all_sessions.xlsx`, `episode_comparison.csv`, `model_comparison.csv`, `puzzle_comparison.csv` ve `api_comparison.csv` oturum bazında karşılaştırma içerir. Tek oturumda `analysis_*.csv`, `screenshots/` ve tıklama varsa `heatmap.png` bulunur. Excel dosyasını kilitleyen bir uygulama varsa kapattıktan sonra dashboard komutunu tekrarlayın.
- Görüntüler, değerlendirmeler ve makineye özgü yollar yereldir. Arşivleri paylaşmadan önce içeriklerini kontrol edin. Uzun çalışmalarda görüntüler disk alanı kullanır.

### Ölçümleri doğrulama

1. **Bölüm** sekmesinde başlangıç, bitiş, tamamlanma anı ve müdahale sayısını doğrulayın. Live modu kendi başına seçim ekranına geçmez. Autopilot yapılandırılmış yüzde bölgesi ve kullanılabilir OCR varsa seçim kartını okuyabilir. Tam otonom tamamlanma için gerçek live oturumu, %0 başlangıç, %100 bitiş ve doğrulanmış sıfır müdahale gerekir.
2. **Hamleler** sekmesinde satıra tıklayın veya kaydırıcıyı kullanın. Bilinen sonuçları ve bulmaca adlarını işaretleyin. Açıklamalar eylem türünden oluşturulur. Taş tahtasında beklenen ardıl durum ekrandan okunabilirse otomatik başarı kaydedilir. Görsel değişim ve API yanıtı tek başına başarı değildir.
3. **Değerlendirmeyi indir** ile JSON dosyasını kaydedin. Aşağıdaki komutla içe aktarın. Arşiv oturumlarında ayrıca `--root data/metrics/archive` ekleyin. Orijinal CSV ve JSONL dosyaları korunur. Yeni değerlendirme aynı oturumun önceki review.json dosyasının yerini alır.
4. **Bulmacalar** sekmesinde aynı isimle etiketlenmiş ardışık hamleleri inceleyin. Deneme sayısı, çözüm sonucu, çözücü ve bilinen optimal uzunluğu doğrulayın. Yeni etiketten sonra oluşan aralıkları görmek için önce içe aktarın. Değişiklikleri tekrar indirip içe aktarın.

```powershell
& $py main.py dashboard --review "C:\tam\yol\oturum-review.json" --open
```

### Yorumlama sınırları

- Başarı oranı doğrulanmış başarılı girişlerin sonucu bilinen girişlere oranıdır. Tekrar aynı oturumdaki aynı başlangıç koordinatıdır. Farklı sahnelerde aynı konum kullanılmış olabilir. Isı haritası tüm sahneleri birleştirir.
- Bulmaca süresi ilk karar döngüsünün başlangıcından son kararın sonuna kadardır. Algılama gecikmesi karar döngüsünün başından politika tanıma bildirimine kadardır ve bazı politikalarda çözüm hesabını da içerir. Optimalite yüzdesi aynı birimle ölçülen optimal hamle sayısının uygulanan hamlelere oranıdır.
- Arama sayaçları BFS, vezir geri izleme, kayan taş A* ve IDA* uygulamalarına bağlıdır. Üretilen düğümler kökü ve reddedilen adayları içerir. BFS tekrarları daha önce keşfedilen durumlar, IDA* tekrarları doğrudan geri dönüşlerdir. Derinlik öncelikli yöntemlerde frontier için etkin yol uzunluğu kullanılır. Vezirlerde her çocuk çağrısından dönüş, IDA* içinde başarısız yolun geri alınması sayılır. Etkin dallanma katsayısı çözüm derinliği d bilindiğinde 1+b+…+b^d = üretilen düğüm sayısı denklemiyle hesaplanır.
- API yanıtı, hedefin geçerli ya da başarılı olduğu anlamına gelmez. Token oranları sağlayıcının bildirdiği tüketim üzerindendir. Prompt önbelleği, taş mesafe tablosu önbelleği ve API çağrısız hamleler farklı ölçümlerdir. Bilinmeyen hata nedenleri ve geçmişte kaydedilmeyen alanlar tahmin edilmez.
