# Tricky Doors · Team Orin

Bu proje, bir yapay zekâ modelinin Steam’de açık olan Tricky Doors oyununu görmesini ve fareyle oynamasını sağlar. Model her adımda **oyun görüntüsünü ve o ana ait gözlemi** alır. Karşılığında **tek bir hamle** önerir. Program hamleyi denetler, istenirse oyunda uygular ve yeni görüntüyü modele iletir.

Açık oyun penceresini modele bağlamak için `python main.py live` komutunu çalıştırın. **Varsayılan olarak yalnızca öneriler gösterilir.** Hamleleri oyunda uygulamak için `--apply` ekleyin.

[Sınıf demosu ve puan denetimi](docs/DEMO_TR.md) · [Kurulum](#kurulum) · [İlk deneme](#ilk-deneme) · [Model girdileri](#model-girdileri) · [Model çıktıları](#model-çıktıları) · [Yeni model ekleme](#yeni-model-ekleme) · [Steam üzerinde oynatma](#steam-üzerinde-oynatma) · [PDF rehberi](docs/Tricky_Doors_Model_Baglantisi.pdf)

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

Aşağıdaki komutları proje klasöründe çalıştırın. Yeni bir PowerShell penceresi açarsanız `$py` ve `$env:PYTHONUTF8` değişkenlerini yeniden tanımlayın. Modelinizin ek bağımlılıklarını da aynı sanal ortama kurun.

## İlk deneme

Program, `--mock` seçeneğiyle bellekte basit bir oda çizer. Örneğin çekmeceye tıklanınca odanın durumu değişir ve sonraki görüntüde çekmece açık görünür. Böylece modelin aldığı veriyi ve ürettiği hamleyi oyunu açmadan kontrol edebilirsiniz.

Örnek modelin simülasyonda nerede tıklayacağını görmek için şu komutu çalıştırın.

```powershell
& $py main.py live --mock --policy experiments.demo:decide
```

Terminalde `PREVIEW`, görüntü boyutu ve `tap` önerisi görünür. [Örnek model](models/demo.py) gözlemdeki ilk aday noktayı seçer. Aynı hamleyi simülasyonda uygulamak için şu komutu kullanın.

```powershell
& $py main.py live --mock --policy experiments.demo:decide --apply --steps 1
```

İki komut da gerçek fareyi kullanmaz. `experiments.demo` yalnızca simülasyonda hamle önerir.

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
2. Modelinizi `POLICIES` listesine ekledikten sonra öneriyi inceleyin. `--episode` kayıt için bölüm numarasını belirtir. Oyunda bölüm seçmez.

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
& $py -m unittest discover
& $py tests/test_solvers.py
& $py main.py solve lights "[[1]]"
& $py main.py --help
```

İlk iki komut oyun bağlantısını, örnek modelleri, çözücüleri ve simülasyonları test eder. Üçüncü komut tek hücreli ışık bulmacası için `[(0, 0)]` döndürür.

**Otopilot hakkında** · `main.py autopilot` kendi keşif ajanını kullanır ve `--apply` beklemeden oyunu kontrol eder. `models/` altındaki modellerle oynamak için `main.py live` kullanın.
