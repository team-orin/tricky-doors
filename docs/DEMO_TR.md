# BLG521E • Sınıf demosu

Hızlı başlangıç için proje kökündeki demo_chips.cmd dosyasına çift tıklayın. Komut satırından çalıştırmak için proje kökünde PowerShell açın. Aşağıdaki kayıt bu bilgisayarda bulunur. Git, data/live klasörünü dışarıda bırakır. Başka bilgisayara geçerken JSONL ile birlikte data/live/frames/b84d4587414049f09d27e1aaa2821226 klasörünü aynı göreli konuma taşıyın.

```powershell
$py = ".\.venv\Scripts\python.exe"
$log = "data/live/805b785bbeb14a93997e5038ff121f7c.jsonl"
& $py -m bridge.chip_demo $log
& $py -m bridge.chip_demo $log --show 0
```

İlk komut bütün kaydı denetler. İkinci komutta herhangi bir tuşla ilerleyin, Esc ile çıkın. Otomatik oynatmak için --show 1200 kullanın. Steam, internet ve API anahtarı gerekmez.

## 15 dakikalık anlatım

- **0–2 dk.** Bir odada nesneleri bulmak ile kuralları bilinen bir bulmacayı çözmek farklı belirsizlikler taşır. Oyun köprüsü her adımda ekranı, boyutu ve gözlem kimliğini verir. Model bir hamle üretir. Köprü eski kimlikle gelen hamleyi reddeder.
- **2–5 dk.** Altı sabit yuvanın merkezindeki renkleri HSV uzayında ölçüyoruz. Sol üstten saat yönünde G yeşil, B mavi, Y sarı, O turuncu, P mor ve nokta boş yuvayı temsil eder. Her simge bir kez görünmeli. Bakış açısı ve renk eşikleri bu bulmacaya özeldir.
- **5–8 dk.** Durum bir dizilim, kenar boş komşuya tek taş kaydırmadır. Tüm hamlelerin maliyeti bir ve her hamle tersine çevrilebilir. Hedeften genişlik öncelikli arama (BFS) ile ilk ulaşılan katman en kısa uzaklığı verir. Her adımda uzaklığı bir azaltan ilk komşuyu seçiyoruz. Altı farklı simge 6! = 720 durum verir. Tablo için zaman O(V+E), bellek O(V). Büyük bulmacalarda durum sayısı hızla büyür.
- **8–11 dk.** Demoyu açın. P.OYGB durumunda ilk öneri sol üstteki mor taşı boş yuvaya taşır. Sarı çember tıklanacak yeri gösterir. Sonraki karede .POYGB okunur. Uzaklık 13'ten 12'ye iner. GBY.OP okununca ajan durur. Kayıtlı hamleler yalnızca doğrulama için kullanılır. Görüntüler önceden kaydedildiği için farklı bir hamlenin oyundaki sonucunu bu demoda deneyemeyiz.
- **11–13 dk.** Sentetik sonuçları gösterin. 720 dizilişin ortalaması 20,18 hamle ve en uzun çözüm 34 hamle. Bu test algılama hatalarını ölçmez. Gerçek görüntü deneyi tek bir eğitim kaydıdır.
- **13–15 dk.** Bölüm ilerlemelerini ve kısıtları açıklayın. Birinci bölüm eğitim için kullanıldı. İkinci ve üçüncü bölümler yönlendirmeli. Üçü de performans ortalamasının dışında kalır. Açık oda keşfinde nesne tanıma ve uzun eylem zincirleri hâlâ sınırlayıcıdır.

## Puanların kapsamı

15 Aralık 2026 tarihinde Steam menüsünde okunan kayıtlı ilerleme aşağıdadır.

| Bölüm | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|
| İlerleme | %10 | %13 | %7 | %2 | %0 | %0 |

Önceki dosyada 4–7 ortalaması %8. Yönlendirmeli bölümleri çıkartıp 4–9 aralığını aldığımızda menü ortalaması 32/6 = %5,33. Menü, başlangıç değerlerini veya eylemlerin kimden geldiğini tek başına doğrulamaz. 8 ve 9 için eksik başlangıç kanıtı nedeniyle bu ikinci değeri bağımsız AI sonucu olarak sunmayın. Yerel ekran kayıtları data/live/menu_20261215 altında saklanır.

```powershell
& $py -m evaluation.benchmark
& $py -m evaluation.episode_score data/live/overnight_eval_scores.json
& $py -m evaluation.episode_score data/live/overnight_eval_scores.json --audit data/live
```

Son komut, eski sonuç dosyasıyla 2 için etiket çakışması ve 8 ile 9 için eksik puan uyarısı vererek başarısız olmalıdır. 2. bölümün eski .split dosyası eval, puan kaydı ise guided diyor. Yönlendirmeli olduğu için bu bölümü kapsam dışında tutuyoruz. Ham kayıtları değiştirmedik. Kanıt alanının dolu olduğunu kontrol eder, içeriğin doğruluğunu insan incelemelidir. Ders için seçilmiş hedef kümesini sonuçlara bakmadan önce belirleyin.
