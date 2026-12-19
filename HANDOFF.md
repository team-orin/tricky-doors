# Tricky Doors v0.1.4 • Oturum devri

Yerel inceleme sürümü. Kullanıcı inceleyene dek commit veya push yapma. Önce README içindeki v0.1.4 bölümünü oku. F5 ayarlarında USE_VLM=True ve APPLY=True olabilir. Gerçek oyun veya API çağrısı olmadan test için mock kullan. Temel kontroller python -m unittest discover -s tests -t . ve python main.py dashboard. Ana çıktılar data/metrics, eski JSONL arşivi data/metrics/archive altındadır. Eski ve yeni deneyleri çift sayma. Ölçüm modülü, çevrimdışı panel ve değerlendirme akışı eklendi. Bilinmeyen ilerlemeyi, bulmaca başarısını ve API hatası türünü uydurma. Aşağıdaki kayıtlar önceki sürümün deney geçmişidir.

## v0.1.3 • Deney geçmişi

Yeni bir AI oturumunda şu istekle başla.

> HANDOFF.md ve README.md dosyalarını oku. git status ve son commit’leri kontrol et. Kullanıcının yerel değişikliklerini koru. Önce mock testlerini çalıştır, mevcut deneyleri yeniden üret. Ardından Locked Apartment mikrodalga ekranında hangi gözlemin eksik olduğunu kayıtlı karelerle araştır. Yeni hipotezi önce çevrimdışı test et. Kullanıcı açıkça istemedikçe gerçek fareyi çalıştırma, ilerlemeyi sıfırlama veya ücretli API kullanma.

## Geçmiş ve kanıt

- fb658f1 temel v0.1.3. Ana amaç ekrandan algılayan, yerel karar veren ve eylemin sonucunu tekrar gözlemleyen bir ajan. Çözüm rehberi, oyun belleği veya kayıt dosyası müdahalesi kullanma.
- 4781392 bulmaca deneyleri. Aynı başlangıç durumları üzerinde rastgele, açgözlü, bellekli ve BFS yöntemleri karşılaştırıldı. Erişilebilir başlangıçları tüm permütasyonlardan ayır.
- ecc0a48 daire bulmacaları. Vezirler için kısıtlı geri izleme, renkli taşlar için ters BFS kullanılıyor. Görüntüden grafiği doğru seçmek kritik. Yanlış grafikte iki başarısız dokunuştan sonra yardım gerekti.
- 4a404c7 deney belgeleri. docs/v0.1.3/progress.csv ve progress.png tarihsel profil kanıtı. Birinci bölüm %0 → %55, mikrodalga tuş takımında kaldı. Bu oturumda tamamlanan bölüm yok. Diğer bölümlerde önceden görülen yüzdeleri yeni kazanım olarak yazma.
- 92047b7 ve 6d1bbfc Spyder desteği. Anaconda içindeki cv2 DLL çakışmasını önlemek için run_spyder.py proje .venv yorumlayıcısında main.py başlatır. Varsayılan gerçek fare, 1000 karar, VLM kapalı. F5 öncesi dosyadaki ayarları kontrol et.
- Merkezi ölçüm aşaması. 1307 kayıt içeren assisted_trace.csv üzerinden 854 dokunma, 55 sürükleme ve 3576.249 saniye hesaplandı. Duraklamalar ve AI asistanının müdahaleleri dahil. Yerel ajanın tek başına bitirme süresi bilinmiyor. Çapraz grafikte 360 durum, 16 katman, gözlenen başlangıçta 11 hamle. Vezirlerde 214 düğüm, 1150 aday kontrolü, 2 çözüm. Bunlar çevrimdışı hesaplar.

## Başka bilgisayarda çalıştırma

Depoyu klonla ve kök dizine geç. Windows, Python 3.10+ ve gerçek oyun için Steam gerekir. Eski .venv klasörünü taşıma. Komutlar PowerShell içindir.

```powershell
git status -sb
git log -5 --oneline
py -3.11 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
$env:TRICKY_VLM = "0"
$env:TRICKY_NO_PERSIST = "1"
& $py -m unittest discover -s tests -t .
& $py main.py live --mock --policy experiments.demo:decide --apply --steps 3
& $py -m evaluation.apartment_replay docs/v0.1.3
& $py -m evaluation.historical
```

Yeni PowerShell oturumu açarak test ortam değişkenlerini temizleyebilirsin. API anahtarı yerel kalmalı. .env, data/, kişisel ekran görüntüleri ve ham API yanıtlarını Git'e koyma.

## Kodda yön bulma

1. main.py komut ayrıştırma ve evaluation.metrics.execute ile ölçüm kapsamını başlatır. run_spyder.py aynı komutu ayrı süreçte çağırır. Ctrl+C durdurma dosyasıyla döngüden çıkar.
2. bridge/runner.py görüntü, politika, önizleme, uygulama ve değişim döngüsüdür. bridge/demo.py ve agent/autopilot.py diğer çalıştırma yollarıdır. models/ algı ve karar kodunu, models/vlm_agent.py isteğe bağlı Gemini bağlantısını içerir.
3. solvers/search.py, chips.py ve queens.py sembolik çözücülerdir. Yeni sayaç için evaluation.metrics.emit kullan. Ölçüm yokken algoritma aynı sonucu vermeli. tests/test_metrics.py ile önizleme, uygulama ve arama ayrımını koru.
4. evaluation/metric_export.py Excel, CSV ve SVG üretir. data/metrics altında her çalıştırma ayrıdır. events.jsonl anlık, diğerleri kapanışta yazılır. Yeni oturum dizinini konsoldan al. Zorla sonlandırma dışa aktarımı yarıda bırakabilir.
5. evaluation/historical.py sabit geçmiş örneği yeniden hesaplar. docs/v0.1.3/performance paylaşılabilir kopyadır. Yeni deneyi ayrı kimlikle sakla. Sunum ve rapor elle güncellenir. İngilizce içerik, beş konuşmacı, Türkçe ve İngilizce notlar. Kök README teknik kullanım içindir.

## Bir sonraki deney

Önce frames/1306.jpg ile önceki ipucu karelerini karşılaştır. Görsel kanıtla açıklanabilen bir tuş takımı politikası ve yanlış sahnede işlem yapmadığını gösteren test ekle. Aynı bütçe ve başlangıçlarla tekrar ölç. Önizleme, simülasyon, destekli oynama ve otonom çalışmayı ayrı kaydet. Ekran değişimini başarı sayma. Bölüm yüzdesini seçim ekranından önce ve sonra doğrula. Birinci bölüm tamamlanmadan diğerine geçme. Yeni verilerde her müdahaleyi ve bulmaca başlangıç/bitişini işaretle.
