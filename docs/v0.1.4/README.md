# Tricky Doors v0.1.4 • Örnek veriler

Klasörü tüm içeriğiyle indirip [dashboard.html](dashboard.html) dosyasını tarayıcıda açın. Python, oyun veya API anahtarı gerekmez. Oturum seçimi sağ üsttedir.

| Örnek | Kapsam | İnceleme |
|---|---|---|
| [01-live](01-live/dashboard.html) | İlk bölümde 532,745 saniye, 46 tıklama, 54 API isteği | API, Hatalar, Isı haritası |
| [02-fireplace](02-fireplace/dashboard.html) | Şömineye yaklaşan dört tıklama ve 12 görsel | Hamleler, Hatalar |

İlk oturum v0.1.3 ölçümlerinden v0.1.4 paneliyle yeniden üretildi. Bu kayıtta ekran görüntüsü yoktur. İkinci örnekte tıklama işaretleri arşivdeki koordinatlardan oluşturuldu. Dördüncü hamleden sonra sahne değiştiği için kayıt kesildi. İki kayıt da bölümün tamamlandığını göstermez. Kayıt anında ölçülmeyen arama, bulmaca ve başarı verileri bilinmiyor.

[Arşiv özeti](archive_summary.csv) 118 JSONL kaydını kapsar. İki örnek bu sayıya dahildir. Arşiv süresi ilk ve son gözlem arasındadır. Ana paneldeki 01-live süresi komutun tamamını kapsar. Ham API yanıtları, anahtarlar, bilgisayara özgü yollar ve orijinal oturum kimlikleri paylaşılmaz.

[Excel](all_sessions.xlsx) iki örneği karşılaştırır. Her oturumun alt klasöründe CSV dosyaları, kendi Excel dosyası ve ısı haritası vardır. Kendi çalıştırmalarınız data/metrics altında tutulur.
