# Tricky Doors v0.1.3 · Speaker notes

## 1. Tricky Doors

**Speaker 1**

**EN** Ask the audience where they would click first. We will separate two problems, finding a puzzle in a room and choosing a move once its rules are known.

**TR** Önce dinleyicilere nereye tıklayacaklarını sorun. Odada bulmacayı bulma ve kuralları bilinen bir bulmacada hamle seçme sorunlarını ayrı ele alacağız.

Locked Apartment, frame 28

[Frame 0028](frames/0028.jpg)

## 2. What counts as success?

**Speaker 1**

**EN** Read the three values before showing any results. A trophy on an existing profile tells us nothing about who solved that episode.

**TR** Sonuçlara geçmeden önce üç değeri okuyun. Kayıtta bulunan kupa o bölümü kimin çözdüğünü göstermiyor.

Episode selection, frame 1

[Frame 0001](start.jpg)

## 3. What the agent can observe

**Speaker 1**

**EN** The game gives us pixels. We can send a click, then inspect the next image. Room navigation in this session used an AI assistant to interpret those images.

**TR** Oyundan piksel alıyoruz. Tıklama gönderip sonraki görüntüyü inceliyoruz. Bu oturumda oda içinde yön bulurken görüntüleri yapay zekâ asistanı yorumladı.

Frames 5 and 28

[Frame 0005](frames/0005.jpg)

[Frame 0028](frames/0028.jpg)

## 4. The light switch has a prerequisite

**Speaker 1**

**EN** A useful object can be outside the current close-up. Returning to the room makes new actions available without changing the panel itself.

**TR** Gerekli nesne yakın planın dışında kalabiliyor. Odaya dönmek paneli değiştirmeden yeni eylemler denememizi sağlıyor.

Frames 7 and 14

[Frame 0007](frames/0007.jpg)

[Frame 0014](frames/0014.jpg)

## 5. How do we verify a pickup?

**Speaker 1**

**EN** A click alone is weak evidence. Here we can compare the panel, the reward label and the inventory count before accepting the change.

**TR** Tıklama tek başına zayıf bir kanıt. Burada paneli, ödülün adını ve envanter sayacını karşılaştırabiliyoruz.

Frames 20 and 21

[Frame 0020](frames/0020.jpg)

[Frame 0021](frames/0021.jpg)

## 6. A second decision under the rug

**Speaker 1**

**EN** The label corrected an initial visual guess. The next action was to inspect the same region again before returning to the room.

**TR** Nesnenin adı ilk görsel tahmini düzeltti. Sonraki adım odaya dönmeden aynı bölgeye tekrar bakmaktı.

Frames 100 and 101

[Frame 0100](frames/0100.jpg)

[Frame 0101](frames/0101.jpg)

## 7. Two targets share one close-up

**Speaker 1**

**EN** A scene can contain several independent targets. Marking the entire chair as explored would discard the clue about the other cushion.

**TR** Bir sahnede birden fazla bağımsız hedef olabilir. Koltuğu tümüyle keşfedildi sayarsak diğer yastıkla ilgili ipucunu kaybederiz.

Frames 205 and 272

[Frame 0205](frames/0205.jpg)

[Frame 0272](frames/0272.jpg)

## 8. Why a visible key is hard to retrieve

**Speaker 1**

**EN** Point out both the key and the slot in the lid. Object detection identifies a target but offers no guarantee that a direct click will work.

**TR** Anahtarı ve kapaktaki açıklığı gösterin. Nesne tespiti hedefi veriyor ancak doğrudan tıklamanın işe yarayacağını garanti etmiyor.

Frame 178

[Frame 0178](frames/0178.jpg)

## 9. A failed test at the fireplace

**Speaker 2**

**EN** The fireplace and match seem related. The response rules out this specific action in the current state. We retain the coal pile as an unresolved target.

**TR** Şömine ve kibrit ilişkili görünüyor. Yanıt bu durumda bu eylemi eliyor. Kömür yığınını çözülmemiş hedef olarak tutuyoruz.

Frames 139 and 142

[Frame 0139](frames/0139.jpg)

[Frame 0142](frames/0142.jpg)

## 10. The loose chair leg

**Speaker 2**

**EN** The scan used a grid inside selected regions and watched for a change in the scene or inventory. It did not infer the function of the object.

**TR** Tarama seçilen bölgelerde bir ızgara kullandı ve sahne veya envanter değişimini izledi. Nesnenin ne işe yaradığını kendiliğinden çıkarmadı.

Frames 308 and 500

[Frame 0308](frames/0308.jpg)

[Frame 0500](frames/0500.jpg)

## 11. The coals hide two objects

**Speaker 2**

**EN** Compare this with the unsuccessful match. We now have two separate tasks that can be pursued in either order.

**TR** Bunu başarısız kibrit denemesiyle karşılaştırın. Artık iki ayrı nesneyle ilerleyebileceğimiz iki farklı hedef var.

Frames 507, 511 and 515

[Frame 0507](frames/0507.jpg)

[Frame 0515](frames/0515.jpg)

## 12. How a chessboard becomes a state

**Speaker 2**

**EN** The perspective transform is calibrated for this view. The two fixed queens are at a4 and g7. The remaining positions are read from the image.

**TR** Perspektif dönüşümü bu görünüm için ayarlandı. İki sabit vezir a4 ve g7 konumunda. Diğer konumlar görüntüden okunuyor.

models/apartment.py and frames 529, 531

[Frame 0529](frames/0529.jpg)

[Frame 0531](frames/0531.jpg)

## 13. Which queen should move first?

**Speaker 2**

**EN** A fixed column has one candidate. For the others, compare row differences with column differences. Equal differences mean the two queens share a diagonal.

**TR** Sabit sütunda tek aday var. Diğerleri için satır farkıyla sütun farkını karşılaştırın. Eşit fark aynı çaprazı gösteriyor.

solvers/queens.py and frame 532

[Frame 0532](frames/0532.jpg)

## 14. Four moves open the drawer

**Speaker 2**

**EN** The moves were g2 to f2, b6 to b8, c8 to c1 and e7 to e6. All nineteen published decision frames across both puzzles are available for replay.

**TR** Hamleler g2’den f2’ye, b6’dan b8’e, c8’den c1’e ve e7’den e6’ya oldu. İki bulmacanın toplam on dokuz karar karesi yeniden çalıştırılabiliyor.

clicks.csv and frames 535, 540

[Frame 0535](frames/0535.jpg)

[Frame 0540](frames/0540.jpg)

## 15. Backtracking rejected 937 of 1,150 candidates

**Speaker 2**

**EN** We reran the solver offline on the initial board. Each candidate check tests one allowed row against earlier queens. The rejection rate was 81.5%. This is one search, not the sum of eight calls.

**TR** İlk tahtayı çevrimdışı yeniden çözdük. Her kontrolde izin verilen bir satırı önceki vezirlerle karşılaştırdık. Adayların yüzde 81,5’i elendi. Sayılar tek aramaya ait.

Frame 531 and performance/queens.csv

[Frame 0531](frames/0531.jpg)

## 16. The window gives access to the board

**Speaker 2**

**EN** Follow the rim clockwise. We encode the start as .OGBPY. A move is possible only along a rail connected to the hole.

**TR** Çevreyi saat yönünde izleyin. Başlangıcı .OGBPY olarak kodluyoruz. Yalnızca boşluğa bağlı bir ray boyunca hareket edilebilir.

Frames 569 and 589

[Frame 0569](frames/0569.jpg)

[Frame 0589](frames/0589.jpg)

## 17. Why the third click failed

**Speaker 3**

**EN** The original proposal assumed a different graph. We use the brightness of a strip between the lower slots to select the graph. This is a calibration for these two layouts.

**TR** İlk öneri başka bir graf varsaydı. Alt yuvalar arasındaki şeridin parlaklığıyla grafı seçiyoruz. Bu ölçüm iki yerleşime göre ayarlı.

models/apartment.py and frames 591, 595

[Frame 0591](frames/0591.jpg)

[Frame 0595](frames/0595.jpg)

## 18. What does a greedy move optimize?

**Speaker 3**

**EN** We applied each policy to the same symbolic board. A local improvement can block the detour needed to place a different chip.

**TR** Her yöntemi aynı sembolik tahta üzerinde çalıştırdık. Yerel bir iyileşme başka bir taşı yerleştirmek için gerekli dolaylı yolu engelleyebilir.

crossed.csv, .OGBPY

[Frame 0596](frames/0596.jpg)

## 19. What does memory add?

**Speaker 3**

**EN** Visited states are retained for one trial. When every successor is familiar the rule allows repetition. It does not estimate distance to the goal.

**TR** Ziyaret edilen durumlar tek deneme boyunca tutuluyor. Tüm seçenekler tanıdıksa tekrara izin veriliyor. Hedefe mesafeyi hesaplamıyor.

evaluation/compare_chips.py and crossed.csv

[Frame 0597](frames/0597.jpg)

## 20. Why search from the goal?

**Speaker 3**

**EN** Each move costs one. The first visit therefore gives the shortest distance. At runtime the solver chooses a neighbor with distance one less.

**TR** Her hamlenin maliyeti bir. Bu yüzden ilk ziyaret en kısa mesafeyi veriyor. Çalışma anında çözücü mesafesi bir eksik komşuyu seçiyor.

solvers/chips.py and tests/test_crossed.py

[Frame 0604](frames/0604.jpg)

## 21. The widest BFS layer contains 54 boards

**Speaker 3**

**EN** Depth zero is the target. The widest layer is depth nine. A complete reverse search gives distances that the solver can reuse on later clicks.

**TR** Sıfırıncı katman hedef. En geniş katman dokuzuncu katman. Tersten aramanın bulduğu mesafeleri sonraki tıklamalarda yeniden kullanabiliyoruz.

Crossed layout, performance/layers.csv

## 22. BFS solved all 360 reachable starts

**Speaker 3**

**EN** These are symbolic trials including the target itself. The fixed random seed makes the result reproducible. Do not extrapolate these rates to a whole episode.

**TR** Bunlar hedefin kendisini de içeren sembolik denemeler. Sabit rastgelelik tohumu sonucu tekrarlanabilir kılıyor. Oranları tüm bölüme genellemeyin.

crossed.csv, 1440 trials

## 23. Memory reduced repeated visits

**Speaker 3**

**EN** On the observed starting board memory finished in 29 moves and BFS in 11. A shorter route saved 18 moves, or 62.1% relative to memory.

**TR** Oyundaki başlangıçta hafızalı yöntem 29, BFS 11 hamle kullandı. Aradaki 18 hamle, hafızalı yönteme göre yüzde 62,1 tasarruf sağladı.

Crossed layout, performance/benchmark.csv and crossed.csv

## 24. What did the game accept?

**Speaker 4**

**EN** We counted actual swaps separately from attempted clicks. After inspecting the failed action we changed the graph and resumed from the current state.

**TR** Gerçek yer değiştirmeleri tıklama girişimlerinden ayrı saydık. Başarısız hamleyi inceleyip grafı değiştirdik ve mevcut durumdan devam ettik.

Frames 603 to 605 and clicks.csv

[Frame 0603](frames/0603.jpg)

[Frame 0605](frames/0605.jpg)

## 25. Two policies on the same eleven images

**Speaker 4**

**EN** We reset the explorer before each image and accepted proposals within 22 pixels of a slot on a 640 by 360 view. These frames come from one path, so they are correlated.

**TR** Her kareden önce keşif modelini sıfırladık. 640 çarpı 360 görünümde yuvaya 22 piksel uzaklığa kadar olan önerileri kabul ettik. Kareler tek bir yoldan geldiği için ilişkili.

evaluation/apartment_replay.py and replay.csv

[Frame 0589](frames/0589.jpg)

## 26. A magnet solves the reach problem

**Speaker 4**

**EN** Recall the message about the small opening. This is a multi-step dependency spanning the chair, the chess box, the window and the aquarium.

**TR** Küçük açıklıkla ilgili mesajı hatırlatın. Bu zincir sandalye, satranç kutusu, pencere ve akvaryumu birbirine bağlıyor.

Frames 620, 623 and 628

[Frame 0620](frames/0620.jpg)

[Frame 0628](frames/0628.jpg)

## 27. Why the agent returns to the living room

**Speaker 4**

**EN** The earlier pillow clue becomes actionable only after visiting the kitchen. A room-by-room search that never goes back would miss this dependency.

**TR** Yastık ipucu ancak mutfağa gidildikten sonra kullanılabiliyor. Eski odalara dönmeyen bir arama bu bağımlılığı kaçırırdı.

Frames 652 and 665

[Frame 0652](frames/0652.jpg)

[Frame 0665](frames/0665.jpg)

## 28. A sliding lock needs a different action

**Speaker 4**

**EN** An AI assistant selected these drags from visual feedback. The apartment policy abstained on this screen. We report the two roles separately.

**TR** Sürüklemeleri görsel geri bildirimle yapay zekâ asistanı seçti. Daire politikası bu ekranda eylem önermedi. İki rolü ayrı raporluyoruz.

Frames 680 and 735

[Frame 0680](frames/0680.jpg)

[Frame 0735](frames/0735.jpg)

## 29. Removing the last bar opens the door

**Speaker 4**

**EN** The scene transition is stronger evidence than a changed pin position. We also captured the electrical panel behind the door.

**TR** Sahnenin değişmesi tek bir sürgünün konumundan daha güçlü bir kanıt. Kapı arkasındaki elektrik panosunu da kaydettik.

Frames 749 and 751

[Frame 0749](frames/0749.jpg)

[Frame 0751](frames/0751.jpg)

## 30. A possible clue in the kitchen

**Speaker 4**

**EN** Ask which observation would confirm the hypothesis. The four dials must respond and the game must acknowledge a valid combination.

**TR** Varsayımı hangi gözlemin doğrulayacağını sorun. Dört düğme tepki vermeli ve oyun geçerli birleşimi kabul etmeli.

Frames 802 and 811

[Frame 0802](frames/0802.jpg)

[Frame 0811](frames/0811.jpg)

## 31. Two steps restore access to the next room

**Speaker 4**

**EN** The first attempt with gloves alone returned a message asking for a new fuse. That message narrowed the search to a specific item.

**TR** Lavabo altındaki eldiven tek başına kullanıldığında oyun yeni bir sigorta istedi. Bu yanıt aramayı belirli bir nesneye yöneltti.

Frames 890, 905, 931 and 950

[Frame 0890](frames/0890.jpg)

[Frame 0931](frames/0931.jpg)

## 32. A new room creates new constraints

**Speaker 5**

**EN** The assistant can inspect the near side of the room. The game rejects attempts to inspect some distant objects. Location affects what is currently possible.

**TR** Asistan odanın yakın tarafını inceleyebiliyor. Oyun bazı uzak nesnelerle etkileşimi engelliyor. Konum hangi eylemin mümkün olduğunu etkiliyor.

Frames 952, 959 and 1010

[Frame 0952](frames/0952.jpg)

[Frame 1010](frames/1010.jpg)

## 33. Why a tap is sometimes insufficient

**Speaker 5**

**EN** The same coordinates can yield different results depending on the gesture. Compare the markers with the cup handles and notice the difference in the lower right control during the animation.

**TR** Aynı konum farklı hareketlerle farklı sonuçlar verebiliyor. İşaretleri fincanlarla karşılaştırın ve animasyon sırasında sağ alttaki düğmenin farkına dikkat edin.

Frames 1106, 1113 and 1118

[Frame 1106](frames/1106.jpg)

[Frame 1113](frames/1113.jpg)

## 34. An animation can mimic a state change

**Speaker 5**

**EN** Sampling too early changes the input to the next decision. An observer should wait for a repeatable reading before inferring the transition rule.

**TR** Çok erken örnekleme sonraki kararın girdisini değiştiriyor. Geçiş kuralını çıkarmadan önce kararlı bir ölçüm beklemek gerekiyor.

Frames 1130 and 1131

[Frame 1130](frames/1130.jpg)

[Frame 1131](frames/1131.jpg)

## 35. How much work did the session take?

**Speaker 5**

**EN** We started timing at the episode selector and stopped at the last microwave frame. The log contains 1,307 frames, including an initial capture. The rate was 15.25 inputs per minute. The episode remained open.

**TR** Bölüm seçiminde süreyi başlatıp son mikrodalga karesinde durdurduk. İlk görüntüyle birlikte 1.307 kare var. Dakikada 15,25 etkileşim gerçekleşti. Bölüm tamamlanmadı.

Assisted session, frames 1 to 1306. See performance/summary.csv.

[Frame 1306](frames/1306.jpg)

## 36. The sliding lock required 48 drags

**Speaker 5**

**EN** The time intervals cover frames 531 to 539, 589 to 604 and 680 to 749. Timings include the interface and intervention. They cannot rank algorithm speed.

**TR** Süreler 531 ile 539, 589 ile 604 ve 680 ile 749 numaralı kareler arasını kapsıyor. Arayüz ve müdahale süresi de dahil. Bu değerlerle algoritma hızlarını sıralayamayız.

Assisted session, performance/puzzles.csv

## 37. What the results establish

**Speaker 5**

**EN** These are two instances of successful specialist control. A success rate for an autonomous system would require independent runs from fresh profiles with a fixed budget.

**TR** İki uzman yöntemin ödüle ulaştığını görüyoruz. Otonom başarı oranı için sabit bütçeyle temiz profillerden bağımsız denemeler gerekir.

Frames 540 and 605

[Frame 0540](frames/0540.jpg)

[Frame 0605](frames/0605.jpg)

## 38. Episode progress on the game profile

**Speaker 5**

**EN** Return to the initial selector and compare only the changes. There is no evidence of a new completion in the other episodes.

**TR** Başlangıç ekranıyla karşılaştırıp yalnızca değişiklikleri okuyun. Diğer bölümler için bu oturumda yeni bir tamamlanma kanıtı yok.

Episode selection, final capture

[Frame 1307](progress.png)
