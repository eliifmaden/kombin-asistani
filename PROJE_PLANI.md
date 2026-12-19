# Kombin Asistanı — Proje Planı ve Mimari

Yapay zekâ destekli kişisel gardırop ve kombin öneri sistemi.
Önce Google Colab'da Python ile çalışır hâle getirilir, sonra web uygulamasına taşınır.

---

## 1. Genel mimari

```
 Fotoğraf ──► [Görüntü analizi]  CLIP (tür, desen, stil) + K-means (renk)
                     │
                     ▼
              [Gardırop DB]  SQLite (Colab)  →  PostgreSQL/Supabase (web)
                     │
 Hava (API) ─┐       ▼
 Takvim ─────┼─► [Bağlam]  ──► [Kombin motoru]  aday üret → puanla → çeşitlendir
 Amaç ───────┤                        ▲
 Geçmiş ─────┘                        │
                         [Tercih modeli]  geri bildirimlerden öğrenen ağırlıklar
                                      │
                                      ▼
                     [Arayüz]  Colab: ipywidgets/Gradio  →  Web: HTML/CSS/JS + FastAPI
```

Kod baştan **paket hâlinde** (`kombin/`) yazılıyor. Colab defteri bu modülleri
`%%writefile` ile oluşturup kullanıyor. Web aşamasında aynı modüller değişmeden
bir FastAPI sunucusunun arkasına konacak; yalnızca arayüz değişecek.

## 2. Kullanılacak API'ler ve servisler (ücretsiz öncelikli)

| İhtiyaç | Seçim | Neden | Ücret |
|---|---|---|---|
| Hava durumu | **Open-Meteo** Forecast API | API anahtarı gerektirmez, saatlik sıcaklık/hissedilen/yağış/kar/rüzgâr verir | Ticari olmayan kullanımda ücretsiz (günlük ~10.000 istek) |
| Şehir → koordinat | **Open-Meteo Geocoding API** | Aynı servis, Türkçe şehir adlarını bulur | Ücretsiz |
| Yedek hava servisi | OpenWeatherMap | Anahtar gerekir | Ücretsiz katman: 1.000 çağrı/gün |
| Takvim | **Google Calendar API v3** | Etkinlik başlığı, saat, konum | Ücretsiz (Google Cloud projesi gerekir) |
| Görüntü modeli | **Fashion-CLIP** (`patrickjohncyh/fashion-clip`), yedek `openai/clip-vit-base-patch32` | Moda ürünleri üzerinde eğitilmiş, sıfır-atış (zero-shot) sınıflandırma | Açık kaynak, Colab'da ücretsiz |
| Arka plan silme (isteğe bağlı) | `rembg` | Renk tespitini iyileştirir | Açık kaynak |
| Veri saklama (Colab) | SQLite + Google Drive | Kurulum yok, oturumlar arası kalıcı | Ücretsiz |
| Veri saklama (web) | Supabase (PostgreSQL + Storage + Auth) | Kullanıcı girişi ve fotoğraf depolama hazır | Ücretsiz katman |
| Web barındırma | Hugging Face Spaces / Render / Fly.io | Python arka ucu barındırma | Ücretsiz katmanlar |

## 3. Python kütüphaneleri

| Kütüphane | Görev | Colab'da hazır mı |
|---|---|---|
| `numpy` | Renk kümeleme, puan hesapları | Evet |
| `Pillow` | Fotoğraf açma, döndürme (EXIF), küçültme | Evet |
| `torch`, `transformers` | CLIP modelini çalıştırma | Evet |
| `sqlite3` | Veritabanı (standart kütüphane) | Evet |
| `requests` | Hava durumu API çağrıları | Evet |
| `ipywidgets` | Colab içinde form, buton, açılır liste | Evet |
| `google-api-python-client`, `google-auth-oauthlib` | Google Takvim | Evet / gerekirse `pip` |
| `scikit-learn` | Tercih modeli (lojistik regresyon) | Evet |
| `gradio` | Aşama 7'de Colab içinde tam arayüz | `pip install` |
| `fastapi`, `uvicorn` | Web aşamasında API sunucusu | Web aşamasında |

## 4. Yapay zekâ / makine öğrenmesi yöntemleri

1. **Kıyafet türü, desen, stil → CLIP sıfır-atış sınıflandırma.**
   Görüntü ve "a photo of blue jeans" gibi metinler aynı vektör uzayına gömülür;
   en benzer metin seçilir. Etiketli veri ve eğitim gerektirmez. Model emin değilse
   (düşük olasılık) kullanıcıya düzeltmesi için sorulur. Kullanıcının düzeltmeleri
   saklanır; ileride bu düzeltmelerle küçük bir "linear probe" eğitilebilir.
2. **Renk → K-means kümeleme (CIELAB uzayında).** Kenar piksellerinden arka plan
   tahmin edilip atılır, kalan pikseller kümelenir, her küme Türkçe renk paletindeki
   en yakın renge (ΔE mesafesi) eşlenir.
3. **Renk uyumu → renk teorisi kuralları.** Nötr renkler (siyah, beyaz, gri, lacivert,
   bej, kot mavisi…) her şeyle uyumlu; analog (yakın ton), tamamlayıcı (karşıt ton)
   renkler ödüllendirilir; 2'den fazla canlı renk ve birden fazla desenli parça cezalandırılır.
4. **Kombin motoru → kısıt tabanlı aday üretimi + çok kriterli puanlama.**
   Puan = hava uyumu (%26) + stil uyumu (%23) + stil kuralları (%17, bkz. bölüm 14) + renk uyumu (%16) + yenilik (%13) + kişisel tercih (%5 → %25).
   Sonuçlar MMR benzeri bir çeşitlendirmeyle seçilir (aynı parçalar tekrar tekrar gelmez).
5. **Kişisel tercih öğrenme → çevrimiçi lojistik regresyon + toplu lojistik regresyon + CLIP benzerliği** (Aşama 5, `feedback.py`).
   Kombin özelliklere ayrılır: parça, tür, renk, renk ikilisi, desen, "gömlek + kot" gibi birleşimler,
   kombinin kendisi. Her 👍/👎 bu ağırlıkları `w ← w + η·odak·(y − p)` ile günceller; kullanıcı neden
   seçtiyse yalnızca ilgili grup güçlü güncellenir ("renkleri sevmedim" → renk ikilileri; ayakkabı suçlanmaz).
   ≥30 geri bildirimde tüm geçmişle L2 düzenlemeli lojistik regresyon (Newton yöntemi, numpy — ek kütüphane
   gerekmez) eğitilip çevrimiçi modelle ortalanır. Fotoğraflı parçalarda beğenilen/beğenilmeyen parçaların CLIP
   vektörlerinden bölüm başına bir "zevk yönü" çıkarılır; hiç oy almamış yeni parçalar da benzerliğine göre puan alır.
   "İnce/kalın kaldı" kişisel sıcaklık ayarını (±1°C, en fazla ±4°C), "fazla resmi/gündelik" o stilin hedef
   resmiyetini (±0.3, en fazla ±1) kaydırır. Beğenilmeyen kombin tekrar önerilmez.
   **Tek tipe kilitlenmeyi önleme:** ε-greedy rastgelelik yerine (kullanıcıya her gün farklı, açıklanamayan
   sonuçlar göstermemek için) tercihin toplam puandaki payı sınırlıdır (geri bildirim arttıkça %5 → en fazla %25)
   ve etkisi kombinin stile uyumuyla orantılıdır; hava, stil, renk uyumu ve yenilik her zaman belirleyici kalır.
   Tek doğru kaynak `feedback` tablosudur: ağırlıklar her değişiklikte yeniden oynatılarak hesaplanır, bu yüzden
   bir geri bildirim silinince etkisi tamamen geri alınır.

## 5. Veri saklama

**Colab:** `MyDrive/KombinAsistani/` klasörü
- `kombin.db` — SQLite veritabanı (Drive'da kilitlenme sorunlarını önlemek için
  çalışırken `/content` altındaki kopyası kullanılır, her yazmadan sonra Drive'a yedeklenir)
- `images/` — kıyafet fotoğrafları (döndürülmüş, en fazla 1024 px)

**Tablolar** (hepsi baştan oluşturuluyor, aşamalar ilerledikçe dolduruluyor):

| Tablo | İçerik |
|---|---|
| `items` | Kıyafet: tür, bölüm (üst/alt/ayakkabı…), renkler, desen, stiller, mevsimler, sıcaklık seviyesi, resmiyet, fotoğraf yolu, CLIP gömmesi, `traits` (kesim, boy, kalıp, kumaş olasılıkları ve kullanıcının düzeltmeleri) |
| `outfits` | Benzersiz kombinler (parça kimliklerinin sıralı imzası) |
| `recommendations` | Hangi gün, hangi bağlamda (hava, etkinlik, amaç) ne önerildi, puanı ve açıklaması |
| `wear_history` | Giyilen kombinler ve tarihleri → tekrar önleme ve geçmiş ekranı |
| `feedback` | Beğeni/beğenmeme, neden (renk, tarz, hava…), hedef parçalar, stil, yorum |
| `favorites` | Favori kombinler |
| `preference_weights` | Öğrenilen tercih ağırlıkları (ör. `color:bordo = -0.4`, `style:spor = +0.8`) |
| `settings` | Şehir, koordinat, takvim bağlantı durumu, genel tercihler |

Silme işlemi varsayılan olarak **yumuşak silme**dir (`is_active = 0`): kıyafet
gardıroptan kalkar ama geçmiş kombinler bozulmaz. İstenirse kalıcı silme de vardır.

## 6. Google Takvim entegrasyonunun güvenli tasarımı

- **En az yetki:** yalnızca `https://www.googleapis.com/auth/calendar.events.readonly`
  kapsamı istenir. Sistem takvime yazamaz, silemez.
- **Açık izin:** bağlantı kullanıcı "Takvimi bağla" dediğinde başlar; Google'ın kendi
  onay ekranında izin verilir. Uygulama şifre görmez.
- **Kimlik bilgileri:** OAuth istemci dosyası (`client_secret.json`) ve erişim
  jetonu (token) **kodda veya defterde tutulmaz**. Colab'da *Secrets* (🔑) panelinde,
  web'de sunucu ortam değişkenlerinde saklanır. Token dosyası Drive'da kullanıcıya özel
  klasörde, yalnızca yenileme için tutulur.
- **Veri azaltma:** yalnızca ilgili günün etkinlikleri, yalnızca başlık / saat /
  konum alanları okunur; etkinlik içeriği kalıcı olarak saklanmaz, sadece çıkarılan
  "etkinlik türü" (iş, okul, davet, spor…) kaydedilir.
- **Bağlantıyı kesme:** arayüzde "Takvim bağlantısını kaldır" → token silinir ve
  Google tarafında da iptal (revoke) edilir.
- **Alternatif (kurulumsuz):** Google Takvim'in "iCal biçiminde gizli adres"i ile
  salt-okunur bağlantı. Daha kolay ama adres bir şifre gibi korunmalıdır.
- **Web aşaması:** OAuth "Authorization Code + PKCE" akışı, tokenlar sunucuda şifreli,
  HTTPS zorunlu, Google doğrulama (verification) süreci gerçek kullanıcılar için yapılır.

## 7. Aşamalar

| # | Aşama | İçerik | Durum |
|---|---|---|---|
| 1 | **Temel sistem** | Fotoğraf yükleme, CLIP ile sınıflandırma, renk tespiti, düzeltme formu, SQLite + Drive, gardırop görüntüleme/silme, temel kombin motoru (sıcaklık elle girilir), 4 stil, açıklamalar, "Giydim" kaydı, otomatik testler | ✅ Tamam |
| 2 | **Hava durumu** | Open-Meteo: şehir arama + kayıt, saatlik tahmin, dışarıda olunan saatlere göre tasarım sıcaklığı, yağmur/kar/rüzgâr/katman kuralları, önbellek, servis hatasında mevsim ortalaması | ✅ Tamam |
| 3 | **Geçmiş, favoriler, tekrar önleme** | Giyim geçmişi (stil + hava), kayıt silme, öneri dışı kombin kaydı, favoriler + not, "favorilerimden öner", ayarlanabilir tekrar önleme (bekleme süresi, katı mod, parça hassasiyeti), istatistikler, aksesuarlar, gerçek fotoğraflarla sınıflandırma iyileştirmesi | ✅ Tamam |
| 4 | **Günlük giyinme amacı** | Rahat / şık / spor / klasik / üşümek istemiyorum / renkli (birleştirilebilir); rahatlık ve renklilik puanı, stil daraltma, 4°C sıcaklık kaydırma, serbest metinden amaç çıkarma, günlük kayıt | ✅ Tamam |
| 5 | **Geri bildirimle öğrenme** | 👍/👎 + 12 neden, parça seçimi, nedene odaklı çevrimiçi lojistik regresyon, ≥30'da toplu lojistik regresyon, CLIP zevk yönü, kişisel sıcaklık/resmiyet ayarı, "Öğrendiklerim" ekranı, silince geri alma, geçmişten geri bildirim; kalın dış giyim sıcaklık sınırı ve stil tutarlılığı düzeltmeleri | ✅ Tamam |
| 6 | **Google Takvim** | 10 etkinlik türü (anahtar kelime + saat kuralı), gün planı (ana etkinlik 2 kombin, kıyafet değiştirilen diğerleri 1'er), türe göre resmiyet/rahatlık/sade renk, etkinlik saatlerine göre hava penceresi; kaynaklar: Google Takvim (OAuth + PKCE, salt-okunur), iCal gizli adresi, elle yazma; başlıklar kaydedilmez, bağlantıyı kaldırınca Google'da iptal | ✅ Tamam (gerçek takvimle deneme kullanıcıda) |
| 7 | **Tam Colab arayüzü** | Gradio ile sekmeli uygulama (Bugün, Gardırop, Geçmiş/Favoriler/İstatistik/Öğrendiklerim, Ayarlar); arayüzden bağımsız `KombinApp` servisi (Aşama 8'de FastAPI de kullanacak), çoklu fotoğraf yükleme sihirbazı, 15 güne kadar tarih seçimi, iş parçacığı kilidi, şifresiz herkese açık adres yok | ✅ Tamam (Colab'da deneme kullanıcıda) |
| 8 | **Web uygulaması** | FastAPI + çerçevesiz HTML/CSS/JS (telefona uygun), Supabase Auth ile e-posta girişi, kullanıcı başına özel klasör (Supabase Storage'a eşitlenir), iCal adresi ve Google Takvim web akışı, yapay zekâ tarayıcıda (ONNX, 96 MB), Render'da ücretsiz yayın | ✅ Yayında (kombin-asistani.onrender.com); arayüz yeniden tasarlandı (bölüm 13) |

## 8. Gerçek fotoğraflarla ölçülen doğruluk (Aşama 3)

Kullanıcının 48 ürün fotoğrafı (üst, alt, elbise, çanta, aksesuar, mayo) üzerinde:

| Ölçüm | İyileştirme öncesi | Sonrası |
|---|---|---|
| Tür (ilk tahmin) | 26/31 giysi; 17 aksesuar/tayt/mayo için tür yoktu | **48/48** |
| Ana renk | 33/48 | **39/48** (renklerden biri doğru: 45/48) |
| Desen | 44/48 | 44/48 (desenli 5 parçanın 5'i doğru) |

Yapılanlar: aksesuar, tayt, mayo, babet, trençkot, yelek, kot/deri ceket türleri; her tür için
alt tür tarifleri ve en iyi alt türe göre puanlama (max-pooling); alt türden kalınlık/resmiyet
ipucu; renkte gölgeleri dışlayan "aydınlık bölge" ortalaması, *pudra* ve *taş* renkleri.

⚠️ Tarifler bu fotoğraflara bakılarak ayarlandığı için 48/48 iyimser bir sayıdır; yeni
fotoğraflarda daha düşük olabilir. Kalan renk hataları: mankenli fotoğraflarda ten rengi
(bej/taba) ve ekoseli parçalarda baskın tonun gri çıkması. Arşivde ayakkabı ve dış giyim
fotoğrafı (index'te listelenen 52 parça) yoktu; bunlar henüz gerçek fotoğrafla ölçülmedi.

## 9. Yeni fotoğraf setiyle ölçüm ve öğrenme simülasyonu (Aşama 5)

Kullanıcının ikinci setindeki 50 ürün fotoğrafı (ayakkabı ve dış giyim dâhil; bu sette ayar
yapılmadı, yani ölçüm iyimser değil):

| Ölçüm | Sonuç | Kalan hatalar |
|---|---|---|
| Tür (ilk tahmin) | **45/50** | uzun kollu bluz → kazak/sweatshirt (3), kahverengi kazak → sweatshirt, puantiyeli bluz → elbise |
| Ana renk | **40/50** | koyu kahverengi → antrasit/siyah, lila → gri, kırmızı pötikare → gri, açık kot → açık gri |

Geri bildirim simülasyonu: gizli zevki olan sanal bir kullanıcı (etek, elbise, bot ve koyu
renkleri seviyor; eşofman, şort ve pembe/lila tonları sevmiyor; çabuk üşüyor) 15 gün boyunca
önerilere 58 geri bildirim verdi. Aynı değerlendirme günlerinde ortalama zevk uyumu
**+1.42 → +1.79**; sistem +2°C kişisel sıcaklık ayarını kendisi buldu. Spor stilde gardıropta
eşofman ve şort dışında alt parça olmadığından o kombinler değişmedi — öğrenme, gardıropta
olmayan bir parçayı üretemez; spor kombinin spor kalması ise bilinçli bir tasarım kararı.

Gerçek Colab denemesi (T4 GPU, numpy 2.4, torch 2.14, transformers 5.24): 95 testin tamamı geçti; 50 fotoğrafın
tür/renk tahminleri yereldekiyle birebir aynı çıktı; 👍/👎 geri bildirim, "Öğrendiklerim" ve oturum yeniden
başlatıldıktan sonra Drive'dan geri yükleme çalıştı. Bulunan arayüz eksikleri (dar ekranda kesilen amaç düğmeleri,
"Öğrendiklerim"in yeni geri bildirimle kendiliğinden yenilenmemesi) düzeltildi.

Bu testte bulunup düzeltilen önceki aşama hataları: 22°C'de "şort + şişme mont" ve
"elbise + kaban" önerilebiliyordu (kalınlık toplamı tutuyordu) → kalın dış giyime sıcaklık
sınırı; spor kombine topuklu bot gibi tek aykırı parça girebiliyordu → stil puanında en
uyumsuz parçanın payı; amaçla daraltılmış listede 2. ve 3. alternatif stil dışına
kayabiliyordu → alt sınır.

Takvim, Google Cloud ayarı gerektirdiği için hava/amaç/öğrenme aşamalarından sonraya
alındı; böylece her aşamada çalışan ve test edilebilen bir sistem elde ediliyor.

## 10. Takvim entegrasyonu (Aşama 6) — uygulanan tasarım

`kombin/events.py`. §6'daki güvenlik ilkeleri aynen uygulandı:

- **Kapsam:** yalnızca `calendar.events.readonly`; Google'dan yalnızca `summary, location, start, end, status,
  eventType` alanları istenir (açıklama, katılımcı, ek dosya istenmez). Odak zamanı, izin, çalışma yeri ve doğum
  günü kayıtları atlanır.
- **OAuth:** "Masaüstü uygulaması" istemcisi, PKCE, `state` denetimi; yönlendirme `http://localhost` adresine yapılır
  ve kullanıcı adres çubuğundaki adresi yapıştırır (Colab'da yerel sunucu açılamadığı için). İstemci kimliği ve sırrı
  Colab Secrets'ta; token Drive'da `secrets/` altında, izin 600, istemci sırrı olmadan. "Bağlantıyı kaldır" →
  `oauth2.googleapis.com/revoke` + dosya silme. Uygulama Google'da "Test" durumundayken bağlantı 7 günde bir yenilenmeli.
- **iCal:** adres yalnızca Secrets'ta; hata mesajlarında ve `repr`'de gösterilmez; tekrarlayan etkinlikler
  `recurring-ical-events` ile açılır; saat dilimleri konumun saat dilimine çevrilir.
- **Kayıt:** öneri kaydına yalnızca `{tür, başlangıç, bitiş, tüm gün, online}` girer; başlık/konum yalnızca ekranda.
- **Hata:** takvim okunamazsa öneri takvimsiz hazırlanır, kartta not gösterilir.

Tür çıkarımı: her tür için güçlü (2 puan) / zayıf (1 puan) anahtar kelimeler, Türkçe karaktersiz yazım desteği
("nişan" hariç — "Nisan" ayıyla karışmasın), eşitlikte öncelik; tek başına "yemek" 16:00 öncesi gündelik, sonrası akşam
yemeği. Kullanıcı amaç olarak stil seçtiyse takvim yerine o geçerli, kartta "Takviminizde … var" notu çıkar.

Doğrulama: 31 yeni test (toplam 126) ve defterin uçtan uca simülasyonu (elle etkinlik, gerçek
`google-auth-oauthlib` ile üretilen OAuth adresi, sahte Google/iCal yanıtlarıyla okuma, hata durumunda takvimsiz
devam, bağlantıyı kaldırma, oturum yeniden başlatıldıktan sonra kaynak seçiminin kalıcılığı). Gerçek bir Google
hesabıyla bağlantı, kullanıcının Google Cloud / Secrets adımlarını yapmasını gerektirir.

## 11. Tam arayüz (Aşama 7) — uygulanan tasarım

- **Katmanlar:** `kombin/app.py` → `KombinApp` tüm ekran mantığını taşır (düz Python değerleri döndürür: HTML,
  seçenek listeleri, "✅/⚠️" mesajları). `kombin/gradio_ui.py` yalnızca görünümdür (`build_ui(app)`, `launch(app)`).
  Aşama 8'de FastAPI uç noktaları aynı `KombinApp` metotlarını çağıracak.
- **Sekmeler:** 🌤️ Bugün (tarih: bugün…+15 gün, saat aralığı, otomatik/elle hava, amaç + serbest metin, takvim /
  elle etkinlik, stil seçimi, numaralı kombinler; seçilen kombine "Bunu giydim", favori, 👍/👎 + neden + parça + not) ·
  👚 Gardırop (çoklu fotoğraf → tek tek kontrol → kaydet, düzenle, kaldır, onaylı kalıcı silme, türe göre filtre) ·
  🗓️ Geçmiş (giyim geçmişi + kayda geri bildirim + öneri dışı kombin, favoriler + not, istatistikler, Öğrendiklerim) ·
  ⚙️ Ayarlar (konum, tekrar önleme, takvim kaynağı / Google bağla-kaldır / bugünü oku).
- **Eşzamanlılık:** Gradio olayları ayrı iş parçacıklarında çalışır → her genel metot `threading.RLock` ile korunur,
  kuyruk `default_concurrency_limit=1`; SQLite `check_same_thread=False`.
- **Gizlilik:** Colab Secrets yalnızca ana iş parçacığında (hücrede) okunur. Varsayılan `share=False` (yalnızca Colab
  içi); herkese açık `gradio.live` adresi yalnızca `KOMBIN_APP_PASSWORD` şifresiyle açılır. Google yönlendirme adresi
  şifre kutusunda alınır ve bağlandıktan sonra temizlenir.
- **Testler:** `tests/test_stage7.py` — 25 test (sahte hava/takvim, yapay zekâsız gardırop; Gradio yoksa arayüz
  testleri atlanır). Yerelde Gradio 6.33 ile uçtan uca denendi: öneri, geri bildirim, giydim → geçmiş,
  Öğrendiklerim, fotoğraf yükleme-kaydetme, ayarlar.

## 12. Web uygulaması (Aşama 8) — uygulanan tasarım

- **Katmanlar:** `kombin/web/server.py` (FastAPI) her uç noktada aynı `KombinApp` metodunu çağırır; ekran mantığı
  tek yerde kalır. Tarayıcı tarafı `kombin/web/static/` (çerçevesiz HTML/CSS/JS, alt menülü, telefona uygun).
  Sunucu web'e yalnızca JSON verir (`kombin/web/views.py`), ekranı tarayıcı çizer; CSS/JS adresine dosya özeti eklenir (güncellemede önbellek sorunu yok).
- **Veri:** Postgres'e taşımak yerine Colab'daki düzen korundu: **kullanıcı başına bir SQLite + fotoğraf klasörü**.
  Sunucu klasörü Supabase Storage'daki **özel** kovada (`kombin/<kullanıcı-id>/…`) saklar: ilk istekte indirir
  (`pull`), her değişiklikten sonra yanıtı bekletmeden yalnızca değişen dosyaları yükler (`push`, dosya boyutu +
  değişiklik zamanı özeti). Böylece ücretsiz barındırmanın diski silinse de veri kaybolmaz. Storage'a yalnızca sunucu
  (service anahtarı) erişir; tarayıcı hiçbir zaman Storage'a ya da veritabanına doğrudan bağlanmaz.
- **Giriş:** Supabase Auth (e-posta + şifre, e-posta onayı, şifre yenileme) tarayıcıda supabase-js ile. Sunucu her
  isteğin jetonunu `GET /auth/v1/user` ile doğrular (5 dk önbellek, jetonun yalnızca SHA-256 özeti tutulur);
  kullanıcı kimliği yalnızca bu yanıttan alınır, istekten gelen hiçbir değer klasör seçmez. Supabase ayarı yoksa
  **yerel kip**: tek kullanıcı, giriş yok (yalnızca 127.0.0.1).
- **Yapay zekâ modeli tarayıcıda:** Ücretsiz sunucular 512 MB bellek verir, torch'lu Fashion-CLIP sığmaz
  (Hugging Face Docker Space'leri 2026'da ücretli oldu). Bu yüzden model ikiye ayrıldı:
  `vision.LabelIndex` (127 alt türün metin vektörleri, `kombin/data/fashion_clip_labels.npz`, 246 KB; yalnızca
  numpy) sunucuda; modelin görüntü kısmı ONNX'e çevrilip 8 bit'e küçültüldü (yalnızca MatMul, kanal başına:
  352 → 96 MB) ve kullanıcının tarayıcısında Transformers.js ile çalışır (ilk seferde iner, sonra önbellekten).
  Tarayıcı fotoğrafın 512 boyutlu vektörünü fotoğrafla birlikte gönderir; sunucu doğrular (boyut, sonlu değer,
  birim uzunluk) ve tahmin eder. Vektör yoksa / bozuksa tür elle seçilir. 50 gerçek fotoğrafta (yeni set)
  asıl modele göre tür 49/50, desen 48/50 aynı, vektör benzerliği ort. 0.987; tüm katmanları küçültmek (89 MB)
  46/50'ye düşürüyordu. Tarayıcıda 3 gerçek fotoğrafla Python sonucuyla birebir aynı tahmin, ~0,5 sn/fotoğraf.
  Model, Hugging Face'te herkese açık bir *model* deposundan indirilir (`KOMBIN_MODEL_ID`).
- **Takvim:** iCal gizli adresi kullanıcının kendi özel veritabanında (`ical_url` ayarı) saklanır, hiçbir yanıtta
  geri gönderilmez. Google Takvim için "Web uygulaması" türünde OAuth istemcisi; dönüş adresi
  `{KOMBIN_PUBLIC_URL}/api/calendar/google/callback`, `state` → kullanıcı eşlemesi sunucuda, salt-okunur kapsam.
- **Sınırlar:** en fazla 20 fotoğraf / 15 MB, istek gövdeleri pydantic ile doğrulanır, beklenmeyen hatalarda iç
  ayrıntı gösterilmez, bellekte en çok 40 kullanıcı (en eskisi kapatılıp Storage'a yazılır), "Verilerimi sil"
  Storage dahil tüm dosyaları siler.
- **Yayın (tamamı ücretsiz, kart yok):** Render ücretsiz web servisi (`render.yaml`), kod GitHub'da, model
  Hugging Face model deposunda, veri Supabase'de. Gizli değerler Render panelinden verilir (`.env.example`).
  Adım adım: `YAYINLAMA.md`.
- **Testler:** `tests/test_stage8.py` (etiket dosyası, vektörden tahmin, tarayıcı vektörüyle yükleme, bozuk vektör, yerel kip uçtan uca, kullanıcı ayrımı, giriş zorunluluğu, gizli
  anahtarların tarayıcıya gitmemesi, sahte Supabase Storage ile push/pull/silme ve "başka sunucuda aç → veri aynı").
  Tarayıcıdaki model gerçek fotoğraflarla ayrıca denendi (yukarıda).
  Yerelde tarayıcıda denendi: öneri, 👎 + neden + parça, giydim, fotoğraf yükle-analiz-kaydet, düzenle-kalıcı sil,
  Geçmiş/Favoriler/İstatistik/Öğrendiklerim, konum arama-kaydetme, takvim durumu.

## 13. Web arayüzünün yeniden tasarımı

- **Dil:** kullanıcının referans videosundan: açık gri zemin, siyah mürekkep, ürünün arkasında dev soluk kelime, ince
  büyük harf başlıklar, çizgili hap düğmeler, yuvarlak ok düğmeleri, koyu alt zemin. Yazı tipi Urbanist (OFL),
  ikonlar Phosphor "light" (MIT, `static/icons.svg`). **Web arayüzünde emoji yok**; Colab'ın metinlerindeki emojileri
  `views.plain()` ayıklar ve testler bunu denetler.
- **Adım adım akış:** Bugün → ne zaman → nasıl → plan → tek tek kombin. Ayrıntılar alttan açılan pencerelerde.
- **Az ve öz açıklama:** kartta en çok 2 kısa satır (`views.short_reasons`); gerisi "Neden?" penceresinde, en çok 7 satır.
- **Hareket:** ortadaki parça büyük, yandakiler küçük ve bulanık; geçişler `cubic-bezier(.65,0,.35,1)`.
  "Hareketi azalt" ayarı açık cihazlarda hareket kapanır.
- **Zemin silme:** düz zeminli fotoğrafın arka planı tarayıcıda silinir (tuval üzerinde taşma doldurma, sonuç önbellekte);
  asıl fotoğraf değişmez. Silinemeyen fotoğraf kapsül çerçevede gösterilir.
- **Hava:** ortak sunucu IP'si Open-Meteo sınırına takıldığı için (429) tahmini tarayıcı getirir, sunucu denetleyip
  önbelleğe koyar. Yedek sıra: sunucunun kendi isteği → 24 saate kadar eski tahmin → mevsim ortalaması. Hata
  iletilerinde adres ve koordinat bulunmaz.

## 14. Stil bilgisi (moda kuralları veri seti)

- **Veri:** `kombin/data/fashion/` altında JSON. 11 kategoride 262 parça kuralı (her biri en az 20), 80 renk çifti ve 4 metal,
  33 hava kuralı, 15 prensip (doğru ve yanlış örnekli), 16 ayakkabı, 19 alt kesimi, 18 stil, 57 sık yapılan hata.
  Her kuralda puan (1–5), neden, mevsim, stil, istisna, alternatif; estetik / işlevsel / mevsimsel uygunluk ayrı ayrı;
  kalıcı mı trend mi bilgisi bulunur. Python'da: `from kombin.fashion import knowledge`.
- **Kaynak:** kurallar stil bilgisinden derlenmiş uzman kurallarıdır; ölçülmüş bir veri kümesinden öğrenilmemiştir.
- **Denetim:** `python -m kombin.fashion` zorunlu alanları, tekrarları, benzer cümleleri ve dosyalar arası çelişkileri arar.
- **Parça ayrıntısı (`garments.py`):** kesim, boy, kalıp ve kumaş, kayıtlı Fashion-CLIP vektöründen ve fotoğraftaki siluetten
  olasılık olarak tahmin edilir. Emin olunmayan ayrıntının etkisi küçüktür; kullanıcı "Düzenle" ekranından düzeltebilir.
- **Motor (`fashion.py`):** her parça çiftine uyan kurallar bulunur, ayrıntılı kural genel kuraldan ağır basar; hava etkisi, moda
  stili ve hata cezası eklenir. Hiçbir kural yasak değildir. Hız için diğer ölçütlerde öne çıkan 400 adaya uygulanır.
- **Öğrenme:** geri bildirim artık kesimi de öğrenir (`cut:` özelliği).
- **Testler:** `tests/test_fashion.py`.

## 15. Hızlı açılış

- Ücretsiz sunucu uykudan uyanınca kullanıcının verisini depodan yeniden alır. Eskiden bütün fotoğraflar sırayla inmeden site
  açılmıyordu (canlıda 50 parçayla 37 sn). Artık önce veritabanı iner; fotoğraflar ekranda istendikçe ve arka planda gelir
  (`web/storage.py`: `pull`, `fetch`, `fetch_rest`). Depo isteği başına 0,7 sn gecikmeyle yerel ölçüm: 38,1 → 2,2 sn.
- İnmemiş fotoğraf "silinmiş" sayılmaz; "kalıcı sil" inmemiş fotoğrafı da depodan siler; hesap silinince indirme iptal edilir.
- Açılış 0,6 saniyeyi geçerse "Gardırobunuz hazırlanıyor" yazısı görünür; açılamazsa "Yeniden dene" düğmesi çıkar.
- Render yeni yüklemeyi kendiliğinden almazsa: Render paneli → Manual Deploy → Deploy latest commit.
