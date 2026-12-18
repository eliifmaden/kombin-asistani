# Kombin Asistanı

Yapay zekâ destekli kişisel gardırop ve kombin öneri sistemi.

## Hızlı başlangıç (Google Colab)

1. [colab.research.google.com](https://colab.research.google.com) → **Dosya → Not defteri yükle** →
   `notebooks/KombinAsistani.ipynb` (her zaman en güncel aşama; şu an **Aşama 7: Tam arayüz**)
2. **Adım 0, 1, 2, 5 ve 16**'yı çalıştırın: tüm sistem tek bir sekmeli uygulamada açılır
   (🌤️ Bugün · 👚 Gardırop · 🗓️ Geçmiş · ⚙️ Ayarlar). Adım 6–15 aynı işlevlerin tek tek hücreleridir.
3. Sondaki **test listesi**ni uygulayın.

## Web sitesi (Aşama 8)

Bilgisayarda, hesap gerektirmeden (tek kullanıcı, veriler `kombin_web_data/` klasöründe):

```
pip install -r requirements-web.txt
python -m kombin.web          # → http://127.0.0.1:8000
```

Yapay zekâ (kıyafet türü tahmini) kullanıcının tarayıcısında çalışır; yerelde denemek için modeli üretip
sunucudan verin: `python tools/export_web_model.py`, sonra `$env:KOMBIN_MODEL_DIR="dist/web_model"` ile başlatın.

Herkesin kendi hesabıyla kullanabileceği şekilde, ücretsiz yayına almak (Supabase + Hugging Face model deposu +
GitHub + Render): **[YAYINLAMA.md](YAYINLAMA.md)**.

## Klasör yapısı

```
kombin/              Python paketi (Colab'da ve ileride web sunucusunda aynen kullanılır)
  config.py          veri klasörü (Drive)
  taxonomy.py        kıyafet türleri, stiller, mevsimler
  colors.py          renk tespiti + renk uyumu
  db.py              SQLite şeması
  wardrobe.py        gardırop işlemleri
  vision.py          Fashion-CLIP ile sınıflandırma (LabelIndex: modelsiz, vektörden tahmin)
  data/              önceden hesaplanmış etiket vektörleri (web sunucusu için)
  recommender.py     kombin motoru
  weather.py         hava durumu (Open-Meteo)
  history.py         geçmiş, favoriler, istatistikler
  intents.py         günlük giyinme amacı (rahat, şık, renkli…)
  feedback.py        geri bildirimle öğrenme (👍/👎 + neden, lojistik regresyon, CLIP benzerliği)
  events.py          takvim: etkinlik türü çıkarımı, gün planı, Google Takvim (OAuth, salt-okunur), iCal, elle giriş
  ui_html.py         HTML kartlar
  demo.py            deneme gardırobu
  app.py             uygulama servisi (KombinApp): arayüzden bağımsız ekran mantığı
  gradio_ui.py       Gradio ile sekmeli tam arayüz
  web/server.py      FastAPI sunucusu: giriş, kullanıcı başına veri, API
  web/storage.py     kullanıcı klasörünü Supabase Storage'a eşitler
  web/static/        tarayıcı tarafı (HTML/CSS/JS)
tests/               otomatik testler (aşama başına bir dosya)
render.yaml          Render'da ücretsiz yayın tarifi (Dockerfile: başka Docker sunucuları için)
requirements-web.txt, .env.example   web sitesi paketleri ve ayar örneği
tools/export_web_model.py   tarayıcı modelini (ONNX) ve etiket vektörlerini üretir
tools/make_upload.py        GitHub'a yüklenecek dosyaları dist/github'da toplar
tools/build_notebook.py   paketten Colab defterini üretir
notebooks/           Colab defterleri (aşama aşama)
PROJE_PLANI.md       mimari, API'ler, yöntemler, aşamalar
```

## Yerelde test

```
pip install numpy pillow
pip install requests icalendar recurring-ical-events google-auth-oauthlib gradio
python -m unittest discover -s tests -t . -v
# gerçek hava durumu API'si de dahil:  $env:KOMBIN_LIVE_TESTS="1"  (PowerShell)
```

Kodu değiştirdikten sonra defteri yeniden üretmek için: `python tools/build_notebook.py`
