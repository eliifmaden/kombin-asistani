"""kombin/ paketinden Colab defterini üretir.

    python tools/build_notebook.py

Kod modülleri defterde %%writefile hücreleri olarak yer alır; böylece defter tek
başına çalışır ve Colab'da kod üzerinde değişiklik yapmak kolaydır.
"""
import ast
import base64
import io
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = "/content/kombin_app"

MODULE_DOCS = {
    "__init__.py": "Paket tanımı.",
    "config.py": "**Ayarlar** — verilerin nerede tutulacağı (Drive varsa `MyDrive/KombinAsistani`).",
    "taxonomy.py": "**Kıyafet sözlüğü** — türler, bölümler (üst/alt/elbise/dış giyim/ayakkabı/**aksesuar**/diğer), "
                   "her türün varsayılan *kalınlık* (0-5) ve *resmiyet* (0-5) değeri, desenler, stiller, mevsimler. "
                   "🆕 Her tür birkaç **alt türle** tarif edilir (ör. elbise → triko, kruvaze, saten askılı…); alt tür "
                   "kalınlık/resmiyet ipucu da taşır. Kendi türünüzü eklemek isterseniz `CATEGORIES` listesine bir satır eklemeniz yeterli.",
    "colors.py": "**Renk analizi** — arka planı ayıklama, CIELAB uzayında K-means ile baskın renkler, "
                 "Türkçe renk paleti ve renk teorisine dayalı uyum puanı (nötr, analog, tamamlayıcı…). "
                 "🆕 Gölgeler hesaba katılmaz (beyaz elbise artık \"açık gri\" çıkmaz); *pudra* ve *taş* renkleri eklendi.",
    "db.py": "**Veritabanı** — SQLite şeması (sonraki aşamaların tabloları dâhil). Drive'daki dosya "
             "kilitlenmesin diye `/content` altında çalışma kopyası kullanılır ve her yazmadan sonra Drive'a yedeklenir. "
             "🆕 Eski veritabanına yeni sütunlar otomatik eklenir, veri kaybolmaz.",
    "wardrobe.py": "**Gardırop** — fotoğrafı analiz et, kaydet, listele, güncelle, sil (varsayılan yumuşak silme).",
    "vision.py": "**Yapay zekâ ile görüntü analizi** — Fashion-CLIP ile sıfır-atış sınıflandırma: tür, alt tür, desen, stil. "
                 "Model emin değilse (olasılık < %35) form sizi uyarır.",
    "recommender.py": "**Kombin motoru** — aday üretimi → çok kriterli puan (hava, stil, renk, yenilik, kişisel tercih) → "
                      "çeşitlendirme → Türkçe açıklama. Aksesuarlar, favoriler, tekrar önleme (`RepeatPrefs`). "
                      "🆕 Kişisel tercih artık öğrenilen modelden gelir; beğenilmeyen kombin tekrar önerilmez; "
                      "ılık havada kalın mont/kaban önerilmez; stile uymayan tek parça (ör. spor kombinde topuklu bot) "
                      "daha çok cezalandırılır.",
    "feedback.py": "**🆕 Geri bildirimle öğrenme (Aşama 5)** — 👍/👎 + neden, çevrimiçi lojistik regresyon "
                   "(nedene göre odaklı güncelleme), ≥30 geri bildirimde toplu lojistik regresyon, CLIP görüntü "
                   "benzerliğiyle yeni parçalara genelleme, kişisel sıcaklık ve resmiyet ayarı. Bir geri bildirim "
                   "silinince etkisi tamamen geri alınır.",
    "weather.py": "**Hava durumu (Aşama 2)** — Open-Meteo: şehir arama, saatlik tahmin, dışarıda olacağınız "
                  "saatlere göre *tasarım sıcaklığı*, yağmur/kar/rüzgâr tespiti, 1 saatlik önbellek. "
                  "Servis yanıt vermezse sistem çökmez, mevsim ortalamasına geçer.",
    "events.py": "**🆕 Takvim (Aşama 6)** — etkinlik türü çıkarımı (iş, iş görüşmesi, davet, akşam yemeği, okul, gezi, "
                 "spor, taziye…), günün planı (hangi stil, kaç alternatif, hava için hangi saatler), elle yazılan "
                 "etkinlikler, Google Takvim (OAuth, yalnızca okuma izni) ve iCal gizli adresi. Etkinlik başlıkları "
                 "kaydedilmez; öneri kaydına yalnızca tür ve saat girer.",
    "intents.py": "**Günlük giyinme amacı (Aşama 4)** — amaçlar ve etkileri, parça rahatlık tablosu, "
                  "renklilik puanı, serbest metinden amaç çıkarma (`parse_intents`), günlük seçimin kaydı.",
    "history.py": "**🆕 Geçmiş ve favoriler (Aşama 3)** — giyim geçmişi (tarih, stil, hava), yanlış kaydı silme, "
                  "favori kombinler ve notları, en çok giyilenler, tekrar oranı, uzun süredir giyilmeyen parçalar.",
    "ui_html.py": "**Görsel kartlar** — gardırop, kombin (aksesuarlarla), hava, geçmiş, favoriler, istatistik ve "
                  "🆕 \"Öğrendiklerim\" kartları.",
    "demo.py": "**Deneme gardırobu** — fotoğraf yüklemeden sistemi denemek için çizim kıyafetler (🆕 aksesuarlar dâhil).",
}
MODULE_ORDER = ["__init__.py", "config.py", "taxonomy.py", "garments.py", "fashion.py", "colors.py", "db.py", "wardrobe.py",
                "vision.py", "intents.py", "feedback.py", "events.py", "recommender.py", "weather.py", "history.py",
                "ui_html.py", "demo.py", "app.py", "gradio_ui.py"]
MODULE_DOCS["app.py"] = ("**🆕 Uygulama servisi (Aşama 7)** — arayüzden bağımsız ekran mantığı (`KombinApp`): bugün, "
                         "gardırop, geçmiş, favoriler, öğrendiklerim, ayarlar. Aşama 8'de web uygulaması da bunu kullanacak.")
MODULE_DOCS["gradio_ui.py"] = ("**🆕 Tam arayüz (Aşama 7)** — Gradio ile sekmeli uygulama: 🌤️ Bugün · 👚 Gardırop · "
                               "🗓️ Geçmiş · ⚙️ Ayarlar. Herkese açık adres yalnızca şifreyle açılır.")
MODULE_DOCS["garments.py"] = ("**🆕 Kesim, boy, kalıp, kumaş** — Fashion-CLIP vektöründen parçanın ayrıntılarını olasılık olarak tahmin eder "
                              "(geniş paça, midi, saten, diz altı çizme…); elle düzeltilebilir.")
MODULE_DOCS["fashion.py"] = ("**🆕 Stil bilgisi** — `data/fashion/` klasöründeki JSON kurallarını okur, denetler ve kombine uygular: paça-ayakkabı, "
                             "hacim, kumaş, desen, renk, hava ve sık yapılan hatalar. Kurallar yasak değil, sıralama ölçütüdür.")
TEST_FILES = ["test_stage1.py", "test_stage2.py", "test_stage3.py", "test_stage4.py", "test_stage5.py",
              "test_stage6.py", "test_stage7.py", "test_fashion.py"]
NOTEBOOK_NAME = "KombinAsistani.ipynb"

cells: list[tuple[str, str]] = []


def md(text: str):
    cells.append(("markdown", text.strip("\n")))


def code(text: str):
    cells.append(("code", text.strip("\n")))


# ============================================================================ içerik
md(r"""
# 👗 Kombin Asistanı — Aşama 7: Tam arayüz

Yapay zekâ destekli kişisel gardırop ve kombin öneri sistemi. Bu defter her zaman **en güncel aşamayı** içerir;
gardırobunuz Drive'da kaldığı için yeni sürüme geçince hiçbir şey kaybolmaz.

> **Hızlı başlangıç:** Adım 0, 1, 2, 5 ve **16**'yı çalıştırın — tüm sistem tek bir uygulamada açılır.

**🆕 Aşama 7'de eklenenler**
- 🖥️ **Tek uygulama** (Adım 16): 🌤️ Bugün · 👚 Gardırop · 🗓️ Geçmiş (favoriler, istatistikler, öğrendiklerim) · ⚙️ Ayarlar
- 📸 Birden fazla fotoğrafı birlikte yükleyip sırayla kontrol etme ve kaydetme
- 📅 15 güne kadar ileri bir tarih için kombin; "Bunu giydim" o tarihe kaydedilir
- 👍👎 nedenleri, parça seçimi ve not aynı panelde; giydiğiniz kayıtlara da geri bildirim
- 📱 İsteğe bağlı: telefondan açmak için **şifreli** geçici adres (şifre Colab Secrets'ta)
- Ekran mantığı arayüzden ayrı (`kombin/app.py`); Aşama 8'deki web sitesi de aynı kodu kullanacak

**Aşama 6'da eklenenler**
- 🗓️ Günün etkinliklerine göre kombin: toplantı → klasik, düğün/davet → şık, akşam yemeği → şık ama biraz rahat,
  iş görüşmesi → daha resmî, gezi → rahat, cenaze → sade renkler, spor → ayrı spor kombini + "yanınıza alın" notu
- Birden fazla etkinlik varsa ana etkinlik için 2, kıyafet değiştireceğiniz diğerleri için 1'er kombin
- Akşam etkinliği varsa hava durumu o saatlere kadar hesaplanır (akşam serinliği)
- Üç seçenek: **Google Takvim** (yalnızca okuma izni, Adım 15), **iCal gizli adresi** (kurulumsuz) ya da
  etkinlikleri **elle yazmak** ("09:30 toplantı, 20:00 düğün") — takvim bağlamak şart değil
- 🔒 Etkinlik başlıkları kaydedilmez (yalnızca tür ve saat); kimlik bilgileri kodda değil Colab Secrets'ta;
  bağlantıyı tek tıkla kaldırma (Google tarafında da iptal edilir)

**Aşama 5'te eklenenler**
- 👍 / 👎 her kombinin altında; isterseniz **nedenini** seçin: renkler, bir parça, tarz, rahatlık,
  fazla resmi/gündelik, ince/kalın kaldı
- Sistem her geri bildirimden öğrenir ve size **ne öğrendiğini söyler** ("Lacivert + bordo birleşimi daha az önerilecek")
- Sık "ince kaldı" derseniz kombinler sizin için daha kalın hazırlanır; "fazla resmi" derseniz o stil biraz gevşer
- Beğenmediğiniz kombin tekrar gelmez; beğendikleriniz ve benzerleri öne çıkar — yeni eklediğiniz parçalar da
  beğendiklerinize **görsel benzerliğine** göre puan alır
- 🧠 **Öğrendiklerim** ekranı: sevdikleriniz / sevmedikleriniz, ayarlar; bir geri bildirimi silince etkisi de geri alınır
- Giydiğiniz bir kombine geçmiş ekranından da geri bildirim verebilirsiniz
- 🛠️ Düzeltme: ılık havada şişme mont / kaban artık önerilmiyor; spor kombine topuklu bot gibi stile aykırı tek parça girmiyor

**Aşama 4'te eklenenler**
- 🗓️ **"Bugün nasıl giyinmek istiyorsunuz?"**: 😌 Rahat · ✨ Şık · 👔 Klasik · 🏃 Spor · 🧣 Üşümek istemiyorum · 🌈 Renkli
  (birden fazla seçilebilir, ör. *Şık + Rahat*)
- 🧠 Cümleyle yazın: "Ofiste toplantım var ama rahat olsun, üşümek istemiyorum" → amaçlar otomatik seçilir
- Puanlamaya **rahatlık** ve **renklilik** bileşenleri; "üşümek istemiyorum" kombini 4°C daha soğuk havaya göre hazırlar
- Seçim o gün için hatırlanır; geçmişte hangi amaçla giyindiğiniz görünür

**Aşama 3'te eklenenler**
- 🗓️ **Giyim geçmişi**: hangi gün, hangi stil ve havada ne giydiniz; yanlış kaydı silme; öneri dışı
  "kendi kombinimi giydim" kaydı
- ⭐ **Favoriler**: önerilen kombini favorilere ekleme, not verme; favoriler puanda öne çıkar ve
  **"Favorilerimden öner"** ile bugünün havasına uyan favoriler listelenir
- 🔁 **Tekrar önleme ayarları**: aynı kombin kaç gün sonra tekrar önerilebilir, katı mod, parça hassasiyeti
- 📊 **İstatistikler**: en çok giyilenler, tekrar oranı, uzun süredir giyilmeyen ("unutulan") parçalar
- 👜 **Aksesuarlar**: çanta, bere, atkı, eldiven, güneş gözlüğü, şapka, takı, fular, kemer — havaya ve stile göre eklenir
- 🎯 Gerçek fotoğraflarla iyileştirilen yapay zekâ: tayt, aksesuar ve mayo türleri, alt türler
  (triko elbise kalın, saten askılı elbise ince ve resmî…), gölgeye dayanıklı renk tespiti

**Aşama 2'den gelenler**
- 📍 Şehir arama ve konumu kaydetme
- 🌦️ Open-Meteo'dan **gerçek hava durumu**: hissedilen sıcaklık, yağış olasılığı, kar, rüzgâr (API anahtarı gerekmez)
- ⏰ "Dışarıda olacağım saatler"e göre kombin (sabah serin/öğlen sıcak günlerde katmanlı giyim önerisi)
- ☂️ Şemsiye, su geçirmez parça, karda bot, sıcakta bot yok gibi kurallar
- 🛟 Servis yanıt vermezse mevsim ortalamasıyla çalışmaya devam

**Aşama 1'den gelenler**
- 📸 Kıyafet fotoğrafı yükleme → yapay zekâ (Fashion-CLIP) ile **tür, desen, stil** tahmini
- 🎨 Fotoğraftan **baskın renk** tespiti (Türkçe renk adlarıyla)
- ✏️ Tahminleri düzeltme formu, gardırop galerisi, düzenleme ve silme
- 💾 Veriler **Google Drive**'da kalıcı (SQLite + fotoğraflar)
- 🧠 Kombin motoru: sıcaklık, stil, renk uyumu ve tekrar önlemeyi birlikte puanlar
- 🔀 **4 farklı stil** (Günlük, Spor, Klasik, Şık) ve her kombin için **gerekçe**
- ✅ "Bunu giydim" kaydı → aynı kombin hemen tekrar önerilmez
- 🧪 Otomatik testler

**Nasıl kullanılır?** Hücreleri yukarıdan aşağıya sırayla çalıştırın (▶). GPU şart değil ama
fotoğraf analizini hızlandırır: *Çalışma zamanı → Çalışma zamanı türünü değiştir → T4 GPU*.

> Sonraki aşama: 8) Web uygulaması (FastAPI + HTML/CSS/JS + Supabase)
""")

md(r"""
## Adım 0 — Kurulum
Colab'da `numpy`, `Pillow`, `torch`, `transformers`, `ipywidgets` ve Google kimlik doğrulama paketleri hazır gelir.
iPhone fotoğrafları (HEIC) ve iCal takvim adresi için küçük paketler kuruyoruz.
""")
code(r"""
!pip -q install pillow-heif icalendar recurring-ical-events gradio

import importlib
for mod in ["numpy", "PIL", "torch", "transformers", "ipywidgets"]:
    m = importlib.import_module(mod)
    print(f"{mod:13s} {getattr(m, '__version__', '?')}")
import torch
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "yok (CPU kullanılacak)")
""")

md(r"""
## Adım 1 — Google Drive'ı bağla
Gardırobunuz `MyDrive/KombinAsistani/` klasöründe saklanır; Colab oturumu kapansa da kaybolmaz.
Açılan pencerede Google hesabınıza erişim izni verin.
""")
code(r"""
from google.colab import drive
drive.mount('/content/drive')
""")

md(r"""
## Adım 2 — Kod modüllerini oluştur
Sistem, ileride web uygulamasına taşınabilmesi için **ayrı Python modülleri** hâlinde yazıldı.
Aşağıdaki her hücre bir dosya oluşturur (`%%writefile`). Hücreleri çalıştırmanız yeterli;
kodu okumak ve değiştirmek serbest.
""")
code(f"!mkdir -p {APP}/kombin {APP}/tests")

# Stil bilgisi (JSON) sıkıştırılmış tek hücre olarak gömülür
_buf = io.BytesIO()
with zipfile.ZipFile(_buf, "w", zipfile.ZIP_DEFLATED) as _z:
    for _p in sorted((ROOT / "kombin" / "data" / "fashion").rglob("*.json")):
        _info = zipfile.ZipInfo(_p.relative_to(ROOT / "kombin").as_posix(), (2026, 1, 1, 0, 0, 0))
        _info.compress_type = zipfile.ZIP_DEFLATED
        _z.writestr(_info, _p.read_bytes())
md("### `kombin/data/fashion/`\n**🆕 Stil bilgisi verisi** — kurallar, renk çiftleri, hava kuralları, rehberler ve sık yapılan hatalar (sıkıştırılmış JSON).")
code("import base64, io, zipfile\n" + f'zipfile.ZipFile(io.BytesIO(base64.b64decode("{base64.b64encode(_buf.getvalue()).decode()}"))).extractall("{APP}/kombin")\nprint("Stil bilgisi yüklendi.")')

for name in MODULE_ORDER:
    src = (ROOT / "kombin" / name).read_text(encoding="utf-8")
    md(f"### `kombin/{name}`\n{MODULE_DOCS[name]}")
    code(f"%%writefile {APP}/kombin/{name}\n{src}")

md("### Testler\n`test_stage1.py`: renk tespiti, veritabanı, kurallar, tekrar önleme · "
   "`test_stage2.py`: hava durumu ayrıştırma, önbellek, yağmur/kar/katman kuralları, servis hatası, canlı API · "
   "`test_stage3.py`: tekrar ayarları, favoriler, geçmiş, istatistikler, aksesuarlar, eski veritabanı geçişi, alt türler · "
   "`test_stage4.py`: giyinme amaçları, rahatlık/renklilik puanı, serbest metin, günlük kayıt · "
   "`test_stage5.py`: geri bildirim kaydı, nedene göre öğrenme, sıcaklık/resmiyet ayarı, silme ile geri alma, "
   "lojistik regresyon, CLIP benzerliği, stil koruması · "
   "`test_stage6.py`: etkinlik türü çıkarımı, elle yazılan etkinlikler, gün planı, takvime göre kombin, "
   "gizlilik (başlık kaydedilmez), Google/iCal okuma (sahte yanıtlarla), OAuth akışı ve bağlantıyı kaldırma · "
   "`test_stage7.py`: uygulama servisi (öneri, giydim, favori, geri bildirim, fotoğraf yükleme, düzenleme, "
   "geçmiş, ayarlar, takvim) ve Gradio arayüzünün kurulması.")
code(f"%%writefile {APP}/tests/__init__.py\n# testler paketi")
for name in TEST_FILES:
    code(f"%%writefile {APP}/tests/{name}\n" + (ROOT / "tests" / name).read_text(encoding="utf-8"))

md(r"""
## Adım 3 — Otomatik testleri çalıştır 🧪
Tümünün `ok` olması gerekir (canlı Open-Meteo testi de dâhil). Hata görürseniz çıktıyı bana iletin.
""")
code("import os\nos.environ['KOMBIN_LIVE_TESTS'] = '1'   # gerçek hava durumu API'sini de test et\n"
     f"!cd {APP} && python -m unittest " + " ".join(f"tests.{n[:-3]}" for n in TEST_FILES) + " -v")

md(r"""
## Adım 4 — Deneme gardırobu ile hızlı deneme
Kendi fotoğraflarınızı yüklemeden önce, çizimlerden oluşan sahte bir gardıropla motoru deneyin.
Bu veriler **geçici** bir klasöre yazılır, gerçek gardırobunuza karışmaz.
""")
code(rf"""
import sys, importlib, datetime as dt
sys.path.insert(0, "{APP}")
for m in [m for m in list(sys.modules) if m == "kombin" or m.startswith("kombin.")]:
    del sys.modules[m]          # hücreler yeniden çalıştırılınca güncel kodu yükle

from IPython.display import display, HTML
from kombin.config import Config
from kombin.db import Database
from kombin.wardrobe import Wardrobe
from kombin.recommender import Recommender, Context
from kombin.demo import create_demo_wardrobe
from kombin.ui_html import render_wardrobe, render_outfits
import shutil, pathlib

demo_dir = pathlib.Path("/content/kombin_demo")
shutil.rmtree(demo_dir, ignore_errors=True)
demo_cfg = Config(demo_dir).ensure()
demo_db = Database(demo_cfg.db_path)
demo_wardrobe = Wardrobe(demo_db, demo_cfg)
demo_rec = Recommender(demo_db, demo_wardrobe)
create_demo_wardrobe(demo_wardrobe)
print("Deneme gardırobu:", demo_wardrobe.summary())
display(HTML(render_wardrobe(demo_wardrobe.list_items()[:8], demo_wardrobe)))
""")
code(r"""
# Sıcaklığı değiştirip tekrar çalıştırın: ör. -2, 8, 18, 30. Yağmur için rain=True
ctx = Context(date=dt.date.today(), temperature=8, rain=False)
display(HTML(render_outfits(demo_rec.recommend(ctx), demo_wardrobe)))
""")

md(r"""
## Adım 5 — Gerçek sistemi başlat 🚀
Veritabanını Drive'da açar ve yapay zekâ modelini yükler (ilk seferde ~600 MB indirilir, 1-2 dk sürebilir).
**Colab'ı her yeniden açtığınızda** Adım 0-2'yi ve bu hücreyi çalıştırmanız yeterli; gardırobunuz Drive'dan geri gelir.
""")
code(rf"""
import sys, datetime as dt
sys.path.insert(0, "{APP}")
from IPython.display import display, HTML
from kombin.config import default_config
from kombin.db import open_database
from kombin.vision import ClothingTagger
from kombin.wardrobe import Wardrobe, load_image
from kombin.recommender import Recommender, Context, RepeatPrefs
from kombin.weather import WeatherClient, build_context, load_location, save_location
from kombin.history import History
from kombin.ui_html import (render_wardrobe, render_outfits, render_history, render_weather,
                            render_favorites, render_stats, render_learned, render_feedback_log, render_events)
from kombin import events as E

config = default_config()
db = open_database(config)
tagger = ClothingTagger()
wardrobe = Wardrobe(db, config, tagger)
rec = Recommender(db, wardrobe)
learner = rec.learner            # Aşama 5: geri bildirimle öğrenme
weather = WeatherClient(db)
hist = History(db, wardrobe)

# Aşama 6: takvim. Kimlik bilgileri koddan değil Colab Secrets (🔑) panelinden okunur (Adım 15).
cal_auth = E.GoogleCalendarAuth(config.data_dir / "secrets" / "google_calendar_token.json",
                                E.secret("GOOGLE_CLIENT_ID"), E.secret("GOOGLE_CLIENT_SECRET"))
try:
    _ical = E.ICalSource(E.secret("KOMBIN_ICAL_URL")) if E.secret("KOMBIN_ICAL_URL") else None
except E.CalendarError as _e:
    _ical = None; print("⚠️ KOMBIN_ICAL_URL:", _e)
cal = E.CalendarService(db, google=E.GoogleCalendarSource(cal_auth), ical=_ical)

print("Veri klasörü :", config.data_dir, "(Drive)" if config.on_drive else "(⚠️ Drive bağlı değil — veriler kalıcı değil!)")
print("Model        :", tagger.model_name, "/", tagger.device)
print("Gardırop     :", wardrobe.summary() or "boş")
loc = load_location(db)
print("Konum        :", loc.label if loc else "ayarlanmadı → Adım 6")
print("Tekrar ayarı :", rec.repeat_prefs.describe_tr())
print("Favoriler    :", len(hist.favorites()), "kombin")
_ls = learner.summary()
print("Öğrenilen    :", f"{{_ls['n']}} geri bildirim · {{_ls['mode']}}")
_src = {{"google": "Google Takvim", "ical": "iCal gizli adresi"}}.get(cal.source_name)
print("Takvim       :", _src or "bağlı değil (isteğe bağlı → Adım 15; etkinlikleri Adım 9'da elle de yazabilirsiniz)")
""")

md(r"""
## Adım 6 — Konumunuzu ayarlayın 📍
Şehrinizi yazıp **Ara**'ya basın, listeden doğru yeri seçip **Kaydet**'e basın. Konum veritabanına kaydedilir;
bir kez ayarlamanız yeterli. (İlçe adı da yazabilirsiniz: "Kadıköy", "Çankaya" gibi.)

*Gizlilik:* Open-Meteo'ya yalnızca şehir adı ve koordinat gönderilir; kişisel bilgi gönderilmez.
""")
code(r"""
import ipywidgets as W

sty = {"description_width": "70px"}
city_in = W.Text(placeholder="ör. İstanbul", description="Şehir", style=sty)
search_btn = W.Button(description="🔎 Ara")
choices = W.Dropdown(options=[], description="Sonuç", layout=W.Layout(width="420px"), style=sty)
save_loc_btn = W.Button(description="💾 Kaydet", button_style="success", disabled=True)
loc_msg = W.HTML(f"Kayıtlı konum: <b>{load_location(db).label if load_location(db) else 'yok'}</b>")
_found = []

def on_search(_):
    try:
        _found[:] = weather.search_city(city_in.value)
    except Exception as e:
        loc_msg.value = f"⚠️ {e}"; return
    choices.options = [(f"{l.label}  ({l.latitude:.2f}, {l.longitude:.2f})", i) for i, l in enumerate(_found)]
    save_loc_btn.disabled = not _found
    loc_msg.value = f"{len(_found)} sonuç bulundu" if _found else "Sonuç yok, farklı yazmayı deneyin."

def on_save_loc(_):
    loc = _found[choices.value]
    save_location(db, loc)
    loc_msg.value = f"✅ Kaydedildi: <b>{loc.label}</b>"

search_btn.on_click(on_search); save_loc_btn.on_click(on_save_loc)
display(W.VBox([W.HBox([city_in, search_btn]), choices, save_loc_btn, loc_msg]))
""")

md(r"""
## Adım 7 — Kıyafet ekle 📸

**İyi sonuç için fotoğraf ipuçları**
- Her fotoğrafta **tek parça** olsun; kıyafeti düz bir zemine (yatak, duvar, kapı) serin ya da asın.
- Parçanın tamamı kadrajda olsun, gün ışığında çekin (renk doğruluğu için).
- Zemin ile kıyafet benzer renkteyse renk tespiti zorlaşır → formda düzeltebilirsiniz.

Hücreyi çalıştırın → **Dosya seç** ile bir veya birden fazla fotoğraf seçin → tahminleri kontrol edin →
gerekirse düzeltin → **💾 Gardıroba kaydet**.
""")
code(r"""
import io
import ipywidgets as W
from google.colab import files
from kombin.taxonomy import category_choices, PATTERNS, STYLES, CATEGORIES
from kombin.colors import COLOR_NAMES

def thumb_bytes(data, size=170):
    img = load_image(data); img.thumbnail((size, size))
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=85); return buf.getvalue()

uploaded = files.upload()
forms = []
for fname, data in uploaded.items():
    try:
        a = wardrobe.analyze(data)
    except Exception as e:
        print(f"❌ {fname} açılamadı: {e}"); continue
    top3 = " · ".join(f"{CATEGORIES[k].tr} %{p*100:.0f}" for k, p in a["category_top3"])
    warn = ("<b style='color:#c62828'>⚠️ Model emin değil, türü kontrol edin.</b><br>"
            if a.get("category_uncertain") else "")
    colors = ", ".join(f"{c['name']} %{c['ratio']*100:.0f}" for c in a["colors"])
    lay = W.Layout(width="330px"); sty = {"description_width": "70px"}
    dflt = wardrobe.defaults_for(a["category"], a)
    f = dict(
        data=data, analysis=a,
        keep=W.Checkbox(value=True, description="Kaydet", indent=False),
        name=W.Text(placeholder="boş bırakılırsa otomatik", description="Ad", layout=lay, style=sty),
        category=W.Dropdown(options=category_choices(), value=a["category"], description="Tür", layout=lay, style=sty),
        color=W.Dropdown(options=COLOR_NAMES, value=a["primary_color"], description="Ana renk", layout=lay, style=sty),
        pattern=W.Dropdown(options=[(v[0], k) for k, v in PATTERNS.items()], value=a["pattern"], description="Desen", layout=lay, style=sty),
        styles=W.SelectMultiple(options=[(v[0], k) for k, v in STYLES.items()], value=tuple(a["styles"]),
                                description="Stil", rows=4, layout=lay, style=sty),
        warmth=W.IntSlider(value=dflt["warmth"], min=0, max=5, description="Kalınlık", style=sty),
        formality=W.IntSlider(value=dflt["formality"], min=0, max=5, description="Resmiyet", style=sty),
    )
    def on_cat(ch, f=f):   # tür değişince kalınlık/resmiyet o türün varsayılanına döner
        d = wardrobe.defaults_for(ch["new"], f["analysis"])
        f["warmth"].value, f["formality"].value = d["warmth"], d["formality"]
    f["category"].observe(on_cat, names="value")
    sub = f" (alt tür: <i>{a['subtype']}</i>)" if a.get("subtype") else ""
    info = W.HTML(f"<div style='font-size:12px;line-height:1.5'><b>{fname}</b><br>{warn}"
                  f"Model tahmini: {top3}{sub}<br>Tespit edilen renkler: {colors}<br>"
                  f"<i>Kalınlık: 0 çok ince … 5 çok kalın · Resmiyet: 0 spor … 5 çok resmî · "
                  f"Stil için Ctrl/Cmd ile çoklu seçim.</i></div>")
    form = W.VBox([info, f["keep"], f["name"], f["category"], f["color"], f["pattern"], f["styles"],
                   f["warmth"], f["formality"]])
    display(W.HBox([W.Image(value=thumb_bytes(data), format="jpeg", width=170), form],
                   layout=W.Layout(border="1px solid #ddd", padding="8px", margin="4px 0")))
    forms.append(f)

save_btn = W.Button(description="💾 Gardıroba kaydet", button_style="success", layout=W.Layout(width="220px"))
out = W.Output()

def on_save(_):
    save_btn.disabled = True
    with out:
        for f in forms:
            if not f["keep"].value:
                continue
            item = wardrobe.add_item(
                f["data"], f["category"].value, name=f["name"].value.strip() or None,
                primary_color=f["color"].value, pattern=f["pattern"].value,
                styles=list(f["styles"].value), warmth=f["warmth"].value,
                formality=f["formality"].value, analysis=f["analysis"])
            print(f"✅ #{item.id} {item.name} eklendi")
        print("Gardırop:", wardrobe.summary())

save_btn.on_click(on_save)
if forms:
    display(save_btn, out)
""")

md(r"""
## Adım 8 — Gardırobu görüntüle, düzenle, sil 👚
**Silme** varsayılan olarak parçayı gardıroptan kaldırır ama geçmiş kombin kayıtlarını bozmaz.
**Kalıcı silme** fotoğrafı da siler ve geri alınamaz.
""")
code(r"""
display(HTML(render_wardrobe(wardrobe.list_items(), wardrobe)))
""")
code(r"""
import ipywidgets as W
from kombin.taxonomy import category_choices
from kombin.colors import COLOR_NAMES

def item_options():
    return [(f"#{it.id} · {it.name}", it.id) for it in wardrobe.list_items()]

lay = W.Layout(width="360px"); sty = {"description_width": "90px"}
pick = W.Dropdown(options=item_options(), description="Parça", layout=lay, style=sty)
e_name = W.Text(description="Ad", layout=lay, style=sty)
e_cat = W.Dropdown(options=category_choices(), description="Tür", layout=lay, style=sty)
e_color = W.Dropdown(options=COLOR_NAMES, description="Ana renk", layout=lay, style=sty)
e_warm = W.IntSlider(min=0, max=5, description="Kalınlık", style=sty)
e_form = W.IntSlider(min=0, max=5, description="Resmiyet", style=sty)
b_save = W.Button(description="Güncelle", button_style="primary")
b_del = W.Button(description="Gardıroptan kaldır", button_style="warning")
confirm = W.Checkbox(value=False, description="Kalıcı silmeyi onaylıyorum (geri alınamaz)", indent=False)
b_hard = W.Button(description="Kalıcı sil", button_style="danger")
msg = W.Output()

def load_item(_=None):
    it = wardrobe.get(pick.value) if pick.value else None
    if it:
        e_name.value, e_cat.value, e_color.value = it.name, it.category, it.primary_color
        e_warm.value, e_form.value = it.warmth, it.formality

def refresh():
    pick.options = item_options(); load_item()

def on_update(_):
    it = wardrobe.get(pick.value)
    fields = dict(name=e_name.value, warmth=e_warm.value, formality=e_form.value)
    if e_cat.value != it.category: fields["category"] = e_cat.value
    if e_color.value != it.primary_color: fields["primary_color"] = e_color.value
    it = wardrobe.update_item(it.id, **fields)
    with msg: print(f"✏️ #{it.id} güncellendi: {it.name}, {it.category_tr}, {it.primary_color}")
    refresh()

def on_delete(_):
    it_id = pick.value; wardrobe.delete_item(it_id)
    with msg: print(f"🗑️ #{it_id} gardıroptan kaldırıldı (geçmiş korunuyor)")
    refresh()

def on_hard(_):
    if not confirm.value:
        with msg: print("Önce onay kutusunu işaretleyin."); return
    it_id = pick.value; wardrobe.delete_item(it_id, hard=True); confirm.value = False
    with msg: print(f"❌ #{it_id} kalıcı olarak silindi")
    refresh()

pick.observe(load_item, names="value")
b_save.on_click(on_update); b_del.on_click(on_delete); b_hard.on_click(on_hard)
load_item()
display(W.VBox([pick, e_name, e_cat, e_color, e_warm, e_form,
                W.HBox([b_save, b_del]), W.HBox([confirm, b_hard]), msg]))
""")

md(r"""
## Adım 9 — Bugünün havası ve kombin önerisi 🌦️👔
Tarihi (bugün veya 15 güne kadar ileri) ve **dışarıda olacağınız saatleri** seçin. Hava durumu kayıtlı konumunuz
için otomatik alınır; kombin, bu saatlerdeki hissedilen sıcaklığa göre (soğuk uca ağırlıklı) hazırlanır.
İsterseniz "otomatik" kutusunu kaldırıp değerleri elle de girebilirsiniz.
Beğendiğiniz kombini giydiğinizde **✅ Bunu giydim** deyin — sistem aynı kombini ve aynı parçaları
bir süre öne çıkarmaz (süreyi Adım 10'da ayarlayabilirsiniz).

**⭐ Favorilere ekle** ile kombini saklayın; **⭐ Favorilerimden öner** düğmesi favorileriniz arasından
bugünün havasına uyanları getirir. Aksesuarlar (çanta, bere, güneş gözlüğü…) kartın altında gösterilir.

🆕 **Bugün nasıl giyinmek istiyorsunuz?** Bir veya birkaç amaç seçin (ya da cümleyle yazıp **🧠 Anla**'ya basın):

| Amaç | Etkisi |
|---|---|
| 😌 Rahat | eşofman, tayt, sneaker, hırka öne çıkar; topuklu ve blazer geri düşer |
| ✨ Şık · 👔 Klasik · 🏃 Spor | yalnızca o stilde, 3 alternatif |
| 🧣 Üşümek istemiyorum | hava 4°C daha soğukmuş gibi giydirir; dış giyim ve atkı/bere daha erken gelir |
| 🌈 Renkli | canlı renkli parça ve aksesuarlar öne çıkar (renk uyumu yine korunur) |

Amaçlar birleştirilebilir (ör. *Şık + Rahat*). Seçiminiz o gün için hatırlanır.

🆕 **🗓️ Bugün neler var?** Takviminizi bağladıysanız (Adım 15) kutuyu işaretleyin; bağlamadıysanız etkinlikleri
yazın: `09:30 toplantı, 19:30-23:00 düğün, 18:00 spor` (saat yazmazsanız tüm gün sayılır). Amaç olarak bir stil
seçmediyseniz stiller etkinliklerden gelir: ana etkinlik için 2, kıyafet değiştireceğiniz diğer etkinlikler için
1'er kombin. Akşam etkinliği varsa hava durumu o saate kadar hesaplanır. Kartta sistemin etkinliği nasıl anladığı
görünür (yanlış anladığı başlıkları bana iletin). Etkinlik başlıkları kaydedilmez.

**👍 Beğendim / 👎 Beğenmedim** — her kombinin altında. Bastıktan sonra isterseniz **nedenini** seçip
**Gönder**'e basın; sistem ne öğrendiğini hemen yazar. Neden seçmek şart değil ama seçerseniz daha doğru öğrenir
(ör. "Renkleri sevmedim" derseniz ayakkabı suçlanmaz). "👕 Bir parçayı sevmedim" seçince hangi parça olduğunu sorar.
Sonra **✨ Kombin öner**'e tekrar basarak farkı görebilirsiniz.
""")
code(r"""
import ipywidgets as W
from types import SimpleNamespace
from kombin.taxonomy import STYLES
from kombin.ui_html import render_outfit, CSS
from kombin import intents as I
from kombin.feedback import reasons_for

# --- geri bildirim paneli (Aşama 5) — Adım 11'de geçmiş kayıtları için de kullanılır
fb_panels = []                  # ekrandaki paneller (test ve sonraki hücreler için)

def feedback_widget(target, style=None):
    # target: önerilen kombin (Outfit) ya da parça listesi (geçmişten)
    items = list(getattr(target, "items", target))
    like = W.Button(description="👍 Beğendim", layout=W.Layout(width="140px"))
    dislike = W.Button(description="👎 Beğenmedim", layout=W.Layout(width="140px"))
    checks = {}
    reasons_box = W.HBox(layout=W.Layout(flex_flow="row wrap"))   # dar ekranda alt satıra geçer
    pick = W.SelectMultiple(options=[(it.name, it.id) for it in items], rows=min(4, len(items)),
                            description="Hangi parça?", layout=W.Layout(width="380px", display="none"))
    comment = W.Text(placeholder="İsterseniz not (ör. yakası batıyor)", layout=W.Layout(width="380px"))
    send = W.Button(description="Gönder", button_style="primary")
    msg = W.HTML()
    detail = W.VBox([reasons_box, pick, comment, send], layout=W.Layout(display="none"))
    state = {"rating": None}

    def open_panel(rating):
        state["rating"] = rating
        like.button_style, dislike.button_style = ("success", "") if rating > 0 else ("", "danger")
        checks.clear()
        for r in reasons_for(rating):
            checks[r.key] = W.Checkbox(value=False, description=r.tr, indent=False, layout=W.Layout(width="240px"))
        def on_check(_=None):
            pick.layout.display = "flex" if ("parca" in checks and checks["parca"].value) else "none"
        for cb in checks.values():
            cb.observe(on_check, names="value")
        on_check()
        reasons_box.children = list(checks.values())
        detail.layout.display = "flex"
        msg.value = "<i>Neden? (isteğe bağlı — seçerseniz daha doğru öğrenirim)</i>"

    def on_send(_):
        reasons = [k for k, cb in checks.items() if cb.value]
        try:
            res = learner.add_feedback(target, state["rating"], reasons, comment=comment.value, style=style,
                                       items=list(pick.value) if "parca" in reasons else None)
        except ValueError as e:
            msg.value = f"⚠️ {e}"; return
        msg.value = f"✅ {res['message']}"
        like.disabled = dislike.disabled = send.disabled = True
        detail.layout.display = "none"
        if "refresh_learned" in globals():     # Adım 14 çalıştırıldıysa "Öğrendiklerim" de güncellenir
            refresh_learned()

    like.on_click(lambda _: open_panel(1)); dislike.on_click(lambda _: open_panel(-1)); send.on_click(on_send)
    box = W.VBox([W.HBox([like, dislike]), msg, detail])
    fb_panels.append(SimpleNamespace(like=like, dislike=dislike, checks=checks, pick=pick, comment=comment,
                                     send=send, msg=msg, box=box, open=open_panel))
    return box

sty = {"description_width": "110px"}
d_date = W.DatePicker(value=dt.date.today(), description="Tarih", style=sty)

# --- giyinme amacı (Aşama 4)
_saved_intents = I.load_daily_intent(db, dt.date.today())
i_toggles = {k: W.ToggleButton(value=k in _saved_intents, description=f"{v.icon} {v.tr}", tooltip=v.help,
                               layout=W.Layout(width="auto", flex="0 0 auto"))
             for k, v in I.INTENTS.items()}
i_text = W.Text(placeholder="ör. Ofiste toplantım var ama rahat olsun, üşümek istemiyorum",
                description="Ya da yazın", style=sty, layout=W.Layout(width="560px"))
i_parse = W.Button(description="🧠 Anla")
i_msg = W.HTML()

def selected_intents():
    return [k for k, t in i_toggles.items() if t.value]

def on_parse(_):
    found = I.parse_intents(i_text.value)
    for k, t in i_toggles.items():
        t.value = k in found
    i_msg.value = (f"Anlaşılan: <b>{I.describe(found)}</b>" if found
                   else "Bir amaç bulamadım; düğmelerden seçebilirsiniz.")

i_parse.on_click(on_parse)
intent_box = W.VBox([W.HTML("<b>Bugün nasıl giyinmek istiyorsunuz?</b>"),
                     W.HBox(list(i_toggles.values()), layout=W.Layout(flex_flow="row wrap")),
                     W.HBox([i_text, i_parse]), i_msg])

# --- takvim (Aşama 6)
c_use = W.Checkbox(value=cal.source_name is not None, indent=False,
                   description="🗓️ Takvimimdeki etkinlikleri kullan (Adım 15'te bağlanır)")
c_text = W.Textarea(placeholder="Takvim bağlamadan da yazabilirsiniz: 09:30 toplantı, 19:30-23:00 düğün, 18:00 spor",
                    description="Etkinlikler", style=sty, layout=W.Layout(width="560px", height="60px"))
event_box = W.VBox([W.HTML("<b>Bugün neler var?</b>"), c_use, c_text])

def day_events(date):
    # (etkinlikler, kaynak, not): takvimden okunanlar + elle yazılanlar
    events, src, note = [], None, None
    if c_use.value:
        if cal.source_name:
            loc = load_location(db)
            events, note = cal.events_for(date, loc.timezone if loc else None)
            src = cal.source_name
        else:
            note = "Takvim bağlı değil — Adım 15'ten bağlayın ya da etkinlikleri kutuya yazın."
    if c_text.value.strip():
        try:
            events = events + E.parse_manual(c_text.value, date)
            src = src or "manuel"
        except ValueError as e:
            note = f"Etkinlik yazımı anlaşılamadı: {e}"
    events.sort(key=lambda e: (not e.all_day, e.start or dt.datetime.min))
    return events, src, note
d_hours = W.IntRangeSlider(value=(8, 20), min=0, max=23, description="Dışarıda (saat)", style=sty)
d_auto = W.Checkbox(value=True, description="Hava durumunu otomatik al (kayıtlı konum)", indent=False)
d_temp = W.FloatSlider(value=15, min=-15, max=42, step=1, description="Hissedilen °C", style=sty)
d_unknown = W.Checkbox(value=False, description="Sıcaklığı bilmiyorum (mevsim ortalaması)", indent=False)
d_rain = W.Checkbox(value=False, description="Yağmur ☔", indent=False)
d_snow = W.Checkbox(value=False, description="Kar ❄️", indent=False)
d_wind = W.IntSlider(value=10, min=0, max=80, step=5, description="Rüzgâr km/sa", style=sty)
d_styles = W.SelectMultiple(options=[(v[0], k) for k, v in STYLES.items()], value=tuple(STYLES),
                            description="Stiller", rows=4, style=sty)
d_n = W.IntSlider(value=1, min=1, max=3, description="Stil başına", style=sty)
go = W.Button(description="✨ Kombin öner", button_style="success", layout=W.Layout(width="200px"))
go_fav = W.Button(description="⭐ Favorilerimden öner", button_style="warning", layout=W.Layout(width="200px"))
results = W.Output()
shown = []                      # ekrandaki kombinler (test ve sonraki hücreler için)

manual = W.VBox([d_temp, d_unknown, W.HBox([d_rain, d_snow]), d_wind])
def toggle_manual(_=None):
    manual.layout.display = "none" if d_auto.value else "flex"
d_auto.observe(toggle_manual, names="value"); toggle_manual()

def current_context():
    date = d_date.value or dt.date.today()
    intents = selected_intents()
    I.save_daily_intent(db, date, intents)          # aynı gün tekrar açınca hatırlansın
    events, src, note = day_events(date)
    hours = E.plan_for(events).hours(tuple(d_hours.value))   # akşam etkinliği → hava o saate kadar
    if d_auto.value:
        ctx, dw = build_context(weather, load_location(db), date, *hours)
    else:
        ctx, dw = Context(date=date, temperature=None if d_unknown.value else d_temp.value,
                          rain=d_rain.value, snow=d_snow.value, wind_kmh=d_wind.value), None
    ctx.intents = intents
    ctx.events = events                             # öneri kaydına yalnızca tür + saat girer
    cal_view = None
    if events or note or src:
        extended = hours if (d_auto.value and hours != tuple(d_hours.value)) else None
        cal_view = render_events(events, date, src, note, extended)
    return ctx, dw, cal_view

def show(outfits, ctx):
    shown[:] = outfits
    fb_panels[:] = []
    display(HTML(CSS))
    for i, o in enumerate(outfits, 1):
        display(HTML(render_outfit(o, wardrobe, i)))
        btn = W.Button(description="✅ Bunu giydim", button_style="info")
        fav = W.Button(description="★ Favorilerde" if o.favorite else "⭐ Favorilere ekle",
                       disabled=o.favorite)
        note = W.Label()
        def worn(_, o=o, btn=btn, note=note):
            rec.mark_worn(o, ctx.date); btn.disabled = True
            note.value = f"Kaydedildi: {ctx.date:%d.%m.%Y}"
        def add_fav(_, o=o, fav=fav, note=note):
            hist.add_favorite(o); o.favorite = True
            fav.description, fav.disabled = "★ Favorilerde", True
            note.value = "Favorilere eklendi (Adım 12'de not ekleyebilirsiniz)"
        btn.on_click(worn); fav.on_click(add_fav)
        display(W.HBox([btn, fav, note]))
        display(feedback_widget(o))

def on_go(_):
    results.clear_output()
    ctx, dw, cal_view = current_context()
    with results:
        if dw is not None:
            display(HTML(render_weather(dw)))
        elif ctx.weather_note:
            print("ℹ️", ctx.weather_note)
        if cal_view:
            display(HTML(cal_view))
        if I.style_filter(ctx.intents) or E.plan_for(ctx.events).styles:
            styles, n = None, None          # stil amacı ya da takvim varsa stil listesi yerine o geçerli
        else:
            styles, n = list(d_styles.value) or None, d_n.value
        try:
            outfits = rec.recommend(ctx, styles=styles, n_per_style=n)
        except ValueError as e:
            print("⚠️", e); return
        show(outfits, ctx)

def on_go_fav(_):
    results.clear_output()
    ctx, dw, cal_view = current_context()
    with results:
        if dw is not None:
            display(HTML(render_weather(dw)))
        if cal_view:
            display(HTML(cal_view))
        outfits = rec.recommend_favorites(ctx, n=3)
        if not outfits:
            shown[:] = []; fb_panels[:] = []
            print("Bugünün havasına uyan favori kombin yok (ya da henüz favori eklemediniz)."); return
        show(outfits, ctx)

go.on_click(on_go); go_fav.on_click(on_go_fav)
display(W.VBox([d_date, d_hours, d_auto, manual, intent_box, event_box, d_styles, d_n, W.HBox([go, go_fav])]),
        results)
""")

md(r"""
## Adım 10 — Tekrar önleme ayarları 🔁
Sistemin aynı kombini ve aynı parçaları ne kadar sık önereceğini siz belirleyin:
- **Aynı kombin için bekleme**: bu kadar gün içinde giyilmiş kombin daha düşük puan alır.
- **Katı mod**: bu süre içinde giyilen kombin *hiç* önerilmez (başka seçenek kalmazsa yine önerilir).
- **Parça hassasiyeti**: tek tek parçaların (ör. aynı kot) tekrarına ne kadar dikkat edilsin.
- **Favoriler için bekleme**: sevdiğiniz kombinler daha erken tekrar önerilebilir.
""")
code(r"""
import ipywidgets as W
from kombin.recommender import REPEAT_LEVEL_TR

p = rec.repeat_prefs
sty = {"description_width": "190px"}; lay = W.Layout(width="520px")
r_days = W.IntSlider(value=p.outfit_days, min=0, max=60, description="Aynı kombin için bekleme (gün)", style=sty, layout=lay)
r_strict = W.Checkbox(value=p.strict, description="Katı mod: bekleme süresinde hiç önerme", indent=False)
r_level = W.Dropdown(options=[(v, k) for k, v in REPEAT_LEVEL_TR.items()], value=p.item_level,
                     description="Parça hassasiyeti", style=sty, layout=lay)
r_fav = W.IntSlider(value=p.favorite_days, min=0, max=60, description="Favoriler için bekleme (gün)", style=sty, layout=lay)
r_save = W.Button(description="💾 Ayarları kaydet", button_style="success")
r_msg = W.HTML(f"Şu anki ayar: {p.describe_tr()}")

def on_r_save(_):
    prefs = RepeatPrefs(outfit_days=r_days.value, strict=r_strict.value,
                        item_level=r_level.value, favorite_days=r_fav.value)
    prefs.save(db)
    r_msg.value = f"✅ Kaydedildi: {prefs.describe_tr()}"

r_save.on_click(on_r_save)
display(W.VBox([r_days, r_strict, r_level, r_fav, r_save, r_msg]))
""")

md(r"""
## Adım 11 — Giyim geçmişi 🗓️
Son günlerde ne giydiğinizi, hangi stil ve havada giydiğinizi görün. Yanlışlıkla eklenen bir kaydı silebilir,
önerilerin dışında **kendi seçtiğiniz bir kombini** de geçmişe ekleyebilirsiniz (tekrar önleme onu da hesaba katar).

🆕 Giydiğiniz bir kombini gün içinde denedikten sonra değerlendirmek en doğrusu: kaydı seçip
**💬 Bu kombine geri bildirim ver**'e basın (ör. "🥶 İnce kaldı").
""")
code(r"""
import ipywidgets as W

h_days = W.IntSlider(value=30, min=7, max=365, step=1, description="Son (gün)")
h_out = W.Output()
h_pick = W.Dropdown(description="Kayıt", layout=W.Layout(width="420px"))
h_del = W.Button(description="🗑️ Kaydı sil", button_style="warning")
h_fb = W.Button(description="💬 Bu kombine geri bildirim ver")
h_fb_out = W.Output()
h_msg = W.Label()
h_entries = {}

def on_h_fb(_):
    e = h_entries.get(h_pick.value)
    h_fb_out.clear_output()
    if e is None:
        return
    with h_fb_out:
        display(feedback_widget(e["items"], style=e["style"]))

def refresh_history(_=None):
    log = hist.wear_log(days=h_days.value)
    h_entries.clear(); h_entries.update({e["id"]: e for e in log})
    h_pick.options = [(f"#{e['id']} · {e['date']} · " + ", ".join(it.name for it in e["items"]), e["id"]) for e in log]
    h_out.clear_output()
    with h_out:
        display(HTML(render_history(log, wardrobe)))

def on_h_del(_):
    if h_pick.value is None:
        return
    hist.delete_wear(h_pick.value); h_msg.value = f"#{h_pick.value} silindi"
    refresh_history()

# --- kendi kombinimi giydim
m_items = W.SelectMultiple(options=[(f"{it.category_tr} · {it.name}", it.id) for it in wardrobe.list_items()
                                    if it.slot != "other"],
                           rows=8, description="Parçalar", layout=W.Layout(width="420px"))
m_date = W.DatePicker(value=dt.date.today(), description="Tarih")
m_save = W.Button(description="✅ Giydim olarak kaydet", button_style="info")

def on_m_save(_):
    items = [wardrobe.get(i) for i in m_items.value]
    try:
        rec.mark_worn(items, m_date.value or dt.date.today())
    except ValueError as e:
        h_msg.value = f"⚠️ {e}"; return
    h_msg.value = f"Kaydedildi: {len(items)} parça"; m_items.value = ()
    refresh_history()

h_days.observe(refresh_history, names="value"); h_del.on_click(on_h_del); m_save.on_click(on_m_save)
h_fb.on_click(on_h_fb)
refresh_history()
display(W.VBox([h_days, W.HBox([h_pick, h_del, h_fb]), h_fb_out,
                W.HTML("<b>Öneri dışında giydiğim kombin</b> (Ctrl/Cmd ile çoklu seçim)"),
                m_items, W.HBox([m_date, m_save]), h_msg]), h_out)
""")

md(r"""
## Adım 12 — Favori kombinler ⭐
Favorilerinize not verebilir (ör. "Cuma ofis") ya da favorilerden çıkarabilirsiniz. Parçalarından biri
gardıroptan kaldırılan favori ⚠️ ile işaretlenir ve önerilmez.
""")
code(r"""
import ipywidgets as W

f_out = W.Output()
f_pick = W.Dropdown(description="Favori", layout=W.Layout(width="420px"))
f_note = W.Text(description="Not", placeholder="ör. Cuma ofis kombini")
f_save = W.Button(description="📝 Notu kaydet")
f_del = W.Button(description="Favorilerden çıkar", button_style="warning")
f_msg = W.Label()

def refresh_favs():
    favs = hist.favorites()
    f_pick.options = [(f"#{f['outfit_id']} · {f['note'] or ''} · " + ", ".join(it.name for it in f["items"]),
                       f["outfit_id"]) for f in favs]
    f_out.clear_output()
    with f_out:
        display(HTML(render_favorites(favs, wardrobe)))

def on_f_save(_):
    if f_pick.value is not None:
        hist.add_favorite(f_pick.value, note=f_note.value); f_msg.value = "Not kaydedildi"; refresh_favs()

def on_f_del(_):
    if f_pick.value is not None:
        hist.remove_favorite(f_pick.value); f_msg.value = "Favorilerden çıkarıldı"; refresh_favs()

f_save.on_click(on_f_save); f_del.on_click(on_f_del)
refresh_favs()
display(W.VBox([f_pick, W.HBox([f_note, f_save]), f_del, f_msg]), f_out)
""")

md(r"""
## Adım 13 — İstatistikler 📊
Ne kadar çeşitli giyindiğinizi ve uzun süredir giymediğiniz parçaları görün. Kombin motoru uzun süredir
giyilmeyen parçalara zaten daha yüksek *yenilik* puanı verir; bu liste size de hatırlatır.
""")
code(r"""
s_days = 30
display(HTML(render_stats(hist.summary(days=s_days), hist.forgotten_items(days=s_days), wardrobe, s_days)))
""")

md(r"""
## Adım 14 — Öğrendiklerim 🧠
Verdiğiniz geri bildirimlerden sistemin ne öğrendiğini görün: sevdiğiniz ve daha az sevdiğiniz renkler, parçalar,
birleşimler; kişisel sıcaklık ve resmiyet ayarlarınız.

- Yanlışlıkla verdiğiniz bir geri bildirimi seçip **silin** — etkisi de tamamen geri alınır.
- Baştan başlamak isterseniz **"Eminim"** kutusunu işaretleyip **♻️ Sıfırla**'ya basın (gardırop, geçmiş ve
  favoriler silinmez; yalnızca geri bildirimler ve öğrenilenler).

**Nasıl öğreniyor?** Her kombin özelliklerine ayrılır (parça, tür, renk, renk ikilisi, desen, "gömlek + kot" gibi
birleşimler). Her 👍/👎 bu özelliklerin ağırlığını günceller (*çevrimiçi lojistik regresyon*); neden seçtiyseniz
yalnızca ilgili özellikler güçlü güncellenir. 30 geri bildirimden sonra tüm geçmişle ayrıca bir *lojistik regresyon*
modeli eğitilir. Fotoğraflı parçalarda görüntü benzerliği (CLIP) de kullanılır: yeni aldığınız bir kazak, beğendiğiniz
kazaklara benziyorsa hiç oy almadan öne çıkar. Kişisel tercihin toplam puandaki payı geri bildirim arttıkça %5'ten %25'e
çıkar; hava, stil ve renk uyumu her zaman belirleyici kalır.
""")
code(r"""
import ipywidgets as W

l_out = W.Output()
l_pick = W.Dropdown(description="Geri bildirim", layout=W.Layout(width="520px"))
l_del = W.Button(description="🗑️ Sil (etkisi geri alınır)", button_style="warning")
l_confirm = W.Checkbox(value=False, description="Eminim: tüm geri bildirimleri ve öğrenilenleri sil", indent=False)
l_reset = W.Button(description="♻️ Sıfırla", button_style="danger")
l_refresh = W.Button(description="🔄 Yenile")
l_msg = W.Label()

def refresh_learned(_=None):
    log = learner.log(limit=100)
    l_pick.options = [(f"#{e['id']} · {'👍' if e['rating'] > 0 else '👎'} · {e['date']} · "
                       + ", ".join(it.name for it in e["items"]), e["id"]) for e in log]
    l_out.clear_output()
    with l_out:
        display(HTML(render_learned(learner.summary())))
        display(HTML(render_feedback_log(log[:20], wardrobe)))

def on_l_del(_):
    if l_pick.value is not None:
        learner.delete_feedback(l_pick.value); l_msg.value = f"#{l_pick.value} silindi"; refresh_learned()

def on_l_reset(_):
    if not l_confirm.value:
        l_msg.value = "Sıfırlamak için önce 'Eminim' kutusunu işaretleyin."; return
    learner.reset(); l_confirm.value = False; l_msg.value = "Öğrenilenler sıfırlandı"; refresh_learned()

l_del.on_click(on_l_del); l_reset.on_click(on_l_reset); l_refresh.on_click(refresh_learned)
refresh_learned()
display(W.VBox([W.HBox([l_pick, l_del]), W.HBox([l_confirm, l_reset, l_refresh]), l_msg]), l_out)
""")

md(r"""
## Adım 15 — Takviminizi bağlayın 🗓️🔒 (isteğe bağlı)
Takvim bağlamak **şart değil**: Adım 9'da etkinlikleri elle yazabilirsiniz. Bağlarsanız günün etkinlikleri otomatik
okunur. İki yol var; ikisi de **yalnızca okur**, takviminize hiçbir şey yazamaz veya silemez.

### Yol A — iCal gizli adresi (en kolay, 2 dakika)
1. Bilgisayardan **calendar.google.com** → sağ üstte ⚙️ **Ayarlar** → solda takviminizin adı →
   **Takvimi entegre et** → **iCal biçiminde gizli adres** → kopyalayın.
2. Colab'da sol menüde 🔑 **Secrets** → **Yeni gizli anahtar ekle** → Ad: `KOMBIN_ICAL_URL`, Değer: kopyaladığınız
   adres → **Not defteri erişimi** açık.
3. **Adım 5'i** yeniden çalıştırın, sonra aşağıda kaynak olarak **iCal**'i seçip **💾 Kaydet**'e basın.

⚠️ Bu adres bir şifre gibidir: bilen herkes takviminizi görebilir. Kimseyle paylaşmayın; sızdığını düşünürseniz aynı
yerden **Sıfırla** deyin (eski adres hemen geçersiz olur). Bu yolda takvim dosyasının tamamı indirilir ama yalnızca
seçilen günün etkinlikleri işlenir, hiçbiri kaydedilmez.

### Yol B — Google Takvim API (OAuth, en güvenli, ~10 dakikalık tek seferlik kurulum)
Uygulama yalnızca `calendar.events.readonly` iznini ister: etkinlikleri okuyabilir, değiştiremez. Şifreniz uygulamaya
hiç gelmez; izni Google'ın kendi sayfasında siz verirsiniz.
1. **console.cloud.google.com** → yeni bir proje oluşturun (ör. `kombin-asistani`).
2. **API'ler ve Hizmetler → Kitaplık** → *Google Calendar API* → **Etkinleştir**.
3. **Google Auth Platform** (eski adı *OAuth izin ekranı*) → **Başlayın**: uygulama adı ve e-postanızı yazın,
   kitle **Harici**. **Kitle → Test kullanıcıları**'na kendi Gmail adresinizi ekleyin. Uygulama "Test" durumunda kalsın.
4. **İstemciler** (ya da *Kimlik bilgileri*) → **İstemci oluştur → OAuth istemci kimliği** → uygulama türü
   **Masaüstü uygulaması** → oluşturun.
5. Çıkan **İstemci kimliği** ve **İstemci gizli anahtarını** Colab 🔑 **Secrets**'a ekleyin:
   `GOOGLE_CLIENT_ID` ve `GOOGLE_CLIENT_SECRET` (Not defteri erişimi açık). Kodun veya defterin içine **yazmayın**.
6. **Adım 5'i** yeniden çalıştırın → aşağıda **🔗 Bağlantı adresini oluştur** → açılan Google sayfasında hesabınızı
   seçip izin verin. *"Google bu uygulamayı doğrulamadı"* uyarısı çıkarsa bu sizin kendi uygulamanız olduğu için normaldir:
   **Gelişmiş → … sayfasına git**.
7. İzinden sonra tarayıcı `http://localhost/?...` adresine gider ve **"Bu siteye ulaşılamıyor"** der — bu da normal.
   **Adres çubuğundaki adresin tamamını** kopyalayıp aşağıdaki kutuya yapıştırın → **✅ Bağlan**.

Notlar: Bağlantı bilgisi Drive'da `KombinAsistani/secrets/` klasöründe yalnızca size açık bir dosyada (istemci sırrı
olmadan) tutulur. Uygulama "Test" durumundayken Google bağlantıyı **7 günde bir** sona erdirir; o zaman 6-7. adımları
tekrarlayın. **🔌 Bağlantıyı kaldır** hem dosyayı siler hem de izni Google tarafında iptal eder; ayrıca
*myaccount.google.com → Güvenlik → Üçüncü taraf erişimi* sayfasından da istediğiniz an kaldırabilirsiniz.
""")
code(r"""
import html as _html
import ipywidgets as W

g_style = {"description_width": "80px"}
g_status = W.HTML()
g_source = W.RadioButtons(options=[("Kullanma", "none"), ("Google Takvim (OAuth)", "google"),
                                   ("iCal gizli adresi", "ical")], description="Kaynak", style=g_style)
g_save = W.Button(description="💾 Kaydet")
g_link_btn = W.Button(description="🔗 Bağlantı adresini oluştur", button_style="primary", layout=W.Layout(width="240px"))
g_link = W.HTML()
g_resp = W.Text(placeholder="İzin verdikten sonra adres çubuğundaki http://localhost/?... adresini buraya yapıştırın",
                layout=W.Layout(width="620px"))
g_finish = W.Button(description="✅ Bağlan", button_style="success")
g_confirm = W.Checkbox(value=False, description="Eminim: Google Takvim bağlantısını kaldır", indent=False)
g_disc = W.Button(description="🔌 Bağlantıyı kaldır", button_style="danger")
g_test = W.Button(description="📅 Bugünü oku")
g_msg = W.HTML()
g_out = W.Output()

def refresh_cal_status():
    av = cal.available()
    if av["google"]:
        since = (cal_auth.connected_at() or "")[:16].replace("T", " ")
        google = f"✅ bağlı ({since})"
    elif cal_auth.configured:
        google = "istemci kimliği hazır — bağlı değil"
    else:
        google = "❌ Secrets'ta GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET yok"
    ical = "✅ Secrets'ta var" if av["ical"] else "❌ Secrets'ta KOMBIN_ICAL_URL yok"
    used = {"google": "Google Takvim", "ical": "iCal gizli adresi"}.get(cal.source_name, "yok")
    g_status.value = (f"Google Takvim: {google}<br>iCal: {ical}<br>Kullanılan kaynak: <b>{used}</b>")
    g_source.value = cal.source_name or "none"

def on_g_save(_):
    name = None if g_source.value == "none" else g_source.value
    if name and not cal.available()[name]:
        g_msg.value = ("⚠️ Önce Google Takvim'e bağlanın (aşağıda)." if name == "google"
                       else "⚠️ Secrets'a KOMBIN_ICAL_URL ekleyip Adım 5'i yeniden çalıştırın.")
        return
    cal.set_source(name)
    if "c_use" in globals():
        c_use.value = name is not None          # Adım 9'daki kutu da güncellensin
    g_msg.value = "✅ Kaydedildi." + (" Adım 9'da etkinlikler otomatik okunacak." if name else " Takvim kullanılmayacak.")
    refresh_cal_status()

def on_g_link(_):
    try:
        url = cal_auth.start()
    except E.CalendarError as e:
        g_msg.value = f"⚠️ {_html.escape(str(e))}"; return
    g_link.value = (f'<a href="{_html.escape(url)}" target="_blank" rel="noopener">👉 Google izin sayfasını aç</a> '
                    "(yeni sekmede açılır). İzin verdikten sonra adres çubuğundaki adresi aşağıya yapıştırın.")
    g_msg.value = ""

def on_g_finish(_):
    try:
        cal_auth.finish(g_resp.value)
    except E.CalendarError as e:
        g_msg.value = f"⚠️ {_html.escape(str(e))}"; return
    finally:
        g_resp.value = ""                       # kodu ekranda bırakma
    g_link.value = ""
    cal.set_source("google")
    if "c_use" in globals():
        c_use.value = True
    g_msg.value = "✅ Google Takvim bağlandı (yalnızca okuma izni). Adım 9'da etkinlikler otomatik okunacak."
    refresh_cal_status()

def on_g_disc(_):
    if not g_confirm.value:
        g_msg.value = "Kaldırmak için önce 'Eminim' kutusunu işaretleyin."; return
    if not cal_auth.connected:
        g_msg.value = "Google Takvim zaten bağlı değil."; return
    revoked = cal_auth.disconnect()
    if cal.source_name == "google":
        cal.set_source(None)
        if "c_use" in globals():
            c_use.value = False
    g_confirm.value = False
    g_msg.value = ("✅ Bağlantı kaldırıldı ve izin Google tarafında iptal edildi." if revoked else
                   "✅ Bağlantı dosyası silindi. Google'a ulaşılamadığı için izni myaccount.google.com → Güvenlik → "
                   "Üçüncü taraf erişimi sayfasından da kaldırabilirsiniz.")
    refresh_cal_status()

def on_g_test(_):
    g_out.clear_output()
    if not cal.source_name:
        g_msg.value = "Önce bir kaynak seçip kaydedin."; return
    loc = load_location(db)
    today = dt.date.today()
    events, note = cal.events_for(today, loc.timezone if loc else None)
    with g_out:
        display(HTML(render_events(events, today, cal.source_name, note)))

g_save.on_click(on_g_save); g_link_btn.on_click(on_g_link); g_finish.on_click(on_g_finish)
g_disc.on_click(on_g_disc); g_test.on_click(on_g_test)
refresh_cal_status()
display(W.VBox([g_status, W.HBox([g_source, g_save]),
                W.HTML("<b>Google Takvim (Yol B)</b>"), g_link_btn, g_link, W.HBox([g_resp, g_finish]),
                W.HBox([g_confirm, g_disc]), W.HTML("<b>Deneme</b>"), g_test, g_msg]), g_out)
""")

md(r"""
## Adım 16 — Tam arayüz 🖥️ (Aşama 7)
Yukarıdaki adımların hepsi tek bir **sekmeli uygulamada**: 🌤️ Bugün · 👚 Gardırop · 🗓️ Geçmiş · ⚙️ Ayarlar.
Her gün yalnızca **Adım 0, 1, 2, 5 ve bu hücreyi** çalıştırmanız yeterli; uygulama hücrenin altında açılır.
Adım 5'teki gardırop, model ve takvim bağlantısı aynen kullanılır.

**Telefondan açmak isterseniz** (isteğe bağlı): 🔑 Secrets'a `KOMBIN_APP_PASSWORD` adında bir şifre ekleyin
(not defteri erişimi açık), aşağıda `PAYLAS = True` yapıp hücreyi tekrar çalıştırın. Çıkan `gradio.live` adresi
**herkese açıktır** ve ~1 hafta geçerlidir; gardırop fotoğraflarınız ve takvim başlıklarınız görünebileceği için
yalnızca şifreyle açılır (kullanıcı adı: `kombin`). Şifre yoksa adres oluşturulmaz.
""")
code(r"""
from kombin.app import KombinApp
from kombin.gradio_ui import launch

PAYLAS = False   # True → telefondan açılabilen geçici, şifreli herkese açık adres

try:
    _ui.close()  # hücre yeniden çalıştırılınca eski uygulamayı kapat
except Exception:
    pass
app = KombinApp(db, wardrobe, rec, weather, hist, cal, cal_auth, config)
_pw = E.secret("KOMBIN_APP_PASSWORD") if PAYLAS else None   # Secrets yalnızca burada (ana iş parçacığında) okunur
if PAYLAS and not _pw:
    print("⚠️ Secrets'ta KOMBIN_APP_PASSWORD yok; uygulama yalnızca bu defterde açılıyor.")
    PAYLAS = False
_ui = launch(app, share=PAYLAS, password=_pw, height=900, prevent_thread_lock=True)
""")

md(r"""
## ✅ Test listesi
**Aşama 7 (tam arayüz) — Adım 16**
R. **🌤️ Bugün** — tarih olarak *Yarın*'ı seçip **✨ Kombin öner**: hava kartı ve numaralı kombinler gelmeli.
   Alttaki **Kombin** listesinden birini seçip **✅ Bunu giydim** deyin; **🗓️ Geçmiş** sekmesinde görünmeli.
S. Bir kombine **👎** verin: neden kutuları açılmalı; **👕 Bir parçayı sevmedim** seçince parça listesi çıkmalı.
T. Kutuya `20:00 akşam yemeği` yazıp öneri alın; takvim bağlıysa **🗓️ Takvimimdeki etkinlikleri kullan** ile deneyin.
U. **👚 Gardırop** — 2-3 fotoğrafı birlikte yükleyip **🔍 Analiz et**: her birini kontrol edip **💾 Gardıroba kaydet**
   (kayıttan sonra sıradaki fotoğraf açılmalı). **✏️ Düzenle / sil** ile bir parçanın rengini değiştirin.
V. **🗓️ Geçmiş** alt sekmeleri: favoriye not, istatistikler, 🧠 Öğrendiklerim'de bir geri bildirimi silme.
W. **⚙️ Ayarlar** — şehrinizi arayıp kaydedin; üst satırdaki 📍 konum güncellenmeli.
X. (İsteğe bağlı) `PAYLAS = True` ile telefondan açın; şifre sorulmalı.

**Aşama 6 (takvim)**
M. **Adım 9** — "Etkinlikler" kutusuna `09:30 ekip toplantısı, 18:00 gym` yazıp öneri alın: takvim kartı türleri
   doğru göstermeli (İş / toplantı → Klasik, Spor → Spor); 2 klasik + 1 spor kombin gelmeli, klasik kartlarda
   "🎒 18:00 spor: spor kıyafetinizi yanınıza alın" yazmalı.
N. `21:00 düğün` yazın (otomatik hava açıkken): hava kartı 21:00'e kadar uzamalı, şık kombinler gelmeli.
O. `11:00 iş görüşmesi`, `20:00 akşam yemeği`, `10:00 doğa yürüyüşü` ayrı ayrı deneyin: kartta "daha resmî",
   "biraz daha rahat", "rahat parçalar" notları.
P. Kendi takviminizden birkaç gerçek başlık yazın — yanlış anlaşılanı (ör. "Diğer" çıkanı) bana iletin.
Q. **Adım 15** — (isteğe bağlı) Yol A ya da B ile bağlanın, **📅 Bugünü oku** ile etkinliklerinizin geldiğini görün;
   Adım 9'da kutu işaretliyken öneri alın. Sonra **🔌 Bağlantıyı kaldır** ile izni geri alın.

**Aşama 5 (geri bildirimle öğrenme)**
F. **Adım 9** — bir kombine **👎** verip **🎨 Renkleri sevmedim** seçin, **Gönder**: "Öğrendiğim: …" mesajı çıkmalı.
   Tekrar öneri alın: o kombin gelmemeli.
G. Bir kombine **👎 + 👕 Bir parçayı sevmedim** deyip parçayı seçin; 2-3 kez tekrarlayınca o parça önerilerde azalmalı.
H. **🥶 İnce kaldı**'yı iki farklı günde seçin: kartta "… 2°C daha kalın hazırlanıyor" yazmalı, kombinler kalınlaşmalı.
I. Klasik bir kombine **👔 Fazla resmi** deyin: klasik öneriler biraz gündelikleşmeli.
J. Sevdiğiniz bir kombine **👍 + 💯 Tam benim tarzım**: benzer kombinler öne çıkmalı, kartta "Bu kombini daha önce beğendiniz".
K. **Adım 11** — giydiğiniz bir kayda **💬 geri bildirim ver** ile değerlendirme yapın.
L. **Adım 14** — "Sevdikleriniz / Daha az sevdikleriniz" mantıklı mı? Bir geri bildirimi silin: etkisi kalkmalı.
   (Sistemin yanlış anladığını düşündüğünüz bir şey olursa bana yazın.)

**Aşama 4 (giyinme amacı)**
A. **Adım 9** — amaç seçmeden öneri alın, sonra yalnızca **😌 Rahat** seçin: daha rahat parçalar (sneaker, eşofman, hırka) gelmeli.
B. **🧣 Üşümek istemiyorum** — aynı sıcaklıkta daha kalın kombin ve "… °C yerine … °C" açıklaması görünmeli.
C. **✨ Şık** — yalnızca şık stilde 3 kombin gelmeli; **Şık + Rahat** ile topuklu yerine daha rahat ayakkabı tercih edilmeli.
D. **🌈 Renkli** — kombinlerde canlı renkli parça sayısı artmalı.
E. Kutuya bir cümle yazıp **🧠 Anla**'ya basın: doğru düğmeler seçildi mi? (Yanlış anladığı cümleleri bana iletin.)

**Aşama 3 (geçmiş, favoriler, tekrar önleme)**
1. **Adım 3** — tüm otomatik testler `ok` mu?
2. **Adım 9** — bir kombini **⭐ Favorilere ekle**, sonra **⭐ Favorilerimden öner**: o kombin gelmeli. Sıcaklığı elle
   çok farklı bir değere alın (ör. yazlık favori için -2°C): havaya uymayan favori gelmemeli.
3. **Adım 10** — katı modu açıp kaydedin, bir kombine "Bunu giydim" deyin ve tekrar öneri alın: o kombin hiç gelmemeli.
4. **Adım 11** — geçmişte stil ve hava bilgisi görünüyor mu? Bir kaydı silin; "kendi kombinimi giydim" ile bir kayıt ekleyin.
5. **Adım 12-13** — favoriye not verin; istatistiklerde en çok giyilenler ve giyilmeyenler doğru mu?
6. **Aksesuar** — çanta / bere / güneş gözlüğü fotoğrafı yükleyin: soğukta bere-atkı, güneşli sıcakta gözlük önerilmeli.

**Aşama 2 (hava durumu)**
7. **Adım 6** — şehrinizi arayıp kaydedin; Adım 5'i tekrar çalıştırınca "Konum" satırında görünüyor mu?
8. **Adım 9** — otomatik hava kartındaki sıcaklık, telefonunuzdaki hava uygulamasıyla uyumlu mu?
9. **Adım 9** — saat aralığını 07–09 ve 13–16 yapıp karşılaştırın: sabah için daha kalın kombin gelmeli.

**Aşama 1 (temel sistem)**
10. **Adım 7** — yapay zekâ türleri ve renkleri kaçında doğru bildi? Kalınlık/resmiyet önerileri mantıklı mı?
11. **Kalıcılık** — *Çalışma zamanı → Oturumu yeniden başlat*, sonra Adım 0, 1, 2 ve 5'i çalıştırın. Gardırop, geçmiş,
    favoriler ve ayarlar geri geldi mi?
12. **Silme** — bir parçayı gardıroptan kaldırın: önerilerde artık görünmemeli.
""")


# ============================================================================ yazma
def to_source(text: str) -> list[str]:
    lines = text.split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


def build() -> dict:
    nb_cells = []
    for kind, text in cells:
        if kind == "markdown":                       # "A. …" harfli maddeler Colab'da liste olarak görünsün
            text = re.sub(r"(?m)^([A-Z])\. ", r"- **\1.** ", text)
        cell = {"cell_type": kind, "metadata": {}, "source": to_source(text)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        nb_cells.append(cell)
    return {
        "nbformat": 4, "nbformat_minor": 0,
        "metadata": {"colab": {"provenance": [], "toc_visible": True},
                     "kernelspec": {"name": "python3", "display_name": "Python 3"},
                     "language_info": {"name": "python"}, "accelerator": "GPU"},
        "cells": nb_cells,
    }


def check_syntax():
    """Kod hücrelerini (IPython büyüleri hariç) Python sözdizimi açısından denetler."""
    for i, (kind, text) in enumerate(cells):
        if kind != "code":
            continue
        if text.startswith("%%writefile"):
            text = text.split("\n", 1)[1] if "\n" in text else ""
        body = "\n".join("pass" if re.match(r"\s*[!%]", l) else l for l in text.split("\n"))
        ast.parse(body, filename=f"cell{i}")


if __name__ == "__main__":
    check_syntax()
    out = ROOT / "notebooks" / NOTEBOOK_NAME
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(build(), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{out} yazıldı ({sum(1 for k, _ in cells if k == 'code')} kod hücresi)")
