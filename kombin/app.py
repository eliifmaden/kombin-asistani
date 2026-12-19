"""Uygulama servisi (Aşama 7): arayüzden bağımsız ekran mantığı.

Colab defterindeki ipywidgets hücrelerinin yaptığı her şey burada tek bir sınıfta toplanır:
gardırop (fotoğraf yükleme → yapay zekâ tahmini → düzeltme → kayıt, düzenleme, silme), bugünün
önerisi (hava, amaç, takvim), giydim / favori / 👍👎 geri bildirim, geçmiş, favoriler, istatistikler,
öğrendiklerim ve ayarlar (konum, tekrar önleme, takvim bağlantısı).

Metotlar düz Python değerleri (HTML metni, seçenek listeleri, mesajlar) döndürür; Gradio arayüzü
(gradio_ui.py) yalnızca bunları ekrana bağlar. Aşama 8'de FastAPI de aynı sınıfı kullanacak.
Kullanıcı hataları (ör. kombin seçilmedi) istisna yerine "⚠️ …" mesajı olarak döner.

Tek kullanıcılı tasarım: ekrandaki öneriler ve yüklenen fotoğraf taslakları bu nesnede tutulur.
Arayüz olayları farklı iş parçacıklarında çalışabildiği için her genel metot bir kilitle korunur.
"""
from __future__ import annotations

import datetime as dt
import functools
import html
import threading
from dataclasses import dataclass, field
from pathlib import Path

from . import events as E
from . import garments as G
from . import intents as I
from .colors import COLOR_NAMES
from .feedback import REASONS, reasons_for
from .history import History
from .recommender import REPEAT_LEVEL_TR, Context, Outfit, Recommender, RepeatPrefs
from .taxonomy import CATEGORIES, OUTFIT_SLOTS, PATTERNS, STYLES, category_choices
from .ui_html import (CSS, WEEKDAYS_TR, render_events, render_favorites, render_feedback_log, render_history,
                      render_learned, render_outfits, render_stats, render_wardrobe, render_weather)
from .wardrobe import Wardrobe, load_image
from .weather import MAX_FORECAST_DAYS, WeatherClient, WeatherError, build_context, load_location, save_location

SOURCE_TR = {"google": "Google Takvim", "ical": "iCal gizli adresi"}
ICAL_SETTING = "ical_url"      # web sürümünde kullanıcının iCal gizli adresi (kendi özel veritabanında)


def _locked(fn):
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return fn(self, *args, **kwargs)
    return wrapper


def _note(text: str) -> str:
    return CSS + f'<div class="kb-wrap"><div class="kb-outfit" style="font-size:14px">{text}</div></div>'


def date_choices(today: dt.date | None = None, days: int = MAX_FORECAST_DAYS) -> list[tuple[str, str]]:
    """Tarih seçimi: bugün + hava tahmini alınabilen günler. (görünen ad, ISO tarih)"""
    today = today or dt.date.today()
    out = []
    for i in range(days + 1):
        d = today + dt.timedelta(days=i)
        prefix = "Bugün" if i == 0 else "Yarın" if i == 1 else WEEKDAYS_TR[d.weekday()]
        out.append((f"{prefix} · {d:%d.%m.%Y}", d.isoformat()))
    return out


def _as_date(value) -> dt.date:
    if isinstance(value, dt.date):
        return value
    if not value:
        return dt.date.today()
    return dt.date.fromisoformat(str(value)[:10])


@dataclass
class TodayForm:
    """'Bugün' ekranındaki seçimler."""
    date: dt.date | str | None = None
    start_hour: int = 8
    end_hour: int = 20
    auto_weather: bool = True
    temperature: float | None = 15.0      # elle giriş
    unknown_temp: bool = False             # "sıcaklığı bilmiyorum" → mevsim ortalaması
    rain: bool = False
    snow: bool = False
    wind_kmh: float = 10.0
    intents: list = field(default_factory=list)
    use_calendar: bool = False
    events_text: str = ""
    styles: list = field(default_factory=list)   # amaç / takvim yoksa
    n_per_style: int = 1


@dataclass
class TodayResult:
    """Bir öneri isteğinin sonucu; Colab bunu HTML'e, web sitesi JSON'a çevirir."""
    ctx: Context | None = None
    weather: object = None                 # DayWeather ya da None
    auto_weather: bool = True
    events: list = field(default_factory=list)
    events_source: str | None = None
    note: str | None = None                # takvim / etkinlik yazımı uyarısı
    extended: tuple | None = None          # etkinlik yüzünden uzayan saat aralığı
    outfits: list = field(default_factory=list)
    error: str | None = None


class KombinApp:
    def __init__(self, db, wardrobe: Wardrobe, rec: Recommender, weather: WeatherClient | None = None,
                 hist: History | None = None, cal: E.CalendarService | None = None,
                 cal_auth: E.GoogleCalendarAuth | None = None, config=None, web: bool = False):
        self.web = web                         # Aşama 8: metinler Colab yerine web sitesine göre
        self.db = db
        self.wardrobe = wardrobe
        self.rec = rec
        self.learner = rec.learner
        self.weather = weather or WeatherClient(db)
        self.hist = hist or History(db, wardrobe)
        self.cal = cal or E.CalendarService(db)
        self.cal_auth = cal_auth
        self.config = config
        self._lock = threading.RLock()
        self.shown: list[Outfit] = []          # ekrandaki öneriler (1'den numaralı)
        self.shown_date: dt.date | None = None
        self.drafts: list[dict] = []           # yüklenen, henüz kaydedilmemiş fotoğraflar
        self._found = []                       # şehir arama sonuçları
        self._wear: dict[int, dict] = {}       # geçmiş kayıtları (geri bildirim için)

    # ================================================================ kurulum
    @classmethod
    def create(cls, config=None, tagger="auto", secret=E.secret) -> "KombinApp":
        """Defterdeki Adım 5'in yaptığını yapar: veritabanı, model, hava, takvim.
        tagger="auto" → Fashion-CLIP yüklenir; None → yapay zekâ olmadan (tür elle seçilir)."""
        from .config import default_config
        from .db import open_database
        config = config or default_config()
        db = open_database(config)
        if tagger == "auto":
            from .vision import ClothingTagger
            tagger = ClothingTagger()
        wardrobe = Wardrobe(db, config, tagger)
        rec = Recommender(db, wardrobe)
        auth = E.GoogleCalendarAuth(Path(config.data_dir) / "secrets" / "google_calendar_token.json",
                                    secret("GOOGLE_CLIENT_ID"), secret("GOOGLE_CLIENT_SECRET"))
        ical_url = secret("KOMBIN_ICAL_URL")
        try:
            ical = E.ICalSource(ical_url) if ical_url else None
        except E.CalendarError:
            ical = None
        cal = E.CalendarService(db, google=E.GoogleCalendarSource(auth), ical=ical)
        return cls(db, wardrobe, rec, WeatherClient(db), History(db, wardrobe), cal, auth, config)

    @classmethod
    def open_user(cls, data_dir, tagger=None, google_client_id=None, google_client_secret=None,
                  redirect_uri=None, work_copy=None, weather_http=None) -> "KombinApp":
        """Web sitesi (Aşama 8): bir kullanıcının kendi klasöründeki gardırobu açar.
        iCal adresi kullanıcının kendi ayarlarından okunur (Ayarlar → Takvim)."""
        from .config import Config
        from .db import Database
        config = Config(Path(data_dir)).ensure()
        db = Database(config.db_path, work_copy=work_copy)
        wardrobe = Wardrobe(db, config, tagger)
        rec = Recommender(db, wardrobe)
        auth = E.GoogleCalendarAuth(Path(config.data_dir) / "secrets" / "google_calendar_token.json",
                                    google_client_id, google_client_secret,
                                    redirect_uri=redirect_uri or E.REDIRECT_URI)
        cal = E.CalendarService(db, google=E.GoogleCalendarSource(auth), missing_notes={
            "google": "Google Takvim bağlı değil — Ayarlar → Takvim'den bağlayın.",
            "ical": "iCal adresi kayıtlı değil ya da geçersiz — Ayarlar → Takvim'den ekleyin."})
        app = cls(db, wardrobe, rec, WeatherClient(db, http_get=weather_http), History(db, wardrobe), cal, auth,
                  config, web=True)
        url = db.get_setting(ICAL_SETTING)
        if url:
            try:
                cal.sources["ical"] = E.ICalSource(url)
            except E.CalendarError:
                pass
        return app

    # ================================================================ bugün
    @_locked
    def saved_intents(self, date=None) -> list[str]:
        return I.load_daily_intent(self.db, _as_date(date))

    @_locked
    def calendar_enabled(self) -> bool:
        return self.cal.source_name is not None

    @staticmethod
    def intent_choices() -> list[tuple[str, str]]:
        return [(f"{v.icon} {v.tr}", k) for k, v in I.INTENTS.items()]

    @staticmethod
    def style_choices() -> list[tuple[str, str]]:
        return [(v[0], k) for k, v in STYLES.items()]

    @staticmethod
    def parse_intents(text: str) -> tuple[list[str], str]:
        found = I.parse_intents(text or "")
        msg = f"Anlaşılan: <b>{html.escape(I.describe(found))}</b>" if found else \
            "Bir amaç bulamadım; düğmelerden seçebilirsiniz."
        return found, msg

    def _day_events(self, date: dt.date, form: TodayForm):
        events, src, note = [], None, None
        if form.use_calendar:
            if self.cal.source_name:
                loc = load_location(self.db)
                events, note = self.cal.events_for(date, loc.timezone if loc else None)
                src = self.cal.source_name
            else:
                note = "Takvim bağlı değil — Ayarlar sekmesinden bağlayın ya da etkinlikleri kutuya yazın."
        if (form.events_text or "").strip():
            try:
                events = events + E.parse_manual(form.events_text, date)
                src = src or "manuel"
            except ValueError as e:
                note = f"Etkinlik yazımı anlaşılamadı: {e}"
        events.sort(key=lambda e: (not e.all_day, e.start or dt.datetime.min))
        return events, src, note

    def _context(self, form: TodayForm) -> TodayResult:
        date = _as_date(form.date)
        intents = I.validate(form.intents)
        I.save_daily_intent(self.db, date, intents)            # aynı gün tekrar açınca hatırlansın
        events, src, note = self._day_events(date, form)
        hours0 = (int(min(form.start_hour, form.end_hour)), int(max(form.start_hour, form.end_hour)))
        hours = E.plan_for(events).hours(hours0)                 # akşam etkinliği → hava o saate kadar
        dw = None
        if form.auto_weather:
            ctx, dw = build_context(self.weather, load_location(self.db), date, *hours)
        else:
            ctx = Context(date=date, temperature=None if form.unknown_temp else form.temperature,
                          rain=bool(form.rain), snow=bool(form.snow), wind_kmh=float(form.wind_kmh or 0),
                          start_hour=hours[0])
        ctx.intents = intents
        ctx.events = events                                     # öneri kaydına yalnızca tür + saat girer
        return TodayResult(ctx, dw, form.auto_weather, events, src, note,
                           hours if (form.auto_weather and hours != hours0) else None)

    @_locked
    def today(self, form: TodayForm, favorites: bool = False) -> TodayResult:
        """Öneriyi hesaplar ve ekrandaki kombinler olarak saklar (giydim / favori / geri bildirim için)."""
        try:
            res = self._context(form)
        except ValueError as e:
            return TodayResult(error=str(e))
        ctx = res.ctx
        if favorites:
            res.outfits = self.rec.recommend_favorites(ctx, n=3)
            self.shown, self.shown_date = res.outfits, ctx.date
            return res
        if I.style_filter(ctx.intents) or E.plan_for(ctx.events).styles:
            styles, n = None, None              # stil amacı ya da takvim varsa stil listesi yerine o geçerli
        else:
            styles, n = (list(form.styles) or None), int(form.n_per_style or 1)
        try:
            res.outfits = self.rec.recommend(ctx, styles=styles, n_per_style=n)
        except ValueError as e:
            res.error = str(e)
        self.shown, self.shown_date = res.outfits, ctx.date
        return res

    def _today_html(self, res: TodayResult, empty: str | None = None) -> str:
        out = []
        if res.weather is not None:
            out.append(render_weather(res.weather))      # hava alınamadıysa not zaten kombin gerekçelerinde
        if res.events or res.note or res.events_source:
            out.append(render_events(res.events, res.ctx.date, res.events_source, res.note, res.extended))
        if res.error:
            out.append(_note("⚠️ " + html.escape(res.error)))
        elif empty and not res.outfits:
            out.append(_note(empty))
        else:
            out.append(render_outfits(res.outfits, self.wardrobe))
        return "".join(out)

    @_locked
    def recommend(self, form: TodayForm) -> str:
        """✨ Kombin öner. Dönüş: hava + takvim + numaralı kombin kartları (HTML)."""
        return self._today_html(self.today(form))

    @_locked
    def recommend_favorites(self, form: TodayForm) -> str:
        """⭐ Favorilerimden öner."""
        return self._today_html(self.today(form, favorites=True),
                                "Bugünün havasına uyan favori kombin yok (ya da henüz favori eklemediniz).")

    # ------------------------------------------------------------ hava tahminini tarayıcı getirir (web)
    @_locked
    def weather_url(self, date=None) -> str | None:
        loc = load_location(self.db)
        return self.weather.browser_url(loc, _as_date(date)) if loc else None

    @_locked
    def weather_store(self, data: dict, date=None) -> bool:
        loc = load_location(self.db)
        if loc is None:
            return False
        try:
            self.weather.store_forecast(loc, _as_date(date), data)
        except WeatherError:
            return False
        return True

    @_locked
    def outfit_choices(self) -> list[tuple[str, int]]:
        return [(f"{i}. {o.style_tr}: " + ", ".join(it.name for it in o.items), i)
                for i, o in enumerate(self.shown, 1)]

    def _shown(self, index) -> Outfit | None:
        try:
            i = int(index)
        except (TypeError, ValueError):
            return None
        return self.shown[i - 1] if 1 <= i <= len(self.shown) else None

    @_locked
    def mark_worn(self, index) -> str:
        o = self._shown(index)
        if o is None:
            return "⚠️ Önce bir kombin seçin."
        date = self.shown_date or dt.date.today()
        self.rec.mark_worn(o, date)
        if date > dt.date.today():
            return f"✅ {date:%d.%m.%Y} için planlandı."
        return f"✅ Kaydedildi: {index}. kombin {date:%d.%m.%Y} tarihinde giyildi."

    @_locked
    def add_favorite(self, index, note: str = "") -> str:
        o = self._shown(index)
        if o is None:
            return "⚠️ Önce bir kombin seçin."
        self.hist.add_favorite(o, note=note or None)
        o.favorite = True
        return f"⭐ {index}. kombin favorilere eklendi."

    # ------------------------------------------------------------ geri bildirim
    @staticmethod
    def reason_choices(rating: int) -> list[tuple[str, str]]:
        return [(r.tr, r.key) for r in reasons_for(rating)]

    @_locked
    def piece_choices(self, index=None, wear_id=None) -> list[tuple[str, int]]:
        items = self._target_items(index, wear_id)
        return [(it.name, it.id) for it in items or [] if it.slot in OUTFIT_SLOTS]

    def _target_items(self, index=None, wear_id=None):
        if wear_id not in (None, ""):
            e = self._wear.get(int(wear_id))
            return e["items"] if e else None
        o = self._shown(index)
        return o.items if o else None

    @_locked
    def send_feedback(self, rating, reasons=(), items=(), comment: str = "", index=None, wear_id=None) -> str:
        """👍 (+1) / 👎 (−1) + isteğe bağlı nedenler. Ekrandaki öneri (index) ya da geçmiş kaydı (wear_id)."""
        if rating not in (1, -1, "1", "-1"):
            return "⚠️ Önce 👍 Beğendim ya da 👎 Beğenmedim seçin."
        if wear_id not in (None, ""):
            e = self._wear.get(int(wear_id))
            if e is None:
                return "⚠️ Önce bir geçmiş kaydı seçin."
            target, style = e["items"], e.get("style")
        else:
            target = self._shown(index)
            if target is None:
                return "⚠️ Önce bir kombin seçin."
            style = None
        try:
            res = self.learner.add_feedback(target, int(rating), list(reasons or []), comment=comment, style=style,
                                            items=[int(i) for i in items or []] or None)
        except (ValueError, KeyError) as e:
            return f"⚠️ {e}"
        return f"✅ {res['message']}"

    # ================================================================ gardırop
    @_locked
    def analyze_uploads(self, paths, embeddings=None) -> str:
        """Yüklenen fotoğrafları analiz eder; kaydetmez. Taslaklar 'Kıyafet ekle' formunda tek tek gösterilir.
        `embeddings`: her fotoğraf için tarayıcıda hesaplanan görüntü vektörü (ya da None)."""
        self.drafts = []
        errors = []
        embeddings = list(embeddings or [])
        for i, p in enumerate(paths or []):
            p = Path(p if isinstance(p, (str, Path)) else getattr(p, "name", p))   # Gradio dosya nesnesi de olabilir
            try:
                data = p.read_bytes()
                analysis = self.wardrobe.analyze(data, embeddings[i] if i < len(embeddings) else None)
            except Exception as e:                                  # bozuk / desteklenmeyen dosya
                errors.append(f"❌ {p.name} açılamadı ({type(e).__name__})")
                continue
            if analysis.get("category") not in CATEGORIES:         # model yoksa tür elle seçilir
                analysis["category"] = "tisort"
                analysis["category_uncertain"] = True
            self.drafts.append({"name": p.name, "data": data, "analysis": analysis, "saved": None})
        msg = f"{len(self.drafts)} fotoğraf analiz edildi." if self.drafts else "Analiz edilecek fotoğraf yok."
        return "<br>".join([msg] + errors)

    @_locked
    def draft_choices(self) -> list[tuple[str, int]]:
        return [(f"{i + 1}. {d['name']}" + (f" ✅ #{d['saved']}" if d["saved"] else ""), i)
                for i, d in enumerate(self.drafts)]

    @_locked
    def draft_view(self, i) -> dict | None:
        """Taslağın küçük resmi, model tahmini ve form varsayılanları."""
        try:
            d = self.drafts[int(i)]
        except (TypeError, ValueError, IndexError):
            return None
        a = d["analysis"]
        img = load_image(d["data"])
        img.thumbnail((420, 420))
        top3 = " · ".join(f"{CATEGORIES[k].tr} %{p * 100:.0f}" for k, p in a.get("category_top3") or [])
        colors = ", ".join(f"{c['name']} %{(c.get('ratio') or 0) * 100:.0f}" for c in a.get("colors") or [])
        warn = ("<b style='color:#c62828'>⚠️ Model emin değil, türü kontrol edin.</b><br>"
                if a.get("category_uncertain") else "")
        sub = f" (alt tür: <i>{html.escape(a['subtype'])}</i>)" if a.get("subtype") else ""
        saved = f"<br>✅ Kaydedildi: #{d['saved']}" if d["saved"] else ""
        info = (f"<div style='font-size:13px;line-height:1.6'><b>{html.escape(d['name'])}</b><br>{warn}"
                f"Model tahmini: {top3 or '—'}{sub}<br>Tespit edilen renkler: {colors or '—'}{saved}</div>")
        dflt = self.wardrobe.defaults_for(a["category"], a)
        return {"image": img, "info": info, "category": a["category"],
                "color": a.get("primary_color") if a.get("primary_color") in COLOR_NAMES else COLOR_NAMES[0],
                "pattern": a.get("pattern") if a.get("pattern") in PATTERNS else "duz",
                "styles": [s for s in a.get("styles") or [] if s in STYLES],
                "warmth": dflt["warmth"], "formality": dflt["formality"], "saved": d["saved"],
                "file": d["name"], "uncertain": bool(a.get("category_uncertain")),
                "top3": [{"value": k, "label": CATEGORIES[k].tr, "p": round(float(p), 3)}
                         for k, p in a.get("category_top3") or []]}

    @_locked
    def defaults_for(self, category: str, draft_index=None) -> tuple[int, int]:
        """Tür değişince kalınlık / resmiyet o türün varsayılanına döner."""
        if category not in CATEGORIES:
            return 2, 2
        a = None
        try:
            a = self.drafts[int(draft_index)]["analysis"]
        except (TypeError, ValueError, IndexError):
            pass
        d = self.wardrobe.defaults_for(category, a)
        return d["warmth"], d["formality"]

    @_locked
    def save_draft(self, i, name="", category=None, color=None, pattern=None, styles=None,
                   warmth=None, formality=None) -> str:
        try:
            d = self.drafts[int(i)]
        except (TypeError, ValueError, IndexError):
            return "⚠️ Önce fotoğraf yükleyip analiz edin."
        if d["saved"]:
            return f"Bu fotoğraf zaten kaydedildi (#{d['saved']})."
        try:
            item = self.wardrobe.add_item(d["data"], category, name=(name or "").strip() or None,
                                          primary_color=color, pattern=pattern, styles=list(styles or []),
                                          warmth=warmth, formality=formality, analysis=d["analysis"])
        except ValueError as e:
            return f"⚠️ {e}"
        d["saved"] = item.id
        return f"✅ #{item.id} {html.escape(item.name)} gardıroba eklendi."

    @_locked
    def wardrobe_html(self, slot: str | None = None) -> str:
        return render_wardrobe(self.wardrobe.list_items(slot=slot or None), self.wardrobe)

    @_locked
    def wardrobe_summary(self) -> str:
        from .taxonomy import SLOT_TR
        s = self.wardrobe.summary()
        return " · ".join(f"{SLOT_TR[k]}: {v}" for k, v in s.items()) or "Gardırop boş"

    @_locked
    def item_choices(self) -> list[tuple[str, int]]:
        return [(f"#{it.id} · {it.name}", it.id) for it in self.wardrobe.list_items()]

    @_locked
    def wearable_choices(self) -> list[tuple[str, int]]:
        """'Kendi kombinimi giydim' için: kıyafetler + aksesuarlar."""
        return [(f"{it.category_tr} · {it.name}", it.id) for it in self.wardrobe.list_items() if it.slot != "other"]

    @_locked
    def item_fields(self, item_id) -> dict | None:
        it = self.wardrobe.get(int(item_id)) if item_id not in (None, "") else None
        if it is None:
            return None
        return {"name": it.name, "category": it.category, "color": it.primary_color, "pattern": it.pattern,
                "styles": list(it.styles), "warmth": it.warmth, "formality": it.formality,
                **self._details(it)}

    def _details(self, it) -> dict:
        """Kesim, boy, kalıp, kumaş: elle seçilenler ve otomatik tahminin adı (düzenleme formu için)."""
        self.wardrobe.ensure_traits([it])
        user = dict(it.traits["user"])
        it.traits = {**it.traits, "user": {}}
        return {"details": user, "detected": G.known(it)}

    @staticmethod
    def detail_choices(category: str) -> list[dict]:
        """Bu türde seçilebilecek ayrıntı alanları: [{"field", "label", "options": [(ad, değer)]}]"""
        return [{"field": f, "label": G.FIELD_TR[f], "options": [(G.label(f, k), k) for k in keys]}
                for f, keys in G.options_for(category).items()]

    @_locked
    def update_item(self, item_id, name=None, category=None, color=None, pattern=None, styles=None,
                    warmth=None, formality=None, details: dict | None = None) -> str:
        it = self.wardrobe.get(int(item_id)) if item_id not in (None, "") else None
        if it is None:
            return "⚠️ Önce bir parça seçin."
        fields = {"name": (name or "").strip() or it.name, "warmth": int(warmth), "formality": int(formality)}
        if category and category != it.category:
            fields["category"] = category
        if color and color != it.primary_color:
            fields["primary_color"] = color
        if pattern and pattern != it.pattern:
            fields["pattern"] = pattern
        if styles is not None and list(styles) != list(it.styles):
            fields["styles"] = [s for s in styles if s in STYLES]
        it = self.wardrobe.update_item(it.id, **fields)
        if details is not None:
            it = self.wardrobe.set_details(it.id, details)
        return f"✏️ #{it.id} güncellendi: {html.escape(it.name)}, {it.category_tr}, {it.primary_color}"

    @_locked
    def delete_item(self, item_id, hard: bool = False, confirm: bool = False) -> str:
        if item_id in (None, ""):
            return "⚠️ Önce bir parça seçin."
        if hard and not confirm:
            return "Kalıcı silme için önce onay kutusunu işaretleyin."
        try:
            self.wardrobe.delete_item(int(item_id), hard=hard)
        except KeyError as e:
            return f"⚠️ {e}"
        return (f"❌ #{item_id} kalıcı olarak silindi." if hard
                else f"🗑️ #{item_id} gardıroptan kaldırıldı (geçmiş korunuyor).")

    # ================================================================ geçmiş / favoriler / istatistik
    @_locked
    def history_entries(self, days: int = 30) -> list[dict]:
        today = dt.date.today()                 # ileri tarihe planlananlar da görünsün (silinebilsin)
        log = self.hist.wear_log(start=today - dt.timedelta(days=int(days)), end=today + dt.timedelta(days=16))
        self._wear = {e["id"]: e for e in log}
        return log

    @_locked
    def history_html(self, days: int = 30) -> str:
        return render_history(self.history_entries(days), self.wardrobe)

    @_locked
    def history_choices(self) -> list[tuple[str, int]]:
        return [(f"#{e['id']} · {e['date']} · " + ", ".join(it.name for it in e["items"]), e["id"])
                for e in self._wear.values()]

    @_locked
    def delete_wear(self, wear_id) -> str:
        if wear_id in (None, ""):
            return "⚠️ Önce bir kayıt seçin."
        try:
            self.hist.delete_wear(int(wear_id))
        except KeyError as e:
            return f"⚠️ {e}"
        self._wear.pop(int(wear_id), None)
        return f"🗑️ #{wear_id} silindi."

    @_locked
    def wear_manual(self, item_ids, date=None) -> str:
        items = [self.wardrobe.get(int(i)) for i in item_ids or []]
        items = [it for it in items if it is not None]
        try:
            self.rec.mark_worn(items, _as_date(date))
        except ValueError as e:
            return f"⚠️ {e}"
        return f"✅ Kaydedildi: {len(items)} parça, {_as_date(date):%d.%m.%Y}."

    @_locked
    def favorites_html(self) -> str:
        return render_favorites(self.hist.favorites(), self.wardrobe)

    @_locked
    def favorite_choices(self) -> list[tuple[str, int]]:
        return [(f"#{f['outfit_id']} · {f['note'] or ''} · " + ", ".join(it.name for it in f["items"]),
                 f["outfit_id"]) for f in self.hist.favorites()]

    @_locked
    def set_favorite_note(self, outfit_id, note: str) -> str:
        if outfit_id in (None, ""):
            return "⚠️ Önce bir favori seçin."
        self.hist.add_favorite(int(outfit_id), note=note)
        return "📝 Not kaydedildi."

    @_locked
    def remove_favorite(self, outfit_id) -> str:
        if outfit_id in (None, ""):
            return "⚠️ Önce bir favori seçin."
        self.hist.remove_favorite(int(outfit_id))
        return "Favorilerden çıkarıldı."

    @_locked
    def stats_html(self, days: int = 30) -> str:
        days = int(days)
        return render_stats(self.hist.summary(days=days), self.hist.forgotten_items(days=days), self.wardrobe, days)

    # ================================================================ öğrendiklerim
    @_locked
    def learned_html(self) -> str:
        log = self.learner.log(limit=20)
        return render_learned(self.learner.summary()) + render_feedback_log(log, self.wardrobe)

    @_locked
    def feedback_choices(self) -> list[tuple[str, int]]:
        return [(f"#{e['id']} · {'👍' if e['rating'] > 0 else '👎'} · {e['date']} · "
                 + ", ".join(it.name for it in e["items"]), e["id"]) for e in self.learner.log(limit=100)]

    @_locked
    def delete_feedback(self, feedback_id) -> str:
        if feedback_id in (None, ""):
            return "⚠️ Önce bir geri bildirim seçin."
        try:
            self.learner.delete_feedback(int(feedback_id))
        except KeyError as e:
            return f"⚠️ {e}"
        return f"🗑️ #{feedback_id} silindi; etkisi geri alındı."

    @_locked
    def reset_learned(self, confirm: bool) -> str:
        if not confirm:
            return "Sıfırlamak için önce 'Eminim' kutusunu işaretleyin."
        self.learner.reset()
        return "♻️ Öğrenilenler sıfırlandı (gardırop, geçmiş ve favoriler duruyor)."

    # ================================================================ ayarlar: konum
    @_locked
    def location_label(self) -> str:
        loc = load_location(self.db)
        return loc.label if loc else "ayarlanmadı"

    @_locked
    def has_location(self) -> bool:
        return load_location(self.db) is not None

    @_locked
    def search_city(self, name: str) -> tuple[list[tuple[str, int]], str]:
        try:
            self._found = self.weather.search_city(name or "")
        except (WeatherError, OSError) as e:
            self._found = []
            return [], f"⚠️ Şehir aranamadı: {html.escape(str(e))}."
        choices = [(f"{l.label}  ({l.latitude:.2f}, {l.longitude:.2f})", i) for i, l in enumerate(self._found)]
        return choices, (f"{len(choices)} sonuç bulundu" if choices else "Sonuç yok, farklı yazmayı deneyin.")

    @_locked
    def save_location(self, index) -> str:
        try:
            loc = self._found[int(index)]
        except (TypeError, ValueError, IndexError):
            return "⚠️ Önce şehir arayıp listeden seçin."
        save_location(self.db, loc)
        return f"✅ Kaydedildi: <b>{html.escape(loc.label)}</b>"

    # ================================================================ ayarlar: tekrar önleme
    @_locked
    def repeat_prefs(self) -> RepeatPrefs:
        return self.rec.repeat_prefs

    @staticmethod
    def repeat_level_choices() -> list[tuple[str, str]]:
        return [(v, k) for k, v in REPEAT_LEVEL_TR.items()]

    @_locked
    def save_repeat_prefs(self, outfit_days, strict, item_level, favorite_days) -> str:
        prefs = RepeatPrefs(outfit_days=int(outfit_days), strict=bool(strict), item_level=item_level,
                            favorite_days=int(favorite_days))
        prefs.save(self.db)
        return f"✅ Kaydedildi: {prefs.describe_tr()}"

    # ================================================================ ayarlar: takvim
    @_locked
    def calendar_status(self) -> tuple[str, str]:
        """(durum HTML'i, seçili kaynak: none | google | ical)"""
        av = self.cal.available()
        auth = self.cal_auth
        if av["google"]:
            since = ((auth.connected_at() if auth else None) or "")[:16].replace("T", " ")
            google = f"✅ bağlı ({since})" if since else "✅ bağlı"
        elif auth is not None and auth.configured:
            google = "bağlı değil"
        elif self.web:
            google = "❌ bu sitede henüz etkin değil (yönetici ayarı)"
        else:
            google = "❌ Secrets'ta GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET yok"
        if self.web:
            ical = "✅ adres kayıtlı" if av["ical"] else "❌ adres girilmedi"
        else:
            ical = "✅ Secrets'ta var" if av["ical"] else "❌ Secrets'ta KOMBIN_ICAL_URL yok"
        used = SOURCE_TR.get(self.cal.source_name, "yok")
        return (f"Google Takvim: {google}<br>iCal: {ical}<br>Kullanılan kaynak: <b>{used}</b>",
                self.cal.source_name or "none")

    @_locked
    def save_calendar_source(self, name: str) -> str:
        name = None if name in (None, "", "none") else name
        if name and not self.cal.available().get(name):
            if name == "google":
                return "⚠️ Önce Google Takvim'e bağlanın (aşağıda)."
            return ("⚠️ Önce iCal gizli adresinizi aşağıya yapıştırıp kaydedin." if self.web
                    else "⚠️ Secrets'a KOMBIN_ICAL_URL ekleyip uygulamayı yeniden başlatın.")
        self.cal.set_source(name)
        return "✅ Kaydedildi." + (" 'Bugün' sekmesinde etkinlikler otomatik okunacak." if name
                                   else " Takvim kullanılmayacak.")

    @_locked
    def set_ical_url(self, url: str) -> str:
        """Web sürümü: iCal gizli adresini kaydeder (boş → siler). Adres hiçbir yerde gösterilmez."""
        url = (url or "").strip()
        if not url:
            self.db.set_setting(ICAL_SETTING, None)
            self.cal.sources["ical"] = None
            if self.cal.source_name == "ical":
                self.cal.set_source(None)
            self.cal.clear_cache()
            return "🗑️ iCal adresi silindi."
        try:
            src = E.ICalSource(url)
        except E.CalendarError as e:
            return f"⚠️ {html.escape(str(e))}"
        self.db.set_setting(ICAL_SETTING, url)
        self.cal.sources["ical"] = src
        self.cal.set_source("ical")
        return "✅ iCal adresi kaydedildi; 'Bugün' sekmesinde etkinlikler otomatik okunacak."

    @_locked
    def google_link(self) -> str:
        if self.cal_auth is None:
            return "⚠️ Google Takvim bu kurulumda kullanılamıyor."
        try:
            url = self.cal_auth.start()
        except E.CalendarError as e:
            return f"⚠️ {html.escape(str(e))}"
        return (f'<a href="{html.escape(url)}" target="_blank" rel="noopener">👉 Google izin sayfasını aç</a> '
                "(yeni sekmede açılır). İzin verdikten sonra adres çubuğundaki adresi aşağıya yapıştırın.")

    @_locked
    def google_finish(self, response: str) -> str:
        if self.cal_auth is None:
            return "⚠️ Google Takvim bu kurulumda kullanılamıyor."
        try:
            self.cal_auth.finish(response or "")
        except E.CalendarError as e:
            return f"⚠️ {html.escape(str(e))}"
        self.cal.set_source("google")
        return "✅ Google Takvim bağlandı (yalnızca okuma izni). 'Bugün' sekmesinde etkinlikler otomatik okunacak."

    @_locked
    def google_disconnect(self, confirm: bool) -> str:
        if not confirm:
            return "Kaldırmak için önce 'Eminim' kutusunu işaretleyin."
        if self.cal_auth is None or not self.cal_auth.connected:
            return "Google Takvim zaten bağlı değil."
        revoked = self.cal_auth.disconnect()
        if self.cal.source_name == "google":
            self.cal.set_source(None)
        return ("✅ Bağlantı kaldırıldı ve izin Google tarafında iptal edildi." if revoked else
                "✅ Bağlantı dosyası silindi. Google'a ulaşılamadığı için izni myaccount.google.com → Güvenlik → "
                "Üçüncü taraf erişimi sayfasından da kaldırabilirsiniz.")

    @_locked
    def calendar_today(self) -> tuple[list, str | None]:
        if not self.cal.source_name:
            return [], "Önce bir kaynak seçip kaydedin."
        loc = load_location(self.db)
        self.cal.clear_cache()                       # "Bugünü oku" her zaman takvimin güncel hâlini getirsin
        return self.cal.events_for(dt.date.today(), loc.timezone if loc else None)

    @_locked
    def calendar_today_html(self) -> str:
        events, note = self.calendar_today()
        if not self.cal.source_name:
            return _note(note)
        return render_events(events, dt.date.today(), self.cal.source_name, note)

    # ================================================================ özet
    @_locked
    def status_line(self) -> str:
        s = self.learner.summary()
        src = SOURCE_TR.get(self.cal.source_name, "bağlı değil")
        loc = load_location(self.db)
        return (f"👚 {self.wardrobe_summary()} · 📍 {loc.label if loc else 'konum ayarlanmadı'} · "
                f"🧠 {s['n']} geri bildirim · 🗓️ takvim: {src}")


__all__ = ["KombinApp", "TodayForm", "date_choices", "REASONS"]
