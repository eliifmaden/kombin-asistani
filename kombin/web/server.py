"""FastAPI sunucusu (Aşama 8).

Her uç nokta, Aşama 7'deki `KombinApp` servisinin bir metodunu çağırır; ekran mantığı tek yerde kalır.
Tarayıcı tarafı `static/` altındaki HTML/CSS/JS'dir (çerçevesiz, telefona uygun).

İki kip:
- **Yerel** (Supabase ayarı yoksa): tek kullanıcı, giriş yok, veri `KOMBIN_WEB_DATA` klasöründe.
  Yalnızca kendi bilgisayarınızda kullanın (`127.0.0.1`).
- **Supabase**: kullanıcılar e-posta ile giriş yapar (Supabase Auth). Sunucu her isteğin oturum
  jetonunu Supabase'e doğrulatır; her kullanıcı yalnızca kendi klasörünü görür. Veri özel bir
  Storage kovasında saklanır (bkz. storage.py).

Ortam değişkenleri (hiçbiri koda yazılmaz):
  SUPABASE_URL, SUPABASE_ANON_KEY (tarayıcıya gider, herkese açık anahtar),
  SUPABASE_SERVICE_KEY (yalnızca sunucuda, gizli), KOMBIN_BUCKET (varsayılan "kombin"),
  KOMBIN_PUBLIC_URL (ör. https://kullanici-kombin.hf.space — Google Takvim dönüş adresi için),
  GOOGLE_CLIENT_ID, GOOGLE_CLIENT_SECRET (isteğe bağlı, "Web uygulaması" türü istemci),
  KOMBIN_WEB_DATA (yerel veri klasörü),
  KOMBIN_MODEL_ID (tarayıcıda çalışan görüntü modelinin Hugging Face deposu; yoksa tür elle seçilir),
  KOMBIN_MODEL_DIR (aynı modeli bu sunucudan vermek için yerel klasör — deneme için).

Yapay zekâ: fotoğrafın vektörünü kullanıcının tarayıcısı hesaplar (Fashion-CLIP görüntü kodlayıcısı, ONNX,
Transformers.js); sunucu yalnızca numpy ile tür/desen/stil tahmini yapar. Böylece 512 MB bellekli ücretsiz
sunucular yeterli olur ve torch gerekmez.
"""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import io
import json
import os
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import __version__
from ..app import KombinApp, TodayForm, date_choices
from ..colors import COLOR_NAMES
from ..feedback import REASONS
from ..intents import INTENTS
from ..taxonomy import PATTERNS, SLOT_TR, STYLES, category_choices
from ..ui_html import WEEKDAYS_TR
from . import views as V
from .storage import LocalStore, SupabaseStore, check_user_id

STATIC = Path(__file__).parent / "static"
LOCAL_USER = "local"
MAX_UPLOAD_FILES = 20
MAX_UPLOAD_BYTES = 15 * 1024 * 1024


# ==================================================================== ayarlar
@dataclass
class Settings:
    data_root: Path = Path("kombin_web_data")
    supabase_url: str | None = None
    supabase_anon_key: str | None = None
    supabase_service_key: str | None = None
    bucket: str = "kombin"
    google_client_id: str | None = None
    google_client_secret: str | None = None
    public_url: str | None = None
    # Tarayıcıda çalışan görüntü modeli: Hugging Face model deposu (ör. "kullanici/fashion-clip-vision-onnx")
    # ya da bu sunucudan verilen yerel klasör (tools/export_web_model.py çıktısı, /models/ altında).
    model_id: str | None = None
    model_dir: Path | None = None
    max_users: int = 40

    @property
    def browser_model(self) -> dict | None:
        if self.model_dir:
            return {"id": "kombin-web-model", "local": True}
        return {"id": self.model_id, "local": False} if self.model_id else None

    @property
    def remote(self) -> bool:
        return bool(self.supabase_url and self.supabase_anon_key and self.supabase_service_key)

    @property
    def redirect_uri(self) -> str | None:
        return self.public_url.rstrip("/") + "/api/calendar/google/callback" if self.public_url else None

    @property
    def google_enabled(self) -> bool:
        return bool(self.google_client_id and self.google_client_secret and self.redirect_uri)

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ.get
        return cls(data_root=Path(env("KOMBIN_WEB_DATA", "kombin_web_data")),
                   supabase_url=env("SUPABASE_URL"), supabase_anon_key=env("SUPABASE_ANON_KEY"),
                   supabase_service_key=env("SUPABASE_SERVICE_KEY"), bucket=env("KOMBIN_BUCKET", "kombin"),
                   google_client_id=env("GOOGLE_CLIENT_ID"), google_client_secret=env("GOOGLE_CLIENT_SECRET"),
                   public_url=env("KOMBIN_PUBLIC_URL"), model_id=env("KOMBIN_MODEL_ID"),
                   model_dir=Path(env("KOMBIN_MODEL_DIR")) if env("KOMBIN_MODEL_DIR") else None)


# ==================================================================== oturum doğrulama
class SupabaseAuth:
    """Tarayıcının gönderdiği oturum jetonunu Supabase'e sorar (GET /auth/v1/user). Sonuç kısa süre önbelleklenir;
    jetonun kendisi değil, özeti (SHA-256) saklanır."""

    def __init__(self, url: str, anon_key: str, session=None, ttl: int = 300):
        self.url = url.rstrip("/") + "/auth/v1/user"
        self.anon_key = anon_key
        self.ttl = ttl
        if session is None:
            import requests
            session = requests.Session()
        self.session = session
        self._cache: dict[str, tuple[str, float]] = {}

    def user_id(self, token: str) -> str | None:
        key = hashlib.sha256(token.encode()).hexdigest()
        hit = self._cache.get(key)
        if hit and hit[1] > time.time():
            return hit[0]
        try:
            r = self.session.get(self.url, headers={"apikey": self.anon_key, "Authorization": f"Bearer {token}"},
                                 timeout=10)
        except Exception:
            return None
        if r.status_code != 200:
            return None
        uid = (r.json() or {}).get("id")
        try:
            uid = check_user_id(str(uid))
        except ValueError:
            return None
        if len(self._cache) > 5000:
            self._cache.clear()
        self._cache[key] = (uid, time.time() + self.ttl)
        return uid


# ==================================================================== yapay zekâ modeli
class LockedTagger:
    """Tek model, birden çok kullanıcı: çağrılar sırayla yapılır."""

    def __init__(self, tagger):
        self._t = tagger
        self._lock = threading.Lock()

    def __getattr__(self, name):
        attr = getattr(self._t, name)
        if not callable(attr):
            return attr

        def call(*a, **k):
            with self._lock:
                return attr(*a, **k)
        return call


class ModelHolder:
    """Fotoğraf → vektör işini kullanıcının tarayıcısı yapar (Fashion-CLIP'in görüntü kısmı, ONNX).
    Sunucu yalnızca önceden hesaplanmış etiket vektörleriyle karşılaştırır (numpy; torch gerekmez).

    tagger="auto" → `EmbeddingTagger` (etiket dosyası); None → yapay zekâ yok (tür elle seçilir);
    başka bir nesne (ör. torch'lu `ClothingTagger`) → olduğu gibi, kilitle kullanılır."""

    def __init__(self, tagger="auto"):
        self.tagger = None
        if tagger == "auto":
            try:
                from ..vision import EmbeddingTagger
                tagger = EmbeddingTagger()
            except Exception:              # etiket dosyası yoksa site yine çalışır
                tagger = None
        if tagger is not None:
            self.tagger = LockedTagger(tagger)

    @property
    def accepts_embeddings(self) -> bool:
        return self.tagger is not None and hasattr(self.tagger._t, "analyze_embedding")


# ==================================================================== kullanıcı başına uygulama
class Registry:
    def __init__(self, settings: Settings, store, model: ModelHolder, weather_http=None):
        self.settings = settings
        self.store = store
        self.model = model
        self.weather_http = weather_http
        self._apps: "OrderedDict[str, KombinApp]" = OrderedDict()
        self._lock = threading.Lock()
        self._opening: dict[str, threading.Lock] = {}
        self.pending_google: dict[str, str] = {}      # OAuth state → kullanıcı

    def get(self, uid: str) -> KombinApp:
        with self._lock:
            app = self._apps.get(uid)
            if app is not None:
                self._apps.move_to_end(uid)
            opening = self._opening.setdefault(uid, threading.Lock())
        if app is None:
            with opening:                                  # aynı kullanıcıyı iki kez açma
                with self._lock:
                    app = self._apps.get(uid)
                if app is None:
                    app = self._open(uid)
        app.wardrobe.tagger = self.model.tagger
        return app

    def _open(self, uid: str) -> KombinApp:
        self.store.pull(uid)
        s = self.settings
        app = KombinApp.open_user(self.store.user_dir(uid), tagger=self.model.tagger,
                                  google_client_id=s.google_client_id if s.google_enabled else None,
                                  google_client_secret=s.google_client_secret if s.google_enabled else None,
                                  redirect_uri=s.redirect_uri, work_copy=self.store.work_copy(uid),
                                  weather_http=self.weather_http)
        app.wardrobe.fetch_image = lambda rel: self.store.fetch(uid, rel)
        self.store.fetch_rest(uid)
        with self._lock:
            self._apps[uid] = app
            while len(self._apps) > self.settings.max_users:
                old_uid, old = self._apps.popitem(last=False)
                self._close(old_uid, old)
        return app

    def _close(self, uid: str, app: KombinApp) -> None:
        with app._lock:
            app.db.close()
            self.store.forget_pending(uid)         # kapanan hesap için indirme sürmesin
            self.store.push(uid)

    def push(self, uid: str) -> None:
        app = self._apps.get(uid)
        if app is None or not self.store.remote:
            return
        with app._lock:
            self.store.push(uid)

    def forget(self, uid: str) -> None:
        """Kullanıcının tüm verisini siler (yerelde ve Storage'da)."""
        with self._lock:
            app = self._apps.pop(uid, None)
        if app is not None:
            with app._lock:
                app.db.close()
        self.store.forget_pending(uid)
        shutil.rmtree(self.store.user_dir(uid), ignore_errors=True)
        work = self.store.work_copy(uid)
        if work is not None:
            work.unlink(missing_ok=True)
        self.store.delete_all(uid)

    def close_all(self) -> None:
        with self._lock:
            items = list(self._apps.items())
            self._apps.clear()
        for uid, app in items:
            try:
                self._close(uid, app)
            except Exception:
                pass


# ==================================================================== istek gövdeleri
class TodayIn(BaseModel):
    date: str | None = None
    start_hour: int = Field(8, ge=0, le=23)
    end_hour: int = Field(20, ge=0, le=23)
    auto_weather: bool = True
    temperature: float | None = Field(15, ge=-40, le=50)
    unknown_temp: bool = False
    rain: bool = False
    snow: bool = False
    wind_kmh: float = Field(10, ge=0, le=200)
    intents: list[str] = []
    use_calendar: bool = False
    events_text: str = Field("", max_length=2000)
    styles: list[str] = []
    n_per_style: int = Field(1, ge=1, le=3)

    def form(self) -> TodayForm:
        return TodayForm(**self.model_dump())


class ForecastIn(BaseModel):
    date: str | None = None
    data: dict


class TextIn(BaseModel):
    text: str = Field("", max_length=2000)


class IndexIn(BaseModel):
    index: int
    note: str = Field("", max_length=200)


class FeedbackIn(BaseModel):
    rating: int | None = None
    reasons: list[str] = []
    items: list[int] = []
    comment: str = Field("", max_length=500)
    index: int | None = None
    wear_id: int | None = None


class ItemIn(BaseModel):
    name: str = Field("", max_length=80)
    category: str
    color: str | None = None
    pattern: str | None = None
    styles: list[str] = []
    warmth: int = Field(2, ge=0, le=5)
    formality: int = Field(2, ge=0, le=5)
    details: dict[str, str] | None = None         # elle seçilen kesim / boy / kalıp / kumaş


class ManualWearIn(BaseModel):
    items: list[int]
    date: str | None = None


class NoteIn(BaseModel):
    note: str = Field("", max_length=200)


class ConfirmIn(BaseModel):
    confirm: bool = False


class CityIn(BaseModel):
    name: str = Field("", max_length=100)


class RepeatIn(BaseModel):
    outfit_days: int = Field(14, ge=0, le=365)
    strict: bool = False
    item_level: str = "normal"
    favorite_days: int = Field(7, ge=0, le=365)


class SourceIn(BaseModel):
    source: str = "none"


class IcalIn(BaseModel):
    url: str = Field("", max_length=2000)


_choices = V.choices


def _past_dates(days: int = 14) -> list[tuple[str, str]]:
    today = dt.date.today()
    out = []
    for i in range(days + 1):
        d = today - dt.timedelta(days=i)
        prefix = "Bugün" if i == 0 else "Dün" if i == 1 else WEEKDAYS_TR[d.weekday()]
        out.append((f"{prefix} · {d:%d.%m.%Y}", d.isoformat()))
    return out


def _data_url(img) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ==================================================================== uygulama
def create_app(settings: Settings | None = None, tagger="auto", store=None, auth=None,
               weather_http=None) -> FastAPI:
    settings = settings or Settings.from_env()
    if store is None:
        store = (SupabaseStore(settings.supabase_url, settings.supabase_service_key, settings.bucket,
                               cache_root=settings.data_root) if settings.remote else LocalStore(settings.data_root))
    if settings.remote and auth is None:
        auth = SupabaseAuth(settings.supabase_url, settings.supabase_anon_key)
    model = ModelHolder(tagger)
    browser_model = settings.browser_model if model.accepts_embeddings else None
    reg = Registry(settings, store, model, weather_http)

    api = FastAPI(title="Kombin Asistanı", version=__version__, docs_url=None, redoc_url=None)
    api.state.registry = reg
    api.state.settings = settings

    @api.on_event("shutdown")
    def _shutdown():
        reg.close_all()

    @api.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception):
        return JSONResponse({"detail": "Beklenmeyen bir hata oluştu, lütfen tekrar deneyin."}, status_code=500)

    # ------------------------------------------------------------ oturum
    class Ctx:
        def __init__(self, uid: str, app: KombinApp):
            self.uid, self.app = uid, app

    def user_id(request: Request) -> str:
        if not settings.remote:
            return LOCAL_USER
        h = request.headers.get("authorization", "")
        token = h[7:].strip() if h.lower().startswith("bearer ") else ""
        uid = auth.user_id(token) if token else None
        if not uid:
            raise HTTPException(401, "Oturum açmanız gerekiyor.")
        return uid

    def ctx(uid: str = Depends(user_id)) -> Ctx:
        return Ctx(uid, reg.get(uid))

    def saved(c: Ctx, bg: BackgroundTasks):
        """Değişiklikten sonra kullanıcının klasörünü Storage'a yükle (yanıtı bekletmeden)."""
        bg.add_task(reg.push, c.uid)

    def msg(c: Ctx, text: str, **extra) -> dict:
        return {"message": V.plain(text), "ok": V.is_ok(text), **extra}

    # ------------------------------------------------------------ sayfa ve genel bilgiler
    api.mount("/static", StaticFiles(directory=STATIC), name="static")
    if settings.model_dir and browser_model:          # modeli bu sunucudan ver (yerel deneme)
        api.mount(f"/models/{browser_model['id']}", StaticFiles(directory=settings.model_dir), name="models")

    # CSS/JS adresine dosyaların özeti eklenir: güncellemeden sonra tarayıcı eski kopyayı kullanmaz.
    # İkon seti sayfaya gömülür (ayrı istek yok, <use href="#i-..."> ile kullanılır).
    asset_v = hashlib.sha256(b"".join((STATIC / n).read_bytes() for n in ("app.css", "app.js"))).hexdigest()[:10]
    index_html = ((STATIC / "index.html").read_text(encoding="utf-8").replace("__V__", asset_v)
                  .replace("<!--ICONS-->", (STATIC / "icons.svg").read_text(encoding="utf-8")))

    @api.get("/", include_in_schema=False)
    def index():
        return HTMLResponse(index_html, headers={"Cache-Control": "no-cache"})

    @api.get("/api/config")
    def config():
        return {"mode": "supabase" if settings.remote else "local", "version": __version__,
                "supabase_url": settings.supabase_url if settings.remote else None,
                "supabase_anon_key": settings.supabase_anon_key if settings.remote else None,
                "model": browser_model}

    @api.get("/api/health")
    def health():
        return {"ok": True}

    @api.get("/api/meta")
    def meta(c: Ctx = Depends(ctx)):
        a = c.app
        p = a.repeat_prefs()
        return {
            "intents": [{"label": v.tr, "value": k, "help": v.help, "icon": V.INTENT_ICON.get(k, "sparkle")}
                        for k, v in INTENTS.items()],
            "styles": _choices((v[0], k) for k, v in STYLES.items()),
            "categories": _choices(category_choices()),
            "colors": COLOR_NAMES, "patterns": _choices((v[0], k) for k, v in PATTERNS.items()),
            "slots": _choices([("Tümü", "")] + [(v, k) for k, v in SLOT_TR.items()]),
            "reasons": {"1": _choices(a.reason_choices(1)), "-1": _choices(a.reason_choices(-1))},
            "repeat_levels": _choices(a.repeat_level_choices()),
            "repeat": {"outfit_days": p.outfit_days, "strict": p.strict, "item_level": p.item_level,
                       "favorite_days": p.favorite_days, "text": p.describe_tr()},
            "dates": _choices(date_choices()), "past_dates": _choices(_past_dates()),
            "saved_intents": a.saved_intents(), "calendar_enabled": a.calendar_enabled(),
            "location": a.location_label(), "has_location": a.has_location(),
            "google_enabled": settings.google_enabled, "counts": a.wardrobe.summary(),
        }

    @api.get("/api/images/{item_id}")
    def image(item_id: int, c: Ctx = Depends(ctx)):
        """Parçanın fotoğrafı. Zemini tarayıcı siler; sonuç tarayıcı önbelleğinde kalır."""
        with c.app._lock:
            it = c.app.wardrobe.get(item_id)
        path = c.app.wardrobe.image_file(it) if it else None          # kilit dışında: inmesi sürebilir
        if path is None:
            raise HTTPException(404, "Fotoğraf bulunamadı.")
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})

    # ------------------------------------------------------------ bugün
    def today(c: Ctx, body: TodayIn, bg: BackgroundTasks, favorites: bool) -> dict:
        try:
            result = c.app.today(body.form(), favorites)
        except (ValueError, KeyError):
            raise HTTPException(400, "Seçimlerden biri geçersiz.")
        saved(c, bg)
        return V.today(result)

    @api.post("/api/today/recommend")
    def recommend(body: TodayIn, bg: BackgroundTasks, c: Ctx = Depends(ctx)):
        return today(c, body, bg, False)

    @api.post("/api/today/favorites")
    def recommend_favorites(body: TodayIn, bg: BackgroundTasks, c: Ctx = Depends(ctx)):
        return today(c, body, bg, True)

    @api.get("/api/weather/url")
    def weather_url(date: str | None = None, c: Ctx = Depends(ctx)):
        """Tarayıcının doğrudan Open-Meteo'dan alacağı tahminin adresi (gerekmiyorsa null)."""
        try:
            return {"url": c.app.weather_url(date)}
        except ValueError:
            raise HTTPException(400, "Geçersiz tarih.")

    @api.post("/api/weather")
    def weather_store(body: ForecastIn, c: Ctx = Depends(ctx)):
        try:
            return {"ok": c.app.weather_store(body.data, body.date)}
        except ValueError:
            raise HTTPException(400, "Geçersiz tarih.")

    @api.post("/api/today/parse")
    def parse(body: TextIn, c: Ctx = Depends(ctx)):
        found, message = c.app.parse_intents(body.text)
        return {"intents": found, "message": V.plain(message)}

    @api.get("/api/today/intents")
    def saved_intents(date: str | None = None, c: Ctx = Depends(ctx)):
        try:
            return {"intents": c.app.saved_intents(date)}
        except ValueError:
            raise HTTPException(400, "Geçersiz tarih.")

    @api.post("/api/today/worn")
    def worn(body: IndexIn, bg: BackgroundTasks, c: Ctx = Depends(ctx)):
        saved(c, bg)
        return msg(c, c.app.mark_worn(body.index))

    @api.post("/api/today/favorite")
    def favorite(body: IndexIn, bg: BackgroundTasks, c: Ctx = Depends(ctx)):
        saved(c, bg)
        return msg(c, c.app.add_favorite(body.index, body.note))

    @api.get("/api/feedback/pieces")
    def pieces(index: int | None = None, wear_id: int | None = None, c: Ctx = Depends(ctx)):
        return {"pieces": _choices(c.app.piece_choices(index, wear_id))}

    @api.post("/api/feedback")
    def feedback(body: FeedbackIn, bg: BackgroundTasks, c: Ctx = Depends(ctx)):
        saved(c, bg)
        return msg(c, c.app.send_feedback(body.rating, body.reasons, body.items, body.comment,
                                          index=body.index, wear_id=body.wear_id))

    # ------------------------------------------------------------ gardırop
    @api.get("/api/wardrobe")
    def wardrobe(slot: str = "", c: Ctx = Depends(ctx)):
        if slot and slot not in SLOT_TR:
            raise HTTPException(400, "Geçersiz bölüm.")
        with c.app._lock:
            return {"items": V.items(c.app.wardrobe.ensure_traits(c.app.wardrobe.list_items(slot=slot or None))), "counts": c.app.wardrobe.summary()}

    @api.get("/api/items/{item_id}")
    def item(item_id: int, c: Ctx = Depends(ctx)):
        f = c.app.item_fields(item_id)
        if f is None:
            raise HTTPException(404, "Parça bulunamadı.")
        return f

    @api.put("/api/items/{item_id}")
    def update_item(item_id: int, body: ItemIn, bg: BackgroundTasks, c: Ctx = Depends(ctx)):
        saved(c, bg)
        return msg(c, c.app.update_item(item_id, body.name, body.category, body.color, body.pattern,
                                        body.styles, body.warmth, body.formality, details=body.details))

    @api.delete("/api/items/{item_id}")
    def delete_item(item_id: int, bg: BackgroundTasks, hard: bool = False, confirm: bool = False,
                    c: Ctx = Depends(ctx)):
        saved(c, bg)
        return msg(c, c.app.delete_item(item_id, hard=hard, confirm=confirm))

    @api.post("/api/uploads")
    async def upload(files: list[UploadFile] = File(...), embeddings: str = Form(""), c: Ctx = Depends(ctx)):
        """`embeddings`: JSON liste — her fotoğraf için tarayıcının hesapladığı görüntü vektörü ya da null."""
        if len(files) > MAX_UPLOAD_FILES:
            raise HTTPException(400, f"En fazla {MAX_UPLOAD_FILES} fotoğraf seçebilirsiniz.")
        embs = []
        if embeddings and model.accepts_embeddings:
            try:
                raw = json.loads(embeddings) if len(embeddings) < 2_000_000 else []
            except ValueError:
                raw = []
            for v in raw[:len(files)] if isinstance(raw, list) else []:
                ok = isinstance(v, list) and len(v) <= 4096 and all(isinstance(x, (int, float)) for x in v)
                embs.append(v if ok else None)             # bozuk vektör → o fotoğraf yapay zekâsız
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i, f in enumerate(files):
                data = await f.read(MAX_UPLOAD_BYTES + 1)
                if len(data) > MAX_UPLOAD_BYTES:
                    raise HTTPException(400, f"{f.filename}: fotoğraf 15 MB'tan büyük.")
                name = Path((f.filename or "").replace("\\", "/")).name[:80] or f"foto{i + 1}.jpg"
                p = Path(tmp) / f"{i:02d}" / name          # aynı adlı iki fotoğraf çakışmasın
                p.parent.mkdir()
                p.write_bytes(data)
                paths.append(str(p))
            message = c.app.analyze_uploads(paths, embs)
        return {"message": V.plain(message), "drafts": _choices(c.app.draft_choices())}

    @api.get("/api/uploads/{index}")
    def draft(index: int, c: Ctx = Depends(ctx)):
        v = c.app.draft_view(index)
        if v is None:
            raise HTTPException(404, "Fotoğraf bulunamadı.")
        v["image"] = _data_url(v["image"])
        v.pop("info")                                  # Colab için HTML; web `top3` ve `uncertain` kullanır
        return v

    @api.post("/api/uploads/{index}/save")
    def save_draft(index: int, body: ItemIn, bg: BackgroundTasks, c: Ctx = Depends(ctx)):
        text = c.app.save_draft(index, body.name, body.category, body.color, body.pattern, body.styles,
                                body.warmth, body.formality)
        nxt = next((i for i, d in enumerate(c.app.drafts) if not d["saved"]), None)
        saved(c, bg)
        return msg(c, text, drafts=_choices(c.app.draft_choices()), next=nxt)

    @api.get("/api/defaults")
    def defaults(category: str, draft: int | None = None, c: Ctx = Depends(ctx)):
        w, f = c.app.defaults_for(category, draft)
        return {"warmth": w, "formality": f}

    @api.get("/api/details")
    def details(category: str, c: Ctx = Depends(ctx)):
        """Bu türde elle seçilebilecek kesim, boy, kalıp ve kumaş seçenekleri."""
        return {"fields": [{**d, "options": _choices(d["options"])} for d in c.app.detail_choices(category)]}

    # ------------------------------------------------------------ geçmiş, favoriler, istatistik, öğrendiklerim
    @api.get("/api/history")
    def history(days: int = 30, c: Ctx = Depends(ctx)):
        days = max(1, min(days, 730))
        return {"entries": V.history(c.app.history_entries(days))}

    @api.delete("/api/history/{wear_id}")
    def delete_wear(wear_id: int, bg: BackgroundTasks, c: Ctx = Depends(ctx)):
        saved(c, bg)
        return msg(c, c.app.delete_wear(wear_id))

    @api.post("/api/history/manual")
    def manual_wear(body: ManualWearIn, bg: BackgroundTasks, c: Ctx = Depends(ctx)):
        try:
            text = c.app.wear_manual(body.items, body.date)
        except ValueError:
            raise HTTPException(400, "Geçersiz tarih.")
        saved(c, bg)
        return msg(c, text)

    @api.get("/api/favorites")
    def favorites(c: Ctx = Depends(ctx)):
        with c.app._lock:
            return {"favorites": V.favorites(c.app.hist.favorites())}

    @api.put("/api/favorites/{outfit_id}")
    def favorite_note(outfit_id: int, body: NoteIn, bg: BackgroundTasks, c: Ctx = Depends(ctx)):
        saved(c, bg)
        return msg(c, c.app.set_favorite_note(outfit_id, body.note))

    @api.delete("/api/favorites/{outfit_id}")
    def remove_favorite(outfit_id: int, bg: BackgroundTasks, c: Ctx = Depends(ctx)):
        saved(c, bg)
        return msg(c, c.app.remove_favorite(outfit_id))

    @api.get("/api/stats")
    def stats(days: int = 30, c: Ctx = Depends(ctx)):
        days = max(1, min(days, 730))
        with c.app._lock:
            return V.stats(c.app.hist.summary(days=days), c.app.hist.forgotten_items(days=days))

    @api.get("/api/learned")
    def learned(c: Ctx = Depends(ctx)):
        with c.app._lock:
            return V.learned(c.app.learner.summary(), c.app.learner.log(limit=40), REASONS)

    @api.delete("/api/learned/{feedback_id}")
    def delete_feedback(feedback_id: int, bg: BackgroundTasks, c: Ctx = Depends(ctx)):
        saved(c, bg)
        return msg(c, c.app.delete_feedback(feedback_id))

    @api.post("/api/learned/reset")
    def reset_learned(body: ConfirmIn, bg: BackgroundTasks, c: Ctx = Depends(ctx)):
        saved(c, bg)
        return msg(c, c.app.reset_learned(body.confirm))

    # ------------------------------------------------------------ ayarlar
    @api.post("/api/location/search")
    def search_city(body: CityIn, c: Ctx = Depends(ctx)):
        choices, message = c.app.search_city(body.name)
        return {"results": _choices(choices), "message": V.plain(message), "ok": V.is_ok(message)}

    @api.post("/api/location")
    def save_location(body: IndexIn, bg: BackgroundTasks, c: Ctx = Depends(ctx)):
        saved(c, bg)
        return msg(c, c.app.save_location(body.index), location=c.app.location_label())

    @api.put("/api/repeat")
    def save_repeat(body: RepeatIn, bg: BackgroundTasks, c: Ctx = Depends(ctx)):
        if body.item_level not in dict(c.app.repeat_level_choices()).values():
            raise HTTPException(400, "Geçersiz parça hassasiyeti.")
        saved(c, bg)
        return msg(c, c.app.save_repeat_prefs(body.outfit_days, body.strict, body.item_level, body.favorite_days))

    def calendar_payload(c: Ctx, text: str = "") -> dict:
        return {"source": c.app.calendar_status()[1], "message": V.plain(text), "ok": V.is_ok(text),
                "google_enabled": settings.google_enabled,
                "google_connected": bool(c.app.cal_auth and c.app.cal_auth.connected),
                "ical_set": c.app.cal.sources.get("ical") is not None, "enabled": c.app.calendar_enabled()}

    @api.get("/api/calendar")
    def calendar(c: Ctx = Depends(ctx)):
        return calendar_payload(c)

    @api.put("/api/calendar/source")
    def calendar_source(body: SourceIn, bg: BackgroundTasks, c: Ctx = Depends(ctx)):
        if body.source not in ("none", "google", "ical"):
            raise HTTPException(400, "Geçersiz kaynak.")
        saved(c, bg)
        return calendar_payload(c, c.app.save_calendar_source(body.source))

    @api.put("/api/calendar/ical")
    def calendar_ical(body: IcalIn, bg: BackgroundTasks, c: Ctx = Depends(ctx)):
        saved(c, bg)
        return calendar_payload(c, c.app.set_ical_url(body.url))

    @api.post("/api/calendar/google/start")
    def google_start(c: Ctx = Depends(ctx)):
        if not settings.google_enabled or c.app.cal_auth is None:
            return {"url": None, "message": "Google Takvim bu sitede henüz etkin değil; iCal adresini kullanabilirsiniz."}
        with c.app._lock:
            try:
                url = c.app.cal_auth.start()
            except Exception as e:
                return {"url": None, "message": str(e)}
            state = c.app.cal_auth.pending_state
        if len(reg.pending_google) > 1000:
            reg.pending_google.clear()
        reg.pending_google[state] = c.uid
        return {"url": url, "message": ""}

    @api.get("/api/calendar/google/callback", include_in_schema=False)
    def google_callback(request: Request):
        state = request.query_params.get("state", "")
        uid = reg.pending_google.pop(state, None)
        if uid is None:
            text = "Bağlantı isteği bulunamadı ya da süresi doldu; tekrar deneyin."
        else:
            app = reg.get(uid)
            # barındırmada sunucu kendini http:// görür; Google'a kayıtlı https adresiyle kurulur
            text = app.google_finish(f"{settings.redirect_uri}?{request.url.query}")
            reg.push(uid)
        return RedirectResponse("/?" + urlencode({"sekme": "ayarlar", "takvim": V.plain(text)}), status_code=303)

    @api.post("/api/calendar/google/disconnect")
    def google_disconnect(body: ConfirmIn, bg: BackgroundTasks, c: Ctx = Depends(ctx)):
        saved(c, bg)
        return calendar_payload(c, c.app.google_disconnect(body.confirm))

    @api.get("/api/calendar/today")
    def calendar_today(c: Ctx = Depends(ctx)):
        events, note = c.app.calendar_today()
        return {"events": V.events(events), "note": V.plain(note) or None}

    # ------------------------------------------------------------ hesap
    @api.post("/api/account/delete-data")
    def delete_data(body: ConfirmIn, uid: str = Depends(user_id)):
        if not body.confirm:
            return {"message": "Silmek için önce onay kutusunu işaretleyin."}
        reg.forget(uid)
        return {"message": "Tüm verileriniz (gardırop, fotoğraflar, geçmiş, öğrenilenler, takvim bağlantısı) silindi."}

    return api
