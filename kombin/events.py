"""Takvim etkinlikleri (Aşama 6).

Günün etkinlikleri okunur, her birinin **türü** çıkarılır ve kombin buna göre hazırlanır:

| Tür                      | Stil    | Etkisi                                                         |
|--------------------------|---------|----------------------------------------------------------------|
| 🎤 İş görüşmesi / sunum  | Klasik  | her zamankinden biraz daha resmî                               |
| 🕊️ Taziye / cenaze       | Klasik  | koyu, sade renkler (canlı renk cezalandırılır)                 |
| 🥂 Davet / düğün / parti | Şık     |                                                                |
| 💼 İş / toplantı         | Klasik  |                                                                |
| 🍷 Akşam yemeği / randevu| Şık     | şık ama biraz daha rahat ("smart casual")                      |
| 🎓 Okul / ders           | Günlük  |                                                                |
| 🥾 Gezi / doğa           | Günlük  | rahat parçalar öne çıkar                                       |
| ☕ Gündelik buluşma      | Günlük  |                                                                |
| 🏃 Spor                  | Spor    | başka etkinlik de varsa "spor kıyafetini yanınıza alın" + ayrı öneri |

Birden fazla etkinlik varsa en "zorlu" olan (iş görüşmesi > düğün > toplantı > …) ana stil olur ve o stilde
2 alternatif, diğer etkinliklerin stillerinde 1'er kombin önerilir. Dışarıda olunan etkinlik saatleri hava
durumu penceresine eklenir (ör. 21:00'deki düğün → akşam serinliği hesaba katılır).

**Tür çıkarımı:** etkinlik başlığı ve konumunda anahtar kelime eşleştirme (Türkçe + İngilizce, Türkçe karaktersiz
yazım da tanınır). Her tür için *güçlü* (2 puan) ve *zayıf* (1 puan) kelimeler var; en yüksek puanlı tür seçilir,
eşitlikte öncelik büyük olan kazanır: "yoga dersi" → spor (yoga güçlü, ders zayıf), "iş yemeği" → iş.
"Yemek" saate bakılarak ayrılır: 19:30 → akşam yemeği, 12:30 → gündelik.

**Kaynaklar** (hepsi salt-okunur):
1. Google Takvim API — OAuth 2.0, yalnızca `calendar.events.readonly` kapsamı, PKCE. İstemci kimliği Colab
   *Secrets* panelinden okunur, kodda yoktur. Token Drive'da kullanıcıya özel dosyada (izin 600), istemci sırrı
   olmadan saklanır. "Bağlantıyı kaldır" → Google tarafında iptal (revoke) + dosya silinir.
2. Google Takvim "iCal biçiminde gizli adres" — kurulum gerektirmez; adres Secrets'ta durur, kaydedilmez.
3. Elle yazma — "09:30 toplantı, 20:00 düğün".

**Veri azaltma:** yalnızca seçilen günün etkinlikleri işlenir; API'den yalnızca başlık / saat / konum / durum
alanları istenir. Başlık ve konum hiçbir yere kaydedilmez — öneri kaydında yalnızca tür ve saat tutulur
(`Event.to_context()`).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .taxonomy import STYLES

DEFAULT_TZ = "Europe/Istanbul"
STYLES_TR = {k: v[0] for k, v in STYLES.items()}


class CalendarError(Exception):
    """Takvim okunamadığında / bağlantı geçersizken fırlatılır."""


# ==================================================================== etkinlik türleri
@dataclass(frozen=True)
class EventKind:
    key: str
    tr: str
    icon: str
    style: str | None           # recommender.STYLES anahtarı; None → stili etkilemez
    priority: int               # birden fazla etkinlikte hangisi ana stil olur
    formality_bias: float = 0.0  # stilin hedef resmiyetine eklenir (0-5 ölçeği)
    comfort: bool = False       # "rahat" amacı gibi rahatlık bileşeni eklenir
    sober: bool = False         # canlı renkler cezalandırılır
    hours: float = 1.0          # bitiş saati yoksa varsayılan süre
    note: str = ""              # açıklamada kullanılan kısa ifade


KINDS: dict[str, EventKind] = {k.key: k for k in [
    EventKind("mulakat", "İş görüşmesi / sunum", "🎤", "klasik", 100, formality_bias=0.4, hours=1.5,
              note="her zamankinden biraz daha resmî"),
    EventKind("taziye", "Taziye / cenaze", "🕊️", "klasik", 95, sober=True, hours=2, note="koyu, sade renkler"),
    EventKind("davet", "Davet / düğün / parti", "🥂", "sik", 90, hours=4),
    EventKind("is", "İş / toplantı", "💼", "klasik", 70, hours=1),
    EventKind("aksam", "Akşam yemeği / randevu", "🍷", "sik", 60, formality_bias=-0.5, hours=2.5,
              note="şık ama biraz daha rahat"),
    EventKind("okul", "Okul / ders", "🎓", "gunluk", 40, hours=2),
    EventKind("gezi", "Gezi / doğa", "🥾", "gunluk", 35, comfort=True, hours=4, note="rahat parçalar"),
    EventKind("gunluk", "Gündelik buluşma", "☕", "gunluk", 30, hours=2),
    EventKind("spor", "Spor", "🏃", "spor", 20, hours=1.5),
    EventKind("diger", "Diğer", "📌", None, 0, hours=1),
]}

# Anahtar kelimeler. Kök eşleşmesi: kelime bu kökle başlıyorsa sayılır ("toplantı" → "toplantısı").
# Türkçe karakterli kökün Türkçe karaktersiz yazımı da otomatik tanınır ("düğün" → "dugun"),
# NO_FOLD'dakiler hariç ("nişan" ≠ "Nisan" ayı).
_STRONG = {
    "mulakat": ("mülakat", "iş görüşme", "interview", "sunum", "presentation", "pitch", "savunma", "jüri"),
    "taziye": ("cenaze", "taziye", "funeral", "mevlit", "mevlüt", "anma töreni"),
    "davet": ("düğün", "nişan", "kına", "nikah", "nikâh", "gala", "davet", "kokteyl", "cocktail", "parti", "party",
              "wedding", "balo", "prom", "mezuniyet", "resepsiyon", "engagement"),
    "is": ("toplantı", "meeting", "ofis", "office", "mesai", "müşteri", "client", "workshop", "konferans",
           "conference", "kurul", "iş yemeğ"),
    "aksam": ("akşam yemeğ", "dinner", "randevu", "restoran", "restaurant"),
    "okul": ("okul", "lecture", "sınav", "exam", "kampüs", "üniversite", "laboratuvar", "seminer", "etüt"),
    "gezi": ("gezi", "piknik", "kamp", "doğa", "hiking", "trekking", "yürüyüş", "trip"),
    "gunluk": ("kahve", "coffee", "alışveriş", "shopping", "sinema", "cinema", "brunch", "kahvaltı", "öğle",
               "lunch", "müze", "konser", "concert", "doktor", "hastane", "kuaför", "berber", "market",
               "dişçi", "diş hekim", "dentist"),
    "spor": ("gym", "spor", "fitness", "antrenman", "idman", "koşu", "running", "yoga", "pilates", "crossfit",
             "yüzme", "havuz", "tenis", "basketbol", "voleybol", "futbol", "halı saha", "bisiklet", "dans",
             "workout", "egzersiz", "maraton", "zumba"),
}
_WEAK = {
    "okul": ("ders", "kurs", "course"),
    "gunluk": ("arkadaş", "buluşma", "film"),
    "aksam": ("yemek", "yemeğ"),           # tek başına "yemek": saate göre akşam ya da gündelik
}
_EXACT = {               # yalnızca kelimenin tamamı eşleşirse (kısa / çok anlamlı kelimeler)
    "is": ("iş", "işe", "işte", "work"),
    "aksam": ("date",),
    "okul": ("class", "lab"),
    "gezi": ("tur", "tour"),
    "spor": ("run",),
}
NO_FOLD = {"nişan"}
_ONLINE = ("zoom", "meet.google", "google meet", "teams", "online", "çevrimiçi", "webinar", "uzaktan", "skype")
DINNER_FROM_HOUR = 16    # "yemek" bu saatten sonraysa akşam yemeği, önceyse gündelik
CHANGE_PRIORITY = 60     # bu öncelikteki (akşam yemeği ve üstü) ikincil etkinlikler için ayrı kombin önerilir

_FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")


def _lower_tr(text: str) -> str:
    """Türkçe küçük harf: "İ" → "i", "I" → "ı" (str.lower() "İ"yi noktalı "i̇" yapar)."""
    return (text or "").replace("İ", "i").replace("I", "ı").lower()


def _fold(text: str) -> str:
    return _lower_tr(text).translate(_FOLD)


def _variants(stem: str) -> set[str]:
    s = _lower_tr(stem)
    return {s} if s in NO_FOLD or s == _fold(s) else {s, _fold(s)}


def _hits(stems, text_lower: str, text_folded: str, tokens: set[str], exact: bool = False) -> int:
    n = 0
    for stem in stems:
        for v in _variants(stem):
            hay_text = text_folded if v.isascii() else text_lower
            if exact:
                if v in tokens:
                    n += 1; break
            elif " " in v:
                if v in hay_text:
                    n += 1; break
            elif any(t.startswith(v) for t in tokens):
                n += 1; break
    return n


def infer_kind(title: str, location: str = "", start: dt.datetime | None = None) -> str:
    """Etkinlik başlığı ve konumundan türü çıkarır (KINDS anahtarı; tanınmazsa "diger")."""
    text = f"{title or ''} {location or ''}"
    low, folded = _lower_tr(text), _fold(text)
    tokens = set(re.findall(r"\w+", low)) | set(re.findall(r"\w+", folded))
    scores = {}
    for key in KINDS:
        s = 2 * _hits(_STRONG.get(key, ()), low, folded, tokens) \
            + 2 * _hits(_EXACT.get(key, ()), low, folded, tokens, exact=True) \
            + 1 * _hits(_WEAK.get(key, ()), low, folded, tokens)
        if s:
            scores[key] = s
    # "yemek" tek başına: saate göre akşam yemeği ya da gündelik (öğle yemeği)
    if scores.get("aksam") == 1 and start is not None and start.hour < DINNER_FROM_HOUR:
        scores["gunluk"] = scores.pop("aksam")
    if not scores:
        return "diger"
    return max(scores, key=lambda k: (scores[k], KINDS[k].priority))


def is_online(title: str, location: str = "") -> bool:
    text = f"{title or ''} {location or ''}"
    low, folded = _lower_tr(text), _fold(text)
    return any((v in folded if v.isascii() else v in low) for s in _ONLINE for v in _variants(s))


# ==================================================================== etkinlik
@dataclass
class Event:
    title: str
    start: dt.datetime | None = None      # yerel saat (saat dilimsiz); tüm gün ise None
    end: dt.datetime | None = None
    all_day: bool = False
    location: str = ""
    kind: str = ""
    online: bool = False
    source: str = "manuel"

    def __post_init__(self):
        if self.start is None:
            self.all_day = True
        if not self.kind:
            self.kind = infer_kind(self.title, self.location, self.start)
        if self.start is not None and self.end is None:
            end = self.start + dt.timedelta(hours=KINDS[self.kind].hours)
            self.end = min(end, dt.datetime.combine(self.start.date(), dt.time(23, 59)))
        if not self.online:
            self.online = is_online(self.title, self.location)

    @property
    def kind_info(self) -> EventKind:
        return KINDS.get(self.kind, KINDS["diger"])

    @property
    def time_label(self) -> str:
        if self.all_day or self.start is None:
            return "tüm gün"
        return f"{self.start:%H:%M}–{self.end:%H:%M}" if self.end else f"{self.start:%H:%M}"

    def to_context(self) -> dict:
        """Öneri kaydına girecek hâli: başlık ve konum YOK, yalnızca tür ve saat."""
        return {"kind": self.kind, "all_day": self.all_day, "online": self.online,
                "start": None if self.all_day else f"{self.start:%H:%M}",
                "end": None if self.all_day or self.end is None else f"{self.end:%H:%M}"}


def _as_ctx(e) -> dict:
    return e.to_context() if isinstance(e, Event) else dict(e)


def to_context_list(events) -> list[dict]:
    """Context.events için: Event nesneleri başlıksız/konumsuz sözlüklere çevrilir (kayda bunlar girer)."""
    return [_as_ctx(e) for e in (events or [])]


# ==================================================================== gün planı
def _hour(hhmm: str | None) -> float | None:
    if not hhmm:
        return None
    h, m = hhmm.split(":")
    return int(h) + int(m) / 60


@dataclass
class EventPlan:
    """Günün etkinliklerinden kombin motoru için çıkarılan plan."""
    events: list = field(default_factory=list)    # to_context() biçiminde, saate göre sıralı

    @classmethod
    def of(cls, events) -> "EventPlan":
        evs = [_as_ctx(e) for e in (events or [])]
        evs = [e for e in evs if e.get("kind") in KINDS]
        evs.sort(key=lambda e: (not e.get("all_day"), e.get("start") or ""))
        return cls(evs)

    def __bool__(self) -> bool:
        return bool(self.events)

    @property
    def relevant(self) -> list:
        """Stili etkileyen (türü tanınan) etkinlikler, önceliğe göre."""
        evs = [e for e in self.events if KINDS[e["kind"]].style]
        return sorted(evs, key=lambda e: -KINDS[e["kind"]].priority)

    @property
    def primary(self) -> dict | None:
        rel = self.relevant
        return rel[0] if rel else None

    @property
    def styles(self) -> list[str]:
        """Önerilecek stiller: ana etkinliğin stili + kıyafet değiştirmeyi gerektirebilecek diğerleri
        (spor her zaman; iş / akşam yemeği / davet gibi "giyinilen" etkinlikler). Öğle yemeği, ders gibi
        küçük etkinlikler ana kombinle geçilir, ayrı kombin üretmez. En fazla 3 stil."""
        out = []
        for i, e in enumerate(self.relevant):
            k = KINDS[e["kind"]]
            if k.style in out:
                continue
            if i == 0 or k.key == "spor" or k.priority >= CHANGE_PRIORITY:
                out.append(k.style)
        return out[:3]

    def n_for(self, style: str) -> int:
        """Ana etkinliğin stilinde 2, diğerlerinde 1 kombin."""
        return 2 if self.styles and style == self.styles[0] else 1

    def events_for_style(self, style: str) -> list:
        return [e for e in self.relevant if KINDS[e["kind"]].style == style]

    def _lead(self, style: str) -> EventKind | None:
        evs = self.events_for_style(style)
        return KINDS[evs[0]["kind"]] if evs else None

    def formality_bias(self, style: str) -> float:
        lead = self._lead(style)
        return lead.formality_bias if lead else 0.0

    def comfort(self, style: str) -> bool:
        return any(KINDS[e["kind"]].comfort for e in self.events_for_style(style))

    def sober(self, style: str) -> bool:
        return any(KINDS[e["kind"]].sober for e in self.events_for_style(style))

    def intents_for(self, style: str, intents) -> list[str]:
        """Kullanıcının amaçlarına etkinliğin gerektirdiklerini ekler (kayda geçmez, yalnızca puanlamada)."""
        out = list(intents or [])
        if self.comfort(style) and "rahat" not in out:
            out.append("rahat")
        if self.sober(style) and "renkli" in out:
            out.remove("renkli")              # cenazede "renkli" isteği uygulanmaz
        return out

    def hours(self, default: tuple[int, int] = (8, 20)) -> tuple[int, int]:
        """Hava durumu penceresi: dışarıda olunan (online olmayan) etkinlik saatleri eklenir."""
        start, end = default
        for e in self.events:
            if e.get("all_day") or e.get("online") or not e.get("start"):
                continue
            s, f = _hour(e["start"]), _hour(e.get("end")) or _hour(e["start"]) + 1
            start = min(start, int(s))
            end = max(end, min(23, int(f) if f == int(f) else int(f) + 1))
        return start, end

    def summary_tr(self, with_kind: bool = True) -> str:
        parts = []
        for e in self.events:
            k = KINDS[e["kind"]]
            when = "Tüm gün" if e.get("all_day") else e["start"]
            parts.append(f"{when} {k.icon} {k.tr}" + (" (online)" if e.get("online") else ""))
        return " · ".join(parts)

    def label(self, e: dict) -> str:
        k = KINDS[e["kind"]]
        when = "gün boyu" if e.get("all_day") else e["start"]
        return f"{when} {_lower_tr(k.tr)}"


def plan_for(events) -> EventPlan:
    return EventPlan.of(events)


# ==================================================================== elle yazma
_TIME = re.compile(r"(?:saat\s*)?(\d{1,2})[:.](\d{2})(?:\s*[-–]\s*(\d{1,2})[:.](\d{2}))?|saat\s*(\d{1,2})\b",
                   re.IGNORECASE)


def parse_manual(text: str, date: dt.date) -> list[Event]:
    """"09:30 toplantı, 19:30-23:00 düğün; spor 18:00" → etkinlik listesi.
    Saat yazılmayan etkinlik tüm gün sayılır. Ayırıcılar: virgül, noktalı virgül, yeni satır."""
    events = []
    for part in re.split(r"[,;\n]+", text or ""):
        part = part.strip()
        if not part:
            continue
        m = _TIME.search(part)
        start = end = None
        if m:
            if m.group(5):
                h, mi = int(m.group(5)), 0
            else:
                h, mi = int(m.group(1)), int(m.group(2))
            if not (0 <= h <= 23 and 0 <= mi <= 59):
                raise ValueError(f"Geçersiz saat: {m.group(0)!r}")
            start = dt.datetime.combine(date, dt.time(h, mi))
            if m.group(3):
                eh, em = int(m.group(3)), int(m.group(4))
                if not (0 <= eh <= 23 and 0 <= em <= 59):
                    raise ValueError(f"Geçersiz saat: {m.group(0)!r}")
                end = dt.datetime.combine(date, dt.time(eh, em))
                if end <= start:                      # gece yarısını geçiyor → gün sonuna kadar
                    end = dt.datetime.combine(date, dt.time(23, 59))
            title = (part[:m.start()] + " " + part[m.end():]).strip(" -–:")
        else:
            title = part
        events.append(Event(title=title or part, start=start, end=end, source="manuel"))
    return sorted(events, key=lambda e: (not e.all_day, e.start or dt.datetime.min))


# ==================================================================== saat dilimi yardımcıları
def _zone(tz: str | None):
    from zoneinfo import ZoneInfo
    return ZoneInfo(tz if tz and tz != "auto" else DEFAULT_TZ)


def _to_local(value: dt.datetime, tz) -> dt.datetime:
    """Saat dilimli zamanı yerel, saat dilimsiz zamana çevirir (dilimsiz gelen zaten yerel sayılır)."""
    return value.astimezone(tz).replace(tzinfo=None) if value.tzinfo else value


def _clip_to_day(title, start, end, date, all_day, **kw) -> Event | None:
    """Birden fazla güne yayılan etkinliği seçilen güne kırpar; o güne değmiyorsa None."""
    day0 = dt.datetime.combine(date, dt.time.min)
    day1 = day0 + dt.timedelta(days=1)
    if all_day:
        s, e = start, end or (start + dt.timedelta(days=1))   # date nesneleri
        return Event(title=title, start=None, all_day=True, **kw) if s <= date < e else None
    end = end or start + dt.timedelta(hours=1)
    if end <= day0 or start >= day1:
        return None
    s = max(start, day0)
    e = min(end, dt.datetime.combine(date, dt.time(23, 59)))
    return Event(title=title, start=s, end=e, **kw)


# ==================================================================== Google Takvim (OAuth)
SCOPES = ["https://www.googleapis.com/auth/calendar.events.readonly"]
REDIRECT_URI = "http://localhost"    # "Masaüstü uygulaması" istemcisi: izin sonrası tarayıcı buraya yönlenir
AUTH_URI = "https://accounts.google.com/o/oauth2/auth"
TOKEN_URI = "https://oauth2.googleapis.com/token"
REVOKE_URI = "https://oauth2.googleapis.com/revoke"
EVENTS_URL = "https://www.googleapis.com/calendar/v3/calendars/primary/events"
EVENT_FIELDS = "items(summary,location,start,end,status,eventType)"     # veri azaltma: yalnızca bu alanlar
SKIP_EVENT_TYPES = {"focusTime", "outOfOffice", "workingLocation", "birthday"}


def _write_private(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


class GoogleCalendarAuth:
    """Google Takvim'e salt-okunur bağlantı (OAuth 2.0 + PKCE, "Masaüstü uygulaması" istemcisi).

    1) start() → Google onay sayfasının adresi. Kullanıcı açar, kendi hesabıyla izin verir.
    2) Tarayıcı http://localhost/?code=... adresine yönlenir ("siteye ulaşılamıyor" demesi normal);
       kullanıcı adres çubuğundaki adresi kopyalayıp finish()'e verir.
    3) Token dosyaya yazılır (istemci sırrı olmadan, izin 600). Sonraki oturumlarda otomatik yenilenir.
    """

    def __init__(self, token_path: str | Path, client_id: str | None, client_secret: str | None,
                 flow_factory=None, http_post=None, redirect_uri: str = REDIRECT_URI):
        """redirect_uri: Colab'da http://localhost (adres elle yapıştırılır); web uygulamasında
        sunucunun geri dönüş adresi (Aşama 8, Google'da "Web uygulaması" istemcisi)."""
        self.token_path = Path(token_path)
        self.client_id = (client_id or "").strip()
        self.client_secret = (client_secret or "").strip()
        self.redirect_uri = redirect_uri
        self._flow_factory = flow_factory
        self._http_post = http_post
        self._flow = None
        self._state = None

    # ---------------------------------------------------------------- durum
    @property
    def configured(self) -> bool:
        return bool(self.client_id and self.client_secret)

    @property
    def connected(self) -> bool:
        return self.token_path.exists()

    def _client_config(self) -> dict:
        kind = "installed" if self.redirect_uri == REDIRECT_URI else "web"
        return {kind: {"client_id": self.client_id, "client_secret": self.client_secret,
                       "auth_uri": AUTH_URI, "token_uri": TOKEN_URI, "redirect_uris": [self.redirect_uri]}}

    @property
    def pending_state(self) -> str | None:
        """Bekleyen bağlantı isteğinin state değeri (web geri dönüşünü doğru kullanıcıya bağlamak için)."""
        return self._state if self._flow is not None else None

    def _make_flow(self):
        if self._flow_factory:
            return self._flow_factory(self._client_config(), SCOPES, self.redirect_uri)
        from google_auth_oauthlib.flow import Flow
        return Flow.from_client_config(self._client_config(), scopes=SCOPES, redirect_uri=self.redirect_uri,
                                       autogenerate_code_verifier=True)     # PKCE

    # ---------------------------------------------------------------- bağlanma
    def start(self) -> str:
        if not self.configured:
            raise CalendarError("Google istemci kimliği bulunamadı. Colab'da 🔑 Secrets paneline "
                                "GOOGLE_CLIENT_ID ve GOOGLE_CLIENT_SECRET ekleyin (Adım 15'teki rehber).")
        self._flow = self._make_flow()
        url, self._state = self._flow.authorization_url(access_type="offline", prompt="consent")
        return url

    def finish(self, response: str) -> None:
        """response: yönlendirilen adresin tamamı (http://localhost/?state=...&code=...) ya da yalnızca kod."""
        if self._flow is None:
            raise CalendarError("Önce \"Bağlantı adresini oluştur\" düğmesine basın.")
        response = (response or "").strip()
        if not response:
            raise CalendarError("Adres boş.")
        code = response
        if response.startswith("http"):
            q = parse_qs(urlparse(response).query)
            if "error" in q:
                raise CalendarError("Google izni verilmedi (" + q["error"][0] + "). Bağlantı kurulmadı.")
            if q.get("state", [None])[0] != self._state:
                raise CalendarError("Adres bu bağlantı isteğine ait değil (state uyuşmuyor). "
                                    "Yeni bağlantı adresi oluşturup tekrar deneyin.")
            if "code" not in q:
                raise CalendarError("Adreste izin kodu yok; adres çubuğundaki adresin tamamını kopyalayın.")
            code = q["code"][0]
        try:
            self._flow.fetch_token(code=code)
        except Exception as e:
            raise CalendarError(f"Google izin kodunu kabul etmedi ({type(e).__name__}). "
                                "Kod tek kullanımlıktır; yeni bağlantı adresi oluşturup tekrar deneyin.") from e
        creds = self._flow.credentials
        granted = set(getattr(creds, "granted_scopes", None) or getattr(creds, "scopes", None) or SCOPES)
        if not set(SCOPES) <= granted:
            raise CalendarError("Takvim okuma izni verilmedi (onay ekranında kutucuğu işaretleyin).")
        if not getattr(creds, "refresh_token", None):
            raise CalendarError("Google yenileme jetonu vermedi; tekrar bağlanmayı deneyin.")
        self._save(creds)
        self._flow = self._state = None

    def _save(self, creds) -> None:
        expiry = getattr(creds, "expiry", None)
        _write_private(self.token_path, {
            "token": creds.token, "refresh_token": creds.refresh_token, "scopes": SCOPES,
            "expiry": expiry.isoformat() if expiry else None,
            "connected_at": dt.datetime.now().isoformat(timespec="seconds"),
        })

    def _load(self) -> dict:
        try:
            return json.loads(self.token_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise CalendarError("Google Takvim bağlı değil.") from None

    def credentials(self):
        """Geçerli kimlik bilgisi; süresi dolduysa yenilenir ve kaydedilir."""
        from google.oauth2.credentials import Credentials
        from google.auth.transport.requests import Request
        data = self._load()
        if not self.configured:
            raise CalendarError("Google istemci kimliği Secrets'ta yok; bağlantı yenilenemiyor.")
        creds = Credentials(token=data.get("token"), refresh_token=data.get("refresh_token"), token_uri=TOKEN_URI,
                            client_id=self.client_id, client_secret=self.client_secret, scopes=SCOPES)
        if data.get("expiry"):
            creds.expiry = dt.datetime.fromisoformat(data["expiry"]).replace(tzinfo=None)
        if not creds.valid:
            try:
                creds.refresh(Request())
            except Exception as e:
                raise CalendarError("Google Takvim bağlantısı geçersiz (izin geri alınmış olabilir). "
                                    "Adım 15'ten yeniden bağlayın.") from e
            data.update(token=creds.token, expiry=creds.expiry.isoformat() if creds.expiry else None)
            _write_private(self.token_path, data)
        return creds

    def connected_at(self) -> str | None:
        try:
            return self._load().get("connected_at")
        except CalendarError:
            return None

    # ---------------------------------------------------------------- bağlantıyı kesme
    def disconnect(self) -> bool:
        """Google tarafında izni iptal eder ve token dosyasını siler. İptal başarılıysa True."""
        revoked = False
        try:
            data = self._load()
        except CalendarError:
            return False
        tok = data.get("refresh_token") or data.get("token")
        if tok:
            try:
                post = self._http_post or _default_http_post
                status = post(REVOKE_URI, {"token": tok})
                revoked = status == 200
            except Exception:
                revoked = False
        try:
            self.token_path.unlink()
        except FileNotFoundError:
            pass
        return revoked


def _default_http_post(url: str, data: dict) -> int:
    import requests
    r = requests.post(url, data=data, headers={"Content-Type": "application/x-www-form-urlencoded"}, timeout=10)
    return r.status_code


class GoogleCalendarSource:
    name = "google"

    def __init__(self, auth: GoogleCalendarAuth | None = None, http_get=None):
        self.auth = auth
        self._http_get = http_get

    def _get(self, url: str, params: dict) -> dict:
        if self._http_get:
            return self._http_get(url, params)
        from google.auth.transport.requests import AuthorizedSession
        session = AuthorizedSession(self.auth.credentials())
        r = session.get(url, params=params, timeout=15)
        if r.status_code == 403:
            raise CalendarError("Google Takvim API erişimi reddedildi (Cloud projesinde Calendar API "
                                "etkin mi?).")
        if r.status_code >= 400:
            raise CalendarError(f"Google Takvim yanıt vermedi (HTTP {r.status_code}).")
        return r.json()

    def events_for(self, date: dt.date, tz: str | None = None) -> list[Event]:
        zone = _zone(tz)
        day0 = dt.datetime.combine(date, dt.time.min, tzinfo=zone)
        params = {"timeMin": day0.isoformat(), "timeMax": (day0 + dt.timedelta(days=1)).isoformat(),
                  "singleEvents": "true", "orderBy": "startTime", "maxResults": 50,
                  "timeZone": zone.key, "fields": EVENT_FIELDS}
        data = self._get(EVENTS_URL, params)
        out = []
        for it in data.get("items", []) or []:
            if it.get("status") == "cancelled" or it.get("eventType") in SKIP_EVENT_TYPES:
                continue
            s, e = it.get("start", {}), it.get("end", {})
            kw = dict(location=it.get("location", "") or "", source="google")
            title = it.get("summary", "") or ""
            if "date" in s:
                ev = _clip_to_day(title, dt.date.fromisoformat(s["date"]),
                                  dt.date.fromisoformat(e["date"]) if "date" in e else None, date, True, **kw)
            elif "dateTime" in s:
                start = _to_local(_parse_rfc3339(s["dateTime"]), zone)
                end = _to_local(_parse_rfc3339(e["dateTime"]), zone) if "dateTime" in e else None
                ev = _clip_to_day(title, start, end, date, False, **kw)
            else:
                ev = None
            if ev is not None:
                out.append(ev)
        return out


def _parse_rfc3339(value: str) -> dt.datetime:
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))


# ==================================================================== iCal gizli adresi
def _default_http_get_text(url: str) -> str:
    import requests
    r = requests.get(url, timeout=20)
    if r.status_code in (401, 403, 404):
        raise CalendarError("iCal adresi geçersiz ya da sıfırlanmış (Google Takvim ayarlarından yeni adresi alın).")
    r.raise_for_status()
    return r.text


class ICalSource:
    """Google Takvim → Ayarlar → takvim → "iCal biçiminde gizli adres". Adres bir şifre gibidir:
    yalnızca Colab Secrets'ta tutulur, veritabanına / deftere yazılmaz, hata mesajlarında gösterilmez."""
    name = "ical"

    def __init__(self, url: str, http_get_text=None):
        url = (url or "").strip()
        if url.startswith("webcal://"):
            url = "https://" + url[len("webcal://"):]
        if not url.startswith("https://"):
            raise CalendarError("iCal adresi https:// ile başlamalı.")
        self._url = url
        self._get = http_get_text or _default_http_get_text

    def __repr__(self) -> str:                      # adres sızmasın
        return "ICalSource(<gizli adres>)"

    def events_for(self, date: dt.date, tz: str | None = None) -> list[Event]:
        try:
            import icalendar
            import recurring_ical_events
        except ImportError as e:
            raise CalendarError("iCal için paket eksik: !pip install icalendar recurring-ical-events") from e
        zone = _zone(tz)
        try:
            text = self._get(self._url)
        except CalendarError:
            raise
        except Exception as e:
            raise CalendarError(f"iCal takvimi indirilemedi ({type(e).__name__}).") from None
        try:
            cal = icalendar.Calendar.from_ical(text)
        except Exception:
            raise CalendarError("iCal verisi okunamadı (adres bir takvim dosyası döndürmedi).") from None
        # saat dilimi farkları için bir gün öncesi/sonrası da alınır, sonra yerel güne kırpılır
        comps = recurring_ical_events.of(cal).between(date - dt.timedelta(days=1), date + dt.timedelta(days=2))
        out = []
        for c in comps:
            if str(c.get("STATUS", "")).upper() == "CANCELLED":
                continue
            title = str(c.get("SUMMARY", "") or "")
            loc = str(c.get("LOCATION", "") or "")
            s = c.decoded("DTSTART")
            e = c.decoded("DTEND") if c.get("DTEND") is not None else None
            kw = dict(location=loc, source="ical")
            if isinstance(s, dt.datetime):
                start = _to_local(s, zone)
                end = _to_local(e, zone) if isinstance(e, dt.datetime) else None
                ev = _clip_to_day(title, start, end, date, False, **kw)
            else:
                ev = _clip_to_day(title, s, e if isinstance(e, dt.date) else None, date, True, **kw)
            if ev is not None:
                out.append(ev)
        out.sort(key=lambda ev: (not ev.all_day, ev.start or dt.datetime.min))
        return out


# ==================================================================== servis
SETTING_KEY = "calendar_source"          # "google" | "ical" | None — yalnızca seçim saklanır
CACHE_SECONDS = 600


class CalendarService:
    """Seçili kaynaktan günün etkinliklerini okur. Takvim okunamazsa sistem çökmez:
    boş liste + açıklama döner, kombin takvimsiz hazırlanır."""

    def __init__(self, db, google: GoogleCalendarSource | None = None, ical: ICalSource | None = None,
                 missing_notes: dict | None = None):
        """missing_notes: kaynak kullanılamadığında gösterilecek metinler (web sürümü kendi metnini verir)."""
        self.db = db
        self.sources = {"google": google, "ical": ical}
        self._cache: dict = {}
        self.missing_notes = missing_notes or {}

    @property
    def source_name(self) -> str | None:
        name = self.db.get_setting(SETTING_KEY)
        return name if name in self.sources else None

    def set_source(self, name: str | None) -> None:
        if name is not None and name not in self.sources:
            raise ValueError(f"Bilinmeyen takvim kaynağı: {name}")
        self.db.set_setting(SETTING_KEY, name)
        self._cache.clear()

    def available(self) -> dict:
        g = self.sources["google"]
        return {"google": bool(g and g.auth and g.auth.connected), "ical": self.sources["ical"] is not None}

    def events_for(self, date: dt.date, tz: str | None = None) -> tuple[list[Event], str | None]:
        name = self.source_name
        if name is None:
            return [], None
        src = self.sources.get(name)
        if src is None or (name == "google" and not (src.auth and src.auth.connected)):
            if name in self.missing_notes:
                return [], self.missing_notes[name]
            return [], {"google": "Google Takvim bağlı değil (Adım 15).",
                        "ical": "iCal adresi okunamadı: 🔑 Secrets'ta KOMBIN_ICAL_URL var mı ve bu defter için "
                                "'Not defteri erişimi' açık mı? Açtıktan sonra Adım 5'i (ve Adım 16'yı) yeniden "
                                "çalıştırın."}[name]
        key = (name, date.isoformat(), tz)
        hit = self._cache.get(key)
        if hit and time.time() - hit[0] < CACHE_SECONDS:
            return list(hit[1]), None
        try:
            events = src.events_for(date, tz)
        except CalendarError as e:
            return [], f"Takvim okunamadı: {e} Kombin takvimsiz hazırlandı."
        except Exception as e:
            return [], f"Takvim okunamadı ({type(e).__name__}). Kombin takvimsiz hazırlandı."
        self._cache[key] = (time.time(), events)
        return list(events), None

    def clear_cache(self) -> None:
        self._cache.clear()


def secret(name: str) -> str | None:
    """Colab Secrets (🔑) → ortam değişkeni. Değer hiçbir yere yazdırılmaz / kaydedilmez."""
    try:
        from google.colab import userdata
        try:
            val = userdata.get(name)
            if val:
                return val
        except Exception:          # tanımlı değil ya da deftere erişim izni verilmedi
            pass
    except ImportError:
        pass
    return os.environ.get(name) or None
