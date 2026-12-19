"""Hava durumu entegrasyonu — Open-Meteo (ücretsiz, API anahtarı gerektirmez).

- Geocoding API : şehir adı → koordinat, saat dilimi   (geocoding-api.open-meteo.com)
- Forecast API  : saatlik sıcaklık, hissedilen sıcaklık, yağış olasılığı/miktarı,
                  kar, rüzgâr, hava kodu — 16 güne kadar ileri (api.open-meteo.com)

Kombin için tek bir "tasarım sıcaklığı" hesaplanır: kullanıcının dışarıda olacağı
saatlerdeki hissedilen sıcaklığın ortalaması, soğuk uca doğru ağırlıklandırılarak
(sabah serinliğinde üşümemek için): 0.6 × ortalama + 0.4 × en düşük.

Yanıtlar veritabanında 1 saat önbelleğe alınır; ücretsiz kota (günde ~10.000 istek)
fazlasıyla yeter ve aynı gün tekrar öneri almak anında olur.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass, field
from urllib.parse import urlencode

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY_VARS = ("temperature_2m", "apparent_temperature", "precipitation_probability", "precipitation",
               "snowfall", "weather_code", "wind_speed_10m", "wind_gusts_10m")
OPTIONAL_VARS = ("relative_humidity_2m",)      # eski önbellekte bulunmayabilir
MAX_FORECAST_DAYS = 15
CACHE_TTL_MINUTES = 60
STALE_OK = dt.timedelta(hours=24)    # servis yanıt vermezse bu kadar eski tahmin kullanılabilir

RAIN_PROB_THRESHOLD = 50     # % — bu olasılığın üstünde "yağmurlu gün" say
RAIN_MM_THRESHOLD = 1.0      # mm — ya da toplam yağış bunu geçerse
SNOW_CM_THRESHOLD = 0.2      # cm

# WMO hava kodları → (Türkçe açıklama, simge)
WMO = {
    0: ("açık", "☀️"), 1: ("az bulutlu", "🌤️"), 2: ("parçalı bulutlu", "⛅"), 3: ("kapalı", "☁️"),
    45: ("sisli", "🌫️"), 48: ("kırağılı sis", "🌫️"),
    51: ("hafif çisenti", "🌦️"), 53: ("çisenti", "🌦️"), 55: ("yoğun çisenti", "🌧️"),
    56: ("donan çisenti", "🌧️"), 57: ("yoğun donan çisenti", "🌧️"),
    61: ("hafif yağmurlu", "🌦️"), 63: ("yağmurlu", "🌧️"), 65: ("şiddetli yağmurlu", "🌧️"),
    66: ("donan yağmur", "🌧️"), 67: ("şiddetli donan yağmur", "🌧️"),
    71: ("hafif karlı", "🌨️"), 73: ("karlı", "🌨️"), 75: ("yoğun karlı", "❄️"), 77: ("kar taneli", "🌨️"),
    80: ("hafif sağanak", "🌦️"), 81: ("sağanak", "🌧️"), 82: ("şiddetli sağanak", "⛈️"),
    85: ("kar sağanağı", "🌨️"), 86: ("yoğun kar sağanağı", "❄️"),
    95: ("gök gürültülü fırtına", "⛈️"), 96: ("dolulu fırtına", "⛈️"), 99: ("şiddetli dolulu fırtına", "⛈️"),
}
SNOW_CODES = {71, 73, 75, 77, 85, 86}
COUNTRY_SHORT = {"Türkiye Cumhuriyeti": "Türkiye"}   # Open-Meteo Türkçe'de resmî adı döndürüyor


class WeatherError(Exception):
    """Hava durumu alınamadığında (ağ, kota, geçersiz tarih) fırlatılır."""


def _default_http_get(url: str, params: dict) -> dict:
    import requests
    last = None
    for _ in range(2):  # bir kez yeniden dene
        try:
            r = requests.get(url, params=params, timeout=10)
            if r.status_code == 400:
                raise WeatherError("geçersiz istek")
            if r.status_code == 429:            # ücretsiz kota dolu: yinelemek durumu kötüleştirir
                raise WeatherError("servis şu an yoğun")
            r.raise_for_status()
            return r.json()
        except WeatherError:
            raise
        except Exception as e:  # ağ hatası, zaman aşımı, 5xx
            last = e
    # İstisna metni adres ve koordinat içerir; kullanıcıya gösterilmez, yalnızca zincirde kalır.
    raise WeatherError("servise ulaşılamadı") from last


@dataclass
class Location:
    name: str
    latitude: float
    longitude: float
    country: str = ""
    admin1: str = ""          # il / eyalet
    timezone: str = "auto"

    @property
    def label(self) -> str:
        parts = [self.name]
        if self.admin1 and self.admin1 != self.name:
            parts.append(self.admin1)
        if self.country:
            parts.append(self.country)
        return ", ".join(parts)


@dataclass
class DayWeather:
    date: dt.date
    location: str
    start_hour: int
    end_hour: int
    temp_min: float
    temp_max: float
    feels_min: float
    feels_max: float
    feels_mean: float
    design_temp: float
    precip_prob_max: float
    precip_sum: float
    snow_sum: float
    wind_max: float
    gust_max: float
    code: int
    hourly: list = field(default_factory=list)   # [{hour, temp, feels, prob, code}]
    humidity: float | None = None                # dışarıda olunan saatlerde ortalama bağıl nem (%)

    @property
    def description(self) -> str:
        return WMO.get(self.code, ("bilinmiyor", "🌡️"))[0]

    @property
    def icon(self) -> str:
        return WMO.get(self.code, ("bilinmiyor", "🌡️"))[1]

    @property
    def rain(self) -> bool:
        return (self.precip_prob_max >= RAIN_PROB_THRESHOLD or self.precip_sum >= RAIN_MM_THRESHOLD) and not self.snow

    @property
    def snow(self) -> bool:
        return self.snow_sum >= SNOW_CM_THRESHOLD or self.code in SNOW_CODES

    @property
    def sunny(self) -> bool:
        """Dışarıda olunan saatlerin hepsi açık / az bulutlu (WMO 0-2) → güneş gözlüğü, şapka."""
        return self.code <= 2

    def summary_tr(self) -> str:
        return (f"{self.icon} {self.location} · {self.date:%d.%m.%Y} {self.start_hour:02d}:00–{self.end_hour:02d}:00 · "
                f"{self.description}, hissedilen {self.feels_min:.0f}…{self.feels_max:.0f}°C, "
                f"yağış olasılığı %{self.precip_prob_max:.0f}, rüzgâr {self.wind_max:.0f} km/sa")

    def context_kwargs(self) -> dict:
        """recommender.Context(...) için alanlar."""
        return dict(temperature=round(self.design_temp, 1), rain=self.rain, snow=self.snow,
                    wind_kmh=self.wind_max, temp_min=self.feels_min, temp_max=self.feels_max,
                    precip_prob=self.precip_prob_max, weather_desc=self.description, city=self.location,
                    sunny=self.sunny, humidity=self.humidity, start_hour=self.start_hour)


def summarize_hourly(hourly: dict, date: dt.date, start_hour: int, end_hour: int, location: str) -> DayWeather:
    """Open-Meteo saatlik yanıtını, verilen saat aralığı için günlük özete çevirir."""
    rows = []
    for i, t in enumerate(hourly.get("time", [])):
        ts = dt.datetime.fromisoformat(t)
        if ts.date() != date or not (start_hour <= ts.hour <= end_hour):
            continue
        row = {k: (hourly.get(k) or [None] * (i + 1))[i] for k in HOURLY_VARS + OPTIONAL_VARS}
        if row["temperature_2m"] is None:
            continue
        row["hour"] = ts.hour
        rows.append(row)
    if not rows:
        raise WeatherError(f"{date:%d.%m.%Y} {start_hour}-{end_hour} saatleri için veri yok")

    def col(k, default=0.0):
        return [r[k] if r[k] is not None else default for r in rows]

    temps = col("temperature_2m")
    feels = [r["apparent_temperature"] if r["apparent_temperature"] is not None else r["temperature_2m"] for r in rows]
    feels_mean = sum(feels) / len(feels)
    codes = [int(c) for c in col("weather_code", 0)]
    humid = [r["relative_humidity_2m"] for r in rows if r["relative_humidity_2m"] is not None]
    return DayWeather(
        date=date, location=location, start_hour=start_hour, end_hour=end_hour,
        temp_min=min(temps), temp_max=max(temps),
        feels_min=min(feels), feels_max=max(feels), feels_mean=feels_mean,
        design_temp=0.6 * feels_mean + 0.4 * min(feels),
        precip_prob_max=max(col("precipitation_probability")),
        precip_sum=sum(col("precipitation")), snow_sum=sum(col("snowfall")),
        wind_max=max(col("wind_speed_10m")), gust_max=max(col("wind_gusts_10m")),
        humidity=sum(humid) / len(humid) if humid else None,
        code=max(codes),  # WMO kodlarında büyük sayı ≈ daha şiddetli hava
        hourly=[{"hour": r["hour"], "temp": r["temperature_2m"], "feels": f,
                 "prob": r["precipitation_probability"] or 0, "code": int(r["weather_code"] or 0)}
                for r, f in zip(rows, feels)],
    )


class WeatherClient:
    def __init__(self, db=None, http_get=None, ttl_minutes: int = CACHE_TTL_MINUTES):
        self.db = db
        self.http_get = http_get or _default_http_get
        self.ttl = dt.timedelta(minutes=ttl_minutes)
        self._mem: dict[str, tuple[dt.datetime, dict]] = {}
        if db is not None:
            with db.write() as c:
                c.execute("CREATE TABLE IF NOT EXISTS weather_cache "
                          "(key TEXT PRIMARY KEY, fetched_at TEXT NOT NULL, payload TEXT NOT NULL)")

    # ------------------------------------------------------------ önbellek
    def _cache_get(self, key: str, ttl: dt.timedelta | None = None) -> dict | None:
        now = dt.datetime.now()
        ttl = ttl or self.ttl
        if key in self._mem and now - self._mem[key][0] < ttl:
            return self._mem[key][1]
        if self.db is not None:
            row = self.db.query_one("SELECT fetched_at, payload FROM weather_cache WHERE key = ?", (key,))
            if row and now - dt.datetime.fromisoformat(row["fetched_at"]) < ttl:
                payload = json.loads(row["payload"])
                self._mem[key] = (dt.datetime.fromisoformat(row["fetched_at"]), payload)
                return payload
        return None

    def _cache_put(self, key: str, payload: dict) -> None:
        now = dt.datetime.now()
        self._mem[key] = (now, payload)
        if self.db is not None:
            with self.db.write() as c:
                c.execute("INSERT OR REPLACE INTO weather_cache(key, fetched_at, payload) VALUES (?,?,?)",
                          (key, now.isoformat(timespec="seconds"), json.dumps(payload)))
                c.execute("DELETE FROM weather_cache WHERE fetched_at < ?",
                          ((now - dt.timedelta(days=2)).isoformat(timespec="seconds"),))

    # ------------------------------------------------------------ API
    def search_city(self, name: str, count: int = 5) -> list[Location]:
        name = name.strip()
        if len(name) < 2:
            raise WeatherError("Şehir adı en az 2 harf olmalı")
        data = self.http_get(GEOCODE_URL, {"name": name, "count": count, "language": "tr", "format": "json"})
        return [Location(name=r["name"], latitude=r["latitude"], longitude=r["longitude"],
                         country=COUNTRY_SHORT.get(r.get("country", ""), r.get("country", "")),
                         admin1=r.get("admin1", ""),
                         timezone=r.get("timezone", "auto"))
                for r in data.get("results", []) or []]

    @staticmethod
    def _key(loc: Location, date: dt.date) -> str:
        return f"fc:{loc.latitude:.3f},{loc.longitude:.3f}:{date.isoformat()}"

    @staticmethod
    def _params(loc: Location, date: dt.date) -> dict:
        return {"latitude": loc.latitude, "longitude": loc.longitude, "hourly": ",".join(HOURLY_VARS + OPTIONAL_VARS),
                "timezone": loc.timezone or "auto", "start_date": date.isoformat(), "end_date": date.isoformat()}

    def browser_url(self, loc: Location, date: dt.date) -> str | None:
        """Web sitesi: tahmini kullanıcının tarayıcısının alacağı adres. Barındırma sunucusunun IP'si başka
        sitelerle ortak olduğundan ücretsiz kota orada sık doluyor. Önbellekte taze veri varsa None."""
        days = (date - dt.date.today()).days
        if not -60 <= days <= MAX_FORECAST_DAYS or self._cache_get(self._key(loc, date)) is not None:
            return None
        return f"{FORECAST_URL}?{urlencode(self._params(loc, date))}"

    def store_forecast(self, loc: Location, date: dt.date, data: dict) -> None:
        """Tarayıcının getirdiği yanıtı denetleyip önbelleğe koyar (yalnızca o kullanıcının veritabanına)."""
        hourly = data.get("hourly") if isinstance(data, dict) else None
        times = hourly.get("time") if isinstance(hourly, dict) else None
        if not isinstance(times, list) or not 1 <= len(times) <= 48:
            raise WeatherError("beklenmeyen yanıt")
        clean = {"time": [str(t)[:16] for t in times]}
        try:
            if any(dt.datetime.fromisoformat(t).date() != date for t in clean["time"]):
                raise ValueError
            for k in HOURLY_VARS + OPTIONAL_VARS:
                col = hourly.get(k)
                if col is None and k in OPTIONAL_VARS:
                    continue
                if not isinstance(col, list) or len(col) != len(times):
                    raise ValueError
                clean[k] = [None if v is None else float(v) for v in col]
                if any(v is not None and not -1000 < v < 1000 for v in clean[k]):
                    raise ValueError
        except (ValueError, TypeError):
            raise WeatherError("beklenmeyen yanıt") from None
        self._cache_put(self._key(loc, date), {"hourly": clean})

    def forecast_raw(self, loc: Location, date: dt.date) -> dict:
        today = dt.date.today()
        if date > today + dt.timedelta(days=MAX_FORECAST_DAYS):
            raise WeatherError(f"En fazla {MAX_FORECAST_DAYS} gün sonrası için tahmin alınabilir")
        if date < today - dt.timedelta(days=60):
            raise WeatherError("60 günden eski tarihler için tahmin alınamaz")
        key = self._key(loc, date)
        cached = self._cache_get(key)
        if cached is not None:
            return cached
        try:
            data = self.http_get(FORECAST_URL, self._params(loc, date))
            if "hourly" not in data:
                raise WeatherError("beklenmeyen yanıt")
        except WeatherError:
            stale = self._cache_get(key, STALE_OK)       # birkaç saatlik tahmin, mevsim ortalamasından iyidir
            if stale is None:
                raise
            return stale
        self._cache_put(key, data)
        return data

    def day_weather(self, loc: Location, date: dt.date | None = None,
                    start_hour: int = 8, end_hour: int = 20) -> DayWeather:
        date = date or dt.date.today()
        if not (0 <= start_hour <= end_hour <= 23):
            raise WeatherError("Saat aralığı 0-23 arasında ve başlangıç ≤ bitiş olmalı")
        data = self.forecast_raw(loc, date)
        return summarize_hourly(data["hourly"], date, start_hour, end_hour, loc.label)


# ---------------------------------------------------------------- konum ayarı
def save_location(db, loc: Location) -> None:
    db.set_setting("location", asdict(loc))


def load_location(db) -> Location | None:
    d = db.get_setting("location")
    return Location(**d) if d else None


def build_context(weather: WeatherClient, loc: Location | None, date: dt.date | None = None,
                  start_hour: int = 8, end_hour: int = 20, **extra):
    """Hava durumundan Context üretir. Hava alınamazsa mevsim ortalamasına düşer (uygulama çökmez).

    Dönüş: (Context, DayWeather | None)
    """
    from .recommender import Context
    date = date or dt.date.today()
    if loc is None:
        return Context(date=date, weather_note="Konum ayarlanmadı; mevsim ortalaması kullanıldı.", **extra), None
    try:
        dw = weather.day_weather(loc, date, start_hour, end_hour)
    except WeatherError:
        return Context(date=date, city=loc.label,
                       weather_note="Hava durumu alınamadı; mevsim ortalaması kullanıldı.", **extra), None
    return Context(date=date, **dw.context_kwargs(), **extra), dw
