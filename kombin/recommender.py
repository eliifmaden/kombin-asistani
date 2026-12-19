"""Kombin motoru.

Yöntem: kısıt tabanlı aday üretimi + çok kriterli puanlama + çeşitlendirme.

1) Aday üretimi: Gardıroptaki parçalar bölümlere ayrılır (üst, alt, elbise, dış giyim,
   ayakkabı). Havaya kesinlikle uymayan parçalar elenir (ör. 5°C'de şort). Her stil için
   bölüm başına en uygun K parça seçilir ve kombinasyonlar oluşturulur:
       üst + alt + ayakkabı (+ dış giyim)   veya   elbise + ayakkabı (+ dış giyim)
2) Puanlama (0-1): her kombin için alt puanlar hesaplanır ve ağırlıklı toplanır:
       hava uyumu · stil uyumu · renk uyumu · yenilik (tekrar önleme) · kişisel tercih
3) Çeşitlendirme: seçilen kombinlerle ortak parçası olan adaylar cezalandırılır,
   böylece kullanıcı birbirinin kopyası olmayan alternatifler görür.
4) Aksesuarlar (Aşama 3): kombin seçildikten sonra eklenir — soğukta bere/atkı/eldiven,
   güneşli sıcak havada güneş gözlüğü/şapka, her kombine stile ve renge uyan bir çanta,
   klasik/şık kombinlere bir takı/fular/kemer.

Aşama 2: Context, weather.build_context() ile Open-Meteo'dan doldurulur.
Aşama 3: tekrar önleme kullanıcı tarafından ayarlanabilir (RepeatPrefs), favori kombinler
tercih puanını yükseltir ve "Favorilerimden öner" ile doğrudan önerilebilir.
Aşama 4: günlük giyinme amacı (intents.py) — rahatlık / renklilik bileşenleri eklenir,
stil seçimi daraltılır, "üşümek istemiyorum" kombini daha soğuk havaya göre hazırlar.
Aşama 5: geri bildirimle öğrenme (feedback.py) — kişisel tercih bileşeni öğrenilen modelden
gelir (ağırlığı geri bildirim arttıkça %5 → %25), beğenilmeyen kombin tekrar önerilmez,
"ince/kalın kaldı" kişisel sıcaklık ayarını, "fazla resmi/gündelik" stilin hedef resmiyetini kaydırır.
Stil bilgisi (fashion.py): paça-ayakkabı, hacim, kumaş, desen ve uzunluk kuralları "fashion" bileşenini oluşturur;
parçanın kesimi ve kumaşı görüntü vektöründen tahmin edilir (garments.py). Kurallar yasak değil, sıralama ölçütüdür.
Aşama 6: takvim etkinlikleri (events.py) — kullanıcı stil amacı seçmediyse stiller günün etkinliklerinden gelir
(ana etkinlik 2 alternatif, spor/davet gibi kıyafet değiştirilen diğerleri 1'er); iş görüşmesi biraz daha resmî,
akşam yemeği biraz daha rahat, cenaze sade renkler, gezi rahat parçalar ister. Kayda yalnızca tür ve saat girer.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import asdict, dataclass, field
from itertools import product

import numpy as np

from . import events as E
from . import fashion as FA
from . import intents as I
from .feedback import FAVORITE_PULL, LearnedModel, PreferenceLearner, feature_label
from .colors import color_info, outfit_color_analysis, pair_harmony
from .taxonomy import (BAG_CATEGORIES, COLD_ACCESSORIES, OUTFIT_SLOTS, SEASON_TYPICAL_TEMP, STYLE_ACCESSORIES,
                       STYLE_FORMALITY, STYLES, SUN_ACCESSORIES, season_of)
from .wardrobe import Item

WEIGHTS = {"weather": 0.26, "style": 0.23, "color": 0.16, "fashion": 0.17, "novelty": 0.13, "preference": 0.05}
TOP_K_PER_SLOT = 7
FASHION_CANDIDATES = 400        # stil bilgisi, diğer ölçütlerde öne çıkan bu kadar adaya uygulanır (hız)
OVERLAP_PENALTY = 0.08          # çeşitlilik: zaten seçilmiş kombinle ortak her parça için
OUTER_REQUIRED_BELOW = 14.0     # °C altında dış giyim zorunlu (varsa)
OUTER_FORBIDDEN_ABOVE = 23.0    # °C üstünde dış giyim yok (yağmurluk hariç)
# Kalın dış giyimin üst sınırı (kalınlık → °C). Kalınlık toplamı tutsa bile 22°C'de
# "şort + şişme mont" ya da "elbise + kaban" önerilmesin (gerçek fotoğraflarla bulundu).
OUTER_MAX_TEMP_BY_WARMTH = {5: 15.0, 4: 18.0, 3: 21.0}
MIN_TEMP_FOR_LIGHTEST = 19.0    # °C altında en ince parçalar (şort, sandalet, atlet) yok
# Çeşitlilik hesabında ortak parça ağırlıkları: dış giyim stiller arasında doğal
# olarak paylaşılır (çoğu kişinin tek kışlık montu vardır), o yüzden sayılmaz.
OVERLAP_SLOT_WEIGHT = {"top": 1.0, "bottom": 1.0, "dress": 1.0, "shoes": 0.5, "outer": 0.0}
SLOT_ORDER = {"outer": 0, "top": 1, "dress": 1, "bottom": 2, "shoes": 3}

# Aksesuar kuralları (°C, hissedilen)
COLD_ACCESSORY_BELOW = 8.0      # bunun altında bere + atkı + eldiven
SCARF_BELOW = 13.0              # bunun altında atkı
COLD_ACCESSORY_MAX_TEMP = 16.0  # bunun üstünde kalın aksesuar (warmth ≥ 2) hiç önerilmez
SUN_ACCESSORY_ABOVE = 18.0      # güneşli ve bundan sıcaksa güneş gözlüğü
HAT_ABOVE = 24.0                # güneşli ve bundan sıcaksa şapka (günlük / spor)

ACCESSORY_FASHION = 0.2          # aksesuar seçiminde stil bilgisinin payı (uyarsa +, uymazsa −)

# Favori kombinlerin tercih puanı (Aşama 5'ten beri öğrenilen tercihle birleşir: feedback.FAVORITE_PULL)
PREFERENCE_NEUTRAL = 0.5
PREFERENCE_FAVORITE = 1 - (1 - PREFERENCE_NEUTRAL) * FAVORITE_PULL     # 0.85
LEARNED_AFFINITY_PRESCORE = 0.15    # aday ön elemesinde öğrenilen parça çekiciliğinin payı
LEARNED_NOTE_MIN = 0.12
STYLE_GATE_FULL = 0.6               # en uyumsuz parçanın stil yakınlığı bunun üstündeyse tercih tam etkili
STYLE_GATE_ZERO = 0.3               # bunun altındaysa (ör. spor kombinde kumaş pantolon) hiç etkisi yok
MIN_STYLE_FOR_ALTERNATIVE = 0.4    # stil başına 2. ve 3. öneri en az bu stil uyumunda olmalı
SOBER_WEIGHT = 0.25                 # Aşama 6: taziye/cenaze kombinlerinde "sade renk" bileşeninin ağırlığı
SOBER_VIVID_LIMIT = 1.0             # bu kadar canlı renk/desende sade renk puanı 0 olur
STYLE_WORST_SHARE = 0.35          # stil puanında en uyumsuz parçanın payı (ortalama tek aykırı parçayı gizlemesin)             # açıklamada gösterilecek en küçük öğrenilmiş katkı (logit)


# ==================================================================== tekrar ayarları
REPEAT_LEVELS = {             # parça tekrar hassasiyeti: (bekleme penceresi gün, ceza çarpanı)
    "az": (3, 0.5),
    "normal": (7, 1.0),
    "cok": (14, 1.3),
}
REPEAT_LEVEL_TR = {
    "az": "Az — parçalar sık tekrar edebilir",
    "normal": "Normal",
    "cok": "Çok — aynı parçaları uzun süre tekrar etme",
}


@dataclass
class RepeatPrefs:
    """Kullanıcının tekrar önleme ayarları (settings tablosunda 'repeat_prefs')."""
    outfit_days: int = 14        # aynı kombin bu kadar gün içinde tekrar edilirse cezalandırılır
    strict: bool = False         # True → bu süre içinde giyilen kombin hiç önerilmez (alternatif varsa)
    item_level: str = "normal"   # parça tekrar hassasiyeti: az / normal / cok
    favorite_days: int = 7       # favori kombinler için daha kısa bekleme süresi

    SETTING_KEY = "repeat_prefs"

    def __post_init__(self):
        self.outfit_days = max(0, int(self.outfit_days))
        self.favorite_days = max(0, int(self.favorite_days))
        self.strict = bool(self.strict)
        if self.item_level not in REPEAT_LEVELS:
            raise ValueError(f"item_level şunlardan biri olmalı: {', '.join(REPEAT_LEVELS)}")

    @property
    def item_window(self) -> int:
        return REPEAT_LEVELS[self.item_level][0]

    def item_penalty(self, days: int | None) -> float:
        """Parça kaç gün önce giyildi → tekrar cezası (0-1). Aynı gün 1, sonra üstel azalır."""
        if days is None:
            return 0.0
        window, factor = REPEAT_LEVELS[self.item_level]
        if days <= 0:
            return 1.0
        if days > window:
            return 0.0
        return min(1.0, factor * math.exp(-days / (window / 4)))

    def outfit_window(self, favorite: bool = False) -> int:
        return self.favorite_days if favorite else self.outfit_days

    def outfit_penalty(self, days: int | None, favorite: bool = False) -> float:
        window = self.outfit_window(favorite)
        if days is None or window <= 0:
            return 0.0
        return max(0.0, 1 - days / window)

    def blocked(self, days: int | None, favorite: bool = False) -> bool:
        """Katı modda: kombin bekleme süresi dolmadan önerilmez."""
        return self.strict and days is not None and days < self.outfit_window(favorite)

    def to_dict(self) -> dict:
        return {"outfit_days": self.outfit_days, "strict": self.strict,
                "item_level": self.item_level, "favorite_days": self.favorite_days}

    @classmethod
    def load(cls, db) -> "RepeatPrefs":
        data = db.get_setting(cls.SETTING_KEY) or {}
        try:
            return cls(**{k: v for k, v in data.items() if k in cls().to_dict()})
        except (TypeError, ValueError):
            return cls()

    def save(self, db) -> None:
        db.set_setting(self.SETTING_KEY, self.to_dict())

    def describe_tr(self) -> str:
        mode = "hiç önerilmez" if self.strict else "daha düşük puan alır"
        return (f"Aynı kombin {self.outfit_days} gün içinde {mode} (favoriler: {self.favorite_days} gün). "
                f"Parça tekrar hassasiyeti: {REPEAT_LEVEL_TR[self.item_level]}.")


# ==================================================================== veri yapıları
@dataclass
class Context:
    date: dt.date = field(default_factory=dt.date.today)
    temperature: float | None = None   # hissedilen sıcaklık (°C); None ise mevsim ortalaması
    rain: bool = False
    snow: bool = False
    wind_kmh: float = 0.0
    city: str | None = None
    # Aşama 2 — hava durumu API'sinden gelen ek bilgiler (elle girişte boş kalabilir)
    temp_min: float | None = None      # dışarıda olunan saatlerdeki en düşük hissedilen
    temp_max: float | None = None
    precip_prob: float | None = None   # en yüksek yağış olasılığı (%)
    weather_desc: str | None = None    # "parçalı bulutlu" gibi
    weather_note: str | None = None    # ör. "Hava durumu alınamadı; mevsim ortalaması kullanıldı."
    sunny: bool | None = None          # Aşama 3: güneş gözlüğü / şapka için (None = bilinmiyor)
    humidity: float | None = None      # bağıl nem (%) ve dışarı çıkış saati: kumaş kuralları için
    start_hour: int | None = None
    intents: list = field(default_factory=list)   # Aşama 4: ["rahat", "usumek_istemiyorum", ...]
    personal_offset: float = 0.0                  # Aşama 5: geri bildirimden öğrenilen (°C, + → daha kalın)
    events: list = field(default_factory=list)    # Aşama 6: [{"kind", "start", "end", "all_day", "online"}]
                                                  # (başlık / konum yok — events.Event.to_context())

    def event_plan(self) -> "E.EventPlan":
        return E.plan_for(self.events)

    def total_offset(self) -> float:
        """Giyinme amacı + kişisel ayar: kombin kaç derece daha soğuk havaya göre hazırlanacak."""
        return I.temp_offset(self.intents) + self.personal_offset

    def effective_temperature(self, apply_intents: bool = True) -> tuple[float, bool]:
        """Kombinin hazırlanacağı sıcaklık. "Üşümek istemiyorum" seçiliyse ya da kullanıcı
        geri bildirimlerinde sık "ince kaldı" dediyse birkaç derece düşük.
        apply_intents=False → gerçek sıcaklık (ör. güneş gözlüğü kararı için)."""
        if self.temperature is not None:
            temp, estimated = float(self.temperature), False
        else:
            temp, estimated = SEASON_TYPICAL_TEMP[season_of(self.date)], True
        if apply_intents:
            temp -= self.total_offset()
        return temp, estimated

    @property
    def temp_range(self) -> float:
        if self.temp_min is None or self.temp_max is None:
            return 0.0
        return self.temp_max - self.temp_min

    def to_dict(self) -> dict:
        d = asdict(self)
        d["date"] = self.date.isoformat()
        return d


@dataclass
class Outfit:
    items: list
    style: str
    score: float = 0.0
    components: dict = field(default_factory=dict)
    reasons: list = field(default_factory=list)
    outfit_id: int | None = None
    recommendation_id: int | None = None
    accessories: list = field(default_factory=list)   # Aşama 3: kombinin çekirdeğine dahil değil
    favorite: bool = False
    fashion_style: str | None = None                  # stil bilgisi: "old_money", "smart_casual"... (fashion.py)

    @property
    def signature(self) -> str:
        return outfit_signature(self.items)

    @property
    def by_slot(self) -> dict:
        return {it.slot: it for it in self.items}

    @property
    def style_tr(self) -> str:
        return STYLES[self.style][0]


def outfit_signature(items) -> str:
    """Kombinin kimliği: çekirdek parçaların sıralı kimlikleri (aksesuarlar hariç)."""
    return "-".join(str(i) for i in sorted(it.id for it in items))


def target_warmth(temp_c: float) -> float:
    """Sıcaklığa göre kombinin toplam sıcaklık seviyesi hedefi (parça warmth toplamı)."""
    return float(np.interp(temp_c, [-5, 0, 5, 10, 15, 20, 25, 30], [15, 14, 12.5, 10.5, 8, 6, 4, 2]))


def _gauss(diff: float, sigma: float) -> float:
    return math.exp(-(diff ** 2) / (2 * sigma ** 2))


def _days_ago_penalty(days: int) -> float:
    """Geriye dönük uyumluluk: varsayılan ayarlarla parça tekrar cezası."""
    return RepeatPrefs().item_penalty(days)


class Recommender:
    def __init__(self, db, wardrobe):
        self.db = db
        self.wardrobe = wardrobe
        self.learner = PreferenceLearner(db, wardrobe)     # Aşama 5
        self._views: dict = {}                             # stil bilgisi: parça görünümleri (öneriler arasında saklanır)

    # ================================================================ ayarlar / favoriler
    @property
    def repeat_prefs(self) -> RepeatPrefs:
        return RepeatPrefs.load(self.db)

    def favorite_signatures(self) -> set:
        rows = self.db.query("SELECT o.signature FROM favorites f JOIN outfits o ON o.id = f.outfit_id")
        return {r["signature"] for r in rows}

    # ================================================================ geçmiş
    def _wear_stats(self, ref: dt.date, days: int = 30) -> tuple[dict, dict]:
        """Son `days` gün: parça → kaç gün önce giyildi, kombin imzası → kaç gün önce giyildi."""
        start = (ref - dt.timedelta(days=days)).isoformat()
        rows = self.db.query(
            """SELECT o.signature, o.item_ids, w.worn_date, w.accessory_ids FROM wear_history w
               JOIN outfits o ON o.id = w.outfit_id
               WHERE w.worn_date >= ? AND w.worn_date <= ?""",
            (start, ref.isoformat()),
        )
        item_last, outfit_last = {}, {}
        for r in rows:
            d = (ref - dt.date.fromisoformat(r["worn_date"])).days
            outfit_last[r["signature"]] = min(d, outfit_last.get(r["signature"], 999))
            for iid in json.loads(r["item_ids"]) + json.loads(r["accessory_ids"] or "[]"):
                item_last[iid] = min(d, item_last.get(iid, 999))
        return item_last, outfit_last

    # ================================================================ filtreler
    @staticmethod
    def _weather_ok(item: Item, temp: float, ctx: Context) -> bool:
        if temp < MIN_TEMP_FOR_LIGHTEST and item.warmth <= 0 and item.slot in OUTFIT_SLOTS:
            return False                       # serin havada şort, sandalet, atlet yok
        if temp >= 24 and item.slot in ("top", "bottom") and item.warmth >= 4:
            return False                       # sıcakta kalın kazak yok
        if (ctx.rain or ctx.snow) and item.open_shoe:
            return False                       # yağışta açık ayakkabı yok
        if temp >= 25 and item.slot == "shoes" and item.warmth >= 3:
            return False                       # sıcakta bot yok
        if item.slot == "outer" and temp > OUTER_MAX_TEMP_BY_WARMTH.get(min(item.warmth, 5), OUTER_FORBIDDEN_ABOVE):
            return False                       # ılık havada kalın mont / kaban yok
        if item.slot == "outer" and temp > OUTER_FORBIDDEN_ABOVE:
            rain_shell = (ctx.rain or ctx.snow) and item.waterproof
            cool_morning = (ctx.temp_min is not None and ctx.temp_min - ctx.total_offset() < 16
                            and item.warmth <= 2)
            if not (rain_shell or cool_morning):
                return False
        if item.slot == "accessory" and item.warmth >= 2 and temp > COLD_ACCESSORY_MAX_TEMP:
            return False                       # ılık havada bere / atkı / eldiven yok
        return True

    @staticmethod
    def _style_closeness(item: Item, style: str, bias: float = 0.0) -> float:
        """bias: geri bildirimden öğrenilen resmiyet kayması (Aşama 5)."""
        closeness = _gauss(item.formality - (STYLE_FORMALITY[style] + bias), 1.2)
        return 0.7 * closeness + 0.3 * (1.0 if style in item.styles else 0.0)

    def _item_prescore(self, item: Item, style: str, season: str, item_last: dict,
                       prefs: RepeatPrefs, model: LearnedModel | None = None,
                       plan: "E.EventPlan | None" = None) -> float:
        novelty = 1 - prefs.item_penalty(item_last.get(item.id))
        season_ok = 1.0 if (not item.seasons or season in item.seasons) else 0.5
        bias = (model.formality_bias(style) if model else 0.0) + (plan.formality_bias(style) if plan else 0.0)
        closeness = self._style_closeness(item, style, bias)
        score = 0.55 * closeness + 0.3 * novelty + 0.15 * season_ok
        if model is not None and model.n:
            # sevilen parça ön elemede kaybolmasın — ama yalnızca stile uyduğu ölçüde
            score += LEARNED_AFFINITY_PRESCORE * closeness * model.item_affinity(item)
        return score

    # ================================================================ puanlama
    def _engine(self, ctx: Context) -> "FA.StyleEngine":
        return FA.StyleEngine(ctx, comfort="rahat" in ctx.intents, views=self._views)

    def score_outfit(self, items: list[Item], style: str, ctx: Context, item_last: dict, outfit_last: dict,
                     prefs: RepeatPrefs | None = None, favorites: set | None = None,
                     model: LearnedModel | None = None, plan: "E.EventPlan | None" = None,
                     engine: "FA.StyleEngine | None" = None, fashion: bool = True) -> tuple[float, dict, dict]:
        """fashion=False: stil bilgisi sonradan `apply_fashion` ile eklenecek (adaylar önce hızlıca elenir)."""
        prefs = prefs or RepeatPrefs()
        favorites = favorites or set()
        plan = plan if plan is not None else ctx.event_plan()
        intents = plan.intents_for(style, ctx.intents)       # Aşama 6: gezi → rahat; cenaze → renkli yok
        temp, _ = ctx.effective_temperature()
        info: dict = {}

        # --- hava uyumu
        total_warmth = sum(it.warmth for it in items)
        weather = _gauss(total_warmth - target_warmth(temp), 2.5)
        has_outer = any(it.slot == "outer" for it in items)
        if ctx.rain or ctx.snow:
            if any(it.waterproof for it in items):
                weather = min(1.0, weather + 0.15)
                info["waterproof"] = [it for it in items if it.waterproof]
            else:
                weather *= 0.8
        if ctx.snow:
            shoes = [it for it in items if it.slot == "shoes"]
            if shoes and not shoes[0].waterproof:
                weather *= 0.85                # karda bot tercih edilir
        if ctx.wind_kmh >= 30 and not has_outer:
            weather *= 0.85
        if ctx.temp_range >= 8 and any(it.slot == "outer" and it.warmth <= 3 for it in items):
            weather = min(1.0, weather + 0.05)  # gün içi fark büyük: çıkarılabilir katman avantajlı
        info["total_warmth"] = total_warmth

        # --- stil uyumu: her parça ayrı ayrı stile yakın olmalı (ortalama değil;
        #     aksi hâlde blazer + tişört gibi uç değerler birbirini "dengeler")
        target_f = (STYLE_FORMALITY[style] + (model.formality_bias(style) if model else 0.0)
                    + plan.formality_bias(style))           # Aşama 6: iş görüşmesi +, akşam yemeği −
        closeness = [_gauss(it.formality - target_f, 1.2) for it in items]
        worst = min(closeness)
        per_item = (1 - STYLE_WORST_SHARE) * float(np.mean(closeness)) + STYLE_WORST_SHARE * worst
        tag_match = float(np.mean([1.0 if style in it.styles else 0.0 for it in items]))
        style_score = 0.7 * per_item + 0.3 * tag_match
        info["mean_formality"] = float(np.mean([it.formality for it in items]))

        # --- renk uyumu
        color = outfit_color_analysis([it.primary_color for it in items], [it.pattern for it in items])
        info["color_note"] = color["note"]

        # --- yenilik (tekrar önleme, kullanıcı ayarlarına göre)
        sig = outfit_signature(items)
        favorite = sig in favorites
        outfit_pen = prefs.outfit_penalty(outfit_last.get(sig), favorite)
        item_pens = [prefs.item_penalty(item_last.get(it.id)) for it in items]
        novelty = 1 - 0.6 * outfit_pen - 0.4 * float(np.mean(item_pens))
        info["recent_items"] = [it for it, p in zip(items, item_pens) if p > 0]
        info["outfit_days_ago"] = outfit_last.get(sig)
        info["favorite"] = favorite

        # --- kişisel tercih (Aşama 3: favoriler; Aşama 5: geri bildirimden öğrenilen model)
        if model is not None and model.n:
            # Öğrenilen zevk stili ezmesin: etkisi kombinin stile uyumuyla orantılı. Böylece
            # "etek ve botu seviyor" bilgisi spor kombine topuklu bot koydurmaz, stile uyan
            # adaylar arasında sıralamayı belirler.
            gate = min(1.0, max(0.0, (worst - STYLE_GATE_ZERO) / (STYLE_GATE_FULL - STYLE_GATE_ZERO)))
            preference = PREFERENCE_NEUTRAL + (model.preference(items, favorite) - PREFERENCE_NEUTRAL) * gate
            info["learned"] = model.contributions(items)
            info["liked_before"] = sig in model.liked
            info["disliked"] = sig in model.disliked
        else:
            preference = PREFERENCE_FAVORITE if favorite else PREFERENCE_NEUTRAL

        comps = {"weather": weather, "style": max(0.0, style_score), "color": color["score"], "fashion": FA.NEUTRAL,
                 "novelty": max(0.0, novelty), "preference": preference}
        # --- giyinme amacı (Aşama 4): rahatlık ve renklilik bileşenleri (+ etkinliğin gerektirdikleri)
        if "rahat" in intents:
            comps["comfort"] = I.comfort_score(items)
        if "renkli" in intents:
            comps["colorful"] = I.colorful_score(items)
        info["comfort"] = I.comfort_score(items)
        info["vivid"] = I.vivid_count(items)
        base = dict(WEIGHTS)
        if model is not None:
            base["preference"] = model.preference_weight    # geri bildirim arttıkça %5 → %25
        weights = I.weights_for(base, intents)
        # --- Aşama 6: taziye / cenaze → sade renkler
        if plan.sober(style):
            comps["sober"] = 1.0 - min(1.0, info["vivid"] / SOBER_VIVID_LIMIT)
            weights = {**{k: v * (1 - SOBER_WEIGHT) for k, v in weights.items()}, "sober": SOBER_WEIGHT}
        total = sum(weights[k] * v for k, v in comps.items())
        info["fashion_weight"] = weights["fashion"]
        if fashion:
            total = self.apply_fashion(total, items, style, comps, info, engine or self._engine(ctx))
        return total, comps, info

    @staticmethod
    def apply_fashion(total: float, items, style: str, comps: dict, info: dict, engine: "FA.StyleEngine") -> float:
        """Stil bilgisi bileşenini hesaplar ve toplam puanı günceller."""
        score = engine.evaluate(items, style).score
        total += info["fashion_weight"] * (score - comps["fashion"])
        comps["fashion"] = score
        return total

    # ================================================================ aksesuarlar
    def _pick_accessories(self, items: list[Item], style: str, ctx: Context, accessories: list[Item],
                          item_last: dict, prefs: RepeatPrefs, used: dict,
                          engine: "FA.StyleEngine | None" = None) -> tuple[list[Item], list[str]]:
        """Kombine uygun aksesuarları seçer. `used`: bu öneri turunda kullanılanlar (çeşitlilik)."""
        if not accessories:
            return [], []
        temp, _ = ctx.effective_temperature()
        core_colors = [it.primary_color for it in items]
        engine = engine or self._engine(ctx)

        def score(a: Item) -> float:
            color_fit = float(np.mean([pair_harmony(a.primary_color, c) for c in core_colors]))
            novelty = 1 - prefs.item_penalty(item_last.get(a.id))
            vivid = 0.15 if ("renkli" in ctx.intents and not color_info(a.primary_color).neutral) else 0.0
            return (0.45 * self._style_closeness(a, style) + 0.35 * color_fit + 0.2 * novelty
                    + ACCESSORY_FASHION * engine.accessory_fit(a, items) - 0.15 * used.get(a.id, 0) + vivid)

        def best(categories) -> Item | None:
            pool = [a for a in accessories if a.category in categories]
            return max(pool, key=score) if pool else None

        picked, reasons = [], []
        # 1) Soğuk: bere / atkı / eldiven
        if temp < COLD_ACCESSORY_BELOW or ctx.snow:
            cold = [best((c,)) for c in COLD_ACCESSORIES]
        elif temp < SCARF_BELOW:
            cold = [best(("atki",))]
        else:
            cold = []
        cold = [a for a in cold if a is not None]
        if cold:
            picked += cold
            reasons.append(f"🧣 {temp:.0f}°C için {', '.join(a.category_tr.lower() for a in cold)} eklendi.")
        # 2) Güneş: gözlük, sıcaksa günlük/spor kombine şapka
        real_temp, _ = ctx.effective_temperature(apply_intents=False)
        if ctx.sunny and real_temp >= SUN_ACCESSORY_ABOVE and not (ctx.rain or ctx.snow):
            sun = [best(("gozluk",))]
            if real_temp >= HAT_ABOVE and style in ("gunluk", "spor"):
                sun.append(best(("sapka",)))
            sun = [a for a in sun if a is not None]
            if sun:
                picked += sun
                reasons.append(f"😎 Güneşli hava: {', '.join(a.category_tr.lower() for a in sun)}.")
        # 3) Çanta: her kombine bir tane (spor stilde sırt çantası öne çıkar — resmiyeti düşük)
        bag = best(BAG_CATEGORIES)
        if bag is not None:
            picked.append(bag)
        # 4) Klasik / şık kombine bir tamamlayıcı (takı, fular, kemer)
        if style in ("klasik", "sik"):
            extra = best(STYLE_ACCESSORIES)
            if extra is not None and score(extra) >= 0.45:
                picked.append(extra)
        for a in picked:
            used[a.id] = used.get(a.id, 0) + 1
        return picked, reasons

    # ================================================================ açıklama
    def _explain(self, outfit: Outfit, ctx: Context, info: dict, prefs: RepeatPrefs,
                 model: LearnedModel | None = None) -> list[str]:
        temp, estimated = ctx.effective_temperature()
        c = outfit.components
        reasons = []
        level = "çok iyi" if c["weather"] > 0.85 else "uygun" if c["weather"] > 0.6 else "ideal değil"
        if ctx.weather_desc and ctx.temp_min is not None:
            where = f"{ctx.city.split(',')[0]}: " if ctx.city else ""
            reasons.append(f"🌡️ {where}{ctx.weather_desc}, hissedilen {ctx.temp_min:.0f}…{ctx.temp_max:.0f}°C — "
                           f"kombin {temp:.0f}°C'ye göre ayarlandı, kalınlık dengesi {level}.")
        else:
            src = "mevsim ortalaması (tahmini)" if estimated else "hissedilen"
            reasons.append(f"🌡️ {temp:.0f}°C {src}: kombinin kalınlık dengesi {level}.")
            if ctx.weather_note:
                reasons.append(f"ℹ️ {ctx.weather_note}")
        outer = outfit.by_slot.get("outer")
        if outer is not None and temp < OUTER_REQUIRED_BELOW:
            reasons.append(f"🧥 Hava serin olduğu için {outer.name.lower()} eklendi.")
        if ctx.temp_range >= 8:
            tip = f" Gerekirse {outer.name.lower()} çıkarılabilir." if outer is not None else ""
            reasons.append(f"🧅 Gün içinde {ctx.temp_range:.0f}°C fark var; katmanlı giyinmek iyi olur.{tip}")
        for it in info.get("waterproof", []):
            reasons.append(f"☔ {it.name} yağışa karşı koruyucu.")
        if ctx.precip_prob is not None and ctx.precip_prob >= 40 and not ctx.snow:
            reasons.append(f"☂️ Yağış olasılığı %{ctx.precip_prob:.0f}: şemsiye almayı unutmayın.")
        if ctx.wind_kmh >= 30:
            reasons.append(f"💨 Rüzgârlı bir gün ({ctx.wind_kmh:.0f} km/sa).")
        reasons.append(f"🎯 {outfit.style_tr} stil — ortalama resmiyet {info['mean_formality']:.1f}/5.")
        reasons.extend(Recommender._explain_events(outfit, ctx, info))
        reasons.extend(Recommender._explain_intents(ctx, info, temp))
        reasons.extend(self._explain_learned(outfit, ctx, info, model))
        if c["style"] < 0.45:
            reasons.append(f"ℹ️ Gardırobunuzda {outfit.style_tr.lower()} stile uygun parça az; en yakın seçenek bu.")
        reasons.extend(self._explain_fashion(info))
        reasons.append(f"🎨 {info['color_note']}.")
        if info.get("favorite"):
            reasons.append("⭐ Favori kombinleriniz arasında.")
        recent = info.get("recent_items", [])
        days = info.get("outfit_days_ago")
        if days is not None and days < prefs.outfit_window(info.get("favorite", False)):
            reasons.append(f"🔁 Bu kombini {days} gün önce giydiniz; alternatif azsa tekrar önerildi.")
        elif recent:
            names = ", ".join(it.name.lower() for it in recent)
            reasons.append(f"🔁 {names.capitalize()} yakın zamanda giyildi; yine de en uygun seçenekler arasında.")
        else:
            reasons.append("✨ Bu parçaları son günlerde giymediniz.")
        return reasons

    @staticmethod
    def _explain_fashion(info: dict) -> list[str]:
        """Stil bilgisi: kombinin moda stili, en güçlü uyum nedeni ve giyerken işe yarayacak tek ipucu."""
        v = info.get("verdict")
        if v is None:
            return []
        out = []
        if v.style:
            out.append(f"👗 Bu kombinin tarzı: {FA.style_name(v.style)}.")
        if v.good:
            a, b = v.good["items"]
            out.append(f"🪡 {a.name} ve {b.name}: {v.good['rule']['rule']}")
        if v.tip:
            out.append(f"✂️ İpucu: {v.tip['text']}")
        return out

    @staticmethod
    def _explain_events(outfit: Outfit, ctx: Context, info: dict) -> list[str]:
        """Aşama 6: kombinin hangi etkinlik için hazırlandığı (başlık değil, tür ve saat yazılır)."""
        plan = ctx.event_plan()
        if not plan:
            return []
        out = []
        evs = plan.events_for_style(outfit.style)
        if evs:
            notes = [n for n in dict.fromkeys(E.KINDS[e["kind"]].note for e in evs) if n]
            out.append(f"📅 Takviminize göre: {', '.join(plan.label(e) for e in evs)} için"
                       + (f" — {'; '.join(notes)}." if notes else "."))
            if plan.sober(outfit.style):
                n = info.get("vivid", 0)
                out.append("🖤 Kombinde canlı renk yok." if n == 0
                           else "🖤 Gardırobunuzda bu stilde tamamen sade bir seçenek bulunamadı.")
        elif plan.styles:
            lead = plan.primary
            out.append(f"ℹ️ Takviminizde {plan.label(lead)} var; seçtiğiniz amaca göre "
                       f"{outfit.style_tr.lower()} kombin önerildi.")
        sport = plan.events_for_style("spor")
        if sport and outfit.style != "spor" and "spor" in plan.styles:
            out.append(f"🎒 {plan.label(sport[0]).capitalize()}: spor kıyafetinizi yanınıza alın.")
        return out

    @staticmethod
    def _explain_intents(ctx: Context, info: dict, temp: float) -> list[str]:
        """Aşama 4: seçilen giyinme amaçlarının kombine nasıl yansıdığı."""
        if not ctx.intents:
            return []
        out = [f"🗓️ Bugünkü amacınız: {I.describe(ctx.intents)}."]
        if "usumek_istemiyorum" in ctx.intents:
            raw, _ = ctx.effective_temperature(apply_intents=False)
            out.append(f"🧣 Üşümemeniz için kombin {raw:.0f}°C yerine "
                       f"{raw - I.temp_offset(ctx.intents):.0f}°C'ye göre hazırlandı.")
        if "rahat" in ctx.intents:
            c = info["comfort"] * 5
            out.append(f"😌 Rahatlık {c:.1f}/5" + (" — rahat parçalar seçildi." if c >= 3.5
                       else " — bu stilde gardırobunuzda daha rahat bir seçenek yok."))
        if "renkli" in ctx.intents:
            n = info["vivid"]
            out.append(f"🌈 Kombinde {n:g} canlı renk/desen var." if n >= 1
                       else "🌈 Bu stilde gardırobunuzda renkli parça yok; nötr bir kombin seçildi.")
        return out

    def _explain_learned(self, outfit: Outfit, ctx: Context, info: dict, model: LearnedModel | None) -> list[str]:
        """Aşama 5: geri bildirimlerden öğrenilenlerin bu kombine etkisi."""
        if model is None or not model.n:
            return []
        out = []
        if ctx.personal_offset:
            out.append(f"🧑 Geri bildirimlerinize göre kombinler {abs(ctx.personal_offset):.0f}°C daha "
                       f"{'kalın' if ctx.personal_offset > 0 else 'ince'} hazırlanıyor.")
        bias = model.formality_bias(outfit.style)
        if bias:
            out.append(f"🎯 Geri bildirimlerinize göre {outfit.style_tr.lower()} kombinler biraz daha "
                       f"{'gündelik' if bias < 0 else 'resmî'} seçiliyor.")
        if info.get("liked_before"):
            out.append("👍 Bu kombini daha önce beğendiniz.")
        contrib = {f: v for f, v in info.get("learned", {}).items() if not f.startswith("outfit:")}
        names = {it.id: it for it in outfit.items}

        def labels(sign: int, k: int) -> list[str]:
            """En güçlü k özellik; aynı parçanın hem adı hem türü tekrar etmesin."""
            out_l, cats = [], set()
            for f, v in sorted(contrib.items(), key=lambda x: -sign * x[1]):
                if f == "clip" or sign * v < LEARNED_NOTE_MIN:
                    continue
                kind, _, val = f.partition(":")
                if kind == "category" and val in cats:
                    continue
                if kind == "item" and int(val) in names:
                    cats.add(names[int(val)].category)
                lab = feature_label(f, names)
                if lab not in out_l:
                    out_l.append(lab)
                if len(out_l) == k:
                    break
            return out_l

        good, bad = labels(+1, 3), labels(-1, 2)
        if good:
            out.append("💡 Geri bildirimlerinize göre sevdikleriniz: " + ", ".join(good) + ".")
        if contrib.get("clip", 0) >= 0.3:
            out.append("🖼️ Beğendiğiniz parçalara görsel olarak benziyor.")
        if bad:
            out.append("💡 Daha az sevdiğiniz bir özellik var (" + ", ".join(bad)
                       + "); diğer ölçütlerde öne çıktığı için yine de önerildi.")
        return out

    # ================================================================ ana fonksiyon
    def _usable(self, ctx: Context) -> dict:
        temp, _ = ctx.effective_temperature()
        by_slot: dict[str, list[Item]] = {s: [] for s in (*OUTFIT_SLOTS, "accessory")}
        for it in self.wardrobe.ensure_traits(self.wardrobe.list_items()):      # kesim / kumaş bilgisi eksikse tamamla
            if it.slot in by_slot:
                by_slot[it.slot].append(it)
        usable = {}
        for slot, items in by_slot.items():
            ok = [it for it in items if self._weather_ok(it, temp, ctx)]
            # bölüm boşalırsa elemeyi geri al (dış giyim ve aksesuar hariç: onlar isteğe bağlı)
            usable[slot] = ok if (ok or slot in ("outer", "accessory")) else items
        return usable

    def recommend(self, ctx: Context | None = None, styles: list[str] | None = None,
                  n_per_style: int | None = None, save: bool = True) -> list[Outfit]:
        """Bağlama göre kombin önerir.

        styles verilmezse: giyinme amacında stil varsa (şık/klasik/spor) yalnızca o stiller; amaç yoksa ve
        takvimde etkinlik varsa etkinliklerin stilleri (Aşama 6); hiçbiri yoksa dört stil.
        n_per_style verilmezse: amaçla daraltıldıysa 3; takvimden geldiyse ana etkinlik 2, diğerleri 1; değilse 1.
        """
        ctx = ctx or Context()
        ctx.intents = I.validate(ctx.intents)
        ctx.events = E.to_context_list(ctx.events)          # kayda başlık / konum girmesin
        plan = ctx.event_plan()
        counts: dict[str, int] = {}
        if styles is None and I.style_filter(ctx.intents):
            styles = I.style_filter(ctx.intents)
            counts = {s: n_per_style or 3 for s in styles}
        elif styles is None and plan.styles:
            styles = plan.styles
            counts = {s: n_per_style or plan.n_for(s) for s in styles}
        styles = styles or list(STYLES)
        counts = counts or {s: n_per_style or 1 for s in styles}
        model = self.learner.model()
        ctx.personal_offset = model.temp_offset              # Aşama 5: "ince/kalın kaldı" ayarı
        temp, _ = ctx.effective_temperature()
        season = season_of(ctx.date)
        prefs = self.repeat_prefs
        favorites = self.favorite_signatures()
        item_last, outfit_last = self._wear_stats(ctx.date, days=max(30, prefs.outfit_days))

        usable = self._usable(ctx)
        if not ((usable["top"] and usable["bottom"]) or usable["dress"]):
            raise ValueError("Kombin için gardıropta en az 1 üst + 1 alt ya da 1 elbise olmalı.")
        outer_required = temp < OUTER_REQUIRED_BELOW and bool(usable["outer"])
        engine = self._engine(ctx)

        chosen: list[Outfit] = []
        acc_used: dict = {}
        for style in styles:
            def top_k(slot):
                ranked = sorted(usable[slot],
                                key=lambda it: -self._item_prescore(it, style, season, item_last, prefs, model,
                                                                    plan))
                return ranked[:TOP_K_PER_SLOT]

            tops, bottoms, dresses = top_k("top"), top_k("bottom"), top_k("dress")
            shoes = top_k("shoes") or [None]
            outers = top_k("outer")
            outer_opts = outers if outer_required else [None] + outers

            bases = [[t, b] for t, b in product(tops, bottoms)] + [[d] for d in dresses]
            candidates = []
            for base, sh, ou in product(bases, shoes, outer_opts):
                items = base + [x for x in (sh, ou) if x is not None]
                score, comps, info = self.score_outfit(items, style, ctx, item_last, outfit_last, prefs,
                                                       favorites, model, plan, fashion=False)
                candidates.append((score, items, comps, info))
            # Katı tekrar modu: bekleme süresi dolmamış kombinleri çıkar (başka seçenek varsa)
            if prefs.strict:
                fresh = [c for c in candidates if not prefs.blocked(c[3]["outfit_days_ago"], c[3]["favorite"])]
                candidates = fresh or candidates
            # Aşama 5: beğenilmediği söylenen kombin önerilmez (başka seçenek varsa)
            candidates = [c for c in candidates if not c[3].get("disliked")] or candidates
            candidates.sort(key=lambda c: -c[0])
            # Stil bilgisi: öne çıkan adaylara uygulanır, sonra yeniden sıralanır
            candidates = [(self.apply_fashion(s, its, style, comps, info, engine), its, comps, info)
                          for s, its, comps, info in candidates[:FASHION_CANDIDATES]]
            candidates.sort(key=lambda c: -c[0])

            picked = 0
            chosen_sigs = {o.signature for o in chosen}
            chosen_ids = [set(it.id for it in o.items) for o in chosen]
            # En iyi ~200 aday arasından çeşitliliği gözeterek seç
            pool = candidates[:200]
            while picked < counts[style] and pool:
                def adjusted(c):
                    overlap = max((sum(OVERLAP_SLOT_WEIGHT[it.slot] for it in c[1] if it.id in s)
                                   for s in chosen_ids), default=0)
                    return c[0] - OVERLAP_PENALTY * overlap
                best = max(pool, key=adjusted)
                pool.remove(best)
                score, items, comps, info = best
                sig = outfit_signature(items)
                if sig in chosen_sigs:
                    continue
                if picked > 0 and comps["style"] < MIN_STYLE_FOR_ALTERNATIVE:
                    continue        # ek alternatif o stilde değilse göstermek yerine az sayıda öner
                outfit = self._build_outfit(items, style, score, comps, info, ctx, prefs,
                                            usable["accessory"], item_last, acc_used, model, engine)
                chosen.append(outfit)
                chosen_sigs.add(sig)
                chosen_ids.append({it.id for it in items})
                picked += 1

        if save:
            for o in chosen:
                self._save_recommendation(o, ctx)
        return chosen

    def _build_outfit(self, items, style, score, comps, info, ctx, prefs, accessories, item_last, acc_used,
                      model: LearnedModel | None = None, engine: "FA.StyleEngine | None" = None) -> Outfit:
        engine = engine or self._engine(ctx)
        verdict = info["verdict"] = engine.evaluate(items, style, notes=True)
        outfit = Outfit(items=sorted(items, key=lambda it: SLOT_ORDER[it.slot]), style=style,
                        score=round(score, 4), components={k: round(v, 3) for k, v in comps.items()},
                        favorite=info.get("favorite", False), fashion_style=verdict.style)
        outfit.reasons = self._explain(outfit, ctx, info, prefs, model)
        outfit.accessories, acc_reasons = self._pick_accessories(items, style, ctx, accessories,
                                                                 item_last, prefs, acc_used, engine)
        outfit.reasons[1:1] = acc_reasons      # hava satırından hemen sonra
        return outfit

    def recommend_favorites(self, ctx: Context | None = None, n: int = 3, save: bool = True) -> list[Outfit]:
        """Favori kombinler arasından bugüne (havaya ve tekrar ayarlarına) en uygun olanlar."""
        ctx = ctx or Context()
        ctx.intents = I.validate(ctx.intents)
        ctx.events = E.to_context_list(ctx.events)
        plan = ctx.event_plan()
        style_filter = I.style_filter(ctx.intents) or plan.styles     # Aşama 6: amaç yoksa takvim
        model = self.learner.model()
        ctx.personal_offset = model.temp_offset
        temp, _ = ctx.effective_temperature()
        prefs = self.repeat_prefs
        favorites = self.favorite_signatures()
        item_last, outfit_last = self._wear_stats(ctx.date, days=max(30, prefs.outfit_days))
        usable = self._usable(ctx)
        usable_ids = {it.id for slot in OUTFIT_SLOTS for it in usable[slot]}
        outer_required = temp < OUTER_REQUIRED_BELOW and bool(usable["outer"])

        rows = self.db.query("SELECT o.item_ids FROM favorites f JOIN outfits o ON o.id = f.outfit_id")
        engine = self._engine(ctx)
        scored = []
        for r in rows:
            items = [self.wardrobe.get(i) for i in json.loads(r["item_ids"])]
            if any(it is None or not it.is_active for it in items):
                continue                                   # parçalardan biri silinmiş
            if not all(it.id in usable_ids for it in items):
                continue                                   # bugünkü havaya uymuyor
            if outer_required and not any(it.slot == "outer" for it in items):
                continue
            # kombinin stilini parçaların resmiyetine en yakın stil olarak belirle
            mean_f = float(np.mean([it.formality for it in items]))
            style = min(STYLE_FORMALITY, key=lambda s: abs(STYLE_FORMALITY[s] - mean_f))
            if style_filter and style not in style_filter:
                continue                                   # bugün başka bir stil isteniyor
            score, comps, info = self.score_outfit(items, style, ctx, item_last, outfit_last, prefs, favorites,
                                                   model, plan, engine)
            if prefs.blocked(info["outfit_days_ago"], favorite=True):
                continue
            if info.get("disliked"):
                continue                                   # favoriyken sonradan beğenilmedi
            scored.append((score, items, style, comps, info))
        scored.sort(key=lambda s: -s[0])
        acc_used: dict = {}
        out = [self._build_outfit(items, style, score, comps, info, ctx, prefs, usable["accessory"],
                                  item_last, acc_used, model, engine)
               for score, items, style, comps, info in scored[:n]]
        if save:
            for o in out:
                self._save_recommendation(o, ctx)
        return out

    # ================================================================ kayıt
    def ensure_outfit(self, items: list[Item]) -> int:
        ids = sorted(it.id for it in items)
        sig = "-".join(map(str, ids))
        with self.db.write() as c:
            c.execute("INSERT OR IGNORE INTO outfits(signature, item_ids) VALUES (?, ?)", (sig, json.dumps(ids)))
        return self.db.query_one("SELECT id FROM outfits WHERE signature = ?", (sig,))["id"]

    def _save_recommendation(self, outfit: Outfit, ctx: Context) -> None:
        outfit.outfit_id = self.ensure_outfit(outfit.items)
        with self.db.write() as c:
            cur = c.execute(
                """INSERT INTO recommendations(outfit_id, for_date, style, score, components, context,
                                               explanation, accessory_ids)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (outfit.outfit_id, ctx.date.isoformat(), outfit.style, outfit.score,
                 json.dumps(outfit.components), json.dumps(ctx.to_dict(), ensure_ascii=False),
                 json.dumps(outfit.reasons, ensure_ascii=False),
                 json.dumps([a.id for a in outfit.accessories])),
            )
            outfit.recommendation_id = cur.lastrowid

    def mark_worn(self, outfit: Outfit | list[Item], date: dt.date | None = None,
                  accessories: list[Item] | None = None) -> int:
        """Kullanıcı kombini giydiğinde çağrılır → tekrar önleme ve geçmiş bu kayıtları kullanır.

        `outfit` bir öneri (Outfit) ya da elle seçilmiş parça listesi olabilir. Listede
        aksesuar varsa çekirdekten ayrılır.
        """
        if isinstance(outfit, Outfit):
            items, accs, rec_id = outfit.items, outfit.accessories, outfit.recommendation_id
        else:
            items = [it for it in outfit if it.slot in OUTFIT_SLOTS]
            accs = [it for it in outfit if it.slot not in OUTFIT_SLOTS]
            rec_id = None
        if accessories is not None:
            accs = accessories
        if not items:
            raise ValueError("Giyilen kombinde en az bir kıyafet (aksesuar dışında) olmalı.")
        outfit_id = self.ensure_outfit(items)
        with self.db.write() as c:
            cur = c.execute(
                "INSERT INTO wear_history(outfit_id, worn_date, recommendation_id, accessory_ids) VALUES (?,?,?,?)",
                (outfit_id, (date or dt.date.today()).isoformat(), rec_id, json.dumps([a.id for a in accs])))
            return cur.lastrowid

    def wear_history(self, days: int = 30) -> list[dict]:
        """Geriye dönük uyumluluk; ayrıntılı geçmiş için history.History kullanılır."""
        from .history import History
        return History(self.db, self.wardrobe).wear_log(days=days)
