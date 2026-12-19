"""Parçanın ayrıntıları: kesim / alt tür, boy, kalıp ve kumaş.

Gardıroptaki "tür" kabadır ("Kumaş pantolon", "Bot / Çizme"). Stil kuralları ise paçanın genişliğini, çizmenin
boyunu, kumaşın ağırlığını bilmek ister. Bu bilgi üç kaynaktan birleştirilir:

1. Yapay zekâ: parçanın kayıtlı görüntü vektörü, ayrıntı tarifleriyle ("wide leg trousers", "knee high boots")
   karşılaştırılır. Fotoğrafı yeniden yüklemek gerekmez; sunucuda yalnızca numpy çalışır.
2. Siluet: fotoğrafta boyun ene oranı (etek ve elbise boyu) ve paçanın bele oranı (pantolon genişliği).
3. Ön bilgi: kazak trikodur, kot denimdir.

Sonuç tek bir cevap değil olasılıktır: model emin değilse ilgili kural da o ölçüde az etki eder. Kullanıcının elle
yaptığı seçim (`user`) her zaman önceliklidir.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from .taxonomy import CATEGORIES

VERSION = 1
VOCAB_FILE = Path(__file__).parent / "data" / "fashion" / "vocabulary.json"
FIELDS = ("type", "length", "volume", "fabric")
FIELD_TR = {"type": "Kesim", "length": "Boy", "volume": "Kalıp", "fabric": "Kumaş"}
SURE = 0.55            # bunun üstündeki tahmin kullanıcıya gösterilir


@lru_cache(maxsize=1)
def vocabulary() -> dict:
    return json.loads(VOCAB_FILE.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def types_of(category: str) -> tuple:
    return tuple(k for k, t in vocabulary()["types"].items() if category in t["app_categories"])


# ==================================================================== yapay zekâ tarifleri (CLIP İngilizce eğitildi)
TYPE_PROMPTS = {
    "skinny_trousers": ("skinny jeans", "skinny tight fitted trousers"), "slim_trousers": ("slim fit trousers",),
    "straight_trousers": ("straight leg trousers", "straight leg jeans"), "wide_leg_trousers": ("wide leg trousers", "wide leg jeans"),
    "palazzo_trousers": ("palazzo pants flowing very wide",), "bootcut_trousers": ("bootcut trousers", "bootcut jeans"),
    "flare_trousers": ("flared trousers", "flare jeans", "flare leggings"), "mom_jeans": ("mom jeans high waisted tapered",),
    "barrel_trousers": ("barrel leg jeans balloon",), "baggy_trousers": ("baggy pants", "parachute pants"),
    "joggers": ("jogger pants with cuffed ankles",), "cigarette_trousers": ("cigarette trousers cropped slim ankle",),
    "cargo_trousers": ("cargo pants with side pockets",), "leggings": ("tight leggings",),
    "a_line_skirt": ("an a-line skirt",), "pencil_skirt": ("a pencil skirt",), "pleated_skirt": ("a pleated skirt",),
    "slip_skirt": ("a satin slip skirt",), "denim_skirt": ("a denim skirt",),
    "slip_dress": ("a satin slip dress with thin straps",), "knit_dress": ("a knit sweater dress",), "wrap_dress": ("a wrap dress",),
    "bodycon_dress": ("a tight bodycon dress",), "a_line_dress": ("an a-line dress", "a fit and flare dress"), "shirt_dress": ("a button up shirt dress",),
    "flowy_dress": ("a flowy loose dress", "a chiffon ruffle dress"), "jumpsuit": ("a jumpsuit with trousers",),
    "blouse": ("a blouse",), "corset_top": ("a corset top", "a bustier top"), "sweater": ("a crew neck sweater", "a v-neck sweater"),
    "turtleneck": ("a turtleneck top", "a turtleneck sweater"), "sweatshirt": ("a crew neck sweatshirt",), "hoodie": ("a hoodie with a hood",),
    "tank_top": ("a tank top",),
    "denim_jacket": ("a denim jacket",), "leather_jacket": ("a leather biker jacket",), "suede_jacket": ("a suede jacket",),
    "bomber_jacket": ("a bomber jacket",), "puffer_jacket": ("a puffer jacket",), "parka": ("a parka coat with hood",),
    "over_knee_boot": ("thigh high over the knee boots",), "knee_high_boot": ("knee high boots", "riding boots"),
    "cowboy_boot": ("cowboy western boots",), "ankle_boot": ("flat ankle boots",), "chelsea_boot": ("chelsea boots",),
    "heeled_boot": ("heeled ankle boots", "high heel ankle boots"), "combat_boot": ("combat boots lace up",), "ugg_boot": ("sheepskin ugg boots",),
    "sneaker": ("casual sneakers", "leather low top sneakers", "retro sneakers"), "sport_shoe": ("running shoes", "athletic training shoes"),
    "ballet_flat": ("ballet flats",), "mary_jane": ("mary jane shoes",), "loafer": ("loafers",), "oxford": ("lace up oxford shoes",),
    "stiletto": ("stiletto pumps", "pointed toe high heels", "slingback heels"), "heeled_sandal": ("strappy heeled sandals",),
    "platform_shoe": ("platform shoes chunky sole",), "sandal": ("flat sandals",), "slide": ("slide slippers", "flip flops"),
    "handbag": ("a structured top handle handbag",), "shoulder_bag": ("a shoulder bag",), "crossbody_bag": ("a small crossbody bag with long strap",),
    "tote_bag": ("a large tote bag",), "clutch": ("an evening clutch bag",), "straw_bag": ("a straw basket bag",), "belt_bag": ("a belt bag fanny pack",),
    "baseball_cap": ("a baseball cap",), "sun_hat": ("a wide brim sun hat",),
    "statement_necklace": ("a chunky statement necklace",), "fine_necklace": ("a thin delicate necklace",), "earrings": ("earrings",), "bracelet": ("a bracelet",),
}
DETAIL_PROMPTS = {
    "typ": TYPE_PROMPTS,
    "len_skirt": {"mini": ("a mini skirt",), "midi": ("a midi skirt",), "maxi": ("a maxi skirt",)},
    "len_dress": {"mini": ("a mini dress",), "midi": ("a midi dress",), "maxi": ("a maxi dress",)},
    "fit": {"fitted": ("a tight fitted top", "a slim fit body-hugging top"), "regular": ("a regular fit top",),
            "oversized": ("an oversized loose top", "a baggy oversized sweater")},
    "fab": {"leather": ("leather",), "suede": ("suede",), "denim": ("denim",), "knit": ("knitted wool",), "satin": ("satin silk",),
            "cotton": ("cotton jersey",), "poplin": ("crisp poplin shirt cotton",), "wool": ("wool coating fabric",), "linen": ("linen",),
            "puffer": ("quilted puffer nylon",), "chiffon": ("chiffon lace sheer",), "tailoring": ("suiting tailoring fabric",),
            "sweat": ("fleece sweatshirt fabric",), "corduroy": ("corduroy fabric",), "velvet": ("velvet fabric",), "tweed": ("tweed boucle fabric",),
            "sequin": ("sequin sparkly fabric",)},
}

# Türün olabileceği kumaşlar (ön bilgi). Listede olmayan tür: sınırsız ve ağırlıksız.
_FABRICS = {
    "kazak": {"knit": 1}, "hirka": {"knit": 1, "cotton": .1}, "kot": {"denim": 1}, "sweatshirt": {"sweat": 1, "cotton": .4},
    "bere": {"knit": 1}, "atki": {"knit": .7, "wool": .7}, "trenckot": {"poplin": .6, "cotton": .4, "leather": .1}, "kaban": {"wool": 1, "tweed": .15, "leather": .1},
    "mont": {"puffer": 1, "sweat": .1}, "tayt": {"cotton": 1, "leather": .2}, "yagmurluk": {"puffer": 1},
    "tisort": {"cotton": 1, "knit": .05, "linen": .1}, "polo": {"cotton": 1, "knit": .4}, "atlet": {"cotton": 1, "satin": .3, "knit": .2},
    "gomlek": {"poplin": 1, "linen": .6, "denim": .6, "satin": .4, "corduroy": .2, "cotton": .3},
    "esofman_alti": {"sweat": 1, "cotton": .1}, "ceket": {"tailoring": 1, "wool": .5, "tweed": .5, "linen": .3, "velvet": .3, "leather": .2},
    "pantolon": {"tailoring": 1, "wool": .3, "linen": .5, "cotton": .4, "leather": .6, "corduroy": .5, "satin": .3, "velvet": .2},
    "bot": {"leather": 1, "suede": 1}, "klasik_ayakkabi": {"leather": 1, "suede": .7}, "topuklu": {"leather": 1, "suede": .7, "satin": .5},
    "babet": {"leather": 1, "suede": .6, "satin": .4}, "sandalet": {"leather": 1, "suede": .5}, "fular": {"satin": 1, "cotton": .2},
    "spor_ayakkabi": {"leather": 1, "suede": .8, "cotton": .4},
}
# Fotoğraf vektörü yoksa (parça modelsiz eklendiyse) o türün en yaygın hâli varsayılır; kesin sayılmaz.
_COMMON = {"kot": "straight_trousers", "pantolon": "straight_trousers", "esofman_alti": "joggers", "tayt": "leggings", "etek": "a_line_skirt",
           "bluz": "blouse", "kazak": "sweater", "sweatshirt": "sweatshirt", "atlet": "tank_top", "gunluk_ceket": "denim_jacket", "mont": "puffer_jacket",
           "bot": "ankle_boot", "spor_ayakkabi": "sneaker", "babet": "ballet_flat", "topuklu": "stiletto", "klasik_ayakkabi": "loafer", "sandalet": "sandal",
           "sapka": "baseball_cap"}
COMMON_SHARE = .5
# Alt türün kumaşı belliyse (deri ceket, denim etek) olasılık oradan gelir.
_TYPE_FABRIC = {"denim_jacket": "denim", "leather_jacket": "leather", "suede_jacket": "suede", "denim_skirt": "denim", "puffer_jacket": "puffer",
                "knit_dress": "knit", "slip_skirt": "satin", "ugg_boot": "suede", "straw_bag": "straw"}
_WIDE = ("wide_leg_trousers", "palazzo_trousers", "flare_trousers", "baggy_trousers", "barrel_trousers")
_NARROW = ("skinny_trousers", "slim_trousers", "cigarette_trousers", "leggings")
_CUTS = ("kot", "pantolon", "esofman_alti", "tayt")


_index = None


def detail_index():
    """Ayrıntı tariflerinin metin vektörleri (vision.LabelIndex); dosya yoksa None."""
    global _index
    if _index is None:
        from .vision import LABELS_FILE, LabelIndex
        if not LABELS_FILE.is_file():
            return None
        index = LabelIndex.load()
        if not all(g in index.groups for g in DETAIL_PROMPTS):
            return None
        _index = index
    return _index


# ==================================================================== siluet
def silhouette(img) -> dict | None:
    """Parçanın dış çizgisinden oranlar. Zemin düz değilse (ayna fotoğrafı vb.) None: ölçüm güvenilmez olur."""
    im = img.convert("RGB")
    im.thumbnail((320, 320))
    a = np.asarray(im).astype(float)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    bg = np.median(border, axis=0)
    if np.percentile(np.linalg.norm(border - bg, axis=1), 75) > 14:
        return None
    m = np.linalg.norm(a - bg, axis=-1) > 14
    ys, xs = np.flatnonzero(m.sum(1) > 3), np.flatnonzero(m.sum(0) > 3)
    if len(ys) < 40 or len(xs) < 20:
        return None
    m = m[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]
    touches = ys[0] <= 1 or ys[-1] >= a.shape[0] - 2       # parça kadraja sığmamış: boyu ölçülemez

    def width(lo, hi):
        rows = m[int(lo * len(m)): max(int(hi * len(m)), int(lo * len(m)) + 1)]
        w = [np.ptp(np.flatnonzero(r)) + 1 for r in rows if r.any()]
        return float(np.median(w)) if w else 1.0
    waist = max(width(0, .06), 1.0)
    return {"ratio": None if touches else len(m) / waist, "tall": None if touches else len(m) / m.shape[1], "hem": width(.93, .99) / waist}


def _sig(x: float) -> float:
    return 1 / (1 + float(np.exp(-x)))


def _norm(p: dict) -> dict:
    total = sum(p.values())
    return {k: v / total for k, v in p.items()} if total > 0 else p


def _length_from_shape(category: str, sil: dict | None) -> dict | None:
    """Boy / bel (etek) ve boy / en (elbise) oranından mini, midi, maxi olasılığı."""
    if not sil or sil["ratio"] is None:
        return None
    r, short, long = (sil["ratio"], 1.2, 2.7) if category == "etek" else (sil["tall"], *DRESS_LIMITS)
    k = 6 if category == "etek" else 5
    mini, maxi = _sig((short - r) * k), _sig((r - long) * k)
    return {"mini": mini, "midi": max(0.02, (1 - mini) * (1 - maxi)), "maxi": maxi}


DRESS_LIMITS = (1.9, 2.9)


# ==================================================================== tanıma
def detect(category: str, embedding=None, silhouette_of=None, index=None) -> dict:
    """Ayrıntı olasılıkları: {"type": {...}, "length": {...}, "volume": {...}, "fabric": {...}}.
    silhouette_of: gerekirse çağrılan fonksiyon (fotoğraf yalnızca etek, elbise ve pantolonda okunur)."""
    index = index if index is not None else detail_index()
    slot = CATEGORIES[category].slot if category in CATEGORIES else "other"
    emb = None
    if embedding is not None and index is not None:
        try:
            emb = index.normalize(embedding)
        except ValueError:
            emb = None

    def clip(group, keys=None):
        return index.subset_probs(emb, group, keys) if emb is not None else None

    out: dict = {}
    types = types_of(category)
    sil = silhouette_of() if silhouette_of and (category in ("etek", "elbise") or category in _CUTS) else None
    if len(types) == 1:
        out["type"] = {types[0]: 1.0}
    elif types:
        p = clip("typ", types) or _common(category, types)
        if category in _CUTS and emb is not None and sil:          # paça bele göre ne kadar geniş?
            wide = _sig((sil["hem"] - 1.15) * 5)
            p = _norm({t: v * (wide if t in _WIDE else 1 - wide if t in _NARROW else .5) for t, v in p.items()})
        out["type"] = p
    if category in ("etek", "elbise"):
        p, shape = clip("len_skirt" if category == "etek" else "len_dress"), _length_from_shape(category, sil)
        if shape and p:                                            # elbisede model zayıf: siluet daha ağır basar
            a = .5 if category == "etek" else .3
            p = _norm({k: p[k] ** a * shape[k] for k in p})
        out["length"] = p or shape or {}
    if slot in ("top", "outer") and emb is not None:
        out["volume"] = clip("fit")
    prior = _FABRICS.get(category)
    fixed = next((f for t, f in _TYPE_FABRIC.items() if out.get("type", {}).get(t, 0) > .6), None)
    if fixed:
        out["fabric"] = {fixed: 1.0}
    elif prior and len(prior) == 1:
        out["fabric"] = {k: 1.0 for k in prior}
    elif prior and emb is None:
        out["fabric"] = _norm(prior)
    elif emb is not None and slot != "other" and category not in ("gozluk", "taki", "eldiven"):
        p = clip("fab")
        out["fabric"] = _norm({k: v * prior.get(k, 0) for k, v in p.items()}) if prior else p
    return {f: {k: round(float(v), 3) for k, v in out.get(f, {}).items() if v >= .02} for f in FIELDS}


def _common(category: str, types: tuple) -> dict:
    main = _COMMON.get(category)
    if main is None:
        return {t: 1 / len(types) for t in types}
    return {t: COMMON_SHARE if t == main else (1 - COMMON_SHARE) / (len(types) - 1) for t in types}


def options_for(category: str) -> dict[str, list[str]]:
    """Düzenleme formunda bu tür için seçilebilecek ayrıntılar."""
    slot = CATEGORIES[category].slot if category in CATEGORIES else "other"
    attrs, out = vocabulary()["attributes"], {}
    if len(types_of(category)) > 1:
        out["type"] = list(types_of(category))
    if category in ("etek", "elbise"):
        out["length"] = ["mini", "midi", "maxi"]
    elif slot == "outer":
        out["length"] = ["cropped", "midi", "maxi"]
    if slot in ("top", "outer", "dress"):
        out["volume"] = list(attrs["volume"])
    if slot != "other" and category not in ("gozluk", "taki", "eldiven", "sirt_cantasi"):
        prior = _FABRICS.get(category)
        out["fabric"] = [f for f in attrs["fabric"] if prior is None or f in prior]
        if len(out["fabric"]) < 2:
            del out["fabric"]
    return out


def label(field: str, key: str) -> str:
    v = vocabulary()
    return v["types"][key]["name_tr"] if field == "type" else v["attributes"][field].get(key, key)


# ==================================================================== parçadaki kayıt
def clean_user(category: str, user: dict | None) -> dict:
    """Kullanıcının elle seçtiği ayrıntılar; türe uymayan ya da boş olanlar atılır."""
    allowed = options_for(category)
    return {f: v for f, v in (user or {}).items() if f in allowed and v in allowed[f]}


def is_current(traits: dict | None, category: str) -> bool:
    return bool(traits) and traits.get("v") == VERSION and traits.get("category") == category


def build(category: str, embedding=None, silhouette_of=None, user: dict | None = None) -> dict:
    return {"v": VERSION, "category": category, "auto": detect(category, embedding, silhouette_of), "user": clean_user(category, user)}


def resolved(item) -> dict:
    """Kuralların kullanacağı olasılıklar: elle seçim varsa kesin, yoksa tahmin."""
    t = item.traits if is_current(item.traits, item.category) else build(item.category, item.embedding)
    out = {f: dict(t["auto"].get(f, {})) for f in FIELDS}
    for f, v in t.get("user", {}).items():
        out[f] = {v: 1.0}
        if f == "type" and v in _TYPE_FABRIC and "fabric" not in t["user"]:
            out["fabric"] = {_TYPE_FABRIC[v]: 1.0}
    return out


def sure_type(item) -> str | None:
    """Emin olunan kesim / alt tür (yalnızca türün birden çok seçeneği varsa ve ayrıntı kayıtlıysa)."""
    if not is_current(item.traits, item.category) or len(types_of(item.category)) < 2:
        return None
    p = {**{"": 0.0}, **resolved(item)["type"]}
    key = max(p, key=p.get)
    return key if p[key] >= SURE else None


def known(item) -> dict[str, str]:
    """Kullanıcıya gösterilecek, emin olunan ayrıntılar: {"type": "Geniş paça pantolon", ...}"""
    out = {}
    for f, p in resolved(item).items():
        if not p or (f == "type" and len(types_of(item.category)) < 2):
            continue
        key = max(p, key=p.get)
        if p[key] >= SURE and not (f == "volume" and key == "regular") and key != "straw":
            out[f] = label(f, key)
    return out
