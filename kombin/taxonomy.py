"""Kıyafet sözlüğü: türler, desenler, stiller, mevsimler.

Her türün varsayılan "sıcaklık seviyesi" (warmth, 0-5) ve "resmiyet" (formality, 0-5)
değeri vardır. Kombin motoru hava uyumunu ve stil uyumunu bu sayılardan hesaplar.
Kullanıcı bu değerleri parça bazında değiştirebilir (ör. ince kazak → warmth 3).

`prompts` alanı CLIP modeline verilen İngilizce tariflerdir (model İngilizce eğitildi).
Her tarif ayrı bir "alt tür"dür (ör. elbise: triko elbise, kruvaze elbise, askılı
elbise...). Model her alt türle ayrı ayrı karşılaştırılır, türün puanı en iyi eşleşen
alt türün puanıdır. Böylece "kazak gibi görünen triko elbise" de elbise olarak bulunur.
Bir alt tür kalınlık/resmiyet ipucu da taşıyabilir: triko elbise kalın (3), saten askılı
elbise ince (0) ve resmî (5). Parça eklenirken türün varsayılanı yerine bu değer önerilir.
Gerçek fotoğraflarla ölçülen doğruluk için bkz. PROJE_PLANI.md.

Aksesuarlar (çanta, bere, atkı, güneş gözlüğü...) kombinin "çekirdeğine" (üst, alt,
elbise, dış giyim, ayakkabı) girmez; kombin seçildikten sonra havaya ve stile göre eklenir.
"Diğer" bölümündeki parçalar (mayo vb.) saklanır ama günlük kombinlere girmez.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

SLOTS = ("top", "bottom", "dress", "outer", "shoes", "accessory", "other")
OUTFIT_SLOTS = ("top", "bottom", "dress", "outer", "shoes")   # kombinin çekirdeği
SLOT_TR = {
    "top": "Üst",
    "bottom": "Alt",
    "dress": "Elbise / Tulum",
    "outer": "Dış giyim",
    "shoes": "Ayakkabı",
    "accessory": "Aksesuar",
    "other": "Diğer",
}


@dataclass(frozen=True)
class Category:
    key: str
    tr: str
    slot: str
    warmth: int       # 0 = çok ince/serin ... 5 = çok kalın/sıcak
    formality: int    # 0 = ev/spor ... 5 = çok resmî
    # CLIP tarifleri: "metin" ya da ("metin", {"warmth": .., "formality": ..}). İkinci biçimde
    # alt türün kalınlık/resmiyet ipucu verilir. Boşsa model bu türü tahmin etmez
    # (yalnızca elle seçilir).
    prompts: tuple
    waterproof: bool = False
    open_shoe: bool = False
    seasons: tuple | None = None   # varsayılan mevsimler (None → sıcaklık seviyesinden)


ALL_SEASONS = ("ilkbahar", "yaz", "sonbahar", "kis")
_COLD = ("sonbahar", "kis")
_SUNNY = ("ilkbahar", "yaz")

CATEGORIES: dict[str, Category] = {c.key: c for c in [
    # --- Üst ---
    Category("tisort", "Tişört", "top", 1, 1, ("a t-shirt", "a short sleeve tee shirt", "a basic crew neck tee")),
    Category("polo", "Polo tişört", "top", 1, 2, ("a polo shirt",)),
    Category("gomlek", "Gömlek", "top", 2, 4, ("a button-up shirt", "a dress shirt",
                                               ("a flannel shirt", {"warmth": 3, "formality": 2}),
                                               ("an oversized button down shirt", {"formality": 3}))),
    Category("bluz", "Bluz", "top", 1, 3, ("a blouse", "a women's blouse top", "an off-the-shoulder top",
                                           "a puff sleeve blouse", ("a lace camisole top", {"warmth": 0}))),
    Category("kazak", "Kazak", "top", 4, 3, ("a knit sweater", "a wool jumper", "a cable knit pullover",
                                             "a turtleneck sweater")),
    Category("sweatshirt", "Sweatshirt / Hoodie", "top", 3, 1, ("a sweatshirt", "a hoodie", "a zip-up hoodie")),
    Category("atlet", "Atlet / Askılı", "top", 0, 1, ("a tank top", "a sleeveless top", "a ribbed tank top")),
    # --- Alt ---
    Category("kot", "Kot pantolon", "bottom", 3, 2, ("blue jeans", "denim jeans", "black denim jeans",
                                                     "wide leg baggy jeans")),
    Category("pantolon", "Kumaş pantolon", "bottom", 3, 4, ("tailored trousers", "dress pants", "chino pants",
                                                           ("cargo pants", {"formality": 2}), "wide leg trousers",
                                                           ("linen pants", {"warmth": 1}))),
    Category("esofman_alti", "Eşofman altı", "bottom", 2, 0, ("sweatpants", "jogger track pants")),
    Category("tayt", "Tayt", "bottom", 2, 1, ("leggings", "flare leggings", "yoga pants")),
    Category("sort", "Şort", "bottom", 0, 1, ("shorts", "short pants", "denim shorts")),
    Category("etek", "Etek", "bottom", 1, 3, ("a skirt", "a pleated mini skirt", "a midi skirt",
                                             ("a denim skirt", {"formality": 2}))),
    # --- Tek parça ---
    Category("elbise", "Elbise", "dress", 1, 4, ("a dress", "a women's dress",
                                                 ("a knit sweater dress", {"warmth": 3, "formality": 3}),
                                                 ("a long sleeve wrap dress", {"warmth": 2}),
                                                 "a polka dot dress",
                                                 ("a satin slip dress", {"warmth": 0, "formality": 5}),
                                                 "a mini dress", "a jumpsuit")),
    # --- Dış giyim ---
    Category("ceket", "Ceket / Blazer", "outer", 2, 5, ("a blazer", "a suit jacket")),
    Category("gunluk_ceket", "Kot / deri ceket", "outer", 2, 2, ("a denim jacket",
                                                                ("a leather biker jacket", {"warmth": 3}),
                                                                "a suede jacket", "a bomber jacket")),
    Category("hirka", "Hırka", "outer", 2, 2, ("a cardigan",)),
    Category("yelek", "Yelek", "outer", 2, 2, ("a puffer vest", "a quilted vest")),
    Category("mont", "Mont", "outer", 4, 1, ("a puffer jacket", "a down jacket", "a parka", "a fleece jacket")),
    Category("trenckot", "Trençkot", "outer", 3, 4, ("a trench coat",)),
    Category("kaban", "Kaban / Palto", "outer", 5, 4, ("a wool coat", "an overcoat", "a long camel coat")),
    Category("yagmurluk", "Yağmurluk", "outer", 2, 1, ("a raincoat", "a windbreaker"), waterproof=True),
    # --- Ayakkabı ---
    Category("spor_ayakkabi", "Spor ayakkabı", "shoes", 1, 1, ("sneakers", "running shoes",
                                                              "canvas high-top sneakers")),
    Category("klasik_ayakkabi", "Klasik ayakkabı", "shoes", 1, 5, ("leather dress shoes", "oxford shoes", "loafers")),
    Category("babet", "Babet", "shoes", 1, 3, ("ballet flats", "mary jane shoes")),
    Category("topuklu", "Topuklu ayakkabı", "shoes", 0, 5, ("high heels", "heeled pumps",
                                                           "strappy heeled sandals")),
    Category("bot", "Bot / Çizme", "shoes", 3, 3, ("boots", "ankle boots", "chelsea boots",
                                                  ("knee high boots", {"formality": 4}),
                                                  ("combat boots", {"formality": 2}),
                                                  ("sheepskin boots", {"warmth": 5, "formality": 1})),
             waterproof=True),
    Category("sandalet", "Sandalet / Terlik", "shoes", 0, 0, ("sandals", "flip flops", "slide sandals"),
             open_shoe=True),
    # --- Aksesuar (kombine sonradan eklenir; sıcaklık seviyesi kombin toplamına katılmaz) ---
    Category("canta", "Çanta", "accessory", 0, 3, (("a handbag", {"formality": 4}), "a leather shoulder bag",
                                                  ("a canvas tote bag", {"formality": 1}), "a crossbody bag",
                                                  ("a straw basket bag", {"formality": 1})), seasons=ALL_SEASONS),
    Category("sirt_cantasi", "Sırt çantası", "accessory", 0, 0, ("a backpack",), seasons=ALL_SEASONS),
    Category("sapka", "Şapka", "accessory", 0, 1, ("a baseball cap", "a sun hat", "a straw hat"), seasons=_SUNNY),
    Category("bere", "Bere", "accessory", 2, 1, ("a knit beanie hat",), seasons=_COLD),
    Category("atki", "Atkı", "accessory", 2, 2, ("a knit wool scarf", "a winter scarf"), seasons=_COLD),
    Category("eldiven", "Eldiven", "accessory", 2, 1, ("gloves", "knit winter gloves"), seasons=_COLD),
    Category("fular", "Fular / Şal", "accessory", 0, 4, ("a silk scarf", "a silk neckerchief"), seasons=ALL_SEASONS),
    Category("gozluk", "Güneş gözlüğü", "accessory", 0, 2, ("sunglasses",), seasons=_SUNNY),
    Category("kemer", "Kemer", "accessory", 0, 3, ("a leather belt",), seasons=ALL_SEASONS),
    Category("taki", "Takı", "accessory", 0, 4, ("earrings", "a necklace", "a bracelet", "jewelry"),
             seasons=ALL_SEASONS),
    # --- Diğer: saklanır ama günlük kombine girmez ---
    Category("mayo", "Mayo / Bikini", "other", 0, 0, ("a bikini", "a swimsuit"), seasons=("yaz",)),
    Category("diger", "Diğer", "other", 1, 2, (), seasons=ALL_SEASONS),
]}

# Aksesuarların kombindeki görevi (recommender bunlara göre seçer)
COLD_ACCESSORIES = ("bere", "atki", "eldiven")
SUN_ACCESSORIES = ("gozluk", "sapka")
BAG_CATEGORIES = ("canta", "sirt_cantasi")
STYLE_ACCESSORIES = ("taki", "fular", "kemer")

PATTERNS: dict[str, tuple[str, tuple]] = {
    "duz": ("Düz", ("a plain solid color garment",)),
    "cizgili": ("Çizgili", ("a striped garment",)),
    "kareli": ("Kareli", ("a plaid checkered garment",)),
    "cicekli": ("Çiçekli", ("a floral pattern garment",)),
    "puantiyeli": ("Puantiyeli", ("a polka dot garment",)),
    "baskili": ("Baskılı / Grafik", ("a garment with a graphic print or logo",)),
}

STYLES: dict[str, tuple[str, tuple]] = {
    "gunluk": ("Günlük", ("casual everyday clothing",)),
    "spor": ("Spor", ("sporty athletic clothing", "sportswear")),
    "klasik": ("Klasik", ("classic formal business clothing",)),
    "sik": ("Şık", ("elegant chic evening clothing",)),
}

# Her stil için hedeflenen ortalama resmiyet (0-5)
STYLE_FORMALITY = {"spor": 0.6, "gunluk": 1.8, "klasik": 4.0, "sik": 4.4}

SEASONS = ("ilkbahar", "yaz", "sonbahar", "kis")
SEASON_TR = {"ilkbahar": "İlkbahar", "yaz": "Yaz", "sonbahar": "Sonbahar", "kis": "Kış"}
# Hava bilgisi yokken kullanılacak tipik sıcaklıklar (°C, Türkiye ortalaması)
SEASON_TYPICAL_TEMP = {"kis": 6.0, "ilkbahar": 15.0, "yaz": 28.0, "sonbahar": 16.0}


def season_of(date: dt.date) -> str:
    m = date.month
    if m in (12, 1, 2):
        return "kis"
    if m in (3, 4, 5):
        return "ilkbahar"
    if m in (6, 7, 8):
        return "yaz"
    return "sonbahar"


def seasons_for_warmth(warmth: int) -> list[str]:
    """Sıcaklık seviyesinden varsayılan mevsimler (kullanıcı değiştirebilir)."""
    if warmth <= 0:
        return ["yaz"]
    if warmth == 1:
        return ["ilkbahar", "yaz", "sonbahar"]
    if warmth == 2:
        return ["ilkbahar", "sonbahar"]
    if warmth == 3:
        return ["ilkbahar", "sonbahar", "kis"]
    return ["sonbahar", "kis"]


def prompt_variants(prompts) -> list[tuple[str, dict]]:
    """Tarif listesini (metin, ipuçları) çiftlerine çevirir."""
    return [(p, {}) if isinstance(p, str) else (p[0], dict(p[1])) for p in prompts]


def default_seasons(category: str, warmth: int) -> list[str]:
    """Türün varsayılan mevsimleri; tür özel bir liste tanımlamadıysa sıcaklık seviyesinden."""
    c = CATEGORIES.get(category)
    if c is not None and c.seasons is not None:
        return list(c.seasons)
    return seasons_for_warmth(warmth)


def styles_for_formality(formality: int) -> list[str]:
    """Model yokken / stil seçilmediğinde resmiyetten varsayılan stil etiketleri."""
    if formality <= 1:
        return ["spor", "gunluk"]
    if formality == 2:
        return ["gunluk"]
    if formality == 3:
        return ["gunluk", "klasik"]
    return ["klasik", "sik"]


def category_choices() -> list[tuple[str, str]]:
    """Açılır listeler için (görünen ad, anahtar) çiftleri, bölüme göre sıralı."""
    out = []
    for slot in SLOTS:
        for c in CATEGORIES.values():
            if c.slot == slot:
                out.append((f"{SLOT_TR[slot]} › {c.tr}", c.key))
    return out
