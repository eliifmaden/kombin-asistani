"""Günlük giyinme amacı (Aşama 4).

Kullanıcı o gün nasıl giyinmek istediğini seçer (birden fazla seçilebilir):

| Amaç                 | Kombin motoruna etkisi                                                       |
|----------------------|------------------------------------------------------------------------------|
| Rahat                | "rahatlık" puanı eklenir: eşofman, tayt, sneaker, hırka öne çıkar; topuklu,  |
|                      | blazer, klasik ayakkabı geri düşer                                           |
| Şık / Klasik / Spor  | yalnızca o stil(ler)de, stil başına daha çok alternatif önerilir             |
| Üşümek istemiyorum   | hava 4°C daha soğukmuş gibi giydirir: daha kalın parçalar, dış giyim ve      |
|                      | bere/atkı daha erken devreye girer                                           |
| Renkli               | "renklilik" puanı eklenir: canlı renkli parçalar ve aksesuarlar öne çıkar    |
|                      | (renk uyumu puanı korunur, çatışan renkler yine cezalandırılır)              |

Amaçlar birleştirilebilir: "şık + rahat" → şık ama topuklu yerine babet; "spor + üşümek
istemiyorum" → kalın spor kombin. Seçim gün için kaydedilir (settings: daily_intent), aynı
gün tekrar açınca hatırlanır. Serbest metinden ("bugün rahat ve renkli bir şey istiyorum")
anahtar kelimelerle amaç çıkarılabilir: parse_intents().
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

from .colors import color_info
from .taxonomy import CATEGORIES


@dataclass(frozen=True)
class Intent:
    key: str
    tr: str
    icon: str
    help: str


INTENTS: dict[str, Intent] = {i.key: i for i in [
    Intent("rahat", "Rahat", "😌", "Rahat, esnek parçalar; topuklu ve blazer geri planda"),
    Intent("sik", "Şık", "✨", "Yalnızca şık kombinler, daha çok alternatif"),
    Intent("klasik", "Klasik", "👔", "Yalnızca klasik / ofis kombinleri"),
    Intent("spor", "Spor", "🏃", "Yalnızca spor kombinler"),
    Intent("usumek_istemiyorum", "Üşümek istemiyorum", "🧣", "Hava 4°C daha soğukmuş gibi giydirir"),
    Intent("renkli", "Renkli", "🌈", "Canlı renkli parçalar öne çıkar"),
]}

STYLE_INTENTS = ("sik", "klasik", "spor")      # recommender.STYLES anahtarlarıyla aynı
WARM_OFFSET = 4.0                              # "üşümek istemiyorum": °C

# Parça türüne göre rahatlık (0 = çok rahatsız ... 5 = çok rahat)
COMFORT = {
    "tisort": 5, "polo": 4, "gomlek": 2, "bluz": 3, "kazak": 4, "sweatshirt": 5, "atlet": 5,
    "kot": 3, "pantolon": 2, "esofman_alti": 5, "tayt": 5, "sort": 5, "etek": 3,
    "elbise": 3,
    "ceket": 2, "gunluk_ceket": 3, "hirka": 5, "yelek": 4, "mont": 4, "trenckot": 3, "kaban": 3, "yagmurluk": 4,
    "spor_ayakkabi": 5, "klasik_ayakkabi": 2, "babet": 4, "topuklu": 1, "bot": 3, "sandalet": 4,
    "canta": 3, "sirt_cantasi": 5,
}

# Amaçların puan ağırlıklarına etkisi. Ağırlıklar her durumda toplamı 1 olacak şekilde ölçeklenir.
EXTRA_WEIGHTS = {"rahat": ("comfort", 0.20), "renkli": ("colorful", 0.25)}
# Ek bileşen geldiğinde azaltılan mevcut bileşenler (çarpan). Rahatlık stili fazla bastırmamalı:
# "Şık + Rahat" yine şık bir kombin olmalı (topuklu yerine babet gibi), eşofman değil.
DAMPEN = {"rahat": {"style": 0.85}, "renkli": {"color": 0.8}}


def validate(intents) -> list[str]:
    out = []
    for k in intents or []:
        if k not in INTENTS:
            raise ValueError(f"Bilinmeyen giyinme amacı: {k!r}. Seçenekler: {', '.join(INTENTS)}")
        if k not in out:
            out.append(k)
    return out


def describe(intents) -> str:
    return ", ".join(f"{INTENTS[k].icon} {INTENTS[k].tr}" for k in intents)


def style_filter(intents) -> list[str]:
    return [k for k in intents if k in STYLE_INTENTS]


def temp_offset(intents) -> float:
    return WARM_OFFSET if "usumek_istemiyorum" in intents else 0.0


def weights_for(base: dict, intents) -> dict:
    """Temel ağırlıklara amaçların ek bileşenlerini ekler, toplamı 1'e ölçekler."""
    w = dict(base)
    for k in intents:
        if k in EXTRA_WEIGHTS:
            comp, weight = EXTRA_WEIGHTS[k]
            for name, factor in DAMPEN.get(k, {}).items():
                w[name] *= factor
            w[comp] = weight
    total = sum(w.values())
    return {k: v / total for k, v in w.items()}


def comfort_of(item) -> float:
    """Parçanın rahatlığı (0-5): türden; topuklu gibi ipuçları adından da okunur."""
    base = COMFORT.get(item.category, 3)
    name = (item.name or "").lower()
    if "topuklu" in name or "stiletto" in name:
        base = min(base, 1)
    if "saten" in name or "slip" in name:
        base = min(base, 3)
    return float(base)


def comfort_score(items) -> float:
    vals = [comfort_of(it) for it in items]
    return sum(vals) / (5 * len(vals)) if vals else 0.5


def vivid_count(items) -> float:
    """Canlı renkli parça sayısı (desenli parça yarım sayılır)."""
    n = 0.0
    for it in items:
        if not color_info(it.primary_color).neutral:
            n += 1
        elif it.pattern and it.pattern != "duz":
            n += 0.5
    return n


def colorful_score(items) -> float:
    """0 canlı renk → 0; 1 → 0.6; 2 ve üstü → 1 (fazlası renk uyumu puanında cezalandırılır)."""
    n = vivid_count(items)
    return min(1.0, 0.6 * n) if n < 2 else 1.0


# ------------------------------------------------------------------ serbest metin
_KEYWORDS = {
    "rahat": ("rahat", "konfor", "salaş", "salas", "esnek", "evde", "tembel"),
    "sik": ("şık", "zarif", "davet", "düğün", "dugun", "nişan", "gece", "akşam yemeği", "aksam yemegi",
            "randevu", "parti", "elegan", "sik"),
    "klasik": ("klasik", "ofis", "toplantı", "toplanti", "resmi", "resmî", "mülakat", "mulakat", "iş görüşme",
               "is gorusme", "sunum"),
    "spor": ("spor", "koşu", "kosu", "antrenman", "yürüyüş", "yuruyus", "gym", "fitness", "salona", "yoga",
             "bisiklet"),
    "usumek_istemiyorum": ("üşü", "usum", "usuy", "usud", "sıcak tut", "sicak tut", "donmak", "dondum",
                           "kalın gi", "kalin gi"),
    "renkli": ("renkli", "rengarenk", "canlı", "canli", "neşeli", "neseli"),
}
_EXACT_WORDS = {"klasik": ("iş", "işe", "işte", "ise", "iste")}
_NEGATION = re.compile(r"\b(istemiyorum|istemem|olmasın|olmasin|değil|degil|yok)\b")
# "üşümek istemiyorum" kendisi olumsuz bir istek; aynı cümledeki diğer amaçları olumsuzlamasın
_COLD_PHRASE = re.compile(r"\b(üşü|usu)\w*\s+(istemiyorum|istemem)\b")


def parse_intents(text: str) -> list[str]:
    """Serbest metinden amaç çıkarır (anahtar kelime eşleştirme).

    - Cümle "," "ve" "ama" gibi yerlerden parçalara bölünür; olumsuzlanan parçadaki
      amaç atlanır ("renkli olmasın", "rahat değil").
    - Üşümeyle ilgili her ifade ("üşümek istemiyorum", "çok üşüyorum") sıcak tutan
      kombin isteği sayılır.
    """
    text = (text or "").lower().replace("i̇", "i")
    found = []
    for clause in re.split(r"[,.;!?]|\bama\b|\bfakat\b|\bve\b", text):
        clause = clause.strip()
        if not clause:
            continue
        negated = bool(_NEGATION.search(_COLD_PHRASE.sub(" ", clause)))
        tokens = re.findall(r"\w+", clause)
        for key, stems in _KEYWORDS.items():
            hit = any(s in clause for s in stems if " " in s) or \
                any(t.startswith(s) for t in tokens for s in stems if " " not in s) or \
                any(t in _EXACT_WORDS.get(key, ()) for t in tokens)
            if hit and (key == "usumek_istemiyorum" or not negated) and key not in found:
                found.append(key)
    return found


# ------------------------------------------------------------------ günlük kayıt
SETTING_KEY = "daily_intent"


def save_daily_intent(db, date: dt.date, intents) -> None:
    db.set_setting(SETTING_KEY, {"date": date.isoformat(), "intents": validate(intents)})


def load_daily_intent(db, date: dt.date) -> list[str]:
    """Aynı gün için seçilen amaçlar; başka bir günün seçimi geçerli sayılmaz."""
    data = db.get_setting(SETTING_KEY) or {}
    if data.get("date") != date.isoformat():
        return []
    return [k for k in data.get("intents", []) if k in INTENTS]


def _check_comfort_table():
    missing = [k for k, c in CATEGORIES.items() if c.slot in ("top", "bottom", "dress", "outer", "shoes")
               and k not in COMFORT]
    assert not missing, f"COMFORT tablosunda eksik tür: {missing}"


_check_comfort_table()
