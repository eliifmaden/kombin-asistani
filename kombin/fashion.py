"""Stil bilgisi: moda kurallarını yükler, denetler ve kombinlere uygular.

Bilgi `kombin/data/fashion/` altındaki JSON dosyalarındadır (kod değiştirmeden kural eklenebilir):

- vocabulary.json    kategori ağacı, parça türleri, gruplar, özellikler
- rules/*.json       11 kategoride parça uyumu kuralları (1-5 puan)
- principles.json    15 moda prensibi (silüet, oran, görsel ağırlık...)
- shoe_guide.json    16 ayakkabı rehberi        - bottom_guide.json  19 pantolon / etek kesimi rehberi
- colors.json        renk çiftleri, paletler, metaller
- weather.json       hava, mevsim ve günün saati kuralları
- styles.json        18 stil                    - mistakes.json      sık yapılan kombin hataları

Kurallar yasak değildir: puan, kombinin sıralamasını etkiler. Parçanın kesimi ya da kumaşı tahmin olduğundan her kural,
iki parçaya ne kadar uyduğu (0-1) kadar ağırlık alır; özel kural (satin etek + spor ayakkabı), genel kuraldan ağır basar.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations
from pathlib import Path

from . import garments as G
from .taxonomy import season_of

DATA = Path(__file__).parent / "data" / "fashion"
SEASON_EN = {"ilkbahar": "spring", "yaz": "summer", "sonbahar": "autumn", "kis": "winter"}
PATTERN_EN = {"duz": "solid", "cizgili": "striped", "kareli": "plaid", "cicekli": "floral", "puantiyeli": "polka_dot", "baskili": "graphic"}

NEUTRAL = 0.62             # hakkında kural olmayan ikilinin puanı
PRIOR = 0.5                # kural kanıtı azsa puan NEUTRAL'e yakın kalır
MIN_MATCH = 0.3            # bundan zayıf eşleşen kural uygulanmaz
NOTE_MATCH = 0.5           # kullanıcıya yazılacak açıklama için gereken eşleşme
WORST_SHARE = 0.4          # en uyumsuz ikilinin payı (ortalama tek aykırı ikiliyi gizlemesin)
SUITABILITY = {"aesthetic": 0.75, "functional": 0.15, "seasonal": 0.10}
SUITABILITY_COMFORT = {"aesthetic": 0.50, "functional": 0.40, "seasonal": 0.10}    # "rahat olmak istiyorum"
MISTAKE_FACTOR = {1: 0.55, 2: 0.75, 3: 0.92}
EFFECT_STEP = 0.13         # hava kuralının bir basamağı
PATTERN_SURE = {"shoes": 0.35, "accessory": 0.6}
GUIDE_STRENGTH = 0.5       # rehberlerden türetilen genel kuralların gücü (ayrıntılı kurallar ağır basar)
STYLE_LABEL_MIN = 0.58     # bunun üstünde kombine stil adı verilir


# Açıklamada önce biçim (paça, boy, hacim) anlatılır; desen ve renk için ayrı bir satır zaten var.
SHAPE_RULES = ("shoe_trouser_compatibility", "shoe_skirt_compatibility", "shoe_dress_compatibility", "top_bottom_compatibility",
               "outerwear_compatibility", "fabric_texture_compatibility", "length_cut_compatibility")


# ==================================================================== yükleme
def _read(name: str):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


class Knowledge:
    """JSON dosyalarının tamamı. Python projelerinden `knowledge()` ile kullanılır."""

    def __init__(self):
        self.vocabulary = G.vocabulary()
        self.rules = [r for c in self.vocabulary["categories"].values() for r in _read(c["file"])]
        self.principles, self.shoe_guide, self.bottom_guide = _read("principles.json"), _read("shoe_guide.json"), _read("bottom_guide.json")
        self.colors, self.weather = _read("colors.json"), _read("weather.json")
        self.styles, self.mistakes = _read("styles.json"), _read("mistakes.json")
        self.color_pairs = {frozenset((p["item_1"]["color"], p["item_2"]["color"])): p for p in self.colors["pairs"]}
        self.applied = self.rules + self._from_guides()          # motorun kullandığı kurallar
        self.strength = [(_specificity(r["item_1"]) + _specificity(r["item_2"])) * (GUIDE_STRENGTH if r.get("guide") else 1.0) for r in self.applied]

    def _from_guides(self) -> list[dict]:
        """Ayakkabı ve kesim rehberindeki "en uyumlu" / "dikkat" listeleri de kural olarak uygulanır."""
        out = []

        def add(gid, a, b, score, reason, season):
            out.append({"rule_id": gid, "guide": True, "category": "guide", "item_1": a, "item_2": b, "compatibility": score,
                        "suitability": dict.fromkeys(SUITABILITY, score), "rule": reason, "reason": reason, "season": season})
        every = self.vocabulary["seasons"]
        for g in self.shoe_guide:
            me = {"type": g["type"]}
            for b in g["best_with"]:
                add(g["guide_id"], me, b, 4, None, g["season"])
            for b in g["careful_with"]:
                add(g["guide_id"], me, b["item"], 2, b["reason"], every)
        for g in self.bottom_guide:
            for b in g["best_shoes"] + g["best_tops"] + g["best_outerwear"]:
                add(g["guide_id"], g["item"], b, 4, None, every)
            for b in g["careful_with"]:
                add(g["guide_id"], g["item"], b["item"], 2, b["reason"], every)
        return out

    def expand(self, key: str) -> list[str]:
        g = self.vocabulary["groups"].get(key)
        return g["types"] if g else [key]

    def by_category(self, category: str) -> list[dict]:
        return [r for r in self.rules if r["category"] == category]


@lru_cache(maxsize=1)
def knowledge() -> Knowledge:
    return Knowledge()


def _as_list(v) -> list:
    return v if isinstance(v, list) else [v]


@lru_cache(maxsize=None)
def _type_set(key: tuple) -> frozenset:
    groups = G.vocabulary()["groups"]
    return frozenset(t for k in key for t in (groups[k]["types"] if k in groups else [k]))


def types_in(spec: dict) -> frozenset:
    return _type_set(tuple(_as_list(spec["type"])))


def _specificity(spec: dict) -> float:
    """Dar tanımlı ve çok özellikli tarif daha güçlüdür: "saten slip etek" > "etek" > "herhangi bir parça"."""
    n = len(G.vocabulary()["types"])
    return 0.4 + (1 - math.log(len(types_in(spec)) or 1) / math.log(n)) + 0.6 * (len(spec) - 1)


# ==================================================================== parça görünümü
@dataclass
class View:
    """Bir parçanın kuralların diliyle anlatımı: her özellik için olasılıklar."""
    item: object
    type: dict
    attrs: dict
    forward: list = field(default_factory=list)      # kural sırası → item_1 tarafına uyum
    backward: list = field(default_factory=list)
    styles: dict = field(default_factory=dict)

    @property
    def top_type(self) -> str | None:
        return max(self.type, key=self.type.get) if self.type else None


def _with_groups(values: dict, groups: dict) -> dict:
    out = dict(values)
    for g, members in groups.items():
        total = sum(values.get(m, 0) for m in members)
        if total:
            out[g] = total
    return out


def view_of(item) -> View:
    voc, r = G.vocabulary(), G.resolved(item)
    color = voc["color_of_app"].get(item.primary_color)
    pattern = PATTERN_EN.get(item.pattern, "solid")
    if item.slot in ("bottom", "dress") and r["fabric"]:            # altta kumaş, üstte kalınlık belirler (kısa kollu pamuk ≠ kalın pamuk)
        weight: dict = {}
        for fab, p in r["fabric"].items():
            w = voc["fabric_weight"].get(fab, "medium")
            weight[w] = weight.get(w, 0) + p
    else:
        weight = {"light" if item.warmth <= 1 else "medium" if item.warmth <= 3 else "heavy": 1.0}
    sure = PATTERN_SURE.get(item.slot, 0.85)                        # desen tahmini ayakkabıda zayıf (logo, dikiş desen sanılıyor)
    attrs = {"length": r["length"], "volume": r["volume"], "fabric": r["fabric"],
             "pattern": {"solid": 1.0} if pattern == "solid" else {pattern: sure, "patterned": sure},
             "color": _with_groups({color: 1.0}, voc["color_groups"]) if color else {},
             "weight": weight if item.slot in ("top", "bottom", "dress", "outer") else {}}
    return View(item, r["type"], attrs)


def match(spec: dict, view: View) -> float:
    """Parça bu tarife ne kadar uyuyor? (0-1)"""
    allowed = types_in(spec)
    p = sum(v for t, v in view.type.items() if t in allowed)
    for key, wanted in spec.items():
        if key == "type" or p < 0.05:
            continue
        have = view.attrs.get(key, {})
        p *= min(1.0, sum(have.get(w, 0) for w in _as_list(wanted)))
    return min(1.0, p)


# ==================================================================== motor
@dataclass
class Verdict:
    """Bir kombinin stil bilgisi açısından değerlendirmesi."""
    score: float
    pairs: float = NEUTRAL
    weather: float = 0.0                 # hava / mevsim kurallarının toplam etkisi (-2 … +2)
    style: str | None = None             # en yakın moda stili (styles.json anahtarı)
    style_score: float = 0.0
    mistakes: list = field(default_factory=list)
    good: dict | None = None             # açıklamada gösterilecek en güçlü olumlu kural
    tip: dict | None = None              # koşula bağlı kural: giyerken dikkat edilecek nokta


class StyleEngine:
    """Bir öneri turu boyunca parçaları ve ikilileri önbellekte tutar (binlerce aday aynı ikilileri paylaşır)."""

    def __init__(self, ctx=None, comfort: bool = False, views: dict | None = None):
        self.k = knowledge()
        self.ctx = ctx
        self.season = SEASON_EN[season_of(ctx.date)] if ctx is not None else None
        share = SUITABILITY_COMFORT if comfort else SUITABILITY
        self.value = []
        for r in self.k.applied:
            s = {**r["suitability"], "aesthetic": (r["compatibility"] + r["suitability"]["aesthetic"]) / 2}
            self.value.append((sum(share[f] * s[f] for f in share) - 1) / 4)
        self._views = views if views is not None else {}       # kimlik → (parçanın hâli, View)
        self._current: dict = {}
        self._pairs: dict = {}
        self._mistake: dict = {}
        self._weather: dict = {}

    # ------------------------------------------------------------ parça
    def view(self, item) -> View:
        v = self._current.get(item.id)
        if v is not None:
            return v
        state = (item.category, item.primary_color, item.pattern, item.warmth, json.dumps(item.traits, sort_keys=True))
        saved = self._views.get(item.id)
        if saved and saved[0] == state:
            v = saved[1]
        else:
            v = view_of(item)
            v.forward = [match(r["item_1"], v) for r in self.k.applied]
            v.backward = [match(r["item_2"], v) for r in self.k.applied]
            v.styles = {s["style"]: self._style_fit(s, v) for s in self.k.styles}
            self._views[item.id] = (state, v)
        self._current[item.id] = v
        return v

    @staticmethod
    def _style_fit(s: dict, v: View) -> float:
        """Parçanın 18 stilden birine yakınlığı: anahtar parça, renk ve kumaş; stili bozan özellik eksi yazar."""
        key = max((match(x, v) for x in s["key_items"]), default=0)
        listed = sum(p for t, p in v.type.items() if t in s["shoes"] or t in s["accessories"])
        color = max((v.attrs["color"].get(c, 0) for c in s["colors"]), default=0)
        fabric = sum(v.attrs["fabric"].get(f, 0) for f in s["fabrics"])
        bad = max((match(b["item"], v) for b in s["breakers"]), default=0)
        return max(0.0, 0.55 * max(key, listed) + 0.25 * color + 0.20 * min(1, fabric) - 0.6 * bad)

    # ------------------------------------------------------------ ikili
    def pair(self, a, b) -> tuple[float, float, list]:
        """(puan 0-1, kanıt, uygulanan kurallar [(eşleşme × güç, sıra, eşleşme)])."""
        key = (a.id, b.id) if a.id < b.id else (b.id, a.id)
        hit = self._pairs.get(key)
        if hit is None:
            x, y = self.view(a), self.view(b)
            used = []
            for i, (f, g, h, k) in enumerate(zip(x.forward, y.backward, y.forward, x.backward)):
                w = max(f * g, h * k)
                if w >= MIN_MATCH:
                    r = self.k.applied[i]
                    out_of_season = self.season and self.season not in r["season"] and self.value[i] > NEUTRAL
                    used.append((w * self.k.strength[i] * (0.4 if out_of_season else 1.0), i, w))
            ev = sum(u[0] for u in used)
            score = (PRIOR * NEUTRAL + sum(w * self.value[i] for w, i, _ in used)) / (PRIOR + ev)
            hit = self._pairs[key] = (score, ev, used)
        return hit

    # ------------------------------------------------------------ hava
    def _when(self, when: dict) -> bool:
        """Koşul bugünkü havaya uyuyor mu? Bilinmeyen ölçü (ör. nem) varsa kural uygulanmaz."""
        c = self.ctx
        if c is None:
            return not when
        temp, _ = c.effective_temperature()
        hour = getattr(c, "start_hour", None)
        now = {"temp_max": temp, "temp_min": temp, "wind_min": c.wind_kmh, "humidity_min": getattr(c, "humidity", None),
               "temp_range_min": c.temp_range}
        for k, v in when.items():
            if k in ("rain", "snow"):
                ok = bool(getattr(c, k)) == v
            elif k == "season":
                ok = self.season == v
            elif k == "part_of_day":
                ok = hour is not None and (hour >= 17 if v == "evening" else hour < 11)
            elif now.get(k) is None:
                ok = False
            else:
                ok = now[k] <= v if k.endswith("_max") else now[k] >= v
            if not ok:
                return False
        return True

    def weather_effect(self, item) -> tuple[float, dict | None]:
        """Parçanın bugünkü havaya göre artısı / eksisi ve en güçlü olumsuz kural."""
        hit = self._weather.get(item.id)
        if hit is None:
            if not hasattr(self, "_active"):
                self._active = [w for w in self.k.weather if self._when(w["when"])]
            v, total, worst = self.view(item), 0.0, (0, None)
            for w in self._active:
                m = match(w["item"], v)
                if m >= MIN_MATCH:
                    total += m * w["effect"]
                    if m * w["effect"] < worst[0] and m >= NOTE_MATCH:
                        worst = (m * w["effect"], w)
            hit = self._weather[item.id] = (max(-2.0, min(2.0, total)), worst[1])
        return hit

    # ------------------------------------------------------------ hatalar
    def _mistakes(self, items) -> list[tuple[float, dict]]:
        if not hasattr(self, "_active_mistakes"):
            self._active_mistakes = [m for m in self.k.mistakes if m["visible_in_photo"] and self._when(m.get("when", {}))]
        for it in items:
            if it.id not in self._mistake:
                v = self.view(it)
                self._mistake[it.id] = [[match(s, v) for s in m["items"]] for m in self._active_mistakes]
        found = []
        rows = [self._mistake[it.id] for it in items]
        for mi, m in enumerate(self._active_mistakes):
            p, free = 1.0, list(range(len(items)))            # her tarif ayrı bir parçaya denk gelmeli
            for si in range(len(m["items"])):
                best = max(free, key=lambda j: rows[j][mi][si], default=None)
                if best is None or rows[best][mi][si] < MIN_MATCH:
                    p = 0.0
                    break
                p *= rows[best][mi][si]
                free.remove(best)
            if p >= NOTE_MATCH:
                found.append((p, m))
        return found

    # ------------------------------------------------------------ kombin
    def evaluate(self, items, app_style: str | None = None, notes: bool = False) -> Verdict:
        scores, used = [], []
        for a, b in combinations(items, 2):
            s, ev, rules = self.pair(a, b)
            scores.append((s, min(1.0, ev)))
            used += [(w, i, m, a, b) for w, i, m in rules]
        if scores:
            weight = sum(0.3 + e for _, e in scores)
            mean = sum(s * (0.3 + e) for s, e in scores) / weight
            pairs = (1 - WORST_SHARE) * mean + WORST_SHARE * min(s for s, _ in scores)
        else:
            pairs = NEUTRAL
        effects = [self.weather_effect(it)[0] for it in items]
        effect = max(-2.0, min(2.0, sum(effects)))
        style, style_score = self.closest_style(items, app_style)
        score = 0.85 * pairs + 0.15 * style_score + EFFECT_STEP * effect * (0.5 if effect > 0 else 1.0)
        mistakes = self._mistakes(items)
        for p, m in mistakes:
            score *= 1 - p * (1 - MISTAKE_FACTOR[m["compatibility"]])
        v = Verdict(max(0.0, min(1.0, score)), pairs, effect, style if style_score >= STYLE_LABEL_MIN else None, style_score, [m for _, m in mistakes])
        if notes:
            self._notes(v, used, items)
        return v

    def closest_style(self, items, app_style: str | None = None) -> tuple[str, float]:
        """18 moda stilinden kombine en yakın olanı; istenen genel stille (günlük, klasik...) sınırlı aranır."""
        best, best_score = None, -1.0
        for s in self.k.styles:
            if app_style and app_style not in s["app_styles"]:
                continue
            fits = [self.view(it).styles[s["style"]] for it in items]
            score = 0.7 * sum(fits) / len(fits) + 0.3 * min(fits)
            if score > best_score:
                best, best_score = s["style"], score
        return best, max(0.0, best_score)

    def _notes(self, v: Verdict, used: list, items) -> None:
        """En öğretici tek olumlu kural ve varsa tek ipucu."""
        def text(w, i, m, a, b):
            r = self.k.applied[i]
            return {"rule": r, "items": (a, b), "strength": w}
        sure = [u for u in used if u[2] >= NOTE_MATCH]
        good = [u for u in sure if not self.k.applied[u[1]].get("guide") and self.k.applied[u[1]]["compatibility"] >= 4 and (not self.season or self.season in self.k.applied[u[1]]["season"])]
        if good:
            v.good = text(*max(good, key=lambda u: (self.k.applied[u[1]]["category"] in SHAPE_RULES, self.k.applied[u[1]]["compatibility"], u[0])))
        if v.mistakes:
            m = min(v.mistakes, key=lambda m: m["compatibility"])
            v.tip = {"text": m["fix"], "source": m["mistake_id"]}
            return
        worst = min((self.weather_effect(it)[1] for it in items if self.weather_effect(it)[1]), key=lambda w: w["effect"], default=None)
        if worst:
            v.tip = {"text": worst["rule"], "source": worst["rule_id"]}
            return
        care = [u for u in sure if self.k.applied[u[1]]["compatibility"] <= 3]
        if care:
            r = self.k.applied[min(care, key=lambda u: (self.k.applied[u[1]]["compatibility"], -u[0]))[1]]
            v.tip = {"text": r["rule"], "source": r["rule_id"]}

    def accessory_fit(self, accessory, items) -> float:
        """Aksesuarın kombine uyumu: -1 (uymaz) … +1 (çok uyar); hakkında kural yoksa 0."""
        total = weight = 0.0
        for it in items:
            s, ev, _ = self.pair(accessory, it)
            total += (s - NEUTRAL) * ev
            weight += ev
        fit = total / (PRIOR + weight) * 2.5 if weight else 0.0
        return max(-1.0, min(1.0, fit + 0.25 * self.weather_effect(accessory)[0]))


# ==================================================================== renk bilgisi
_PAIR_VALUE = {5: 0.95, 4: 0.85, 3: 0.65, 2: 0.4, 1: 0.2}


def color_pair(c1: str, c2: str) -> dict | None:
    """Uygulamadaki iki renk adı için renk kuralı (yoksa None)."""
    names = G.vocabulary()["color_of_app"]
    return knowledge().color_pairs.get(frozenset((names.get(c1), names.get(c2)))) if c1 in names and c2 in names else None


def color_harmony(c1: str, c2: str) -> float | None:
    p = color_pair(c1, c2)
    return _PAIR_VALUE[p["compatibility"]] if p else None


def style_name(key: str) -> str:
    return next(s["name_tr"] for s in knowledge().styles if s["style"] == key)


# ==================================================================== denetim
MIN_COUNTS = {"rules_per_category": 20, "color_pairs": 50, "mistakes": 50, "principles": 15, "shoe_guide": 16, "bottom_guide": 19, "styles": 18}


def _words(text: str) -> frozenset:
    return frozenset(w[:6] for w in "".join(c if c.isalnum() else " " for c in text.lower()).split() if len(w) > 3)


def check(k: Knowledge | None = None) -> list[str]:
    """Veri setini denetler; sorunların listesini döndürür (boşsa her şey yolunda).

    Biçim, sayı, bilinmeyen tür, tekrar eden kural, eksik istisna / neden ve dosyalar arası çelişki aranır."""
    k = k or knowledge()
    voc, problems = k.vocabulary, []
    attrs = voc["attributes"]
    say = problems.append

    def spec_ok(spec, where):
        if "type" not in spec:
            say(f"{where}: tür yok")
            return
        for t in _as_list(spec["type"]):
            if t not in voc["types"] and t not in voc["groups"]:
                say(f"{where}: bilinmeyen tür {t}")
        for a, v in spec.items():
            if a != "type" and (a not in attrs or any(x not in attrs[a] for x in _as_list(v))):
                say(f"{where}: bilinmeyen özellik {a}={v}")

    # --- parça kuralları
    per = Counter(r["category"] for r in k.rules)
    for c in voc["categories"]:
        if per[c] < MIN_COUNTS["rules_per_category"]:
            say(f"{c}: {per[c]} kural var, en az {MIN_COUNTS['rules_per_category']} olmalı")
    ids = Counter([r["rule_id"] for r in k.rules + k.weather + k.colors["pairs"]] + [m["mistake_id"] for m in k.mistakes])
    for i, n in ids.items():
        if n > 1:
            say(f"{i}: kimlik {n} kez kullanılmış")
    seen: dict = {}
    for r in k.rules:
        rid = r["rule_id"]
        spec_ok(r["item_1"], rid)
        spec_ok(r["item_2"], rid)
        if r["compatibility"] not in (1, 2, 3, 4, 5) or any(r["suitability"].get(f) not in (1, 2, 3, 4, 5) for f in SUITABILITY):
            say(f"{rid}: puan 1-5 arasında değil")
        if not all(str(r.get(f, "")).strip() for f in ("rule", "reason", "alternative")) or not all(r["exceptions"]) or not r["exceptions"]:
            say(f"{rid}: kural, neden, istisna ve alternatif boş olamaz")
        if not r["season"] or not set(r["season"]) <= set(voc["seasons"]) or not set(r["style_tags"]) <= set(voc["styles"]):
            say(f"{rid}: mevsim ya da stil etiketi geçersiz")
        key = (r["category"], json.dumps([r["item_1"], r["item_2"]], sort_keys=True))
        if key in seen:
            say(f"{rid}: {seen[key]} ile aynı parçaları anlatıyor")
        seen[key] = rid
    texts = [(r["rule_id"], _words(r["rule"]), _words(r["reason"])) for r in k.rules]
    for (a, ra, wa), (b, rb, wb) in combinations(texts, 2):
        for x, y, what in ((ra, rb, "kural"), (wa, wb, "neden")):
            if min(len(x), len(y)) >= 4 and len(x & y) / len(x | y) > 0.6:
                say(f"{a} ve {b}: {what} cümleleri çok benziyor")

    # --- diğer dosyalar
    for name, have, need in (("renk çifti", k.colors["pairs"], "color_pairs"), ("hata", k.mistakes, "mistakes"), ("prensip", k.principles, "principles"),
                             ("ayakkabı rehberi", k.shoe_guide, "shoe_guide"), ("kesim rehberi", k.bottom_guide, "bottom_guide"), ("stil", k.styles, "styles")):
        if len(have) < MIN_COUNTS[need]:
            say(f"{name}: {len(have)} kayıt var, en az {MIN_COUNTS[need]} olmalı")
    if len(k.color_pairs) != len(k.colors["pairs"]):
        say("aynı renk çifti iki kez yazılmış")
    for w in k.weather:
        spec_ok(w["item"], w["rule_id"])
    for m in k.mistakes:
        for s in m["items"] + m["alternative_outfit"]:
            spec_ok(s, m["mistake_id"])
        if not all(m[f] for f in ("title", "problem", "why", "fix", "alternative_outfit", "exceptions")) or not all(m["exceptions"]):
            say(f"{m['mistake_id']}: eksik alan")
    if set(s["style"] for s in k.styles) != set(voc["styles"]):
        say("stil dosyası sözlükle uyuşmuyor")

    # --- dosyalar arası çelişki: rehberin "en uyumlu" dediğine kural düşük, "dikkat" dediğine yüksek puan vermemeli
    def verdicts(a: dict, b: dict) -> list[tuple[str, int]]:
        """Ek koşul istemeden bu iki tarife uyan kurallar (tarifin tamamı kuralın kapsamında olmalı)."""
        def covers(rule, s):
            return types_in(s) <= types_in(rule) and all(f in s and set(_as_list(s[f])) <= set(_as_list(v)) for f, v in rule.items() if f != "type")
        return [(r["rule_id"], r["compatibility"]) for r in k.rules
                if (covers(r["item_1"], a) and covers(r["item_2"], b)) or (covers(r["item_1"], b) and covers(r["item_2"], a))]

    def agree(where, a, b, low=None, high=None):
        for rid, c in verdicts(a, b):
            if (low and c < low) or (high and c > high):
                say(f"{where}: {a} + {b} için {rid} {c} puan veriyor")
    for g in k.shoe_guide:
        for b in g["best_with"]:
            agree(g["guide_id"], {"type": g["type"]}, b, low=3)
        for b in g["careful_with"]:
            agree(g["guide_id"], {"type": g["type"]}, b["item"], high=4)
    for g in k.bottom_guide:
        for b in g["best_shoes"] + g["best_tops"] + g["best_outerwear"]:
            agree(g["guide_id"], g["item"], b, low=3)
        for b in g["careful_with"]:
            agree(g["guide_id"], g["item"], b["item"], high=4)
    for m in k.mistakes:
        for a, b in combinations(m["alternative_outfit"], 2):
            agree(m["mistake_id"] + " alternatifi", a, b, low=3)
        for a, b in combinations(m["items"], 2):
            if len(m["items"]) == 2 and m["visible_in_photo"] and not m.get("when"):        # koşula bağlı hata çelişki değildir
                agree(m["mistake_id"], a, b, high=4)
    for s in k.styles:
        for a, b in combinations(s["key_items"], 2):
            if {voc["types"][t]["family"] for t in types_in(a)} != {voc["types"][t]["family"] for t in types_in(b)}:
                agree("stil " + s["style"], a, b, low=2)
    return problems


if __name__ == "__main__":           # python -m kombin.fashion → veri setini denetle
    found = check()
    kn = knowledge()
    print("\n".join(found) or "Sorun yok.")
    print(f"{len(kn.rules)} parça kuralı, {len(kn.colors['pairs'])} renk çifti, {len(kn.weather)} hava kuralı, "
          f"{len(kn.mistakes)} hata, {len(kn.styles)} stil")
