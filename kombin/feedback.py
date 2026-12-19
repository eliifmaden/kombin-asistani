"""Geri bildirimle öğrenme (Aşama 5).

Kullanıcı bir kombine 👍 / 👎 verir; isterse nedenini seçer:

| Neden                                   | Ne öğrenilir                                                  |
|-----------------------------------------|---------------------------------------------------------------|
| 🎨 Renkleri sevmedim / Renkler güzel     | renk ve renk ikilisi ağırlıkları                              |
| 👕 Bir parçayı sevmedim                  | yalnızca seçilen parça(lar)                                   |
| 🙅 Tarzım değil / 💯 Tam benim tarzım    | parça türleri, desen, üst+alt (ve alt+ayakkabı) birleşimi     |
| 😣 Rahat değil / 😌 Rahattı              | parça türleri (rahatsız türler daha çok etkilenir)            |
| 👔 Fazla resmi / 👟 Fazla gündelik       | o stilin hedef resmiyeti kayar (adım 0.3, en fazla ±1)        |
| 🥶 İnce kaldı / 🥵 Kalın kaldı           | kişisel sıcaklık ayarı (adım 1°C, en fazla ±4°C)              |
| 🌡️ Havaya tam uygundu                    | ayar olduğu gibi kalır; genel beğeni olarak öğrenilir         |

Yöntem
1) Çevrimiçi lojistik regresyon. Kombin özelliklere ayrılır: parça, tür, renk, renk ikilisi,
   desen, tür birleşimi (gömlek+kot), kombinin kendisi. Beğenilme olasılığı p = σ(Σ wᵢ),
   her geri bildirimde wᵢ ← wᵢ + η·odak·(y − p). Neden seçildiyse yalnızca ilgili grup
   güçlü güncellenir: renk sevilmediyse ayakkabı suçlanmaz.
2) Toplu lojistik regresyon. ≥30 geri bildirim birikince tüm geçmişle L2 düzenlemeli bir
   model (Newton yöntemi, numpy) eğitilir ve çevrimiçi modelle ortalanır — daha kararlı.
3) CLIP benzerliği. Beğenilen / beğenilmeyen parçaların görüntü vektörlerinden bölüm başına
   bir "zevk yönü" çıkarılır; hiç oy almamış yeni bir parça da benzerliğine göre puan alır.
4) Tercih puanı kombin puanına "kişisel tercih" bileşeni olarak girer; ağırlığı geri bildirim
   sayısıyla %5'ten %25'e çıkar. Bu üst sınır sayesinde sistem tek tipe kilitlenmez: hava,
   stil, renk uyumu ve yenilik her zaman belirleyici kalır (keşif payı).
5) Açıkça beğenilmeyen bir kombin (yalnızca "ince/kalın/resmi" gibi ayar nedeniyle değilse)
   başka seçenek varken tekrar önerilmez.

Tek doğru kaynak `feedback` tablosudur. Ağırlıklar (`preference_weights`) ve kalibrasyon
(`settings: learned_calibration`) her değişiklikte geri bildirimler sırayla yeniden
oynatılarak hesaplanır; bu yüzden bir geri bildirim silinince etkisi de tamamen geri alınır.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from . import garments as G
from . import intents as I
from .taxonomy import CATEGORIES, OUTFIT_SLOTS, PATTERNS, STYLE_FORMALITY, STYLES


# ==================================================================== nedenler
@dataclass(frozen=True)
class Reason:
    key: str
    tr: str
    polarity: int            # -1: beğenmeme nedeni, +1: beğenme nedeni, 0: ikisinde de seçilebilir
    groups: tuple = ()       # güçlü güncellenecek özellik grupları
    kind: str = "taste"      # taste | temp | formality | neutral


REASONS: dict[str, Reason] = {r.key: r for r in [
    Reason("renk", "🎨 Renkleri sevmedim", -1, ("color",)),
    Reason("parca", "👕 Bir parçayı sevmedim", -1, ("item",)),
    Reason("tarz", "🙅 Tarzım değil", -1, ("category", "pattern", "combo")),
    Reason("rahat_degil", "😣 Rahat değil", -1, ("category",)),
    Reason("renk_guzel", "🎨 Renkler güzel", +1, ("color",)),
    Reason("tarz_uygun", "💯 Tam benim tarzım", +1, ("category", "pattern", "combo", "item")),
    Reason("rahat", "😌 Rahattı", +1, ("category",)),
    Reason("hava_tam", "🌡️ Havaya tam uygundu", +1, kind="neutral"),
    Reason("ince", "🥶 İnce kaldı / üşüdüm", 0, kind="temp"),
    Reason("kalin", "🥵 Kalın kaldı / terledim", 0, kind="temp"),
    Reason("fazla_resmi", "👔 Fazla resmi", 0, kind="formality"),
    Reason("fazla_gunluk", "👟 Fazla gündelik", 0, kind="formality"),
]}


def reasons_for(rating: int) -> list[Reason]:
    """Arayüzde gösterilecek nedenler: önce o yöndekiler, sonra ayar nedenleri."""
    sign = 1 if rating > 0 else -1
    return [r for r in REASONS.values() if r.polarity == sign] + [r for r in REASONS.values() if r.polarity == 0]


# ==================================================================== ayarlar
LR = 0.3                      # çevrimiçi öğrenme hızı (bir kombinde ~15 özellik birlikte güncellenir)
SINGLE_COLOR_FOCUS = 0.5      # "renkleri sevmedim": asıl suçlu renk ikilisi; tek renk (ör. beyaz) daha az
FOCUS_STRONG = 1.0            # nedenin hedeflediği grup
FOCUS_WEAK = 0.15             # neden başka bir grubu hedefliyorsa
FOCUS_GENERAL = 0.5           # neden belirtilmediyse tüm özellikler
FOCUS_CALIBRATION = 0.1       # yalnızca "ince/kalın/resmi" gibi ayar nedeni varsa
FOCUS_OUTFIT = 0.6            # kombinin kendisi her geri bildirimde öğrenilir
W_MAX = 3.0                   # tek bir ağırlığın üst sınırı

TEMP_STEP, TEMP_MAX = 1.0, 4.0            # °C
FORMALITY_STEP, FORMALITY_MAX = 0.3, 1.0  # resmiyet (0-5 ölçeği)

BATCH_MIN = 30                # toplu lojistik regresyon için gereken geri bildirim
BATCH_L2 = 1.0
CLIP_MIN = 3                  # CLIP zevk yönü için gereken (görüntülü) geri bildirim
CLIP_SCALE = 1.5

PREF_WEIGHT_NONE = 0.05       # hiç geri bildirim yokken (Aşama 3'teki değer)
PREF_WEIGHT_START = 0.10
PREF_WEIGHT_STEP = 0.01
PREF_WEIGHT_MAX = 0.25

PREFERENCE_NEUTRAL = 0.5
FAVORITE_PULL = 0.3           # favori: tercih = 1 − (1 − öğrenilen)·0.3 → nötrde 0.85

SETTING_KEY = "learned_calibration"
BATCH_PREFIX = "lr:"

GROUP_OF = {"item": "item", "category": "category", "cut": "category", "color": "color", "colorpair": "color",
            "pattern": "pattern", "combo": "combo", "outfit": "outfit"}


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def _signature(items) -> str:
    return "-".join(str(i) for i in sorted(it.id for it in items))


def nearest_style(items) -> str:
    mean_f = float(np.mean([it.formality for it in items]))
    return min(STYLE_FORMALITY, key=lambda s: abs(STYLE_FORMALITY[s] - mean_f))


# ==================================================================== özellikler
def outfit_features(items) -> list[str]:
    """Kombinin öğrenilen özellikleri (aksesuarlar hariç)."""
    core = [it for it in items if it.slot in OUTFIT_SLOTS]
    feats: list[str] = []

    def add(name):
        if name not in feats:
            feats.append(name)

    for it in core:
        add(f"item:{it.id}")
        add(f"category:{it.category}")
        cut = G.sure_type(it)                # ör. geniş paça, diz altı çizme
        if cut:
            add(f"cut:{cut}")
        add(f"color:{it.primary_color}")
        if it.pattern and it.pattern != "duz":
            add(f"pattern:{it.pattern}")
    colors = sorted({it.primary_color for it in core if it.slot != "outer"})
    for a, b in combinations(colors, 2):
        add(f"colorpair:{a}|{b}")
    by = {it.slot: it for it in core}
    if "top" in by and "bottom" in by:
        add(f"combo:{by['top'].category}+{by['bottom'].category}")
    base = by.get("dress") or by.get("bottom")
    if base is not None and "shoes" in by:
        add(f"combo:{base.category}+{by['shoes'].category}")
    if core:
        add("outfit:" + _signature(core))
    return feats


def group_of(feature: str) -> str:
    return GROUP_OF[feature.split(":", 1)[0]]


def feature_label(feature: str, items_by_id: dict | None = None) -> str:
    """Özelliğin Türkçe adı (açıklamalar ve 'Öğrendiklerim' ekranı için)."""
    kind, _, val = feature.partition(":")
    if kind == "item":
        it = (items_by_id or {}).get(int(val))
        return it.name if it else f"parça #{val}"
    if kind == "category":
        c = CATEGORIES.get(val)
        return (c.tr if c else val).lower()
    if kind == "cut":
        return G.label("type", val).lower()
    if kind == "color":
        return f"{val} renk"
    if kind == "colorpair":
        a, b = val.split("|")
        return f"{a} + {b}"
    if kind == "pattern":
        return f"{PATTERNS.get(val, (val,))[0].lower()} desen"
    if kind == "combo":
        parts = [(CATEGORIES[c].tr if c in CATEGORIES else c).lower() for c in val.split("+")]
        return " + ".join(parts)
    if kind == "outfit":
        return "bu kombin"
    return feature


def _focus(feature: str, reasons: list[str], targets: set, items_by_id: dict) -> float:
    """Bu geri bildirimde özelliğin ne kadar güçlü güncelleneceği."""
    g = group_of(feature)
    if g == "outfit":
        return FOCUS_OUTFIT
    taste = [REASONS[r] for r in reasons if REASONS[r].kind == "taste"]
    if not taste:
        calib_only = any(REASONS[r].kind in ("temp", "formality") for r in reasons)
        base = FOCUS_CALIBRATION if calib_only else FOCUS_GENERAL
        if targets and g == "item":       # neden yok ama parça seçildi → o parça
            return FOCUS_STRONG if int(feature.split(":")[1]) in targets else FOCUS_WEAK
        return base
    strong = {grp for r in taste for grp in r.groups}
    if targets:                          # belirli parça(lar) seçildi
        if g == "item":
            return FOCUS_STRONG if int(feature.split(":")[1]) in targets else FOCUS_WEAK
        if g == "category" and "item" in strong:
            cats = {items_by_id[i].category for i in targets if i in items_by_id}
            if feature.split(":")[1] in cats:
                return 0.4
    if g not in strong:
        return FOCUS_WEAK
    focus = FOCUS_STRONG
    if feature.startswith("color:"):
        focus *= SINGLE_COLOR_FOCUS
    if g == "category" and ({"rahat_degil", "rahat"} & set(reasons)):
        cat = feature.split(":")[1]
        comfort = I.COMFORT.get(cat, 3)
        if "rahat_degil" in reasons:
            focus *= min(1.5, max(0.3, (5 - comfort) / 3))    # rahatsız tür daha çok suçlanır
        else:
            focus *= min(1.5, max(0.3, comfort / 4))
    return focus


# ==================================================================== öğrenilmiş model
@dataclass
class LearnedModel:
    n: int = 0
    weights: dict = field(default_factory=dict)       # çevrimiçi model
    counts: dict = field(default_factory=dict)
    batch: dict = field(default_factory=dict)         # toplu lojistik regresyon (boşsa yok)
    temp_offset: float = 0.0                          # +: kombinler daha kalın hazırlanır
    formality: dict = field(default_factory=dict)     # stil → hedef resmiyet kayması
    liked: set = field(default_factory=set)           # son geri bildirimi 👍 olan kombin imzaları
    disliked: set = field(default_factory=set)        # son geri bildirimi 👎 olan (ayar nedeni dışında)
    taste: dict = field(default_factory=dict)         # bölüm → CLIP zevk yönü (birim vektör)
    emb_mean: np.ndarray | None = None
    n_clip: int = 0

    @property
    def mode(self) -> str:
        if self.n == 0:
            return "henüz geri bildirim yok"
        parts = ["çevrimiçi tercih ağırlıkları"]
        if self.batch:
            parts.append("lojistik regresyon")
        if self.taste:
            parts.append("görsel benzerlik (CLIP)")
        return " + ".join(parts)

    @property
    def preference_weight(self) -> float:
        if self.n == 0:
            return PREF_WEIGHT_NONE
        return min(PREF_WEIGHT_MAX, PREF_WEIGHT_START + PREF_WEIGHT_STEP * self.n)

    def formality_bias(self, style: str) -> float:
        return float(self.formality.get(style, 0.0))

    # --------------------------------------------------------------- puan
    def _clip_score(self, items) -> float:
        if not self.taste or self.emb_mean is None:
            return 0.0
        sims = []
        for it in items:
            t = self.taste.get(it.slot)
            if t is None or it.embedding is None or len(it.embedding) != len(self.emb_mean):
                continue
            v = np.asarray(it.embedding, dtype=np.float64) - self.emb_mean
            norm = np.linalg.norm(v)
            if norm > 1e-9:
                sims.append(float(v @ t / norm))
        return CLIP_SCALE * float(np.mean(sims)) if sims else 0.0

    def contributions(self, items) -> dict:
        """Özellik → kombinin tercih puanına katkısı (logit)."""
        out = {}
        for f in outfit_features(items):
            w = self.weights.get(f, 0.0)
            if self.batch:
                w = 0.5 * w + 0.5 * self.batch.get(f, 0.0)
            if w:
                out[f] = w
        clip = self._clip_score(items)
        if clip:
            out["clip"] = clip
        return out

    def learned_score(self, items) -> float:
        """Öğrenilen beğenilme olasılığı (0-1; 0.5 = bilgi yok)."""
        return _sigmoid(sum(self.contributions(items).values()))

    def preference(self, items, favorite: bool = False) -> float:
        p = self.learned_score(items)
        return 1 - (1 - p) * FAVORITE_PULL if favorite else p

    def item_affinity(self, item) -> float:
        """Tek parçanın öğrenilen çekiciliği (-1…1): aday ön elemesinde kullanılır."""
        s = sum(self.weights.get(f, 0.0) for f in
                (f"item:{item.id}", f"category:{item.category}", f"color:{item.primary_color}"))
        s += self._clip_score([item])
        return math.tanh(s / 2)


# ==================================================================== öğrenen
class PreferenceLearner:
    def __init__(self, db, wardrobe):
        self.db = db
        self.wardrobe = wardrobe

    # --------------------------------------------------------------- yardımcılar
    def _all_items(self) -> dict:
        return {it.id: it for it in self.wardrobe.list_items(active_only=False)}

    def _outfit(self, outfit):
        """(outfit_id, çekirdek parçalar, stil, öneri kimliği)"""
        from .history import History
        if isinstance(outfit, int):
            row = self.db.query_one("SELECT item_ids FROM outfits WHERE id = ?", (outfit,))
            if row is None:
                raise KeyError(f"{outfit} numaralı kombin bulunamadı")
            items = [self.wardrobe.get(i) for i in json.loads(row["item_ids"])]
            items = [it for it in items if it is not None]
            return outfit, items, None, None
        items = [it for it in getattr(outfit, "items", outfit) if it.slot in OUTFIT_SLOTS]
        oid = History(self.db, self.wardrobe)._outfit_id(items)
        return oid, items, getattr(outfit, "style", None), getattr(outfit, "recommendation_id", None)

    def _rows(self):
        # feedback.item_ids (nedenin hedeflediği parçalar) ile outfits.item_ids çakışmasın
        return self.db.query("""SELECT f.id, f.rating, f.reasons, f.style, f.item_ids AS fb_items,
                                       o.item_ids, o.signature FROM feedback f
                                JOIN outfits o ON o.id = f.outfit_id ORDER BY f.id""")

    # --------------------------------------------------------------- kayıt
    def add_feedback(self, outfit, rating: int, reasons=(), items=None, comment: str | None = None,
                     style: str | None = None) -> dict:
        """Geri bildirim kaydeder ve modeli günceller.

        outfit: Outfit, parça listesi ya da outfit_id · rating: +1 (👍) / -1 (👎)
        reasons: REASONS anahtarları · items: nedenin ilgili olduğu parça(lar) (ör. "bu parçayı sevmedim")
        Dönüş: {"id": ..., "message": "Öğrendiğim: ..."}
        """
        if isinstance(rating, bool):
            rating = 1 if rating else -1
        if rating not in (1, -1):                          # 0 == False tuzağına düşmemek için bool önce
            raise ValueError("rating +1 (beğendim) ya da -1 (beğenmedim) olmalı")
        rating = int(rating)
        reasons = list(dict.fromkeys(reasons or []))
        for r in reasons:
            if r not in REASONS:
                raise ValueError(f"Bilinmeyen neden: {r!r}. Seçenekler: {', '.join(REASONS)}")
            if REASONS[r].polarity not in (0, rating):
                raise ValueError(f"'{REASONS[r].tr}' nedeni {'beğenme' if rating > 0 else 'beğenmeme'} ile seçilemez")
        if "ince" in reasons and "kalin" in reasons:
            raise ValueError("'İnce kaldı' ve 'Kalın kaldı' birlikte seçilemez")
        if "fazla_resmi" in reasons and "fazla_gunluk" in reasons:
            raise ValueError("'Fazla resmi' ve 'Fazla gündelik' birlikte seçilemez")

        oid, core, o_style, rec_id = self._outfit(outfit)
        if not core:
            raise ValueError("Kombinde en az bir kıyafet (aksesuar dışında) olmalı.")
        core_ids = {it.id for it in core}
        target_ids = []
        for t in items or []:
            tid = t if isinstance(t, int) else t.id
            if tid not in core_ids:
                raise ValueError(f"#{tid} bu kombinin bir parçası değil")
            target_ids.append(tid)
        if "parca" in reasons and not target_ids:
            raise ValueError("'Bir parçayı sevmedim' için hangi parça olduğunu seçin")
        style = style or o_style or nearest_style(core)
        if style not in STYLES:
            raise ValueError(f"Bilinmeyen stil: {style}")

        with self.db.write() as c:
            cur = c.execute(
                "INSERT INTO feedback(outfit_id, recommendation_id, rating, reasons, comment, style, item_ids) "
                "VALUES (?,?,?,?,?,?,?)",
                (oid, rec_id, rating, json.dumps(reasons), (comment or "").strip() or None, style,
                 json.dumps(target_ids)))
            fid = cur.lastrowid
        model = self.rebuild()
        return {"id": fid, "message": self._message(rating, reasons, core, target_ids, style, model)}

    def delete_feedback(self, feedback_id: int) -> None:
        with self.db.write() as c:
            if c.execute("DELETE FROM feedback WHERE id = ?", (feedback_id,)).rowcount == 0:
                raise KeyError(f"{feedback_id} numaralı geri bildirim bulunamadı")
        self.rebuild()

    def reset(self) -> None:
        """Tüm geri bildirimleri ve öğrenilenleri siler."""
        with self.db.write() as c:
            c.execute("DELETE FROM feedback")
        self.rebuild()

    # --------------------------------------------------------------- öğrenme
    def rebuild(self) -> LearnedModel:
        """Tüm geri bildirimleri sırayla oynatır; ağırlıkları ve kalibrasyonu kaydeder."""
        items_by_id = self._all_items()
        weights: dict = defaultdict(float)
        counts: Counter = Counter()
        temp = 0.0
        formality = {s: 0.0 for s in STYLES}
        samples = []                                   # toplu model için (özellikler, y)
        rows = self._rows()
        for r in rows:
            core = [items_by_id[i] for i in json.loads(r["item_ids"]) if i in items_by_id]
            if not core:
                continue
            reasons = json.loads(r["reasons"] or "[]")
            targets = set(json.loads(r["fb_items"] or "[]"))
            feats = outfit_features(core)
            y = 1.0 if r["rating"] > 0 else 0.0
            p = _sigmoid(sum(weights[f] for f in feats))
            for f in feats:
                step = LR * _focus(f, reasons, targets, items_by_id) * (y - p)
                weights[f] = max(-W_MAX, min(W_MAX, weights[f] + step))
                counts[f] += 1
            samples.append((feats, y))
            style = r["style"] if r["style"] in STYLES else nearest_style(core)
            if "ince" in reasons:
                temp = min(TEMP_MAX, temp + TEMP_STEP)
            if "kalin" in reasons:
                temp = max(-TEMP_MAX, temp - TEMP_STEP)
            if "fazla_resmi" in reasons:
                formality[style] = max(-FORMALITY_MAX, formality[style] - FORMALITY_STEP)
            if "fazla_gunluk" in reasons:
                formality[style] = min(FORMALITY_MAX, formality[style] + FORMALITY_STEP)

        batch = self._fit_batch(samples) if len(samples) >= BATCH_MIN else {}
        with self.db.write() as c:
            c.execute("DELETE FROM preference_weights")
            c.executemany("INSERT INTO preference_weights(feature, weight, n) VALUES (?,?,?)",
                          [(f, w, counts[f]) for f, w in weights.items() if abs(w) > 1e-9]
                          + [(BATCH_PREFIX + f, w, counts.get(f, 0)) for f, w in batch.items()])
        self.db.set_setting(SETTING_KEY, {"temp_offset": temp,
                                          "formality": {s: v for s, v in formality.items() if v},
                                          "n": len(samples)})
        return self.model()

    @staticmethod
    def _fit_batch(samples) -> dict:
        """L2 düzenlemeli lojistik regresyon (Newton-Raphson / IRLS), numpy ile."""
        vocab = sorted({f for feats, _ in samples for f in feats})
        index = {f: i for i, f in enumerate(vocab)}
        X = np.zeros((len(samples), len(vocab) + 1))
        X[:, -1] = 1.0                                        # sabit terim
        y = np.array([s[1] for s in samples])
        for row, (feats, _) in enumerate(samples):
            for f in feats:
                X[row, index[f]] = 1.0
        w = np.zeros(X.shape[1])
        reg = np.full(X.shape[1], BATCH_L2)
        reg[-1] = 1e-3                                        # sabit terim neredeyse serbest
        for _ in range(25):
            p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
            grad = X.T @ (p - y) + reg * w
            H = (X * (p * (1 - p))[:, None]).T @ X + np.diag(reg)
            step = np.linalg.solve(H, grad)
            w -= step
            if np.max(np.abs(step)) < 1e-6:
                break
        return {f: float(np.clip(w[i], -W_MAX, W_MAX)) for f, i in index.items() if abs(w[i]) > 1e-6}

    def model(self) -> LearnedModel:
        """Kaydedilmiş ağırlıklardan modeli yükler (hızlı; her öneride çağrılır)."""
        calib = self.db.get_setting(SETTING_KEY) or {}
        m = LearnedModel(n=int(calib.get("n", 0)), temp_offset=float(calib.get("temp_offset", 0.0)),
                         formality=dict(calib.get("formality", {})))
        for r in self.db.query("SELECT feature, weight, n FROM preference_weights"):
            if r["feature"].startswith(BATCH_PREFIX):
                m.batch[r["feature"][len(BATCH_PREFIX):]] = r["weight"]
            else:
                m.weights[r["feature"]] = r["weight"]
                m.counts[r["feature"]] = r["n"]
        rows = self._rows()
        if not rows:
            return m
        latest = {}
        for r in rows:
            latest[r["signature"]] = r
        for sig, r in latest.items():
            reasons = json.loads(r["reasons"] or "[]")
            calib_only = bool(reasons) and all(REASONS[x].kind in ("temp", "formality") for x in reasons)
            if r["rating"] > 0:
                m.liked.add(sig)
            elif not calib_only:
                m.disliked.add(sig)
        self._build_taste(m, rows)
        return m

    def _build_taste(self, m: LearnedModel, rows) -> None:
        items_by_id = self._all_items()
        embs = [it.embedding for it in items_by_id.values()
                if it.is_active and it.embedding is not None]
        if not embs or len({len(e) for e in embs}) != 1:
            return
        mean = np.mean(np.stack(embs).astype(np.float64), axis=0)
        taste: dict = defaultdict(lambda: np.zeros_like(mean))
        used = 0
        for r in rows:
            reasons = json.loads(r["reasons"] or "[]")
            if reasons and all(REASONS[x].kind in ("temp", "formality") for x in reasons):
                continue                                   # yalnızca ayar geri bildirimi: zevk değil
            targets = set(json.loads(r["fb_items"] or "[]"))
            ids = json.loads(r["item_ids"])
            if targets:
                ids = [i for i in ids if i in targets]
            sign = 1.0 if r["rating"] > 0 else -1.0
            any_emb = False
            for i in ids:
                it = items_by_id.get(i)
                if it is None or it.embedding is None or len(it.embedding) != len(mean):
                    continue
                v = np.asarray(it.embedding, dtype=np.float64) - mean
                n = np.linalg.norm(v)
                if n > 1e-9:
                    taste[it.slot] += sign * v / n
                    any_emb = True
            used += any_emb
        m.n_clip = used
        if used < CLIP_MIN:
            return
        m.emb_mean = mean
        for slot, v in taste.items():
            n = np.linalg.norm(v)
            if n > 1e-9:
                m.taste[slot] = v / n

    # --------------------------------------------------------------- açıklama
    def _message(self, rating, reasons, core, targets, style, model: LearnedModel) -> str:
        names = {it.id: it.name for it in core}
        out = []
        if rating > 0:
            if "renk_guzel" in reasons:
                colors = sorted({it.primary_color for it in core if it.slot != "outer"})
                out.append(f"{' + '.join(colors)} renkleri daha sık önerilecek.")
            if "tarz_uygun" in reasons:
                out.append("Bu tarzdaki kombinler (parça türleri ve birleşimleri) öne çıkacak.")
            if "rahat" in reasons:
                out.append("Bu kombindeki rahat parça türleri öne çıkacak.")
            if not out:
                out.append("Bu kombine ve benzerlerine daha yüksek puan verilecek.")
        else:
            if "renk" in reasons:
                colors = sorted({it.primary_color for it in core if it.slot != "outer"})
                out.append(f"{' + '.join(colors)} birleşimi daha az önerilecek.")
            if "parca" in reasons:
                out.append(f"{', '.join(names[t] for t in targets)} daha az önerilecek.")
            if "tarz" in reasons:
                out.append("Bu tarzdaki kombinler (parça türleri ve birleşimleri) daha az önerilecek.")
            if "rahat_degil" in reasons:
                out.append("Daha rahat parçalar tercih edilecek.")
            calib_only = bool(reasons) and all(REASONS[x].kind in ("temp", "formality") for x in reasons)
            if not calib_only:
                out.append("Bu kombin, başka seçenek varken tekrar önerilmeyecek.")
        if {"ince", "kalin"} & set(reasons):
            t = model.temp_offset
            out.append(f"Kombinler artık {abs(t):.0f}°C daha {'kalın' if t > 0 else 'ince'} hazırlanacak."
                       if t else "Sıcaklık ayarı sıfırlandı (önceki geri bildirimlerle dengelendi).")
        if {"fazla_resmi", "fazla_gunluk"} & set(reasons):
            b = model.formality_bias(style)
            sty = STYLES[style][0]
            out.append(f"{sty} kombinler biraz daha {'gündelik' if b < 0 else 'resmî'} seçilecek." if b
                       else f"{sty} kombinlerin resmiyet ayarı sıfırlandı.")
        return "Öğrendiğim: " + " ".join(out)

    # --------------------------------------------------------------- ekranlar
    def log(self, limit: int | None = 50) -> list[dict]:
        sql = """SELECT f.id, f.rating, f.reasons, f.comment, f.style, f.item_ids AS fb_items, f.created_at,
                        o.item_ids FROM feedback f JOIN outfits o ON o.id = f.outfit_id ORDER BY f.id DESC"""
        rows = self.db.query(sql + (f" LIMIT {int(limit)}" if limit else ""))
        items_by_id = self._all_items()
        out = []
        for r in rows:
            targets = json.loads(r["fb_items"] or "[]")
            out.append({
                "id": r["id"], "rating": r["rating"], "date": r["created_at"][:10],
                "reasons": json.loads(r["reasons"] or "[]"), "comment": r["comment"], "style": r["style"],
                "items": [items_by_id[i] for i in json.loads(r["item_ids"]) if i in items_by_id],
                "targets": [items_by_id[i] for i in targets if i in items_by_id],
            })
        return out

    def summary(self, top: int = 6) -> dict:
        """'Öğrendiklerim' ekranı: en çok sevilen / sevilmeyen özellikler ve ayarlar."""
        m = self.model()
        items_by_id = self._all_items()
        merged = dict(m.weights)
        if m.batch:
            for f in set(merged) | set(m.batch):
                merged[f] = 0.5 * m.weights.get(f, 0.0) + 0.5 * m.batch.get(f, 0.0)
        shown = {f: w for f, w in merged.items() if not f.startswith("outfit:") and abs(w) >= 0.05}
        liked = sorted(((f, w) for f, w in shown.items() if w > 0), key=lambda x: -x[1])[:top]
        disliked = sorted(((f, w) for f, w in shown.items() if w < 0), key=lambda x: x[1])[:top]
        ratings = Counter(r["rating"] for r in self.db.query("SELECT rating FROM feedback"))
        return {
            "n": m.n, "likes": ratings.get(1, 0), "dislikes": ratings.get(-1, 0), "mode": m.mode,
            "preference_weight": m.preference_weight, "temp_offset": m.temp_offset,
            "formality": {s: v for s, v in m.formality.items() if v},
            "liked": [(feature_label(f, items_by_id), w) for f, w in liked],
            "disliked": [(feature_label(f, items_by_id), w) for f, w in disliked],
            "liked_outfits": len(m.liked), "disliked_outfits": len(m.disliked),
            "batch_in": max(0, BATCH_MIN - m.n),
        }
