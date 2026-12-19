"""Renk tespiti ve renk uyumu.

1) extract_colors(): fotoğraftaki baskın renkleri bulur.
   - Kenar piksellerinden arka plan rengi tahmin edilir ve benzer pikseller atılır
     (kıyafeti düz bir zemin/yatak/duvar önünde çekmek en iyi sonucu verir).
   - Kalan pikseller CIELAB uzayında K-means ile kümelenir. Lab, insan gözünün
     renk farkı algısına RGB'den çok daha yakındır.
   - Her küme, aşağıdaki Türkçe paletteki en yakın renge eşlenir.
2) pair_harmony() / outfit_color_analysis(): renk teorisine dayalı uyum puanı.
"""
from __future__ import annotations

import colorsys
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True)
class NamedColor:
    name: str
    hex: str
    neutral: bool  # nötr renkler (siyah, beyaz, gri, lacivert, bej, kot mavisi...) her şeyle uyar

    @property
    def rgb(self) -> tuple[int, int, int]:
        h = self.hex.lstrip("#")
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))

    @property
    def hue(self) -> float:
        r, g, b = (v / 255 for v in self.rgb)
        return colorsys.rgb_to_hls(r, g, b)[0] * 360


PALETTE: list[NamedColor] = [
    NamedColor("siyah", "#1e1e1e", True),
    NamedColor("antrasit", "#3b3d40", True),
    NamedColor("gri", "#8a8a8a", True),
    NamedColor("açık gri", "#c0c0c0", True),
    NamedColor("beyaz", "#f6f6f4", True),
    NamedColor("krem", "#efe6cf", True),
    NamedColor("bej", "#d3bf9e", True),
    NamedColor("taş", "#d4ccbd", True),       # açık gri-bej arası (keten, ekru)
    NamedColor("kahverengi", "#5e3c24", True),
    NamedColor("taba", "#a3622c", True),
    NamedColor("lacivert", "#1d2742", True),
    NamedColor("kot mavisi", "#4b6a90", True),
    NamedColor("haki", "#6e6a42", True),
    NamedColor("mavi", "#2c5fc9", False),
    NamedColor("açık mavi", "#93bde9", False),
    NamedColor("turkuaz", "#22b0ad", False),
    NamedColor("yeşil", "#2f8a4f", False),
    NamedColor("zeytin yeşili", "#55662c", False),
    NamedColor("açık yeşil", "#99d39a", False),
    NamedColor("sarı", "#f1d12c", False),
    NamedColor("hardal", "#c69e22", False),
    NamedColor("turuncu", "#ef8424", False),
    NamedColor("kırmızı", "#c5202e", False),
    NamedColor("bordo", "#6a1a2a", False),
    NamedColor("pembe", "#f0a0be", False),
    NamedColor("pudra", "#efc8c6", False),    # soluk/pastel pembe
    NamedColor("fuşya", "#cf2c88", False),
    NamedColor("mor", "#673d9e", False),
    NamedColor("lila", "#b8a1d7", False),
]
COLOR_BY_NAME = {c.name: c for c in PALETTE}
COLOR_NAMES = [c.name for c in PALETTE]


def color_info(name: str) -> NamedColor:
    """Bilinmeyen renk adları nötr kabul edilir (güvenli varsayım)."""
    return COLOR_BY_NAME.get(name, NamedColor(name, "#888888", True))


# ---------------------------------------------------------------- renk uzayı
def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB (0-255) → CIELAB (D65). Girdi şekli (..., 3)."""
    c = np.asarray(rgb, dtype=float) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = (c @ m.T) / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    lab_l = 116 * f[..., 1] - 16
    lab_a = 500 * (f[..., 0] - f[..., 1])
    lab_b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([lab_l, lab_a, lab_b], axis=-1)


_PALETTE_LAB = rgb_to_lab(np.array([c.rgb for c in PALETTE]))


def nearest_color(rgb) -> NamedColor:
    lab = rgb_to_lab(np.asarray(rgb, dtype=float)[None])[0]
    d = np.linalg.norm(_PALETTE_LAB - lab, axis=1)
    return PALETTE[int(np.argmin(d))]


def _kmeans(x: np.ndarray, k: int, iters: int = 25, seed: int = 0):
    """Küçük, bağımlılıksız K-means (k-means++ başlangıcı)."""
    rng = np.random.default_rng(seed)
    n = len(x)
    k = max(1, min(k, n))
    centers = [x[rng.integers(n)]]
    for _ in range(1, k):
        d = np.min(((x[:, None, :] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
        if d.sum() <= 1e-9:
            break
        centers.append(x[rng.choice(n, p=d / d.sum())])
    c = np.array(centers)
    labels = np.zeros(n, dtype=int)
    for _ in range(iters):
        labels = np.argmin(((x[:, None, :] - c[None]) ** 2).sum(-1), axis=1)
        new_c = np.array([x[labels == j].mean(0) if np.any(labels == j) else c[j] for j in range(len(c))])
        if np.allclose(new_c, c, atol=1e-3):
            break
        c = new_c
    return c, labels


def _foreground_pixels(img: Image.Image) -> np.ndarray:
    """Arka planı atıp kıyafet piksellerini (N, 3) döndürür."""
    rgba = ImageOps.exif_transpose(img).convert("RGBA")
    rgba.thumbnail((160, 160))
    arr = np.asarray(rgba).astype(float)
    rgb = arr[..., :3]
    mask = arr[..., 3] > 128  # şeffaf PNG (ör. rembg çıktısı) desteği

    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    bg = np.median(border, axis=0)
    border_uniform = np.median(np.linalg.norm(border - bg, axis=1)) < 30
    if border_uniform:
        mask &= np.linalg.norm(rgb - bg, axis=-1) > 45

    if mask.sum() < 0.05 * mask.size:  # kıyafet zeminle aynı renkteyse: merkezi kullan
        h, w = mask.shape
        mask = np.zeros_like(mask)
        mask[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = True
    return rgb[mask]


def _lit_color(members_rgb: np.ndarray, members_lab: np.ndarray) -> np.ndarray:
    """Kümenin "iyi aydınlanmış" rengi: gölgeler (en koyu %50) ve parlamalar (en açık %10)
    dışarıda bırakılarak ortalama alınır. Fotoğrafta beyaz bir elbise gölgeler yüzünden
    ortalamada açık gri görünür; kumaşın gerçek rengi aydınlık bölgelerdedir."""
    if len(members_rgb) < 20:
        return members_rgb.mean(0)
    lo, hi = np.percentile(members_lab[:, 0], [50, 90])
    sel = (members_lab[:, 0] >= lo) & (members_lab[:, 0] <= hi)
    return members_rgb[sel].mean(0) if sel.any() else members_rgb.mean(0)


def extract_colors(img: Image.Image, k: int = 4, min_ratio: float = 0.10) -> list[dict]:
    """Baskın renkler: [{'name', 'hex', 'ratio', 'neutral'}], orana göre azalan."""
    px = _foreground_pixels(img)
    if len(px) > 6000:
        px = px[np.random.default_rng(0).choice(len(px), 6000, replace=False)]
    lab = rgb_to_lab(px)
    centers_lab, labels = _kmeans(lab, k)
    merged: dict[str, dict] = {}
    for j in range(len(centers_lab)):
        members = px[labels == j]
        if len(members) == 0:
            continue
        named = nearest_color(_lit_color(members, lab[labels == j]))
        e = merged.setdefault(named.name, {"name": named.name, "neutral": named.neutral, "n": 0, "rgb_sum": np.zeros(3)})
        e["n"] += len(members)
        e["rgb_sum"] += members.sum(0)
    total = sum(e["n"] for e in merged.values())
    out = []
    for e in merged.values():
        ratio = e["n"] / total
        if ratio < min_ratio:
            continue
        r, g, b = (int(round(v)) for v in e["rgb_sum"] / e["n"])
        out.append({"name": e["name"], "hex": f"#{r:02x}{g:02x}{b:02x}", "ratio": round(ratio, 3), "neutral": e["neutral"]})
    out.sort(key=lambda d: d["ratio"], reverse=True)
    return out


# ---------------------------------------------------------------- uyum
_SPECIAL_PAIRS = {
    frozenset(("siyah", "lacivert")): 0.55,     # birbirine çok yakın koyular: "yanlışlıkla" gibi durur
    frozenset(("siyah", "kahverengi")): 0.6,
    frozenset(("siyah", "beyaz")): 1.0,
    frozenset(("lacivert", "beyaz")): 1.0,
    frozenset(("lacivert", "bej")): 0.95,
    frozenset(("kot mavisi", "beyaz")): 1.0,
}


def hue_distance(a: float, b: float) -> float:
    d = abs(a - b) % 360
    return min(d, 360 - d)


@lru_cache(maxsize=4096)
def pair_harmony(c1: str, c2: str) -> float:
    """İki renk arasındaki uyum (0-1)."""
    special = _SPECIAL_PAIRS.get(frozenset((c1, c2)))
    if special is not None:
        return special
    from .fashion import color_harmony           # stil bilgisindeki 80 renk çifti (data/fashion/colors.json)
    known = color_harmony(c1, c2) if c1 != c2 else None
    if known is not None:
        return known
    a, b = color_info(c1), color_info(c2)
    if c1 == c2:
        return 0.85 if a.neutral else 0.75          # ton sür ton
    if a.neutral and b.neutral:
        return 0.9
    if a.neutral or b.neutral:
        return 0.9
    dh = hue_distance(a.hue, b.hue)
    if dh < 35:
        return 0.8    # analog (komşu tonlar)
    if dh >= 150:
        return 0.72   # tamamlayıcı (karşıt tonlar)
    if dh >= 105:
        return 0.6    # üçlü / bölünmüş tamamlayıcı
    return 0.4        # çatışan tonlar


def harmony_kind(c1: str, c2: str) -> str:
    a, b = color_info(c1), color_info(c2)
    if a.neutral or b.neutral:
        return "nötr"
    if c1 == c2:
        return "ton sür ton"
    dh = hue_distance(a.hue, b.hue)
    if dh < 35:
        return "analog"
    if dh >= 150:
        return "tamamlayıcı"
    if dh >= 105:
        return "üçlü"
    return "çatışan"


def outfit_color_analysis(colors: list[str], patterns: list[str]) -> dict:
    """Kombinin ana renklerinden uyum puanı, renklilik ve kısa açıklama üretir."""
    pairs = list(combinations(colors, 2))
    harmony = float(np.mean([pair_harmony(a, b) for a, b in pairs])) if pairs else 0.8
    chromatic = sorted({c for c in colors if not color_info(c).neutral})
    patterned = sum(1 for p in patterns if p and p != "duz")
    penalty = 0.15 * max(0, len(chromatic) - 2) + 0.2 * max(0, patterned - 1)
    score = float(np.clip(harmony - penalty, 0.0, 1.0))
    colorfulness = sum(1 for c in colors if not color_info(c).neutral) / max(1, len(colors))

    if not chromatic:
        note = "Nötr tonlardan oluşan dengeli, kolay uyumlu bir kombin"
    elif len(chromatic) == 1:
        note = f"{chromatic[0].capitalize()} rengi nötr tonlarla dengelenmiş"
    elif len(chromatic) == 2:
        kind = harmony_kind(*chromatic)
        note = {
            "analog": f"{chromatic[0].capitalize()} ve {chromatic[1]} komşu tonlar (analog uyum)",
            "tamamlayıcı": f"{chromatic[0].capitalize()} ve {chromatic[1]} tamamlayıcı renkler — canlı kontrast",
            "üçlü": f"{chromatic[0].capitalize()} ve {chromatic[1]} cesur ama dengeli bir eşleşme",
        }.get(kind, f"{chromatic[0].capitalize()} ve {chromatic[1]} dikkat çekici bir renk karışımı")
    else:
        note = "Çok renkli, iddialı bir kombin"
    if patterned > 1:
        note += "; birden fazla desenli parça var"
    return {"score": score, "colorfulness": colorfulness, "note": note}
