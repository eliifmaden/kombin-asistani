"""Deneme gardırobu: kendi fotoğraflarınızı yüklemeden önce sistemi test etmek için
basit çizimlerden oluşan sahte kıyafetler üretir. Ayrı bir veri klasörüne yazılır,
gerçek gardırobunuza karışmaz.
"""
from __future__ import annotations

from PIL import Image, ImageDraw

from .colors import COLOR_BY_NAME
from .taxonomy import CATEGORIES

# (kategori, renk, desen)
DEMO_ITEMS = [
    ("tisort", "beyaz", "duz"), ("tisort", "kırmızı", "duz"), ("gomlek", "açık mavi", "duz"),
    ("gomlek", "beyaz", "duz"), ("kazak", "gri", "duz"), ("kazak", "bordo", "duz"),
    ("sweatshirt", "siyah", "baskili"),
    ("kot", "kot mavisi", "duz"), ("pantolon", "siyah", "duz"), ("pantolon", "bej", "duz"),
    ("esofman_alti", "gri", "duz"), ("sort", "lacivert", "duz"),
    ("elbise", "siyah", "duz"),
    ("mont", "siyah", "duz"), ("kaban", "bej", "duz"), ("ceket", "lacivert", "duz"),
    ("yagmurluk", "sarı", "duz"),
    ("spor_ayakkabi", "beyaz", "duz"), ("klasik_ayakkabi", "kahverengi", "duz"),
    ("bot", "siyah", "duz"), ("sandalet", "taba", "duz"),
    # Aşama 3: aksesuarlar
    ("canta", "siyah", "duz"), ("canta", "taba", "duz"), ("sirt_cantasi", "lacivert", "duz"),
    ("bere", "gri", "duz"), ("atki", "bordo", "duz"), ("eldiven", "siyah", "duz"),
    ("gozluk", "siyah", "duz"), ("taki", "hardal", "duz"),
]


def draw_garment(category: str, color: str, size: int = 400) -> Image.Image:
    """Kategoriye göre basit bir siluet çizer (beyaz olmayan, düz gri-beyaz zemin)."""
    bg = (236, 238, 240)
    img = Image.new("RGB", (size, size), bg)
    d = ImageDraw.Draw(img)
    fill = COLOR_BY_NAME[color].rgb
    s = size / 100
    slot = CATEGORIES[category].slot

    def poly(points):
        d.polygon([(x * s, y * s) for x, y in points], fill=fill)

    if slot == "top" or category in ("ceket", "hirka", "mont", "yagmurluk"):
        poly([(30, 15), (70, 15), (90, 35), (80, 45), (70, 38), (70, 85), (30, 85), (30, 38), (20, 45), (10, 35)])
    elif category == "kaban":
        poly([(30, 10), (70, 10), (90, 30), (82, 60), (72, 35), (75, 95), (25, 95), (28, 35), (18, 60), (10, 30)])
    elif slot == "bottom" and category == "etek":
        poly([(35, 15), (65, 15), (80, 80), (20, 80)])
    elif slot == "bottom":
        length = 50 if category == "sort" else 88
        poly([(28, 10), (72, 10), (75, length), (54, length), (50, 35), (46, length), (25, length)])
    elif slot == "dress":
        poly([(38, 8), (62, 8), (64, 35), (82, 92), (18, 92), (36, 35)])
    elif category in ("canta", "sirt_cantasi"):
        d.arc([35 * s, 18 * s, 65 * s, 58 * s], 180, 360, fill=fill, width=int(4 * s))
        d.rounded_rectangle([22 * s, 38 * s, 78 * s, 85 * s], radius=8 * s, fill=fill)
    elif category == "gozluk":
        for x0 in (15, 55):
            d.ellipse([x0 * s, 40 * s, (x0 + 30) * s, 62 * s], fill=fill)
        d.line([45 * s, 48 * s, 55 * s, 48 * s], fill=fill, width=int(3 * s))
    elif slot in ("accessory", "other"):
        d.ellipse([25 * s, 25 * s, 75 * s, 75 * s], fill=fill)
    else:  # ayakkabı
        h = 30 if category == "bot" else 16
        for x0 in (12, 55):
            d.rounded_rectangle([x0 * s, (70 - h) * s, (x0 + 33) * s, 75 * s], radius=6 * s, fill=fill)
    return img


def create_demo_wardrobe(wardrobe) -> list:
    """Deneme kıyafetlerini gardıroba ekler (CLIP kullanmadan; tür bilinen çizimler)."""
    from .colors import extract_colors
    added = []
    for category, color, pattern in DEMO_ITEMS:
        img = draw_garment(category, color)
        analysis = {"colors": extract_colors(img), "primary_color": color}
        added.append(wardrobe.add_item(img, category, primary_color=color, pattern=pattern, analysis=analysis))
    return added
