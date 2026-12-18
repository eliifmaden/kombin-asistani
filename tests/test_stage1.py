"""Aşama 1 otomatik testleri (CLIP gerektirmez, saniyeler içinde çalışır).

Çalıştırma:  python -m unittest tests.test_stage1 -v
"""
import datetime as dt
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from kombin.colors import extract_colors, nearest_color, outfit_color_analysis, pair_harmony
from kombin.config import Config
from kombin.db import Database
from kombin.demo import create_demo_wardrobe, draw_garment
from kombin.recommender import Context, Recommender, target_warmth
from kombin.ui_html import render_outfits, render_wardrobe
from kombin.wardrobe import Wardrobe


def solid_on_background(rgb, bg=(240, 240, 240), size=200):
    img = Image.new("RGB", (size, size), bg)
    ImageDraw.Draw(img).rectangle([50, 40, 150, 170], fill=rgb)
    return img


class TempWardrobeMixin:
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = Config(Path(self.tmp.name)).ensure()
        self.db = Database(self.config.db_path)
        self.wardrobe = Wardrobe(self.db, self.config)
        self.rec = Recommender(self.db, self.wardrobe)

    def tearDown(self):
        self.db.conn.close()
        self.tmp.cleanup()


class TestColors(unittest.TestCase):
    def test_nearest_color_names(self):
        self.assertEqual(nearest_color((20, 30, 70)).name, "lacivert")
        self.assertEqual(nearest_color((200, 30, 40)).name, "kırmızı")
        self.assertEqual(nearest_color((250, 250, 250)).name, "beyaz")

    def test_extract_ignores_background(self):
        for rgb, expected in [((29, 39, 66), "lacivert"), ((197, 32, 46), "kırmızı"),
                              ((47, 138, 79), "yeşil"), ((20, 20, 20), "siyah")]:
            colors = extract_colors(solid_on_background(rgb))
            self.assertEqual(colors[0]["name"], expected, colors)
            self.assertNotIn("açık gri", [c["name"] for c in colors])  # zemin atılmış olmalı

    def test_white_garment_on_white_background_falls_back(self):
        img = solid_on_background((246, 246, 244), bg=(250, 250, 250))
        self.assertEqual(extract_colors(img)[0]["name"], "beyaz")

    def test_harmony_rules(self):
        self.assertGreaterEqual(pair_harmony("lacivert", "beyaz"), 0.9)      # klasik nötr ikili
        self.assertGreater(pair_harmony("mavi", "turuncu"), pair_harmony("kırmızı", "yeşil") - 0.01)
        self.assertLess(pair_harmony("kırmızı", "mor"), 0.7)               # çatışan tonlar
        loud = outfit_color_analysis(["kırmızı", "yeşil", "mor", "sarı"], ["duz"] * 4)
        calm = outfit_color_analysis(["beyaz", "kot mavisi", "beyaz"], ["duz"] * 3)
        self.assertGreater(calm["score"], loud["score"])
        clash = outfit_color_analysis(["beyaz", "gri"], ["cizgili", "kareli"])
        self.assertLess(clash["score"], outfit_color_analysis(["beyaz", "gri"], ["duz", "kareli"])["score"])


class TestWardrobe(TempWardrobeMixin, unittest.TestCase):
    def test_add_list_update_delete(self):
        item = self.wardrobe.add_item(draw_garment("kazak", "bordo"), "kazak")
        self.assertEqual(item.slot, "top")
        self.assertEqual(item.primary_color, "bordo")
        self.assertEqual(item.warmth, 4)
        self.assertTrue((self.config.data_dir / item.image_path).exists())
        self.assertEqual(item.name, "Bordo kazak")

        item = self.wardrobe.update_item(item.id, category="hirka", primary_color="gri")
        self.assertEqual(item.slot, "outer")
        self.assertEqual(item.primary_color, "gri")
        self.assertEqual(item.colors[0]["name"], "gri")

        self.wardrobe.delete_item(item.id)                  # yumuşak silme
        self.assertEqual(self.wardrobe.list_items(), [])
        self.assertIsNotNone(self.wardrobe.get(item.id))
        self.wardrobe.restore_item(item.id)
        self.assertEqual(len(self.wardrobe.list_items()), 1)
        path = self.config.data_dir / item.image_path
        self.wardrobe.delete_item(item.id, hard=True)       # kalıcı silme
        self.assertIsNone(self.wardrobe.get(item.id))
        self.assertFalse(path.exists())

    def test_invalid_category_rejected(self):
        with self.assertRaises(ValueError):
            self.wardrobe.add_item(draw_garment("tisort", "beyaz"), None)   # tagger yok, tür yok

    def test_rotated_png_with_alpha(self):
        img = Image.new("RGBA", (120, 120), (0, 0, 0, 0))
        ImageDraw.Draw(img).rectangle([20, 20, 100, 100], fill=(197, 32, 46, 255))
        item = self.wardrobe.add_item(img, "tisort")
        self.assertEqual(item.primary_color, "kırmızı")

    def test_persistence_with_work_copy(self):
        self.wardrobe.add_item(draw_garment("kot", "kot mavisi"), "kot")
        work = Path(self.tmp.name) / "work.db"
        persist = Path(self.tmp.name) / "persist.db"
        db2 = Database(persist, work_copy=work)
        Wardrobe(db2, self.config).add_item(draw_garment("tisort", "beyaz"), "tisort")
        db2.conn.close()
        db3 = Database(persist)                               # "yeni Colab oturumu"
        self.assertEqual(len(Wardrobe(db3, self.config).list_items()), 1)
        db3.conn.close()


class TestRecommender(TempWardrobeMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        create_demo_wardrobe(self.wardrobe)

    def test_target_warmth_monotonic(self):
        temps = [-5, 0, 8, 15, 22, 30]
        vals = [target_warmth(t) for t in temps]
        self.assertEqual(vals, sorted(vals, reverse=True))

    def test_structure_and_styles(self):
        outfits = self.rec.recommend(Context(date=dt.date(2026, 4, 10), temperature=18))
        self.assertEqual({o.style for o in outfits}, {"gunluk", "spor", "klasik", "sik"})
        for o in outfits:
            slots = [it.slot for it in o.items]
            self.assertTrue(("top" in slots and "bottom" in slots) or "dress" in slots, slots)
            self.assertEqual(len(slots), len(set(slots)), "aynı bölümden iki parça olmamalı")
            self.assertTrue(o.reasons)
            self.assertIsNotNone(o.recommendation_id)
        self.assertEqual(len({o.signature for o in outfits}), len(outfits), "kombinler farklı olmalı")

    def test_cold_weather(self):
        for o in self.rec.recommend(Context(date=dt.date(2026, 1, 15), temperature=2)):
            cats = {it.category for it in o.items}
            self.assertTrue(any(it.slot == "outer" for it in o.items), f"soğukta dış giyim yok: {cats}")
            self.assertFalse(cats & {"sort", "sandalet"}, cats)

    def test_hot_weather(self):
        for o in self.rec.recommend(Context(date=dt.date(2026, 7, 15), temperature=32)):
            cats = {it.category for it in o.items}
            self.assertFalse(any(it.slot == "outer" for it in o.items), cats)
            self.assertNotIn("kazak", cats)

    def test_rain_avoids_sandals(self):
        for o in self.rec.recommend(Context(date=dt.date(2026, 6, 1), temperature=24, rain=True)):
            self.assertNotIn("sandalet", {it.category for it in o.items})

    def test_style_formality(self):
        outfits = {o.style: o for o in self.rec.recommend(Context(temperature=18))}
        f = lambda o: sum(it.formality for it in o.items) / len(o.items)
        self.assertGreater(f(outfits["klasik"]), f(outfits["spor"]) + 1.5)

    def test_avoids_repeating_worn_outfit(self):
        day = dt.date(2026, 4, 10)
        ctx = Context(date=day, temperature=18)
        first = self.rec.recommend(ctx, styles=["gunluk"])[0]
        self.rec.mark_worn(first, date=day - dt.timedelta(days=1))
        second = self.rec.recommend(ctx, styles=["gunluk"])[0]
        self.assertNotEqual(first.signature, second.signature)
        self.assertEqual(len(self.rec.wear_history(days=3650)), 1)

    def test_season_fallback_without_temperature(self):
        outfits = self.rec.recommend(Context(date=dt.date(2026, 1, 20)))   # sıcaklık yok → kış ortalaması
        self.assertTrue(all(any(it.slot == "outer" for it in o.items) for o in outfits))
        self.assertIn("tahmini", outfits[0].reasons[0])

    def test_empty_wardrobe_message(self):
        for it in self.wardrobe.list_items():
            self.wardrobe.delete_item(it.id)
        with self.assertRaises(ValueError):
            self.rec.recommend(Context(temperature=18))

    def test_html_render(self):
        outfits = self.rec.recommend(Context(temperature=18), save=False)
        html = render_outfits(outfits, self.wardrobe)
        self.assertIn("data:image/jpeg;base64", html)
        self.assertIn("Uyum puanı", html)
        self.assertIn("kb-card", render_wardrobe(self.wardrobe.list_items(), self.wardrobe))


if __name__ == "__main__":
    unittest.main(verbosity=2)
