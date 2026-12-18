"""Aşama 3 testleri: geçmiş, favoriler, ayarlanabilir tekrar önleme, aksesuarlar
ve gerçek fotoğraf testinden sonra yapılan sınıflandırma / renk iyileştirmeleri.

    python -m unittest tests.test_stage3 -v
"""
import datetime as dt
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from kombin.colors import _lit_color, nearest_color, rgb_to_lab
from kombin.config import Config
from kombin.db import Database
from kombin.demo import create_demo_wardrobe, draw_garment
from kombin.history import History
from kombin.recommender import Context, Outfit, Recommender, RepeatPrefs, outfit_signature
from kombin.taxonomy import CATEGORIES, OUTFIT_SLOTS, SLOTS, default_seasons
from kombin.ui_html import render_favorites, render_history, render_outfits, render_stats
from kombin.wardrobe import Wardrobe
from kombin.weather import Location, WeatherClient, build_context

TODAY = dt.date.today()
COLD_ACC = {"bere", "atki", "eldiven"}


class Base(unittest.TestCase):
    demo = True

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = Config(Path(self.tmp.name)).ensure()
        self.db = Database(self.config.db_path)
        self.wardrobe = Wardrobe(self.db, self.config)
        self.rec = Recommender(self.db, self.wardrobe)
        self.hist = History(self.db, self.wardrobe)
        if self.demo:
            create_demo_wardrobe(self.wardrobe)

    def tearDown(self):
        self.db.conn.close()
        self.tmp.cleanup()

    def by_cat(self, category, color=None):
        return next(it for it in self.wardrobe.list_items()
                    if it.category == category and (color is None or it.primary_color == color))


# ====================================================================== tekrar ayarları
class TestRepeatPrefs(Base):
    demo = False

    def test_item_penalty_levels(self):
        az, normal, cok = RepeatPrefs(item_level="az"), RepeatPrefs(), RepeatPrefs(item_level="cok")
        for p in (az, normal, cok):
            self.assertEqual(p.item_penalty(0), 1.0)
            self.assertEqual(p.item_penalty(None), 0.0)
            seq = [p.item_penalty(d) for d in range(0, 16)]
            self.assertEqual(seq, sorted(seq, reverse=True))          # zamanla azalır
        self.assertEqual(az.item_penalty(5), 0.0)                      # 3 günlük pencere dışında
        self.assertGreater(normal.item_penalty(5), 0.0)
        self.assertEqual(normal.item_penalty(10), 0.0)
        self.assertGreater(cok.item_penalty(10), 0.0)
        self.assertGreater(cok.item_penalty(2), normal.item_penalty(2))
        self.assertGreater(normal.item_penalty(2), az.item_penalty(2))

    def test_outfit_penalty_and_strict(self):
        p = RepeatPrefs(outfit_days=10, favorite_days=4, strict=True)
        self.assertAlmostEqual(p.outfit_penalty(5), 0.5)
        self.assertEqual(p.outfit_penalty(5, favorite=True), 0.0)
        self.assertTrue(p.blocked(5))
        self.assertFalse(p.blocked(5, favorite=True))
        self.assertFalse(RepeatPrefs(outfit_days=10).blocked(1))        # katı mod kapalı
        self.assertEqual(RepeatPrefs(outfit_days=0).outfit_penalty(0), 0.0)

    def test_save_load_and_validation(self):
        self.assertEqual(RepeatPrefs.load(self.db), RepeatPrefs())     # ayar yoksa varsayılan
        RepeatPrefs(outfit_days=21, strict=True, item_level="cok", favorite_days=3).save(self.db)
        db2 = Database(self.config.db_path)                             # yeni oturum
        again = RepeatPrefs.load(db2)
        db2.conn.close()
        self.assertEqual((again.outfit_days, again.strict, again.item_level, again.favorite_days),
                         (21, True, "cok", 3))
        with self.assertRaises(ValueError):
            RepeatPrefs(item_level="hiç")
        self.db.set_setting("repeat_prefs", {"item_level": "bozuk", "x": 1})
        self.assertEqual(RepeatPrefs.load(self.db), RepeatPrefs())     # bozuk ayar → varsayılan
        self.assertIn("14 gün", RepeatPrefs().describe_tr())


class TestRepeatInRecommender(Base):
    def test_strict_mode_never_repeats_recent_outfit(self):
        ctx = Context(date=TODAY, temperature=16)
        first = self.rec.recommend(ctx, styles=["gunluk"])[0]
        for _ in range(3):                                             # her gün aynı kombin
            self.rec.mark_worn(first, TODAY - dt.timedelta(days=1))
        RepeatPrefs(outfit_days=14, strict=True).save(self.db)
        sigs = [o.signature for o in self.rec.recommend(ctx, styles=["gunluk", "spor", "klasik", "sik"],
                                                        n_per_style=3)]
        self.assertNotIn(first.signature, sigs)

    def test_settings_change_novelty(self):
        ctx = Context(date=TODAY, temperature=16)
        o = self.rec.recommend(ctx, styles=["gunluk"], save=False)[0]
        self.rec.mark_worn(o, TODAY - dt.timedelta(days=5))
        item_last, outfit_last = self.rec._wear_stats(TODAY)

        def novelty(prefs):
            return self.rec.score_outfit(o.items, "gunluk", ctx, item_last, outfit_last, prefs)[1]["novelty"]

        relaxed = RepeatPrefs(outfit_days=0, item_level="az")           # 5 gün yeterli
        self.assertEqual(novelty(relaxed), 1.0)
        self.assertLess(novelty(RepeatPrefs()), 1.0)                     # varsayılan: hâlâ ceza var
        self.assertLess(novelty(RepeatPrefs(item_level="cok")), novelty(RepeatPrefs()))


# ====================================================================== favoriler
class TestFavorites(Base):
    def test_add_list_note_remove(self):
        o = self.rec.recommend(Context(date=TODAY, temperature=16), styles=["klasik"])[0]
        self.assertFalse(self.hist.is_favorite(o))
        oid = self.hist.add_favorite(o, note="Ofis")
        self.assertTrue(self.hist.is_favorite(o))
        self.assertTrue(self.hist.is_favorite(oid))
        self.hist.add_favorite(o.items)                                 # tekrar eklemek: kopya olmaz, not kalır
        favs = self.hist.favorites()
        self.assertEqual(len(favs), 1)
        self.assertEqual((favs[0]["note"], favs[0]["times_worn"], favs[0]["complete"]), ("Ofis", 0, True))
        self.hist.add_favorite(oid, note="Cuma ofis")
        self.assertEqual(self.hist.favorites()[0]["note"], "Cuma ofis")
        self.rec.mark_worn(o, TODAY)
        self.assertEqual(self.hist.favorites()[0]["times_worn"], 1)
        self.hist.remove_favorite(oid)
        self.assertEqual(self.hist.favorites(), [])
        with self.assertRaises(KeyError):
            self.hist.add_favorite(99999)

    def test_favorite_raises_preference_and_explains(self):
        ctx = Context(date=TODAY, temperature=16)
        o = self.rec.recommend(ctx, styles=["gunluk"], save=False)[0]
        self.assertEqual(o.components["preference"], 0.5)
        self.hist.add_favorite(o)
        again = [x for x in self.rec.recommend(ctx, styles=["gunluk"], n_per_style=3, save=False)
                 if x.signature == o.signature]
        self.assertTrue(again, "favori kombin yine önerilmeli")
        self.assertGreater(again[0].components["preference"], 0.5)
        self.assertTrue(again[0].favorite)
        self.assertTrue(any("Favori" in r for r in again[0].reasons))

    def test_recommend_from_favorites_respects_weather_and_deleted_items(self):
        warm = Context(date=TODAY, temperature=27, sunny=True)
        summer = Outfit(items=[self.by_cat("tisort", "beyaz"), self.by_cat("sort"), self.by_cat("sandalet")],
                        style="gunluk")
        winter = self.rec.recommend(Context(date=TODAY, temperature=2), styles=["klasik"], save=False)[0]
        self.hist.add_favorite(summer, note="Yaz")
        self.hist.add_favorite(winter, note="Kış")

        cold = self.rec.recommend_favorites(Context(date=TODAY, temperature=2))
        self.assertEqual([o.signature for o in cold], [winter.signature])   # şort soğukta önerilmez
        self.assertTrue(all(o.favorite for o in cold))
        hot = self.rec.recommend_favorites(warm)
        self.assertIn(summer.signature, [o.signature for o in hot])

        self.wardrobe.delete_item(summer.items[0].id)                       # parçalardan biri kaldırıldı
        self.assertNotIn(summer.signature, [o.signature for o in self.rec.recommend_favorites(warm)])
        fav = {f["note"]: f for f in self.hist.favorites()}
        self.assertFalse(fav["Yaz"]["complete"])
        self.assertTrue(fav["Kış"]["complete"])

    def test_favorites_have_shorter_repeat_window(self):
        ctx = Context(date=TODAY, temperature=16)
        o = self.rec.recommend(ctx, styles=["gunluk"], save=False)[0]
        self.rec.mark_worn(o, TODAY - dt.timedelta(days=8))
        item_last, outfit_last = self.rec._wear_stats(TODAY)
        prefs = RepeatPrefs(outfit_days=14, favorite_days=7, item_level="az")
        plain = self.rec.score_outfit(o.items, "gunluk", ctx, item_last, outfit_last, prefs, set())[1]
        fav = self.rec.score_outfit(o.items, "gunluk", ctx, item_last, outfit_last, prefs, {o.signature})[1]
        self.assertLess(plain["novelty"], 1.0)
        self.assertEqual(fav["novelty"], 1.0)


# ====================================================================== geçmiş
class TestHistory(Base):
    def test_wear_log_details_and_delete(self):
        ctx = Context(date=TODAY, temperature=5, city="Ankara, Türkiye", weather_desc="hafif yağmurlu",
                      temp_min=3, temp_max=7, rain=True)
        o = self.rec.recommend(ctx, styles=["klasik"])[0]
        wid = self.rec.mark_worn(o, TODAY)
        log = self.hist.wear_log()
        self.assertEqual(len(log), 1)
        e = log[0]
        self.assertEqual((e["id"], e["style"], e["date"]), (wid, "klasik", TODAY.isoformat()))
        self.assertEqual(e["weather"], "Ankara · hafif yağmurlu · 5°C")
        self.assertEqual({it.id for it in e["items"]}, {it.id for it in o.items})
        self.assertEqual({a.id for a in e["accessories"]}, {a.id for a in o.accessories})
        self.hist.delete_wear(wid)
        self.assertEqual(self.hist.wear_log(), [])
        with self.assertRaises(KeyError):
            self.hist.delete_wear(wid)

    def test_manual_outfit_with_accessory(self):
        items = [self.by_cat("tisort", "beyaz"), self.by_cat("kot"), self.by_cat("spor_ayakkabi"),
                 self.by_cat("canta", "siyah")]
        self.rec.mark_worn(items, TODAY - dt.timedelta(days=2))
        e = self.hist.wear_log()[0]
        self.assertIsNone(e["style"])
        self.assertEqual(len(e["items"]), 3)
        self.assertEqual([a.category for a in e["accessories"]], ["canta"])
        self.assertIn("Kendi kombinim", render_history([e], self.wardrobe))
        with self.assertRaises(ValueError):
            self.rec.mark_worn([self.by_cat("canta", "siyah")], TODAY)    # yalnızca aksesuar olmaz
        # aksesuar da tekrar önlemede sayılır
        item_last, _ = self.rec._wear_stats(TODAY)
        self.assertEqual(item_last[self.by_cat("canta", "siyah").id], 2)

    def test_stats_summary_and_forgotten(self):
        with self.db.write() as c:                                     # parçalar 2 aydır gardıropta
            c.execute("UPDATE items SET created_at = ?", ((TODAY - dt.timedelta(days=60)).isoformat(),))
        a = [self.by_cat("tisort", "beyaz"), self.by_cat("kot"), self.by_cat("spor_ayakkabi")]
        b = [self.by_cat("gomlek", "beyaz"), self.by_cat("pantolon", "siyah"), self.by_cat("klasik_ayakkabi")]
        for d in (1, 3, 5):
            self.rec.mark_worn(a, TODAY - dt.timedelta(days=d))
        self.rec.mark_worn(b, TODAY - dt.timedelta(days=40))

        s = self.hist.summary(days=30)
        self.assertEqual((s["wears"], s["unique_outfits"]), (3, 1))
        self.assertAlmostEqual(s["repeat_rate"], 2 / 3)
        self.assertEqual(s["top_outfit"]["times"], 3)
        self.assertEqual(s["most_worn"][0][1], 3)

        stats = {d["item"].id: d for d in self.hist.item_stats()}
        self.assertEqual(stats[a[0].id]["times_worn"], 3)
        self.assertEqual(stats[a[0].id]["days_since"], 1)

        forgotten = {d["item"].id: d for d in self.hist.forgotten_items(days=30)}
        self.assertNotIn(a[0].id, forgotten)                            # yakın zamanda giyildi
        self.assertIn(b[0].id, forgotten)                               # 40 gün önce
        self.assertEqual(forgotten[b[0].id]["idle_days"], 40)
        never = self.by_cat("kazak", "bordo")
        self.assertIsNone(forgotten[never.id]["last_worn"])            # hiç giyilmedi
        self.assertFalse(any(d["item"].slot == "accessory" for d in forgotten.values()))
        html = render_stats(s, list(forgotten.values()), self.wardrobe)
        self.assertIn("tekrar oranı", html)
        self.assertIn("hiç", html)

    def test_new_items_not_forgotten(self):
        self.assertEqual(self.hist.forgotten_items(days=30), [])        # hepsi bugün eklendi


# ====================================================================== aksesuarlar
class TestAccessories(Base):
    def test_cold_day_adds_cold_accessories_and_bag(self):
        outfits = self.rec.recommend(Context(date=TODAY, temperature=2))
        for o in outfits:
            cats = {a.category for a in o.accessories}
            self.assertTrue(COLD_ACC <= cats, cats)
            self.assertTrue(cats & {"canta", "sirt_cantasi"})
            self.assertFalse({"gozluk", "sapka"} & cats)
            self.assertTrue(any("🧣" in r for r in o.reasons))
            self.assertTrue(all(it.slot in OUTFIT_SLOTS for it in o.items))   # aksesuar çekirdekte değil

    def test_sunny_hot_day(self):
        outfits = self.rec.recommend(Context(date=TODAY, temperature=27, sunny=True))
        for o in outfits:
            cats = {a.category for a in o.accessories}
            self.assertIn("gozluk", cats)
            self.assertFalse(COLD_ACC & cats)
        cloudy = self.rec.recommend(Context(date=TODAY, temperature=27, sunny=False))
        self.assertFalse(any(a.category == "gozluk" for o in cloudy for a in o.accessories))

    def test_mild_day_scarf_only_and_style_extras(self):
        outfits = {o.style: o for o in self.rec.recommend(Context(date=TODAY, temperature=11))}
        for o in outfits.values():
            cats = {a.category for a in o.accessories}
            self.assertIn("atki", cats)
            self.assertFalse({"bere", "eldiven"} & cats)
        extras = [a.category for s in ("klasik", "sik") for a in outfits[s].accessories]
        self.assertIn("taki", extras)
        self.assertNotIn("taki", [a.category for a in outfits["spor"].accessories])

    def test_accessories_saved_with_recommendation(self):
        o = self.rec.recommend(Context(date=TODAY, temperature=2), styles=["gunluk"])[0]
        row = self.db.query_one("SELECT accessory_ids FROM recommendations WHERE id = ?", (o.recommendation_id,))
        self.assertEqual(json.loads(row["accessory_ids"]), [a.id for a in o.accessories])
        self.assertEqual(o.signature, outfit_signature(o.items))
        self.assertIn("Aksesuarlar", render_outfits([o], self.wardrobe))

    def test_sunny_flag_from_weather(self):
        from tests.test_stage2 import FakeHttp, fake_forecast
        loc = Location("Ankara", 39.92, 32.85, "Türkiye", "Ankara", "Europe/Istanbul")
        clear, _ = build_context(WeatherClient(http_get=FakeHttp(forecast=fake_forecast(TODAY, 25, code=1))), loc, TODAY)
        rainy, _ = build_context(WeatherClient(http_get=FakeHttp(forecast=fake_forecast(TODAY, 25, prob=80, code=63))),
                                 loc, TODAY)
        self.assertTrue(clear.sunny)
        self.assertFalse(rainy.sunny)


# ====================================================================== veritabanı geçişi
class TestMigration(unittest.TestCase):
    def test_old_database_gets_new_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "kombin.db"
            con = sqlite3.connect(path)                                 # Aşama 2'deki şema
            con.executescript("""
                CREATE TABLE outfits (id INTEGER PRIMARY KEY AUTOINCREMENT, signature TEXT NOT NULL UNIQUE,
                                      item_ids TEXT NOT NULL, created_at TEXT);
                CREATE TABLE recommendations (id INTEGER PRIMARY KEY AUTOINCREMENT, outfit_id INTEGER NOT NULL,
                    for_date TEXT NOT NULL, style TEXT, score REAL, components TEXT, context TEXT,
                    explanation TEXT, created_at TEXT);
                CREATE TABLE wear_history (id INTEGER PRIMARY KEY AUTOINCREMENT, outfit_id INTEGER NOT NULL,
                    worn_date TEXT NOT NULL, recommendation_id INTEGER, created_at TEXT);
                CREATE TABLE favorites (outfit_id INTEGER PRIMARY KEY, created_at TEXT);
                INSERT INTO outfits(signature, item_ids) VALUES ('1-2', '[1, 2]');
                INSERT INTO wear_history(outfit_id, worn_date) VALUES (1, '2026-11-01');
                INSERT INTO favorites(outfit_id) VALUES (1);
            """)
            con.commit()
            con.close()
            db = Database(path)
            for table, col in (("recommendations", "accessory_ids"), ("wear_history", "accessory_ids"),
                               ("favorites", "note")):
                cols = {r["name"] for r in db.query(f"PRAGMA table_info({table})")}
                self.assertIn(col, cols)
            self.assertEqual(db.query_one("SELECT COUNT(*) AS n FROM wear_history")["n"], 1)
            self.assertEqual(db.query_one("SELECT COUNT(*) AS n FROM favorites")["n"], 1)
            db.conn.close()


# ====================================================================== sınıflandırma / renk
class TestTaxonomyAndColors(Base):
    demo = False

    def test_categories_consistent(self):
        for c in CATEGORIES.values():
            self.assertIn(c.slot, SLOTS, c.key)
        self.assertEqual(CATEGORIES["diger"].prompts, ())               # model "diğer" tahmin etmez
        self.assertEqual(default_seasons("canta", 0), ["ilkbahar", "yaz", "sonbahar", "kis"])
        self.assertEqual(default_seasons("bere", 2), ["sonbahar", "kis"])
        self.assertEqual(default_seasons("sort", 0), ["yaz"])            # özel liste yoksa kalınlıktan

    def test_bag_added_with_all_seasons(self):
        bag = self.wardrobe.add_item(draw_garment("canta", "siyah"), "canta", primary_color="siyah",
                                     analysis={"colors": []})
        self.assertEqual(bag.slot, "accessory")
        self.assertEqual(len(bag.seasons), 4)
        swim = self.wardrobe.add_item(draw_garment("mayo", "mavi"), "mayo", analysis={"colors": []})
        self.assertEqual(swim.slot, "other")

    def test_subtype_hints_set_defaults(self):
        knit = {"category": "elbise", "subtype": "a knit sweater dress",
                "subtype_hints": {"warmth": 3, "formality": 3}, "colors": []}
        it = self.wardrobe.add_item(draw_garment("elbise", "krem"), "elbise", analysis=knit)
        self.assertEqual((it.warmth, it.formality), (3, 3))
        self.assertIn("kis", it.seasons)
        # kullanıcı türü değiştirdiyse modelin alt tür ipucu kullanılmaz
        it2 = self.wardrobe.add_item(draw_garment("etek", "krem"), "etek", analysis=knit)
        self.assertEqual((it2.warmth, it2.formality), (CATEGORIES["etek"].warmth, CATEGORIES["etek"].formality))
        # elle verilen değer her zaman önceliklidir
        it3 = self.wardrobe.add_item(draw_garment("elbise", "krem"), "elbise", analysis=knit, warmth=1)
        self.assertEqual(it3.warmth, 1)

    def test_swimwear_never_recommended(self):
        create_demo_wardrobe(self.wardrobe)
        swim = self.wardrobe.add_item(draw_garment("mayo", "mavi"), "mayo", analysis={"colors": []})
        for o in self.rec.recommend(Context(date=TODAY, temperature=32, sunny=True), n_per_style=2, save=False):
            self.assertNotIn(swim.id, {it.id for it in o.items} | {a.id for a in o.accessories})

    def test_lit_color_ignores_shadows(self):
        px = np.array([[150, 150, 150]] * 50 + [[240, 240, 240]] * 50, dtype=float)
        self.assertEqual(nearest_color(px.mean(0)).name, "açık gri")      # düz ortalama: gölge baskın
        self.assertEqual(nearest_color(_lit_color(px, rgb_to_lab(px))).name, "beyaz")

    def test_new_palette_colors(self):
        self.assertEqual(nearest_color((236, 196, 194)).name, "pudra")   # soluk pembe hırka
        self.assertEqual(nearest_color((212, 205, 190)).name, "taş")     # keten / ekru

    def test_variant_max_pooling(self):
        from kombin.vision import LabelIndex
        e = np.eye(3)
        # etiket 0: tek alt tür (x ekseni); etiket 1: iki alt tür (y ve z eksenleri)
        labels = (["a", "b"], e, np.array([0, 1, 1]))
        t = LabelIndex({"cat": labels}, {"cat": [("x", {}), ("y", {}), ("z", {})]}, 100.0)   # modeli yüklemeden
        p = t._probs(np.array([0.0, 0.2, 0.98]) / np.linalg.norm([0, 0.2, 0.98]), "cat")
        self.assertGreater(p[1], 0.99)                                  # z alt türü b'yi kazandırır
        self.assertAlmostEqual(float(p.sum()), 1.0)


if __name__ == "__main__":
    unittest.main()
