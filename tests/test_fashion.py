"""Stil bilgisi: veri setinin denetimi, kuralların uygulanması, kesim / kumaş bilgisinin saklanması.

    python -m unittest tests.test_fashion -v
"""
import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

from kombin import fashion as F
from kombin import garments as G
from kombin.config import Config
from kombin.db import Database
from kombin.demo import create_demo_wardrobe
from kombin.feedback import outfit_features
from kombin.recommender import Context, Recommender
from kombin.taxonomy import CATEGORIES
from kombin.vision import LABELS_FILE
from kombin.wardrobe import Wardrobe

_id = iter(range(1, 10_000))


def piece(category, color="siyah", pattern="duz", warmth=None, **user):
    """Kesimi / kumaşı kesin bilinen hayalî parça."""
    c = CATEGORIES[category]
    return SimpleNamespace(id=next(_id), name=c.tr, category=category, slot=c.slot, primary_color=color, pattern=pattern, embedding=None,
                           warmth=c.warmth if warmth is None else warmth, traits=G.build(category, user=user))


def ctx(temp=12.0, month=10, **kw):
    return Context(date=dt.date(2026, month, 14), temperature=temp, **kw)


def score(*items, c=None):
    return F.StyleEngine(c or ctx()).evaluate(list(items)).score


class TestData(unittest.TestCase):
    def setUp(self):
        self.k = F.knowledge()

    def test_dataset_is_consistent(self):
        """Biçim, kimlikler, tekrarlar, zorunlu alanlar ve dosyalar arası çelişkiler."""
        self.assertEqual(F.check(), [])

    def test_requested_amounts(self):
        for c in self.k.vocabulary["categories"]:
            self.assertGreaterEqual(len(self.k.by_category(c)), 20, c)
        self.assertEqual(len(self.k.vocabulary["categories"]), 11)
        self.assertGreaterEqual(len(self.k.colors["pairs"]), 50)
        self.assertGreaterEqual(len(self.k.mistakes), 50)
        self.assertEqual([len(x) for x in (self.k.principles, self.k.shoe_guide, self.k.bottom_guide, self.k.styles)], [15, 16, 19, 18])
        for p in self.k.principles:
            self.assertTrue(p["right_examples"] and p["wrong_examples"], p["key"])

    def test_checker_finds_problems(self):
        k = F.Knowledge()
        k.rules = k.rules + [{**k.rules[0]}, {**k.rules[1], "rule_id": "X_1", "exceptions": [], "item_1": {"type": "uzay_mekigi"}}]
        found = "\n".join(F.check(k))
        for text in ("2 kez kullanılmış", "bilinmeyen tür uzay_mekigi", "istisna", "cümleleri çok benziyor"):
            self.assertIn(text, found)

    def test_every_app_category_and_color_is_known(self):
        for key, c in CATEGORIES.items():
            if c.slot != "other":
                self.assertTrue(G.types_of(key), key)
        from kombin.colors import COLOR_NAMES
        self.assertEqual(set(COLOR_NAMES), set(self.k.vocabulary["color_of_app"]))


class TestRules(unittest.TestCase):
    def better(self, good, bad, c=None):
        self.assertGreater(score(*good, c=c), score(*bad, c=c) + 0.05)

    def test_boots_and_trouser_cut(self):
        boot = piece("bot", type="knee_high_boot")
        self.better([piece("pantolon", type="slim_trousers"), boot], [piece("pantolon", type="baggy_trousers"), boot])

    def test_skirt_length_and_boot(self):
        self.better([piece("etek", length="midi"), piece("bot", type="knee_high_boot")], [piece("etek", length="midi", type="pencil_skirt"), piece("bot", type="combat_boot")])

    def test_volume_balance(self):
        top = piece("kazak", volume="oversized")
        self.better([top, piece("kot", type="skinny_trousers")], [top, piece("kot", type="baggy_trousers")])

    def test_formality_clash(self):
        dress = piece("elbise", type="slip_dress", fabric="satin")
        self.better([dress, piece("topuklu", type="stiletto")], [dress, piece("spor_ayakkabi", type="sport_shoe")])

    def test_sweatpants_do_not_meet_tall_boots(self):
        v = F.StyleEngine(ctx()).evaluate([piece("esofman_alti", type="straight_trousers", fabric="sweat"), piece("bot", type="knee_high_boot")], notes=True)
        self.assertTrue(v.mistakes)
        self.assertIn("sneaker", v.tip["text"])

    def test_fabric_and_weather(self):
        suede, leather = piece("bot", type="chelsea_boot", fabric="suede"), piece("bot", type="chelsea_boot", fabric="leather")
        jeans = piece("kot", type="slim_trousers")
        self.better([jeans, leather], [jeans, suede], ctx(rain=True))
        self.assertAlmostEqual(score(jeans, leather), score(jeans, suede), delta=0.06)           # kuru havada fark yok
        wool, linen = piece("pantolon", type="straight_trousers", fabric="wool"), piece("pantolon", type="straight_trousers", fabric="linen")
        tee = piece("tisort")
        self.better([tee, linen], [tee, wool], ctx(30, 7))

    def test_unknown_measure_never_triggers(self):
        """Nem bilinmiyorsa nem kuralı uygulanmaz."""
        e = F.StyleEngine(ctx(25, 7))
        self.assertFalse(e._when({"humidity_min": 75}))
        self.assertTrue(F.StyleEngine(ctx(25, 7, humidity=80))._when({"humidity_min": 75, "temp_min": 22}))

    def test_uncertain_detail_has_little_effect(self):
        """Emin olunmayan kesim, kesin bilinen kadar ceza getirmez."""
        boot, sure = piece("bot", type="over_knee_boot"), piece("pantolon", type="wide_leg_trousers")
        unsure = piece("pantolon")
        unsure.traits["auto"]["type"] = {"wide_leg_trousers": .35, "slim_trousers": .35, "straight_trousers": .3}
        self.assertGreater(score(unsure, boot), score(sure, boot))

    def test_nothing_is_banned(self):
        for m in F.knowledge().mistakes:
            self.assertTrue(m["exceptions"][0])
        self.assertGreater(score(piece("esofman_alti", type="joggers"), piece("topuklu", type="stiletto")), 0)

    def test_style_recognition(self):
        look = [piece("ceket", "lacivert", type="blazer", fabric="tailoring"), piece("gomlek", "beyaz", fabric="poplin"),
                piece("pantolon", "bej", type="straight_trousers", fabric="tailoring"), piece("klasik_ayakkabi", "taba", type="loafer")]
        v = F.StyleEngine(ctx()).evaluate(look, "klasik", notes=True)
        self.assertIn(v.style, ("old_money", "classic", "business_casual", "preppy", "smart_casual"))
        self.assertTrue(v.good["rule"]["rule"])

    def test_color_pairs(self):
        self.assertGreater(F.color_harmony("krem", "kahverengi"), F.color_harmony("mor", "sarı"))
        self.assertIsNone(F.color_harmony("siyah", "olmayan renk"))


class TestGarments(unittest.TestCase):
    def test_silhouette_measures_shape(self):
        def draw(points, bg=(250, 250, 250)):
            im = Image.new("RGB", (400, 500), bg)
            ImageDraw.Draw(im).polygon(points, fill=(20, 20, 60))
            return im
        wide = G.silhouette(draw([(160, 40), (240, 40), (330, 460), (70, 460)]))
        narrow = G.silhouette(draw([(160, 40), (240, 40), (230, 460), (170, 460)]))
        self.assertGreater(wide["hem"], 2)
        self.assertLess(narrow["hem"], 1)
        noisy = Image.fromarray(np.random.default_rng(0).integers(0, 255, (300, 300, 3), dtype=np.uint8))
        self.assertIsNone(G.silhouette(noisy))                                # ayna fotoğrafı gibi karışık zemin

    def test_skirt_length_from_shape(self):
        short = G.detect("etek", None, lambda: {"ratio": .9, "tall": .7, "hem": 1.2})["length"]
        long = G.detect("etek", None, lambda: {"ratio": 3.4, "tall": 2.4, "hem": 1.4})["length"]
        self.assertEqual((max(short, key=short.get), max(long, key=long.get)), ("mini", "maxi"))

    @unittest.skipUnless(LABELS_FILE.is_file(), "etiket vektörleri yok")
    def test_embedding_gives_cut(self):
        index = G.detail_index()
        keys, emb, owner = index.groups["typ"]
        for category, cut in (("pantolon", "wide_leg_trousers"), ("bot", "knee_high_boot"), ("topuklu", "stiletto")):
            p = G.detect(category, emb[np.flatnonzero(owner == keys.index(cut))[0]])["type"]
            self.assertEqual(max(p, key=p.get), cut)
        self.assertEqual(set(G.detect("kot", emb[0])["fabric"]), {"denim"})

    def test_bad_user_choice_is_ignored(self):
        self.assertEqual(G.clean_user("kot", {"type": "stiletto", "fabric": "satin", "renk": "x"}), {})
        self.assertEqual(G.clean_user("etek", {"length": "midi", "type": ""}), {"length": "midi"})


class TestIntegration(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        cfg = Config(Path(self._tmp.name)).ensure()
        self.db = Database(cfg.db_path)
        self.w = Wardrobe(self.db, cfg)
        create_demo_wardrobe(self.w)
        self.rec = Recommender(self.db, self.w)

    def tearDown(self):
        self.db.close()
        self._tmp.cleanup()

    def test_old_items_are_completed_once(self):
        with self.db.write() as c:
            c.execute("UPDATE items SET traits = NULL")
        self.rec.recommend(ctx(), save=False)
        saved = [r["traits"] for r in self.db.query("SELECT traits FROM items WHERE is_active = 1")]
        self.assertTrue(all(saved))
        self.assertTrue(all(json.loads(t)["v"] == G.VERSION for t in saved))

    def test_fashion_component_and_tip(self):
        outs = self.rec.recommend(ctx(), save=False)
        for o in outs:
            self.assertTrue(0 <= o.components["fashion"] <= 1)
            self.assertLessEqual(sum(r.startswith(("👗", "🪡", "✂️")) for r in o.reasons), 3)
        self.assertTrue(any(r.startswith("🪡") for o in outs for r in o.reasons))

    def test_user_correction_wins_and_survives(self):
        it = next(i for i in self.w.list_items() if i.category == "kot")
        it = self.w.set_details(it.id, {"type": "wide_leg_trousers", "length": "mini"})
        self.assertEqual(it.traits["user"], {"type": "wide_leg_trousers"})                # kota boy seçilemez
        self.assertEqual(G.known(it)["type"], "Geniş paça pantolon")
        self.assertIn("cut:wide_leg_trousers", outfit_features([it]))
        it = self.w.update_item(it.id, category="etek")                                     # tür değişince kesim geçersiz
        self.w.ensure_traits([it])
        self.assertEqual(it.traits["user"], {})
        self.assertNotIn("cut:wide_leg_trousers", outfit_features([it]))

    def test_correction_changes_recommendation_score(self):
        items = {i.category: i for i in self.w.ensure_traits(self.w.list_items())}
        boot, jeans = items["bot"], items["kot"]
        self.w.set_details(boot.id, {"type": "over_knee_boot"})

        def fit(cut):
            self.w.set_details(jeans.id, {"type": cut})
            return self.rec._engine(ctx()).evaluate([self.w.get(boot.id), self.w.get(jeans.id)]).score
        self.assertGreater(fit("skinny_trousers"), fit("wide_leg_trousers") + 0.1)


class TestWebDetails(unittest.TestCase):
    def setUp(self):
        try:
            from fastapi.testclient import TestClient
            from kombin.web.server import Settings, create_app
        except ImportError:
            self.skipTest("fastapi yok")
        self._tmp = tempfile.TemporaryDirectory()
        self.api = create_app(Settings(data_root=Path(self._tmp.name)), tagger=None)
        self.app = self.api.state.registry.get("local")
        create_demo_wardrobe(self.app.wardrobe)
        self.client = TestClient(self.api)

    def tearDown(self):
        self.api.state.registry.close_all()
        self._tmp.cleanup()

    def test_edit_details(self):
        it = next(i for i in self.app.wardrobe.list_items() if i.category == "pantolon")
        fields = {f["field"]: f for f in self.client.get("/api/details?category=pantolon").json()["fields"]}
        self.assertIn({"label": "Geniş paça pantolon", "value": "wide_leg_trousers"}, fields["type"]["options"])
        v = self.client.get(f"/api/items/{it.id}").json()
        self.assertEqual(v["details"], {})
        body = {k: v[k] for k in ("name", "category", "color", "pattern", "styles", "warmth", "formality")}
        r = self.client.put(f"/api/items/{it.id}", json={**body, "details": {"type": "wide_leg_trousers", "fabric": "linen"}}).json()
        self.assertTrue(r["ok"])
        self.assertEqual(self.client.get(f"/api/items/{it.id}").json()["details"], {"type": "wide_leg_trousers", "fabric": "linen"})
        shown = next(i for i in self.client.get("/api/wardrobe").json()["items"] if i["id"] == it.id)
        self.assertEqual(shown["details"], ["Geniş paça pantolon", "Keten"])
        self.client.put(f"/api/items/{it.id}", json={**body, "details": {}})                # boş → yeniden otomatik
        self.assertEqual(self.client.get(f"/api/items/{it.id}").json()["details"], {})

    def test_why_has_style_rule_without_emoji(self):
        r = self.client.post("/api/today/recommend", json={"auto_weather": False, "temperature": 12}).json()
        o = r["outfits"][0]
        self.assertIn("Stil kuralları", [b["label"] for b in o["bars"]])
        self.assertLessEqual(len(o["short"]), 2)
        self.assertFalse(any(ord(ch) > 0x1F000 for w in o["why"] for ch in w["text"]))


if __name__ == "__main__":
    unittest.main()
