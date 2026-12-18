"""Aşama 4 testleri: günlük giyinme amacı (rahat, şık, klasik, spor, üşümek istemiyorum, renkli).

    python -m unittest tests.test_stage4 -v
"""
import datetime as dt
import tempfile
import unittest
from pathlib import Path

from kombin import intents as I
from kombin.config import Config
from kombin.db import Database
from kombin.demo import create_demo_wardrobe
from kombin.history import History
from kombin.recommender import WEIGHTS, Context, Recommender
from kombin.ui_html import render_history, render_outfits
from kombin.wardrobe import Wardrobe

TODAY = dt.date.today()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = Config(Path(self.tmp.name)).ensure()
        self.db = Database(self.config.db_path)
        self.wardrobe = Wardrobe(self.db, self.config)
        self.rec = Recommender(self.db, self.wardrobe)
        create_demo_wardrobe(self.wardrobe)

    def tearDown(self):
        self.db.conn.close()
        self.tmp.cleanup()

    def reco(self, temp=16, intents=(), **kw):
        return self.rec.recommend(Context(date=TODAY, temperature=temp, intents=list(intents), **kw), save=False)


class TestIntentBasics(unittest.TestCase):
    def test_validate_and_describe(self):
        self.assertEqual(I.validate(["rahat", "renkli", "rahat"]), ["rahat", "renkli"])
        with self.assertRaises(ValueError):
            I.validate(["mutlu"])
        self.assertEqual(I.describe(["rahat"]), "😌 Rahat")
        self.assertEqual(I.style_filter(["rahat", "sik", "spor"]), ["sik", "spor"])

    def test_weights(self):
        self.assertEqual(I.weights_for(WEIGHTS, []), WEIGHTS)
        for combo in (["rahat"], ["renkli"], ["rahat", "renkli", "sik"]):
            w = I.weights_for(WEIGHTS, combo)
            self.assertAlmostEqual(sum(w.values()), 1.0)
        w = I.weights_for(WEIGHTS, ["rahat"])
        self.assertIn("comfort", w)
        self.assertLess(w["style"], WEIGHTS["style"])

    def test_parse_free_text(self):
        cases = {
            "Bugün rahat ve renkli bir şey istiyorum": ["rahat", "renkli"],
            "Ofiste toplantım var, üşümek istemiyorum": ["klasik", "usumek_istemiyorum"],
            "Akşam düğüne gideceğim ama rahat olsun": ["sik", "rahat"],
            "Renkli olmasın, spor salonuna gidiyorum": ["spor"],
            "Çok üşüyorum": ["usumek_istemiyorum"],
            "rahat olsun üşümek istemiyorum": ["rahat", "usumek_istemiyorum"],
            "İşe gidiyorum": ["klasik"],
            "Hava çok sıcak": [],
            "": [],
        }
        for text, want in cases.items():
            self.assertEqual(sorted(I.parse_intents(text)), sorted(want), text)

    def test_comfort_and_colorful_scores(self):
        class It:
            def __init__(self, category, color="siyah", pattern="duz", name=""):
                self.category, self.primary_color, self.pattern, self.name = category, color, pattern, name
        self.assertGreater(I.comfort_score([It("esofman_alti"), It("spor_ayakkabi")]),
                           I.comfort_score([It("pantolon"), It("topuklu")]))
        self.assertEqual(I.comfort_of(It("elbise", name="Siyah topuklu sandalet")), 1)
        self.assertEqual(I.colorful_score([It("tisort", "beyaz"), It("kot", "kot mavisi")]), 0.0)
        self.assertEqual(I.colorful_score([It("tisort", "kırmızı"), It("kot", "kot mavisi")]), 0.6)
        self.assertAlmostEqual(I.colorful_score([It("tisort", "kırmızı"), It("etek", "beyaz", "cicekli")]), 0.9)
        self.assertEqual(I.colorful_score([It("tisort", "kırmızı"), It("etek", "sarı")]), 1.0)


class TestIntentRecommendations(Base):
    def test_style_intent_narrows_styles(self):
        outfits = self.reco(intents=["sik"])
        self.assertGreaterEqual(len(outfits), 2)
        self.assertTrue(all(o.style == "sik" for o in outfits))
        both = self.reco(intents=["klasik", "spor", "rahat"])
        self.assertEqual({o.style for o in both}, {"klasik", "spor"})
        # kullanıcı stilleri açıkça verirse onlar geçerli
        explicit = self.rec.recommend(Context(date=TODAY, temperature=16, intents=["sik"]),
                                      styles=["gunluk"], save=False)
        self.assertEqual({o.style for o in explicit}, {"gunluk"})

    def test_comfortable_raises_comfort(self):
        # her stil ayrı ayrı (stiller arası çeşitlilik cezası karşılaştırmayı bozmasın)
        # Birkaç sıcaklıkta (tek bir sıcaklıkta küçük deneme gardırobu hiç alternatif sunmayabilir)
        def comfort(key, intents):
            style, temp = key
            ctx = Context(date=TODAY, temperature=temp, intents=intents)
            return I.comfort_score(self.rec.recommend(ctx, styles=[style], save=False)[0].items)
        base = {(s, t): comfort((s, t), []) for s in ("gunluk", "spor", "klasik", "sik") for t in (12, 16, 20)}
        comfy = {k: comfort(k, ["rahat"]) for k in base}
        for s in base:
            self.assertGreaterEqual(comfy[s], base[s] - 1e-9, s)
        self.assertGreater(sum(comfy.values()), sum(base.values()))
        o = self.reco(intents=["rahat"])[0]
        self.assertIn("comfort", o.components)
        self.assertTrue(any("Rahatlık" in r for r in o.reasons))

    def test_chic_and_comfortable_stays_chic(self):
        for temp in (16, 24):
            for o in self.reco(temp=temp, intents=["sik", "rahat"]):
                core = [it for it in o.items if it.slot != "outer"]
                mean_f = sum(it.formality for it in core) / len(core)
                # elbise + sneaker gibi "rahat şık" olabilir; eşofman / tayt / sweatshirt olamaz
                self.assertGreaterEqual(mean_f, 2.5, [it.name for it in o.items])
                self.assertFalse({"esofman_alti", "tayt", "sweatshirt"} & {it.category for it in o.items},
                                 [it.name for it in o.items])

    def test_dont_want_to_be_cold(self):
        plain = self.reco(temp=16)
        warm = self.reco(temp=16, intents=["usumek_istemiyorum"])
        self.assertTrue(all(any(it.slot == "outer" for it in o.items) for o in warm))   # 12°C gibi
        self.assertGreater(sum(sum(it.warmth for it in o.items) for o in warm),
                           sum(sum(it.warmth for it in o.items) for o in plain))
        self.assertTrue(any("16°C yerine 12°C" in r for r in warm[0].reasons))
        # 10°C'de soğuk aksesuarlar (8°C altı kuralı) devreye girer
        cold = self.reco(temp=10, intents=["usumek_istemiyorum"])
        self.assertTrue(all({"bere", "atki", "eldiven"} <= {a.category for a in o.accessories} for o in cold))

    def test_sunglasses_use_real_temperature(self):
        outfits = self.reco(temp=20, intents=["usumek_istemiyorum"], sunny=True)
        self.assertTrue(all(any(a.category == "gozluk" for a in o.accessories) for o in outfits))

    def test_colorful(self):
        base = sum(I.vivid_count(o.items) for o in self.reco(temp=18))
        colorful = self.reco(temp=18, intents=["renkli"])
        self.assertGreater(sum(I.vivid_count(o.items) for o in colorful), base)
        self.assertTrue(all("colorful" in o.components for o in colorful))
        self.assertTrue(any("canlı renk" in r for o in colorful for r in o.reasons))

    def test_reasons_and_rendering(self):
        o = self.reco(intents=["rahat", "renkli"])[0]
        self.assertTrue(any("Bugünkü amacınız" in r for r in o.reasons))
        html = render_outfits([o], self.wardrobe)
        self.assertIn("Rahatlık", html)
        self.assertIn("Renklilik", html)

    def test_no_intent_is_unchanged(self):
        o = self.reco()[0]
        self.assertEqual(set(o.components), set(WEIGHTS))
        self.assertFalse(any("amacınız" in r for r in o.reasons))


class TestIntentPersistenceAndHistory(Base):
    def test_daily_intent(self):
        self.assertEqual(I.load_daily_intent(self.db, TODAY), [])
        I.save_daily_intent(self.db, TODAY, ["rahat", "renkli"])
        self.assertEqual(I.load_daily_intent(self.db, TODAY), ["rahat", "renkli"])
        self.assertEqual(I.load_daily_intent(self.db, TODAY + dt.timedelta(days=1)), [])   # ertesi gün sıfırlanır
        with self.assertRaises(ValueError):
            I.save_daily_intent(self.db, TODAY, ["xyz"])

    def test_history_shows_intent(self):
        o = self.rec.recommend(Context(date=TODAY, temperature=16, intents=["rahat"]), styles=["gunluk"])[0]
        self.rec.mark_worn(o, TODAY)
        e = History(self.db, self.wardrobe).wear_log()[0]
        self.assertEqual(e["intents"], ["rahat"])
        self.assertIn("Rahat", render_history([e], self.wardrobe))

    def test_favorites_respect_style_intent(self):
        hist = History(self.db, self.wardrobe)
        klasik = self.reco(intents=["klasik"])[0]
        hist.add_favorite(klasik)
        self.assertTrue(self.rec.recommend_favorites(Context(date=TODAY, temperature=16, intents=["klasik"]),
                                                     save=False))
        self.assertEqual(self.rec.recommend_favorites(Context(date=TODAY, temperature=16, intents=["spor"]),
                                                      save=False), [])


if __name__ == "__main__":
    unittest.main()
