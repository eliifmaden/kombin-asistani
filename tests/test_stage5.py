"""Aşama 5 testleri: geri bildirimle öğrenme (👍/👎 + neden, tercih ağırlıkları, lojistik regresyon).

    python -m unittest tests.test_stage5 -v
"""
import datetime as dt
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from kombin import feedback as F
from kombin.config import Config
from kombin.db import Database
from kombin.demo import create_demo_wardrobe, draw_garment
from kombin.history import History
from kombin.recommender import WEIGHTS, Context, Recommender
from kombin.ui_html import render_feedback_log, render_history, render_learned
from kombin.wardrobe import Wardrobe

TODAY = dt.date.today()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = Config(Path(self.tmp.name)).ensure()
        self.db = Database(self.config.db_path)
        self.wardrobe = Wardrobe(self.db, self.config)
        self.rec = Recommender(self.db, self.wardrobe)
        self.learner = self.rec.learner
        create_demo_wardrobe(self.wardrobe)
        self.by_name = {it.name: it for it in self.wardrobe.list_items()}

    def tearDown(self):
        self.db.conn.close()
        self.tmp.cleanup()

    def reco(self, temp=16, styles=None, n=None, **kw):
        return self.rec.recommend(Context(date=TODAY, temperature=temp, **kw), styles=styles,
                                  n_per_style=n, save=False)

    def items(self, *names):
        return [self.by_name[n] for n in names]


# ====================================================================== özellikler
class TestFeatures(Base):
    def test_outfit_features(self):
        items = self.items("Beyaz gömlek", "Kot mavisi kot pantolon", "Beyaz spor ayakkabı", "Siyah çanta")
        feats = F.outfit_features(items)
        self.assertIn("category:gomlek", feats)
        self.assertIn("colorpair:beyaz|kot mavisi", feats)
        self.assertIn("combo:gomlek+kot", feats)
        self.assertIn("combo:kot+spor_ayakkabi", feats)
        self.assertTrue(any(f.startswith("outfit:") for f in feats))
        self.assertNotIn("category:canta", feats)                 # aksesuar öğrenmeye girmez
        self.assertEqual(len(feats), len(set(feats)))
        self.assertEqual(F.feature_label("combo:gomlek+kot"), "gömlek + kot pantolon")
        self.assertEqual(F.feature_label("colorpair:beyaz|siyah"), "beyaz + siyah")

    def test_reasons_for_ui(self):
        neg = [r.key for r in F.reasons_for(-1)]
        pos = [r.key for r in F.reasons_for(1)]
        self.assertIn("renk", neg); self.assertNotIn("renk_guzel", neg)
        self.assertIn("renk_guzel", pos); self.assertNotIn("parca", pos)
        for both in ("ince", "kalin", "fazla_resmi", "fazla_gunluk"):
            self.assertIn(both, neg); self.assertIn(both, pos)


# ====================================================================== kayıt
class TestRecording(Base):
    def test_validation(self):
        o = self.reco(styles=["gunluk"])[0]
        bad = [
            dict(rating=0), dict(rating=-1, reasons=["mutlu"]), dict(rating=1, reasons=["renk"]),
            dict(rating=-1, reasons=["renk_guzel"]), dict(rating=-1, reasons=["ince", "kalin"]),
            dict(rating=-1, reasons=["fazla_resmi", "fazla_gunluk"]), dict(rating=-1, reasons=["parca"]),
            dict(rating=-1, reasons=["parca"], items=[self.by_name["Siyah elbise"]]),
        ]
        for kw in bad:
            with self.assertRaises(ValueError, msg=kw):
                self.learner.add_feedback(o, **kw)
        self.assertEqual(self.learner.log(), [])

    def test_add_and_log(self):
        o = self.reco(styles=["klasik"])[0]
        target = o.items[0]
        res = self.learner.add_feedback(o, -1, ["parca", "ince"], items=[target], comment="  yakası batıyor ")
        self.assertTrue(res["message"].startswith("Öğrendiğim:"))
        self.assertIn(target.name, res["message"])
        self.assertIn("1°C daha kalın", res["message"])
        e = self.learner.log()[0]
        self.assertEqual((e["id"], e["rating"], e["style"], e["comment"]), (res["id"], -1, "klasik", "yakası batıyor"))
        self.assertEqual([it.id for it in e["targets"]], [target.id])
        # parça listesiyle de verilebilir; stil parçaların resmiyetinden çıkarılır
        self.learner.add_feedback(self.items("Gri kazak", "Kot mavisi kot pantolon"), 1)
        self.assertEqual(self.learner.log()[0]["style"], "gunluk")

    def test_no_feedback_changes_nothing(self):
        m = self.learner.model()
        self.assertEqual((m.n, m.preference_weight, m.temp_offset), (0, WEIGHTS["preference"], 0.0))
        for o in self.reco():
            self.assertEqual(o.components["preference"], 0.5)
            self.assertFalse(any("Geri bildirim" in r for r in o.reasons))

    def test_preference_weight_ramp(self):
        m = F.LearnedModel()
        self.assertAlmostEqual(m.preference_weight, 0.05)
        m.n = 1
        self.assertAlmostEqual(m.preference_weight, 0.11)
        m.n = 50
        self.assertAlmostEqual(m.preference_weight, F.PREF_WEIGHT_MAX)


# ====================================================================== öğrenme
class TestLearning(Base):
    def test_disliked_outfit_not_recommended_again(self):
        o = self.reco(styles=["gunluk"])[0]
        self.learner.add_feedback(o, -1)
        self.assertNotEqual(self.reco(styles=["gunluk"])[0].signature, o.signature)
        self.assertIn(o.signature, self.learner.model().disliked)
        # silinince her şey geri döner
        self.learner.delete_feedback(self.learner.log()[0]["id"])
        self.assertEqual(self.reco(styles=["gunluk"])[0].signature, o.signature)
        self.assertEqual(self.learner.model().weights, {})

    def test_calibration_only_dislike_keeps_outfit(self):
        o = self.reco(styles=["gunluk"])[0]
        self.learner.add_feedback(o, -1, ["kalin"])
        self.assertNotIn(o.signature, self.learner.model().disliked)

    def test_color_reason_targets_colors(self):
        o = self.reco(styles=["gunluk"])[0]
        self.learner.add_feedback(o, -1, ["renk"])
        w = self.learner.model().weights
        pairs = [v for f, v in w.items() if f.startswith("colorpair:")]
        cats = [v for f, v in w.items() if f.startswith("category:")]
        self.assertTrue(pairs and all(v < 0 for v in pairs))
        self.assertLess(max(abs(v) for v in cats), min(abs(v) for v in pairs) / 3)   # ayakkabı suçlanmaz

    def test_disliked_item_fades_out(self):
        item = self.by_name["Kot mavisi kot pantolon"]
        for _ in range(4):
            o = self.reco(styles=["gunluk"])[0]
            if item not in o.items:
                break
            res = self.learner.add_feedback(o, -1, ["parca"], items=[item])
            self.assertIn(item.name, res["message"])
        self.assertNotIn(item, self.reco(styles=["gunluk"])[0].items)
        m = self.learner.model()
        self.assertLess(m.weights[f"item:{item.id}"], -0.2)
        self.assertLess(m.item_affinity(item), 0)

    def test_like_raises_similar_outfits(self):
        o = self.reco(styles=["spor"])[0]
        self.learner.add_feedback(o, 1, ["tarz_uygun"])
        m = self.learner.model()
        same = m.learned_score(o.items)
        swapped = list(o.items)
        swapped[0] = next(it for it in self.wardrobe.list_items(slot=o.items[0].slot) if it not in o.items)
        similar = m.learned_score(swapped)
        unrelated = m.learned_score(self.items("Siyah elbise", "Kahverengi klasik ayakkabı"))
        self.assertGreater(same, similar)
        self.assertGreater(similar, 0.5)
        self.assertLess(abs(unrelated - 0.5), (similar - 0.5) / 2)   # en fazla ortak bir renk
        self.assertIn(o.signature, m.liked)
        again = self.reco(styles=["spor"])[0]
        self.assertEqual(again.signature, o.signature)
        self.assertTrue(any("daha önce beğendiniz" in r for r in again.reasons))
        self.assertGreater(again.components["preference"], 0.5)

    def test_too_thin_makes_warmer(self):
        temp = 15
        plain = self.reco(temp=temp, styles=["gunluk"])[0]
        for _ in range(3):
            self.learner.add_feedback(plain, -1, ["ince"])
        m = self.learner.model()
        self.assertEqual(m.temp_offset, 3.0)
        warm = self.reco(temp=temp, styles=["gunluk"])[0]
        self.assertGreater(sum(it.warmth for it in warm.items), sum(it.warmth for it in plain.items))
        self.assertTrue(any("3°C daha kalın" in r for r in warm.reasons))
        # sınır ±4°C; "kalın kaldı" geri çeker
        for _ in range(5):
            self.learner.add_feedback(plain, -1, ["ince"])
        self.assertEqual(self.learner.model().temp_offset, F.TEMP_MAX)
        self.learner.add_feedback(plain, 1, ["kalin"])
        self.assertEqual(self.learner.model().temp_offset, F.TEMP_MAX - 1)

    def test_sunglasses_ignore_personal_offset(self):
        o = self.reco(temp=20, styles=["gunluk"])[0]
        for _ in range(4):
            self.learner.add_feedback(o, -1, ["ince"])
        outfits = self.reco(temp=20, sunny=True)
        self.assertTrue(all(any(a.category == "gozluk" for a in x.accessories) for x in outfits))

    def test_too_formal_shifts_style(self):
        def mean_f(o):
            return np.mean([it.formality for it in o.items])
        before = self.reco(styles=["klasik"], n=3)
        for o in before:
            self.learner.add_feedback(o, -1, ["fazla_resmi"])
        m = self.learner.model()
        self.assertAlmostEqual(m.formality_bias("klasik"), -0.9)
        self.assertEqual(m.formality_bias("sik"), 0.0)
        self.assertFalse(m.disliked)                       # yalnızca ayar nedeni → kombin yasaklanmaz
        after = self.reco(styles=["klasik"], n=3)
        self.assertLess(np.mean([mean_f(o) for o in after]), np.mean([mean_f(o) for o in before]))
        self.assertTrue(any("daha gündelik" in r for r in after[0].reasons))

    def test_learned_taste_does_not_break_style(self):
        shoe = self.by_name["Kahverengi klasik ayakkabı"]
        for o in self.reco(styles=["klasik", "sik"], n=3):
            if shoe in o.items:
                self.learner.add_feedback(o, 1, ["tarz_uygun"])
        self.assertGreater(self.learner.model().item_affinity(shoe), 0.1)
        for o in self.reco(styles=["spor"], n=3):
            self.assertNotIn(shoe, o.items)                 # klasik ayakkabı spor kombine girmez
            self.assertTrue(all(it.formality <= 2 for it in o.items), [it.name for it in o.items])

    def test_no_thick_outerwear_in_mild_weather(self):
        """Gerçek fotoğraflarla bulunan hata: 22°C'de şort + şişme mont önerilmesin."""
        for o in self.reco(temp=22):
            self.assertFalse([it.name for it in o.items if it.slot == "outer" and it.warmth >= 4])
        self.assertTrue(any(it.category == "kaban" for o in self.reco(temp=8, n=3) for it in o.items))

    def test_favorite_combines_with_learning(self):
        m = F.LearnedModel()
        items = self.items("Beyaz gömlek", "Siyah kumaş pantolon")
        self.assertAlmostEqual(m.preference(items, favorite=True), 0.85)
        hist = History(self.db, self.wardrobe)
        o = self.reco(styles=["klasik"])[0]
        hist.add_favorite(o)
        ctx = Context(date=TODAY, temperature=16)
        self.assertTrue(self.rec.recommend_favorites(ctx, save=False))
        self.learner.add_feedback(o, -1, ["tarz"])
        self.assertEqual(self.rec.recommend_favorites(ctx, save=False), [])

    def test_reset(self):
        o = self.reco(styles=["gunluk"])[0]
        self.learner.add_feedback(o, -1, ["ince", "renk"])
        self.learner.reset()
        m = self.learner.model()
        self.assertEqual((m.n, m.weights, m.temp_offset, m.disliked), (0, {}, 0.0, set()))
        self.assertEqual(self.db.query_one("SELECT COUNT(*) AS n FROM preference_weights")["n"], 0)


# ====================================================================== toplu model + CLIP
class TestBatchAndClip(Base):
    def _insert(self, items, rating, reasons=()):
        oid = History(self.db, self.wardrobe)._outfit_id(items)
        with self.db.write() as c:
            c.execute("INSERT INTO feedback(outfit_id, rating, reasons, style, item_ids) VALUES (?,?,?,?,?)",
                      (oid, rating, json.dumps(list(reasons)), "gunluk", "[]"))

    def test_logistic_regression_after_enough_feedback(self):
        tops = self.wardrobe.list_items(slot="top")
        bottoms = [it for it in self.wardrobe.list_items(slot="bottom") if it.category != "sort"]
        shoes = self.wardrobe.list_items(slot="shoes")
        rng = np.random.default_rng(0)
        for _ in range(F.BATCH_MIN + 6):
            t, b, s = tops[rng.integers(len(tops))], bottoms[rng.integers(len(bottoms))], shoes[rng.integers(len(shoes))]
            self._insert([t, b, s], 1 if b.category == "kot" else -1)     # kullanıcı kotu seviyor
        m = self.learner.rebuild()
        self.assertTrue(m.batch)
        self.assertIn("lojistik regresyon", m.mode)
        self.assertGreater(m.batch["category:kot"], 0.3)
        kot = self.items("Beyaz tişört", "Kot mavisi kot pantolon", "Beyaz spor ayakkabı")
        pant = self.items("Beyaz tişört", "Siyah kumaş pantolon", "Beyaz spor ayakkabı")
        self.assertGreater(m.learned_score(kot), 0.6)
        self.assertLess(m.learned_score(pant), 0.4)
        self.assertEqual(self.learner.summary()["batch_in"], 0)
        stored = self.db.query_one("SELECT COUNT(*) AS n FROM preference_weights WHERE feature LIKE 'lr:%'")["n"]
        self.assertGreater(stored, 0)

    def test_clip_taste_generalises_to_new_items(self):
        rng = np.random.default_rng(1)
        dim = 32
        warm_dir, cool_dir = rng.normal(size=dim), rng.normal(size=dim)
        vivid = {"kırmızı", "bordo", "sarı", "hardal", "taba"}

        def emb(direction):
            v = direction + 0.3 * rng.normal(size=dim)
            return (v / np.linalg.norm(v)).astype(np.float32)

        with self.db.write() as c:
            for it in self.wardrobe.list_items(active_only=False):
                c.execute("UPDATE items SET embedding = ? WHERE id = ?",
                          (emb(warm_dir if it.primary_color in vivid else cool_dir).tobytes(), it.id))
        # Kullanıcı canlı renkli üstleri seviyor, nötr üstleri sevmiyor
        for name in ("Kırmızı tişört", "Bordo kazak", "Kırmızı tişört"):
            self._insert(self.items(name, "Kot mavisi kot pantolon"), 1, ["tarz_uygun"])
        for name in ("Gri kazak", "Beyaz tişört"):
            self._insert(self.items(name, "Kot mavisi kot pantolon"), -1, ["tarz"])
        self.learner.rebuild()

        def add_top(name, direction):
            img = draw_garment("tisort", "beyaz")
            return self.wardrobe.add_item(img, "tisort", name=name, primary_color="beyaz",
                                          analysis={"embedding": emb(direction)})
        new_warm, new_cool = add_top("Yeni A", warm_dir), add_top("Yeni B", cool_dir)
        m = self.learner.model()
        self.assertIn("görsel benzerlik", m.mode)
        self.assertGreater(m._clip_score([new_warm]), 0.3)
        self.assertLess(m._clip_score([new_cool]), -0.3)
        self.assertGreater(m.item_affinity(new_warm), m.item_affinity(new_cool))

    def test_fit_batch_signs(self):
        samples = [(["a", "x"], 1.0), (["a", "y"], 1.0), (["b", "x"], 0.0), (["b", "y"], 0.0)] * 5
        w = F.PreferenceLearner._fit_batch(samples)
        self.assertGreater(w["a"], 0.5)
        self.assertLess(w["b"], -0.5)
        self.assertLess(abs(w.get("x", 0.0)), 0.2)


# ====================================================================== geçmiş, ekran, geçiş
class TestHistoryAndUI(Base):
    def test_history_shows_rating_and_feedback_from_history(self):
        o = self.reco(styles=["gunluk"])[0]
        self.rec.mark_worn(o, TODAY)
        self.learner.add_feedback(o, 1, ["rahat"])
        e = History(self.db, self.wardrobe).wear_log()[0]
        self.assertEqual(e["rating"], 1)
        self.assertIn("👍", render_history([e], self.wardrobe))

    def test_render_learned_and_log(self):
        self.assertIn("Henüz geri bildirim yok", render_learned(self.learner.summary()))
        o = self.reco(styles=["gunluk"])[0]
        self.learner.add_feedback(o, -1, ["renk", "ince"], comment="çok soluk")
        s = self.learner.summary()
        self.assertEqual((s["n"], s["dislikes"], s["temp_offset"]), (1, 1, 1.0))
        self.assertTrue(s["disliked"])
        html = render_learned(s)
        self.assertIn("Daha az sevdikleriniz", html)
        self.assertIn("1°C daha kalın", html)
        self.assertIn("29 geri bildirim sonra", html)
        log_html = render_feedback_log(self.learner.log(), self.wardrobe)
        self.assertIn("Renkleri sevmedim", log_html)
        self.assertIn("çok soluk", log_html)

    def test_old_database_gets_feedback_columns(self):
        path = Path(self.tmp.name) / "old.db"
        con = sqlite3.connect(path)
        con.execute("""CREATE TABLE feedback (id INTEGER PRIMARY KEY AUTOINCREMENT, outfit_id INTEGER NOT NULL,
                       recommendation_id INTEGER, rating INTEGER NOT NULL, reasons TEXT, comment TEXT,
                       created_at TEXT NOT NULL DEFAULT (datetime('now')))""")
        con.commit(); con.close()
        db = Database(path)
        cols = {r["name"] for r in db.query("PRAGMA table_info(feedback)")}
        db.conn.close()
        self.assertTrue({"style", "item_ids"} <= cols)


if __name__ == "__main__":
    unittest.main()
