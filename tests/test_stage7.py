"""Aşama 7 testleri: uygulama servisi (KombinApp) ve Gradio arayüzünün kurulması.
Ağ kullanılmaz; hava ve takvim yanıtları sahtedir. Gradio kurulu değilse arayüz testleri atlanır.

    python -m unittest tests.test_stage7 -v
"""
import datetime as dt
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from kombin import events as E
from kombin.app import KombinApp, TodayForm, date_choices
from kombin.config import Config
from kombin.db import Database
from kombin.demo import create_demo_wardrobe
from kombin.history import History
from kombin.recommender import Recommender
from kombin.wardrobe import Wardrobe
from kombin.weather import WeatherClient, WeatherError

TODAY = dt.date.today()

try:
    import gradio  # noqa: F401
    HAS_GRADIO = True
except Exception:          # kurulu değil
    HAS_GRADIO = False


def fake_http(url, params):
    if "geocoding" in url:
        return {"results": [{"name": "Ankara", "latitude": 39.92, "longitude": 32.85, "country": "Türkiye",
                             "admin1": "Ankara", "timezone": "Europe/Istanbul"}]}
    raise WeatherError("ağ yok")


class FakeCalSource:
    """Takvim kaynağı yerine: her gün 09:30 toplantı + 20:00 akşam yemeği."""
    def __init__(self):
        self.calls = 0

    def events_for(self, date, tz=None):
        self.calls += 1
        return E.parse_manual("09:30 ekip toplantısı, 20:00 akşam yemeği", date)


def make_app(tmp, cal=None):
    cfg = Config(Path(tmp)).ensure()
    db = Database(cfg.db_path)
    wardrobe = Wardrobe(db, cfg)                      # yapay zekâ yok (tür elle seçilir)
    create_demo_wardrobe(wardrobe)
    rec = Recommender(db, wardrobe)
    cal = cal or E.CalendarService(db)
    return KombinApp(db, wardrobe, rec, WeatherClient(db, http_get=fake_http), History(db, wardrobe), cal,
                     config=cfg)


def manual(**kw):
    base = dict(date=TODAY, auto_weather=False, temperature=12)
    base.update(kw)
    return TodayForm(**base)


class AppTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.app = make_app(self.tmp.name)

    def tearDown(self):
        self.app.db.close()
        self.tmp.cleanup()


class TestToday(AppTestCase):
    def test_recommend_numbered_cards(self):
        html = self.app.recommend(manual(styles=["gunluk", "klasik"], n_per_style=1))
        self.assertIn("kb-outfit", html)
        self.assertEqual([o.style for o in self.app.shown], ["gunluk", "klasik"])
        choices = self.app.outfit_choices()
        self.assertEqual([v for _, v in choices], [1, 2])
        self.assertTrue(choices[0][0].startswith("1. Günlük: "))
        self.assertIn("1. Günlük", html)                       # kart numarası seçimle aynı

    def test_events_drive_styles(self):
        html = self.app.recommend(manual(events_text="09:30 ekip toplantısı, 18:00 gym"))
        self.assertIn("Takvim", html)
        self.assertEqual([o.style for o in self.app.shown], ["klasik", "klasik", "spor"])

    def test_auto_weather_without_location(self):
        html = self.app.recommend(TodayForm(date=TODAY, auto_weather=True))
        self.assertIn("Konum ayarlanmadı", html)
        self.assertTrue(self.app.shown)

    def test_intents_saved_and_parsed(self):
        self.app.recommend(manual(intents=["rahat", "usumek_istemiyorum"]))
        self.assertEqual(self.app.saved_intents(TODAY), ["rahat", "usumek_istemiyorum"])
        found, msg = self.app.parse_intents("şık ama rahat olsun")
        self.assertEqual(set(found), {"sik", "rahat"})
        self.assertIn("Anlaşılan", msg)

    def test_bad_event_text_is_a_note_not_a_crash(self):
        html = self.app.recommend(manual(events_text="25:99 toplantı"))
        self.assertIn("kb-outfit", html)

    def test_calendar_source_used(self):
        app = self.app
        app.cal.sources["ical"] = FakeCalSource()
        self.assertFalse(app.calendar_enabled())
        html = app.recommend(manual(use_calendar=True))
        self.assertIn("Takvim bağlı değil", html)
        self.assertIn("✅", app.save_calendar_source("ical"))
        self.assertTrue(app.calendar_enabled())
        html = app.recommend(manual(use_calendar=True))
        self.assertIn("ekip toplantısı", html)                  # başlık ekranda görünür…
        self.assertEqual(app.shown[0].style, "klasik")
        row = app.db.query_one("SELECT context FROM recommendations ORDER BY id DESC LIMIT 1")
        self.assertNotIn("toplantı", row["context"])            # …ama kaydedilmez
        self.assertIn("ekip toplantısı", app.calendar_today_html())
        self.assertIn("✅", app.save_calendar_source("none"))
        self.assertIn("Önce bir kaynak", app.calendar_today_html())

    def test_favorites_recommendation(self):
        self.assertIn("favori kombin yok", self.app.recommend_favorites(manual()))
        self.app.recommend(manual(styles=["gunluk"]))
        self.app.add_favorite(1)
        html = self.app.recommend_favorites(manual())
        self.assertIn("★", html)
        self.assertEqual(len(self.app.shown), 1)

    def test_worn_and_favorite_need_selection(self):
        self.assertIn("⚠️", self.app.mark_worn(None))
        self.assertIn("⚠️", self.app.add_favorite(1))
        self.app.recommend(manual(styles=["gunluk"]))
        self.assertIn("⚠️", self.app.mark_worn(5))
        self.assertIn("✅", self.app.mark_worn(1))
        self.assertIn("⭐", self.app.add_favorite(1))
        self.assertEqual(len(self.app.hist.wear_log()), 1)
        self.assertEqual(len(self.app.hist.favorites()), 1)

    def test_worn_uses_selected_date(self):
        future = TODAY + dt.timedelta(days=2)
        self.app.recommend(manual(date=future.isoformat(), styles=["gunluk"]))
        self.app.mark_worn(1)
        row = self.app.db.query_one("SELECT worn_date FROM wear_history")
        self.assertEqual(row["worn_date"], future.isoformat())


class TestFeedback(AppTestCase):
    def setUp(self):
        super().setUp()
        self.app.recommend(manual(styles=["gunluk"], n_per_style=2))

    def test_reason_and_piece_choices(self):
        self.assertIn(("🎨 Renkleri sevmedim", "renk"), self.app.reason_choices(-1))
        self.assertNotIn("renk", [k for _, k in self.app.reason_choices(1)])
        pieces = self.app.piece_choices(1)
        self.assertEqual({v for _, v in pieces}, {it.id for it in self.app.shown[0].items})

    def test_send_feedback_validation(self):
        self.assertIn("👍", self.app.send_feedback(None, index=1))
        self.assertIn("kombin seçin", self.app.send_feedback(-1, index=None))
        self.assertIn("⚠️", self.app.send_feedback(-1, ["parca"], [], index=1))     # parça seçilmedi
        self.assertIn("⚠️", self.app.send_feedback(1, ["renk"], index=1))           # yön uyuşmuyor
        self.assertEqual(self.app.learner.summary()["n"], 0)

    def test_send_feedback_learns(self):
        piece = self.app.shown[0].items[0].id
        msg = self.app.send_feedback(-1, ["parca"], [piece], "rahat değil", index=1)
        self.assertTrue(msg.startswith("✅"), msg)
        self.assertEqual(self.app.learner.summary()["n"], 1)
        self.assertIn("kb-outfit", self.app.learned_html())
        choices = self.app.feedback_choices()
        self.assertEqual(len(choices), 1)
        self.assertIn("geri alındı", self.app.delete_feedback(choices[0][1]))
        self.assertEqual(self.app.learner.summary()["n"], 0)

    def test_feedback_on_history(self):
        self.app.mark_worn(1)
        self.app.history_html(30)
        wear_id = self.app.history_choices()[0][1]
        self.assertTrue(self.app.piece_choices(wear_id=wear_id))
        msg = self.app.send_feedback(-1, ["ince"], wear_id=wear_id)
        self.assertTrue(msg.startswith("✅"), msg)
        self.assertIn("⚠️", self.app.send_feedback(1, wear_id=999))

    def test_reset_needs_confirm(self):
        self.app.send_feedback(1, index=1)
        self.assertIn("Eminim", self.app.reset_learned(False))
        self.assertEqual(self.app.learner.summary()["n"], 1)
        self.assertIn("sıfırlandı", self.app.reset_learned(True))
        self.assertEqual(self.app.learner.summary()["n"], 0)


class TestWardrobe(AppTestCase):
    def _photo(self, name, color=(200, 30, 30)):
        p = Path(self.tmp.name) / name
        img = Image.new("RGB", (300, 300), (245, 245, 245))
        img.paste(Image.new("RGB", (160, 200), color), (70, 50))
        img.save(p)
        return str(p)

    def test_upload_review_save(self):
        bad = Path(self.tmp.name) / "bozuk.jpg"
        bad.write_bytes(b"resim degil")
        before = len(self.app.wardrobe.list_items())
        msg = self.app.analyze_uploads([self._photo("kirmizi.png"), str(bad), self._photo("mavi.png", (30, 60, 200))])
        self.assertIn("2 fotoğraf analiz edildi", msg)
        self.assertIn("bozuk.jpg açılamadı", msg)
        self.assertEqual([v for _, v in self.app.draft_choices()], [0, 1])
        view = self.app.draft_view(0)
        self.assertEqual(view["image"].size[0] <= 420, True)
        self.assertIn("Model emin değil", view["info"])            # yapay zekâ yok → tür kontrol edilmeli
        self.assertEqual(view["color"], "kırmızı")
        warmth, formality = self.app.defaults_for("kaban", 0)
        self.assertGreaterEqual(warmth, 4)
        msg = self.app.save_draft(0, "Kırmızı kazağım", "kazak", view["color"], "duz", ["gunluk"], 3, 1)
        self.assertTrue(msg.startswith("✅"), msg)
        self.assertIn("zaten kaydedildi", self.app.save_draft(0, "", "kazak"))
        self.assertIn("✅ #", self.app.draft_choices()[0][0])
        self.assertEqual(len(self.app.wardrobe.list_items()), before + 1)
        self.assertIn("Kırmızı kazağım", self.app.wardrobe_html())
        self.assertIn("⚠️", self.app.save_draft(7, "", "kazak"))
        self.assertIsNone(self.app.draft_view(7))

    def test_edit_and_delete(self):
        item_id = self.app.item_choices()[0][1]
        f = self.app.item_fields(item_id)
        msg = self.app.update_item(item_id, "Yeni ad", f["category"], "lacivert", f["pattern"], f["styles"], 4, 2)
        self.assertIn("güncellendi", msg)
        it = self.app.wardrobe.get(item_id)
        self.assertEqual((it.name, it.primary_color, it.warmth), ("Yeni ad", "lacivert", 4))
        self.assertIn("onay", self.app.delete_item(item_id, hard=True, confirm=False))
        self.assertIsNotNone(self.app.wardrobe.get(item_id))
        self.assertIn("kaldırıldı", self.app.delete_item(item_id))
        self.assertNotIn(item_id, [v for _, v in self.app.item_choices()])
        self.assertIn("kalıcı", self.app.delete_item(item_id, hard=True, confirm=True))
        self.assertIsNone(self.app.wardrobe.get(item_id))
        self.assertIn("⚠️", self.app.update_item(None))

    def test_slot_filter(self):
        shoes = self.app.wardrobe_html("shoes")
        self.assertIn("Ayakkabı", shoes)
        self.assertNotIn("Üst ›", shoes)


class TestHistoryAndSettings(AppTestCase):
    def test_manual_wear_and_delete(self):
        self.assertIn("⚠️", self.app.wear_manual([], TODAY))
        by_slot = {it.slot: it.id for it in self.app.wardrobe.list_items()}
        ids = [by_slot["top"], by_slot["bottom"], by_slot["accessory"]]
        self.assertTrue(set(ids) <= {v for _, v in self.app.wearable_choices()})
        yesterday = TODAY - dt.timedelta(days=1)
        self.assertIn("✅", self.app.wear_manual(ids, yesterday.isoformat()))
        self.assertIn("kb-outfit", self.app.history_html(30))
        wear_id = self.app.history_choices()[0][1]
        self.assertIn("silindi", self.app.delete_wear(wear_id))
        self.assertEqual(self.app.hist.wear_log(), [])

    def test_favorites_note_and_remove(self):
        self.app.recommend(manual(styles=["gunluk"]))
        self.app.add_favorite(1)
        oid = self.app.favorite_choices()[0][1]
        self.app.set_favorite_note(oid, "Cuma ofis")
        self.assertIn("Cuma ofis", self.app.favorites_html())
        self.app.remove_favorite(oid)
        self.assertEqual(self.app.favorite_choices(), [])
        self.assertIn("kb-stat", self.app.stats_html(30))

    def test_location(self):
        self.assertEqual(self.app.location_label(), "ayarlanmadı")
        self.assertIn("⚠️", self.app.save_location(0))
        choices, msg = self.app.search_city("Ankara")
        self.assertEqual(len(choices), 1)
        self.assertIn("1 sonuç", msg)
        self.assertIn("Ankara", self.app.save_location(choices[0][1]))
        self.assertEqual(self.app.location_label(), "Ankara, Türkiye")
        _, msg = self.app.search_city("A")
        self.assertIn("⚠️", msg)
        # konum var ama ağ yok → mevsim ortalaması, uygulama çökmez
        html = self.app.recommend(TodayForm(date=TODAY, auto_weather=True))
        self.assertIn("Hava durumu alınamadı", html)

    def test_repeat_prefs(self):
        msg = self.app.save_repeat_prefs(21, True, "normal", 5)
        self.assertIn("Kaydedildi", msg)
        p = self.app.repeat_prefs()
        self.assertEqual((p.outfit_days, p.strict, p.favorite_days), (21, True, 5))

    def test_calendar_status_without_secrets(self):
        status, source = self.app.calendar_status()
        self.assertIn("GOOGLE_CLIENT_ID", status)
        self.assertEqual(source, "none")
        self.assertIn("⚠️", self.app.save_calendar_source("ical"))
        self.assertIn("⚠️", self.app.google_link())
        self.assertIn("zaten bağlı değil", self.app.google_disconnect(True))
        self.assertIn("Eminim", self.app.google_disconnect(False))

    def test_status_line_and_dates(self):
        self.assertIn("geri bildirim", self.app.status_line())
        days = date_choices(TODAY)
        self.assertEqual(len(days), 16)
        self.assertTrue(days[0][0].startswith("Bugün"))
        self.assertEqual(days[1][1], (TODAY + dt.timedelta(days=1)).isoformat())


@unittest.skipUnless(HAS_GRADIO, "gradio kurulu değil")
class TestGradioUI(AppTestCase):
    def test_build(self):
        import gradio as gr
        from kombin.gradio_ui import build_ui
        demo = build_ui(self.app)
        self.assertIsInstance(demo, gr.Blocks)
        labels = {getattr(b, "label", None) for b in demo.blocks.values()}
        for want in ("🌤️ Bugün", "👚 Gardırop", "🗓️ Geçmiş", "⚙️ Ayarlar", "Kombin", "Fotoğraflar"):
            self.assertIn(want, labels)

    def test_public_link_requires_password(self):
        from kombin.gradio_ui import launch
        with self.assertRaises(ValueError):
            launch(self.app, share=True)


if __name__ == "__main__":
    unittest.main()
