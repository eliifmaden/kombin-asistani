"""Aşama 6 testleri: takvim etkinlikleri (tür çıkarımı, gün planı, takvime göre kombin, gizlilik,
Google Takvim / iCal okuma, OAuth akışı). Ağ kullanılmaz: Google ve iCal yanıtları sahtedir.

    python -m unittest tests.test_stage6 -v
"""
import datetime as dt
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from kombin import events as E
from kombin.config import Config
from kombin.db import Database
from kombin.demo import create_demo_wardrobe
from kombin.history import History
from kombin.recommender import Context, Recommender
from kombin.ui_html import render_events, render_outfits
from kombin.wardrobe import Wardrobe

D = dt.date(2026, 12, 9)
TODAY = dt.date.today()


def at(h, m=0, date=D):
    return dt.datetime.combine(date, dt.time(h, m))


class TestInferKind(unittest.TestCase):
    CASES = [
        ("Ekip toplantısı", 9, "is"), ("toplanti", 9, "is"), ("İş yemeği", 13, "is"), ("15 Nisan toplantısı", 9, "is"),
        ("Mülakat", 10, "mulakat"), ("INTERVIEW with Acme", 10, "mulakat"), ("Ofiste sunum", 11, "mulakat"),
        ("Tez savunması", 14, "mulakat"),
        ("Ayşe'nin düğünü", None, "davet"), ("dugun", 20, "davet"), ("Nişan", 19, "davet"),
        ("Doğum günü partisi", 20, "davet"),
        ("Arkadaşlarla akşam yemeği", 20, "aksam"), ("Yemek", 20, "aksam"),
        ("Yemek", 12, "gunluk"), ("Öğle yemeği", 12, "gunluk"), ("Kahve - Ahmet", 16, "gunluk"), ("Sinema", 21, "gunluk"),
        ("Matematik dersi", 10, "okul"), ("Vize sınavı", 10, "okul"),
        ("Yoga dersi", 18, "spor"), ("Dans kursu", 19, "spor"), ("Gym", 7, "spor"), ("Halı saha maçı", 21, "spor"),
        ("Spor salonu", 18, "spor"),
        ("Doğa yürüyüşü", 8, "gezi"), ("Cenaze", 11, "taziye"),
        ("Annemi ara", 10, "diger"), ("", None, "diger"),
    ]

    def test_cases(self):
        for title, hour, want in self.CASES:
            start = at(hour) if hour is not None else None
            with self.subTest(title=title, hour=hour):
                self.assertEqual(E.infer_kind(title, "", start), want)

    def test_location_helps(self):
        self.assertEqual(E.infer_kind("Ahmet", "Mars Athletic spor salonu"), "spor")

    def test_nisan_month_is_not_engagement(self):
        self.assertEqual(E.infer_kind("Nisan"), "diger")

    def test_online(self):
        self.assertTrue(E.is_online("Haftalık sync", "https://meet.google.com/abc-defg"))
        self.assertTrue(E.is_online("Zoom toplantısı"))
        self.assertFalse(E.is_online("Toplantı", "Ofis 3. kat"))


class TestManualAndPlan(unittest.TestCase):
    def test_parse_manual(self):
        evs = E.parse_manual("09:30 ekip toplantısı, 19:30-23:30 düğün; spor 18.00\nsaat 13 öğle yemeği, Annemin doğum günü", D)
        self.assertEqual([e.kind for e in evs], ["diger", "is", "gunluk", "spor", "davet"])
        allday, meeting, lunch, sport, wedding = evs
        self.assertTrue(allday.all_day and allday.start is None)
        self.assertEqual((meeting.start, meeting.end), (at(9, 30), at(10, 30)))     # tür süresi: 1 saat
        self.assertEqual(lunch.start, at(13))
        self.assertEqual(sport.title, "spor")
        self.assertEqual((wedding.start, wedding.end), (at(19, 30), at(23, 30)))

    def test_parse_manual_edge_cases(self):
        late = E.parse_manual("22:00-02:00 parti", D)[0]
        self.assertEqual(late.end, at(23, 59))                                        # gece yarısında kesilir
        self.assertEqual(E.parse_manual("23:00 düğün", D)[0].end, at(23, 59))        # varsayılan süre taşmaz
        with self.assertRaises(ValueError):
            E.parse_manual("25:00 toplantı", D)
        self.assertEqual(E.parse_manual("", D), [])

    def test_plan_styles_and_counts(self):
        p = E.plan_for(E.parse_manual("09:30 toplantı, 13:00 öğle yemeği, 18:00 gym, 20:00 düğün", D))
        # düğün (en yüksek öncelik) ana stil; öğle yemeği ayrı kombin üretmez; spor her zaman ayrı
        self.assertEqual(p.styles, ["sik", "klasik", "spor"])
        self.assertEqual([p.n_for(s) for s in p.styles], [2, 1, 1])
        self.assertEqual(E.plan_for(E.parse_manual("13:00 öğle yemeği", D)).styles, ["gunluk"])
        self.assertEqual(E.plan_for(E.parse_manual("Annemi ara", D)).styles, [])
        self.assertFalse(E.plan_for([]))

    def test_plan_effects(self):
        p = E.plan_for(E.parse_manual("11:00 iş görüşmesi", D))
        self.assertGreater(p.formality_bias("klasik"), 0)
        self.assertLess(E.plan_for(E.parse_manual("20:00 akşam yemeği", D)).formality_bias("sik"), 0)
        g = E.plan_for(E.parse_manual("08:00 doğa yürüyüşü", D))
        self.assertEqual(g.intents_for("gunluk", []), ["rahat"])
        self.assertEqual(g.intents_for("klasik", []), [])
        c = E.plan_for(E.parse_manual("10:00 cenaze", D))
        self.assertTrue(c.sober("klasik"))
        self.assertEqual(c.intents_for("klasik", ["renkli", "rahat"]), ["rahat"])

    def test_plan_hours(self):
        p = E.plan_for(E.parse_manual("07:00 koşu, 20:30-22:15 akşam yemeği", D))
        self.assertEqual(p.hours((8, 20)), (7, 23))
        online = E.plan_for([E.Event("Zoom toplantısı", at(21), at(22))])
        self.assertEqual(online.hours((8, 20)), (8, 20))           # evden katılınan etkinlik havayı etkilemez
        self.assertEqual(E.plan_for(E.parse_manual("düğün", D)).hours((9, 18)), (9, 18))

    def test_context_form_has_no_title(self):
        e = E.Event("Gizli proje toplantısı", at(9), location="Acme A.Ş. 5. kat")
        d = e.to_context()
        self.assertEqual(set(d), {"kind", "start", "end", "all_day", "online"})
        self.assertNotIn("Gizli", json.dumps(d, ensure_ascii=False))


class RecoBase(unittest.TestCase):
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

    def reco(self, text, temp=14, save=False, **kw):
        ctx = Context(date=TODAY, temperature=temp, events=E.parse_manual(text, TODAY), **kw)
        return self.rec.recommend(ctx, save=save)


class TestCalendarRecommendations(RecoBase):
    def test_meeting_and_gym(self):
        outs = self.reco("09:30 ekip toplantısı, 18:00 gym")
        self.assertEqual([o.style for o in outs], ["klasik", "klasik", "spor"])
        for o in outs[:2]:
            self.assertTrue(any(r.startswith("📅") and "09:30 iş / toplantı" in r for r in o.reasons), o.reasons)
            self.assertTrue(any(r.startswith("🎒 18:00 spor") for r in o.reasons), o.reasons)
        self.assertFalse(any(r.startswith("🎒") for r in outs[2].reasons))

    def test_no_events_unchanged(self):
        outs = self.rec.recommend(Context(date=TODAY, temperature=14), save=False)
        self.assertEqual(len(outs), 4)
        self.assertFalse(any(r.startswith(("📅", "🎒")) for o in outs for r in o.reasons))

    def test_user_style_intent_wins(self):
        outs = self.reco("09:30 toplantı", intents=["spor"])
        self.assertTrue(outs and all(o.style == "spor" for o in outs))
        self.assertTrue(any("Takviminizde 09:30 iş / toplantı var" in r for r in outs[0].reasons), outs[0].reasons)

    def test_explicit_styles_respected(self):
        outs = self.rec.recommend(Context(date=TODAY, temperature=14, events=E.parse_manual("20:00 düğün", TODAY)),
                                  styles=["gunluk"], n_per_style=1, save=False)
        self.assertEqual([o.style for o in outs], ["gunluk"])

    def test_interview_more_formal_than_meeting(self):
        meeting = self.reco("11:00 toplantı")
        interview = self.reco("11:00 iş görüşmesi")
        f = lambda outs: max(sum(it.formality for it in o.items) / len(o.items) for o in outs)
        self.assertGreaterEqual(f(interview), f(meeting))
        self.assertTrue(any("biraz daha resmî" in r for r in interview[0].reasons))

    def test_funeral_sober(self):
        outs = self.reco("10:00 cenaze")
        self.assertTrue(outs)
        for o in outs:
            self.assertEqual(o.style, "klasik")
            self.assertIn("sober", o.components)
            self.assertEqual(o.components["sober"], 1.0, [(it.name, it.primary_color) for it in o.items])
        html = render_outfits(outs, self.wardrobe)          # yeni bileşen kartı bozmamalı
        self.assertIn("Sade renk", html)

    def test_trip_comfort(self):
        outs = self.reco("08:00 doğa yürüyüşü")
        self.assertTrue(all(o.style == "gunluk" and "comfort" in o.components for o in outs))
        self.assertTrue(any("rahat parçalar" in r for r in outs[0].reasons))

    def test_privacy_saved_context_and_explanation(self):
        self.reco("09:30 Acme gizli birleşme toplantısı", save=True)
        rows = self.db.query("SELECT context, explanation FROM recommendations")
        self.assertTrue(rows)
        for r in rows:
            ctx = json.loads(r["context"])
            self.assertEqual(ctx["events"], [{"kind": "is", "all_day": False, "online": False,
                                              "start": "09:30", "end": "10:30"}])
            self.assertNotIn("Acme", r["context"] + r["explanation"])

    def test_favorites_follow_calendar(self):
        hist = History(self.db, self.wardrobe)
        sport = self.rec.recommend(Context(date=TODAY, temperature=14), styles=["spor"], n_per_style=1, save=False)[0]
        hist.add_favorite(sport)
        self.assertTrue(self.rec.recommend_favorites(Context(date=TODAY, temperature=14), save=False))
        favs = self.rec.recommend_favorites(Context(date=TODAY, temperature=14,
                                                    events=E.parse_manual("20:00 düğün", TODAY)), save=False)
        self.assertEqual(favs, [])                       # düğün günü spor favori önerilmez

    def test_render_events(self):
        evs = E.parse_manual("09:30 <b>toplantı</b>, düğün", TODAY)
        html = render_events(evs, TODAY, "manuel", "deneme notu", (8, 23))
        self.assertIn("&lt;b&gt;", html)                 # başlık HTML olarak çalıştırılmaz
        self.assertIn("Klasik", html)
        self.assertIn("23:00", html)
        self.assertIn("Bu gün için etkinlik yok", render_events([], TODAY, "google"))


class TestGoogleSource(unittest.TestCase):
    ITEMS = [
        {"summary": "Toplantı", "start": {"dateTime": "2026-12-09T06:30:00Z"}, "end": {"dateTime": "2026-12-09T07:30:00Z"}},
        {"summary": "Konferans", "start": {"date": "2026-12-08"}, "end": {"date": "2026-12-11"}},
        {"summary": "Gece nöbeti", "start": {"dateTime": "2026-12-08T22:00:00+03:00"},
         "end": {"dateTime": "2026-12-09T02:00:00+03:00"}},
        {"summary": "İptal", "status": "cancelled", "start": {"dateTime": "2026-12-09T10:00:00+03:00"},
         "end": {"dateTime": "2026-12-09T11:00:00+03:00"}},
        {"summary": "Ofis", "eventType": "workingLocation", "start": {"date": "2026-12-09"}, "end": {"date": "2026-12-10"}},
        {"summary": "Akşam yemeği", "location": "Restoran", "start": {"dateTime": "2026-12-09T19:30:00+03:00"},
         "end": {"dateTime": "2026-12-09T22:00:00+03:00"}},
    ]

    def test_parse_and_params(self):
        calls = []

        def fake_get(url, params):
            calls.append((url, params))
            return {"items": self.ITEMS}

        evs = E.GoogleCalendarSource(http_get=fake_get).events_for(D, "Europe/Istanbul")
        url, params = calls[0]
        self.assertEqual(url, E.EVENTS_URL)
        self.assertEqual(params["timeMin"], "2026-12-09T00:00:00+03:00")
        self.assertEqual(params["timeMax"], "2026-12-10T00:00:00+03:00")
        self.assertEqual(params["fields"], E.EVENT_FIELDS)
        self.assertNotIn("description", params["fields"])     # veri azaltma: açıklama / katılımcı istenmez
        self.assertNotIn("attendees", params["fields"])
        got = [(e.title, e.time_label, e.kind, e.source) for e in evs]
        self.assertEqual(got, [
            ("Toplantı", "09:30–10:30", "is", "google"),          # UTC → İstanbul
            ("Konferans", "tüm gün", "is", "google"),             # çok günlük, bugünü kapsıyor
            ("Gece nöbeti", "00:00–02:00", "diger", "google"),    # dünden taşan kısım
            ("Akşam yemeği", "19:30–22:00", "aksam", "google"),
        ])

    def test_auto_timezone_falls_back(self):
        evs = E.GoogleCalendarSource(http_get=lambda u, p: {"items": self.ITEMS[:1]}).events_for(D, "auto")
        self.assertEqual(evs[0].start, at(9, 30))


ICS = """BEGIN:VCALENDAR
VERSION:2.0
PRODID:-//kombin test//TR
BEGIN:VEVENT
UID:1
SUMMARY:Haftalık ekip toplantısı
DTSTART;TZID=Europe/Istanbul:20261202T093000
DTEND;TZID=Europe/Istanbul:20261202T103000
RRULE:FREQ=WEEKLY
END:VEVENT
BEGIN:VEVENT
UID:2
SUMMARY:Gym
DTSTART:20261209T150000Z
DTEND:20261209T163000Z
END:VEVENT
BEGIN:VEVENT
UID:3
SUMMARY:Ayşe'nin düğünü
DTSTART;VALUE=DATE:20261209
DTEND;VALUE=DATE:20261210
END:VEVENT
BEGIN:VEVENT
UID:4
SUMMARY:İptal edilen toplantı
STATUS:CANCELLED
DTSTART:20261209T080000Z
DTEND:20261209T090000Z
END:VEVENT
BEGIN:VEVENT
UID:5
SUMMARY:Ertesi gün
DTSTART:20261210T080000Z
DTEND:20261210T090000Z
END:VEVENT
END:VCALENDAR
"""


class TestICalSource(unittest.TestCase):
    def setUp(self):
        try:
            import icalendar, recurring_ical_events  # noqa: F401
        except ImportError:
            self.skipTest("icalendar / recurring-ical-events kurulu değil")

    def test_events(self):
        src = E.ICalSource("webcal://calendar.google.com/calendar/ical/x/private-abc/basic.ics",
                           http_get_text=lambda url: ICS)
        evs = src.events_for(D, "Europe/Istanbul")
        got = [(e.title, e.time_label, e.kind) for e in evs]
        self.assertEqual(got, [("Ayşe'nin düğünü", "tüm gün", "davet"),
                               ("Haftalık ekip toplantısı", "09:30–10:30", "is"),    # tekrarlayan etkinlik
                               ("Gym", "18:00–19:30", "spor")])

    def test_url_rules(self):
        with self.assertRaises(E.CalendarError):
            E.ICalSource("http://example.com/cal.ics")
        src = E.ICalSource("https://calendar.google.com/calendar/ical/x/private-SECRET/basic.ics",
                           http_get_text=lambda url: "bozuk veri")
        self.assertNotIn("SECRET", repr(src))
        with self.assertRaises(E.CalendarError) as cm:
            src.events_for(D)
        self.assertNotIn("SECRET", str(cm.exception))


class FakeFlow:
    def __init__(self, cfg, scopes, redirect):
        self.cfg, self.scopes, self.redirect = cfg, scopes, redirect
        self.credentials = None

    def authorization_url(self, **kw):
        self.kw = kw
        return "https://accounts.google.com/o/oauth2/auth?state=st123", "st123"

    def fetch_token(self, code):
        if code == "bad":
            raise ValueError("invalid_grant")
        self.credentials = SimpleNamespace(token="acc-tok", refresh_token="ref-tok", expiry=dt.datetime(2030, 1, 1),
                                           granted_scopes=list(E.SCOPES))


class TestGoogleAuth(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "secrets" / "token.json"
        self.posts = []
        self.auth = E.GoogleCalendarAuth(self.path, "cid.apps.googleusercontent.com", "csecret",
                                         flow_factory=FakeFlow,
                                         http_post=lambda url, data: self.posts.append((url, data)) or 200)

    def tearDown(self):
        self.tmp.cleanup()

    def test_not_configured(self):
        with self.assertRaises(E.CalendarError) as cm:
            E.GoogleCalendarAuth(self.path, None, "").start()
        self.assertIn("Secrets", str(cm.exception))

    def test_finish_requires_start_and_matching_state(self):
        with self.assertRaises(E.CalendarError):
            self.auth.finish("http://localhost/?state=st123&code=abc")
        self.auth.start()
        self.assertEqual(self.auth._flow.kw["access_type"], "offline")
        with self.assertRaises(E.CalendarError) as cm:
            self.auth.finish("http://localhost/?state=BASKA&code=abc")
        self.assertIn("state", str(cm.exception))
        with self.assertRaises(E.CalendarError) as cm:
            self.auth.finish("http://localhost/?error=access_denied&state=st123")
        self.assertIn("izni verilmedi", str(cm.exception))
        with self.assertRaises(E.CalendarError):
            self.auth.finish("bad")
        self.assertFalse(self.auth.connected)

    def test_connect_and_disconnect(self):
        self.auth.start()
        self.auth.finish("http://localhost/?state=st123&code=4/abc&scope=" + E.SCOPES[0])
        self.assertTrue(self.auth.connected)
        data = json.loads(self.path.read_text())
        self.assertEqual(data["refresh_token"], "ref-tok")
        self.assertNotIn("csecret", self.path.read_text())          # istemci sırrı dosyaya yazılmaz
        self.assertNotIn("client_secret", data)
        if os.name == "posix":
            self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        self.assertIsNotNone(self.auth.connected_at())
        self.assertTrue(self.auth.disconnect())
        self.assertEqual(self.posts, [(E.REVOKE_URI, {"token": "ref-tok"})])
        self.assertFalse(self.auth.connected)
        self.assertFalse(self.auth.disconnect())                    # ikinci kez: zaten bağlı değil

    def test_real_flow_url(self):
        try:
            import google_auth_oauthlib  # noqa: F401
        except ImportError:
            self.skipTest("google-auth-oauthlib kurulu değil")
        auth = E.GoogleCalendarAuth(self.path, "cid.apps.googleusercontent.com", "csecret")
        url = auth.start()
        self.assertTrue(url.startswith("https://accounts.google.com/"))
        self.assertIn("calendar.events.readonly", url)
        self.assertNotIn("auth%2Fcalendar&", url)                    # tam yetkili kapsam istenmez
        self.assertIn("code_challenge=", url)                       # PKCE
        self.assertIn("access_type=offline", url)
        self.assertIn("redirect_uri=http%3A%2F%2Flocalhost", url)


class TestCalendarService(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Database(Path(self.tmp.name) / "k.db")

    def tearDown(self):
        self.db.conn.close()
        self.tmp.cleanup()

    def test_no_source(self):
        svc = E.CalendarService(self.db)
        self.assertEqual(svc.events_for(D), ([], None))
        with self.assertRaises(ValueError):
            svc.set_source("outlook")

    def test_source_errors_do_not_crash_and_cache(self):
        n = {"calls": 0}

        def ok_get(url, params):
            n["calls"] += 1
            return {"items": TestGoogleSource.ITEMS[:1]}

        auth = SimpleNamespace(connected=True)
        svc = E.CalendarService(self.db, google=E.GoogleCalendarSource(auth, http_get=ok_get))
        svc.set_source("google")
        self.assertEqual(self.db.get_setting(E.SETTING_KEY), "google")
        evs, note = svc.events_for(D, "Europe/Istanbul")
        evs2, _ = svc.events_for(D, "Europe/Istanbul")
        self.assertEqual((len(evs), note, n["calls"]), (1, None, 1))       # ikinci okuma önbellekten
        self.assertEqual(len(evs2), 1)

        def bad_get(url, params):
            raise E.CalendarError("Google Takvim yanıt vermedi (HTTP 500).")
        svc2 = E.CalendarService(self.db, google=E.GoogleCalendarSource(auth, http_get=bad_get))
        evs, note = svc2.events_for(D)
        self.assertEqual(evs, [])
        self.assertIn("takvimsiz", note)

        auth.connected = False
        svc3 = E.CalendarService(self.db, google=E.GoogleCalendarSource(auth, http_get=ok_get))
        self.assertEqual(svc3.events_for(D)[0], [])
        self.assertIn("bağlı değil", svc3.events_for(D)[1])

    def test_secret_from_env(self):
        os.environ["KOMBIN_TEST_SECRET"] = "x1"
        try:
            self.assertEqual(E.secret("KOMBIN_TEST_SECRET"), "x1")
            self.assertIsNone(E.secret("KOMBIN_YOK_BOYLE_BIR_SECRET"))
        finally:
            del os.environ["KOMBIN_TEST_SECRET"]


if __name__ == "__main__":
    unittest.main()
