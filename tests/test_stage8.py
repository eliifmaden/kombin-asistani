"""Aşama 8 testleri: FastAPI sunucusu, kullanıcı ayrımı, Supabase Storage eşitlemesi.
Ağ kullanılmaz: hava durumu, Supabase Auth ve Storage yanıtları sahtedir.

    python -m unittest tests.test_stage8 -v
"""
import datetime as dt
import io
import json
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from fastapi.testclient import TestClient
    from kombin.web.server import Settings, create_app
    from kombin.web.storage import LocalStore, SupabaseStore
    HAS_WEB = True
except Exception:          # fastapi / httpx kurulu değil
    HAS_WEB = False

from kombin.demo import create_demo_wardrobe
from kombin.weather import WeatherError

TODAY = dt.date.today()


def fake_weather(url, params):
    if "geocoding" in url:
        return {"results": [{"name": "Ankara", "latitude": 39.92, "longitude": 32.85, "country": "Türkiye",
                             "admin1": "Ankara", "timezone": "Europe/Istanbul"}]}
    raise WeatherError("ağ yok")


def photo(color=(200, 30, 30)) -> bytes:
    img = Image.new("RGB", (300, 300), (245, 245, 245))
    img.paste(Image.new("RGB", (160, 200), color), (70, 50))
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    return buf.getvalue()


class FakeAuth:
    TOKENS = {"tok-a": "user-a", "tok-b": "user-b"}

    def user_id(self, token):
        return self.TOKENS.get(token)


class RecordingStore(LocalStore if HAS_WEB else object):
    """Yerel klasör, ama "uzak" gibi davranır: push çağrılarını kaydeder."""
    remote = True

    def __init__(self, root):
        super().__init__(root)
        self.pushes, self.deleted = [], []

    def push(self, uid):
        self.pushes.append(uid)
        return 0

    def delete_all(self, uid):
        self.deleted.append(uid)


MANUAL = {"auto_weather": False, "temperature": 12}


@unittest.skipUnless(HAS_WEB, "fastapi kurulu değil")
class WebTestCase(unittest.TestCase):
    remote = False

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        if self.remote:
            self.settings = Settings(data_root=root, supabase_url="https://x.supabase.co", supabase_anon_key="anon",
                                     supabase_service_key="service")
            self.store = RecordingStore(root)
            self.api = create_app(self.settings, tagger=None, store=self.store, auth=FakeAuth(),
                                  weather_http=fake_weather)
        else:
            self.settings = Settings(data_root=root)
            self.api = create_app(self.settings, tagger=None, weather_http=fake_weather)
        self.client = TestClient(self.api)
        self.reg = self.api.state.registry

    def tearDown(self):
        self.client.close()
        self.reg.close_all()
        self.tmp.cleanup()

    def demo(self, uid="local"):
        create_demo_wardrobe(self.reg.get(uid).wardrobe)


class TestLocalMode(WebTestCase):
    def test_page_and_config(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("Kombin Asistanı", r.text)
        self.assertEqual(self.client.get("/static/app.js").status_code, 200)
        cfg = self.client.get("/api/config").json()
        self.assertEqual(cfg["mode"], "local")
        self.assertIsNone(cfg["supabase_anon_key"])
        self.assertTrue(self.client.get("/api/health").json()["ok"])
        self.assertIsNone(cfg["model"])                              # yapay zekâ kapalı (tagger=None)

    def test_meta(self):
        m = self.client.get("/api/meta").json()
        self.assertEqual(len(m["dates"]), 16)
        self.assertIn({"label": "Renkleri sevmedim", "value": "renk"}, m["reasons"]["-1"])
        self.assertTrue(any(c["value"] == "kazak" for c in m["categories"]))
        self.assertEqual(m["location"], "ayarlanmadı")
        self.assertFalse(m["google_enabled"])

    def test_today_flow(self):
        self.demo()
        r = self.client.post("/api/today/recommend",
                             json={**MANUAL, "events_text": "09:30 ekip toplantısı, 18:00 gym"}).json()
        self.assertEqual(len(r["outfits"]), 3)
        first = r["outfits"][0]
        self.assertEqual((first["index"], first["style_tr"]), (1, "Klasik"))
        self.assertTrue(all(i["img"] and i["name"] for i in first["items"]))
        self.assertIn("09:30", first["short"][1]["text"])
        self.assertEqual([e["title"] for e in r["events"]], ["ekip toplantısı", "gym"])
        self.assertTrue(self.client.post("/api/today/worn", json={"index": 1}).json()["ok"])
        self.assertTrue(self.client.post("/api/today/favorite", json={"index": 2}).json()["ok"])
        pieces = self.client.get("/api/feedback/pieces?index=1").json()["pieces"]
        fb = self.client.post("/api/feedback", json={"rating": -1, "reasons": ["parca"],
                                                     "items": [pieces[0]["value"]], "index": 1}).json()
        self.assertTrue(fb["ok"], fb)
        self.assertFalse(self.client.post("/api/feedback", json={"rating": 1, "index": 9}).json()["ok"])
        h = self.client.get("/api/history?days=30").json()
        self.assertEqual(len(h["entries"]), 1)
        fav = self.client.get("/api/favorites").json()["favorites"]
        self.assertEqual([f["id"] for f in fav], [r["outfits"][1]["id"]])
        stats = self.client.get("/api/stats").json()
        self.assertEqual((stats["wears"], stats["favorites"]), (1, 1))
        learned = self.client.get("/api/learned").json()
        self.assertEqual((learned["n"], len(learned["log"])), (1, 1))
        self.assertEqual(learned["log"][0]["reasons"], ["Bir parçayı sevmedim"])

    def test_planned_outfit_is_visible_and_removable(self):
        self.demo()
        day = str(TODAY + dt.timedelta(days=2))
        self.client.post("/api/today/recommend", json={**MANUAL, "date": day})
        r = self.client.post("/api/today/worn", json={"index": 1}).json()
        self.assertTrue(r["ok"] and "planlandı" in r["message"], r)
        e = self.client.get("/api/history?days=7").json()["entries"]
        self.assertEqual([x["date"] for x in e], [day])
        self.assertEqual(self.client.get("/api/stats").json()["wears"], 0)      # henüz giyilmedi
        self.assertTrue(self.client.delete(f"/api/history/{e[0]['id']}").json()["ok"])
        self.assertEqual(self.client.get("/api/history").json()["entries"], [])

    def test_explanations_are_short(self):
        """Kartta en çok iki kısa satır; ham hata, adres ya da simge hiçbir yerde görünmez."""
        self.demo()
        self.client.post("/api/location/search", json={"name": "Ankara"})
        self.client.post("/api/location", json={"index": 0})
        r = self.client.post("/api/today/recommend", json={"auto_weather": True, "intents": ["klasik"]}).json()
        self.assertEqual(r["weather"]["problem"], "offline")
        for o in r["outfits"]:
            self.assertLessEqual(len(o["short"]), 2)
            self.assertTrue(all(len(x["text"]) <= 60 for x in o["short"]), o["short"])
            self.assertLessEqual(len(o["why"]), 7)
            self.assertFalse(any("ortalama resmiyet" in x["text"] for x in o["why"]))
        self.assertNotIn("http", json.dumps(r))
        self.assertNotIn("39.92", json.dumps(r))

    def test_no_emoji_reaches_the_browser(self):
        from kombin.web import views
        self.demo()
        self.client.post("/api/today/recommend", json={**MANUAL, "intents": ["rahat", "usumek_istemiyorum"],
                                                       "events_text": "09:30 toplantı"})
        self.client.post("/api/today/worn", json={"index": 1})
        self.client.post("/api/feedback", json={"rating": 1, "index": 1, "reasons": ["tarz_uygun"]})
        texts = [self.client.get(u).text for u in
                 ("/", "/static/app.js", "/static/app.css", "/api/meta", "/api/wardrobe", "/api/history", "/api/favorites",
                  "/api/stats", "/api/learned", "/api/calendar", "/api/calendar/today")]
        texts.append(self.client.post("/api/today/recommend", json=MANUAL).text)
        for t in texts:
            self.assertEqual(views._EMOJI.findall(t), [], t[:80])

    def test_icons_exist(self):
        """Sunucunun ve arayüzün andığı her ikon sette var."""
        import re
        from kombin.web import server, views
        have = set(re.findall(r'id="i-([a-z0-9-]+)"', (server.STATIC / "icons.svg").read_text(encoding="utf-8")))
        js = (server.STATIC / "app.js").read_text(encoding="utf-8")
        used = set(re.findall(r'#i-([a-z][a-z0-9-]+)', (server.STATIC / "index.html").read_text(encoding="utf-8")))
        used |= set(re.findall(r'\bicon\("([a-z0-9-]+)"', js)) | set(re.findall(r'\bicon: "([a-z0-9-]+)"', js))
        for table in (views._WEATHER_ICON, views.INTENT_ICON, views.EVENT_ICON, views._REASON_ICON):
            used |= set(table.values())
        self.assertGreater(len(used), 30)
        self.assertEqual(used - have, set())

    def test_weather_from_browser(self):
        """Tahmini tarayıcı getirir; sunucu denetleyip önbelleğe koyar ve öneride kullanır."""
        self.demo()
        self.assertIsNone(self.client.get("/api/weather/url").json()["url"])          # konum yok
        self.client.post("/api/location/search", json={"name": "Ankara"})
        self.client.post("/api/location", json={"index": 0})
        url = self.client.get(f"/api/weather/url?date={TODAY}").json()["url"]
        self.assertTrue(url.startswith("https://api.open-meteo.com/v1/forecast?"))
        from kombin.weather import HOURLY_VARS
        hours = [f"{TODAY}T{h:02d}:00" for h in range(24)]
        good = {"hourly": {"time": hours, **{k: [4.0] * 24 for k in HOURLY_VARS}, "snowfall": [0] * 24,
                           "weather_code": [2] * 24, "extra": ["x"]}}
        for bad in ({}, {"hourly": {"time": hours}}, {"hourly": {**good["hourly"], "temperature_2m": ["a"] * 24}},
                    {"hourly": {**good["hourly"], "time": ["2001-01-01T00:00"] * 24}}):
            self.assertFalse(self.client.post("/api/weather", json={"date": str(TODAY), "data": bad}).json()["ok"])
        self.assertTrue(self.client.post("/api/weather", json={"date": str(TODAY), "data": good}).json()["ok"])
        self.assertIsNone(self.client.get(f"/api/weather/url?date={TODAY}").json()["url"])   # artık önbellekte
        w = self.client.post("/api/today/recommend", json={"auto_weather": True}).json()["weather"]
        self.assertEqual((w["temp"], w["problem"], w["text"]), (4, None, "Ankara, parçalı bulutlu"))

    def test_item_image(self):
        self.demo()
        it = self.client.get("/api/wardrobe").json()["items"][0]
        img = self.client.get(f"/api/images/{it['id']}")
        self.assertEqual((img.status_code, img.headers["content-type"]), (200, "image/jpeg"))
        self.assertEqual(self.client.get("/api/images/9999").status_code, 404)

    def test_validation(self):
        r = self.client.post("/api/today/recommend", json={**MANUAL, "start_hour": 30})
        self.assertEqual(r.status_code, 422)
        self.assertEqual(self.client.get("/api/wardrobe?slot=yok").status_code, 400)
        self.assertEqual(self.client.get("/api/today/intents?date=bozuk").status_code, 400)
        self.assertEqual(self.client.get("/api/items/999").status_code, 404)

    def test_intents(self):
        d = self.client.post("/api/today/parse", json={"text": "şık ama rahat olsun"}).json()
        self.assertEqual(set(d["intents"]), {"sik", "rahat"})
        self.client.post("/api/today/recommend", json={**MANUAL, "intents": ["rahat"]})
        self.assertEqual(self.client.get(f"/api/today/intents?date={TODAY}").json()["intents"], ["rahat"])

    def test_upload_and_edit(self):
        files = [("files", ("kirmizi.jpg", photo(), "image/jpeg")),
                 ("files", ("bozuk.jpg", b"resim degil", "image/jpeg")),
                 ("files", ("mavi.jpg", photo((30, 60, 200)), "image/jpeg"))]
        d = self.client.post("/api/uploads", files=files).json()
        self.assertIn("2 fotoğraf analiz edildi", d["message"])
        self.assertIn("bozuk.jpg açılamadı", d["message"])
        self.assertEqual([x["label"] for x in d["drafts"]], ["1. kirmizi.jpg", "2. mavi.jpg"])
        v = self.client.get("/api/uploads/0").json()
        self.assertTrue(v["image"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(v["color"], "kırmızı")
        self.assertGreaterEqual(self.client.get("/api/defaults?category=kaban&draft=0").json()["warmth"], 4)
        body = {"name": "Kırmızı kazağım", "category": "kazak", "color": "kırmızı", "pattern": "duz",
                "styles": ["gunluk"], "warmth": 3, "formality": 1}
        s = self.client.post("/api/uploads/0/save", json=body).json()
        self.assertTrue(s["ok"], s)
        self.assertEqual(s["next"], 1)
        w = self.client.get("/api/wardrobe").json()
        self.assertEqual(w["items"][0]["name"], "Kırmızı kazağım")
        item_id = w["items"][0]["id"]
        self.assertEqual(self.client.get(f"/api/items/{item_id}").json()["name"], "Kırmızı kazağım")
        up = self.client.put(f"/api/items/{item_id}", json={**body, "name": "Yeni ad", "color": "lacivert"}).json()
        self.assertIn("güncellendi", up["message"])
        self.assertIn("onay", self.client.delete(f"/api/items/{item_id}?hard=true").json()["message"])
        self.assertIn("kalıcı", self.client.delete(f"/api/items/{item_id}?hard=true&confirm=true").json()["message"])
        self.assertEqual(self.client.get("/api/wardrobe").json()["items"], [])
        too_many = [("files", (f"{i}.jpg", b"x", "image/jpeg")) for i in range(21)]
        self.assertEqual(self.client.post("/api/uploads", files=too_many).status_code, 400)

    def test_manual_wear_and_settings(self):
        self.demo()
        app = self.reg.get("local")
        by_slot = {it.slot: it.id for it in app.wardrobe.list_items()}
        d = self.client.post("/api/history/manual", json={"items": [by_slot["top"], by_slot["bottom"]],
                                                         "date": str(TODAY)}).json()
        self.assertTrue(d["ok"], d)
        res = self.client.post("/api/location/search", json={"name": "Ankara"}).json()
        self.assertEqual(len(res["results"]), 1)
        loc = self.client.post("/api/location", json={"index": 0}).json()
        self.assertEqual(loc["location"], "Ankara, Türkiye")
        rp = self.client.put("/api/repeat", json={"outfit_days": 21, "strict": True, "item_level": "normal",
                                                  "favorite_days": 5}).json()
        self.assertIn("Kaydedildi", rp["message"])
        self.assertEqual(self.client.put("/api/repeat", json={"item_level": "yok"}).status_code, 400)

    def test_calendar_ical_setting(self):
        c = self.client.get("/api/calendar").json()
        self.assertFalse(c["google_enabled"])
        self.assertFalse(c["ical_set"])
        self.assertFalse(self.client.put("/api/calendar/source", json={"source": "ical"}).json()["ok"])
        self.assertFalse(self.client.put("/api/calendar/ical", json={"url": "ftp://olmaz"}).json()["ok"])
        ok = self.client.put("/api/calendar/ical",
                             json={"url": "https://calendar.google.com/calendar/ical/x/private-SECRET/basic.ics"}).json()
        self.assertTrue(ok["ok"] and ok["enabled"], ok)
        self.assertTrue(ok["ical_set"])
        self.assertEqual(ok["source"], "ical")
        self.assertNotIn("SECRET", json.dumps(ok))                  # adres yanıtta görünmez
        self.assertNotIn("SECRET", json.dumps(self.client.get("/api/meta").json()))
        g = self.client.post("/api/calendar/google/start").json()
        self.assertIsNone(g["url"])
        cleared = self.client.put("/api/calendar/ical", json={"url": ""}).json()
        self.assertFalse(cleared["ical_set"])
        self.assertEqual(cleared["source"], "none")

    def test_data_survives_restart(self):
        self.demo()
        self.client.post("/api/today/recommend", json=MANUAL)
        self.client.post("/api/today/worn", json={"index": 1})
        self.reg.close_all()
        api2 = create_app(self.settings, tagger=None, weather_http=fake_weather)
        with TestClient(api2) as c2:
            self.assertEqual(len(c2.get("/api/history").json()["entries"]), 1)
        api2.state.registry.close_all()

    def test_delete_data(self):
        self.demo()
        self.assertIn("onay", self.client.post("/api/account/delete-data", json={"confirm": False}).json()["message"])
        self.assertIn("silindi", self.client.post("/api/account/delete-data", json={"confirm": True}).json()["message"])
        self.assertEqual(self.client.get("/api/wardrobe").json()["items"], [])


class TestSupabaseMode(WebTestCase):
    remote = True

    def h(self, tok):
        return {"Authorization": f"Bearer {tok}"}

    def test_login_required(self):
        self.assertEqual(self.client.get("/api/meta").status_code, 401)
        self.assertEqual(self.client.get("/api/meta", headers=self.h("sahte")).status_code, 401)
        cfg = self.client.get("/api/config").json()
        self.assertEqual(cfg["mode"], "supabase")
        self.assertEqual(cfg["supabase_anon_key"], "anon")
        self.assertNotIn("service", json.dumps(cfg))              # gizli anahtar tarayıcıya gitmez
        self.assertEqual(self.client.get("/", headers={}).status_code, 200)

    def test_users_are_isolated(self):
        self.demo("user-a")
        a = self.client.get("/api/wardrobe", headers=self.h("tok-a")).json()
        b = self.client.get("/api/wardrobe", headers=self.h("tok-b")).json()
        self.assertTrue(a["items"])
        self.assertEqual(b["items"], [])
        item = a["items"][0]["id"]
        self.assertEqual(self.client.get(f"/api/items/{item}", headers=self.h("tok-b")).status_code, 404)
        self.assertEqual(self.client.get(f"/api/images/{item}", headers=self.h("tok-a")).status_code, 200)
        self.assertEqual(self.client.get(f"/api/images/{item}", headers=self.h("tok-b")).status_code, 404)
        self.assertEqual(self.client.get(f"/api/images/{item}").status_code, 401)
        self.assertNotEqual(self.store.user_dir("user-a"), self.store.user_dir("user-b"))

    def test_changes_are_pushed(self):
        self.demo("user-a")
        self.client.post("/api/today/recommend", json=MANUAL, headers=self.h("tok-a"))
        self.client.post("/api/today/worn", json={"index": 1}, headers=self.h("tok-a"))
        self.assertEqual(self.store.pushes, ["user-a", "user-a"])
        self.client.get("/api/history", headers=self.h("tok-a"))        # okuma → yükleme yok
        self.assertEqual(len(self.store.pushes), 2)
        self.client.post("/api/account/delete-data", json={"confirm": True}, headers=self.h("tok-b"))
        self.assertEqual(self.store.deleted, ["user-b"])


# ---------------------------------------------------------------- yapay zekâ: vektör tarayıcıdan gelir
class TestLabelIndex(unittest.TestCase):
    def setUp(self):
        from kombin.vision import LabelIndex
        self.index = LabelIndex.load()

    def variant(self, group, key):
        keys, emb, owner = self.index.groups[group]
        return emb[np.flatnonzero(owner == keys.index(key))[0]]

    def test_file_covers_taxonomy(self):
        from kombin.taxonomy import CATEGORIES, PATTERNS, STYLES
        self.assertEqual(self.index.model_name, "patrickjohncyh/fashion-clip")
        self.assertEqual(self.index.dim, 512)
        self.assertEqual(set(self.index.groups["cat"][0]), {k for k, c in CATEGORIES.items() if c.prompts})
        self.assertEqual(set(self.index.groups["pat"][0]), set(PATTERNS))
        self.assertEqual(set(self.index.groups["sty"][0]), set(STYLES))

    def test_predicts_from_embedding(self):
        r = self.index.analyze_embedding(self.variant("cat", "kazak") * 3.0)   # uzunluk önemsiz
        self.assertEqual(r["category"], "kazak")
        self.assertAlmostEqual(float(np.linalg.norm(r["embedding"])), 1.0, places=5)
        for bad in ([1.0] * 10, [float("nan")] * 512, [0.0] * 512):
            with self.assertRaises(ValueError):
                self.index.analyze_embedding(bad)

    def test_save_load_roundtrip(self):
        from kombin.vision import LabelIndex
        with tempfile.TemporaryDirectory() as tmp:
            again = LabelIndex.load(self.index.save(Path(tmp) / "l.npz"))
        e = self.variant("pat", "cizgili")
        a, b = again.analyze_embedding(e), self.index.analyze_embedding(e)
        self.assertEqual((a["category"], a["pattern"], a["styles"], a["subtype"]),
                         (b["category"], b["pattern"], b["styles"], b["subtype"]))


@unittest.skipUnless(HAS_WEB, "fastapi kurulu değil")
class TestBrowserModel(WebTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.settings = Settings(data_root=root, model_id="kullanici/fashion-clip-vision-onnx")
        self.api = create_app(self.settings, weather_http=fake_weather)          # tagger="auto" → etiket dosyası
        self.client = TestClient(self.api)
        self.reg = self.api.state.registry

    def test_config_and_upload_with_embedding(self):
        cfg = self.client.get("/api/config").json()
        self.assertEqual(cfg["model"], {"id": "kullanici/fashion-clip-vision-onnx", "local": False})
        index = self.reg.model.tagger.index
        keys, emb, owner = index.groups["cat"]
        kazak = emb[np.flatnonzero(owner == keys.index("kazak"))[0]].tolist()
        files = [("files", ("a.jpg", photo(), "image/jpeg")), ("files", ("b.jpg", photo((20, 20, 200)), "image/jpeg")),
                 ("files", ("c.jpg", photo((20, 200, 20)), "image/jpeg"))]
        d = self.client.post("/api/uploads", files=files,
                             data={"embeddings": json.dumps([kazak, None, [1, 2, 3]])}).json()
        self.assertIn("3 fotoğraf analiz edildi", d["message"])
        v0, v1, v2 = (self.client.get(f"/api/uploads/{i}").json() for i in range(3))
        self.assertEqual(v0["category"], "kazak")
        self.assertEqual(v0["top3"][0]["label"], "Kazak")    # model tahmini gösterilir
        self.assertTrue(v1["uncertain"] and not v1["top3"])  # vektör yok → tür elle
        self.assertTrue(v2["uncertain"] and not v2["top3"])  # bozuk vektör → tür elle
        body = {"name": "", "category": "kazak", "color": "kırmızı", "pattern": "duz", "styles": ["gunluk"],
                "warmth": 3, "formality": 1}
        self.assertTrue(self.client.post("/api/uploads/0/save", json=body).json()["ok"])
        app = self.reg.get("local")
        item = app.wardrobe.list_items()[0]
        row = app.db.conn.execute("SELECT embedding FROM items WHERE id=?", (item.id,)).fetchone()
        self.assertEqual(len(row[0]), 512 * 4)               # vektör öğrenme için kaydedildi

    def test_no_model_id_means_no_browser_model(self):
        api = create_app(Settings(data_root=Path(self.tmp.name) / "x"), weather_http=fake_weather)
        with TestClient(api) as c:
            self.assertIsNone(c.get("/api/config").json()["model"])
        api.state.registry.close_all()

    def test_local_model_dir_is_served(self):
        mdir = Path(self.tmp.name) / "m"
        (mdir / "onnx").mkdir(parents=True)
        (mdir / "config.json").write_text('{"model_type": "clip"}')
        api = create_app(Settings(data_root=Path(self.tmp.name) / "y", model_dir=mdir), weather_http=fake_weather)
        with TestClient(api) as c:
            self.assertEqual(c.get("/api/config").json()["model"], {"id": "kombin-web-model", "local": True})
            self.assertEqual(c.get("/models/kombin-web-model/config.json").json(), {"model_type": "clip"})
        api.state.registry.close_all()


# ---------------------------------------------------------------- Supabase Storage (sahte REST)
class FakeResp:
    def __init__(self, status=200, data=None, content=b""):
        self.status_code, self._data, self.content = status, data, content

    def json(self):
        return self._data


class FakeStorage:
    """Supabase Storage REST API'sinin küçük bir taklidi (bellekte)."""

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.calls = []

    def _path(self, url):
        return url.split("/object/kombin/", 1)[1].replace("%20", " ")

    def post(self, url, headers=None, json=None, data=None, timeout=None):
        assert headers["Authorization"] == "Bearer service"
        if "/object/list/" in url:
            prefix = json["prefix"] + "/"
            names = set()
            for p in self.files:
                if p.startswith(prefix):
                    rest = p[len(prefix):]
                    names.add((rest.split("/")[0], "/" in rest))
            return FakeResp(data=[{"name": n, "id": None if folder else "x"} for n, folder in sorted(names)])
        self.calls.append(("up", self._path(url)))
        self.files[self._path(url)] = data
        return FakeResp()

    def get(self, url, headers=None, timeout=None):
        p = self._path(url)
        return FakeResp(content=self.files[p]) if p in self.files else FakeResp(404)

    def delete(self, url, headers=None, json=None, timeout=None):
        for p in json["prefixes"]:
            self.calls.append(("del", p))
            self.files.pop(p, None)
        return FakeResp()


@unittest.skipUnless(HAS_WEB, "fastapi kurulu değil")
class TestSupabaseStore(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.fake = FakeStorage()
        self.store = SupabaseStore("https://x.supabase.co", "service", "kombin", Path(self.tmp.name) / "a",
                                   session=self.fake)

    def tearDown(self):
        self.tmp.cleanup()

    def test_push_pull_delete(self):
        d = self.store.user_dir("u1")
        (d / "images").mkdir(parents=True)
        (d / "kombin.db").write_bytes(b"db1")
        (d / "images" / "a.jpg").write_bytes(b"img")
        (d / "kombin.db.tmp").write_bytes(b"x")                    # geçici dosya yüklenmez
        self.assertEqual(self.store.push("u1"), 2)
        self.assertEqual(set(self.fake.files), {"u1/kombin.db", "u1/images/a.jpg"})
        self.assertEqual(self.store.push("u1"), 0)                   # değişiklik yok → yükleme yok
        (d / "images" / "a.jpg").unlink()
        (d / "kombin.db").write_bytes(b"db2-longer")
        self.assertEqual(self.store.push("u1"), 2)
        self.assertEqual(self.fake.files, {"u1/kombin.db": b"db2-longer"})
        # başka bir sunucu (boş önbellek) aynı kullanıcıyı açar
        other = SupabaseStore("https://x.supabase.co", "service", "kombin", Path(self.tmp.name) / "b",
                              session=self.fake)
        self.assertEqual(other.pull("u1"), 1)
        self.assertEqual((other.user_dir("u1") / "kombin.db").read_bytes(), b"db2-longer")
        self.assertEqual(other.push("u1"), 0)
        other.delete_all("u1")
        self.assertEqual(other._pending.get("u1", set()), set())
        self.assertEqual(self.fake.files, {})
        self.assertNotIn("service", repr(self.store))

    def _remote(self, n=4):
        self.fake.files = {"u1/kombin.db": b"db", **{f"u1/images/{i}.jpg": b"img%d" % i for i in range(n)}}

    def test_photos_do_not_delay_opening(self):
        """Açılışta yalnızca veritabanı iner; bekleyen fotoğraflar `push` sırasında uzaktan silinmez."""
        self._remote()
        self.assertEqual(self.store.pull("u1"), 5)
        d = self.store.user_dir("u1")
        self.assertTrue((d / "kombin.db").is_file())
        self.assertFalse((d / "images" / "0.jpg").exists())
        self.assertEqual(self.store.push("u1"), 0)
        self.assertEqual(len(self.fake.files), 5)
        self.store.fetch("u1", "images/0.jpg")
        self.assertEqual((d / "images" / "0.jpg").read_bytes(), b"img0")
        self.assertEqual(self.store.push("u1"), 0)                   # inen dosya yeniden yüklenmez
        (d / "images" / "0.jpg").unlink()                            # inen fotoğraf silinince uzaktan da silinir
        self.assertEqual(self.store.push("u1"), 1)
        self.assertNotIn("u1/images/0.jpg", self.fake.files)
        self.store.fetch("u1", "images/0.jpg")                       # silinen geri gelmez
        self.assertFalse((d / "images" / "0.jpg").exists())

    def test_rest_arrives_in_background(self):
        self._remote(12)
        self.store.pull("u1")
        self.store.fetch_rest("u1")
        end = time.time() + 10
        while self.store._pending["u1"] and time.time() < end:
            time.sleep(.01)
        self.assertEqual(len(list((self.store.user_dir("u1") / "images").glob("*.jpg"))), 12)
        self.assertEqual(self.store.push("u1"), 0)

    def test_cancelled_download_writes_nothing(self):
        """İndirme sürerken hesap verisi silinirse fotoğraf diske geri yazılmaz."""
        self._remote(1)
        self.store.pull("u1")
        real = self.store._download

        def slow(path):
            data = real(path)
            self.store.forget_pending("u1")
            return data
        self.store._download = slow
        self.store.fetch("u1", "images/0.jpg")
        self.assertFalse((self.store.user_dir("u1") / "images" / "0.jpg").exists())

    def test_network_hiccup_is_retried(self):
        self._remote(1)
        self.store.pull("u1")
        real, calls = self.store._download, []

        def flaky(path):
            calls.append(path)
            if len(calls) == 1:
                raise OSError("ağ")
            return real(path)
        self.store._download = flaky
        self.store.fetch("u1", "images/0.jpg")
        self.assertTrue((self.store.user_dir("u1") / "images" / "0.jpg").is_file())

    def test_hard_delete_before_photo_arrives(self):
        """Fotoğraf henüz inmemişken "kalıcı sil": depodaki kopya da silinir."""
        settings = Settings(data_root=Path(self.tmp.name) / "d", supabase_url="https://x.supabase.co",
                            supabase_anon_key="anon", supabase_service_key="service")
        first = create_app(settings, tagger=None, store=self.store, auth=FakeAuth(), weather_http=fake_weather)
        create_demo_wardrobe(first.state.registry.get("user-a").wardrobe)
        first.state.registry.close_all()
        store = SupabaseStore("https://x.supabase.co", "service", "kombin", Path(self.tmp.name) / "e", session=self.fake)
        store.fetch_rest = lambda uid: None                          # arka plan henüz başlamadı
        api = create_app(settings, tagger=None, store=store, auth=FakeAuth(), weather_http=fake_weather)
        h = {"Authorization": "Bearer tok-a"}
        with TestClient(api) as c:
            it = api.state.registry.get("user-a").wardrobe.list_items()[0]
            self.assertIn(f"user-a/{it.image_path}", self.fake.files)
            before = len(self.fake.files)
            self.assertEqual(c.delete(f"/api/items/{it.id}?hard=true&confirm=true", headers=h).status_code, 200)
            self.assertNotIn(f"user-a/{it.image_path}", self.fake.files)
            self.assertEqual(len(self.fake.files), before - 1)       # öteki fotoğraflar duruyor

    def test_bad_user_id(self):
        with self.assertRaises(ValueError):
            self.store.user_dir("../baska")

    def test_full_app_on_storage(self):
        """Gerçek KombinApp, Storage'a eşitlenen klasörde: kapat → başka sunucuda aç → veri aynı."""
        settings = Settings(data_root=Path(self.tmp.name) / "s1", supabase_url="https://x.supabase.co",
                            supabase_anon_key="anon", supabase_service_key="service")
        api = create_app(settings, tagger=None, store=self.store, auth=FakeAuth(), weather_http=fake_weather)
        with TestClient(api) as c:
            create_demo_wardrobe(api.state.registry.get("user-a").wardrobe)
            api.state.registry.push("user-a")
            c.post("/api/today/recommend", json=MANUAL, headers={"Authorization": "Bearer tok-a"})
            c.post("/api/today/worn", json={"index": 1}, headers={"Authorization": "Bearer tok-a"})
        api.state.registry.close_all()
        self.assertTrue(any(p.startswith("user-a/images/") for p in self.fake.files))
        store2 = SupabaseStore("https://x.supabase.co", "service", "kombin", Path(self.tmp.name) / "s2",
                               session=self.fake)
        settings2 = Settings(data_root=Path(self.tmp.name) / "s2", supabase_url="https://x.supabase.co",
                             supabase_anon_key="anon", supabase_service_key="service")
        api2 = create_app(settings2, tagger=None, store=store2, auth=FakeAuth(), weather_http=fake_weather)
        with TestClient(api2) as c2:
            h = c2.get("/api/history", headers={"Authorization": "Bearer tok-a"}).json()
            self.assertEqual(len(h["entries"]), 1)
            img = h["entries"][0]["items"][0]["id"]                    # fotoğraflar da geldi
            self.assertEqual(c2.get(f"/api/images/{img}", headers={"Authorization": "Bearer tok-a"}).status_code, 200)
        api2.state.registry.close_all()


if __name__ == "__main__":
    unittest.main()
