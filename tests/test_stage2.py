"""Aşama 2 testleri: hava durumu (Open-Meteo) ve kombin motoruna etkisi.

Testler sahte HTTP yanıtlarıyla internetsiz çalışır. Gerçek API'yi de denemek için:
    KOMBIN_LIVE_TESTS=1 python -m unittest tests.test_stage2 -v
"""
import datetime as dt
import os
import tempfile
import unittest
from pathlib import Path

from kombin.config import Config
from kombin.db import Database
from kombin.demo import create_demo_wardrobe
from kombin.recommender import Context, Recommender
from kombin.ui_html import render_weather
from kombin.wardrobe import Wardrobe
from kombin.weather import (Location, WeatherClient, WeatherError, build_context, load_location,
                            save_location, summarize_hourly)

TODAY = dt.date.today()
ANKARA = Location("Ankara", 39.92, 32.85, "Türkiye", "Ankara", "Europe/Istanbul")


def fake_forecast(date, feels, prob=0, precip=0.0, snow=0.0, code=2, wind=10.0):
    """24 saatlik sahte Open-Meteo yanıtı. feels: tek sayı ya da 24 elemanlı liste."""
    feels = feels if isinstance(feels, list) else [feels] * 24
    return {"timezone": "Europe/Istanbul", "hourly": {
        "time": [f"{date.isoformat()}T{h:02d}:00" for h in range(24)],
        "temperature_2m": [f + 1.5 for f in feels],
        "apparent_temperature": feels,
        "precipitation_probability": [prob] * 24,
        "precipitation": [precip] * 24,
        "snowfall": [snow] * 24,
        "weather_code": [code] * 24,
        "wind_speed_10m": [wind] * 24,
        "wind_gusts_10m": [wind * 1.6] * 24,
    }}


class FakeHttp:
    def __init__(self, forecast=None, geocode=None, fail=False):
        self.forecast, self.geocode, self.fail, self.calls = forecast, geocode, fail, []

    def __call__(self, url, params):
        self.calls.append((url, dict(params)))
        if self.fail:
            raise WeatherError("ağ yok")
        return self.geocode if "geocoding" in url else self.forecast


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.config = Config(Path(self.tmp.name)).ensure()
        self.db = Database(self.config.db_path)
        self.wardrobe = Wardrobe(self.db, self.config)
        self.rec = Recommender(self.db, self.wardrobe)

    def tearDown(self):
        self.db.conn.close()
        self.tmp.cleanup()


class TestWeatherParsing(Base):
    def test_search_city(self):
        http = FakeHttp(geocode={"results": [
            {"name": "Ankara", "latitude": 39.92, "longitude": 32.85, "country": "Türkiye",
             "admin1": "Ankara", "timezone": "Europe/Istanbul"},
            {"name": "Ankara", "latitude": 7.1, "longitude": 125.6, "country": "Filipinler", "admin1": "Davao"}]})
        locs = WeatherClient(http_get=http).search_city("Ankara")
        self.assertEqual(locs[0].label, "Ankara, Türkiye")
        self.assertEqual(locs[1].label, "Ankara, Davao, Filipinler")
        self.assertEqual(http.calls[0][1]["language"], "tr")
        self.assertEqual(WeatherClient(http_get=FakeHttp(geocode={})).search_city("Xyzq"), [])

    def test_summary_window_and_design_temp(self):
        feels = [float(h) for h in range(24)]                    # saat h'de h °C
        dw = summarize_hourly(fake_forecast(TODAY, feels)["hourly"], TODAY, 8, 20, "Test")
        self.assertEqual(len(dw.hourly), 13)
        self.assertEqual((dw.feels_min, dw.feels_max), (8.0, 20.0))
        self.assertAlmostEqual(dw.design_temp, 0.6 * 14 + 0.4 * 8)  # soğuk uca ağırlıklı
        self.assertFalse(dw.rain or dw.snow)

    def test_rain_and_snow_flags(self):
        rainy = summarize_hourly(fake_forecast(TODAY, 10, prob=70, code=63)["hourly"], TODAY, 8, 20, "T")
        self.assertTrue(rainy.rain)
        self.assertEqual(rainy.description, "yağmurlu")
        drizzle = summarize_hourly(fake_forecast(TODAY, 10, prob=20, precip=0.2, code=51)["hourly"], TODAY, 8, 20, "T")
        self.assertTrue(drizzle.rain)                             # 13 saat × 0.2 mm = 2.6 mm
        snowy = summarize_hourly(fake_forecast(TODAY, -3, prob=90, snow=0.5, code=73)["hourly"], TODAY, 8, 20, "T")
        self.assertTrue(snowy.snow)
        self.assertFalse(snowy.rain)
        self.assertIn("Ankara", render_weather(summarize_hourly(fake_forecast(TODAY, 5)["hourly"], TODAY, 8, 20, "Ankara")))

    def test_invalid_requests(self):
        wc = WeatherClient(http_get=FakeHttp(forecast=fake_forecast(TODAY, 10)))
        with self.assertRaises(WeatherError):
            wc.day_weather(ANKARA, TODAY + dt.timedelta(days=30))
        with self.assertRaises(WeatherError):
            wc.day_weather(ANKARA, TODAY, 20, 8)
        with self.assertRaises(WeatherError):
            wc.search_city(" a ")

    def test_cache_memory_and_db(self):
        http = FakeHttp(forecast=fake_forecast(TODAY, 10))
        wc = WeatherClient(self.db, http_get=http)
        wc.day_weather(ANKARA, TODAY)
        wc.day_weather(ANKARA, TODAY, 6, 23)                     # farklı saatler, aynı ham veri
        self.assertEqual(len(http.calls), 1)
        http2 = FakeHttp(forecast=fake_forecast(TODAY, 10))
        WeatherClient(self.db, http_get=http2).day_weather(ANKARA, TODAY)   # yeni oturum, aynı DB
        self.assertEqual(len(http2.calls), 0)

    def test_location_setting_persists(self):
        self.assertIsNone(load_location(self.db))
        save_location(self.db, ANKARA)
        self.assertEqual(load_location(self.db), ANKARA)


class TestWeatherRecommendations(Base):
    def setUp(self):
        super().setUp()
        create_demo_wardrobe(self.wardrobe)

    def ctx_for(self, **forecast_kw):
        wc = WeatherClient(http_get=FakeHttp(forecast=fake_forecast(TODAY, **forecast_kw)))
        return build_context(wc, ANKARA, TODAY)

    def test_rainy_cold_day(self):
        ctx, dw = self.ctx_for(feels=7, prob=80, precip=0.5, code=63)
        self.assertTrue(ctx.rain)
        self.assertEqual(ctx.temperature, 7)
        outfits = self.rec.recommend(ctx)
        for o in outfits:
            cats = {it.category for it in o.items}
            self.assertNotIn("sandalet", cats)
            self.assertTrue(any(it.slot == "outer" for it in o.items))
            self.assertTrue(any("şemsiye" in r for r in o.reasons))
            self.assertIn("Ankara", o.reasons[0])
        self.assertTrue(any(any(it.waterproof for it in o.items) for o in outfits))

    def test_snow_prefers_boots(self):
        ctx, _ = self.ctx_for(feels=-4, prob=90, snow=0.6, code=73)
        outfits = self.rec.recommend(ctx)
        boots = sum(1 for o in outfits if any(it.category == "bot" for it in o.items))
        self.assertGreaterEqual(boots, len(outfits) // 2 + 1)

    def test_warm_day_cool_morning_allows_light_layer(self):
        # sabah 12°C, öğleden sonra 27°C: ince bir dış katman serbest, kalın mont/kaban yok
        ctx = Context(date=TODAY, temperature=24, temp_min=12, temp_max=27)
        outfits = self.rec.recommend(ctx)
        for o in outfits:
            heavy = [it for it in o.items if it.slot == "outer" and it.warmth > 2]
            self.assertFalse(heavy, [it.name for it in heavy])
            self.assertTrue(any("katmanlı" in r for r in o.reasons))
        ctx_hot = Context(date=TODAY, temperature=24, temp_min=22, temp_max=27)
        self.assertFalse(any(any(it.slot == "outer" for it in o.items) for o in self.rec.recommend(ctx_hot)))

    def test_hot_day_no_boots(self):
        ctx, _ = self.ctx_for(feels=31)
        for o in self.rec.recommend(ctx):
            self.assertNotIn("bot", {it.category for it in o.items})

    def test_fallback_when_api_fails(self):
        wc = WeatherClient(http_get=FakeHttp(fail=True))
        ctx, dw = build_context(wc, ANKARA, dt.date(2026, 1, 10))
        self.assertIsNone(dw)
        self.assertIsNone(ctx.temperature)
        outfits = self.rec.recommend(ctx)                       # uygulama çökmemeli
        self.assertTrue(any("alınamadı" in r for r in outfits[0].reasons))
        ctx2, _ = build_context(wc, None)
        self.assertIn("Konum", ctx2.weather_note)

    def test_http_errors_never_show_the_address(self):
        """Canlı sitede görülen hata: 429 iletisi adres ve koordinatla birlikte karta yazılıyordu."""
        from unittest import mock
        from kombin.weather import FORECAST_URL, _default_http_get
        import requests

        def reply(code):
            res = requests.Response()
            res.status_code, res.url = code, FORECAST_URL + "?latitude=37.7"
            return res
        for code, tries in ((429, 1), (503, 2)):
            with mock.patch("requests.get", side_effect=lambda *a, **k: reply(code)) as get:
                with self.assertRaises(WeatherError) as err:
                    _default_http_get(FORECAST_URL, {"latitude": 37.7})
                self.assertNotIn("http", str(err.exception))
                self.assertNotIn("37.7", str(err.exception))
                self.assertEqual(get.call_count, tries)


@unittest.skipUnless(os.environ.get("KOMBIN_LIVE_TESTS") == "1", "canlı API testi için KOMBIN_LIVE_TESTS=1")
class TestLiveOpenMeteo(unittest.TestCase):
    def test_live_city_and_forecast(self):
        wc = WeatherClient()
        locs = wc.search_city("Ankara")
        self.assertTrue(locs)
        loc = locs[0]
        self.assertAlmostEqual(loc.latitude, 39.9, delta=0.5)
        dw = wc.day_weather(loc, dt.date.today(), 8, 20)
        self.assertEqual(len(dw.hourly), 13)
        self.assertTrue(-45 < dw.feels_min <= dw.feels_max < 55)
        tomorrow = wc.day_weather(loc, dt.date.today() + dt.timedelta(days=1))
        self.assertEqual(tomorrow.date, dt.date.today() + dt.timedelta(days=1))
        print("\n   ", dw.summary_tr())


if __name__ == "__main__":
    unittest.main(verbosity=2)
