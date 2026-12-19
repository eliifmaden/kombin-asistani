"""Web arayüzü için düz veri (JSON) görünümleri.

Servis katmanı (`KombinApp`) Colab ile ortaktır ve metinlerinde simge kullanır. Web arayüzü simge yerine
ikon seti (static/icons.svg) kullandığı için metinler burada temizlenir; kombin açıklamaları da kısaltılır:

- `short`: kartın altında görünen en çok iki kısa satır.
- `why`  : "Neden bu kombin?" penceresinde, isteyene gösterilen ayrıntılar.
"""
from __future__ import annotations

import re

from .. import garments as G
from ..events import KINDS, STYLES_TR
from ..fashion import style_name
from ..taxonomy import OUTFIT_SLOTS, PATTERNS, SEASON_TR, SLOT_TR, STYLES
from ..ui_html import COMPONENT_TR

_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\u2300-\u23FF\u2139\uFE0F\u200D\u20E3]+")

# WMO hava kodu → ikon adı
_WEATHER_ICON = {0: "sun", 1: "sun", 2: "cloud-sun", 3: "cloud", 45: "cloud-fog", 48: "cloud-fog",
                 71: "cloud-snow", 73: "cloud-snow", 75: "cloud-snow", 77: "cloud-snow", 85: "cloud-snow",
                 86: "cloud-snow", 95: "cloud-lightning", 96: "cloud-lightning", 99: "cloud-lightning"}

INTENT_ICON = {"rahat": "couch", "sik": "sparkle", "klasik": "briefcase", "spor": "person-simple-run",
               "usumek_istemiyorum": "snowflake", "renkli": "palette"}
EVENT_ICON = {"mulakat": "microphone-stage", "taziye": "flower-lotus", "davet": "champagne", "is": "briefcase",
              "aksam": "wine", "okul": "graduation-cap", "gezi": "mountains", "gunluk": "coffee",
              "spor": "person-simple-run", "diger": "push-pin"}

# Açıklama satırının başındaki simge → ikon adı. Listede olmayanlar "info" ile gösterilir.
_REASON_ICON = {"🧣": "snowflake", "😎": "sunglasses", "🧥": "coat-hanger", "🧅": "stack", "☔": "umbrella",
                "☂": "umbrella", "💨": "wind", "📅": "calendar-check", "🖤": "palette", "🎒": "person-simple-run",
                "👗": "coat-hanger", "🪡": "sparkle", "✂": "info", "😌": "couch", "🌈": "palette", "🧑": "user", "🎯": "user", "👍": "thumbs-up", "💡": "brain",
                "🖼": "eye", "🎨": "palette", "⭐": "heart", "🔁": "repeat", "✨": "sparkle"}


def plain(text: str | None) -> str:
    """Metindeki simgeleri siler (HTML etiketleri ve oklar kalır)."""
    text = _EMOJI.sub("", text or "")
    return re.sub(r"[ \t]{2,}", " ", text).replace("( ", "(").strip()


def is_ok(message: str) -> bool:
    return not (message or "").startswith("⚠️")


def choices(pairs) -> list[dict]:
    return [{"label": plain(str(label)), "value": value} for label, value in pairs]


# ------------------------------------------------------------------ parça
def image_key(item) -> str | None:
    """Fotoğraf değişince değişen anahtar (tarayıcı önbelleği için)."""
    return item.image_path.rsplit("/", 1)[-1].split(".")[0][:12] if item.image_path else None


def item(it) -> dict:
    return {
        "id": it.id, "name": it.name, "slot": it.slot, "slot_tr": SLOT_TR.get(it.slot, ""),
        "type": it.category_tr, "color": it.primary_color, "hex": it.colors[0]["hex"] if it.colors else "#888888",
        "pattern": PATTERNS.get(it.pattern, ("",))[0], "img": image_key(it),
        "styles": [STYLES[s][0] for s in it.styles if s in STYLES],
        "seasons": [SEASON_TR.get(s, s) for s in it.seasons], "warmth": it.warmth, "formality": it.formality,
        "details": list(G.known(it).values()) if G.is_current(it.traits, it.category) else [],
    }


def items(seq) -> list[dict]:
    return [item(i) for i in seq or []]


# ------------------------------------------------------------------ kombin
def _fit(value: float) -> str:
    return "ideal kalınlıkta" if value > 0.85 else "uygun kalınlıkta" if value > 0.6 else "elinizdeki en yakın seçenek"


def short_reasons(outfit, ctx) -> list[dict]:
    """Kartta görünen özet: hava uyumu + günün en önemli tek bilgisi."""
    temp, _ = ctx.effective_temperature(apply_intents=False)
    out = [{"icon": "thermometer-simple", "text": f"{temp:.0f}° için {_fit(outfit.components['weather'])}"}]
    plan = ctx.event_plan()
    events = plan.events_for_style(outfit.style)
    if events:
        out.append({"icon": "calendar-check", "text": f"{plan.label(events[0]).capitalize()} için hazırlandı"})
    elif ctx.snow:
        out.append({"icon": "cloud-snow", "text": "Kar bekleniyor"})
    elif ctx.rain or (ctx.precip_prob or 0) >= 40:
        out.append({"icon": "umbrella", "text": "Yağmur bekleniyor, şemsiye alın"})
    elif ctx.temp_range >= 8:
        out.append({"icon": "stack", "text": f"Gün içinde {ctx.temp_range:.0f}° fark var, kat kat giyinin"})
    elif outfit.favorite:
        out.append({"icon": "heart", "text": "Favorilerinizden"})
    elif outfit.fashion_style:
        out.append({"icon": "coat-hanger", "text": f"Tarzı: {style_name(outfit.fashion_style)}"})
    elif outfit.components.get("novelty", 0) > 0.9:
        out.append({"icon": "sparkle", "text": "Son günlerde giymediğiniz parçalar"})
    elif outfit.components.get("color", 0) > 0.7:
        out.append({"icon": "palette", "text": "Renkleri birbiriyle uyumlu"})
    return out


def why(outfit, ctx) -> list[dict]:
    """Ayrıntı penceresi: kartta zaten görünen hava, amaç ve resmiyet satırları tekrar edilmez."""
    temp, _ = ctx.effective_temperature()
    out = [{"icon": "thermometer-simple", "text": f"Kombin {temp:.0f}°C'ye göre hazırlandı, "
                                                  f"{_fit(outfit.components['weather'])}."}]
    for r in outfit.reasons:
        mark, text = r[:1], plain(r)
        if mark in ("🌡", "🗓") or "ortalama resmiyet" in r or (ctx.weather_note and ctx.weather_note in r):
            continue
        if mark == "🔁":
            text = text.split(";")[0].rstrip(".") + "."
        out.append({"icon": _REASON_ICON.get(mark, "info"), "text": text})
    return out[:8]


def outfit(o, ctx, index: int) -> dict:
    return {
        "index": index, "id": o.outfit_id, "style": o.style, "style_tr": o.style_tr, "score": round(o.score * 100),
        "favorite": bool(o.favorite), "items": items(o.items), "accessories": items(o.accessories),
        "short": short_reasons(o, ctx), "why": why(o, ctx),
        "bars": [{"label": COMPONENT_TR.get(k, k), "value": round(v, 2)} for k, v in o.components.items()],
    }


def weather(ctx, dw, auto: bool) -> dict:
    temp, estimated = ctx.effective_temperature(apply_intents=False)
    if dw is not None:
        icon = _WEATHER_ICON.get(dw.code, "cloud-rain")
        return {"icon": icon, "temp": round(temp), "text": f"{dw.location.split(',')[0]}, {dw.description}",
                "range": [round(dw.feels_min), round(dw.feels_max)], "problem": None}
    icon = "cloud-snow" if ctx.snow else "cloud-rain" if ctx.rain else "thermometer-simple"
    problem = None
    if auto:
        problem = "location" if ctx.city is None else "offline"
    return {"icon": icon, "temp": round(temp), "text": "mevsim ortalaması" if estimated else "sizin girdiğiniz",
            "range": None, "problem": problem}


def events(evs) -> list[dict]:
    return [{"time": e.time_label, "title": e.title or "(başlıksız)", "kind": KINDS[e.kind].tr if e.kind in KINDS else "",
             "icon": EVENT_ICON.get(e.kind, "push-pin"), "style": STYLES_TR.get(KINDS[e.kind].style) if e.kind in KINDS
             else None} for e in evs]


def today(result) -> dict:
    """KombinApp.today() sonucu."""
    ctx = result.ctx
    return {
        "outfits": [outfit(o, ctx, i) for i, o in enumerate(result.outfits, 1)],
        "weather": weather(ctx, result.weather, result.auto_weather) if ctx else None,
        "events": events(result.events), "note": plain(result.note) or None, "error": plain(result.error) or None,
    }


# ------------------------------------------------------------------ geçmiş, favoriler, özet, öğrenilenler
def history(entries) -> list[dict]:
    return [{
        "id": e["id"], "date": e["date"], "style": STYLES[e["style"]][0] if e.get("style") in STYLES else "Kendi kombinim",
        "weather": plain(e.get("weather")), "favorite": e["favorite"], "rating": e.get("rating"),
        "items": items(e["items"]), "accessories": items(e.get("accessories")),
    } for e in entries]


def favorites(favs) -> list[dict]:
    return [{"id": f["outfit_id"], "note": f["note"] or "", "items": items(f["items"]), "complete": f["complete"],
             "times_worn": f["times_worn"], "last_worn": f["last_worn"]} for f in favs]


def stats(summary: dict, forgotten: list) -> dict:
    top = summary.get("top_outfit")
    return {
        "days": summary["days"], "wears": summary["wears"], "unique": summary["unique_outfits"],
        "repeat": round(summary["repeat_rate"] * 100), "favorites": summary["favorites"],
        "most_worn": [{**item(it), "times": n} for it, n in summary["most_worn"]],
        "top": {"times": top["times"], "items": items(top["items"])} if top else None,
        "forgotten": [{**item(d["item"]), "idle": None if d["last_worn"] is None else d["idle_days"]}
                      for d in forgotten[:12]],
    }


def learned(s: dict, log: list, reasons: dict) -> dict:
    notes = []
    if s["temp_offset"]:
        warm = s["temp_offset"] > 0
        notes.append(f"Kombinler {abs(s['temp_offset']):.0f}°C daha {'kalın' if warm else 'ince'} hazırlanıyor.")
    for style, b in s["formality"].items():
        notes.append(f"{STYLES[style][0]} kombinler biraz daha {'gündelik' if b < 0 else 'resmî'} seçiliyor.")
    return {
        "n": s["n"], "likes": s["likes"], "dislikes": s["dislikes"], "weight": round(s["preference_weight"] * 100),
        "liked": [plain(n) for n, _ in s["liked"]], "disliked": [plain(n) for n, _ in s["disliked"]], "notes": notes,
        "log": [{
            "id": e["id"], "date": e["date"], "rating": e["rating"], "comment": e["comment"] or "",
            "reasons": [plain(reasons[r].tr) for r in e["reasons"] if r in reasons],
            "items": items([i for i in e["items"] if i.slot in OUTFIT_SLOTS]),
        } for e in log],
    }
