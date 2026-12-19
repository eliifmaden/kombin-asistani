"""HTML kartları: gardırop galerisi ve kombin önerileri.

Colab'da IPython.display.HTML ile gösterilir. Aynı HTML/CSS yapısı web aşamasında
şablon olarak yeniden kullanılacak.
"""
from __future__ import annotations

import base64
import html
import io
from functools import lru_cache

from PIL import Image

from .taxonomy import PATTERNS, SEASON_TR, SLOT_TR, STYLES

WEEKDAYS_TR = ("Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar")

CSS = """
<style>
.kb-wrap{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:#1f2328}
.kb-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:12px}
.kb-card{background:#fff;border:1px solid #e3e5e8;border-radius:14px;padding:10px;box-shadow:0 1px 3px rgba(0,0,0,.05)}
.kb-card img{width:100%;height:150px;object-fit:contain;background:#f6f7f8;border-radius:10px}
.kb-name{font-weight:600;margin:6px 0 2px;font-size:14px}
.kb-meta{font-size:12px;color:#57606a;line-height:1.45}
.kb-chip{display:inline-block;width:12px;height:12px;border-radius:50%;border:1px solid #ccc;vertical-align:middle;margin-right:3px}
.kb-outfit{background:#fff;border:1px solid #e3e5e8;border-radius:16px;padding:14px;margin:0 0 14px;box-shadow:0 1px 4px rgba(0,0,0,.06)}
.kb-head{display:flex;justify-content:space-between;align-items:center;margin-bottom:10px}
.kb-badge{background:#1f2328;color:#fff !important;border-radius:999px;padding:3px 12px;font-size:13px;font-weight:600}
.kb-score{font-size:13px;color:#57606a}
.kb-row{display:flex;gap:10px;flex-wrap:wrap}
.kb-piece{width:130px;text-align:center;font-size:12px;color:#57606a}
.kb-piece img{width:130px;height:130px;object-fit:contain;background:#f6f7f8;border-radius:10px}
.kb-reasons{margin:10px 0 0;padding-left:0;list-style:none;font-size:13px;line-height:1.6}
.kb-bars{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px}
.kb-bar{font-size:11px;color:#57606a}
.kb-bar span{display:inline-block;height:6px;background:#4c8bf5;border-radius:3px;vertical-align:middle;margin-left:4px}
.kb-acc{width:84px}
.kb-acc img{width:84px;height:84px}
.kb-sub{font-size:12px;color:#57606a;margin:8px 0 4px}
.kb-star{color:#e3a008;font-size:16px;margin-left:6px}
.kb-stats{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:12px}
.kb-stat{background:#f6f7f8;border-radius:12px;padding:8px 14px;font-size:12px;color:#57606a}
.kb-stat b{display:block;font-size:20px;color:#1f2328}
.kb-warn{color:#b35900;font-size:12px}
.kb-tags{display:flex;gap:6px;flex-wrap:wrap;margin:4px 0 8px}
.kb-tag{border-radius:999px;padding:3px 10px;font-size:12px}
.kb-pos{background:#e6f4ea;color:#1e6b34}
.kb-neg{background:#fdecea;color:#a12622}
</style>
"""

COMPONENT_TR = {"weather": "Hava", "style": "Stil", "color": "Renk", "fashion": "Stil kuralları", "novelty": "Yenilik", "preference": "Kişisel tercih",
                "comfort": "Rahatlık", "colorful": "Renklilik", "sober": "Sade renk"}


@lru_cache(maxsize=512)
def _thumb_b64(path: str, size: int = 260) -> str:
    try:
        img = Image.open(path).convert("RGB")
    except Exception:
        img = Image.new("RGB", (size, size), (230, 230, 230))
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _img_tag(wardrobe, item) -> str:
    p = wardrobe.image_abspath(item)
    return f'<img src="{_thumb_b64(str(p))}" alt="{html.escape(item.name)}">' if p else ""


def _chips(item) -> str:
    return "".join(f'<span class="kb-chip" style="background:{c["hex"]}" title="{html.escape(c["name"])}"></span>'
                   for c in item.colors[:3])


def render_wardrobe(items, wardrobe) -> str:
    if not items:
        return CSS + '<div class="kb-wrap">Gardırop boş. Önce kıyafet ekleyin.</div>'
    cards = []
    for it in items:
        styles = ", ".join(STYLES[s][0] for s in it.styles if s in STYLES) or "-"
        seasons = ", ".join(SEASON_TR.get(s, s) for s in it.seasons) or "-"
        cards.append(f"""
        <div class="kb-card">{_img_tag(wardrobe, it)}
          <div class="kb-name">#{it.id} · {html.escape(it.name)}</div>
          <div class="kb-meta">{SLOT_TR[it.slot]} › {html.escape(it.category_tr)}<br>
            {_chips(it)} {html.escape(it.primary_color)} · {PATTERNS.get(it.pattern, ('-',))[0]}<br>
            Stil: {styles}<br>Mevsim: {seasons}<br>
            Kalınlık {it.warmth}/5 · Resmiyet {it.formality}/5</div>
        </div>""")
    return CSS + f'<div class="kb-wrap"><div class="kb-grid">{"".join(cards)}</div></div>'


def _pieces(wardrobe, items, cls: str = "kb-piece", caption: bool = True) -> str:
    return "".join(
        f'<div class="{cls}">{_img_tag(wardrobe, it)}'
        f'{"<div>" + html.escape(it.name) + "</div>" if caption else ""}</div>'
        for it in items)


def _date_tr(iso: str) -> str:
    import datetime as dt
    d = dt.date.fromisoformat(iso[:10])
    return f"{d:%d.%m.%Y} {WEEKDAYS_TR[d.weekday()]}"


def render_outfit(outfit, wardrobe, index: int | None = None) -> str:
    pieces = _pieces(wardrobe, outfit.items)
    accs = getattr(outfit, "accessories", [])
    acc_html = (f'<div class="kb-sub">Aksesuarlar</div><div class="kb-row">'
                f'{_pieces(wardrobe, accs, "kb-piece kb-acc")}</div>') if accs else ""
    reasons = "".join(f"<li>{html.escape(r)}</li>" for r in outfit.reasons)
    bars = "".join(
        f'<div class="kb-bar">{COMPONENT_TR.get(k, k)}<span style="width:{int(v * 60)}px"></span></div>'
        for k, v in outfit.components.items())
    title = f"{index}. " if index is not None else ""
    star = '<span class="kb-star" title="Favori">★</span>' if getattr(outfit, "favorite", False) else ""
    return f"""
    <div class="kb-outfit">
      <div class="kb-head"><span><span class="kb-badge">{title}{outfit.style_tr}</span>{star}</span>
        <span class="kb-score">Uyum puanı: {outfit.score * 100:.0f}/100</span></div>
      <div class="kb-row">{pieces}</div>
      {acc_html}
      <ul class="kb-reasons">{reasons}</ul>
      <div class="kb-bars">{bars}</div>
    </div>"""


def render_outfits(outfits, wardrobe) -> str:
    if not outfits:
        return CSS + '<div class="kb-wrap">Uygun kombin bulunamadı.</div>'
    body = "".join(render_outfit(o, wardrobe, i + 1) for i, o in enumerate(outfits))
    return CSS + f'<div class="kb-wrap">{body}</div>'


def render_weather(dw) -> str:
    """Günün hava özeti + saatlik şerit (DayWeather)."""
    from .weather import WMO
    hours = "".join(
        f'<div style="text-align:center;min-width:44px">'
        f'<div style="font-size:11px;color:#57606a">{h["hour"]:02d}</div>'
        f'<div style="font-size:16px">{WMO.get(h["code"], ("", "🌡️"))[1]}</div>'
        f'<div style="font-size:12px;font-weight:600">{h["feels"]:.0f}°</div>'
        f'<div style="font-size:10px;color:#2f6fd6">{h["prob"]:.0f}%</div></div>'
        for h in dw.hourly)
    flags = []
    if dw.rain:
        flags.append("☔ yağmurlu")
    if dw.snow:
        flags.append("❄️ karlı")
    if dw.wind_max >= 30:
        flags.append("💨 rüzgârlı")
    return CSS + f"""
    <div class="kb-wrap"><div class="kb-outfit">
      <div class="kb-head"><span class="kb-badge">{dw.icon} {html.escape(dw.location)}</span>
        <span class="kb-score">{dw.date:%d.%m.%Y} · {dw.start_hour:02d}:00–{dw.end_hour:02d}:00</span></div>
      <div style="font-size:14px;line-height:1.6">
        <b>{html.escape(dw.description.capitalize())}</b> · sıcaklık {dw.temp_min:.0f}…{dw.temp_max:.0f}°C ·
        hissedilen {dw.feels_min:.0f}…{dw.feels_max:.0f}°C · yağış olasılığı %{dw.precip_prob_max:.0f}
        ({dw.precip_sum:.1f} mm) · rüzgâr {dw.wind_max:.0f} km/sa (hamle {dw.gust_max:.0f})<br>
        Kombin için esas alınan sıcaklık: <b>{dw.design_temp:.0f}°C</b> {" · ".join(flags)}
      </div>
      <div style="display:flex;gap:6px;overflow-x:auto;margin-top:10px">{hours}</div>
    </div></div>"""


def render_events(events, date, source: str | None = None, note: str | None = None,
                  hours: tuple | None = None) -> str:
    """Aşama 6: günün etkinlikleri ve çıkarılan türleri. Başlıklar yalnızca ekranda gösterilir, kaydedilmez."""
    from .events import KINDS, STYLES_TR, plan_for
    src = {"google": "Google Takvim", "ical": "iCal (gizli adres)", "manuel": "elle yazıldı"}.get(source or "", "")
    rows = []
    for e in events:
        k = KINDS.get(e.kind, KINDS["diger"])
        style = STYLES_TR.get(k.style, "—")
        online = " · online" if e.online else ""
        rows.append(f'<tr><td style="padding:2px 10px 2px 0;white-space:nowrap"><b>{e.time_label}</b></td>'
                    f'<td style="padding:2px 10px 2px 0">{html.escape(e.title or "(başlıksız)")}</td>'
                    f'<td style="padding:2px 10px 2px 0;white-space:nowrap">{k.icon} {k.tr}{online}</td>'
                    f'<td style="padding:2px 0;color:#57606a;white-space:nowrap">→ {style}</td></tr>')
    plan = plan_for(events)
    lines = []
    if plan.styles:
        lines.append("Önerilecek stil(ler): <b>" + ", ".join(STYLES_TR[s] for s in plan.styles) + "</b>")
    elif events:
        lines.append("Etkinliklerin türü tanınmadı; kombin hava ve amacınıza göre hazırlanır.")
    if hours:
        lines.append(f"Hava durumu {hours[0]:02d}:00–{hours[1]:02d}:00 arası için hesaplanır")
    if note:
        lines.append("⚠️ " + html.escape(note))
    body = (f'<table style="font-size:14px;border-collapse:collapse">{"".join(rows)}</table>' if rows
            else '<div style="font-size:14px">Bu gün için etkinlik yok.</div>')
    return CSS + f"""
    <div class="kb-wrap"><div class="kb-outfit">
      <div class="kb-head"><span class="kb-badge">🗓️ Takvim</span>
        <span class="kb-score">{date:%d.%m.%Y}{" · " + src if src else ""}</span></div>
      {body}
      <div style="font-size:13px;color:#57606a;margin-top:6px">{" · ".join(lines)}</div>
    </div></div>"""


def render_history(entries, wardrobe) -> str:
    """Giyim geçmişi (History.wear_log çıktısı)."""
    if not entries:
        return CSS + '<div class="kb-wrap">Henüz giyilmiş kombin kaydı yok.</div>'
    rows = []
    for e in entries:
        style = STYLES[e["style"]][0] if e.get("style") in STYLES else "Kendi kombinim"
        star = '<span class="kb-star" title="Favori">★</span>' if e.get("favorite") else ""
        if e.get("rating"):
            star += f' <span title="Geri bildiriminiz">{"👍" if e["rating"] > 0 else "👎"}</span>'
        from .intents import describe
        meta = " · ".join(x for x in (style, e.get("weather"), describe(e.get("intents") or [])) if x)
        accs = e.get("accessories") or []
        acc_html = f'<div class="kb-row" style="margin-top:6px">{_pieces(wardrobe, accs, "kb-piece kb-acc", False)}</div>' if accs else ""
        rows.append(f'<div class="kb-outfit"><div class="kb-head"><span><span class="kb-badge">{_date_tr(e["date"])}'
                    f'</span>{star}</span><span class="kb-score">{html.escape(meta)} · kayıt #{e["id"]}</span></div>'
                    f'<div class="kb-row">{_pieces(wardrobe, e["items"])}</div>{acc_html}</div>')
    return CSS + f'<div class="kb-wrap">{"".join(rows)}</div>'


def render_favorites(favs, wardrobe) -> str:
    """Favori kombinler (History.favorites çıktısı)."""
    if not favs:
        return CSS + '<div class="kb-wrap">Henüz favori kombin yok. Önerilerde ⭐ butonunu kullanın.</div>'
    rows = []
    for f in favs:
        note = html.escape(f["note"]) if f.get("note") else f"Favori #{f['outfit_id']}"
        worn = (f"{f['times_worn']} kez giyildi · en son {_date_tr(f['last_worn'])}" if f["times_worn"]
                else "henüz giyilmedi")
        warn = "" if f["complete"] else '<div class="kb-warn">⚠️ Parçalardan biri gardıropta yok; bu kombin önerilmez.</div>'
        rows.append(f'<div class="kb-outfit"><div class="kb-head"><span><span class="kb-badge">★ {note}</span></span>'
                    f'<span class="kb-score">kombin #{f["outfit_id"]} · {worn}</span></div>'
                    f'<div class="kb-row">{_pieces(wardrobe, f["items"])}</div>{warn}</div>')
    return CSS + f'<div class="kb-wrap">{"".join(rows)}</div>'


def render_learned(s: dict) -> str:
    """Aşama 5 — 'Öğrendiklerim': PreferenceLearner.summary() çıktısı."""
    if not s["n"]:
        return CSS + ('<div class="kb-wrap"><div class="kb-outfit">Henüz geri bildirim yok. Önerilerdeki '
                      '<b>👍 Beğendim / 👎 Beğenmedim</b> düğmeleriyle başlayın; her geri bildirimle öneriler '
                      'size biraz daha uyar.</div></div>')
    stats = (f'<div class="kb-stats">'
             f'<div class="kb-stat"><b>{s["n"]}</b>geri bildirim</div>'
             f'<div class="kb-stat"><b>👍 {s["likes"]} · 👎 {s["dislikes"]}</b>beğeni / beğenmeme</div>'
             f'<div class="kb-stat"><b>%{s["preference_weight"] * 100:.0f}</b>kişisel tercihin puandaki payı</div>'
             f'<div class="kb-stat"><b>{s["disliked_outfits"]}</b>önerilmeyecek kombin</div></div>')

    def tags(pairs, cls):
        return "".join(f'<span class="kb-tag {cls}">{html.escape(name)}</span>' for name, _ in pairs)

    liked = (f'<div class="kb-sub">Sevdikleriniz</div><div class="kb-tags">{tags(s["liked"], "kb-pos")}</div>'
             if s["liked"] else "")
    disliked = (f'<div class="kb-sub">Daha az sevdikleriniz</div>'
                f'<div class="kb-tags">{tags(s["disliked"], "kb-neg")}</div>' if s["disliked"] else "")
    calib = []
    t = s["temp_offset"]
    if t:
        calib.append(f"🌡️ Kombinler {abs(t):.0f}°C daha {'kalın' if t > 0 else 'ince'} hazırlanıyor "
                     f"({'üşüdüğünüzü' if t > 0 else 'terlediğinizi'} söylediğiniz için).")
    for style, b in s["formality"].items():
        calib.append(f"🎯 {STYLES[style][0]} kombinler biraz daha {'gündelik' if b < 0 else 'resmî'} seçiliyor.")
    calib_html = "".join(f"<li>{html.escape(c)}</li>" for c in calib)
    mode = f"Yöntem: {s['mode']}."
    if s["batch_in"]:
        mode += f" {s['batch_in']} geri bildirim sonra lojistik regresyon modeli de devreye girecek."
    return CSS + (f'<div class="kb-wrap"><div class="kb-outfit">{stats}{liked}{disliked}'
                  f'<ul class="kb-reasons">{calib_html}<li>🧠 {html.escape(mode)}</li></ul></div></div>')


def render_feedback_log(entries, wardrobe) -> str:
    """Verilen geri bildirimler (PreferenceLearner.log çıktısı)."""
    from .feedback import REASONS
    if not entries:
        return ""
    rows = []
    for e in entries:
        reasons = ", ".join(REASONS[r].tr for r in e["reasons"] if r in REASONS)
        if e["targets"]:
            reasons += " — " + ", ".join(it.name for it in e["targets"])
        meta = " · ".join(x for x in (STYLES[e["style"]][0] if e["style"] in STYLES else None, reasons,
                                      f'"{e["comment"]}"' if e["comment"] else None) if x)
        rows.append(f'<div class="kb-outfit"><div class="kb-head"><span class="kb-badge">'
                    f'{"👍" if e["rating"] > 0 else "👎"} {_date_tr(e["date"])}</span>'
                    f'<span class="kb-score">{html.escape(meta)} · #{e["id"]}</span></div>'
                    f'<div class="kb-row">{_pieces(wardrobe, e["items"], "kb-piece kb-acc", False)}</div></div>')
    return CSS + f'<div class="kb-wrap">{"".join(rows)}</div>'


def render_stats(summary: dict, forgotten: list, wardrobe, forgotten_days: int = 30) -> str:
    """Geçmiş özeti: sayılar, en çok giyilenler, uzun süredir giyilmeyenler."""
    s = summary
    stats = (f'<div class="kb-stats">'
             f'<div class="kb-stat"><b>{s["wears"]}</b>kez giyildi (son {s["days"]} gün)</div>'
             f'<div class="kb-stat"><b>{s["unique_outfits"]}</b>farklı kombin</div>'
             f'<div class="kb-stat"><b>%{s["repeat_rate"] * 100:.0f}</b>tekrar oranı</div>'
             f'<div class="kb-stat"><b>{s["favorites"]}</b>favori</div></div>')
    most = "".join(f'<div class="kb-piece kb-acc">{_img_tag(wardrobe, it)}<div>{n}×</div></div>'
                   for it, n in s["most_worn"])
    most_html = f'<div class="kb-sub">En çok giyilen parçalar</div><div class="kb-row">{most}</div>' if most else ""
    top = s.get("top_outfit")
    top_html = (f'<div class="kb-sub">En çok tekrarlanan kombin ({top["times"]} kez)</div>'
                f'<div class="kb-row">{_pieces(wardrobe, top["items"], "kb-piece kb-acc", False)}</div>') if top else ""
    forg = "".join(f'<div class="kb-piece kb-acc">{_img_tag(wardrobe, d["item"])}'
                   f'<div>{"hiç" if d["last_worn"] is None else str(d["idle_days"]) + " gün"}</div></div>'
                   for d in forgotten[:12])
    forg_html = (f'<div class="kb-sub">{forgotten_days}+ gündür giyilmeyenler — öneriler bunları öne çıkarır</div>'
                 f'<div class="kb-row">{forg}</div>') if forg else ""
    return CSS + f'<div class="kb-wrap"><div class="kb-outfit">{stats}{most_html}{top_html}{forg_html}</div></div>'
