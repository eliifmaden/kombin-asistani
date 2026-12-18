"""Gradio arayüzü (Aşama 7): tüm ekranlar tek bir sekmeli uygulamada.

    from kombin.app import KombinApp
    from kombin.gradio_ui import launch
    app = KombinApp.create()
    launch(app)                         # Colab'da hücrenin altında açılır
    launch(app, share=True, password=…) # telefondan açmak için geçici herkese açık adres (şifreli)

Bu modül yalnızca görünümdür: her düğme app.py'deki KombinApp'in bir metodunu çağırır.
Sekmeler: 🌤️ Bugün · 👚 Gardırop · 🗓️ Geçmiş (geçmiş, favoriler, istatistikler, öğrendiklerim) · ⚙️ Ayarlar
"""
from __future__ import annotations

import gradio as gr

from .app import KombinApp, TodayForm, date_choices
from .colors import COLOR_NAMES
from .taxonomy import PATTERNS, SLOT_TR, STYLES, category_choices

TITLE = "👗 Kombin Asistanı"
RATING_CHOICES = [("👍 Beğendim", 1), ("👎 Beğenmedim", -1)]
SOURCE_CHOICES = [("Kullanma", "none"), ("Google Takvim (OAuth)", "google"), ("iCal gizli adresi", "ical")]
PATTERN_CHOICES = [(v[0], k) for k, v in PATTERNS.items()]
STYLE_CHOICES = [(v[0], k) for k, v in STYLES.items()]
SLOT_CHOICES = [("Tümü", "")] + [(v, k) for k, v in SLOT_TR.items()]


def _dd(choices, value=None, **kw):
    """Seçenekleri güncellenmiş açılır liste; değer listede yoksa boş bırakılır."""
    values = [v for _, v in choices]
    return gr.Dropdown(choices=choices, value=value if value in values else None, **kw)


def _first(choices):
    return choices[0][1] if choices else None


def _feedback_block(app: KombinApp, label: str):
    """👍/👎 + neden + parça + not. Dönüş: (bileşenler, gönderme fonksiyonuna bağlanacak girdiler)."""
    with gr.Group():
        gr.Markdown(f"**{label}** — neden seçmek isteğe bağlı ama seçerseniz daha doğru öğrenirim.")
        rating = gr.Radio(RATING_CHOICES, label="Değerlendirme", value=None)
        reasons = gr.CheckboxGroup([], label="Neden?")
        pieces = gr.CheckboxGroup([], label="Hangi parça? (yalnızca '👕 Bir parçayı sevmedim' için)", visible=False)
        comment = gr.Textbox(label="Not (isteğe bağlı)", placeholder="ör. yakası batıyor")
        send = gr.Button("Gönder", variant="primary")
        msg = gr.Markdown()

    def on_rating(r):
        return gr.CheckboxGroup(choices=app.reason_choices(r) if r in (1, -1) else [], value=[])

    def on_reasons(rs):
        return gr.CheckboxGroup(visible="parca" in (rs or []))

    rating.change(on_rating, rating, reasons)
    reasons.change(on_reasons, reasons, pieces)
    return rating, reasons, pieces, comment, send, msg


def build_ui(app: KombinApp) -> gr.Blocks:
    with gr.Blocks(title="Kombin Asistanı") as demo:
        gr.Markdown(f"# {TITLE}\nYapay zekâ destekli kişisel gardırop ve kombin önerisi.")
        status = gr.Markdown()

        # ================================================================ BUGÜN
        with gr.Tab("🌤️ Bugün"):
            dates = date_choices()
            with gr.Row():
                t_date = gr.Dropdown(dates, value=dates[0][1], label="Tarih")
                t_start = gr.Slider(0, 23, value=8, step=1, label="Dışarı çıkış saati")
                t_end = gr.Slider(0, 23, value=20, step=1, label="Eve dönüş saati")
            t_auto = gr.Checkbox(True, label="Hava durumunu otomatik al (kayıtlı konum)")
            with gr.Row(visible=False) as manual_row:
                t_temp = gr.Slider(-15, 42, value=15, step=1, label="Hissedilen °C")
                t_unknown = gr.Checkbox(False, label="Sıcaklığı bilmiyorum (mevsim ortalaması)")
                t_rain = gr.Checkbox(False, label="Yağmur ☔")
                t_snow = gr.Checkbox(False, label="Kar ❄️")
                t_wind = gr.Slider(0, 80, value=10, step=5, label="Rüzgâr km/sa")
            t_auto.change(lambda a: gr.Row(visible=not a), t_auto, manual_row)

            gr.Markdown("### Bugün nasıl giyinmek istiyorsunuz?")
            t_intents = gr.CheckboxGroup(app.intent_choices(), label="Amaç (birden fazla seçilebilir)")
            with gr.Row():
                t_itext = gr.Textbox(label="Ya da yazın", scale=4,
                                     placeholder="ör. Ofiste toplantım var ama rahat olsun, üşümek istemiyorum")
                t_parse = gr.Button("🧠 Anla", scale=1)
            t_imsg = gr.Markdown()

            gr.Markdown("### Bugün neler var?")
            t_cal = gr.Checkbox(False, label="🗓️ Takvimimdeki etkinlikleri kullan (Ayarlar sekmesinde bağlanır)")
            t_events = gr.Textbox(label="Etkinlikler", lines=2,
                                  placeholder="Takvim bağlamadan da yazabilirsiniz: 09:30 toplantı, 19:30-23:00 düğün, 18:00 spor")
            with gr.Accordion("Stil seçimi (amaç ya da takvimden stil gelmiyorsa)", open=False):
                t_styles = gr.CheckboxGroup(STYLE_CHOICES, value=list(STYLES), label="Stiller")
                t_n = gr.Slider(1, 3, value=1, step=1, label="Stil başına kombin")
            with gr.Row():
                t_go = gr.Button("✨ Kombin öner", variant="primary")
                t_fav = gr.Button("⭐ Favorilerimden öner")
            t_out = gr.HTML()

            gr.Markdown("### Seçtiğiniz kombin")
            t_pick = gr.Dropdown([], label="Kombin", value=None)
            with gr.Row():
                t_worn = gr.Button("✅ Bunu giydim")
                t_addfav = gr.Button("⭐ Favorilere ekle")
            t_pmsg = gr.Markdown()
            fb = _feedback_block(app, "Bu kombin nasıl?")

        # ================================================================ GARDIROP
        with gr.Tab("👚 Gardırop") as tab_wardrobe:
            with gr.Accordion("📸 Kıyafet ekle", open=True):
                gr.Markdown("Her fotoğrafta **tek parça** olsun; düz bir zemine serin ya da asın, gün ışığında çekin. "
                            "Birden fazla fotoğraf seçebilirsiniz; her biri için tahminleri kontrol edip kaydedin.")
                w_files = gr.File(file_count="multiple", file_types=["image", ".heic", ".heif"], label="Fotoğraflar")
                w_analyze = gr.Button("🔍 Analiz et", variant="primary")
                w_amsg = gr.Markdown()
                w_draft = gr.Dropdown([], label="Fotoğraf", value=None)
                with gr.Row():
                    w_img = gr.Image(type="pil", interactive=False, label="Önizleme", height=320)
                    with gr.Column():
                        w_info = gr.HTML()
                        w_name = gr.Textbox(label="Ad", placeholder="boş bırakılırsa otomatik")
                        w_cat = gr.Dropdown(category_choices(), label="Tür")
                        w_color = gr.Dropdown(COLOR_NAMES, label="Ana renk")
                        w_pattern = gr.Dropdown(PATTERN_CHOICES, label="Desen")
                        w_styles = gr.CheckboxGroup(STYLE_CHOICES, label="Stil")
                        w_warm = gr.Slider(0, 5, step=1, value=2, label="Kalınlık (0 çok ince … 5 çok kalın)")
                        w_form = gr.Slider(0, 5, step=1, value=2, label="Resmiyet (0 spor … 5 çok resmî)")
                        w_save = gr.Button("💾 Gardıroba kaydet", variant="primary")
                        w_smsg = gr.Markdown()

            with gr.Accordion("✏️ Düzenle / sil", open=False):
                e_pick = gr.Dropdown([], label="Parça")
                with gr.Row():
                    e_name = gr.Textbox(label="Ad")
                    e_cat = gr.Dropdown(category_choices(), label="Tür")
                    e_color = gr.Dropdown(COLOR_NAMES, label="Ana renk")
                with gr.Row():
                    e_pattern = gr.Dropdown(PATTERN_CHOICES, label="Desen")
                    e_styles = gr.CheckboxGroup(STYLE_CHOICES, label="Stil")
                with gr.Row():
                    e_warm = gr.Slider(0, 5, step=1, value=2, label="Kalınlık")
                    e_form = gr.Slider(0, 5, step=1, value=2, label="Resmiyet")
                with gr.Row():
                    e_save = gr.Button("Güncelle", variant="primary")
                    e_del = gr.Button("Gardıroptan kaldır")
                with gr.Row():
                    e_confirm = gr.Checkbox(False, label="Kalıcı silmeyi onaylıyorum (fotoğraf da silinir, geri alınamaz)")
                    e_hard = gr.Button("Kalıcı sil", variant="stop")
                e_msg = gr.Markdown()

            with gr.Row():
                w_slot = gr.Dropdown(SLOT_CHOICES, value="", label="Göster")
                w_refresh = gr.Button("🔄 Yenile")
            w_gallery = gr.HTML()

        # ================================================================ GEÇMİŞ
        with gr.Tab("🗓️ Geçmiş") as tab_hist:
            with gr.Tab("Giyim geçmişi"):
                h_days = gr.Slider(7, 365, value=30, step=1, label="Son (gün)")
                h_pick = gr.Dropdown([], label="Kayıt")
                with gr.Row():
                    h_del = gr.Button("🗑️ Kaydı sil")
                h_msg = gr.Markdown()
                with gr.Accordion("💬 Seçili kayda geri bildirim ver", open=False):
                    hfb = _feedback_block(app, "Giydiğiniz kombin nasıldı?")
                with gr.Accordion("Öneri dışında giydiğim kombin", open=False):
                    m_items = gr.Dropdown([], multiselect=True, label="Parçalar")
                    m_date = gr.Dropdown(date_choices_past(), value=date_choices_past()[0][1], label="Tarih")
                    m_save = gr.Button("✅ Giydim olarak kaydet")
                h_out = gr.HTML()
            with gr.Tab("⭐ Favoriler") as tab_fav:
                f_pick = gr.Dropdown([], label="Favori")
                with gr.Row():
                    f_note = gr.Textbox(label="Not", placeholder="ör. Cuma ofis kombini")
                    f_save = gr.Button("📝 Notu kaydet")
                    f_del = gr.Button("Favorilerden çıkar")
                f_msg = gr.Markdown()
                f_out = gr.HTML()
            with gr.Tab("📊 İstatistikler") as tab_stats:
                s_days = gr.Slider(7, 365, value=30, step=1, label="Son (gün)")
                s_out = gr.HTML()
            with gr.Tab("🧠 Öğrendiklerim") as tab_learned:
                l_pick = gr.Dropdown([], label="Geri bildirim")
                l_del = gr.Button("🗑️ Sil (etkisi geri alınır)")
                with gr.Row():
                    l_confirm = gr.Checkbox(False, label="Eminim: tüm geri bildirimleri ve öğrenilenleri sil")
                    l_reset = gr.Button("♻️ Sıfırla", variant="stop")
                l_msg = gr.Markdown()
                l_out = gr.HTML()

        # ================================================================ AYARLAR
        with gr.Tab("⚙️ Ayarlar") as tab_settings:
            with gr.Accordion("📍 Konum", open=True):
                gr.Markdown("Open-Meteo'ya yalnızca şehir adı ve koordinat gönderilir; kişisel bilgi gönderilmez.")
                with gr.Row():
                    c_city = gr.Textbox(label="Şehir", placeholder="ör. İstanbul, Kadıköy")
                    c_search = gr.Button("🔎 Ara")
                c_results = gr.Dropdown([], label="Sonuç")
                c_save = gr.Button("💾 Konumu kaydet", variant="primary")
                c_msg = gr.Markdown()
            with gr.Accordion("🔁 Tekrar önleme", open=False):
                p = app.repeat_prefs()
                r_days = gr.Slider(0, 60, value=p.outfit_days, step=1, label="Aynı kombin için bekleme (gün)")
                r_strict = gr.Checkbox(p.strict, label="Katı mod: bekleme süresinde hiç önerme")
                r_level = gr.Dropdown(app.repeat_level_choices(), value=p.item_level, label="Parça hassasiyeti")
                r_fav = gr.Slider(0, 60, value=p.favorite_days, step=1, label="Favoriler için bekleme (gün)")
                r_save = gr.Button("💾 Ayarları kaydet")
                r_msg = gr.Markdown(f"Şu anki ayar: {p.describe_tr()}")
            with gr.Accordion("🗓️ Takvim", open=False):
                gr.Markdown("Takvim bağlamak şart değil; 'Bugün' sekmesinde etkinlikleri elle de yazabilirsiniz. "
                            "Bağlantı **yalnızca okur**; etkinlik başlıkları kaydedilmez. Kimlik bilgileri "
                            "(GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET ya da KOMBIN_ICAL_URL) Colab 🔑 Secrets'ta durur.")
                g_status = gr.HTML()
                with gr.Row():
                    g_source = gr.Radio(SOURCE_CHOICES, value="none", label="Kaynak")
                    g_save = gr.Button("💾 Kaydet")
                gr.Markdown("**Google Takvim (OAuth)** — izin verdikten sonra tarayıcı `http://localhost/?...` adresine "
                            "gider ve \"Bu siteye ulaşılamıyor\" der; bu normal. Adres çubuğundaki adresin tamamını "
                            "aşağıya yapıştırın.")
                g_link_btn = gr.Button("🔗 Bağlantı adresini oluştur")
                g_link = gr.HTML()
                with gr.Row():
                    g_resp = gr.Textbox(label="Yönlendirilen adres", type="password", scale=4,
                                        placeholder="http://localhost/?state=…&code=…")
                    g_finish = gr.Button("✅ Bağlan", scale=1)
                with gr.Row():
                    g_confirm = gr.Checkbox(False, label="Eminim: Google Takvim bağlantısını kaldır")
                    g_disc = gr.Button("🔌 Bağlantıyı kaldır", variant="stop")
                g_test = gr.Button("📅 Bugünü oku")
                g_msg = gr.Markdown()
                g_out = gr.HTML()

        # ================================================================ olaylar: bugün
        today_inputs = [t_date, t_start, t_end, t_auto, t_temp, t_unknown, t_rain, t_snow, t_wind,
                        t_intents, t_cal, t_events, t_styles, t_n]

        def form(date, start, end, auto, temp, unknown, rain, snow, wind, intents, use_cal, events, styles, n):
            return TodayForm(date=date, start_hour=int(start), end_hour=int(end), auto_weather=bool(auto),
                             temperature=temp, unknown_temp=bool(unknown), rain=bool(rain), snow=bool(snow),
                             wind_kmh=wind, intents=list(intents or []), use_calendar=bool(use_cal),
                             events_text=events or "", styles=list(styles or []), n_per_style=int(n))

        def after_reco(html_out):
            choices = app.outfit_choices()
            return (html_out, _dd(choices, _first(choices), label="Kombin"), "",
                    gr.Radio(value=None), gr.CheckboxGroup(choices=[], value=[]),
                    gr.CheckboxGroup(choices=app.piece_choices(_first(choices)), value=[], visible=False), "", "",
                    app.status_line())

        reco_outputs = [t_out, t_pick, t_pmsg, fb[0], fb[1], fb[2], fb[3], fb[5], status]
        t_go.click(lambda *a: after_reco(app.recommend(form(*a))), today_inputs, reco_outputs)
        t_fav.click(lambda *a: after_reco(app.recommend_favorites(form(*a))), today_inputs, reco_outputs)

        def on_parse(text):
            found, msg = app.parse_intents(text)
            return gr.CheckboxGroup(value=found), msg
        t_parse.click(on_parse, t_itext, [t_intents, t_imsg])
        t_date.change(lambda d: gr.CheckboxGroup(value=app.saved_intents(d)), t_date, t_intents)

        def on_pick(i):
            return (gr.CheckboxGroup(choices=app.piece_choices(i), value=[]), gr.Radio(value=None),
                    gr.CheckboxGroup(choices=[], value=[]), "")
        t_pick.change(on_pick, t_pick, [fb[2], fb[0], fb[1], fb[5]])
        t_worn.click(lambda i: (app.mark_worn(i), app.status_line()), t_pick, [t_pmsg, status])
        t_addfav.click(app.add_favorite, t_pick, t_pmsg)

        def send_shown(rating, reasons, pieces, comment, index):
            msg = app.send_feedback(rating, reasons, pieces, comment, index=index)
            done = msg.startswith("✅")
            return msg, ("" if done else comment), app.status_line()
        fb[4].click(send_shown, [fb[0], fb[1], fb[2], fb[3], t_pick], [fb[5], fb[3], status])

        # ================================================================ olaylar: gardırop
        draft_fields = [w_img, w_info, w_name, w_cat, w_color, w_pattern, w_styles, w_warm, w_form, w_smsg]

        def show_draft(i):
            v = app.draft_view(i)
            if v is None:
                return [None, "", "", None, None, None, [], 2, 2, ""]
            return [v["image"], v["info"], "", v["category"], v["color"], v["pattern"], v["styles"],
                    v["warmth"], v["formality"], ""]

        def on_analyze(files):
            msg = app.analyze_uploads(files)
            choices = app.draft_choices()
            first = _first(choices)
            return [msg, _dd(choices, first, label="Fotoğraf")] + show_draft(first)
        w_analyze.click(on_analyze, w_files, [w_amsg, w_draft] + draft_fields)
        w_draft.change(show_draft, w_draft, draft_fields)
        w_cat.change(lambda c, i: app.defaults_for(c, i), [w_cat, w_draft], [w_warm, w_form])

        def on_save_draft(i, name, cat, color, pattern, styles, warm, formality, slot):
            msg = app.save_draft(i, name, cat, color, pattern, styles, warm, formality)
            choices = app.draft_choices()
            nxt = next((v for _, v in choices if v is not None and not app.drafts[v]["saved"]), i)
            fields = show_draft(nxt)
            fields[-1] = msg
            return [_dd(choices, nxt, label="Fotoğraf")] + fields + [
                app.wardrobe_html(slot), _dd(app.item_choices(), label="Parça"), app.status_line()]
        w_save.click(on_save_draft, [w_draft, w_name, w_cat, w_color, w_pattern, w_styles, w_warm, w_form, w_slot],
                     [w_draft] + draft_fields + [w_gallery, e_pick, status])

        w_refresh.click(app.wardrobe_html, w_slot, w_gallery)
        tab_wardrobe.select(app.wardrobe_html, w_slot, w_gallery)   # galeri sekme açılınca (açılış hızlı kalsın)
        w_slot.change(app.wardrobe_html, w_slot, w_gallery)

        def load_item(item_id):
            f = app.item_fields(item_id)
            if f is None:
                return ["", None, None, None, [], 2, 2]
            return [f["name"], f["category"], f["color"], f["pattern"], f["styles"], f["warmth"], f["formality"]]
        edit_fields = [e_name, e_cat, e_color, e_pattern, e_styles, e_warm, e_form]
        e_pick.change(load_item, e_pick, edit_fields)

        def after_edit(msg, slot, keep=None):
            choices = app.item_choices()
            value = keep if keep in [v for _, v in choices] else _first(choices)
            return [msg, _dd(choices, value, label="Parça"), app.wardrobe_html(slot), app.status_line()]
        edit_outputs = [e_msg, e_pick, w_gallery, status]
        e_save.click(lambda i, *a: after_edit(app.update_item(i, *a[:-1]), a[-1], i),
                     [e_pick] + edit_fields + [w_slot], edit_outputs)
        e_del.click(lambda i, slot: after_edit(app.delete_item(i), slot), [e_pick, w_slot], edit_outputs)

        def on_hard(i, confirm, slot):
            out = after_edit(app.delete_item(i, hard=True, confirm=confirm), slot)
            return out + [False]
        e_hard.click(on_hard, [e_pick, e_confirm, w_slot], edit_outputs + [e_confirm])

        # ================================================================ olaylar: geçmiş
        def refresh_history(days):
            html_out = app.history_html(days)
            choices = app.history_choices()
            return (html_out, _dd(choices, _first(choices), label="Kayıt"),
                    gr.Dropdown(choices=app.wearable_choices(), value=[]))
        tab_hist.select(refresh_history, h_days, [h_out, h_pick, m_items])
        h_days.release(refresh_history, h_days, [h_out, h_pick, m_items])

        def on_h_del(wear_id, days):
            msg = app.delete_wear(wear_id)
            return (msg,) + refresh_history(days)
        h_del.click(on_h_del, [h_pick, h_days], [h_msg, h_out, h_pick, m_items])

        def on_m_save(items, date, days):
            msg = app.wear_manual(items, date)
            return (msg,) + refresh_history(days)
        m_save.click(on_m_save, [m_items, m_date, h_days], [h_msg, h_out, h_pick, m_items])

        h_pick.change(lambda w: (gr.CheckboxGroup(choices=app.piece_choices(wear_id=w), value=[]),
                                 gr.Radio(value=None), gr.CheckboxGroup(choices=[], value=[]), ""),
                      h_pick, [hfb[2], hfb[0], hfb[1], hfb[5]])

        def send_wear(rating, reasons, pieces, comment, wear_id):
            msg = app.send_feedback(rating, reasons, pieces, comment, wear_id=wear_id)
            return msg, ("" if msg.startswith("✅") else comment)
        hfb[4].click(send_wear, [hfb[0], hfb[1], hfb[2], hfb[3], h_pick], [hfb[5], hfb[3]])

        def refresh_favs(msg=""):
            choices = app.favorite_choices()
            return msg, _dd(choices, _first(choices), label="Favori"), app.favorites_html()
        tab_fav.select(lambda: refresh_favs(), None, [f_msg, f_pick, f_out])
        f_save.click(lambda o, n: refresh_favs(app.set_favorite_note(o, n)), [f_pick, f_note], [f_msg, f_pick, f_out])
        f_del.click(lambda o: refresh_favs(app.remove_favorite(o)), f_pick, [f_msg, f_pick, f_out])

        tab_stats.select(app.stats_html, s_days, s_out)
        s_days.release(app.stats_html, s_days, s_out)

        def refresh_learned(msg=""):
            choices = app.feedback_choices()
            return msg, _dd(choices, _first(choices), label="Geri bildirim"), app.learned_html(), app.status_line()
        learned_outputs = [l_msg, l_pick, l_out, status]
        tab_learned.select(lambda: refresh_learned(), None, learned_outputs)
        l_del.click(lambda f: refresh_learned(app.delete_feedback(f)), l_pick, learned_outputs)
        l_reset.click(lambda c: refresh_learned(app.reset_learned(c)) + (False,), l_confirm,
                      learned_outputs + [l_confirm])

        # ================================================================ olaylar: ayarlar
        def on_search(name):
            choices, msg = app.search_city(name)
            return _dd(choices, _first(choices), label="Sonuç"), msg
        c_search.click(on_search, c_city, [c_results, c_msg])
        c_city.submit(on_search, c_city, [c_results, c_msg])
        c_save.click(lambda i: (app.save_location(i), app.status_line()), c_results, [c_msg, status])

        r_save.click(app.save_repeat_prefs, [r_days, r_strict, r_level, r_fav], r_msg)

        def cal_refresh(msg=""):
            html_status, source = app.calendar_status()
            return html_status, gr.Radio(value=source), msg, gr.Checkbox(value=app.calendar_enabled()), app.status_line()
        cal_outputs = [g_status, g_source, g_msg, t_cal, status]
        tab_settings.select(lambda: cal_refresh(), None, cal_outputs)
        g_save.click(lambda s: cal_refresh(app.save_calendar_source(s)), g_source, cal_outputs)
        g_link_btn.click(app.google_link, None, g_link)

        def on_finish(resp):
            return ("", "") + cal_refresh(app.google_finish(resp))       # kodu ekranda bırakma
        g_finish.click(on_finish, g_resp, [g_resp, g_link] + cal_outputs)
        g_disc.click(lambda c: cal_refresh(app.google_disconnect(c)) + (False,), g_confirm, cal_outputs + [g_confirm])
        g_test.click(app.calendar_today_html, None, g_out)

        # ================================================================ açılış
        def on_load():
            choices = app.item_choices()
            first = _first(choices)
            return [app.status_line(), gr.CheckboxGroup(value=app.saved_intents()),
                    gr.Checkbox(value=app.calendar_enabled()),
                    _dd(choices, first, label="Parça")] + load_item(first)
        demo.load(on_load, None, [status, t_intents, t_cal, e_pick] + edit_fields)
    return demo


def date_choices_past(days: int = 14):
    """'Kendi kombinimi giydim' için bugün ve geçmiş günler."""
    import datetime as dt
    from .ui_html import WEEKDAYS_TR
    today = dt.date.today()
    out = []
    for i in range(days + 1):
        d = today - dt.timedelta(days=i)
        prefix = "Bugün" if i == 0 else "Dün" if i == 1 else WEEKDAYS_TR[d.weekday()]
        out.append((f"{prefix} · {d:%d.%m.%Y}", d.isoformat()))
    return out


def launch(app: KombinApp, share: bool = False, password: str | None = None, **kwargs):
    """Uygulamayı başlatır.

    share=False (varsayılan): yalnızca bu Colab oturumunda, hücrenin altında açılır.
    share=True: telefondan da açılabilen geçici herkese açık bir adres (gradio.live, ~1 hafta) üretilir.
    Gardırop fotoğraflarınız ve takvim başlıklarınız görünebileceği için share=True ancak şifreyle çalışır
    (kullanıcı adı: kombin). Şifreyi Colab 🔑 Secrets'ta KOMBIN_APP_PASSWORD olarak saklayın.
    """
    if share and not password:
        raise ValueError("Herkese açık adres için şifre gerekli: Secrets'a KOMBIN_APP_PASSWORD ekleyin.")
    demo = build_ui(app)
    auth = ("kombin", password) if (share and password) else None
    demo.queue(default_concurrency_limit=1)       # tek kullanıcı: işlemler sırayla, veritabanı tutarlı kalır
    demo.launch(share=share, auth=auth, **kwargs)
    return demo                                    # demo.close() ile kapatılır
