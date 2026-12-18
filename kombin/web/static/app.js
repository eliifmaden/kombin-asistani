// Kombin Asistanı — tarayıcı tarafı (Aşama 8). Çerçevesiz; tüm veri /api üzerinden gelir.
// Sunucudan gelen HTML kartları (kombin, gardırop, geçmiş…) sunucuda kaçışlanmış metinle üretilir.

const $ = (id) => document.getElementById(id);
let cfg = null, sb = null, meta = null, built = false;

// ------------------------------------------------------------------ yardımcılar
function toast(text, ms = 3500) {
  const t = $("toast");
  t.innerHTML = text;
  t.hidden = false;
  clearTimeout(toast._h);
  toast._h = setTimeout(() => (t.hidden = true), ms);
}

function setStatus(text) {
  $("status").textContent = text || "";
}

// ------------------------------------------------------------------ yapay zekâ (tarayıcıda)
// Fashion-CLIP'in görüntü kısmı (ONNX, 8 bit, ~96 MB) Transformers.js ile bu cihazda çalışır; ilk kullanımda
// indirilir, sonra tarayıcı önbelleğinden gelir. Sunucuya yalnızca fotoğrafın vektörü (512 sayı) gider;
// tür / desen / stil tahminini sunucu bu vektörle yapar. Model yoksa ya da açılamazsa tür elle seçilir.
const TRANSFORMERS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3";
let clipP = null;

function loadClip(onMsg = () => {}) {
  if (!cfg?.model) return Promise.resolve(null);
  if (!clipP) {
    clipP = (async () => {
      const T = await import(TRANSFORMERS);
      if (cfg.model.local) Object.assign(T.env, { allowRemoteModels: false, allowLocalModels: true, localModelPath: "/models/" });
      else Object.assign(T.env, { allowLocalModels: false });
      const progress = (p) => {
        if (p.status === "progress" && String(p.file).endsWith(".onnx"))
          onMsg(`🧠 Yapay zekâ modeli indiriliyor (yalnızca ilk sefer): %${Math.round(p.progress)}`);
      };
      const opts = { progress_callback: progress };
      const [processor, model] = await Promise.all([
        T.AutoProcessor.from_pretrained(cfg.model.id, opts),
        T.CLIPVisionModelWithProjection.from_pretrained(cfg.model.id, { ...opts, dtype: "q8", device: "wasm" }),
      ]);
      return { T, processor, model };
    })();
    clipP.catch(() => (clipP = null));          // bir dahaki sefere yeniden dene
  }
  return clipP;
}

async function embedImage(clip, file) {
  const image = await clip.T.RawImage.fromBlob(file);
  const { image_embeds } = await clip.model(await clip.processor(image));
  return Array.from(image_embeds.data, (x) => Math.round(x * 1e5) / 1e5);
}

async function token() {
  if (!sb) return null;
  const { data } = await sb.auth.getSession();
  return data.session?.access_token || null;
}

async function api(path, { method = "GET", body, form } = {}) {
  const headers = {};
  const t = await token();
  if (t) headers.Authorization = "Bearer " + t;
  let payload;
  if (form) payload = form;
  else if (body !== undefined) { headers["Content-Type"] = "application/json"; payload = JSON.stringify(body); }
  const r = await fetch(path, { method, headers, body: payload });
  if (r.status === 401) { showLogin(); throw new Error("Oturum açmanız gerekiyor."); }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) {
    const d = data.detail;
    throw new Error(typeof d === "string" ? d : d ? "Girilen bilgilerden biri geçersiz." : `Sunucu hatası (${r.status})`);
  }
  if (data.status) setStatus(data.status);
  return data;
}

// Düğmeye basılınca: kilitle, çalıştır, hata olursa göster.
function on(id, fn, ev = "click") {
  const el = $(id);
  el.addEventListener(ev, async (e) => {
    if (ev === "click") e.preventDefault();
    const btn = el.tagName === "BUTTON" ? el : null;
    if (btn) btn.disabled = true;
    try { await fn(e); }
    catch (err) { toast("⚠️ " + escapeHtml(err.message || String(err))); }
    finally { if (btn) btn.disabled = false; }
  });
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function fillSelect(sel, choices, value, placeholder) {
  sel.innerHTML = "";
  if (placeholder) sel.add(new Option(placeholder, ""));
  for (const c of choices) {
    const o = typeof c === "string" ? new Option(c, c) : new Option(c.label, c.value);
    sel.add(o);
  }
  if (value !== undefined && value !== null) sel.value = String(value);
}

function chips(box, choices, checked = [], { type = "checkbox", name } = {}) {
  box.innerHTML = "";
  const set = new Set((checked || []).map(String));
  name = name || box.id + "-c";
  for (const c of choices) {
    const lab = document.createElement("label");
    const inp = document.createElement("input");
    inp.type = type; inp.name = name; inp.value = c.value; inp.checked = set.has(String(c.value));
    if (c.help) lab.title = c.help;
    lab.append(inp, document.createTextNode(c.label));
    box.append(lab);
  }
}
const picked = (box) => [...box.querySelectorAll("input:checked")].map((i) => i.value);
const setPicked = (box, values) => {
  const s = new Set((values || []).map(String));
  box.querySelectorAll("input").forEach((i) => (i.checked = s.has(i.value)));
};
const num = (v) => (v === "" || v === null || v === undefined ? null : Number(v));

// ------------------------------------------------------------------ kıyafet formu (ekle + düzenle)
function itemForm(box, { onCategory } = {}) {
  box.innerHTML = `
    <label>Ad <input data-f="name" maxlength="80" placeholder="boş bırakılırsa otomatik"></label>
    <div class="row">
      <label class="grow">Tür <select data-f="category"></select></label>
      <label class="grow">Ana renk <select data-f="color"></select></label>
      <label class="grow">Desen <select data-f="pattern"></select></label>
    </div>
    <div data-f="styles" class="chips"></div>
    <div class="row">
      <label class="grow">Kalınlık (0 çok ince … 5 çok kalın) <select data-f="warmth"></select></label>
      <label class="grow">Resmiyet (0 spor … 5 çok resmî) <select data-f="formality"></select></label>
    </div>`;
  const f = (k) => box.querySelector(`[data-f="${k}"]`);
  const levels = [0, 1, 2, 3, 4, 5].map((v) => ({ label: String(v), value: v }));
  fillSelect(f("category"), meta.categories);
  fillSelect(f("color"), meta.colors);
  fillSelect(f("pattern"), meta.patterns);
  fillSelect(f("warmth"), levels, 2);
  fillSelect(f("formality"), levels, 2);
  chips(f("styles"), meta.styles, [], { name: box.id + "-styles" });
  if (onCategory) f("category").addEventListener("change", () => onCategory(f("category").value));
  return {
    get: () => ({ name: f("name").value.trim(), category: f("category").value, color: f("color").value,
      pattern: f("pattern").value, styles: picked(f("styles")), warmth: Number(f("warmth").value),
      formality: Number(f("formality").value) }),
    set: (v) => {
      f("name").value = v.name || "";
      f("category").value = v.category; f("color").value = v.color; f("pattern").value = v.pattern;
      setPicked(f("styles"), v.styles); f("warmth").value = v.warmth; f("formality").value = v.formality;
    },
    setLevels: (w, fo) => { f("warmth").value = w; f("formality").value = fo; },
  };
}

// ------------------------------------------------------------------ 👍/👎 paneli
function feedbackBlock(box, target) {
  box.innerHTML = `
    <p class="muted small">Neden seçmek isteğe bağlı ama seçerseniz daha doğru öğrenirim.</p>
    <div class="chips" data-f="rating"></div>
    <div class="chips" data-f="reasons"></div>
    <div data-f="piecebox" hidden><p class="small muted">Hangi parça?</p><div class="chips" data-f="pieces"></div></div>
    <input data-f="comment" maxlength="500" placeholder="Not (isteğe bağlı), ör. yakası batıyor">
    <button class="primary" data-f="send">Gönder</button>
    <div class="msg" data-f="msg"></div>`;
  const f = (k) => box.querySelector(`[data-f="${k}"]`);
  chips(f("rating"), [{ label: "👍 Beğendim", value: 1 }, { label: "👎 Beğenmedim", value: -1 }], [],
    { type: "radio", name: box.id + "-rating" });
  const rating = () => num(picked(f("rating"))[0]);
  f("rating").addEventListener("change", () => {
    chips(f("reasons"), meta.reasons[String(rating())] || [], [], { name: box.id + "-reasons" });
    f("piecebox").hidden = true;
  });
  f("reasons").addEventListener("change", async () => {
    const show = picked(f("reasons")).includes("parca");
    f("piecebox").hidden = !show;
    if (show) {
      const t = target();
      const q = t.wear_id != null ? `wear_id=${t.wear_id}` : `index=${t.index}`;
      const d = await api(`/api/feedback/pieces?${q}`);
      chips(f("pieces"), d.pieces, [], { name: box.id + "-pieces" });
    }
  });
  f("send").addEventListener("click", async (e) => {
    e.preventDefault();
    f("send").disabled = true;
    try {
      const d = await api("/api/feedback", { method: "POST", body: { rating: rating(), reasons: picked(f("reasons")),
        items: picked(f("pieces")).map(Number), comment: f("comment").value, ...target() } });
      f("msg").innerHTML = d.message;
      if (d.message.startsWith("✅")) f("comment").value = "";
    } catch (err) { f("msg").textContent = "⚠️ " + err.message; }
    finally { f("send").disabled = false; }
  });
  return { reset: () => { setPicked(f("rating"), []); f("reasons").innerHTML = ""; f("piecebox").hidden = true; f("msg").innerHTML = ""; } };
}

// ------------------------------------------------------------------ sekmeler
const loaders = {};
function showTab(name) {
  document.querySelectorAll(".tab").forEach((s) => (s.hidden = s.id !== "tab-" + name));
  document.querySelectorAll("#nav button").forEach((b) => b.classList.toggle("on", b.dataset.tab === name));
  window.scrollTo(0, 0);
  loaders[name]?.().catch((err) => toast("⚠️ " + escapeHtml(err.message)));
}

// ------------------------------------------------------------------ BUGÜN
function buildToday() {
  fillSelect($("t-date"), meta.dates, meta.dates[0].value);
  const hours = [...Array(24).keys()].map((h) => ({ label: String(h).padStart(2, "0") + ":00", value: h }));
  fillSelect($("t-start"), hours, 8);
  fillSelect($("t-end"), hours, 20);
  chips($("t-intents"), meta.intents, meta.saved_intents);
  chips($("t-styles"), meta.styles, meta.styles.map((s) => s.value));
  $("t-cal").checked = meta.calendar_enabled;
  $("t-auto").addEventListener("change", () => ($("t-manual").hidden = $("t-auto").checked));

  on("t-date", async () => {
    const d = await api(`/api/today/intents?date=${encodeURIComponent($("t-date").value)}`);
    setPicked($("t-intents"), d.intents);
  }, "change");
  on("t-parse", async () => {
    const d = await api("/api/today/parse", { method: "POST", body: { text: $("t-itext").value } });
    if (d.intents.length) setPicked($("t-intents"), d.intents);
    $("t-imsg").innerHTML = d.message;
  });

  const form = () => ({
    date: $("t-date").value, start_hour: Number($("t-start").value), end_hour: Number($("t-end").value),
    auto_weather: $("t-auto").checked, temperature: num($("t-temp").value), unknown_temp: $("t-unknown").checked,
    rain: $("t-rain").checked, snow: $("t-snow").checked, wind_kmh: num($("t-wind").value) ?? 0,
    intents: picked($("t-intents")), use_calendar: $("t-cal").checked, events_text: $("t-events").value,
    styles: picked($("t-styles")), n_per_style: Number($("t-n").value),
  });
  const fb = feedbackBlock($("fb-today"), () => ({ index: num($("t-pick").value) }));
  const show = (d) => {
    $("t-out").innerHTML = d.html;
    fillSelect($("t-pick"), d.outfits, d.outfits[0]?.value);
    $("t-panel").hidden = !d.outfits.length;
    fb.reset();
    $("t-out").scrollIntoView({ behavior: "smooth", block: "start" });
  };
  on("t-go", async () => show(await api("/api/today/recommend", { method: "POST", body: form() })));
  on("t-fav", async () => show(await api("/api/today/favorites", { method: "POST", body: form() })));
  $("t-pick").addEventListener("change", () => fb.reset());
  on("t-worn", async () => toast((await api("/api/today/worn", { method: "POST", body: { index: num($("t-pick").value) } })).message));
  on("t-addfav", async () => toast((await api("/api/today/favorite", { method: "POST", body: { index: num($("t-pick").value) } })).message));
}

// ------------------------------------------------------------------ GARDIROP
function buildWardrobe() {
  fillSelect($("w-slot"), meta.slots, "");
  let draftForm;
  draftForm = itemForm($("w-form"), {
    onCategory: async (cat) => {
      const d = await api(`/api/defaults?category=${encodeURIComponent(cat)}&draft=${$("w-draft").value}`);
      draftForm.setLevels(d.warmth, d.formality);
    },
  });
  const editForm = itemForm($("e-form"));

  const showDraft = async (i) => {
    if (i === "" || i === null || i === undefined) { $("w-draftbox").hidden = true; return; }
    const v = await api(`/api/uploads/${i}`);
    $("w-img").src = v.image;
    $("w-info").innerHTML = v.info;
    draftForm.set({ name: "", category: v.category, color: v.color, pattern: v.pattern, styles: v.styles,
      warmth: v.warmth, formality: v.formality });
    $("w-save").disabled = !!v.saved;
    $("w-draftbox").hidden = false;
  };
  const amsg = (t) => ($("w-amsg").textContent = t);
  // fotoğraf seçilir seçilmez modeli indirmeye başla (Analiz'e basılana kadar çoğu iner)
  $("w-files").addEventListener("change", () => { if ($("w-files").files.length) loadClip(amsg).catch(() => {}); });

  on("w-analyze", async () => {
    const files = [...$("w-files").files];
    if (!files.length) { toast("Önce fotoğraf seçin."); return; }
    if (files.length > 20) { toast("En fazla 20 fotoğraf seçebilirsiniz."); return; }
    let embeddings = files.map(() => null), note = "";
    if (cfg.model) {
      try {
        amsg("🧠 Yapay zekâ hazırlanıyor…");
        const clip = await loadClip(amsg);
        for (let i = 0; i < files.length; i++) {
          amsg(`🧠 Fotoğraf ${i + 1}/${files.length} inceleniyor…`);
          try { embeddings[i] = await embedImage(clip, files[i]); }
          catch { embeddings[i] = null; }          // ör. bu tarayıcının açamadığı HEIC
        }
        const n = embeddings.filter((e) => !e).length;
        if (n) note = `<br>ℹ️ ${n} fotoğrafı yapay zekâ açamadı; türünü elle seçin.`;
      } catch (err) {
        note = "<br>⚠️ Yapay zekâ modeli yüklenemedi (bağlantı?); türleri elle seçin.";
      }
    }
    const fd = new FormData();
    for (const f of files) fd.append("files", f);
    fd.append("embeddings", JSON.stringify(embeddings));
    amsg("Analiz ediliyor…");
    const d = await api("/api/uploads", { method: "POST", form: fd });
    $("w-amsg").innerHTML = d.message + note;
    fillSelect($("w-draft"), d.drafts, d.drafts[0]?.value);
    $("w-smsg").innerHTML = "";
    await showDraft(d.drafts[0]?.value);
  });
  on("w-draft", async () => { $("w-smsg").innerHTML = ""; await showDraft($("w-draft").value); }, "change");
  on("w-save", async () => {
    const d = await api(`/api/uploads/${$("w-draft").value}/save`, { method: "POST", body: draftForm.get() });
    fillSelect($("w-draft"), d.drafts, d.next ?? $("w-draft").value);
    if (d.next !== null && d.next !== undefined) await showDraft(d.next); else $("w-save").disabled = true;
    $("w-smsg").innerHTML = d.message + (d.next === null ? "<br>Tüm fotoğraflar kaydedildi 🎉" : "");
    await loadGallery();
  });

  const loadGallery = async () => {
    const d = await api(`/api/wardrobe?slot=${encodeURIComponent($("w-slot").value)}`);
    $("w-gallery").innerHTML = d.html;
    $("w-summary").textContent = d.summary;
    const cur = $("e-pick").value;
    fillSelect($("e-pick"), d.items, cur, "Parça seçin");
  };
  loaders.gardirop = loadGallery;
  on("w-slot", loadGallery, "change");

  on("e-pick", async () => {
    if (!$("e-pick").value) return;
    editForm.set(await api(`/api/items/${$("e-pick").value}`));
  }, "change");
  const needItem = () => { if (!$("e-pick").value) throw new Error("Önce bir parça seçin."); return $("e-pick").value; };
  on("e-save", async () => {
    $("e-msg").innerHTML = (await api(`/api/items/${needItem()}`, { method: "PUT", body: editForm.get() })).message;
    await loadGallery();
  });
  on("e-del", async () => {
    $("e-msg").innerHTML = (await api(`/api/items/${needItem()}`, { method: "DELETE" })).message;
    $("e-pick").value = ""; await loadGallery();
  });
  on("e-hard", async () => {
    const id = needItem();
    const d = await api(`/api/items/${id}?hard=true&confirm=${$("e-confirm").checked}`, { method: "DELETE" });
    $("e-msg").innerHTML = d.message; $("e-confirm").checked = false;
    await loadGallery();
  });
}

// ------------------------------------------------------------------ GEÇMİŞ
function buildHistory() {
  let sub = "h";
  const subs = {
    h: async () => {
      const d = await api(`/api/history?days=${$("h-days").value}`);
      $("h-out").innerHTML = d.html;
      fillSelect($("h-pick"), d.entries, d.entries[0]?.value, d.entries.length ? undefined : "Kayıt yok");
      fb.reset();
      if (!$("m-items").childElementCount) {
        chips($("m-items"), (await api("/api/wearables")).items);
        fillSelect($("m-date"), meta.past_dates, meta.past_dates[0].value);
      }
    },
    f: async () => {
      const d = await api("/api/favorites");
      $("f-out").innerHTML = d.html;
      fillSelect($("f-pick"), d.favorites, d.favorites[0]?.value, d.favorites.length ? undefined : "Favori yok");
    },
    s: async () => ($("s-out").innerHTML = (await api(`/api/stats?days=${$("s-days").value}`)).html),
    l: async () => {
      const d = await api("/api/learned");
      $("l-out").innerHTML = d.html;
      fillSelect($("l-pick"), d.feedback, d.feedback[0]?.value, d.feedback.length ? undefined : "Geri bildirim yok");
    },
  };
  const fb = feedbackBlock($("fb-wear"), () => ({ wear_id: num($("h-pick").value) }));
  loaders.gecmis = () => subs[sub]();
  document.querySelectorAll(".seg button").forEach((b) => b.addEventListener("click", () => {
    sub = b.dataset.sub;
    document.querySelectorAll(".seg button").forEach((x) => x.classList.toggle("on", x === b));
    document.querySelectorAll(".sub").forEach((s) => (s.hidden = s.id !== "sub-" + sub));
    subs[sub]().catch((err) => toast("⚠️ " + escapeHtml(err.message)));
  }));
  on("h-days", subs.h, "change");
  on("s-days", subs.s, "change");
  $("h-pick").addEventListener("change", () => fb.reset());
  on("h-del", async () => { $("h-msg").innerHTML = (await api(`/api/history/${$("h-pick").value}`, { method: "DELETE" })).message; await subs.h(); });
  on("m-save", async () => {
    const d = await api("/api/history/manual", { method: "POST", body: { items: picked($("m-items")).map(Number), date: $("m-date").value } });
    $("h-msg").innerHTML = d.message;
    if (d.message.startsWith("✅")) { setPicked($("m-items"), []); await subs.h(); }
  });
  on("f-save", async () => { $("f-msg").innerHTML = (await api(`/api/favorites/${$("f-pick").value}`, { method: "PUT", body: { note: $("f-note").value } })).message; $("f-note").value = ""; await subs.f(); });
  on("f-del", async () => { $("f-msg").innerHTML = (await api(`/api/favorites/${$("f-pick").value}`, { method: "DELETE" })).message; await subs.f(); });
  on("l-del", async () => { $("l-msg").innerHTML = (await api(`/api/learned/${$("l-pick").value}`, { method: "DELETE" })).message; await subs.l(); });
  on("l-reset", async () => {
    $("l-msg").innerHTML = (await api("/api/learned/reset", { method: "POST", body: { confirm: $("l-confirm").checked } })).message;
    $("l-confirm").checked = false; await subs.l();
  });
}

// ------------------------------------------------------------------ AYARLAR
function buildSettings() {
  fillSelect($("r-level"), meta.repeat_levels, meta.repeat.item_level);
  $("r-days").value = meta.repeat.outfit_days; $("r-strict").checked = meta.repeat.strict; $("r-fav").value = meta.repeat.favorite_days;
  $("r-msg").textContent = "Şu anki ayar: " + meta.repeat.text;
  $("c-msg").textContent = "Kayıtlı konum: " + meta.location;
  $("version").textContent = "Sürüm " + cfg.version;

  const search = async () => {
    const d = await api("/api/location/search", { method: "POST", body: { name: $("c-city").value } });
    fillSelect($("c-results"), d.results, d.results[0]?.value);
    $("c-results").hidden = $("c-save").hidden = !d.results.length;
    $("c-msg").innerHTML = d.message;
  };
  on("c-search", search);
  $("c-city").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); $("c-search").click(); } });
  on("c-save", async () => { $("c-msg").innerHTML = (await api("/api/location", { method: "POST", body: { index: num($("c-results").value) } })).message; });
  on("r-save", async () => {
    $("r-msg").innerHTML = (await api("/api/repeat", { method: "PUT", body: { outfit_days: num($("r-days").value) ?? 0,
      strict: $("r-strict").checked, item_level: $("r-level").value, favorite_days: num($("r-fav").value) ?? 0 } })).message;
  });

  const showCal = (d) => {
    $("g-status").innerHTML = d.html;
    $("g-source").value = d.source;
    $("g-google").hidden = !d.google_enabled;
    $("g-connect").hidden = d.google_connected;
    if (d.message) $("g-msg").innerHTML = d.message;
    $("t-cal").checked = d.source !== "none" && (d.source !== "ical" || d.ical_set) && (d.source !== "google" || d.google_connected);
    $("g-source").querySelector('option[value="google"]').disabled = !d.google_enabled;
  };
  loaders.ayarlar = async () => showCal(await api("/api/calendar"));
  on("g-save", async () => showCal(await api("/api/calendar/source", { method: "PUT", body: { source: $("g-source").value } })));
  on("g-ical-save", async () => { showCal(await api("/api/calendar/ical", { method: "PUT", body: { url: $("g-ical").value } })); $("g-ical").value = ""; });
  on("g-ical-del", async () => showCal(await api("/api/calendar/ical", { method: "PUT", body: { url: "" } })));
  on("g-connect", async () => {
    const d = await api("/api/calendar/google/start", { method: "POST" });
    if (d.url) location.href = d.url; else $("g-msg").innerHTML = d.message;
  });
  on("g-disc", async () => { showCal(await api("/api/calendar/google/disconnect", { method: "POST", body: { confirm: $("g-confirm").checked } })); $("g-confirm").checked = false; });
  on("g-test", async () => ($("g-out").innerHTML = (await api("/api/calendar/today")).html));
  on("a-delete", async () => {
    const d = await api("/api/account/delete-data", { method: "POST", body: { confirm: $("a-confirm").checked } });
    $("a-msg").innerHTML = d.message;
    if ($("a-confirm").checked) { $("a-confirm").checked = false; meta = await api("/api/meta"); setStatus(meta.status); }
  });
}

// ------------------------------------------------------------------ giriş / açılış
function showLogin() {
  $("login").hidden = false; $("app").hidden = true; $("nav").hidden = true; $("logout").hidden = true;
  $("status").textContent = "";
}

async function startApp() {
  meta = await api("/api/meta");
  setStatus(meta.status);
  if (!built) {
    buildToday(); buildWardrobe(); buildHistory(); buildSettings();
    document.querySelectorAll("#nav button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
    built = true;
  }
  $("login").hidden = true; $("app").hidden = false; $("nav").hidden = false; $("logout").hidden = !sb;
  const q = new URLSearchParams(location.search);
  if (q.get("takvim")) toast(escapeHtml(q.get("takvim")), 6000);
  if (q.has("sekme") || q.has("takvim")) history.replaceState(null, "", "/");
  showTab(["bugun", "gardirop", "gecmis", "ayarlar"].includes(q.get("sekme")) ? q.get("sekme") : "bugun");
}

function buildLogin() {
  const email = () => $("login-email").value.trim();
  const say = (t) => ($("login-msg").innerHTML = t);
  $("login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("login-btn").disabled = true;
    const { error } = await sb.auth.signInWithPassword({ email: email(), password: $("login-pass").value });
    $("login-btn").disabled = false;
    if (error) say("⚠️ Giriş yapılamadı: e-posta ya da şifre hatalı, ya da e-postanız henüz onaylanmadı.");
  });
  $("signup-btn").addEventListener("click", async () => {
    if (!$("login-form").reportValidity()) return;
    const { data, error } = await sb.auth.signUp({ email: email(), password: $("login-pass").value,
      options: { emailRedirectTo: location.origin } });
    if (error) say("⚠️ " + escapeHtml(error.message));
    else if (!data.session) say("✅ Hesap oluşturuldu. E-postanıza gelen onay bağlantısına tıklayıp buradan giriş yapın.");
  });
  $("reset-btn").addEventListener("click", async () => {
    if (!email()) { say("Önce e-posta adresinizi yazın."); return; }
    await sb.auth.resetPasswordForEmail(email(), { redirectTo: location.origin });
    say("📧 Şifre yenileme bağlantısı gönderildi (bu e-posta kayıtlıysa).");
  });
  $("logout").addEventListener("click", async () => { await sb.auth.signOut(); location.replace("/"); });
}

async function init() {
  cfg = await fetch("/api/config").then((r) => r.json());
  if (cfg.mode === "supabase") {
    const { createClient } = await import("https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2/+esm");
    sb = createClient(cfg.supabase_url, cfg.supabase_anon_key);
    buildLogin();
    sb.auth.onAuthStateChange(async (event, session) => {
      if (event === "PASSWORD_RECOVERY") {
        const pw = prompt("Yeni şifrenizi yazın (en az 8 karakter):");
        if (pw && pw.length >= 8) {
          const { error } = await sb.auth.updateUser({ password: pw });
          toast(error ? "⚠️ Şifre değiştirilemedi." : "✅ Şifreniz değiştirildi.");
        }
      }
      if (event === "SIGNED_IN" && session && $("app").hidden) startApp().catch((err) => toast("⚠️ " + escapeHtml(err.message)));
      if (event === "SIGNED_OUT") showLogin();
    });
    const { data } = await sb.auth.getSession();
    if (!data.session) { showLogin(); return; }
  }
  await startApp();
}

init().catch((err) => toast("⚠️ Site açılamadı: " + escapeHtml(err.message), 10000));
