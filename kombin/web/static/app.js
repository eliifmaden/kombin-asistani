// Kombin Asistanı — tarayıcı tarafı. Çerçevesiz; tüm veri /api üzerinden JSON olarak gelir.
// Akış adım adımdır: her ekranda tek soru, sonuçta tek kombin. Ayrıntılar alt pencerede, isteyene.

const $ = (id) => document.getElementById(id);
const view = $("view");
let cfg = null, sb = null, meta = null, tab = null;

// ================================================================== yardımcılar
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const icon = (name, cls = "") => `<svg class="i ${cls}" aria-hidden="true"><use href="#i-${name}"/></svg>`;
const wait = (ms) => new Promise((r) => setTimeout(r, ms));
const mod = (a, n) => ((a % n) + n) % n;
const cap = (s) => s.charAt(0).toLocaleUpperCase("tr") + s.slice(1);

function toast(text, ok = true, ms = 3200) {          // text: sunucuda kaçışlanmış ya da sabit metin
  const t = $("toast");
  t.innerHTML = icon(ok ? "check" : "warning-circle") + `<span>${text}</span>`;
  if (t.matches(":popover-open")) t.hidePopover();    // açık pencerenin üstünde kalsın
  t.showPopover();
  void t.offsetWidth;
  t.classList.add("show");
  clearTimeout(toast.h);
  toast.h = setTimeout(() => { t.classList.remove("show"); toast.h = setTimeout(() => t.hidePopover(), 400); }, ms);
}
const fail = (err) => toast(esc(err.message || err), false);
const say = (d) => { if (d.message) toast(d.message, d.ok !== false); return d; };

// Düğme: çalışırken kilitle, hata olursa göster
function tap(node, fn) {
  node?.addEventListener("click", async (e) => {
    e.preventDefault();
    if (node.classList.contains("busy")) return;
    node.classList.add("busy");
    try { await fn(e); } catch (err) { fail(err); } finally { node.classList.remove("busy"); }
  });
}
// Geri alınamaz işler: ilk dokunuş sorar, ikincisi yapar
function tapTwice(node, fn) {
  const label = node.innerHTML;
  let timer = null;
  const reset = () => { clearTimeout(timer); timer = null; node.classList.remove("armed"); node.innerHTML = label; };
  tap(node, async () => {
    if (!timer) { node.classList.add("armed"); node.textContent = "Emin misiniz? Tekrar dokunun"; timer = setTimeout(reset, 4500); return; }
    reset();
    await fn();
  });
}

async function token() {
  if (!sb) return null;
  const { data } = await sb.auth.getSession();
  return data.session?.access_token || null;
}
async function request(path, opts = {}) {
  const t = await token();
  const r = await fetch(path, { ...opts, headers: { ...opts.headers, ...(t ? { Authorization: "Bearer " + t } : {}) } });
  if (r.status === 401) { showLogin(); throw new Error("Oturum açmanız gerekiyor."); }
  return r;
}
async function api(path, { method = "GET", body, form } = {}) {
  const r = await request(path, form ? { method, body: form }
    : body === undefined ? { method } : { method, body: JSON.stringify(body), headers: { "Content-Type": "application/json" } });
  const data = await r.json().catch(() => ({}));
  if (!r.ok) {
    const d = data.detail;
    throw new Error(typeof d === "string" ? d : d ? "Girilen bilgilerden biri geçersiz." : "Şu an yanıt alınamıyor, biraz sonra tekrar deneyin.");
  }
  return data;
}

// ================================================================== kıyafet görselleri
// Düz zeminli fotoğrafın zemini bu cihazda silinir; sonuç tarayıcı önbelleğinde kalır (sunucuya iş düşmez).
const IMG_CACHE = "kombin-kesim-5";
const pics = new Map();

function cut(bitmap) {
  const k = Math.min(1, 820 / Math.max(bitmap.width, bitmap.height));
  const w = Math.max(1, Math.round(bitmap.width * k)), h = Math.max(1, Math.round(bitmap.height * k)), n = w * h;
  const cv = Object.assign(document.createElement("canvas"), { width: w, height: h });
  const g = cv.getContext("2d", { willReadFrequently: true });
  g.drawImage(bitmap, 0, 0, w, h);
  const px = g.getImageData(0, 0, w, h), d = px.data;

  const edge = [];
  for (let x = 0; x < w; x += 2) edge.push(x, (h - 1) * w + x);
  for (let y = 0; y < h; y += 2) edge.push(y * w, y * w + w - 1);
  const bg = [0, 1, 2].map((c) => edge.map((i) => d[i * 4 + c]).sort((a, b) => a - b)[edge.length >> 1]);
  const far = (i) => Math.abs(d[i * 4] - bg[0]) + Math.abs(d[i * 4 + 1] - bg[1]) + Math.abs(d[i * 4 + 2] - bg[2]);
  if (edge.filter((i) => far(i) < 36).length < edge.length * 0.8) return { cv, framed: true };   // karışık zemin

  const bright = Math.min(...bg) > 244, near = bright ? 9 : 34, soft = bright ? 70 : 110;
  const out = new Uint8Array(n), stack = new Int32Array(n);
  const flood = (seeds, limit, mark) => {
    let top = 0, size = 0;
    for (const i of seeds) if (!out[i] && far(i) <= limit) { out[i] = mark; stack[top++] = i; }
    while (top) {
      const i = stack[--top], x = i % w;
      size++;
      for (const j of [x ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w])
        if (j >= 0 && j < n && !out[j] && far(j) <= limit) { out[j] = mark; stack[top++] = j; }
    }
    return size;
  };
  let x0, y0, x1, y1, area, sum;
  const measure = () => {
    const cols = new Int32Array(w), rows = new Int32Array(h);
    area = sum = 0;
    for (let i = 0; i < n; i++) if (!out[i]) { cols[i % w]++; rows[(i / w) | 0]++; area++; sum += far(i); }
    const real = (c) => c > Math.max(w, h) * 0.008;        // tek tük lekeler çerçeveyi büyütmesin
    x0 = cols.findIndex(real); x1 = cols.findLastIndex(real); y0 = rows.findIndex(real); y1 = rows.findLastIndex(real);
  };
  flood(edge, near, 1);
  measure();
  // Çok koyu kıyafetin çevresindeki yumuşak gölge: zeminden başlayıp yavaş değiştiği sürece, dar bir şeritte silinir.
  // Açık renkli kumaş da yavaş değiştiği için orada denenmez.
  if (bright && area && sum / area > 450) {
    let ring = [];
    for (let i = 0; i < n; i++) if (out[i] === 1) ring.push(i);
    for (let step = Math.round(Math.max(w, h) * 0.035); step > 0 && ring.length; step--) {
      const next = [];
      for (const i of ring) {
        const x = i % w, here = far(i);
        for (const j of [x ? i - 1 : -1, x < w - 1 ? i + 1 : -1, i - w, i + w])
          if (j >= 0 && j < n && !out[j] && far(j) < 260 && Math.abs(far(j) - here) <= 26) { out[j] = 1; next.push(j); }
      }
      ring = next;
    }
    measure();
  }
  if (area < n * 0.008 || area > n * 0.97 || x0 < 0 || y0 < 0) return { cv, framed: true };
  // kol ile gövde arası gibi kapalı kalan zemin parçaları (açık renkli kıyafette atlanır)
  if (sum / area > 110) for (let i = 0; i < n; i += 3) if (!out[i] && far(i) <= 5) {
    if (flood([i], 5, 2) < n * 0.0012) for (let j = 0; j < n; j++) if (out[j] === 2) out[j] = 3;   // 3: küçük parlama, kalsın
    for (let j = 0; j < n; j++) if (out[j] === 2) out[j] = 1;
  }
  for (let i = 0; i < n; i++) {
    const p = i * 4;
    if (out[i] === 1) { d[p + 3] = 0; continue; }
    const x = i % w;
    if ((x && out[i - 1] === 1) || (x < w - 1 && out[i + 1] === 1) || out[i - w] === 1 || out[i + w] === 1) {
      const a = Math.min(1, Math.max(0.12, far(i) / soft));            // kenar: zemin rengini ayıkla
      for (let c = 0; c < 3; c++) d[p + c] = (d[p + c] - (1 - a) * bg[c]) / a;
      d[p + 3] = a * 255;
    }
  }
  g.putImageData(px, 0, 0);
  const box = Object.assign(document.createElement("canvas"), { width: x1 - x0 + 1, height: y1 - y0 + 1 });
  box.getContext("2d").drawImage(cv, -x0, -y0);
  return { cv: box, framed: false };
}

async function cutBlob(blob) {
  const { cv, framed } = cut(await createImageBitmap(blob));
  const done = await new Promise((r) => (framed ? cv.toBlob(r, "image/jpeg", 0.86) : cv.toBlob(r, "image/webp", 0.9)));
  return { blob: done, framed };
}

let running = 0;
const queue = [];
const slot = () => (running < 4 ? (running++, Promise.resolve()) : new Promise((r) => queue.push(r)));
const release = () => { const next = queue.shift(); if (next) next(); else running--; };

function picture(id, key) {
  const k = `${id}-${key}`;
  if (!pics.has(k)) pics.set(k, (async () => {
    await slot();
    try {
      const store = await globalThis.caches?.open(IMG_CACHE).catch(() => null), url = `/kesim/${k}`;
      const hit = await store?.match(url);
      if (hit) return { url: URL.createObjectURL(await hit.blob()), framed: hit.headers.get("x-framed") === "1" };
      const r = await request(`/api/images/${id}`);
      if (!r.ok) throw new Error("Fotoğraf açılamadı");
      const { blob, framed } = await cutBlob(await r.blob());
      store?.put(url, new Response(blob, { headers: { "x-framed": framed ? "1" : "0" } })).catch(() => {});
      return { url: URL.createObjectURL(blob), framed };
    } finally { release(); }
  })());
  const p = pics.get(k);
  p.catch(() => pics.delete(k));
  return p;
}
const forgetPictures = () => { pics.clear(); return globalThis.caches?.delete(IMG_CACHE).catch(() => {}); };

const pic = (it) => `<span class="pic" ${it.img ? `data-id="${it.id}" data-key="${esc(it.img)}"` : ""} role="img" aria-label="${esc(it.name)}"></span>`;
const seen = new IntersectionObserver((rows) => rows.forEach(({ isIntersecting, target }) => {
  if (!isIntersecting) return;
  seen.unobserve(target);
  picture(target.dataset.id, target.dataset.key).then(({ url, framed }) => {
    const img = new Image();
    img.src = url; img.alt = ""; img.draggable = false;
    target.classList.toggle("framed", framed);
    target.classList.add("ready");
    target.replaceChildren(img);
  }).catch(() => target.classList.add("ready"));
}), { rootMargin: "300px" });
function hydrate(root) {
  root.querySelectorAll(".pic[data-id]:not(.ready)").forEach((p) => seen.observe(p));
  root.querySelectorAll(".rise").forEach((r) => [...r.children].forEach((c, i) => c.style.setProperty("--i", i)));
}

// ================================================================== ekran geçişi, alt pencere
function go(html, dir = "up", cls = "") {
  const next = document.createElement("section");
  next.className = `screen ${cls} enter-${dir}`;
  next.innerHTML = html;
  view.querySelectorAll(".leaving").forEach((x) => x.remove());
  const old = view.firstElementChild;
  if (old) {
    old.classList.remove("enter-next", "enter-back", "enter-up");
    old.classList.add("leaving", `leave-${dir}`);
    old.inert = true;
    setTimeout(() => old.remove(), 430);
  }
  view.append(next);
  next.addEventListener("animationend", (e) => { if (e.target === next) next.classList.remove(`enter-${dir}`); });
  scrollTo(0, 0);
  hydrate(next);
  return next;
}

const sheet = $("sheet");
let onSheetClose = null;
function openSheet(title, html, { closed } = {}) {
  onSheetClose = closed || null;
  $("sheet-title").textContent = title;
  const body = $("sheet-body");
  body.innerHTML = html;
  body.className = "sheet-body rise";
  hydrate(sheet);
  sheet.firstElementChild.scrollTop = 0;
  if (!sheet.open) sheet.showModal();
  void sheet.offsetWidth;
  sheet.classList.add("open");
  return body;
}
function closeSheet() {
  if (!sheet.open) return;
  sheet.classList.remove("open");
  const cb = onSheetClose;
  onSheetClose = null;
  setTimeout(() => { if (!sheet.classList.contains("open")) sheet.close(); }, 420);
  cb?.();
}
$("sheet-x").addEventListener("click", closeSheet);
sheet.addEventListener("cancel", (e) => { e.preventDefault(); closeSheet(); });
sheet.addEventListener("click", (e) => { if (e.target === sheet) closeSheet(); });

const word = (text) => `<div class="back-word" aria-hidden="true"><span style="--n:${[...text].length}">${esc(text)}</span></div>`;

// ================================================================== sahne: ortada büyük, yanlarda küçük ve bulanık
function stage(root, slides, { onChange, loop = true } = {}) {
  root.innerHTML = `<div class="ghost" aria-hidden="true"></div>` + slides.map((s) => `<div class="slide">${s.html}</div>`).join("");
  const ghost = root.firstElementChild, cards = [...root.querySelectorAll(".slide")], n = cards.length;
  let at = 0, last = null;
  const place = () => {
    cards.forEach((c, i) => {
      let d = i - at;
      if (loop && n > 2) d = mod(d + (n >> 1), n) - (n >> 1);
      c.dataset.pos = Math.max(-2, Math.min(2, d));
      c.inert = d !== 0;
    });
    const w = slides[at].word;
    if (w !== last) {
      ghost.querySelectorAll("span").forEach((s) => { s.className = "out"; setTimeout(() => s.remove(), 900); });
      const s = document.createElement("span");
      s.textContent = w; s.style.setProperty("--n", Math.max(4, [...w].length)); s.className = "in";
      ghost.append(s); void s.offsetWidth; s.className = "";
      last = w;
    }
    onChange?.(at);
  };
  const move = (by) => {
    const next = loop && n > 2 ? mod(at + by, n) : Math.max(0, Math.min(n - 1, at + by));
    if (next !== at) { at = next; place(); }
  };
  let x = null;
  root.addEventListener("pointerdown", (e) => (x = e.clientX));
  root.addEventListener("pointerup", (e) => { if (x !== null && Math.abs(e.clientX - x) > 40) move(e.clientX < x ? 1 : -1); x = null; });
  root.addEventListener("pointercancel", () => (x = null));
  place();
  hydrate(root);
  return { move, get at() { return at; } };
}
document.addEventListener("keydown", (e) => {
  if (sheet.open || /INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
  if (e.key === "ArrowRight") view.lastElementChild?.querySelector("[data-go=next]")?.click();
  if (e.key === "ArrowLeft") view.lastElementChild?.querySelector("[data-go=prev]")?.click();
});

// ================================================================== form parçaları
const chip = (c, on, name) => `<button type="button" class="chip ${on ? "on" : ""}" aria-pressed="${!!on}" data-${name}="${esc(c.value)}">${c.icon ? icon(c.icon, "s") : ""}${esc(c.label)}</button>`;
const setOn = (b, on) => { b.classList.toggle("on", on); b.setAttribute("aria-pressed", on); };
// Seçim grubu: tek ya da çok seçim; değerler dizi olarak
function group(root, attr, { single = false, onPick } = {}) {
  const all = () => [...root.querySelectorAll(`[data-${attr}]`)];
  root.addEventListener("click", (e) => {
    const b = e.target.closest(`[data-${attr}]`);
    if (!b) return;
    const on = !b.classList.contains("on");
    if (single) all().forEach((o) => setOn(o, false));
    setOn(b, single || on);
    onPick?.(b.dataset[attr]);
  });
  return { get: () => all().filter((b) => b.classList.contains("on")).map((b) => b.dataset[attr]),
    set: (v) => all().forEach((b) => setOn(b, v.map(String).includes(b.dataset[attr]))) };
}
const option = (c, v) => `<option value="${esc(c.value)}" ${String(c.value) === String(v) ? "selected" : ""}>${esc(c.label)}</option>`;
const options = (list, v) => list.map((c) => option(typeof c === "string" ? { label: c, value: c } : c, v)).join("");
function typeOptions(v) {                               // "Üst › Kazak" → bölümlere ayrılmış liste
  const by = new Map();
  for (const c of meta.categories) {
    const [g, label] = c.label.split(" › ");
    by.set(g, [...(by.get(g) || []), { label, value: c.value }]);
  }
  return [...by].map(([g, list]) => `<optgroup label="${esc(g)}">${options(list, v)}</optgroup>`).join("");
}
const toggle = (f, label, on) => `<label class="switch"><span>${label}</span><input type="checkbox" data-f="${f}" ${on ? "checked" : ""}></label>`;
const range = (f, label, v, min, max, unit = "") => `<div><div class="range-top"><span>${label}</span><b>${v}${unit}</b></div><input type="range" data-f="${f}" data-unit="${unit}" aria-label="${label}" min="${min}" max="${max}" value="${v}"></div>`;
document.addEventListener("input", (e) => { if (e.target.type === "range") paintRange(e.target); });
function paintRange(r) {
  r.style.setProperty("--p", `${((r.value - r.min) / (r.max - r.min)) * 100}%`);
  const b = r.parentElement.querySelector(".range-top b");
  if (b) b.textContent = r.value + (r.dataset.unit || "");
}
const ranges = (root) => root.querySelectorAll("input[type=range]").forEach(paintRange);
const F = (root) => (k) => root.querySelector(`[data-f="${k}"]`);

const formHtml = (v) => `
  <label class="field">Ad<input data-f="name" maxlength="80" value="${esc(v.name || "")}" placeholder="Boş bırakılırsa otomatik"></label>
  <label class="field">Tür<select data-f="category">${typeOptions(v.category)}</select></label>
  <div class="two">
    <label class="field">Renk<select data-f="color">${options(meta.colors.map((c) => ({ label: cap(c), value: c })), v.color)}</select></label>
    <label class="field">Desen<select data-f="pattern">${options(meta.patterns, v.pattern)}</select></label>
  </div>
  <div class="chips" data-f="styles">${meta.styles.map((s) => chip(s, v.styles.includes(s.value), "style")).join("")}</div>
  ${range("warmth", "Kalınlık", v.warmth, 0, 5, " / 5")}
  ${range("formality", "Resmiyet", v.formality, 0, 5, " / 5")}`;
function itemForm(root, onCategory) {
  const f = F(root), styles = group(f("styles"), "style");
  ranges(root);
  f("category").addEventListener("change", () => onCategory?.(f("category").value));
  return {
    get: () => ({ name: f("name").value.trim(), category: f("category").value, color: f("color").value, pattern: f("pattern").value,
      styles: styles.get(), warmth: +f("warmth").value, formality: +f("formality").value }),
    type: (v) => (f("category").value = v),
    levels: (w, fo) => { f("warmth").value = w; f("formality").value = fo; ranges(root); },
  };
}

// ================================================================== BUGÜN
const day = {};                                         // seçimler; geri dönünce kaybolmaz
let wardrobe = null;                                    // {items, counts}
async function loadWardrobe(force) {
  if (wardrobe && !force) return;
  const w = await api("/api/wardrobe"), order = meta.slots.map((s) => s.value);      // üst, alt, elbise… aksesuar en sonda
  w.items.sort((x, y) => order.indexOf(x.slot) - order.indexOf(y.slot) || x.id - y.id);
  wardrobe = w;
}
const dateOf = (iso) => new Date(iso + "T12:00:00");
const fmt = (iso, o) => new Intl.DateTimeFormat("tr-TR", o).format(dateOf(iso));

function resetDay() {
  Object.assign(day, { date: meta.dates[0].value, start: 8, end: 20, auto: true, temp: 15, unknown: false, rain: false, snow: false,
    wind: 10, intents: [...meta.saved_intents], cal: meta.calendar_enabled, events: "", styles: meta.styles.map((s) => s.value), n: 1 });
}

// Hava tahminini kullanıcının tarayıcısı alır (sunucunun ortak IP'sinde ücretsiz kota sık doluyor)
const skies = new Map();
function fetchSky(date) {
  if (!meta.has_location) return Promise.resolve();
  if (!skies.has(date)) skies.set(date, (async () => {
    const { url } = await api(`/api/weather/url?date=${date}`);
    if (!url || !url.startsWith("https://api.open-meteo.com/")) return;
    const r = await fetch(url, { signal: AbortSignal.timeout(7000), referrerPolicy: "no-referrer" });
    if (!r.ok) throw new Error("hava");
    await api("/api/weather", { method: "POST", body: { date, data: await r.json() } });
  })());
  return skies.get(date).catch(() => skies.delete(date));  // olmazsa sunucu kendisi dener
}

const HERO_SLOTS = ["outer", "top", "dress", "shoes", "bottom"];
function heroItems() {
  const by = HERO_SLOTS.map((s) => wardrobe.items.filter((i) => i.slot === s && i.img));
  const out = [];
  for (let r = 0; out.length < 7 && r < 4; r++) for (const list of by) if (list[r] && out.length < 7) out.push(list[r]);
  return out;
}

let heroTimer = null;
async function home(dir = "up") {
  clearInterval(heroTimer);
  await loadWardrobe();
  const items = heroItems();
  if (!items.length) {
    const s = go(`${word("Dolap")}<div class="empty rise">${icon("coat-hanger")}<h1>İlk parçayı ekleyin</h1>
      <p class="lead">Birkaç fotoğraf yeterli; türünü ve rengini yapay zekâ bulur.</p>
      <button class="pill dark" data-a="add">${icon("plus", "s")}Kıyafet ekle</button></div>`, dir);
    tap(s.querySelector("[data-a=add]"), () => addFlow());
    return;
  }
  const s = go(`
    <div class="today-line">${icon("calendar-blank", "s")}<span>${cap(fmt(meta.dates[0].value, { weekday: "long", day: "numeric", month: "long" }))}</span></div>
    <div class="stage"></div>
    <div class="bottom rise">
      <div><h1>Bugün ne<br>giysem?</h1></div>
      <div class="foot">
        <div class="row"><button class="circle" data-go="prev" aria-label="Önceki parça">${icon("arrow-left")}</button><button class="circle" data-go="next" aria-label="Sonraki parça">${icon("arrow-right")}</button></div>
        <div class="row"><button class="circle" data-a="fav" aria-label="Favorilerimden öner">${icon("heart")}</button><button class="pill dark" data-a="start">Kombin hazırla</button></div>
      </div>
    </div>`, dir, "full");
  const st = stage(s.querySelector(".stage"), items.map((it) => ({ html: `<div class="solo">${pic(it)}</div>`, word: it.type.split(" /")[0] })));
  const auto = () => { clearInterval(heroTimer); heroTimer = setInterval(() => (s.isConnected && !s.inert ? document.hidden || sheet.open || st.move(1) : clearInterval(heroTimer)), 3600); };
  auto();
  s.querySelector("[data-go=prev]").addEventListener("click", () => { st.move(-1); auto(); });
  s.querySelector("[data-go=next]").addEventListener("click", () => { st.move(1); auto(); });
  tap(s.querySelector("[data-a=start]"), () => stepWhen("next"));
  tap(s.querySelector("[data-a=fav]"), () => recommend(true));
  fetchSky(day.date);
}

const STEPS = 3;
const stepHead = (at) => `<div class="steps" role="img" aria-label="Adım ${at} / ${STEPS}">${[1, 2, 3].map((i) => `<i class="${i < at ? "done" : ""}" data-s="${i}"></i>`).join("")}</div>`;
function step(at, { ghost, title, body, next = "Devam" }, dir, back, onNext) {
  const s = go(`${word(ghost)}${stepHead(at)}
    <div class="step-body rise"><h1>${title}</h1>${body}</div>
    <div class="foot"><button class="circle" data-go="prev" aria-label="Geri">${icon("arrow-left")}</button><span class="lined"><button class="pill dark" data-go="next">${next}${icon("arrow-right", "s")}</button></span></div>`, dir);
  requestAnimationFrame(() => s.querySelector(`[data-s="${at}"]`).classList.add("done"));
  tap(s.querySelector("[data-go=prev]"), back);
  tap(s.querySelector("[data-go=next]"), onNext);
  return s;
}

// ---- 1. Ne zaman?
function stepWhen(dir) {
  const hours = [...Array(24).keys()].map((h) => ({ label: String(h).padStart(2, "0") + ":00", value: h }));
  const days = meta.dates.map((d, i) => `<button type="button" class="day ${d.value === day.date ? "on" : ""}" aria-pressed="${d.value === day.date}" data-day="${d.value}">
    <small>${i === 0 ? "Bugün" : i === 1 ? "Yarın" : cap(fmt(d.value, { weekday: "short" }))}</small><b>${fmt(d.value, { day: "numeric" })}</b><small>${fmt(d.value, { month: "short" })}</small></button>`).join("");
  const place = meta.has_location ? esc(meta.location.split(",")[0]) : "";
  const s = step(1, { ghost: "Zaman", title: "Ne zaman<br>çıkıyorsunuz?", body: `
    <div class="days">${days}</div>
    <div class="hours">
      <label class="field big">Çıkış<select data-f="start">${options(hours, day.start)}</select></label>${icon("arrow-right")}
      <label class="field big">Dönüş<select data-f="end">${options(hours, day.end)}</select></label>
    </div>
    <div>
      ${toggle("auto", `<span class="row">${icon("cloud-sun")}<span>${place ? `${place} havasına göre` : "Hava durumuna göre"}</span></span>`, day.auto)}
      ${place ? "" : `<button class="text" data-a="loc">${icon("map-pin", "s")}Şehir seçin</button>`}
      <div class="reveal ${day.auto ? "" : "open"}"><div><div class="stack" style="padding-top:10px">
        <div data-f="tempbox">${range("temp", "Hissedilen sıcaklık", day.temp, -15, 42, "°")}</div>
        <div class="chips" data-f="sky">
          ${chip({ label: "Bilmiyorum", value: "unknown" }, day.unknown, "sky")}${chip({ label: "Yağmur", value: "rain", icon: "cloud-rain" }, day.rain, "sky")}
          ${chip({ label: "Kar", value: "snow", icon: "snowflake" }, day.snow, "sky")}${chip({ label: "Rüzgârlı", value: "windy", icon: "wind" }, day.wind >= 30, "sky")}
        </div></div></div></div>
    </div>` }, dir, () => home("back"), () => { save(); stepMood("next"); });
  const f = F(s), sky = group(f("sky"), "sky", { onPick: () => (f("tempbox").style.opacity = sky.get().includes("unknown") ? 0.35 : 1) });
  const dates = group(s.querySelector(".days"), "day", { single: true });
  const save = () => {
    const k = sky.get(), d = dates.get()[0];
    if (d !== day.date) { day.date = d; api(`/api/today/intents?date=${d}`).then((r) => { if (day.date === d && r.intents.length) day.intents = r.intents; }).catch(() => {}); }
    Object.assign(day, { start: +f("start").value, end: +f("end").value, auto: f("auto").checked, temp: +f("temp").value,
      unknown: k.includes("unknown"), rain: k.includes("rain"), snow: k.includes("snow"), wind: k.includes("windy") ? 35 : 10 });
    if (day.auto) fetchSky(day.date);
  };
  ranges(s);
  f("auto").addEventListener("change", () => s.querySelector(".reveal").classList.toggle("open", !f("auto").checked));
  tap(s.querySelector("[data-a=loc]"), () => { save(); locationSheet(() => stepWhen("up")); });
}

// ---- 2. Nasıl?
function stepMood(dir) {
  const s = step(2, { ghost: "Tarz", title: "Nasıl giyinmek<br>istersiniz?", body: `
    <div class="tiles">${meta.intents.map((t) => `<button type="button" class="tile ${day.intents.includes(t.value) ? "on" : ""}" aria-pressed="${day.intents.includes(t.value)}" data-mood="${t.value}">${icon(t.icon, "l")}<span>${esc(t.label)}</span></button>`).join("")}</div>
    <div><button class="text" data-a="write">${icon("pencil-simple", "s")}Yazarak anlatın</button>
      <div class="reveal"><div><form class="row" data-f="form"><input class="bare grow" data-f="text" aria-label="Nasıl giyinmek istediğinizi yazın" placeholder="Ofisteyim ama rahat olsun"><button class="circle" aria-label="Anla">${icon("paper-plane-tilt")}</button></form></div></div>
    </div>` }, dir, () => { day.intents = mood.get(); stepWhen("back"); }, () => { day.intents = mood.get(); stepPlan("next"); });
  const f = F(s), mood = group(s.querySelector(".tiles"), "mood");
  tap(s.querySelector("[data-a=write]"), () => { s.querySelector(".reveal").classList.toggle("open"); f("text").focus(); });
  f("form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const d = await api("/api/today/parse", { method: "POST", body: { text: f("text").value } });
      if (d.intents.length) mood.set(d.intents);
      toast(d.message, !!d.intents.length);
    } catch (err) { fail(err); }
  });
}

// ---- 3. Plan var mı?
const QUICK = [["toplantı", "briefcase"], ["düğün", "champagne"], ["akşam yemeği", "wine"], ["spor", "person-simple-run"], ["ders", "graduation-cap"]];
function stepPlan(dir) {
  const styled = day.intents.some((i) => ["sik", "klasik", "spor"].includes(i));
  const s = step(3, { ghost: "Plan", title: "Bir planınız<br>var mı?", next: "Kombinleri göster", body: `
    <div class="chips">${QUICK.map(([t, i]) => `<button type="button" class="chip" data-plan="${t}">${icon(i, "s")}${cap(t)}</button>`).join("")}</div>
    <label class="field">Saatiyle yazabilirsiniz, yoksa boş bırakın<textarea data-f="events" rows="2" maxlength="2000" placeholder="09:30 toplantı, 19:30 düğün">${esc(day.events)}</textarea></label>
    ${meta.calendar_enabled ? toggle("cal", `<span class="row">${icon("calendar-check")}<span>Takvimimi kullan</span></span>`, day.cal) : ""}
    ${styled ? "" : `<div><button class="text" data-a="more">Stilleri sınırla${icon("caret-down", "s")}</button><div class="reveal"><div><div class="stack" style="padding-top:10px">
      <div class="chips" data-f="styles">${meta.styles.map((x) => chip(x, day.styles.includes(x.value), "style")).join("")}</div>
      <div><p class="small muted" style="margin-bottom:8px">Her stil için kaç öneri?</p><div class="chips" data-f="n">${[1, 2, 3].map((v) => chip({ label: v, value: v }, v === day.n, "n")).join("")}</div></div></div></div></div></div>`}`,
  }, dir, () => { save(); stepMood("back"); }, () => { save(); return recommend(false); });
  const f = F(s), styles = f("styles") && group(f("styles"), "style"), n = f("n") && group(f("n"), "n", { single: true });
  const save = () => {
    day.events = f("events").value; day.cal = f("cal") ? f("cal").checked : false;
    if (styles) { day.styles = styles.get(); day.n = +n.get()[0]; }
  };
  tap(s.querySelector("[data-a=more]"), () => s.querySelector(".reveal").classList.toggle("open"));
  s.querySelectorAll("[data-plan]").forEach((b) => b.addEventListener("click", () => {
    const t = f("events"), parts = t.value.split(",").map((x) => x.trim()).filter(Boolean), i = parts.indexOf(b.dataset.plan);
    if (i < 0) parts.push(b.dataset.plan); else parts.splice(i, 1);
    t.value = parts.join(", ");
    setOn(b, i < 0);
  }));
  s.querySelectorAll("[data-plan]").forEach((b) => setOn(b, day.events.split(",").map((x) => x.trim()).includes(b.dataset.plan)));
}

// ---- hazırlanıyor → sonuç
async function recommend(favorites) {
  clearInterval(heroTimer);
  const items = heroItems();
  const s = go(`<div class="stage"></div><div class="stack tight center" style="padding:20px 0"><h2>Hazırlanıyor</h2><p class="muted">Dolabınıza bakıyorum.</p></div>`, "next", "full");
  const st = stage(s.querySelector(".stage"), items.map((it) => ({ html: `<div class="solo">${pic(it)}</div>`, word: "Kombin" })));
  const spin = setInterval(() => st.move(1), 720);
  try {
    const [d] = await Promise.all([(async () => {
      if (day.auto) await fetchSky(day.date);
      return api(`/api/today/${favorites ? "favorites" : "recommend"}`, { method: "POST", body: {
        date: day.date, start_hour: day.start, end_hour: day.end, auto_weather: day.auto, temperature: day.temp, unknown_temp: day.unknown,
        rain: day.rain, snow: day.snow, wind_kmh: day.wind, intents: day.intents, use_calendar: day.cal, events_text: day.events,
        styles: day.styles, n_per_style: day.n } });
    })(), wait(1500)]);
    if (s.isConnected && !s.inert) results(d, favorites);
  } catch (err) {
    if (s.isConnected && !s.inert) { fail(err); await home("back"); }
  } finally { clearInterval(spin); }
}

const look = (o) => {
  const has = (x) => o.items.some((i) => i.slot === x);
  return `<div class="look ${has("dress") ? "one" : "set"} ${has("outer") ? "coat" : ""}">${o.items.map((i) => `<button type="button" class="piece p-${i.slot}" aria-label="${esc(i.name)}">${pic(i)}<em>${esc(i.name)}</em></button>`).join("")}</div>`;
};
const lines = (list, cls = "") => `<ul class="lines ${cls}">${list.map((r) => `<li>${icon(r.icon, "s")}<span>${esc(r.text)}</span></li>`).join("")}</ul>`;

function results(d, favorites) {
  if (d.error || !d.outfits.length) {
    const s = go(`<div class="empty rise">${icon(favorites ? "heart" : "coat-hanger")}<h1>${favorites ? "Uygun favori yok" : "Kombin çıkmadı"}</h1>
      <p class="lead">${esc(d.error || (favorites ? "Bugünün havasına uyan favori kombininiz yok." : "Seçimleri değiştirip tekrar deneyin."))}</p>
      <button class="pill dark" data-a="again">${favorites ? "Yeni kombin hazırla" : "Seçimleri değiştir"}</button></div>`, "next");
    tap(s.querySelector("[data-a=again]"), () => stepWhen("back"));
    return;
  }
  const w = d.weather, sky = w.problem === "location" ? "tahmini, şehir seçilmedi" : w.problem ? "tahmini, hava alınamadı" : w.text;
  const s = go(`
    <div class="result-top"><button class="circle" data-a="back" aria-label="Seçimlere dön">${icon("sliders-horizontal")}</button>
      <div class="sky">${icon(w.icon)}<b>${w.temp}°</b><span>${esc(sky)}</span></div><span class="muted" data-f="count"></span></div>
    <div class="stage"></div>
    <div class="bottom"><div class="caption" data-f="cap"></div>
    <div class="actions">
      ${d.outfits.length > 1 ? `<button class="circle" data-go="prev" aria-label="Önceki kombin">${icon("arrow-left")}</button><button class="circle" data-go="next" aria-label="Sonraki kombin">${icon("arrow-right")}</button>` : ""}
      <button class="circle" data-a="fav" aria-label="Favorilere ekle">${icon("heart")}</button>
      <button class="pill dark" data-a="wear">Bunu giyiyorum</button>
    </div></div>`, "next", "full");
  const f = F(s), count = f("count"), favBtn = s.querySelector("[data-a=fav]"), wear = s.querySelector("[data-a=wear]");
  const later = day.date > meta.dates[0].value;          // ileri bir gün: giyilmedi, planlandı
  let o = null;
  const paint = () => {
    setOn(favBtn, o.favorite);
    wear.innerHTML = o.worn ? `${icon("check", "s")}${later ? "Planlandı" : "Kaydedildi"}` : later ? "Bunu giyeceğim" : "Bunu giyiyorum";
    wear.disabled = !!o.worn;
  };
  const st = stage(s.querySelector(".stage"), d.outfits.map((x) => ({ html: look(x), word: x.style_tr })), { loop: d.outfits.length > 2, onChange: (i) => {
    o = d.outfits[i];
    count.textContent = d.outfits.length > 1 ? `${i + 1} / ${d.outfits.length}` : "";
    f("cap").innerHTML = `<div class="swap"><div class="title"><h2>${esc(o.style_tr)}</h2><div class="row"><div class="accs">${o.accessories.map(pic).join("")}</div><button class="text" data-a="why">Neden?</button></div></div>${lines(o.short)}</div>`;
    hydrate(f("cap"));
    tap(f("cap").querySelector("[data-a=why]"), () => whySheet(o));
    paint();
  } });
  s.querySelector("[data-go=prev]")?.addEventListener("click", () => st.move(-1));
  s.querySelector("[data-go=next]")?.addEventListener("click", () => st.move(1));
  s.querySelector(".stage").addEventListener("click", (e) => {
    const p = e.target.closest(".piece");
    s.querySelectorAll(".piece.tip").forEach((x) => x !== p && x.classList.remove("tip"));
    p?.classList.toggle("tip");
  });
  tap(s.querySelector("[data-a=back]"), () => stepWhen("back"));
  tap(favBtn, async () => {
    const cur = o;
    const r = cur.favorite ? await api(`/api/favorites/${cur.id}`, { method: "DELETE" }) : await api("/api/today/favorite", { method: "POST", body: { index: cur.index } });
    if (r.ok) { cur.favorite = !cur.favorite; favBtn.classList.toggle("heart-on", cur.favorite); }
    say(r); paint();
  });
  tap(wear, async () => {
    const cur = o, r = await api("/api/today/worn", { method: "POST", body: { index: cur.index } });
    if (!r.ok) return say(r);
    cur.worn = true; paint();
    if (later) return say(r);
    feedbackSheet({ index: cur.index }, "Afiyetle giyin", "Geçmişe kaydettim. İsterseniz bu kombini puanlayın, öneriler size göre gelişsin.");
  });
  if (w.problem === "location") toast("Gerçek hava için Ayarlar'dan şehrinizi seçin.", false, 4200);
  else if (d.note) toast(esc(d.note), false, 4200);
}

function whySheet(o) {
  const b = openSheet("Neden bu kombin?", `${lines(o.why, "full-lines")}
    <div class="bars">${o.bars.map((x) => `<div><span>${esc(x.label)}</span><i style="--v:${x.value}"></i></div>`).join("")}</div>
    <div class="row wrap"><button class="pill" data-r="1">${icon("thumbs-up", "s")}Beğendim</button><button class="pill" data-r="-1">${icon("thumbs-down", "s")}Bana göre değil</button></div>`);
  b.querySelectorAll("[data-r]").forEach((x) => tap(x, () => feedbackSheet({ index: o.index }, "Görüşünüz", "", +x.dataset.r)));
}

// ---- beğendim / beğenmedim
function feedbackSheet(target, title, intro = "", preset = null, done = null) {
  const b = openSheet(title, `${intro ? `<p class="muted">${intro}</p>` : ""}
    <div class="two" data-f="rate">
      <button type="button" class="tile" data-rate="1">${icon("thumbs-up", "l")}<span>Beğendim</span></button>
      <button type="button" class="tile" data-rate="-1">${icon("thumbs-down", "l")}<span>Bana göre değil</span></button></div>
    <div class="reveal"><div><div class="stack">
      <p class="muted small">Nedeni isteğe bağlı, ama seçerseniz daha iyi öğrenirim.</p>
      <div class="chips" data-f="why"></div><div class="chips" data-f="pieces"></div>
      <input class="bare" data-f="note" maxlength="500" aria-label="Not" placeholder="Not, örneğin yakası batıyor">
      <button class="pill dark wide" data-a="send">Gönder</button></div></div></div>`);
  const f = F(b);
  const pieces = group(f("pieces"), "piece");
  const why = group(f("why"), "why", { onPick: async (v) => {
    if (v !== "parca") return;
    if (!why.get().includes("parca")) { f("pieces").innerHTML = ""; return; }
    try {
      const d = await api(`/api/feedback/pieces?${new URLSearchParams(target)}`);
      f("pieces").innerHTML = d.pieces.map((p) => chip(p, false, "piece")).join("");
    } catch (err) { fail(err); }
  } });
  const pick = (v) => { f("why").innerHTML = meta.reasons[v].map((r) => chip(r, false, "why")).join(""); f("pieces").innerHTML = ""; b.querySelector(".reveal").classList.add("open"); };
  const rate = group(f("rate"), "rate", { single: true, onPick: pick });
  if (preset) { rate.set([preset]); pick(String(preset)); }
  tap(b.querySelector("[data-a=send]"), async () => {
    const r = await api("/api/feedback", { method: "POST", body: { rating: +rate.get()[0], reasons: why.get(), items: pieces.get().map(Number), comment: f("note").value, ...target } });
    say(r);
    if (r.ok) { closeSheet(); done?.(); }
  });
}

// ================================================================== GARDIROP
let slotNow = "";
async function wardrobePage(dir = "up") {
  await loadWardrobe();
  const total = wardrobe.items.length;
  if (!total) return home(dir);
  const slots = meta.slots.filter((x) => !x.value || wardrobe.counts[x.value]);
  if (!slots.some((x) => x.value === slotNow)) slotNow = "";
  const s = go(`${word("Dolap")}
    <div class="page-head"><h1>Gardırop<sup>${total}</sup></h1><span class="lined"><button class="pill" data-a="add">Ekle${icon("plus", "s")}</button></span></div>
    <div class="tabs">${slots.map((x) => `<button type="button" class="${x.value === slotNow ? "on" : ""}" data-slot="${x.value}">${esc(x.label)}</button>`).join("")}</div>
    <div class="grid rise"></div>`, dir, "page");
  const grid = s.querySelector(".grid");
  const draw = () => {
    grid.replaceChildren();
    grid.innerHTML = wardrobe.items.filter((i) => !slotNow || i.slot === slotNow).map((i) => `<button type="button" class="card" data-item="${i.id}">${pic(i)}<b>${esc(i.name)}</b><small>${esc(i.type)}</small></button>`).join("");
    hydrate(s);
  };
  draw();
  group(s.querySelector(".tabs"), "slot", { single: true, onPick: (v) => { slotNow = v; draw(); } });
  grid.addEventListener("click", (e) => { const b = e.target.closest("[data-item]"); if (b) itemSheet(wardrobe.items.find((i) => i.id === +b.dataset.item)); });
  tap(s.querySelector("[data-a=add]"), () => addFlow());
}
const refreshWardrobe = async () => { await loadWardrobe(true); if (tab === "gardirop") await wardrobePage("up"); };

function itemSheet(it) {
  const b = openSheet(it.name, `
    <div class="hero-pic">${pic(it)}</div>
    <dl class="facts"><dt>Tür</dt><dd>${esc(it.type)}</dd><dt>Renk</dt><dd><i class="dot" style="background:${esc(it.hex)}"></i>${esc(cap(it.color))}, ${esc(it.pattern.toLocaleLowerCase("tr"))}</dd>
      <dt>Stil</dt><dd>${esc(it.styles.join(", ") || "Belirtilmedi")}</dd><dt>Mevsim</dt><dd>${esc(it.seasons.join(", ") || "Belirtilmedi")}</dd>${it.details.length ? `<dt>Kesim</dt><dd>${esc(it.details.join(", "))}</dd>` : ""}</dl>
    <div class="row"><button class="pill dark grow" data-a="edit">${icon("pencil-simple", "s")}Düzenle</button><button class="pill quiet" data-a="drop">Kaldır</button></div>`);
  tap(b.querySelector("[data-a=edit]"), () => editSheet(it));
  tap(b.querySelector("[data-a=drop]"), () => dropSheet(it));
}
async function editSheet(it) {
  const v = await api(`/api/items/${it.id}`);
  const b = openSheet("Düzenle", `${formHtml(v)}<div class="two" data-f="details"></div><button class="pill dark wide" data-a="save">Kaydet</button>`);
  const box = b.querySelector("[data-f=details]");
  // Kesim, boy, kalıp, kumaş: yapay zekânın tahmini "Otomatik" seçeneğinde yazar; yanlışsa elle seçilir.
  const details = async (c) => {
    const same = c === v.category, { fields } = await api(`/api/details?category=${c}`);
    box.innerHTML = fields.map((d) => `<label class="field">${esc(d.label)}<select data-detail="${d.field}">${options([{ label: same && v.detected[d.field] ? `Otomatik: ${v.detected[d.field]}` : "Otomatik", value: "" }, ...d.options], (same && v.details[d.field]) || "")}</select></label>`).join("");
  };
  await details(v.category);
  const form = itemForm(b, async (c) => { details(c); const d = await api(`/api/defaults?category=${c}`); form.levels(d.warmth, d.formality); });
  tap(b.querySelector("[data-a=save]"), async () => {
    const r = say(await api(`/api/items/${it.id}`, { method: "PUT", body: { ...form.get(), details: Object.fromEntries([...box.querySelectorAll("[data-detail]")].filter((x) => x.value).map((x) => [x.dataset.detail, x.value])) } }));
    if (r.ok) { closeSheet(); await refreshWardrobe(); }
  });
}
function dropSheet(it) {
  const b = openSheet("Parçayı kaldır", `
    <div class="stack tight"><h3>Gardıroptan kaldır</h3><p class="muted">Artık önerilmez; geçmişiniz korunur.</p><div><button class="pill" data-a="soft">Kaldır</button></div></div>
    <div class="stack tight"><h3>Kalıcı sil</h3><p class="muted">Fotoğrafı da silinir ve geri alınamaz.</p><div><button class="pill danger" data-a="hard">Kalıcı sil</button></div></div>`);
  const run = async (q) => { const r = say(await api(`/api/items/${it.id}${q}`, { method: "DELETE" })); if (r.ok) { closeSheet(); await refreshWardrobe(); } };
  tap(b.querySelector("[data-a=soft]"), () => run(""));
  tapTwice(b.querySelector("[data-a=hard]"), () => run("?hard=true&confirm=true"));
}

// ------------------------------------------------------------------ yapay zekâ (tarayıcıda)
// Fashion-CLIP'in görüntü kısmı (ONNX, 8 bit, ~96 MB) Transformers.js ile bu cihazda çalışır; ilk kullanımda
// indirilir, sonra tarayıcı önbelleğinden gelir. Sunucuya fotoğrafla birlikte vektörü (512 sayı) gider;
// tür / desen / stil tahminini sunucu bu vektörle yapar. Model yoksa ya da açılamazsa tür elle seçilir.
const TRANSFORMERS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3";
let clipP = null, clipMsg = () => {};
function loadClip() {
  if (!cfg?.model) return Promise.resolve(null);
  if (!clipP) {
    clipP = (async () => {
      const T = await import(TRANSFORMERS);
      if (cfg.model.local) Object.assign(T.env, { allowRemoteModels: false, allowLocalModels: true, localModelPath: "/models/" });
      else Object.assign(T.env, { allowLocalModels: false });
      const opts = { progress_callback: (p) => { if (p.status === "progress" && String(p.file).endsWith(".onnx")) clipMsg(`Yapay zekâ ilk kez indiriliyor, %${Math.round(p.progress)}`); } };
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

// ------------------------------------------------------------------ kıyafet ekle: seç → incele → onayla
const BATCH = 20;                                       // sunucu bir seferde en çok 20 fotoğraf alır
function addFlow() {
  let added = 0, live = true;
  const closed = () => { live = false; if (added) refreshWardrobe().catch(fail); };
  const open = (title, html) => openSheet(title, html, { closed });

  const choose = () => {
    const b = open("Kıyafet ekle", `
      <label class="drop">${icon("camera", "l")}<b>Fotoğraf seçin</b><span class="muted small">Her fotoğrafta tek parça, düz bir zeminde.<br>Birden fazla seçebilirsiniz.</span>
      <input type="file" accept="image/*,.heic,.heif" multiple></label>`);
    const drop = b.querySelector(".drop"), start = (list) => { const files = [...list]; if (files.length) analyze(files, files.length).catch((err) => { fail(err); if (live) choose(); }); };
    b.querySelector("input").addEventListener("change", (e) => start(e.target.files));
    ["dragover", "dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.toggle("over", ev === "dragover"); if (ev === "drop") start(e.dataTransfer.files); }));
    if (cfg.model) setTimeout(() => loadClip().catch(() => {}), 600);
  };

  const analyze = async (files, total) => {
    const now = files.slice(0, BATCH), rest = files.slice(BATCH), offset = total - files.length;
    const b = open("İnceleniyor", `<div class="scan"><img alt=""></div><div class="stack tight center"><h3 data-f="msg">Yapay zekâ hazırlanıyor</h3><p class="muted small" data-f="n"></p></div>`);
    const f = F(b), img = b.querySelector("img"), msg = (t) => (f("msg").textContent = t);
    const show = (file) => { const u = URL.createObjectURL(file); img.onload = img.onerror = () => URL.revokeObjectURL(u); img.src = u; };
    show(now[0]);
    const embeddings = now.map(() => null);
    if (cfg.model) {
      clipMsg = msg;
      const clip = await loadClip().catch(() => null);
      if (!clip) toast("Yapay zekâ yüklenemedi, türleri siz seçin.", false);
      else for (let i = 0; i < now.length && live; i++) {
        show(now[i]);
        msg("Türü, rengi ve deseni bulunuyor");
        f("n").textContent = `${offset + i + 1} / ${total}`;
        embeddings[i] = await embedImage(clip, now[i]).catch(() => null);     // ör. bu tarayıcının açamadığı HEIC
      }
    }
    if (!live) return;
    msg("Gardırobunuza hazırlanıyor");
    const fd = new FormData();
    now.forEach((x) => fd.append("files", x));
    fd.append("embeddings", JSON.stringify(embeddings));
    const d = await api("/api/uploads", { method: "POST", form: fd });
    if (!live) return;
    if (!d.drafts.length) throw new Error("Bu fotoğraflar açılamadı.");
    if (d.drafts.length < now.length) toast(`${now.length - d.drafts.length} fotoğraf açılamadı, atlandı.`, false);
    await review(0, d.drafts.length, offset, rest, total);
  };

  const review = async (i, n, offset, rest, total) => {
    if (i >= n) return rest.length ? analyze(rest, total) : finish();
    const v = await api(`/api/uploads/${i}`);
    if (!live) return;
    const top = v.top3[0], name = v.uncertain && !top ? "Türünü seçin" : meta.categories.find((c) => c.value === v.category).label.split(" › ")[1];
    const b = open(total > 1 ? `${offset + i + 1} / ${total}` : "Yeni parça", `
      <div class="hero-pic"><span class="pic ready" data-f="img"></span></div>
      <div class="stack tight center"><p class="muted small">${top ? (v.uncertain ? "Emin değilim, kontrol eder misiniz?" : `Yapay zekâ tahmini, %${Math.round(top.p * 100)}`) : "Yapay zekâ bu fotoğrafı tanıyamadı"}</p>
        <p class="guess" data-f="guess">${esc(name)}</p><p class="muted small" data-f="sub"></p>
        ${v.top3.length > 1 ? `<div class="chips" data-f="alt">${v.top3.map((t) => chip(t, t.value === v.category, "type")).join("")}</div>` : ""}</div>
      <div class="reveal ${top ? "" : "open"}"><div><div class="stack">${formHtml({ ...v, name: "" })}</div></div></div>
      <div class="row"><button class="pill quiet" data-a="more">Düzelt</button><button class="pill dark grow" data-a="save">${icon("check", "s")}Doğru, kaydet</button></div>
      <div class="center"><button class="text" data-a="skip">Bu fotoğrafı atla</button></div>`);
    const f = F(b);
    fetch(v.image).then((r) => r.blob()).then(cutBlob).then(({ blob, framed }) => { f("img").classList.toggle("framed", framed); const im = new Image(); im.alt = ""; im.src = URL.createObjectURL(blob); f("img").replaceChildren(im); }).catch(() => {});
    const sub = () => { const x = form.get(); f("sub").textContent = `${cap(x.color)}, ${meta.patterns.find((p) => p.value === x.pattern).label.toLocaleLowerCase("tr")}`; f("guess").textContent = meta.categories.find((c) => c.value === x.category).label.split(" › ")[1]; };
    const onType = async (c) => { sub(); alt?.set([c]); const d = await api(`/api/defaults?category=${c}&draft=${i}`); form.levels(d.warmth, d.formality); };
    const form = itemForm(b, (c) => onType(c).catch(fail));
    const alt = f("alt") && group(f("alt"), "type", { single: true, onPick: (c) => { form.type(c); onType(c).catch(fail); } });
    if (top) sub();
    b.addEventListener("change", () => sub());
    tap(b.querySelector("[data-a=more]"), () => b.querySelector(".reveal").classList.toggle("open"));
    tap(b.querySelector("[data-a=skip]"), () => review(i + 1, n, offset, rest, total));
    tap(b.querySelector("[data-a=save]"), async () => {
      const r = await api(`/api/uploads/${i}/save`, { method: "POST", body: form.get() });
      if (!r.ok) return say(r);
      added++;
      await review(i + 1, n, offset, rest, total);
    });
  };

  const finish = () => {
    const b = open("Tamam", `<div class="empty">${icon("check")}<p class="guess">${added} parça eklendi</p><button class="pill dark" data-a="ok">Gardıroba bak</button></div>`);
    tap(b.querySelector("[data-a=ok]"), () => { closeSheet(); showTab("gardirop"); });
  };
  choose();
}

// ================================================================== GEÇMİŞ
let subNow = "h", daysNow = 30;
const SUBS = { h: "Giydiklerim", f: "Favoriler", s: "Özet", l: "Öğrendiklerim" };
const SPANS = [[7, "7 gün"], [30, "30 gün"], [90, "90 gün"], [365, "1 yıl"]];
const strip = (o) => `<div class="strip">${[...o.items, ...(o.accessories || [])].map(pic).join("")}</div>`;
const when = (iso) => `<div class="when"><b>${fmt(iso, { day: "numeric" })}</b><small>${cap(fmt(iso, { month: "short", weekday: "short" }))}</small></div>`;
const empty = (i, t, p) => `<div class="empty">${icon(i)}<h2>${t}</h2><p class="muted">${p}</p></div>`;
const spans = () => `<div class="chips">${SPANS.map(([v, l]) => chip({ value: v, label: l }, v === daysNow, "span")).join("")}</div>`;

async function historyPage(dir = "up") {
  const s = go(`${word("Geçmiş")}
    <div class="page-head"><h1>Geçmiş</h1><span class="lined"><button class="pill" data-a="own">Kombin gir${icon("plus", "s")}</button></span></div>
    <div class="tabs">${Object.entries(SUBS).map(([k, l]) => `<button type="button" class="${k === subNow ? "on" : ""}" data-sub="${k}">${l}</button>`).join("")}</div>
    <div data-f="out" class="stack rise"></div>`, dir, "page");
  const out = F(s)("out");
  const load = async () => {
    const mine = subNow;
    const html = await SECTIONS[mine].load();
    if (mine !== subNow || !s.isConnected) return;
    out.replaceChildren();
    out.innerHTML = html;
    hydrate(s);
    SECTIONS[mine].wire?.(out, load);
    const box = out.querySelector(".chips:has([data-span])");
    if (box) group(box, "span", { single: true, onPick: (v) => { daysNow = +v; load().catch(fail); } });
  };
  group(s.querySelector(".tabs"), "sub", { single: true, onPick: (v) => { subNow = v; load().catch(fail); } });
  tap(s.querySelector("[data-a=own]"), () => ownSheet(load));
  await load();
}

const SECTIONS = {
  h: {
    load: async () => {
      const d = await api(`/api/history?days=${daysNow}`);
      SECTIONS.h.rows = d.entries;
      return spans() + (d.entries.length ? d.entries.map((e) => `<button type="button" class="entry" data-e="${e.id}">${when(e.date)}<div>${strip(e)}<p>${esc([e.date > meta.dates[0].value ? "Planlandı" : "", e.style, e.weather].filter(Boolean).join(", "))}${e.rating ? icon(e.rating > 0 ? "thumbs-up" : "thumbs-down", "s") : ""}</p></div>${icon("caret-right", "s")}</button>`).join("")
        : empty("coat-hanger", "Henüz kayıt yok", "Bir kombini giydiğinizde burada görünür."));
    },
    wire: (out, load) => out.addEventListener("click", (ev) => {
      const b = ev.target.closest("[data-e]");
      if (b) entrySheet(SECTIONS.h.rows.find((e) => e.id === +b.dataset.e), load);
    }),
  },
  f: {
    load: async () => {
      const d = await api("/api/favorites");
      SECTIONS.f.rows = d.favorites;
      return d.favorites.length ? d.favorites.map((e) => `<button type="button" class="entry" data-e="${e.id}"><div class="when"><b>${e.times_worn}</b><small>kez giyildi</small></div><div>${strip(e)}<p>${esc(e.complete ? e.note || "Not yok" : "Bir parçası artık gardıropta yok")}</p></div>${icon("caret-right", "s")}</button>`).join("")
        : empty("heart", "Favoriniz yok", "Önerilerde kalbe dokunarak ekleyin.");
    },
    wire: (out, load) => out.addEventListener("click", (ev) => {
      const b = ev.target.closest("[data-e]");
      if (b) favoriteSheet(SECTIONS.f.rows.find((e) => e.id === +b.dataset.e), load);
    }),
  },
  s: {
    load: async () => {
      const d = await api(`/api/stats?days=${daysNow}`);
      const shelf = (title, list, label) => (list.length ? `<div class="stack tight"><h3>${title}</h3><div class="shelf">${list.map((i) => `<div class="card">${pic(i)}<small>${label(i)}</small></div>`).join("")}</div></div>` : "");
      return `${spans()}<div class="numbers"><div><b>${d.wears}</b><span>kez giyildi</span></div><div><b>${d.unique}</b><span>farklı kombin</span></div><div><b>%${d.repeat}</b><span>tekrar</span></div><div><b>${d.favorites}</b><span>favori</span></div></div>
        ${shelf("En çok giydikleriniz", d.most_worn, (i) => `${i.times} kez`)}
        ${d.top ? `<div class="stack tight"><h3>En çok tekrarladığınız kombin, ${d.top.times} kez</h3>${strip(d.top)}</div>` : ""}
        ${shelf("Unuttuklarınız", d.forgotten, (i) => (i.idle === null ? "hiç giyilmedi" : `${i.idle} gün`))}`;
    },
  },
  l: {
    load: async () => {
      const d = await api("/api/learned");
      SECTIONS.l.rows = d.log;
      if (!d.n) return empty("brain", "Henüz öğrenmedim", "Kombinleri puanladıkça önerileriniz size benzer.");
      const tags = (t, list) => (list.length ? `<div class="stack tight"><h3>${t}</h3><div class="chips">${list.map((x) => `<span class="chip static">${esc(x)}</span>`).join("")}</div></div>` : "");
      return `<div class="numbers"><div><b>${d.likes}</b><span>beğeni</span></div><div><b>${d.dislikes}</b><span>beğenmeme</span></div><div><b>%${d.weight}</b><span>zevkinizin puana etkisi</span></div></div>
        ${d.notes.length ? lines(d.notes.map((t) => ({ icon: "sparkle", text: t })), "full-lines") : ""}
        ${tags("Sevdikleriniz", d.liked)}${tags("Daha az sevdikleriniz", d.disliked)}
        <div><h3>Puanlarınız</h3>${d.log.map((e) => `<button type="button" class="entry" data-e="${e.id}">${when(e.date)}<div>${strip(e)}<p>${icon(e.rating > 0 ? "thumbs-up" : "thumbs-down", "s")}${esc(e.reasons.join(", ") || e.comment)}</p></div>${icon("caret-right", "s")}</button>`).join("")}</div>
        <div><button class="pill danger" data-a="reset">Öğrenilenleri sıfırla</button></div>`;
    },
    wire: (out, load) => {
      out.addEventListener("click", (ev) => {
        const b = ev.target.closest("[data-e]"), e = b && SECTIONS.l.rows.find((x) => x.id === +b.dataset.e);
        if (!e) return;
        const body = openSheet(e.rating > 0 ? "Beğendiniz" : "Beğenmediniz", `${strip(e)}<p class="muted">${esc([...e.reasons, e.comment].filter(Boolean).join(", ") || "Neden belirtmediniz.")}</p><button class="pill danger" data-a="del">Bu puanı sil</button>`);
        tapTwice(body.querySelector("[data-a=del]"), async () => { say(await api(`/api/learned/${e.id}`, { method: "DELETE" })); closeSheet(); await load(); });
      });
      const r = out.querySelector("[data-a=reset]");
      if (r) tapTwice(r, async () => { say(await api("/api/learned/reset", { method: "POST", body: { confirm: true } })); await load(); });
    },
  },
};

function entrySheet(e, load) {
  const b = openSheet(cap(fmt(e.date, { day: "numeric", month: "long", weekday: "long" })), `
    <div class="grid three">${[...e.items, ...e.accessories].map((i) => `<div class="card">${pic(i)}<b>${esc(i.name)}</b></div>`).join("")}</div>
    <div class="row wrap"><button class="pill dark" data-a="rate">Puanla</button><button class="pill danger" data-a="del">Kaydı sil</button></div>`);
  tap(b.querySelector("[data-a=rate]"), () => feedbackSheet({ wear_id: e.id }, "Nasıldı?", "", null, () => load().catch(fail)));
  tapTwice(b.querySelector("[data-a=del]"), async () => { say(await api(`/api/history/${e.id}`, { method: "DELETE" })); closeSheet(); await load(); });
}
function favoriteSheet(e, load) {
  const b = openSheet("Favori kombin", `
    <div class="grid three">${e.items.map((i) => `<div class="card">${pic(i)}<b>${esc(i.name)}</b></div>`).join("")}</div>
    <label class="field">Not<input data-f="note" maxlength="200" value="${esc(e.note)}" placeholder="Cuma ofis kombini"></label>
    <div class="row wrap"><button class="pill dark" data-a="save">Notu kaydet</button><button class="pill danger" data-a="del">Favorilerden çıkar</button></div>`);
  tap(b.querySelector("[data-a=save]"), async () => { say(await api(`/api/favorites/${e.id}`, { method: "PUT", body: { note: F(b)("note").value } })); closeSheet(); await load(); });
  tapTwice(b.querySelector("[data-a=del]"), async () => { say(await api(`/api/favorites/${e.id}`, { method: "DELETE" })); closeSheet(); await load(); });
}
async function ownSheet(load) {
  await loadWardrobe();
  const list = wardrobe.items.filter((i) => i.slot !== "other");
  const b = openSheet("Ne giydiniz?", `
    <label class="field">Gün<select data-f="date">${options(meta.past_dates, meta.past_dates[0].value)}</select></label>
    <div class="grid three" data-f="items">${list.map((i) => `<button type="button" class="card pick" aria-pressed="false" data-it="${i.id}">${pic(i)}<b>${esc(i.name)}</b></button>`).join("")}</div>
    <div style="position:sticky;bottom:0"><button class="pill dark wide" data-a="save">Geçmişe kaydet</button></div>`);
  const picked = group(F(b)("items"), "it");
  tap(b.querySelector("[data-a=save]"), async () => {
    const r = say(await api("/api/history/manual", { method: "POST", body: { items: picked.get().map(Number), date: F(b)("date").value } }));
    if (r.ok) { closeSheet(); await load(); }
  });
}

// ================================================================== AYARLAR
async function settingsPage(dir = "up") {
  const cal = await api("/api/calendar");
  const calText = { none: "Bağlı değil", ical: "Takvim adresi bağlı", google: "Google Takvim bağlı" }[cal.source];
  const row = (a, i, t, v) => `<li><button type="button" data-a="${a}">${icon(i)}<span><b>${t}</b><small>${v}</small></span>${icon("caret-right", "s end")}</button></li>`;
  const s = go(`<div class="lift">${word("Ayar")}
      <div class="page-head"><h1>Ayarlar</h1></div>
      <ul class="list rise">
        ${row("loc", "map-pin", "Konum", meta.has_location ? esc(meta.location) : "Seçilmedi")}
        ${row("rep", "repeat", "Tekrar", `Aynı kombin ${meta.repeat.outfit_days} gün arayla`)}
        ${row("cal", "calendar-blank", "Takvim", calText)}
        ${row("data", "lock-simple", "Verilerim", "Yalnızca size özel saklanır")}
      </ul></div>
    <div class="floor"><div class="brand">Kombin.</div><p>Kıyafet tanıma bu cihazda çalışır. Fotoğraflarınız yalnızca size açık bir alanda durur.</p>
      ${sb ? `<button class="pill" data-a="out">${icon("sign-out", "s")}Çıkış yap</button>` : ""}<p>Sürüm ${esc(cfg.version)}</p></div>`, dir, "with-floor");
  const again = () => settingsPage("up").catch(fail);
  const q = (a) => s.querySelector(`[data-a=${a}]`);
  tap(q("loc"), () => locationSheet(again));
  tap(q("rep"), () => repeatSheet(again));
  tap(q("cal"), () => calendarSheet(cal, again));
  tap(q("data"), () => dataSheet());
  tap(q("out"), async () => { await forgetPictures(); await sb.auth.signOut(); location.replace("/"); });
}

function locationSheet(done) {
  const b = openSheet("Şehriniz", `
    <form class="row" data-f="form"><input class="bare grow" data-f="city" maxlength="100" aria-label="Şehir ya da ilçe" placeholder="Şehir ya da ilçe yazın"><button class="circle" aria-label="Ara">${icon("magnifying-glass")}</button></form>
    <ul class="list" data-f="out"></ul>
    <p class="muted small">Hava tahmini Open-Meteo'dan alınır; oraya yalnızca şehrin konumu gider, hesabınızla ilgili bilgi gitmez.</p>`);
  const f = F(b);
  f("form").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const d = await api("/api/location/search", { method: "POST", body: { name: f("city").value } });
      f("out").innerHTML = d.results.map((r) => { const [n, ...rest] = r.label.replace(/\s*\(.*\)$/, "").split(", "); return `<li><button type="button" data-i="${r.value}">${icon("map-pin")}<span><b>${esc(n)}</b><small>${esc(rest.join(", "))}</small></span>${icon("caret-right", "s end")}</button></li>`; }).join("");
      if (!d.results.length) toast(d.message, false);
    } catch (err) { fail(err); }
  });
  f("out").addEventListener("click", async (e) => {
    const x = e.target.closest("[data-i]");
    if (!x) return;
    try {
      const r = say(await api("/api/location", { method: "POST", body: { index: +x.dataset.i } }));
      if (r.ok) { meta.location = r.location; meta.has_location = true; skies.clear(); closeSheet(); done?.(); }
    } catch (err) { fail(err); }
  });
  f("city").focus();
}

function repeatSheet(done) {
  const p = meta.repeat;
  const b = openSheet("Tekrar", `
    ${range("days", "Aynı kombin kaç gün sonra gelsin?", p.outfit_days, 0, 60, " gün")}
    ${range("fav", "Favoriler kaç gün sonra gelsin?", p.favorite_days, 0, 60, " gün")}
    ${toggle("strict", "Süre dolmadan hiç önerme", p.strict)}
    <label class="field">Aynı parçalar ne kadar kaçınılsın?<select data-f="level">${options(meta.repeat_levels, p.item_level)}</select></label>
    <button class="pill dark wide" data-a="save">Kaydet</button>`);
  const f = F(b);
  ranges(b);
  tap(b.querySelector("[data-a=save]"), async () => {
    const v = { outfit_days: +f("days").value, strict: f("strict").checked, item_level: f("level").value, favorite_days: +f("fav").value };
    const r = await api("/api/repeat", { method: "PUT", body: v });
    if (!r.ok) return say(r);
    Object.assign(meta.repeat, v); toast("Kaydedildi."); closeSheet(); done?.();
  });
}

function calendarSheet(cal, done) {
  const src = [{ label: "Kullanma", value: "none" }, { label: "Takvim adresi", value: "ical" }, ...(cal.google_enabled ? [{ label: "Google Takvim", value: "google" }] : [])];
  const b = openSheet("Takvim", `
    <p class="muted">Etkinlikleriniz yalnızca okunur, başlıkları kaydedilmez. Bağlamadan da planınızı yazabilirsiniz.</p>
    <div class="chips" data-f="src">${src.map((x) => chip(x, x.value === cal.source, "src")).join("")}</div>
    ${cal.google_enabled ? `<div>${cal.google_connected ? `<button class="pill danger" data-a="gout">Google bağlantısını kaldır</button>` : `<button class="pill dark" data-a="gin">${icon("link-simple", "s")}Google Takvim'e bağlan</button>`}</div>` : ""}
    <div class="stack tight"><label class="field">Gizli takvim adresi (iCal)<input data-f="ical" type="password" autocomplete="off" placeholder="${cal.ical_set ? "Kayıtlı, değiştirmek için yapıştırın" : "https://…/basic.ics"}"></label>
      <p class="muted small">Google Takvim'de Ayarlar, takviminiz, "iCal biçiminde gizli adres". Bu adres şifre gibidir; ekranda gösterilmez.</p>
      <div class="row"><button class="pill" data-a="save">Adresi kaydet</button>${cal.ical_set ? `<button class="pill danger" data-a="del">Adresi sil</button>` : ""}</div></div>
    ${cal.enabled ? `<div><button class="text" data-a="test">${icon("eye", "s")}Bugünü oku</button><div data-f="out"></div></div>` : ""}`);
  const f = F(b), q = (a) => b.querySelector(`[data-a=${a}]`);
  const put = async (path, opts) => { const r = say(await api(path, opts)); meta.calendar_enabled = r.enabled; day.cal = r.enabled; done?.(); calendarSheet(r, done); };
  group(f("src"), "src", { single: true, onPick: (v) => put("/api/calendar/source", { method: "PUT", body: { source: v } }).catch(fail) });
  tap(q("save"), () => { if (!f("ical").value.trim()) throw new Error("Önce adresi yapıştırın."); return put("/api/calendar/ical", { method: "PUT", body: { url: f("ical").value } }); });
  if (q("del")) tapTwice(q("del"), () => put("/api/calendar/ical", { method: "PUT", body: { url: "" } }));
  tap(q("gin"), async () => { const d = await api("/api/calendar/google/start", { method: "POST" }); if (d.url) location.href = d.url; else toast(esc(d.message), false); });
  if (q("gout")) tapTwice(q("gout"), () => put("/api/calendar/google/disconnect", { method: "POST", body: { confirm: true } }));
  tap(q("test"), async () => {
    const d = await api("/api/calendar/today");
    f("out").innerHTML = d.events.length ? lines(d.events.map((e) => ({ icon: e.icon, text: `${e.time}  ${e.title}` })), "full-lines") : `<p class="muted">${esc(d.note || "Bugün etkinlik yok.")}</p>`;
  });
}

function dataSheet() {
  const b = openSheet("Verilerim", `<p>Gardırop, fotoğraflar, geçmiş, öğrenilenler ve takvim bağlantısı kalıcı olarak silinir. Geri alınamaz.</p>
    ${toggle("sure", "Bunu anladım", false)}<button class="pill danger wide" data-a="del" disabled>Tüm verilerimi sil</button>`);
  const del = b.querySelector("[data-a=del]");
  F(b)("sure").addEventListener("change", (e) => (del.disabled = !e.target.checked));
  tapTwice(del, async () => {
    say(await api("/api/account/delete-data", { method: "POST", body: { confirm: true } }));
    await forgetPictures();
    meta = await api("/api/meta"); wardrobe = null; skies.clear(); resetDay();
    closeSheet(); await showTab("bugun");
  });
}

// ================================================================== sekmeler, giriş, açılış
const PAGES = { bugun: () => home("up"), gardirop: () => wardrobePage("up"), gecmis: () => historyPage("up"), ayarlar: () => settingsPage("up") };
const nav = $("nav");
const wide = matchMedia("(min-width: 900px)");
function markNav() {
  const all = [...nav.querySelectorAll("button")], at = all.findIndex((b) => b.classList.contains("on")), m = nav.querySelector(".nav-mark");
  if (at < 0 || nav.hidden) return;
  const b = all[at];
  // Telefonda etiket açılırken genişlik değişir; işaret ara değeri değil son hâli hedefler.
  const w = wide.matches ? b.offsetWidth : 64 + Math.min(90, b.querySelector("span").scrollWidth), x = wide.matches ? b.offsetLeft : 5 + at * 56;
  m.style.width = w + "px";
  m.style.transform = `translateX(${x}px)`;
}
addEventListener("resize", markNav);
document.fonts?.addEventListener("loadingdone", markNav);
nav.querySelectorAll("button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
async function showTab(name) {
  tab = name;
  nav.querySelectorAll("button").forEach((b) => { b.classList.toggle("on", b.dataset.tab === name); b.toggleAttribute("aria-current", b.dataset.tab === name); });
  markNav();
  try { await PAGES[name](); } catch (err) { fail(err); }
}
$("brand").addEventListener("click", () => { if (meta) showTab("bugun"); });
$("quick-add").addEventListener("click", () => addFlow());

function chrome(on) { nav.hidden = !on; $("quick-add").hidden = !on; }

function showLogin() {
  if (view.querySelector("[data-f=login]:not(.leaving *)")) return;
  meta = null; wardrobe = null; chrome(false); closeSheet();
  const s = go(`${word("Kombin")}
    <div class="step-body rise" style="justify-content:center;max-width:440px"><h1>Dolabınıza<br>hoş geldiniz</h1>
      <form class="stack" data-f="login" autocomplete="on">
        <label class="field">E-posta<input data-f="email" type="email" required autocomplete="email"></label>
        <label class="field">Şifre<input data-f="pass" type="password" required minlength="8" autocomplete="current-password"></label>
        <button class="pill dark wide" type="submit">Giriş yap</button>
        <button class="pill wide" type="button" data-a="new">Yeni hesap oluştur</button>
        <div class="center"><button class="text" type="button" data-a="lost">Şifremi unuttum</button></div>
      </form><p data-f="msg" role="status"></p></div>`, "up");
  const f = F(s), email = () => f("email").value.trim(), note = (t) => (f("msg").textContent = t);
  f("login").addEventListener("submit", async (e) => {
    e.preventDefault();
    const b = f("login").querySelector("[type=submit]");
    b.classList.add("busy");
    const { error } = await sb.auth.signInWithPassword({ email: email(), password: f("pass").value });
    b.classList.remove("busy");
    if (error) note(error.code === "email_not_confirmed" ? "Önce e-postanıza gelen onay bağlantısına tıklayın." : "Giriş yapılamadı. E-posta ya da şifre hatalı olabilir.");
  });
  tap(s.querySelector("[data-a=new]"), async () => {
    if (!f("login").reportValidity()) return;
    const { data, error } = await sb.auth.signUp({ email: email(), password: f("pass").value, options: { emailRedirectTo: location.origin } });
    if (error) note(error.status === 429 ? "Çok sık denendi, birkaç dakika sonra tekrar deneyin." : "Hesap oluşturulamadı. Bilgileri kontrol edin.");
    else if (!data.session) note("Hesap oluşturuldu. E-postanıza gelen en son onay bağlantısına tıklayın, sonra buradan giriş yapın.");
  });
  tap(s.querySelector("[data-a=lost]"), async () => {
    if (!email()) { note("Önce e-posta adresinizi yazın."); return; }
    await sb.auth.resetPasswordForEmail(email(), { redirectTo: location.origin });
    note("Bu e-posta kayıtlıysa şifre yenileme bağlantısı gönderildi.");
  });
}

function newPasswordSheet() {
  const b = openSheet("Yeni şifre", `<form class="stack" data-f="form"><label class="field">En az 8 karakter<input data-f="pw" type="password" required minlength="8" autocomplete="new-password"></label><button class="pill dark wide">Değiştir</button></form>`);
  F(b)("form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const { error } = await sb.auth.updateUser({ password: F(b)("pw").value });
    toast(error ? "Şifre değiştirilemedi." : "Şifreniz değiştirildi.", !error);
    if (!error) closeSheet();
  });
}

let starting = null;
const retryShown = () => Boolean(view.querySelector("[data-a=retry]"));       // ekranda zaten yazıyor; bildirim tekrarlamasın
function startApp() {
  return (starting ??= (async () => {
    // Sunucu yeni uyandıysa gardırobun gelmesi birkaç saniye sürer: boş ekran yerine bilgi ver.
    let hold = null;
    const slow = setTimeout(() => { hold = go(`${word("Kombin")}<div class="empty rise" role="status">${icon("coat-hanger", "float")}<h2>Gardırobunuz hazırlanıyor</h2><p class="muted">Birkaç saniye sürebilir.</p></div>`); }, 600);
    try { meta = await api("/api/meta"); }
    catch (err) {
      if (hold?.isConnected && !hold.classList.contains("leaving")) {
        const s = go(`${word("Kombin")}<div class="empty rise"><h2>Gardırobunuz açılamadı</h2><p class="muted">Bağlantınızı kontrol edip yeniden deneyin.</p><button class="pill dark" data-a="retry">Yeniden dene</button></div>`);
        tap(s.querySelector("[data-a=retry]"), () => startApp());
      }
      throw err;
    } finally { clearTimeout(slow); }
    resetDay();
    chrome(true);
    const q = new URLSearchParams(location.search), want = q.get("sekme");
    if (q.has("sekme") || q.has("takvim")) history.replaceState(null, "", "/");
    await showTab(PAGES[want] ? want : "bugun");
    if (q.get("takvim")) toast(esc(q.get("takvim")), true, 6000);
  })().finally(() => (starting = null)));
}

async function init() {
  cfg = await fetch("/api/config").then((r) => r.json());
  if (cfg.mode === "supabase") {
    const { createClient } = await import("https://cdn.jsdelivr.net/npm/@supabase/supabase-js@2/+esm");
    sb = createClient(cfg.supabase_url, cfg.supabase_anon_key);
    // Geri çağrı içinde doğrudan supabase çağrılmaz (kilitlenir); sıraya bırakılır.
    sb.auth.onAuthStateChange((event, session) => setTimeout(() => {
      if (event === "PASSWORD_RECOVERY") newPasswordSheet();
      if (event === "SIGNED_IN" && session && !meta) startApp().catch((err) => retryShown() || fail(err));
      if (event === "SIGNED_OUT") showLogin();
    }));
    const { data } = await sb.auth.getSession();
    if (!data.session) { showLogin(); return; }
  }
  if (!meta) await startApp();
}
init().catch(() => retryShown() || toast("Site açılamadı. Bağlantınızı kontrol edip sayfayı yenileyin.", false, 10000));
