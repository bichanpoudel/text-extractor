'use strict';
const $ = id => document.getElementById(id);
const send = (cmd, o) => window.ipc.postMessage(JSON.stringify({ cmd, ...o }));
const plural = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;
const words = t => (t.trim() ? t.trim().split(/\s+/).length : 0);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const ic = code => el('i', '', String.fromCharCode(code));

const S = { scripts: [], names: {}, packs: [], ready: [] };   // languages
let set = {};                          // saved settings
const DEFAULTS = { auto_extract: true, watch_clipboard: true, boxes: true, theme: 'system', script: 'AUTO', font_pt: 12 };
const opt = k => set[k] ?? DEFAULTS[k] ?? false;
const save = (k, v) => { set[k] = v; send('set', { key: k, value: v }); };

const files = new Map();               // id -> {id,name,path,page,w,h,state,result,error,card}
let current = null, anchor = null;     // ids
const selected = new Set();
let busy = false, engine = false, batch = [], doneCount = 0, pending = [];

// ---------------------------------------------------------------- small helpers
let toastTimer;
function toast(text, ms = 1900) {
  const t = $('toast'); t.textContent = text; t.classList.add('on');
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove('on'), ms);
}
let statusTimer;
function status(text, ms) {
  $('status').textContent = text; clearTimeout(statusTimer);
  if (ms) statusTimer = setTimeout(() => { $('status').textContent = ''; }, ms);
}
const dialogs = [];
/** Shows a dialog after the ones before it. Resolves to the text typed, true, or null when cancelled. */
function ask({ title, body, input, value = '', ok = 'OK', cancel }) {
  return new Promise(done => { dialogs.push({ title, body, input, value, ok, cancel, done }); if (dialogs.length === 1) nextDialog(); });
}
function nextDialog() {
  const q = dialogs[0]; if (!q) return;
  const d = $('dialog'), form = el('form'); form.method = 'dialog'; form.style.display = 'contents';
  form.append(el('h3', '', q.title), el('div', 'body', q.body));
  let field = null;
  if (q.input) {
    field = el(q.input === 'lines' ? 'textarea' : 'input'); if (q.input === 'password') field.type = 'password';
    field.value = q.value; field.setAttribute('aria-label', q.title); form.append(field);
  }
  const row = el('div', 'row'), good = el('button', 'primary', q.ok); good.value = 'ok';
  row.append(el('span', 'grow'));
  if (q.cancel) { const c = el('button', '', q.cancel); c.type = 'button'; c.onclick = () => d.close(''); row.append(c); }
  row.append(good); form.append(row); d.replaceChildren(form); d.returnValue = '';
  d.onclose = () => { dialogs.shift(); q.done(d.returnValue === 'ok' ? (field ? field.value : true) : null); nextDialog(); };
  d.showModal(); (field || good).focus();
}

let menuEl = null, menuOwner = null;
function closeMenu() { menuEl?.remove(); menuEl = null; menuOwner = null; }
/** items: '-' | {head} | {text, icon, key, on, keep, run}. `at` is a button or {x,y}. */
function menu(at, build) {
  if (menuEl && menuOwner === at) return closeMenu();
  closeMenu();
  const m = el('div', 'menu'); m.setAttribute('role', 'menu');
  const fill = () => m.replaceChildren(...build().map(x => {
    if (x === '-') return el('hr');
    if (x.head) return el('h4', '', x.head);
    const b = el('button', x.on ? 'on' : ''); b.setAttribute('role', x.on === undefined ? 'menuitem' : 'menuitemcheckbox');
    if (x.on !== undefined) b.setAttribute('aria-checked', x.on);
    b.append(x.on !== undefined ? ic(x.on ? 0xE73E : 0x20) : ic(x.icon || 0x20), el('span', '', x.text));
    if (x.key) b.append(el('kbd', '', x.key));
    b.onclick = () => { if (x.keep) { const i = [...m.children].indexOf(b); x.run(); fill(); m.children[i]?.focus(); } else { closeMenu(); x.run(); } };
    return b;
  }));
  fill(); document.body.append(m); menuEl = m; menuOwner = at;
  const r = at.getBoundingClientRect ? at.getBoundingClientRect() : { left: at.x, right: at.x, top: at.y, bottom: at.y - 4 };
  const w = m.offsetWidth, h = m.offsetHeight;
  m.style.left = Math.max(8, Math.min(r.left, innerWidth - w - 8)) + 'px';
  m.style.top = (r.bottom + 4 + h <= innerHeight - 8 ? r.bottom + 4 : Math.max(8, r.top - h - 4)) + 'px';
  m.querySelector('button')?.focus({ focusVisible: false });
}
addEventListener('pointerdown', e => { if (menuEl && !menuEl.contains(e.target) && !(menuOwner.contains?.(e.target))) closeMenu(); }, true);
addEventListener('blur', closeMenu); addEventListener('resize', closeMenu);

// ---------------------------------------------------------------- theme
const systemDark = matchMedia('(prefers-color-scheme: dark)');
const isDark = () => opt('theme') === 'system' ? systemDark.matches : opt('theme') === 'dark';
function applyTheme() {
  document.documentElement.dataset.theme = isDark() ? 'dark' : 'light';
  $('theme').firstChild.textContent = String.fromCharCode(isDark() ? 0xE706 : 0xE708);
}
systemDark.onchange = applyTheme;
const setTheme = t => { save('theme', t); applyTheme(); };
const toggleTheme = () => setTheme(isDark() ? 'light' : 'dark');

// ---------------------------------------------------------------- list of files
function cardStatus(e) {
  if (e.state === 'done') {
    const n = words(e.result.text);
    return n ? [`${plural(n, 'word')} · ${e.result.script}`, 'ok'] : [e.result.script === 'Blank page' ? 'Blank page' : 'No text found', 'warn'];
  }
  if (e.state === 'error') return ['Failed: ' + e.error, 'err'];
  if (e.state === 'working') return ['Reading…', 'accent'];
  if (e.state === 'queued') return ['Waiting…', 'muted'];
  if (e.state === 'loading') return ['Loading…', 'faint'];
  return [(e.w ? `${e.w} × ${e.h} · ` : '') + 'not read yet', 'faint'];
}
function paint(e) {
  const [t, c] = cardStatus(e), s = e.card.querySelector('small');
  s.firstChild.textContent = t; s.style.setProperty('--c', `var(--${c})`);
  e.card.classList.toggle('working', e.state === 'working'); e.card.classList.toggle('err', c === 'err');
  e.card.title = (e.path || e.name) + (e.error ? '\n' + e.error : '');
}
function makeCard(e) {
  const c = el('div', 'card'), pic = el('div', 'pic'), txt = el('div'), name = el('b'), sm = el('small');
  c.setAttribute('role', 'option'); c.dataset.id = e.id;
  const cut = Math.max(e.name.length - 9, Math.ceil(e.name.length / 2));      // the ending stays visible
  name.append(el('span', '', e.name.slice(0, cut)), el('span', '', e.name.slice(cut)));
  sm.append(el('span')); txt.append(name, sm); c.append(pic, txt); e.card = c; paint(e); return c;
}
function showThumb(e) {
  const im = el('img'); im.src = `/thumb/${e.id}`; im.alt = ''; im.loading = 'lazy'; e.card.firstChild.replaceChildren(im);
}
const ordered = () => [...files.values()];
function countFiles() {
  const n = files.size, d = ordered().filter(e => e.state === 'done').length;
  $('files').textContent = n ? `FILES  ·  ${d}/${n} read` : 'FILES';
}
function paintSelection() {
  for (const e of files.values()) {
    e.card.classList.toggle('sel', selected.has(e.id)); e.card.classList.toggle('cur', e.id === current);
    e.card.setAttribute('aria-selected', selected.has(e.id));
  }
}
function choose(id, mode) {
  if (mode === 'range' && files.has(anchor)) {
    const ids = [...files.keys()], [a, b] = [ids.indexOf(anchor), ids.indexOf(id)].sort((x, y) => x - y);
    selected.clear(); ids.slice(a, b + 1).forEach(i => selected.add(i));
  } else if (mode === 'toggle') {
    selected.has(id) && selected.size > 1 ? selected.delete(id) : selected.add(id); anchor = id;
  } else { selected.clear(); if (id != null) selected.add(id); anchor = id; }
  const changed = current !== id; current = id; paintSelection();
  files.get(id)?.card.scrollIntoView({ block: 'nearest' });
  if (changed) showCurrent();
}
const cur = () => files.get(current);
function showCurrent() { showImage(); showText(); }
const what = ids => {
  const kinds = new Set(ids.filter(i => files.has(i)).map(i => files.get(i).page != null));
  return plural(ids.length, kinds.size > 1 ? 'item' : kinds.has(true) ? 'page' : 'image');
};
function added(m) {
  const ids = [], frag = document.createDocumentFragment();
  for (const it of m.items) {
    if (files.has(it.id)) continue;
    const e = { ...it, state: it.w ? 'new' : 'loading' };
    files.set(e.id, e); frag.append(makeCard(e)); ids.push(e.id);
    if (it.w) showThumb(e);
  }
  $('list').append(frag);
  if (m.skipped) toast(`Skipped ${plural(m.skipped, 'file')} that ${m.skipped > 1 ? 'are' : 'is'} not an image or PDF.`, 2600);
  else if (!ids.length && m.dup != null && files.has(m.dup)) { choose(m.dup); toast('Already in the list.'); }
  if (!ids.length) return;
  countFiles(); choose(m.select ?? ids[ids.length - 1]);
  if (!opt('auto_extract')) return toast(`Added ${what(ids)}. Click “Extract all” when ready.`, 2600);
  if (!m.skipped) toast(`Added ${what(ids)}, reading…`);
  if (busy || !engine) { ids.forEach(i => { const e = files.get(i); e.state = 'queued'; paint(e); }); pending.push(...ids); showText(); }
  else start(ids);
}
function remove(ids) {
  const asked = ids.length; ids = ids.filter(i => files.has(i) && files.get(i).state !== 'working');
  if (!ids.length) return asked ? toast('This file is being read. Press Stop first.') : undefined;
  const all = [...files.keys()], row = Math.min(...ids.map(i => all.indexOf(i)));
  for (const i of ids) { files.get(i).card.remove(); files.delete(i); selected.delete(i); }
  pending = pending.filter(i => files.has(i)); send('remove', { ids });
  const left = [...files.keys()]; countFiles();
  choose(left.length ? left[Math.min(row, left.length - 1)] : null);
  if (!left.length) showCurrent();
}
function clearAll() {
  if (!files.size) return;
  if (busy) send('stop');
  const ids = [...files.keys()]; files.clear(); selected.clear(); pending = []; $('list').replaceChildren(); send('remove', { ids });
  current = anchor = null; countFiles(); showCurrent(); toast('Cleared, memory freed.');
}
$('list').onpointerdown = e => {
  const c = e.target.closest('.card'); if (!c) return;
  const id = +c.dataset.id;
  if (e.button === 2) { if (!selected.has(id)) choose(id); else if (current !== id) { current = id; paintSelection(); showCurrent(); } }
  else choose(id, e.shiftKey ? 'range' : e.ctrlKey ? 'toggle' : '');
};
$('list').onkeydown = e => {
  const ids = [...files.keys()], i = ids.indexOf(current);
  const to = { ArrowDown: i + 1, ArrowUp: i - 1, Home: 0, End: ids.length - 1, PageDown: i + 8, PageUp: i - 8 }[e.key];
  if (to !== undefined && ids.length) { choose(ids[Math.max(0, Math.min(ids.length - 1, to))], ''); e.preventDefault(); }
  else if (e.key === 'Delete') remove([...selected]);
  else if (e.ctrlKey && e.key === 'a') { ids.forEach(x => selected.add(x)); paintSelection(); e.preventDefault(); }
};
$('list').oncontextmenu = e => {
  e.preventDefault(); const f = cur(); if (!f || !e.target.closest('.card')) return;
  menu({ x: e.clientX, y: e.clientY }, () => [
    { text: 'Extract text', icon: 0xE768, run: runSelected }, { text: 'Copy text', icon: 0xE8C8, run: copyText },
    { text: 'Copy the image', icon: 0xE91B, run: copyImage },
    ...(f.page != null ? [{ text: 'Copy text of the whole PDF', icon: 0xE8C8, run: copyPdf }, { text: 'Select all pages of this PDF', run: () => { pdfPages().forEach(x => selected.add(x.id)); paintSelection(); } }] : []),
    ...(f.path ? [{ text: 'Show in folder', icon: 0xE838, run: () => send('reveal', { id: f.id }) }] : []),
    '-', { text: 'Remove', icon: 0xE74D, run: () => remove([...selected]) }]);
};

// ---------------------------------------------------------------- picture viewer
const V = { k: 1, x: 0, y: 0, w: 0, h: 0, fit: true, id: null };
const view = $('view'), stage = $('stage'), picture = $('picture');
const place = () => { stage.style.transform = `translate(${V.x}px,${V.y}px) scale(${V.k})`; };
function fit() {
  if (!V.w) return;
  V.fit = true; V.k = Math.min(1, view.clientWidth / (V.w + 24), view.clientHeight / (V.h + 24));
  V.x = (view.clientWidth - V.w * V.k) / 2; V.y = (view.clientHeight - V.h * V.k) / 2; place();
}
function zoom(f, cx = view.clientWidth / 2, cy = view.clientHeight / 2) {
  if (!V.w) return;
  const k = Math.max(0.02, Math.min(20, V.k * f)); V.fit = false;
  V.x = cx - (cx - V.x) * k / V.k; V.y = cy - (cy - V.y) * k / V.k; V.k = k; place();
}
function showImage() {
  const e = cur(); V.id = e?.id ?? null; V.w = 0;
  stage.hidden = $('zoombar').hidden = true; $('hint').textContent = 'Drop images, PDFs or folders here';
  $('empty').hidden = !!e; picture.removeAttribute('src');
  if (e) picture.src = `/img/${e.id}`;
}
picture.onload = () => {
  V.w = picture.naturalWidth; V.h = picture.naturalHeight; V.fit = true;
  stage.hidden = $('zoombar').hidden = false; $('empty').hidden = true; $('boxes').setAttribute('viewBox', `0 0 ${V.w} ${V.h}`);
  showBoxes(); fit();
};
picture.onerror = () => { if (cur()) { $('empty').hidden = false; $('hint').textContent = 'Could not open this file' + (cur().error ? `: ${cur().error}` : ''); } };
function showBoxes() {
  const on = opt('boxes'), r = cur()?.result; $('showboxes').classList.toggle('on', on); $('showboxes').setAttribute('aria-pressed', on);
  $('boxes').replaceChildren(...(on && r ? r.boxes.map((b, i) => {
    const p = document.createElementNS('http://www.w3.org/2000/svg', 'polygon'); p.setAttribute('points', b.box.map(q => q.join()).join(' '));
    if (b.conf < 0.4) p.setAttribute('class', 'low');
    p.dataset.i = i; const t = document.createElementNS('http://www.w3.org/2000/svg', 'title');
    t.textContent = `${b.text}\n(${b.conf < 1 ? `confidence ${Math.round(b.conf * 100)}% · ` : ''}click to copy)`; p.append(t); return p;
  }) : []));
}
view.addEventListener('wheel', e => { if (V.w) { const r = view.getBoundingClientRect(); zoom(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX - r.left, e.clientY - r.top); } }, { passive: true });
view.onpointerdown = e => {
  if (e.button || !V.w || e.target.closest('#zoombar')) return;
  const from = { x: e.clientX, y: e.clientY, vx: V.x, vy: V.y }, box = e.target.closest('polygon'); let moved = false;
  view.setPointerCapture(e.pointerId);
  view.onpointermove = m => {
    const dx = m.clientX - from.x, dy = m.clientY - from.y; if (!moved && Math.hypot(dx, dy) < 4) return;
    moved = true; view.classList.add('pan'); V.fit = false; V.x = from.vx + dx; V.y = from.vy + dy; place();
  };
  view.onpointerup = view.onpointercancel = () => {
    view.onpointermove = view.onpointerup = view.onpointercancel = null; view.classList.remove('pan');
    if (box && !moved) { const t = cur().result.boxes[box.dataset.i].text; copy(t, `“${t.length < 40 ? t : t.slice(0, 38) + '…'}”`); }
  };
};
new ResizeObserver(() => { if (V.fit) fit(); }).observe(view);
const toggleBoxes = () => { save('boxes', !opt('boxes')); showBoxes(); };

// ---------------------------------------------------------------- text
const text = $('text');
function showText() {
  const e = cur(), info = $('info'); info.replaceChildren(); text.value = '';
  if (!e) { /* nothing selected */ }
  else if (e.state === 'error') { const s = el('span', '', 'Error: ' + e.error); s.style.color = 'var(--err)'; info.append(s); }
  else if (e.state === 'queued' || e.state === 'working') info.textContent = e.state === 'working' ? 'Reading…' : 'Waiting in line…';
  else if (e.result) {
    const r = e.result; text.value = r.text;
    if (r.boxes.length) {
      const c = el('span', '', `${Math.round(r.confidence * 100)}% confidence`);
      c.style.color = `var(--${r.confidence >= .6 ? 'ok' : r.confidence >= .35 ? 'warn' : 'err'})`;
      info.append(r.auto ? 'Detected ' : '', el('b', '', r.script), '  ·  ', c, `  ·  ${plural(r.boxes.length, 'piece')}  ·  ${r.seconds.toFixed(2)}s`);
    } else info.textContent = 'No text found here.';
  } else info.textContent = 'Not read yet. Click “Extract”.';
  countText();
}
const selection = () => text.value.slice(text.selectionStart, text.selectionEnd);
let flashing = 0;
function copyLabel() { if (!flashing) $('copy').lastChild.textContent = selection() ? 'Copy selection' : 'Copy'; }
function countText() {
  const t = text.value; $('count').textContent = t ? `${plural(words(t), 'word')} · ${plural([...t].length, 'character')} · ${plural(t.split('\n').length, 'line')}` : ''; copyLabel();
}
text.oninput = () => { const e = cur(); if (e?.result) { e.result.text = text.value; paint(e); } countText(); };
document.addEventListener('selectionchange', copyLabel);
function fontStep(d) { save('font_pt', Math.max(8, Math.min(32, opt('font_pt') + d))); applyFont(); }
const applyFont = () => text.style.setProperty('--pt', opt('font_pt'));

// ---------------------------------------------------------------- copy and save
function copy(t, name) { if (!t.trim()) return toast('Nothing to copy yet.'); send('copy_text', { text: t, note: `✓  Copied ${name}` }); }
const nWords = t => plural(words(t), 'word');
function copyText() {
  const s = selection(); if (s) return copy(s, `selection · ${nWords(s)}`);
  copy(text.value, `text · ${nWords(text.value)}`);
  if (text.value.trim() && !flashing) { flashing = 1; $('copy').lastChild.textContent = 'Copied ✓'; setTimeout(() => { flashing = 0; copyLabel(); }, 1200); }
}
const doneFiles = () => ordered().filter(e => e.result?.text.trim());
const allText = list => list.map(e => `===== ${e.name} =====\n${e.result.text}`).join('\n\n');
const pagesOf = path => ordered().filter(e => e.path === path && e.page != null).sort((a, b) => a.page - b.page);
function pdfPages() { const e = cur(); if (e?.page == null) { toast('Select a PDF page first.'); return []; } return pagesOf(e.path); }
const joinPages = list => list.map(e => e.result?.text.trim()).filter(Boolean).join('\n\n');
const readOf = p => `${p.filter(e => e.result).length} of ${p.length}`;
function copyPdf() { const p = pdfPages(); if (p.length) copy(joinPages(p), `${readOf(p)} PDF pages`); }
const copyImage = () => { if (cur()) send('copy_image', { id: current }); };
function copyJson() {
  const list = (selected.size ? ordered().filter(e => selected.has(e.id)) : doneFiles()).filter(e => e.result), r3 = x => Math.round(x * 1000) / 1000;
  const out = list.map(e => ({ image: e.path || e.name, ...(e.page != null ? { page: e.page + 1 } : {}), language: e.result.script, confidence: r3(e.result.confidence), text: e.result.text,
    items: e.result.boxes.map(b => ({ text: b.text, confidence: r3(b.conf), box: b.box.map(p => p.map(Math.round)) })) }));
  copy(out.length ? JSON.stringify(out.length === 1 ? out[0] : out, null, 2) : '', `JSON for ${plural(out.length, 'image')}`);
}
const stem = n => n.replace(/\.[^.\\/]+$/, '');
const lastName = p => p.split(/[\\/]/).pop();
function saveText() {
  if (!text.value) return toast('Nothing to save yet.');
  const e = cur(); let base = e ? (e.path ? stem(e.path) : e.name) : 'text'; if (e?.page != null) base += ` - page ${e.page + 1}`;
  send('save', { name: base + '.txt', text: text.value, note: 'Saved' });
}
function savePdf() {
  const p = pdfPages(); if (!p.length) return; const t = joinPages(p); if (!t) return toast('Nothing to save yet.');
  send('save', { name: stem(p[0].path) + '.txt', text: t, note: `Saved ${readOf(p)} pages` });
}
function saveAll(one) {
  const list = doneFiles(); if (!list.length) return toast('Nothing to save yet.');
  if (one) return send('save', { name: 'all_text.txt', text: allText(list), note: 'Saved' });
  const seen = new Set(), out = [];
  for (const e of list) {
    if (e.page != null) { if (seen.has(e.path)) continue; seen.add(e.path); }
    out.push({ name: e.path ? stem(lastName(e.path)) : e.name, text: e.page != null ? joinPages(pagesOf(e.path)) : e.result.text });
  }
  send('save_many', { files: out });
}

// ---------------------------------------------------------------- languages
const short = n => n.split(' (')[0];
const scriptOf = () => S.scripts.find(s => s.name === opt('script'));
const chosenLangs = s => { const v = (set['langs/' + s.name] || []).filter(l => s.langs.includes(l)); return set['langs/' + s.name] ? v : s.default; };
const packFor = (s, langs) => langs.length === 1 && langs[0] === 'en' ? 'english_g2' : s.pack;
const packOf = k => S.packs.find(p => p.key === k);
function showScript() {
  const s = scriptOf(); $('script').firstChild.textContent = s ? s.name : 'Auto-detect language';
  $('script').title = s ? 'Language / writing system of the text' : `Tries every installed language: ${S.ready.map(short).join(', ') || 'none installed'}`;
  $('langs').hidden = !s; if (!s) return;
  const n = chosenLangs(s).map(l => S.names[l] || l); $('langs').firstChild.textContent = n.length > 2 ? `${n.slice(0, 2).join(', ')} +${n.length - 2}` : n.join(', ') || 'Choose languages';
}
$('script').onclick = () => menu($('script'), () => [
  { text: `Auto-detect language  (${S.ready.map(short).join(', ') || 'none installed'})`, on: !scriptOf(), run: () => { save('script', 'AUTO'); showScript(); } }, '-',
  ...S.scripts.map(s => ({ text: s.name, key: S.ready.includes(s.name) ? '' : 'not downloaded', on: s.name === opt('script'), run: () => { save('script', s.name); showScript(); } }))]);
$('langs').onclick = () => { const s = scriptOf(); if (s) menu($('langs'), () => s.langs.map(l => ({
  text: S.names[l] || l, on: chosenLangs(s).includes(l), keep: true,
  run: () => { const c = chosenLangs(s); save('langs/' + s.name, c.includes(l) ? c.filter(x => x !== l) : [...c, l]); showScript(); } }))); };
function openLanguages() { if (!$('languages').open) $('languages').showModal(); }
function paintPacks() {
  const top = $('packs').scrollTop;
  $('packs').replaceChildren(...S.packs.filter(p => p.key !== 'craft').map(p => {
    const row = el('div', 'pack'), t = el('div'), st = el('span'), b = el('button', '', ''); row.dataset.key = p.key;
    t.append(el('b', '', p.title), el('small', '', p.detail));
    if (p.active) { const g = el('progress'); st.append(g, el('small', '', 'Starting…')); b.textContent = 'Cancel'; b.onclick = () => { b.disabled = true; send('lang_cancel', { key: p.key }); }; }
    else if (p.installed) {
      st.className = 'ok'; st.textContent = p.builtin ? '✓ Built in' : '✓ Installed'; b.textContent = 'Delete'; b.hidden = p.builtin;
      b.onclick = async () => { if (await ask({ title: 'Delete language', body: `Delete the ${p.title} model? You can download it again later.`, ok: 'Delete', cancel: 'Keep' })) send('lang_delete', { key: p.key }); };
    } else { st.textContent = 'Not downloaded'; b.textContent = 'Download'; b.onclick = () => send('lang_download', { key: p.key }); }
    row.append(t, el('span', '', p.builtin ? '' : `~${Math.round(p.mb)} MB`), st, b); return row;
  }));
  $('packs').scrollTop = top;
}

// ---------------------------------------------------------------- reading
function setBusy(b, t = '') {
  busy = b; for (const i of ['run', 'runall', 'script', 'langs']) $(i).disabled = b;
  $('stop').hidden = !(b && engine); $('busy').hidden = !b; $('busy').lastChild.textContent = t;
  $('progress').hidden = !b; if (!engine) $('progress').removeAttribute('value');
}
let waiting = null;                    // files to read once their language is downloaded
async function start(ids) {
  if (busy || !engine) return;
  ids = ids.filter(i => files.has(i)); if (!ids.length) return toast('Add an image or PDF first.');
  const s = scriptOf(), langs = s ? chosenLangs(s) : [];
  const giveUp = () => ids.forEach(i => { const e = files.get(i); if (e?.state === 'queued') { e.state = 'new'; paint(e); } });
  if (s && !langs.length) { giveUp(); showText(); return ask({ title: 'Choose a language', body: 'Select at least one language.' }); }
  const need = s && packOf(packFor(s, langs));
  if (need && !need.installed) {
    giveUp(); showText();
    waiting = { key: need.key, ids };
    if (need.active) return openLanguages();
    if (await ask({ title: 'Language not downloaded', body: `This needs the “${need.title}” model (~${Math.round(need.mb)} MB).\n\nDownload it now?`, ok: 'Download', cancel: 'Not now' })) { send('lang_download', { key: need.key }); openLanguages(); } else waiting = null;
    return;
  }
  ids.forEach(i => { const e = files.get(i); e.state = 'queued'; e.error = null; paint(e); });
  batch = ids; doneCount = 0; setBusy(true, 'Reading text…'); $('progress').max = ids.length; $('progress').value = 0;
  send('extract', { ids, script: s ? s.name : 'AUTO', langs, options: { paragraph: opt('paragraph'), best: opt('best'), rotated: opt('rotated'), pdf_ocr: opt('pdf_ocr') } });
  showText();
}
const runSelected = () => start([...files.keys()].filter(i => selected.has(i)));
const runAll = () => { const all = [...files.keys()], todo = all.filter(i => files.get(i).state !== 'done'); start(todo.length ? todo : all); };
function stop() { send('stop'); pending.forEach(i => { const e = files.get(i); if (e?.state === 'queued') { e.state = 'new'; paint(e); } }); pending = []; }
function tick(id) {
  $('progress').value = ++doneCount; countFiles(); const e = files.get(id); if (!e) return;
  paint(e); if (id === current) { showBoxes(); showText(); }
}
function finished() {
  for (const e of files.values()) if ((e.state === 'queued' || e.state === 'working') && !pending.includes(e.id)) { e.state = e.result ? 'done' : 'new'; paint(e); }
  setBusy(false); countFiles();
  const list = batch.filter(i => files.has(i)).map(i => files.get(i)), ok = list.filter(e => e.state === 'done' && e.result), bad = list.filter(e => e.state === 'error').length;
  const n = ok.reduce((a, e) => a + words(e.result.text), 0); let msg = `Done: ${plural(n, 'word')} from ${what(ok.map(e => e.id))}`;
  if (bad) msg += `, ${bad} failed`;
  if (opt('autocopy') && n) { send('copy_text', { text: ok.length === 1 ? ok[0].result.text : allText(ok), note: '' }); msg += ' · copied'; }
  if (list.length) { toast(msg, 2300); status(msg + '.', 6000); }
  showText(); const next = pending; pending = []; if (next.length) start(next);
}

// ---------------------------------------------------------------- Google Drive
async function driveDialog(value) {
  const t = await ask({ title: 'Google Drive link', body: 'Paste one or more Google Drive links (files, Docs, Sheets, Slides or folders).\nThey must be shared as “Anyone with the link”.', input: 'lines', value, ok: 'Get files', cancel: 'Cancel' });
  if (t?.trim()) send('drive', { text: t });
}
function driveProgress(m) {
  let d = $('drivebox');
  if (m.done === undefined) return d?.remove();
  if (!d) {
    d = el('div', 'menu'); d.id = 'drivebox'; d.style.cssText = 'right:16px;bottom:42px;width:340px;padding:14px;display:grid;gap:9px';
    const b = el('button', '', 'Cancel'); b.style.cssText = 'justify-content:center;border:1px solid var(--border2)'; b.onclick = () => send('drive_cancel');
    const p = el('progress'); p.style.width = '100%'; d.append(el('b', '', 'Google Drive'), el('span', 'muted'), p, b); document.body.append(d);
  }
  const mb = x => (x / 1e6).toFixed(1); const [, s, p] = d.children; s.style.overflowWrap = 'anywhere';
  s.textContent = m.text + (m.done ? `  (${mb(m.done)}${m.total ? ` / ${mb(m.total)}` : ''} MB)` : '');
  if (m.total) { p.max = m.total; p.value = m.done; } else p.removeAttribute('value');
}

// ---------------------------------------------------------------- events from the program
const on = {
  init(m) {
    set = m.settings; S.scripts = m.scripts; S.names = m.names; applyTheme(); applyFont(); hint(); showScript();
    for (const s of ['left', 'right']) if (set['w_' + s]) document.documentElement.style.setProperty('--' + s, set['w_' + s] + 'px');
    if (!engine) setBusy(true, 'Starting GPU engine…');
  },
  packs(m) {
    S.packs = m.packs; S.ready = m.ready; showScript(); paintPacks();
    if (!waiting || !packOf(waiting.key)?.installed) return;
    const ids = waiting.ids.filter(i => files.has(i)); waiting = null; if (!ids.length) return;
    $('languages').close();
    if (busy) { ids.forEach(i => { const e = files.get(i); if (e.state !== 'working') { e.state = 'queued'; paint(e); } }); pending.push(...ids); } else start(ids);
  },
  pack_progress(m) {
    const st = document.querySelector(`.pack[data-key="${m.key}"] span:nth-child(3)`), p = st?.querySelector('progress'); if (!p) return;
    p.max = m.total; p.value = m.done; st.lastChild.textContent = m.done >= m.total ? 'Preparing…' : `${Math.round(m.done / 1e6)} / ${Math.round(m.total / 1e6)} MB`;
  },
  device(m) {
    const c = $('device'); c.className = 'chip ' + (m.gpu ? 'ok' : 'warn'); c.title = m.name;
    c.textContent = '●\u2002' + (m.gpu ? 'GPU · ' + m.name.replace('NVIDIA ', '').replace('GeForce ', '').replace(' GPU', '') : 'CPU mode (slower)'); if (!m.gpu) c.title = 'No graphics card is usable right now, so the processor does the reading.';
    if (engine) return;
    engine = true;
    setBusy(false); status('Ready. Drop, paste or add images.', 5000); const p = pending; pending = []; if (p.length) start(p);
  },
  engine_error(m) { setBusy(false); $('device').textContent = '●\u2002Engine error'; ask({ title: 'The reading engine did not start', body: m.text }); },
  added,
  thumb(m) {
    const e = files.get(m.id); if (!e) return;
    if (m.error) { if (e.state === 'loading' || e.state === 'new') { e.state = 'error'; e.error = m.error; if (e.id === current) showText(); } }
    else { e.w = m.w; e.h = m.h; if (e.state === 'loading') e.state = 'new'; showThumb(e); }
    paint(e); countFiles();
  },
  status(m) { status(m.text, busy ? 0 : 8000); if (busy) $('busy').lastChild.textContent = m.text; },
  started(m) { const e = files.get(m.id); if (e) { e.state = 'working'; paint(e); if (e.id === current) showText(); } },
  done(m) { const e = files.get(m.id); if (e) { e.result = m.result; e.error = null; e.state = 'done'; } tick(m.id); },
  failed(m) { const e = files.get(m.id); if (e) { e.error = m.error; e.state = 'error'; } tick(m.id); },
  finished,
  toast(m) { toast(m.text, 2300); },
  copied(m) { if (m.note) toast(m.note); },
  alert(m) { ask({ title: m.title, body: m.text }); },
  async password(m) {
    const p = await ask({ title: 'PDF password', body: m.again ? `That password did not work for “${m.name}”. Try again:` : `“${m.name}” is protected. Enter its password:`, input: 'password', ok: 'Open', cancel: 'Skip' });
    if (p != null) send('pdf_password', { path: m.path, password: p });
  },
  paste_text(m) { text.focus(); document.execCommand('insertText', false, m.text); },
  drive_dialog(m) { driveDialog(m.text); },
  drive_links(m) { send('drive', { text: m.text }); },
  drive: driveProgress,
  drag(m) { $('overlay').hidden = !m.n; $('overlay').querySelector('b').textContent = `Drop to add ${m.n > 1 ? m.n + ' items' : 'file'}`; },
};
window.ev = m => on[m.t]?.(m);

// ---------------------------------------------------------------- buttons, menus, keys
const hint = () => { $('hint2').textContent = opt('auto_extract') ? 'Text is extracted automatically. Drop more any time.' : 'Then click “Extract all”.'; };
const check = (k, label, after) => ({ text: label, on: !!opt(k), keep: true, run: () => { save(k, !opt(k)); after?.(); } });
const reread = () => { if (ordered().some(e => e.result)) toast('Options changed. Select images and click Extract to re-read them.', 3500); };
const openDrive = () => send('clip_links');
$('options').onclick = () => menu($('options'), () => [
  { text: 'Add Google Drive link…', icon: 0xE71B, key: 'Ctrl+L', run: openDrive },
  { head: 'Automatic' }, check('auto_extract', 'Extract text as soon as files are added', hint), check('watch_clipboard', 'Add images copied to the clipboard (screenshots)'), check('autocopy', 'Copy the text to the clipboard when done'),
  { head: 'Reading' }, check('paragraph', 'Merge lines into paragraphs', reread), check('best', 'Best quality (slower, more accurate)', reread), check('rotated', 'Detect rotated / upside-down text', reread), check('pdf_ocr', 'PDF: ignore built-in text, read pages as pictures', reread),
  { head: 'Display' }, { ...check('boxes', 'Show text boxes on the image'), run: toggleBoxes },
  ...[['system', 'Theme: match Windows'], ['light', 'Theme: light'], ['dark', 'Theme: dark']].map(([k, t]) => ({ text: t, on: opt('theme') === k, keep: true, run: () => setTheme(k) })),
  '-', { text: 'Languages…', icon: 0xE774, run: openLanguages }, { text: 'Open languages folder', icon: 0xE838, run: () => send('open_models') }]);
$('copymore').onclick = () => menu($('copymore'), () => [
  { text: 'Copy text', icon: 0xE8C8, key: 'Ctrl+Shift+C', run: copyText },
  { text: 'Copy as one line', run: () => copy(text.value.trim().split(/\s+/).join(' '), 'as one line') },
  { text: 'Copy without empty lines', run: () => copy(text.value.split('\n').filter(l => l.trim()).join('\n'), 'text') }, '-',
  { text: 'Copy text of the whole PDF', run: copyPdf }, { text: 'Copy text of all files', run: () => copy(allText(doneFiles()), plural(doneFiles().length, 'file')) },
  { text: 'Copy all as Markdown', run: () => copy(doneFiles().map(e => `## ${e.name}\n\n${e.result.text.trim()}`).join('\n\n'), `${plural(doneFiles().length, 'file')} as Markdown`) },
  { text: 'Copy as JSON (text, boxes, confidence)', run: copyJson }, '-', { text: 'Copy the image', icon: 0xE91B, run: copyImage }]);
$('savemore').onclick = () => menu($('savemore'), () => [
  { text: 'Save all as one file…', icon: 0xE74E, run: () => saveAll(true) }, { text: 'Save the whole PDF as one .txt…', run: savePdf }, { text: 'Save each file as its own .txt…', run: () => saveAll(false) }]);
const addFiles = () => send('add_dialog'), paste = () => send('paste', { in_text: document.activeElement === text }), capture = () => send('capture');
for (const [id, f] of Object.entries({ add: addFiles, empty: addFiles, paste: () => send('paste', {}), drive: openDrive, capture, manage: openLanguages, stop, runall: runAll, run: runSelected, theme: toggleTheme,
  remove: () => remove([...selected]), clear: clearAll, showboxes: toggleBoxes, zoomin: () => zoom(1.25), zoomout: () => zoom(1 / 1.25), fit, smaller: () => fontStep(-1), larger: () => fontStep(1), copy: copyText, save: saveText })) $(id).onclick = f;
$('copy').onpointerdown = e => e.preventDefault();          // keeps the text selection
$('langclose').onclick = () => $('languages').close();
addEventListener('keydown', e => {
  if (menuEl) {
    const b = [...menuEl.querySelectorAll('button')], i = b.indexOf(document.activeElement);
    if (e.key === 'Escape' || e.key === 'Tab') { const o = menuOwner; closeMenu(); o.focus?.(); e.preventDefault(); }
    else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { b[(i + (e.key === 'ArrowDown' ? 1 : -1) + b.length) % b.length]?.focus(); e.preventDefault(); }
    return;
  }
  if (document.querySelector('dialog[open]')) return;       // dialogs keep their own keys
  if (!e.ctrlKey || e.altKey) return;
  const f = { 'v': paste, 'o': addFiles, 'l': openDrive, 'S': capture, 's': saveText, 'C': copyText, 'enter': runSelected, 'ENTER': runAll, '0': fit, 't': toggleTheme, '=': () => zoom(1.25), '+': () => zoom(1.25), '-': () => zoom(1 / 1.25), '_': () => zoom(1 / 1.25) }
    [e.shiftKey ? e.key.toUpperCase() : e.key.toLowerCase()];
  if (f) { e.preventDefault(); f(); }
});
addEventListener('contextmenu', e => { if (!e.target.closest('textarea,input')) e.preventDefault(); });
for (const g of document.querySelectorAll('.grip')) g.onpointerdown = e => {
  const side = g.dataset.side, p = $(side), w = p.offsetWidth, x = e.clientX; g.setPointerCapture(e.pointerId); g.classList.add('on');
  g.onpointermove = m => document.documentElement.style.setProperty('--' + side, Math.max(side === 'left' ? 200 : 300, Math.min(innerWidth * .45, w + (m.clientX - x) * (side === 'left' ? 1 : -1))) + 'px');
  g.onpointerup = () => { g.onpointermove = g.onpointerup = null; g.classList.remove('on'); save('w_' + side, p.offsetWidth); };
};
applyTheme(); hint(); setBusy(true, 'Starting…'); send('ready');
