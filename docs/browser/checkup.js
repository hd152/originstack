// The picture check-up in the browser: the page. The measuring runs in checkup-worker.js.
const $ = (id) => document.getElementById(id);
const T = JSON.parse($('i18n').textContent);        // the translated pages carry their own copy
const say = (key, values = {}) => T[key].replace(/\{(\w+)\}/g, (_, k) => values[k]);
const EXT = /\.(jpe?g|png|webp|bmp|fits?|fts|fz|tiff?|xisf)$/i;

let worker = null;
let file = null;
let busy = false;
let reportUrl = null;

function status(text) { $('status').textContent = text; }

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text) e.textContent = text;
  return e;
}

function figure(p) {
  const f = el('figure');
  const img = el('img');
  img.src = p.src;
  img.alt = p.alt;
  f.append(img);
  if (p.caption) f.append(el('figcaption', '', p.caption));
  return f;
}

function show(r) {
  const box = $('findings');
  box.textContent = '';
  if (r.picture) box.append(figure(r.picture));
  const heading = el('h2', '', r.heading);
  heading.tabIndex = -1;
  box.append(heading);
  if (r.findings.length) {
    const ol = el('ol');
    for (const f of r.findings) {
      const li = el('li');
      li.append(el('h3', '', f.text), el('p', 'cu-fix', f.fix));
      if (f.guess) li.append(el('p', 'cu-dim', f.guess));
      for (const p of f.pictures) li.append(figure(p));
      ol.append(li);
    }
    box.append(ol);
  }
  for (const list of r.lists) {
    const ul = el('ul', 'cu-' + list.kind);
    for (const s of list.items) ul.append(el('li', '', s));
    box.append(el('h3', 'cu-h', list.title), ul);
  }
  if (reportUrl) URL.revokeObjectURL(reportUrl);
  reportUrl = URL.createObjectURL(new Blob([r.page], { type: 'text/html' }));
  $('save').href = reportUrl;
  $('save').download = r.page_name;
  $('save').hidden = false;
  heading.focus({ preventScroll: true });
  if (heading.getBoundingClientRect().top > window.innerHeight) box.scrollIntoView();
}

function clear() {
  $('findings').textContent = '';
  $('save').hidden = true;
}

function setBusy(on) {
  busy = on;
  $('app').setAttribute('aria-busy', on);
  $('pick').disabled = on;
  $('again').disabled = on || !file;
  $('telescope').disabled = on;
  $('kind').disabled = on;
}

// A failed worker may have run out of memory: the next check starts a new one.
function fail(text) {
  if (worker) worker.terminate();
  worker = null;
  setBusy(false);
  console.error(text);
  status(/memory|allocation/i.test(text) ? say('memory') : say('failed', { error: text }));
}

function onMessage(m) {
  if (m.type === 'status') status(m.step === 'loading' ? say('loading') : say('checking', { name: file.name }));
  else if (m.type === 'error') fail(m.text);
  else if (m.type === 'done') {
    setBusy(false);
    if (m.result.error) { status(say('failed', { error: m.result.error })); return; }
    status(say('done', { name: m.result.name }));
    show(m.result);
  }
}

function check() {
  if (!worker) {
    worker = new Worker(new URL('checkup-worker.js', import.meta.url), { type: 'module' });
    worker.onmessage = (ev) => onMessage(ev.data);
    worker.onerror = (ev) => fail(ev.message || 'worker');
  }
  clear();
  setBusy(true);
  worker.postMessage({ type: 'check', file, language: document.documentElement.lang,
                       telescope: $('telescope').value, kind: $('kind').value });
}

function choose(f) {
  if (!f || busy) return;
  if (!EXT.test(f.name)) { clear(); status(say('wrong', { name: f.name })); return; }
  file = f;
  $('telescope').value = 'auto';                    // the last picture's answers do not apply
  $('kind').value = 'auto';
  $('choices').hidden = false;
  check();
}

function init() {
  if (typeof WebAssembly !== 'object' || !('Worker' in window)) {
    $('drop').hidden = true;
    status(say('old'));
    return;
  }
  $('pick').addEventListener('change', (e) => { choose(e.target.files[0]); e.target.value = ''; });
  $('choices').addEventListener('submit', (e) => { e.preventDefault(); if (file && !busy) check(); });
  const drop = $('drop');
  // anywhere on the page: a picture dropped beside the box would otherwise replace the page
  window.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
  window.addEventListener('dragleave', (e) => { if (!e.relatedTarget) drop.classList.remove('over'); });
  window.addEventListener('drop', (e) => {
    e.preventDefault();
    drop.classList.remove('over');
    choose(e.dataTransfer.files[0]);
  });
}

init();
