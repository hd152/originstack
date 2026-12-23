// OriginStack in the browser: the page. The stacking itself runs in worker.js.
const $ = (id) => document.getElementById(id);

const FRAME_EXT = /\.(fits?|fts|fz|xisf|tiff?|ser|avi|json)$/i;
let worker = null;
let ready = false;
let running = false;
let files = [];            // [{path, file}] of the chosen folder
let folderName = 'stack';
let urls = [];             // object URLs to release on the next run

function status(text) { $('status').textContent = text; }

function log(text) {
  const el = $('log');
  el.textContent += text + '\n';
  if (el.textContent.length > 200000) el.textContent = el.textContent.slice(-150000);
}

function startWorker() {
  worker = new Worker(new URL('worker.js', import.meta.url), { type: 'module' });
  ready = false;
  worker.onmessage = (ev) => onMessage(ev.data);
  worker.onerror = (ev) => { status('The stacker could not start: ' + (ev.message || 'unknown error')); };
  worker.postMessage({ type: 'boot' });
}

function fmtSeconds(s) {
  if (s == null) return '';
  s = Math.round(s);
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60), r = s % 60;
  if (m < 60) return r ? `${m} min ${r} s` : `${m} min`;
  return `${Math.floor(m / 60)} h ${m % 60} min`;
}

function fmtBytes(n) {
  if (n >= 1e9) return (n / 1e9).toFixed(1) + ' GB';
  if (n >= 1e6) return (n / 1e6).toFixed(1) + ' MB';
  return Math.max(1, Math.round(n / 1e3)) + ' kB';
}

function showSummary(s) {
  const facts = $('facts');
  facts.textContent = '';
  const add = (k, v) => {
    if (v == null || v === '') return;
    const dt = document.createElement('dt'); dt.textContent = k;
    const dd = document.createElement('dd'); dd.textContent = v;
    facts.append(dt, dd);
  };
  const c = s.counts || {};
  if (!s.lights) {
    $('session').hidden = false;
    $('options').hidden = true;
    add('Frames', 'none found');
    $('fit-warn').hidden = false;
    $('fit-warn').textContent = 'No light frames were found in this folder. Choose the folder that holds the FITS frames themselves.';
    status('');
    return;
  }
  add('Telescope', s.camera);
  add('Target', s.target);
  let frames = `${s.lights} light frame${s.lights === 1 ? '' : 's'}`;
  if (s.exposure_s) frames += ` × ${s.exposure_s} s`;
  add('Frames', frames);
  if (s.total_exposure_s) add('Total exposure', fmtSeconds(s.total_exposure_s));
  const cal = ['dark', 'flat', 'bias'].filter((k) => c[k]).map((k) => `${c[k]} ${k}${c[k] === 1 ? '' : 's'}`);
  add('Calibration', cal.length ? cal.join(', ') : 'none (fine for a Seestar)');
  if (s.width) add('Frame size', `${s.width} × ${s.height}`);
  if (s.memory_mb) add('Memory needed', `about ${(s.memory_mb / 1000).toFixed(1)} GB of the 4 GB a tab can have`);
  if (s.scratch_mb) add('Disk space needed', `about ${(s.scratch_mb / 1000).toFixed(1)} GB while it runs`);
  const warn = $('fit-warn');
  if (s.fits === false) {
    warn.hidden = false;
    warn.textContent = `This session is too large for a browser tab: about ${s.max_frames} frames of this size fit. ` +
      'Choose a folder with fewer frames, or use the desktop app, which has no such limit. You can still try, but the tab may run out of memory.';
  } else {
    warn.hidden = true;
    checkDisk(s.scratch_mb);
  }
  $('session').hidden = false;
  $('options').hidden = false;
  $('start').disabled = false;
  status('Ready to start.');
}

// The working copies of the frames go to the browser's storage for this site; a browser
// allows a site only part of the free disk space.
async function checkDisk(neededMB) {
  if (!neededMB || !navigator.storage || !navigator.storage.estimate) return;
  try {
    const { quota, usage } = await navigator.storage.estimate();
    const freeMB = (quota - (usage || 0)) / 1e6;
    if (quota && freeMB < neededMB * 1.1) {
      const warn = $('fit-warn');
      warn.hidden = false;
      warn.textContent = `This run needs about ${(neededMB / 1000).toFixed(1)} GB of disk space, and this browser lets the page use ` +
        `about ${(freeMB / 1000).toFixed(1)} GB. Free some disk space, choose fewer frames, or use the desktop app.`;
    }
  } catch (e) { /* no estimate: start anyway */ }
}

function phaseTitle(num, title) {
  return title || `Phase ${num}`;
}

function onMessage(m) {
  switch (m.type) {
    case 'status': status(m.text + '…'); break;
    case 'ready':
      ready = true;
      log(`[page] stacker ready in ${m.seconds} s: OriginStack ${m.version}, Rust kernels ${m.native || 'not loaded'}`);
      status(files.length ? 'Reading the folder…' : 'Ready. Choose a folder.');
      break;
    case 'mounted': showSummary(m.summary); break;
    case 'log': log(m.text ?? m.data); break;
    case 'phase': {
      const ol = $('phases');
      for (const li of ol.children) li.classList.replace('now', 'done');
      const li = document.createElement('li');
      li.className = 'now';
      li.textContent = phaseTitle(m.data.num, m.data.title);
      ol.append(li);
      $('bar').style.width = '0%';
      $('step').textContent = '';
      break;
    }
    case 'progress': {
      const { label, done, total } = m.data;
      if (total > 0) $('bar').style.width = `${Math.min(100, (100 * done) / total).toFixed(1)}%`;
      $('step').textContent = total > 0 ? `${label} ${done} of ${total}` : label;
      break;
    }
    case 'preview': {
      const url = URL.createObjectURL(new Blob([m.jpeg], { type: 'image/jpeg' }));
      const img = $('preview-img');
      const old = img.dataset.url;
      img.src = url;
      img.dataset.url = url;
      img.alt = m.caption || 'Preview of the stack';
      img.hidden = false;
      $('preview-empty').hidden = true;
      $('preview-caption').textContent = m.caption || '';
      if (old) URL.revokeObjectURL(old);
      break;
    }
    case 'done': finish(m); break;
    case 'error':
      status('Something went wrong: ' + m.text);
      log('[page] ' + m.text);
      running = false;
      setRunning(false);
      break;
    default: break;
  }
}

function setRunning(on) {
  running = on;
  $('start').hidden = on;
  $('cancel').hidden = !on;
  $('pick-folder').disabled = on;
  $('pick-files').disabled = on;
  for (const el of $('options').querySelectorAll('select, input')) el.disabled = on;
}

function finish(m) {
  setRunning(false);
  for (const li of $('phases').children) li.classList.replace('now', 'done');
  const box = $('downloads');
  box.textContent = '';
  for (const u of urls) URL.revokeObjectURL(u);
  urls = [];
  const labels = { fits: 'Linear stack (FITS)', jpeg: 'Picture (JPEG)', share: 'Share card (JPEG)' };
  for (const f of m.files || []) {
    if (!labels[f.kind]) continue;
    const type = f.kind === 'fits' ? 'application/fits' : 'image/jpeg';
    const url = URL.createObjectURL(new Blob([f.bytes], { type }));
    urls.push(url);
    const a = document.createElement('a');
    a.className = 'btn bs-dl';
    a.href = url;
    a.download = f.name;
    a.textContent = `${labels[f.kind]}, ${fmtBytes(f.bytes.byteLength)}`;
    box.append(a);
    if (f.kind === 'jpeg') {
      const img = $('preview-img');
      img.src = url;
      img.hidden = false;
      $('preview-empty').hidden = true;
      $('preview-caption').textContent = 'The finished picture';
    }
  }
  $('results').hidden = false;
  if (m.status === 'ok') {
    $('done-text').textContent = `Stacked in ${fmtSeconds(m.seconds)}. The FITS file is the linear stack, ready for further work in other software; the JPEG is the finished picture.`;
    status('Done.');
    $('bar').style.width = '100%';
  } else {
    $('done-text').textContent = `The run stopped: ${m.error || 'unknown error'}. The log below says more.`;
    status('The run stopped.');
  }
  log(`[page] run ${m.status} in ${m.seconds} s, tab memory ${m.memoryMB} MB, ` +
      (m.scratchMB != null ? `frames on the private disk ${m.scratchMB} MB` : 'frames kept in memory'));
}

function stem(name) {
  return (name || 'stack').replace(/[^\w .-]+/g, '_').trim() || 'stack';
}

function choose(list, name) {
  files = list.filter(({ path }) => FRAME_EXT.test(path) && !/(^|\/)\./.test(path));
  folderName = stem(name);
  $('results').hidden = true;
  $('progress').hidden = true;
  if (!files.length) {
    status('No FITS, XISF, TIFF or SER frames in that choice.');
    return;
  }
  status(ready ? 'Reading the folder…' : 'Loading the stacker…');
  if (!worker) startWorker();
  worker.postMessage({ type: 'mount', files });
}

function fromInput(input) {
  const list = [...input.files];
  if (!list.length) return;
  const first = list[0].webkitRelativePath || '';
  const top = first.includes('/') ? first.split('/')[0] : '';
  const items = list.map((file) => {
    const rel = file.webkitRelativePath || file.name;
    return { path: top && rel.startsWith(top + '/') ? rel.slice(top.length + 1) : rel, file };
  });
  choose(items, top || (list.length === 1 ? list[0].name.replace(/\.[^.]+$/, '') : 'stack'));
  input.value = '';
}

async function readEntry(entry, prefix, out) {
  if (entry.isFile) {
    const file = await new Promise((res, rej) => entry.file(res, rej));
    out.push({ path: prefix + file.name, file });
  } else if (entry.isDirectory) {
    const reader = entry.createReader();
    for (;;) {
      const batch = await new Promise((res, rej) => reader.readEntries(res, rej));
      if (!batch.length) break;
      for (const e of batch) await readEntry(e, prefix + entry.name + '/', out);
    }
  }
}

async function fromDrop(dt) {
  const entries = [...dt.items].map((i) => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
  const out = [];
  let name = 'stack';
  if (entries.length === 1 && entries[0].isDirectory) {
    name = entries[0].name;
    const reader = entries[0].createReader();
    for (;;) {
      const batch = await new Promise((res, rej) => reader.readEntries(res, rej));
      if (!batch.length) break;
      for (const e of batch) await readEntry(e, '', out);
    }
  } else {
    for (const e of entries) await readEntry(e, '', out);
  }
  choose(out, name);
}

function start(ev) {
  ev.preventDefault();
  if (running || !files.length) return;
  $('phases').textContent = '';
  $('bar').style.width = '0%';
  $('step').textContent = '';
  $('progress').hidden = false;
  $('results').hidden = true;
  setRunning(true);
  status('Stacking. Keep this tab open.');
  const tt = $('target-type').value;
  worker.postMessage({ type: 'run', options: {
    name: folderName.replace(/_sub$/i, '') || 'stack',
    target_type: tt === 'auto' ? null : tt,
    quick: $('quick').checked,
    share_card: $('share-card').checked,
  } });
}

function cancel() {
  if (!running) return;
  worker.terminate();
  worker = null;
  setRunning(false);
  status('Stopped. Choose a folder to start again.');
  $('progress').hidden = true;
  files = [];
  $('options').hidden = true;
}

function init() {
  if (typeof WebAssembly !== 'object' || !('Worker' in window)) {
    status('This browser cannot run the stacker. Try a current Chrome, Edge, Firefox or Safari.');
    $('drop').hidden = true;
    return;
  }
  $('pick-folder').addEventListener('change', (e) => fromInput(e.target));
  $('pick-files').addEventListener('change', (e) => fromInput(e.target));
  $('options').addEventListener('submit', start);
  $('cancel').addEventListener('click', cancel);
  const drop = $('drop');
  drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('over'));
  drop.addEventListener('drop', (e) => {
    e.preventDefault();
    drop.classList.remove('over');
    if (!running) fromDrop(e.dataTransfer).catch((err) => status('Could not read that folder: ' + err));
  });
  window.addEventListener('beforeunload', (e) => { if (running) { e.preventDefault(); e.returnValue = ''; } });
}

init();
