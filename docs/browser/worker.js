// OriginStack in the browser: the background worker that runs the stacker.
//
// It loads Pyodide (Python compiled to WebAssembly) from the jsDelivr CDN, unpacks the
// OriginStack engine (engine/originstack-web.zip: the Python sources and the Rust kernels
// built for WebAssembly) and runs src/browser_run.py. The folder the person picked is
// mounted read-only at /session with Emscripten's WORKERFS, which reads each file from
// their disk only when Python reads it: nothing is copied up front and nothing leaves the
// computer. Results are written to /output in the tab's memory and sent to the page.
//
// Messages from the page: {type: 'boot'}, {type: 'mount', files: [{path, file}]},
// {type: 'run', options}. To the page: {type: 'status' | 'log' | 'phase' | 'progress' |
// 'preview' | 'summary' | 'run_info' | 'mounted' | 'done' | 'error', ...}.

export const PYODIDE_VERSION = '314.0.8';
const PYODIDE_BASE = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
const ENGINE_URL = new URL('engine/', import.meta.url);

let py = null;
let br = null;           // the src.browser_run module
let booting = null;
let quiet = false;       // during a run the pipeline's log reaches the page through UIEvents

function send(msg, transfer) { self.postMessage(msg, transfer || []); }

function toJs(v) {
  if (v && typeof v.toJs === 'function') {
    const out = v.toJs({ dict_converter: Object.fromEntries });
    v.destroy();
    return out;
  }
  return v;
}

async function boot() {
  if (booting) return booting;
  booting = (async () => {
    const t0 = performance.now();
    send({ type: 'status', text: 'Loading Python' });
    const { loadPyodide } = await import(PYODIDE_BASE + 'pyodide.mjs');
    py = await loadPyodide({
      indexURL: PYODIDE_BASE,
      env: { HOME: '/home/pyodide' },
      stdout: (s) => { if (!quiet) send({ type: 'log', text: s }); },
      stderr: (s) => send({ type: 'log', text: s }),
    });
    send({ type: 'status', text: 'Loading numpy and scipy' });
    await py.loadPackage(['numpy', 'scipy', 'pillow'], { messageCallback: () => {} });
    send({ type: 'status', text: 'Loading OriginStack' });
    const manifest = await (await fetch(new URL('engine.json', ENGINE_URL), { cache: 'no-cache' })).json();
    const zipUrl = new URL(manifest.file, ENGINE_URL);
    zipUrl.searchParams.set('v', manifest.sha256.slice(0, 12));
    const zip = await (await fetch(zipUrl)).arrayBuffer();
    py.unpackArchive(zip, 'zip', { extractDir: '/engine' });
    py.FS.mkdirTree('/session');
    py.FS.mkdirTree('/output');
    py.runPython(`
import os, sys
sys.path.insert(0, '/engine')
os.chdir('/home/pyodide')
from src import browser_run
browser_run.install_shims()
`);
    br = py.pyimport('src.browser_run');
    let native = null;
    try { native = py.runPython('import astro_native; astro_native.__version__'); } catch (e) { native = null; }
    send({ type: 'ready', version: manifest.version, native,
           seconds: Math.round((performance.now() - t0) / 100) / 10 });
  })();
  return booting;
}

function mount(files) {
  const FS = py.FS;
  try { FS.unmount('/session'); } catch (e) { /* nothing mounted yet */ }
  const blobs = files.map(({ path, file }) => ({ name: path, data: file }));
  FS.mount(FS.filesystems.WORKERFS, { blobs }, '/session');
  const summary = toJs(br.summarize('/session'));
  send({ type: 'mounted', summary });
}

function clearOutput() {
  const FS = py.FS;
  for (const name of FS.readdir('/output')) {
    if (name !== '.' && name !== '..') FS.unlink('/output/' + name);
  }
}

// The frame arrays' scratch file on the tab's private disk (Origin Private File System),
// read and written in place from Python (browser_run.Scratch). Null where the browser has
// no synchronous access handles: the frames are then kept in memory.
async function openScratch() {
  try {
    if (!navigator.storage || !navigator.storage.getDirectory) return null;
    const root = await navigator.storage.getDirectory();
    const name = 'originstack-scratch.bin';
    const fh = await root.getFileHandle(name, { create: true });
    if (!fh.createSyncAccessHandle) return null;
    const sah = await fh.createSyncAccessHandle();
    sah.truncate(0);
    const io = (fn) => (offset, buf) => {
      const view = buf.getBuffer('u8');
      try { fn.call(sah, view.data, { at: offset }); } finally { view.release(); }
    };
    return {
      api: { read: io(sah.read), write: io(sah.write) },
      close: async () => {
        try { sah.truncate(0); sah.close(); } catch (e) { /* already closed */ }
        try { await root.removeEntry(name); } catch (e) { /* nothing to remove */ }
      },
    };
  } catch (e) {
    send({ type: 'log', text: `[page] no private disk for the frames (${e}); keeping them in memory` });
    return null;
  }
}

async function run(options) {
  clearOutput();
  const post = (kind, data) => {
    const value = toJs(data);
    if (kind === 'preview') {
      const jpeg = value.jpeg;
      send({ type: 'preview', slug: value.slug, caption: value.caption, jpeg }, [jpeg.buffer]);
    } else {
      send({ type: kind, data: value });
    }
  };
  const opts = py.toPy(options || {});
  const scratch = await openScratch();
  let result;
  quiet = true;
  try {
    result = toJs(br.run.callKwargs(opts, post, { scratch: scratch ? scratch.api : null }));
  } finally {
    quiet = false;
    opts.destroy();
    if (scratch) await scratch.close();
  }
  const files = [];
  const transfer = [];
  for (const f of result.files || []) {
    const bytes = py.FS.readFile(f.path);
    files.push({ name: f.name, kind: f.kind, bytes });
    transfer.push(bytes.buffer);
  }
  send({ type: 'done', status: result.status, error: result.error, seconds: result.seconds,
         files, memoryMB: Math.round(py._module.HEAPU8.length / 2 ** 20),
         scratchMB: result.scratch_mb }, transfer);
}

self.onmessage = async (ev) => {
  const msg = ev.data || {};
  try {
    if (msg.type === 'boot') await boot();
    else if (msg.type === 'mount') { await boot(); mount(msg.files); }
    else if (msg.type === 'run') { await boot(); await run(msg.options); }
  } catch (e) {
    send({ type: 'error', text: String(e && e.message || e) });
  }
};
