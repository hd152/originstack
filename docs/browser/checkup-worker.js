// OriginStack in the browser: the background worker of the picture check-up (check-picture.html).
//
// Loads Pyodide from the jsDelivr CDN and the check-up's own small engine
// (engine/originstack-checkup.zip, tools/build_web_engine.py --checkup), then runs
// src/browser_run.py's check_picture on the chosen file, which is mounted read-only from
// the visitor's disk. Nothing leaves the computer.
//
// From the page: {type: 'check', file, language, telescope, kind}. To the page:
// {type: 'status', step: 'loading' | 'checking'}, {type: 'done', result}, {type: 'error', text}.

export const PYODIDE_VERSION = '314.0.8';     // the same as worker.js
const PYODIDE_BASE = `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
const ENGINE_URL = new URL('engine/', import.meta.url);

let py = null;
let br = null;
let booting = null;

function send(msg) { self.postMessage(msg); }

async function fetchOk(url, options) {
  const res = await fetch(url, options);
  if (!res.ok) throw new Error(`${url} (${res.status})`);
  return res;
}

function boot() {
  if (!booting) {
    booting = (async () => {
      const { loadPyodide } = await import(PYODIDE_BASE + 'pyodide.mjs');
      py = await loadPyodide({ indexURL: PYODIDE_BASE, stdout: () => {}, stderr: (s) => console.log(s) });
      await py.loadPackage(['numpy', 'scipy', 'pillow'], { messageCallback: () => {} });
      const manifest = await (await fetchOk(new URL('checkup.json', ENGINE_URL), { cache: 'no-cache' })).json();
      const zipUrl = new URL(manifest.file, ENGINE_URL);
      zipUrl.searchParams.set('v', manifest.sha256.slice(0, 12));
      py.unpackArchive(await (await fetchOk(zipUrl)).arrayBuffer(), 'zip', { extractDir: '/engine' });
      py.FS.mkdirTree('/picture');
      py.runPython("import sys; sys.path.insert(0, '/engine')\nfrom src import browser_run\nbrowser_run.install_shims()");
      br = py.pyimport('src.browser_run');
    })();
    booting.catch(() => { booting = null; });       // offline a moment: the next check tries again
  }
  return booting;
}

self.onmessage = async (ev) => {
  const { file, language, telescope, kind } = ev.data;
  try {
    send({ type: 'status', step: 'loading' });
    await boot();
    send({ type: 'status', step: 'checking' });
    try { py.FS.unmount('/picture'); } catch (e) { /* the first picture */ }
    py.FS.mount(py.FS.filesystems.WORKERFS, { blobs: [{ name: file.name, data: file }] }, '/picture');
    const answer = br.check_picture('/picture/' + file.name, language, telescope, kind);
    const result = answer.toJs({ dict_converter: Object.fromEntries });
    answer.destroy();
    send({ type: 'done', result });
  } catch (e) {
    send({ type: 'error', text: String(e && e.message || e) });
  }
};
