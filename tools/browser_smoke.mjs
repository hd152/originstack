// Run stack-in-browser.html end to end in headless Chromium (or Firefox): serve docs/, choose a folder of
// frames, press Start, wait for the result, and report the time, the tab's memory and the
// files the page offers. Used to test the browser version and to measure it.
//
//   npm install puppeteer   (or puppeteer-core, with --chrome PATH or --chrome sparticuz;
//                            --firefox PATH: an installed Firefox, in a temporary profile)
//   node tools/browser_smoke.mjs --frames DIR [--root REPO] [--pyodide-dir DIR] [--out DIR] [--quick]
//   node tools/browser_smoke.mjs --picture FILE[,FILE] [--lang de] [--out DIR]   (check-picture.html)
//
// --pyodide-dir serves a local Pyodide distribution in place of the jsDelivr CDN (for
// machines that cannot reach it). --out saves the downloaded results there. Exits non-zero
// when the run does not finish with a FITS file.
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const args = Object.fromEntries(process.argv.slice(2).reduce((acc, a, i, all) => {
  if (a.startsWith('--')) acc.push([a.slice(2), all[i + 1] && !all[i + 1].startsWith('--') ? all[i + 1] : true]);
  return acc;
}, []));
if (!args.frames && !args.picture) { console.error('--frames DIR or --picture FILE is required'); process.exit(2); }
const DOCS = path.join(args.root ? path.resolve(args.root) : ROOT, 'docs');
const PYODIDE_DIR = args['pyodide-dir'] ? path.resolve(args['pyodide-dir']) : null;
const TIMEOUT_MS = Number(args.timeout || 1800) * 1000;

const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript',
  '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm',
  '.zip': 'application/zip', '.whl': 'application/zip', '.png': 'image/png', '.webp': 'image/webp',
  '.woff2': 'font/woff2' };

function serve() {
  const server = http.createServer((req, res) => {
    const url = new URL(req.url, 'http://x');
    let file;
    if (url.pathname.startsWith('/pyodide/') && PYODIDE_DIR) {
      file = path.join(PYODIDE_DIR, decodeURIComponent(url.pathname.slice('/pyodide/'.length)));
    } else {
      file = path.join(DOCS, decodeURIComponent(url.pathname));
      if (url.pathname.endsWith('/')) file = path.join(file, 'index.html');
    }
    if (!file.startsWith(PYODIDE_DIR || DOCS) && !file.startsWith(DOCS)) { res.writeHead(403); res.end(); return; }
    fs.readFile(file, (err, data) => {
      if (err) { res.writeHead(404); res.end(); return; }
      if (PYODIDE_DIR && url.pathname === '/browser/worker.js') {
        data = Buffer.from(String(data).replace(/https:\/\/cdn\.jsdelivr\.net\/pyodide\/v\$\{PYODIDE_VERSION\}\/full\//, '/pyodide/')
          .replace("import(PYODIDE_BASE", "import(new URL(PYODIDE_BASE, self.location.origin).href")
          .replace("indexURL: PYODIDE_BASE", "indexURL: new URL(PYODIDE_BASE, self.location.origin).href"));
      }
      res.writeHead(200, { 'Content-Type': TYPES[path.extname(file)] || 'application/octet-stream' });
      res.end(data);
    });
  });
  return new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server)));
}

async function launch() {
  // --chrome PATH: that Chrome; --chrome sparticuz: @sparticuz/chromium (a self-contained
  // Linux Chromium from npm); default: the Chrome that the puppeteer package downloads.
  const common = { headless: true, protocolTimeout: TIMEOUT_MS + 60000 };
  if (typeof args.firefox === 'string') {
    const puppeteer = (await import('puppeteer-core')).default;
    return puppeteer.launch({ ...common, browser: 'firefox', executablePath: args.firefox });
  }
  if (args.chrome === 'sparticuz') {
    const chromium = (await import('@sparticuz/chromium')).default;
    const puppeteer = (await import('puppeteer-core')).default;
    return puppeteer.launch({ ...common, executablePath: await chromium.executablePath(), args: chromium.args });
  }
  if (typeof args.chrome === 'string' && args.chrome !== 'default') {
    const puppeteer = (await import('puppeteer-core')).default;
    return puppeteer.launch({ ...common, executablePath: args.chrome, args: ['--no-sandbox'] });
  }
  const puppeteer = (await import('puppeteer')).default;
  return puppeteer.launch({ ...common, args: ['--no-sandbox'] });
}

// check-picture.html: every picture must give findings or an all-clear, a report to save, and
// make no request but plain page loads (the site's visit counter aside).
async function checkPictures() {
  const sent = [];
  page.on('request', (r) => { if (r.method() !== 'GET' && !r.url().includes('goatcounter')) sent.push(`${r.method()} ${r.url()}`); });
  await page.setViewport({ width: 1280, height: 1000 });
  await page.goto(`${base}/${args.lang ? args.lang + '/' : ''}check-picture.html`, { waitUntil: 'load' });
  let bad = 0;
  for (const file of String(args.picture).split(',')) {
    const t0 = Date.now();
    await page.evaluate(() => { document.getElementById('status').textContent = ''; });
    await (await page.$('#pick')).uploadFile(path.resolve(file));
    await page.waitForFunction(() => document.getElementById('status').textContent
      && document.getElementById('app').getAttribute('aria-busy') !== 'true', { timeout: TIMEOUT_MS });
    const r = await page.evaluate(async () => ({
      status: document.getElementById('status').textContent,
      lines: [...document.querySelectorAll('#findings h2, #findings h3, #findings p, #findings li')].filter((e) => e.children.length === 0).map((e) => e.textContent),
      pictures: document.querySelectorAll('#findings img').length,
      report: document.getElementById('save').hidden ? '' : await (await fetch(document.getElementById('save').href)).text() }));
    console.log(`[smoke] ${path.basename(file)}: ${((Date.now() - t0) / 1000).toFixed(1)} s, ${r.pictures} pictures, report ${r.report.length} characters. ${r.status}`);
    for (const l of r.lines) console.log('[smoke]   ' + l);
    if (!r.pictures || !r.report.startsWith('<!DOCTYPE html>')) bad += 1;
    if (args.out) {
      fs.mkdirSync(args.out, { recursive: true });
      const name = path.join(args.out, path.basename(file));
      await page.screenshot({ path: name + '.png', fullPage: true });
      fs.writeFileSync(name + '_checkup.html', r.report);
    }
  }
  for (const s of sent) console.error('[smoke] sent: ' + s);
  await browser.close();
  server.close();
  process.exit(bad || sent.length ? 1 : 0);
}

const server = await serve();
const base = `http://127.0.0.1:${server.address().port}`;
const browser = await launch();
console.log(`[smoke] ${await browser.version()}`);
const page = await browser.newPage();
const events = [];
page.on('console', (m) => { if (args.verbose) console.log('[console]', m.text()); });
page.on('pageerror', (e) => console.error('[pageerror]', e.message));
if (args.picture) await checkPictures();
await page.goto(`${base}/stack-in-browser.html`, { waitUntil: 'load' });

const frames = fs.readdirSync(args.frames).filter((n) => !n.startsWith('.')).map((n) => path.join(args.frames, n))
  .filter((p) => fs.statSync(p).isFile());
const t0 = Date.now();
const input = await page.$('#pick-files');
await input.uploadFile(...frames);
await page.waitForFunction(() => !document.getElementById('session').hidden, { timeout: 300000 });
const tReady = Date.now();
const facts = await page.$$eval('#facts dt, #facts dd', (els) => els.map((e) => e.textContent));
console.log(`[smoke] folder read in ${((tReady - t0) / 1000).toFixed(1)} s (includes loading the stacker)`);
for (let i = 0; i < facts.length; i += 2) console.log(`[smoke]   ${facts[i]}: ${facts[i + 1]}`);
if (args.quick) await page.click('#quick');

// tab memory: the worker's WebAssembly memory, sampled through the DevTools protocol (Chromium only)
const cdp = args.firefox ? null : await page.createCDPSession();
if (cdp) await cdp.send('Performance.enable');
let peakHeap = 0;
const sampler = cdp && setInterval(async () => {
  try {
    const { metrics } = await cdp.send('Performance.getMetrics');
    const m = Object.fromEntries(metrics.map((x) => [x.name, x.value]));
    peakHeap = Math.max(peakHeap, m.JSHeapUsedSize || 0);
  } catch { /* page busy */ }
}, 1000);

const tRun = Date.now();
await page.click('#start');
// the phase and step the page shows: every 30 s with --verbose, and when the run does not finish
const where = () => page.evaluate(() => [document.getElementById('status').textContent,
  ...[...document.getElementById('phases').children].slice(-1).map((li) => li.textContent),
  document.getElementById('step').textContent].join(' | '));
const teller = args.verbose && setInterval(() => where().then(
  (w) => console.log(`[smoke] ${((Date.now() - tRun) / 1000).toFixed(0)} s: ${w}`), () => {}), 30000);
try {
  await page.waitForFunction(() => !document.getElementById('results').hidden
    || document.getElementById('cancel').hidden, { timeout: TIMEOUT_MS });
  if (await page.evaluate(() => document.getElementById('results').hidden)) throw new Error('the page reports an error');
} catch (e) {
  console.error(`[smoke] no result after ${((Date.now() - tRun) / 1000).toFixed(0)} s (${e.message}): ${await where()}`);
  console.error(await page.evaluate(() => document.getElementById('log').textContent.split('\n').slice(-25).join('\n')));
  await browser.close();
  process.exit(1);
}
clearInterval(teller);
clearInterval(sampler);
const tDone = Date.now();
const res = await page.evaluate(async () => {
  const links = [...document.querySelectorAll('#downloads a')];
  const out = [];
  for (const a of links) {
    const buf = await (await fetch(a.href)).arrayBuffer();
    out.push({ name: a.download, label: a.textContent, size: buf.byteLength });
  }
  return { done: document.getElementById('done-text').textContent, links: out,
           log: document.getElementById('log').textContent };
});
const memLine = (res.log.match(/\[page\] run .*$/m) || [''])[0];
console.log(`[smoke] run ${((tDone - tRun) / 1000).toFixed(1)} s; ${memLine}`);
console.log(`[smoke] ${res.done}`);
for (const l of res.links) console.log(`[smoke]   ${l.label} (${l.name})`);
if (args.out) {
  fs.mkdirSync(args.out, { recursive: true });
  await page.setViewport({ width: 1280, height: 900 });
  await page.evaluate(() => document.getElementById('app').scrollIntoView());
  await page.screenshot({ path: path.join(args.out, 'page.png'), fullPage: false });
  for (const l of res.links) {
    const b64 = await page.evaluate(async (name) => {
      const a = [...document.querySelectorAll('#downloads a')].find((x) => x.download === name);
      const buf = new Uint8Array(await (await fetch(a.href)).arrayBuffer());
      let s = '';
      for (let i = 0; i < buf.length; i += 0x8000) s += String.fromCharCode(...buf.subarray(i, i + 0x8000));
      return btoa(s);
    }, l.name);
    fs.writeFileSync(path.join(args.out, l.name), Buffer.from(b64, 'base64'));
  }
  fs.writeFileSync(path.join(args.out, 'browser.log'), res.log);
}
await browser.close();
server.close();
process.exit(res.links.some((l) => /\.fits?$/i.test(l.name)) ? 0 : 1);
