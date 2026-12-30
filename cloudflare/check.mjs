// Checks that a server answers for docs/ as originstack.site must: every file byte for
// byte, and the addresses that are not files.
//
//   node cloudflare/check.mjs http://localhost:8787
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const base = process.argv[2]?.replace(/\/$/, '');
if (!base) {
  console.error('usage: node cloudflare/check.mjs BASE_URL');
  process.exit(2);
}
const root = fileURLToPath(new URL('..', import.meta.url));
const local = (name) => readFileSync(`${root}/docs/${name}`);
const get = (path, headers = {}) => fetch(base + path, { headers, redirect: 'manual' });
const problems = [];
// Git on Windows checks text files out with CRLF line endings; the published ones have LF.
const TEXT = /\.(html|css|js|json|xml|txt|md|vtt|svg)$/;
const same = (body, name) => {
  const plain = (b) => (TEXT.test(name) ? Buffer.from(b.toString('latin1').replaceAll('\r\n', '\n'), 'latin1') : b);
  return plain(body).equals(plain(local(name)));
};
const expect = (ok, what) => { if (!ok) problems.push(what); };

const TYPES = {
  html: 'text/html', css: 'text/css', js: 'javascript', json: 'application/json', xml: 'xml',
  txt: 'text/plain', webp: 'image/webp', png: 'image/png', jpg: 'image/jpeg', woff2: 'font/woff2',
  mp4: 'video/mp4', vtt: 'text/vtt', zip: 'zip',
};
const files = execFileSync('git', ['ls-files', '-z', '--', 'docs'], { cwd: root, encoding: 'utf8' })
  .split('\0').filter(Boolean).map((f) => f.slice('docs/'.length))
  .filter((f) => f !== 'CNAME' && !f.startsWith('.'));

const queue = [...files];
await Promise.all(Array.from({ length: 24 }, async () => {
  for (let name = queue.shift(); name; name = queue.shift()) {
    const res = await get(`/${name}`);
    const body = Buffer.from(await res.arrayBuffer());
    const type = res.headers.get('content-type') ?? '';
    expect(res.status === 200, `/${name}: status ${res.status}`);
    expect(same(body, name), `/${name}: not the same bytes as docs/${name}`);
    const want = TYPES[name.split('.').pop()];
    expect(!want || type.includes(want), `/${name}: Content-Type is "${type}"`);
  }
}));

const pages = files.filter((f) => f.endsWith('index.html')).map((f) => f.slice(0, -'index.html'.length));
for (const folder of pages) {
  const res = await get(`/${folder}`);
  expect(res.status === 200, `/${folder}: status ${res.status}`);
  expect(same(Buffer.from(await res.arrayBuffer()), `${folder}index.html`), `/${folder}: wrong page`);
  if (folder) {
    const bare = await get(`/${folder.slice(0, -1)}?a=1`);
    expect(bare.status === 301 && new URL(bare.headers.get('location'), base).href === `${base}/${folder}?a=1`,
      `/${folder.slice(0, -1)}: ${bare.status} to ${bare.headers.get('location')}`);
  }
}
expect((await get('/gallery')).status === 200, '/gallery (no .html) is not served');
expect((await get('/', { 'Sec-Fetch-Mode': 'navigate' })).status === 200, '/ fails for a browser');

for (const path of ['/no-such-page.html', '/de/no-such-page', '/no-such-folder/', '/video/none.mp4']) {
  const res = await get(path, { 'Sec-Fetch-Mode': 'navigate' });
  expect(res.status === 404, `${path}: status ${res.status}, not 404`);
  expect(same(Buffer.from(await res.arrayBuffer()), '404.html'), `${path}: not the 404 page`);
}

const video = '/video/stacking-walkthrough.mp4';
const bytes = local(video.slice(1));
const size = bytes.length;
for (const [range, start, end] of [['0-1', 0, 1], ['1000-1999', 1000, 1999], ['-500', size - 500, size - 1],
  [`${size - 10}-`, size - 10, size - 1], [`${size - 10}-${size + 99}`, size - 10, size - 1]]) {
  const res = await get(video, { Range: `bytes=${range}` });
  const body = Buffer.from(await res.arrayBuffer());
  expect(res.status === 206 && res.headers.get('content-range') === `bytes ${start}-${end}/${size}`
    && body.equals(bytes.subarray(start, end + 1)),
  `video range ${range}: ${res.status} ${res.headers.get('content-range')}`);
}
expect((await get(video, { Range: `bytes=${size}-` })).status === 416, 'video range past the end is not a 416');

console.log(problems.length ? problems.join('\n') : `${files.length} files and all other addresses are right`);
process.exitCode = problems.length ? 1 : 0;
