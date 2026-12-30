// What Cloudflare's static files do not do by themselves, so that every address of
// originstack.site answers as it did on GitHub Pages.

const RANGE = /^bytes=(\d*)-(\d*)$/;

/** The file at `path`, or null when there is none. */
async function file(env, request, path) {
  const response = await env.ASSETS.fetch(new Request(new URL(path, request.url), request));
  return response.status === 404 ? null : response;
}

/** One byte range of a file. Safari plays no video from a server that ignores ranges. */
async function ranged(env, request) {
  const headers = new Headers(request.headers);
  const range = headers.get('Range');
  const ifRange = headers.get('If-Range');
  headers.delete('Range');
  headers.delete('If-Range');
  const full = await env.ASSETS.fetch(new Request(request, { headers }));
  if (full.status !== 200) return full;

  const out = new Headers(full.headers);
  out.set('Accept-Ranges', 'bytes');
  const match = RANGE.exec(range ?? '');
  const stale = ifRange !== null && ifRange !== full.headers.get('ETag');
  if (request.method !== 'GET' || !match || (!match[1] && !match[2]) || stale) {
    return new Response(full.body, { status: 200, headers: out });
  }

  const bytes = await full.arrayBuffer();
  const size = bytes.byteLength;
  // "bytes=-500" is the last 500 bytes.
  const start = match[1] ? Number(match[1]) : Math.max(0, size - Number(match[2]));
  const end = match[1] && match[2] ? Math.min(Number(match[2]), size - 1) : size - 1;
  if (start > end) {
    out.set('Content-Range', `bytes */${size}`);
    out.delete('Content-Length');
    return new Response(null, { status: 416, headers: out });
  }
  out.set('Content-Range', `bytes ${start}-${end}/${size}`);
  out.set('Content-Length', String(end - start + 1));
  return new Response(bytes.slice(start, end + 1), { status: 206, headers: out });
}

async function notFound(env, request) {
  const page = await env.ASSETS.fetch(new URL('/404.html', request.url));
  const headers = new Headers(page.headers);
  headers.delete('ETag');
  return new Response(request.method === 'HEAD' ? null : page.body, { status: 404, headers });
}

export default {
  async fetch(request, env) {
    if (request.method !== 'GET' && request.method !== 'HEAD') {
      return new Response('Method not allowed', { status: 405, headers: { Allow: 'GET, HEAD' } });
    }
    const url = new URL(request.url);
    const path = url.pathname;
    if (path.startsWith('/video/')) {
      const response = await ranged(env, request);
      return response.status === 404 ? notFound(env, request) : response;
    }
    if (path.endsWith('/')) {
      return (await file(env, request, `${path}index.html`)) ?? notFound(env, request);
    }
    const page = await file(env, request, `${path}.html`);
    if (page) return page;
    if (await file(env, request, `${path}/index.html`)) {
      url.pathname = `${path}/`;
      return Response.redirect(url.href, 301);
    }
    return notFound(env, request);
  },
};
