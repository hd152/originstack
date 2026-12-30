# Hosting of originstack.site

Since the move of December 2026 a Cloudflare Worker, `originstack-site`, serves `docs/`. Before that it was GitHub Pages,
which stays switched on: see [Why GitHub Pages stays on](#why-github-pages-stays-on).

- `cloudflare/wrangler.jsonc`: the Worker's settings. `cloudflare/worker.js`: what Cloudflare's static files do not
  do by themselves. `docs/.assetsignore`: files that are not served.
- Workers Builds deploys every push to `main`. Its settings are in the Cloudflare dashboard (Worker
  `originstack-site` > Settings > Build): root directory `cloudflare`, no build command, deploy command
  `npx wrangler deploy`, watch paths `docs/*` and `cloudflare/*`. The root directory matters: from the top of the
  repository a build would install `requirements.txt` first.
- Limits: 25 MiB a file (the largest is the 15 MB walkthrough video). Files are free without limit; requests that run
  `worker.js` (`/`, `/de/`, missing pages, `/video/`) count towards the free plan's daily Worker requests.

## Try and check

```bash
cd cloudflare && npx wrangler dev                 # http://localhost:8787
node cloudflare/check.mjs http://localhost:8787   # every file byte for byte, and the special addresses
node cloudflare/check.mjs https://originstack.site
```

## What differs from GitHub Pages, and what was done

- Cloudflare redirects `/page.html` to `/page` by default. All links, canonical addresses and the sitemap have `.html`,
  so `html_handling` is `none`, and `worker.js` finds `index.html` for `/` and `/de/`, serves `/gallery` as
  `gallery.html`, and redirects `/de` to `/de/`.
- Cloudflare's static files ignore `Range` requests, and Safari needs them to play a video: `/video/*` goes through
  `worker.js`, which answers them.
- *Email Address Obfuscation* (Cloudflare dashboard, on for new domains) rewrites pages that hold an email address and
  adds a script. Keep it off.
- Cloudflare can send the headers for cross-origin isolation (a `docs/_headers` file), which GitHub Pages could not. Not used yet.

## Why GitHub Pages stays on

- `hd152.github.io/originstack/...` links redirect to originstack.site only while it is on and `docs/CNAME` exists.
- The Worker is a *route* in front of the DNS records, which still point at GitHub. `www.originstack.site` has no
  route, and GitHub redirects it to originstack.site.
- To go back: remove the route `originstack.site/*` from the Worker (and from `wrangler.jsonc`, or the next deploy
  puts it back). Visitors then get GitHub's copy. SSL mode must be *Full*: with *Flexible* that copy redirects forever.
