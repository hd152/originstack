// The navigation bar on every page (its HTML comes from tools/site_nav.py) and the site search.
// Without this script the menus still open, and Search and Menu lead to the documentation page.
(() => {
  'use strict';
  const base = new URL('./', document.currentScript.src);   // docs/, also from docs/<lang>/
  const bar = document.querySelector('.site-bar');
  const menu = document.getElementById('site-menu');
  const toggle = bar.querySelector('.site-menu-open');
  const menus = [...menu.querySelectorAll('details')];
  const narrow = matchMedia('(max-width: 1200px)');

  // ---- menus ----
  const closeMenus = (except) => menus.forEach((d) => { if (d !== except) d.open = false; });
  const showMenu = (on) => {
    bar.classList.toggle('open', on);
    toggle.setAttribute('aria-expanded', String(on));
  };
  // Browsers without exclusive <details name> need the others closed by hand.
  menus.forEach((d) => d.addEventListener('toggle', () => { if (d.open) closeMenus(d); }));
  toggle.setAttribute('role', 'button');
  toggle.setAttribute('aria-controls', 'site-menu');
  toggle.setAttribute('aria-expanded', 'false');
  toggle.addEventListener('click', (e) => {
    e.preventDefault();
    const on = !bar.classList.contains('open');
    if (on) menus.forEach((d) => { d.open = d.classList.contains('here'); });
    showMenu(on);
  });
  document.addEventListener('click', (e) => {
    if (!bar.contains(e.target)) { closeMenus(); showMenu(false); }
  });
  menu.addEventListener('click', (e) => {
    if (e.target.closest('a')) { closeMenus(); showMenu(false); }   // a link to this same page
  });
  bar.addEventListener('focusout', (e) => {
    if (!narrow.matches && e.relatedTarget && !menu.contains(e.relatedTarget)) closeMenus();
  });
  bar.addEventListener('keydown', (e) => {
    if (e.key !== 'Escape') return;
    const open = menus.find((d) => d.open);
    if (open) { open.open = false; open.querySelector('summary').focus(); }
    else if (bar.classList.contains('open')) { showMenu(false); toggle.focus(); }
  });
  const spaceKey = (el) => el.addEventListener('keydown', (e) => {
    if (e.key === ' ') { e.preventDefault(); el.click(); }        // a button, so Space works too
  });
  spaceKey(toggle);

  // ---- "On this page": the page's own list of parts, or its headings ----
  const onPage = menu.querySelector('.on-page');
  let parts = [...document.querySelectorAll('.toc a[href^="#"]')].map((a) => [a.getAttribute('href'), a.textContent]);
  if (!parts.length) {
    parts = [...document.querySelectorAll('main section[id], main article[id]')]
      .map((s) => [`#${s.id}`, s.querySelector('h2, h3')?.textContent]).filter(([, text]) => text);
  }
  if (parts.length > 2) {
    const list = onPage.querySelector('ul');
    for (const [href, text] of parts) {
      const li = document.createElement('li');
      const a = document.createElement('a');
      a.href = href;
      a.textContent = text.trim();
      li.append(a);
      list.append(li);
    }
    onPage.hidden = false;
  }

  // ---- search ----
  const plain = (s) => s.normalize('NFKD').replace(/[\u0300-\u036f]/g, '').toLowerCase();
  let index = null;
  const load = () => {
    index ??= fetch(new URL('search-index.json', base))
      .then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.json(); })
      .then(({ pages, parts: rows }) => rows.map(([page, anchor, heading, text]) => ({
        page: pages[page][0], title: pages[page][1], anchor, heading, text,
        inTitle: plain(pages[page][1]), inHeading: plain(heading), inText: plain(text),
      })))
      .catch((err) => { index = null; throw err; });               // the next key press tries again
    return index;
  };

  const wordStart = (text, word) => {
    for (let i = text.indexOf(word); i >= 0; i = text.indexOf(word, i + 1)) {
      if (i === 0 || !/[a-z0-9]/.test(text[i - 1])) return i;
    }
    return -1;
  };
  // These mention or link to everything; the other pages explain it.
  const MENTIONS = { 'whats-new.html': 0.5, 'whitepaper.html': 0.5, 'docs.html': 0.25, 'index.html': 0.7 };
  const score = (row, words, phrase) => {
    let total = 0;
    for (const w of words) {
      let s = 0;
      if (wordStart(row.inHeading, w) >= 0) s += 12;
      if (wordStart(row.inTitle, w) >= 0) s += row.heading ? 5 : 16;   // the top of the page itself
      if (wordStart(row.inText, w) >= 0) s += 3;
      if (!s) return 0;
      total += s;
    }
    if (row.inHeading === phrase || (!row.heading && row.inTitle === phrase)) total += 25;
    else if (words.length > 1 && `${row.inHeading} ${row.inText}`.includes(phrase)) total += 6;
    return total * (MENTIONS[row.page] || 1);
  };
  const marked = (el, text, words) => {
    const low = plain(text);
    let at = 0;
    if (low.length === text.length) {                               // positions carry over
      while (at < text.length) {
        const hits = words.map((w) => [wordStart(low.slice(at), w), w.length]).filter(([i]) => i >= 0);
        if (!hits.length) break;
        const [i, n] = hits.reduce((a, b) => (b[0] < a[0] ? b : a));
        const mark = document.createElement('mark');
        mark.textContent = text.slice(at + i, at + i + n);
        el.append(text.slice(at, at + i), mark);
        at += i + n;
      }
    }
    el.append(text.slice(at));
  };
  const snippet = (row, words) => {
    const first = Math.min(...words.map((w) => wordStart(row.inText, w)).filter((i) => i >= 0), Infinity);
    let from = first === Infinity || first < 60 ? 0 : first - 50;
    if (from) from = row.text.indexOf(' ', from) + 1;
    let to = from + 170;
    if (to < row.text.length) to = Math.max(row.text.lastIndexOf(' ', to), from + 1);
    return (from ? '… ' : '') + row.text.slice(from, to) + (to < row.text.length ? ' …' : '');
  };

  const show = (box, rows, words) => {
    box.replaceChildren();
    for (const row of rows) {
      const a = document.createElement('a');
      a.href = new URL((row.page === 'index.html' ? './' : row.page) + (row.anchor ? `#${row.anchor}` : ''), base);
      const head = document.createElement('strong');
      marked(head, row.heading || row.title, words);
      a.append(head);
      if (row.heading) {
        const where = document.createElement('small');
        where.textContent = row.title;
        a.append(where);
      }
      const text = document.createElement('span');
      marked(text, snippet(row, words), words);
      a.append(text);
      box.append(a);
    }
  };
  const say = (box, text) => {
    const p = document.createElement('p');
    p.textContent = text;
    box.replaceChildren(p);
  };

  for (const input of document.querySelectorAll('[data-site-search]')) {
    const box = document.getElementById(input.dataset.siteSearch);
    const run = async () => {
      const phrase = plain(input.value).trim().replace(/\s+/g, ' ');
      const words = [...new Set(phrase.split(' ').map((w) => (/[a-z]{3}[^s]s$/.test(w) ? w.slice(0, -1) : w)))].filter(Boolean);
      if (phrase.length < 2) { box.replaceChildren(); return; }
      let rows;
      try { rows = await load(); } catch { say(box, box.dataset.failed); return; }
      if (plain(input.value).trim().replace(/\s+/g, ' ') !== phrase) return;   // typed on meanwhile
      const seen = new Map();
      const best = rows.map((row) => [score(row, words, phrase), row]).filter(([s]) => s > 0)
        .sort((a, b) => b[0] - a[0])
        .filter(([, row]) => {                                      // at most four from one page
          seen.set(row.page, (seen.get(row.page) || 0) + 1);
          return seen.get(row.page) <= 4;
        })
        .slice(0, 20).map(([, row]) => row);
      if (best.length) { show(box, best, words); box.scrollTop = 0; } else say(box, box.dataset.none);
    };
    input.addEventListener('focus', () => load().catch(() => {}), { once: true });
    input.addEventListener('input', run);
    const step = (e, from) => {
      const found = [...box.querySelectorAll('a')];
      if (!found.length) return;
      if (e.key === 'Enter' && from === input) { e.preventDefault(); found[0].click(); return; }
      if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
      e.preventDefault();
      const at = found.indexOf(from) + (e.key === 'ArrowDown' ? 1 : -1);
      (at < 0 ? input : found[Math.min(at, found.length - 1)]).focus();
    };
    input.addEventListener('keydown', (e) => step(e, input));
    box.addEventListener('keydown', (e) => step(e, document.activeElement));
  }

  const dialog = document.getElementById('search-box');
  const open = bar.querySelector('.site-search-open');
  const field = dialog.querySelector('input');
  const search = (e) => {
    e.preventDefault();
    closeMenus();
    showMenu(false);
    if (!dialog.open) dialog.showModal();
    field.focus();
    field.select();
  };
  open.setAttribute('role', 'button');
  open.setAttribute('aria-haspopup', 'dialog');
  open.addEventListener('click', search);
  spaceKey(open);
  dialog.querySelector('button').addEventListener('click', () => dialog.close());
  dialog.addEventListener('click', (e) => {                         // beside the box, or a result here
    if (e.target === dialog || e.target.closest('a')) dialog.close();
  });
  document.addEventListener('keydown', (e) => {
    const typing = e.target.closest?.('input:not([type=range]), textarea, select, [contenteditable]');
    if ((e.key === '/' && !typing && !e.ctrlKey && !e.metaKey && !e.altKey)
        || (e.key.toLowerCase() === 'k' && (e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey)) search(e);
  });
})();
