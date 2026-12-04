/* GHL: the visuals' mockups, checked while they play. A tool of the mockups' maker, not part of a page.

   Serve ui/ (the `ui-spec` configuration of .claude/launch.json), open /mock/vis/index.html and, in its console:

     const s = document.createElement('script'); s.src = '/tools/vis_audit.js'; document.head.append(s);
     await visAudit()                                   // every page
     await visAudit(['visrule.paths'], { ticks: 120 })  // some, for longer

   Every page is loaded in a frame off screen and played by hand, every step of detail drawn at every tick. Reported:
     over    what leaves its panel's body or its foot, and what the page's own V.audit() finds (words on words)
     moved   what changes its place or its height from one tick to another: a panel whose parts jump cannot be read.
             A box that only grows to the left of a fixed right edge (a number set flush right) is not counted.
     idle    nothing in the page changed at all: the check saw no playing

     await visAway()                                    // every page; or visAway(['vismemo.learning'])

   In the specification a panel is drawn only while it is on screen, and it comes back after frames it was not drawn
   in. Every page is loaded twice and played side by side, in one every panel drawn at every frame, in the other the
   panels by turns left out. Reported: what then differs between the two, words, marks or pixels. A panel that keeps
   something of the run for itself (a history, a sum) differs; the run keeps such things (V.noted). The pages that
   play by the clock stand still here, and are not tried.

   An empty answer is a clean one. */
'use strict';
window.visAudit = async (ids, o = {}) => {
  const ticks = o.ticks || 48, gap = o.gap ?? 50, out = {};
  if (!ids) ids = [...document.querySelectorAll('a[href$=".html"]')].map(a => a.getAttribute('href').replace(/\.html$/, '')).filter(x => /^vis/.test(x));
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  for (const id of ids) {
    const f = document.createElement('iframe');
    f.style.cssText = 'position:fixed;left:-9999px;top:0;width:2600px;height:3200px;visibility:hidden';
    f.src = `${id}.html?audit=${Date.now()}${o.still ? '#still' : ''}`;
    document.body.appendChild(f);
    await new Promise(r => { f.onload = r; });
    const w = f.contentWindow, d = w.document;
    for (let n = 0; !d.body.dataset.ready && n < 200; n++) await sleep(100);
    if (!d.body.dataset.ready) { out[id] = { over: ['not ready after 20 s'] }; f.remove(); continue; }
    const over = new Set(), moved = new Map();
    const tick = () => { w.V.steps.forEach(s => { s.seen = true; }); try { w.V.tick(); } catch (e) { over.add('tick: ' + e.message); } };
    const step = e => { const s = e.closest('.v-step'); return s ? s.dataset.step : '?'; };
    const rect = e => { const r = e.getBoundingClientRect(); return [Math.round(r.left), Math.round(r.top), Math.round(r.right), Math.round(r.height)]; };
    for (let i = 0; i < 3; i++) tick();
    const base = [...d.querySelectorAll('.v-step .v-body *')].filter(e => e.namespaceURI === 'http://www.w3.org/1999/xhtml');
    const at = new Map(base.map(e => [e, rect(e)])), said = new Map(base.map(e => [e, e.textContent]));
    for (let i = 1; i <= ticks; i++) {
      await sleep(gap); tick();
      d.querySelectorAll('.v-step').forEach(s => {
        const b = s.querySelector('.v-body'), ft = s.querySelector('.v-foot');
        if (b && (b.scrollWidth > b.clientWidth + 1 || b.scrollHeight > b.clientHeight + 1)) over.add(`step ${s.dataset.step}: the body is over by ${b.scrollWidth - b.clientWidth} x ${b.scrollHeight - b.clientHeight}`);
        if (ft && ft.scrollWidth > ft.clientWidth + 1) over.add(`step ${s.dataset.step}: the foot is over by ${ft.scrollWidth - ft.clientWidth}: ${ft.textContent.slice(0, 70)}`);
      });
      if (i === 1 || i % 12 === 0 || i === ticks) { try { (w.V.audit() || []).slice(0, 4).forEach(x => over.add(x)); } catch (e) { over.add('audit: ' + e.message); } }
      for (const e of base) {
        if (!e.isConnected) continue;
        const a = at.get(e), r = rect(e), dx = Math.abs(a[0] - r[0]), dy = Math.abs(a[1] - r[1]), dr = Math.abs(a[2] - r[2]), dh = Math.abs(a[3] - r[3]);
        if (dy > 1 || dh > 1 || (dx > 1 && dr > 1)) { const p = moved.get(e) || [0, 0, 0]; moved.set(e, [Math.max(p[0], dx), Math.max(p[1], dy), Math.max(p[2], dh)]); }
      }
    }
    d.querySelectorAll('.v-err').forEach(e => over.add('error: ' + e.textContent.slice(0, 120)));
    const rows = [];
    for (const [e, v] of moved) {
      const p = e.parentElement, pv = moved.get(p);
      if (pv && pv[0] === v[0] && pv[1] === v[1]) continue;                     // carried by its parent: the parent says it
      rows.push(`step ${step(e)}: <${e.tagName.toLowerCase()}${e.className ? '.' + String(e.className).trim().replace(/\s+/g, '.') : ''}> "${(e.textContent || '').slice(0, 30)}" moves ${v[0]} across, ${v[1]} down, its height by ${v[2]}`);
    }
    const idle = !base.some(e => e.isConnected && e.textContent !== said.get(e)) && !o.still;
    const r = {};
    if (over.size) r.over = [...over].slice(0, 8);
    if (rows.length) r.moved = rows.slice(0, 8).concat(rows.length > 8 ? [`and ${rows.length - 8} more`] : []);
    if (idle) r.idle = true;
    if (Object.keys(r).length) out[id] = r;
    f.remove();
  }
  return out;
};
window.visAway = async (ids) => {
  const out = {};
  if (!ids) ids = [...document.querySelectorAll('a[href$=".html"]')].map(a => a.getAttribute('href').replace(/\.html$/, '')).filter(x => /^vis/.test(x));
  const open = async id => {
    const f = document.createElement('iframe');
    f.style.cssText = 'position:fixed;left:-9999px;top:0;width:1100px;height:900px;visibility:hidden';
    f.src = `${id}.html?audit=${Date.now()}#embed-still`;
    document.body.appendChild(f);
    await new Promise(r => { f.onload = r; });
    for (let n = 0; !f.contentDocument.body.dataset.ready && n < 200; n++) await new Promise(r => setTimeout(r, 100));
    return f;
  };
  /* the time a fetch took in this page is measured, and is never twice the same */
  const said = t => t.replace(/[0-9.,]+ (ms|\u00b5s|s) in this page/g, '');
  /* The light of a drawing (vis.js, V.lights) is the page's own: its pictures are made in each page and its masks are
     named in the order the panels were first drawn, so it is left out, and the names it gives the marks with it. A
     canvas the GPU draws reads back empty after its frame: it is compared by the pixels it was given to draw (c.__px). */
  const snap = f => {
    const o = {}, dark = e => !e.closest('.v-light');
    f.contentDocument.querySelectorAll('.v-step').forEach(s => {
      const n = 'step ' + s.dataset.step, b = s.querySelector('.v-panel');
      o[n + ', its words'] = said(b.textContent);
      [...b.querySelectorAll('canvas')].forEach((c, i) => { o[`${n}, canvas ${i + 1}`] = c.__px ? String(f.contentWindow.V.fnv(c.__px())) : c.toDataURL(); });
      [...b.querySelectorAll('svg')].filter(c => !c.ownerSVGElement && dark(c)).forEach((c, i) => {
        const k = c.cloneNode(true); k.querySelectorAll('.v-light').forEach(x => x.remove());
        o[`${n}, drawing ${i + 1}`] = k.outerHTML.replace(/ id="v[lm]\d+"/g, '');
      });
      o[n + ', its classes'] = [...b.querySelectorAll('[class]')].filter(dark).map(e => e.getAttribute('class')).join('|');
      o[n + ', its styles'] = [...b.querySelectorAll('[style]')].filter(dark).map(e => e.getAttribute('style').replace(/min-width:[^;]*;?/g, '')).join('|');
    });
    return o;
  };
  const turns = [[[], 7], [[4], 5], [[], 9], [[1, 2, 3], 5], [[2], 6], [[1, 2, 3, 4], 3]];       // the panels drawn, for so many frames
  for (const id of ids) {
    const A = await open(id), B = await open(id), VA = A.contentWindow.V, VB = B.contentWindow.V, bad = [];
    try {
      for (const [seen, n] of turns) {
        VA.steps.forEach(s => { s.seen = true; }); VB.steps.forEach(s => { s.seen = seen.includes(s.n); });
        for (let i = 0; i < n; i++) { VA.tick(); VB.tick(); }
      }
      const a = snap(A), b = snap(B);
      for (const k in a) if (a[k] !== b[k]) {
        let i = 0; while (i < a[k].length && a[k][i] === b[k][i]) i++;
        bad.push(/canvas/.test(k) ? k : `${k}: "${a[k].slice(Math.max(0, i - 24), i + 36)}" drawn always, "${b[k].slice(Math.max(0, i - 24), i + 36)}" after being away`);
      }
    } catch (e) { bad.push('a frame failed: ' + e.message); }
    for (const f of [A, B]) f.contentDocument.querySelectorAll('.v-err').forEach(e => bad.push('error: ' + e.textContent.slice(0, 120)));
    if (bad.length) out[id] = bad.slice(0, 8);
    A.remove(); B.remove();
  }
  return out;
};
