/* GHL: a tool of the mockups' maker, beside vis_audit.js. Loaded into ui/mock/vis/index.html, `visLight(ids)` opens each
   visual's page in a frame, lets it play, and says per step what is lit: the marks at the peak in white (sparks), in
   their own colour (peak), at 3 times (lit), and how many canvases the GPU draws. A step with no spark and no canvas of
   cells is named, since every step is to have something at 1000 nits. Light is drawn only on a display in HDR: run it
   there. */
window.visLight = async (ids, o = {}) => {
  const ticks = o.ticks || 6, out = {}, short = [];
  if (!ids) ids = [...document.querySelectorAll('a[href$=".html"]')].map(a => a.getAttribute('href').replace(/\.html$/, '')).filter(x => /^vis/.test(x));
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const seen = e => { if (!e.isConnected) return false; const b = e.getBoundingClientRect(); if (!b.width && !b.height) return false; for (let a = e; a && a.nodeType === 1; a = a.parentElement) { const cs = getComputedStyle(a); if (cs.display === 'none' || cs.visibility === 'hidden') return false; } return true; };
  for (const id of ids) {
    for (const mode of ['small', 'max']) {
      const f = document.createElement('iframe');
      f.style.cssText = 'position:fixed;left:0;top:0;width:2600px;height:1500px;opacity:.01;pointer-events:none;z-index:-1';
      f.src = `${id}.html?l=${Date.now()}#${mode}`;
      document.body.append(f);
      await new Promise(r => f.onload = r);
      const w = f.contentWindow;
      for (let i = 0; i < 100 && w.document.body.dataset.ready !== '1' && w.document.body.dataset.ready !== 'error'; i++) await sleep(100);
      for (let t = 0; t < ticks && w.V && w.V.tick; t++) { w.V.tick(); await sleep(20); }
      const err = w.document.querySelector('.v-err');
      for (const p of w.document.querySelectorAll('.v-panel')) {
        const n = p.dataset.step, q = sel => [...p.querySelectorAll(sel)].filter(seen).length;
        const r = { spark: q('[data-lit="spark"]'), peak: q('[data-lit="peak"]'), lit: q('[data-lit="lit"],[data-lit="hot"],[data-lit="glow"],[data-lit="focus"]'),
          gpu: [...p.querySelectorAll('canvas')].filter(c => c.__gpu || (() => { try { return !!c.getContext('webgpu'); } catch (e) { return false; } })()).length };
        (out[id] = out[id] || {})[n] = r;
        if (!r.spark && !r.gpu) short.push(`${id} step ${n}`);
      }
      if (err) (out[id] = out[id] || {}).err = err.textContent.slice(0, 300);
      f.remove();
    }
  }
  return { short, out, on: window.matchMedia('(dynamic-range: high)').matches };
};
