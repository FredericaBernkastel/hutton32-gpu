/* GHL: the engines at work, as visuals. Copied to ui/mock/vis by ui/tools/mock_vis.py: edit ui/tools/vis/eng.js.
   Built on the paper's own panels: the strips of plain cells (research/tools/fig_tiles.py), the GPU's epoch and one
   workgroup (fig_gpu_tiles.py) and its block diagram of the machine, the events (fig_events.py), the race by run length
   (fig_runlength.py). */
'use strict';
(() => {
const V = window.V, { el, sv, n: N, row, col, cap, tag } = V;
const C = { tiles: 'var(--c-eng-tiles)', gpu: 'var(--c-eng-gpu)', rec: 'var(--c-eng-recursion)', ev: 'var(--c-eng-events)', holo: 'var(--c-holo2)', hot: 'var(--c-hot)', glow: 'var(--c-glow)', ink3: 'var(--c-ink3)' };
/* Light (vis.js): a spark, white at the peak, where something happens now; the peak, in a mark's own colour, for what
   changed and the engine that holds the run; lit, three times, for what carries the numbers now. History, grids and
   words stay at paper white. `spot` puts a spark (or a now-ring) at a point */
const spot = (e, x, y) => { e.setAttribute('cx', (+x).toFixed(1)); e.setAttribute('cy', (+y).toFixed(1)); return e; };
const TERMS = {
  tile: ['Tile', 'A square of 64 × 64 cells. Plain cells keep the universe as the tiles that hold a live cell or lie beside one.'],
  strip: ['Strip', 'Four rows of a tile, 64 cells wide: sixteen strips a tile. A generation steps a strip only if it, or a strip beside it, changed in the generation before.'],
  held: ['Held', 'A tile the engine keeps in memory. A held tile none of whose strips has to be stepped sleeps.'],
  changed: ['Changed', 'A strip whose cells after the generation differ from its cells before it.'],
  generation: ['Generation', 'One application of the rule to every cell at once.'],
};

// ---- viseng.strips: the strips plain cells step, a generation a sample ---------------------------------------------------------
{
  const SER = [[0, 'strips stepped', C.tiles], [2, 'strips changed', C.glow], [1, 'tiles stepped', C.holo]];
  const X = { min: 1, max: 1e5, log: true }, Y = { min: 1, max: 1e4, log: true };
  const axes = (w, h, full, label = true) => {
    const dx = V.decades(1, 1e5), dy = V.decades(1, 1e4);
    return V.plot({ w, h, l: 38, r: 10, t: label ? 16 : 6, b: 30,
      x: Object.assign({ ticks: dx.major, minor: full ? dx.minor : null, fmt: V.ten(), label: 'generations run' }, X),
      y: Object.assign({ ticks: dy.major, minor: full ? dy.minor : null, fmt: V.ten(), label: label ? 'a generation' : null }, Y) });
  };
  /* the lines of the run so far, and the part that grows while the page plays: lit, the strips that changed at the peak,
     and a spark in the ring of the newest sample */
  const lines = (env, P, which) => which.map(k => {
    const [i, , c] = SER[k], f = g => Math.max(1, env.hist(g)[i]), lit = i === 2 ? 'peak' : 'lit';
    P.path('k-c-line', { style: `--e:${c};stroke-width:1`, d: V.hull(P, 1, env.at, f), 'data-lit': lit });
    const tail = P.path('k-c-line', { style: `--e:${c};stroke-width:1`, 'data-lit': lit }), dot = sv('circle', { class: 'k-c-now', r: 3.5, 'data-lit': 'lit' }), sp = V.spark();
    P.marks.append(dot, sp);
    return env2 => { const x = P.X(env2.g), y = P.Y(f(env2.g)); tail.setAttribute('d', V.hull(P, env2.at, env2.g, f)); spot(dot, x, y); spot(sp, x, y); };
  });
  const ceiling = (env, P, text) => {
    const y = Math.round(P.Y(env.j.held * 16)) + .5;
    P.marks.append(sv('path', { class: 'k-lead is-dash', d: `M${P.l},${y}H${P.r}` }));      // a fixed limit: not lit
    if (text) P.axes.append(sv('text', { class: 'k-cap', x: P.l + 6, y: y - 5, style: 'fill:var(--c-hot)' }, text));
  };
  const last = (env, n, i = 0) => { const v = []; for (let g = env.g - n + 1; g <= env.g; g++) v.push(env.hist(g)[i]); return v; };
  const reading = (env) => {
    const r = V.read(''), all = env.j.held * 16;
    return { e: r, set() { const [s, t, c] = env.hist(env.g); r.num.textContent = N(s); V.set(r.words, [`strips stepped in this generation, of ${N(all)}`, el('br'), `${N(c)} of them changed · ${t} of ${env.j.held} tiles stepped`]); } };
  };
  V.def('viseng.strips', {
    packs: ['a'], fps: 12, env: () => V.envA(),
    cost: env => V.costA(env, 'tiles'),
    steps: {
      1(body, env, s) {
        const r = V.read('strips stepped'), m = V.meter(s.bw - 150, s.bh - 4, 3);
        body.append(row([r, el('div', 'v-end', m.svg, { style: 'margin-left:auto' })], 'v-end v-between'));
        return () => { r.num.textContent = N(env.strips(env.g)); m.set(last(env, m.n), env.j.held * 16); };
      },
      2(body, env, s) {
        const r = reading(env), P = axes(s.bw, s.bh - 52, false), up = lines(env, P, [0]);
        ceiling(env, P, `every strip of the ${env.j.held} tiles held: ${N(env.j.held * 16)}`);
        body.append(col([r.e, P.svg], null, { style: '--g:10px' }));
        return () => { r.set(); up.forEach(f => f(env)); };
      },
      3(body, env, s) {
        const r = reading(env), P = axes(s.bw, s.bh - 170, true), up = lines(env, P, [2, 1, 0]), m = V.meter(s.bw - 38, 64, 4);
        ceiling(env, P, `every strip of the ${env.j.held} tiles held: ${N(env.j.held * 16)}`);
        const span = cap('');
        body.append(col([row([r.e, el('div', null, V.keys(SER.map(([, name, c]) => [c, name, 'line'])), { style: 'margin-left:auto' })], 'v-end'), P.svg,
          el('div', null, [m.svg, span], { style: 'padding-left:38px;display:grid;gap:4px' })], null, { style: '--g:10px' }));
        return () => { r.set(); up.forEach(f => f(env)); m.set(last(env, m.n), env.j.held * 16); span.textContent = `strips stepped, a bar a generation: ${N(env.g - m.n + 1)} to ${N(env.g)}`; };
      },
      4(body, env, s) {
        const kv = V.kv(['This generation', ['g', 'generation'], ['held', 'tiles held'], ['tiles', 'tiles stepped'], ['strips', 'strips stepped'], ['share', 'of every strip held'], ['chg', 'strips changed'],
          ['cells', 'cells stepped'], 'The run so far', ['mean', 'strips a generation, mean'], ['low', 'fewest'], ['high', 'most'], 'The engine', ['us', 'a generation takes', V.time(env.j.cost.step)],
          ['fetch', 'this visual\'s data take', V.time(env.j.cost.tiles)]]);
        const t = V.table(['generation', 'tiles stepped', 'strips stepped', 'strips changed'], 'v-num');
        const L = V.wide(body, [kv, el('div', null, [V.h('The last generations'), t], { style: 'display:grid;gap:8px' })], [],
          [V.terms([TERMS.strip, TERMS.tile, TERMS.held, TERMS.changed, TERMS.generation]),
           el('div', null, [V.h('Read from'), el('p', 'k-body', ['Every held tile reports the strips its last generation stepped and those that changed (', V.file('Universe::cell_tiles'),
             '). The run so far is the engine\'s count of every generation since the pattern was loaded.'], { style: 'margin:8px 0 0' })])]);
        const P = axes(L.mw, 700, true), up = lines(env, P, [2, 1, 0]);
        ceiling(env, P, `every strip of the ${env.j.held} tiles held: ${N(env.j.held * 16)}`);
        // the last 256 generations, on a linear scale
        const Q = V.plot({ w: L.mw, h: 380, l: 38, r: 10, t: 16, b: 30, x: { min: 0, max: 256, ticks: [0, 32, 64, 96, 128, 160, 192, 224, 256], fmt: v => v ? '−' + (256 - v) : 'now − 256', label: 'generations ago' },
          y: { min: 0, max: 1200, ticks: [0, 200, 400, 600, 800, 1000, 1200], label: 'a generation, the last 256' } });
        const recent = SER.map(([i, , c]) => [i, Q.path('k-c-line', { style: `--e:${c};stroke-width:1.25`, 'data-lit': i === 2 ? 'peak' : 'lit' }), V.spark()]);
        Q.marks.append(...recent.map(q => q[2]));                     // the sparks over every line: the newest samples
        L.M.append(row([V.keys(SER.map(([, name, c]) => [c, name, 'line'])), cap('both axes logarithmic: a decade a step, the lines between at 2 to 9')], 'v-between v-end'), P.svg, Q.svg);
        let sum = 0, lo = 1e9, hi = 0;
        for (let g = 1; g <= env.at; g++) { const v = env.strips(g); sum += v; if (v < lo) lo = v; if (v > hi) hi = v; }
        return () => {
          const [st, ti, ch] = env.hist(env.g), all = env.j.held * 16;
          kv.put.g(N(env.g)); kv.put.held(N(env.j.held)); kv.put.tiles(N(ti)); kv.put.strips(N(st)); kv.put.share(V.pct(st, all)); kv.put.chg(N(ch)); kv.put.cells(N(st * 256));
          kv.put.mean(V.fx(sum / env.at, 1)); kv.put.low(N(lo)); kv.put.high(N(hi));
          up.forEach(f => f(env));
          for (const [i, p, sp] of recent) { let d = ''; for (let k = 0; k <= 256; k++) d += (k ? 'L' : 'M') + Q.X(k).toFixed(1) + ',' + Q.Y(env.hist(env.g - 256 + k)[i]).toFixed(1); p.setAttribute('d', d); spot(sp, Q.X(256), Q.Y(env.hist(env.g)[i])); }
          const rows = []; for (let g = env.g; g > env.g - 14; g--) { const h = env.hist(g); rows.push({ on: g === env.g, cells: [N(g), h[1], N(h[0]), N(h[2])] }); }
          t.fill(rows);
        };
      },
    },
  });
}
// ---- what the engine visuals share --------------------------------------------------------------------------------------------
const GRIDC = '#1B3550';
const tx = (x, y, s, anchor, fill = C.ink3, cls = 'k-cap') => sv('text', { class: cls, x, y, 'text-anchor': anchor, style: `fill:${fill}` }, s);
const key = (style, text, cls) => el('span', 'v-key', [el('i', cls || null, null, { style }), text]);
const keys = (...k) => el('div', 'v-keys', k);
const pop16 = v => V.pop(v & 0xFFFF);
const side = (kids, w) => el('div', 'v-col', kids, { style: `--g:10px;width:${w}px;flex:none` });
const block = (title, kids) => el('div', null, [V.h(title)].concat(kids), { style: 'display:grid;gap:8px' });
const readFrom = (...parts) => el('div', null, [V.h('Read from'), el('p', 'k-body', parts, { style: 'margin:8px 0 0' })]);
const f1 = v => v.toFixed(1);
/* sparks at the corners of a rectangle that is the one now, put after it in `svg`: returns their setter (x, y, w, h) */
const corners = svg => { const s = [0, 1, 2, 3].map(() => V.spark()); svg.append(...s); return (x, y, w, h) => s.forEach((e, k) => spot(e, k & 1 ? x + w : x, k & 2 ? y + h : y)); };
/* an engine's swatch among words. Lit (the engine that holds the run), it is a drawing, which is what V.lights lights;
   otherwise a box, as before */
const sw8 = (c, lit) => lit ? sv('svg', { width: 8, height: 8, viewBox: '0 0 8 8', style: 'display:inline-block;margin-right:6px;overflow:visible' }, sv('rect', { width: 8, height: 8, style: `fill:var(${c})`, 'data-lit': lit }))
  : el('i', null, null, { style: `display:inline-block;width:8px;height:8px;margin-right:6px;background:var(${c})` });

// ---- viseng.selection: the rectangle selected, whole, as a miniature: its cells, the tiles it lies on and their strips -------------------
{
  const TILE = 64, STRIP = 4;
  /* The rectangle of the drawing (pack a's `sel`: one a person might have drawn, on no grid of the engine's), the tiles it
     lies on, and what is counted in it: once a generation, whichever panel asks first. With nothing selected the visual shows
     the tile under the cursor, which is a rectangle like any other. */
  const selOf = env => {
    if (env.sel) return env.sel;
    const [x, y, w, h] = env.j.sel, S = { x, y, w, h, n: w * h, buf: new Uint8Array(w * h), nxt: new Uint8Array(w * h), by: new Uint32Array(32), tiles: [], at: null };
    for (let Y = Math.floor(y / TILE) * TILE; Y < y + h; Y += TILE) for (let X = Math.floor(x / TILE) * TILE; X < x + w; X += TILE) {
      const t = { X, Y, i: env.j.tiles.findIndex(q => q[0] === X && q[1] === Y), x0: Math.max(X, x), x1: Math.min(X + TILE, x + w), y0: Math.max(Y, y), y1: Math.min(Y + TILE, y + h) };
      t.s0 = (t.y0 - Y) >> 2; t.s1 = (t.y1 - Y + STRIP - 1) >> 2; t.cells = (t.x1 - t.x0) * (t.y1 - t.y0);      // its strips that reach into the rectangle
      S.tiles.push(t);
    }
    S.held = S.tiles.filter(t => t.i >= 0).length;
    S.strips = S.tiles.reduce((a, t) => a + (t.i < 0 ? 0 : t.s1 - t.s0), 0);
    S.xs = [...new Set(S.tiles.map(t => t.X))].filter(v => v > x); S.ys = [...new Set(S.tiles.map(t => t.Y))].filter(v => v > y);   // the tiles' edges inside it
    S.read = () => {
      if (S.at === env.g) return S;
      S.at = env.g;
      env.sim.read(x - env.fx, y - env.fy, w, h, S.buf); env.sim.other(x - env.fx, y - env.fy, w, h, S.nxt);
      S.by.fill(0); let nx = 0;
      for (let k = 0; k < S.n; k++) { S.by[S.buf[k]]++; if (S.buf[k] !== S.nxt[k]) nx++; }
      S.live = S.n - S.by[0]; S.next = nx; S.stepped = S.changed = S.awake = 0;
      for (const t of S.tiles) {
        t.need = t.i < 0 ? 0 : env.need(t.i); t.chg = t.i < 0 ? 0 : env.chg(t.i); t.on = t.i >= 0 && !!(env.flag(t.i) & 1);
        t.ns = t.nc = 0; for (let s = t.s0; s < t.s1; s++) { t.ns += t.need >> s & 1; t.nc += t.chg >> s & 1; }
        S.stepped += t.ns; S.changed += t.nc; if (t.on) S.awake++;
      }
      return S;
    };
    return env.sel = S;
  };
  /* what the run keeps of the rectangle, a generation an entry: live cells, cells the next generation changes, strips stepped, strips changed */
  const setup = async () => {
    const env = await V.envA(), S = selOf(env);
    env.selH = [];
    return V.noted(env, () => { S.read(); if (env.f === 0) env.selH.length = 0; env.selH[env.f] = [S.live, S.next, S.stepped, S.changed]; });
  };
  const place = S => `x ${S.x} to ${S.x + S.w - 1}, y ${S.y} to ${S.y + S.h - 1}`;
  /* The rectangle's cells, `z` pixels a cell (with `icons`, Golly's own at z - 1). Over them the edges of the tiles it lies on
     and, on each tile's left edge, a mark a strip of the tile: dim where the last generation stepped it, full where it changed.
     A tile the rectangle's left side cuts has its marks in the margin. The frame in the accent is the word under the cursor.
     Lit: the strips stepped, those that changed at the peak (the cells that changed glow by themselves), and the word's
     frame, with a spark at its start: what the cursor is on. */
  const picture = (env, S, z, o = {}) => {
    const G = 9, more = o.icons ? 1 : 0, pw = S.w * z + more, ph = S.h * z + more, lab = o.names ? 44 : 0, low = o.names ? 18 : 0;
    const R = o.icons ? V.iconCells(S.w, S.h, z - 1) : V.raster(S.w, S.h, z);
    R.c.style.left = G + 'px';
    const svg = sv('svg', { width: G + pw + lab, height: ph + low, viewBox: `0 0 ${G + pw + lab} ${ph + low}` });
    const X = c => G + (c - S.x) * z, Y = c => (c - S.y) * z;
    let edge = '', lines = '';
    for (const v of S.xs) edge += `M${X(v) + .5},0V${ph}`;
    for (const v of S.ys) edge += `M${G},${Y(v) + .5}H${G + pw}`;
    if (o.strips) for (let c = Math.ceil((S.y + 1) / STRIP) * STRIP; c < S.y + S.h; c += STRIP) if (c % TILE) lines += `M${G},${Y(c) + .5}H${G + pw}`;
    const ps = sv('path', { style: `fill:${C.tiles};fill-opacity:.5`, 'data-lit': 'lit' }), pc = sv('path', { style: `fill:${C.tiles}`, 'data-lit': 'peak' });
    svg.append(sv('path', { style: `fill:none;stroke:${C.tiles};stroke-opacity:.18`, d: lines }), sv('path', { style: `fill:none;stroke:${C.tiles};stroke-opacity:.65`, d: edge }),
      sv('rect', { class: 'k-g-tick', x: G - .5, y: -.5, width: pw + 1, height: ph + 1 }), ps, pc);
    const w0 = Math.max(env.word.x, S.x), w1 = Math.min(env.word.x + 32, S.x + S.w);
    if (w1 > w0 && env.word.y >= S.y && env.word.y < S.y + S.h)
      svg.append(sv('rect', { x: X(w0) - .5, y: Y(env.word.y) - 1.5, width: (w1 - w0) * z + 1, height: z + 3, style: 'fill:none;stroke:var(--c-accent)', 'data-lit': 'lit' }),
        V.spark(1.6, { cx: X(w0) - .5, cy: Y(env.word.y) + z / 2 }));
    if (o.names) {
      /* its sides, and the tiles' edges inside it where a name has room between the sides' names */
      svg.append(tx(X(S.x), ph + 14, 'x ' + S.x, 'start'), tx(G + pw, ph + 14, 'x ' + (S.x + S.w - 1), 'end'), tx(G + pw + 7, 9, 'y ' + S.y, 'start'), tx(G + pw + 7, ph, 'y ' + (S.y + S.h - 1), 'start'));
      for (const v of S.xs) if (X(v) - X(S.x) > 44 && G + pw - X(v) > 84) svg.append(tx(X(v), ph + 14, 'x ' + v, 'start'));
      for (const v of S.ys) if (Y(v) > 22 && ph - Y(v) > 16) svg.append(tx(G + pw + 7, Y(v) + 3.5, 'y ' + v, 'start'));
    }
    return { e: V.stage(G + pw + lab, ph + low, [R.c, svg]), set() {
      S.read();
      if (o.icons) R.draw(S.buf, GRIDC); else R.cells(S.buf, S.w, 0, 0, env.pal).flush();
      let a = '', b = '';
      for (const t of S.tiles) {
        const m = t.X <= S.x ? [2, 5] : [X(t.x0) - 1, 3];            // in the margin, or on the tile's edge
        for (let s = t.s0; s < t.s1; s++) {
          const y0 = Y(Math.max(t.Y + s * STRIP, S.y)) + 1, y1 = Y(Math.min(t.Y + (s + 1) * STRIP, S.y + S.h)) - 1;
          if (y1 <= y0 || !(t.need >> s & 1)) continue;
          const d = `M${m[0]},${y0}h${m[1]}V${y1}h${-m[1]}z`;
          if (t.chg >> s & 1) b += d; else a += d;
        }
      }
      ps.setAttribute('d', a); pc.setAttribute('d', b);
    } };
  };
  /* the whole universe, `k` cells a pixel: a pixel has the colour of a live cell of its block, at two fifths of it outside
     the rectangle. The warm frame is the rectangle, lit, a spark at its corner: where the selection is. (A pixel whose
     colour changed glows, as cells do.) */
  const locator = (env, S, k) => {
    const far = env.palFar || (env.palFar = env.pal.map(c => c ? (255 << 24 | ((c >> 16 & 255) * .4) << 16 | ((c >> 8 & 255) * .4) << 8 | (c & 255) * .4) >>> 0 : 0));
    const w = env.FW / k, h = env.FH / k, R = V.raster(w, h, 1), svg = sv('svg', { width: w, height: h, viewBox: `0 0 ${w} ${h}` });
    const x0 = Math.floor((S.x - env.fx) / k), y0 = Math.floor((S.y - env.fy) / k), x1 = Math.ceil((S.x + S.w - env.fx) / k), y1 = Math.ceil((S.y + S.h - env.fy) / k);
    svg.append(sv('rect', { class: 'k-g-tick', x: .5, y: .5, width: w - 1, height: h - 1 }), sv('rect', { x: x0 - .5, y: y0 - .5, width: x1 - x0 + 1, height: y1 - y0 + 1, style: `fill:none;stroke:${C.hot}`, 'data-lit': 'lit' }),
      V.spark(1.6, { cx: x0 - .5, cy: y0 - .5 }));
    return { e: V.stage(w, h, [R.c, svg]), set() {
      const c = env.sim.all(), W = env.FW, d = R.d;
      for (let py = 0, i = 0; py < h; py++) for (let px = 0; px < w; px++, i++) {
        let v = 0;
        for (let yy = py * k; !v && yy < py * k + k; yy++) for (let o = yy * W + px * k, e = o + k; o < e; o++) if (c[o]) { v = c[o]; break; }
        d[i] = (px >= x0 && px < x1 && py >= y0 && py < y1 ? env.pal : far)[v];
      }
      R.flush();
    } };
  };
  /* the live cells by state, one bar: a part a state, in the state's own colour and in the order of the states' numbers;
     lit, as values of now */
  const byState = (env, S, w, h = 10) => {
    const st = env.j.sel_states, svg = sv('svg', { width: w, height: h, viewBox: `0 0 ${w} ${h}` }), parts = st.map(s => sv('rect', { y: 0, height: h, style: `fill:rgb(${env.rgb[s].join(',')})`, 'data-lit': 'lit' }));
    svg.append(sv('rect', { x: 0, y: 0, width: w, height: h, style: 'fill:var(--k-chrome);fill-opacity:.12' }), ...parts);
    return { svg, set() { let x = 0; st.forEach((s, q) => { const pw = S.live ? S.by[s] / S.live * w : 0; parts[q].setAttribute('x', x.toFixed(1)); parts[q].setAttribute('width', pw.toFixed(1)); x += pw; }); } };
  };
  const chip = (s, size = 15) => {
    const c = el('canvas', 'v-px', null, { width: size, height: size, style: `width:${size}px;height:${size}px;background:#000;outline:1px solid ${GRIDC}` });
    c.getContext('2d').drawImage(V.icons[size], (s - 1) * size, 0, size, size, 0, 0, size, size);
    return el('span', 'v-key', [c, el('b', null, String(s))]);
  };
  const legend = () => keys(key(`--sw:${C.tiles};opacity:.5;width:4px`, 'strip stepped'), key(`--sw:${C.tiles};width:4px`, 'changed'), key(`--sw:${C.tiles};opacity:.65`, 'a tile\'s edge', 'is-line'),
    key('--sw:var(--c-accent)', 'the cursor\'s word', 'is-ring'));
  const seen = (e, text) => el('div', null, [e, cap(text, 'k-dim')], { style: 'display:grid;gap:4px' });
  V.def('viseng.selection', {
    packs: ['a', 'icons'], fps: 12, env: setup, cost: env => V.costA(env, 'tiles'),
    steps: {
      1(body, env) {
        const S = selOf(env), r = V.read(''), L = locator(env, S, 16);
        r.words.style.maxWidth = '126px';
        // a gap of 8: with four figures of live cells the reading and the locator need 1 to 2 pixels more than the body has
        body.append(row([r, el('div', null, L.e, { style: 'margin-left:auto;padding-bottom:2px' })], 'v-end', { style: '--g:8px' }));
        return () => { S.read(); L.set(); r.num.textContent = N(S.live); V.set(r.words, [`live cells of ${N(S.n)} selected`, el('br'), `${S.stepped} of ${S.strips} strips stepped`]); };
      },
      2(body, env) {
        const S = selOf(env), p = picture(env, S, 2), r = V.read(''), L = locator(env, S, 8);
        r.classList.add('is-stack');
        body.append(col([row([p.e, el('div', 'v-col', [r, seen(L.e, 'where it lies')], { style: '--g:12px' })], null, { style: '--g:12px' }), legend(),
          cap(`${place(S)} · ${S.w} × ${S.h} cells · 2 pixels a cell`, 'k-dim')], null, { style: '--g:8px' }));
        return () => { p.set(); L.set(); r.num.textContent = N(S.live); V.set(r.words, [`live cells of ${N(S.n)}`, el('br'), `${S.stepped} of ${S.strips} strips`, el('br'), `stepped · ${S.changed} changed`]); };
      },
      3(body, env) {
        const S = selOf(env), p = picture(env, S, 4, { names: true, strips: true }), L = locator(env, S, 4), B = byState(env, S, 260);
        const kv = V.kv([['at', 'from cell', `${S.x}, ${S.y}`], ['size', 'cells', `${S.w} × ${S.h}`], ['live', 'live cells'], ['next', 'the next generation changes'], ['tiles', 'tiles it lies on', `${S.tiles.length}`],
          ['awake', 'of them stepped'], ['need', 'their strips in it, stepped'], ['chg', 'changed']]);
        body.append(col([row([p.e, side([kv, seen(L.e, 'the universe, 4 cells a pixel · framed: the selection')], 212)], null, { style: '--g:16px' }),
          row([legend(), el('div', null, [cap('live cells by state, in the states\' colours', 'k-dim'), B.svg], { style: 'display:grid;gap:4px;margin-left:auto' })], 'v-end')], null, { style: '--g:8px' }));
        return () => {
          p.set(); L.set(); B.set();
          kv.put.live(N(S.live)); kv.put.next(N(S.next)); kv.put.awake(`${S.awake} of ${S.held}`); kv.put.need(`${S.stepped} of ${S.strips}`); kv.put.chg(S.changed);
        };
      },
      4(body, env) {
        const S = selOf(env), p = picture(env, S, 8, { names: true, strips: true, icons: true }), L = locator(env, S, 2), st = env.j.sel_states;
        const kv = V.kv(['The selection', ['at', 'from cell', `${S.x}, ${S.y}`], ['to', 'to cell', `${S.x + S.w - 1}, ${S.y + S.h - 1}`], ['size', 'cells', `${S.w} × ${S.h}`], ['all', 'cells in all', N(S.n)], ['g', 'generation'],
          ['live', 'live cells'], ['next', 'cells the next generation changes'],
          'Its tiles', ['tiles', 'tiles it lies on', `${S.tiles.length}`], ['awake', 'stepped in the last generation'], ['in', 'their strips that reach into it', N(S.strips)], ['need', 'of those, stepped'], ['chg', 'changed'],
          'The engine', ['fetch', 'this visual\'s data take', V.time(env.j.cost.tiles)]]);
        const tt = V.table(['tile', 'cells of it', 'strips in it', 'stepped', 'changed'], 'v-num', S.tiles.length), ts = V.table(['state', 'cells', 'of the live'], 'v-num', st.length), chips = st.map(s => V.td(chip(s)));
        const W = V.wide(body, [kv, block('The tiles it lies on', tt)], [], [V.terms([['Selection', 'A rectangle of cells a person has marked in the viewport, of any size and anywhere. It lies on no grid of the engine\'s: the tiles it touches are cut by its sides.'],
          TERMS.tile, TERMS.strip, TERMS.held, TERMS.changed, TERMS.generation]),
          readFrom('The cells are the viewport\'s own. Every held tile reports the strips its last generation stepped and those that changed (', V.file('Universe::cell_tiles'),
            '); the visual keeps the strips that reach into the rectangle. States are drawn with the icons of ', V.file('Hutton32b.rule'), ', which has the same states.')]);
        const mw = 9 + S.w * 8 + 1 + 44, qw = Math.floor((mw - 24) / 2), xa = { min: 0, max: 256, ticks: [0, 64, 128, 192, 256], fmt: v => N(env.at + v), label: 'generation' };
        const Q = V.plot({ w: qw, h: 300, l: 34, r: 10, t: 18, b: 30, x: xa, y: { min: 0, max: S.strips, ticks: [0, .25, .5, .75, 1].map(v => Math.round(v * S.strips)), label: 'strips in the selection, a generation' } });
        const top = Math.ceil(env.j.sel_most / 20) * 20;
        const Q2 = V.plot({ w: qw, h: 300, l: 44, r: 10, t: 18, b: 30, x: xa, y: { min: 0, max: top, ticks: [0, .25, .5, .75, 1].map(v => v * top), label: 'cells the next generation changes' } });
        const ln = Q.path('k-c-line', { style: `--e:${C.tiles};stroke-width:1.25`, 'data-lit': 'lit' }), lc = Q.path('k-c-line', { style: `--e:${C.glow};stroke-width:1`, 'data-lit': 'peak' }), l2 = Q2.path('k-c-line', { style: `--e:${C.holo};stroke-width:1.25`, 'data-lit': 'lit' });
        const ends = [V.spark(), V.spark(), V.spark()];               // the newest samples
        Q.marks.append(ends[0], ends[1]); Q2.marks.append(ends[2]);
        W.M.append(row([el('div', 'v-col', [p.e, row([legend(), cap(`${place(S)} · 8 pixels a cell, a state its icon`, 'k-dim')], 'v-between', { style: `width:${mw}px` }),
          row([el('div', 'v-col', [Q.svg, keys(key(`--sw:${C.tiles}`, 'strips stepped', 'is-line'), key(`--sw:${C.glow}`, 'strips changed', 'is-line'))], { style: '--g:8px' }), Q2.svg], null, { style: '--g:24px' })], { style: '--g:12px' }),
          side([seen(L.e, 'the universe, 2 cells a pixel · framed: the selection'), block('Its live cells by state', ts)], 416)], null, { style: '--g:28px' }));
        return () => {
          p.set(); L.set(); const H = env.selH;
          let a = '', b = '', c = '';
          for (let f = 0; f <= env.f; f++) { const q = H[f] || [0, 0, 0, 0], m = f ? 'L' : 'M'; a += m + f1(Q.X(f)) + ',' + f1(Q.Y(q[2])); b += m + f1(Q.X(f)) + ',' + f1(Q.Y(q[3])); c += m + f1(Q2.X(f)) + ',' + f1(Q2.Y(q[1])); }
          ln.setAttribute('d', a); lc.setAttribute('d', b); l2.setAttribute('d', c);
          const q = H[env.f] || [0, 0, 0, 0]; spot(ends[0], Q.X(env.f), Q.Y(q[2])); spot(ends[1], Q.X(env.f), Q.Y(q[3])); spot(ends[2], Q2.X(env.f), Q2.Y(q[1]));
          kv.put.g(N(env.g)); kv.put.live(N(S.live)); kv.put.next(N(S.next)); kv.put.awake(`${S.awake} of ${S.held}`); kv.put.need(`${S.stepped} of ${S.strips}`); kv.put.chg(S.changed);
          tt.fill(S.tiles.map(t => ({ on: t.nc > 0, cells: [`${t.X / TILE}, ${t.Y / TILE}`, N(t.cells), t.s1 - t.s0, t.on ? t.ns : 'asleep', t.nc] })));
          ts.fill(st.map((s, q) => [chips[q], N(S.by[s]), V.pct(S.by[s], S.live)]));
        };
      },
    },
  });
}

// ---- viseng.work: every tile as a point, by its live cells and the strips of it the last generation stepped ----------------------------
{
  const FULL = 4096, EVERY = 16;
  const stats = env => {
    if (env.workF !== env.f) {
      env.workF = env.f; const live = env.live(), t = [];
      for (let i = 0; i < env.N; i++) t.push([live[i], pop16(env.need(i)), env.flag(i) & 1, i]);
      env.work = t;
    }
    return env.work;
  };
  const cursor = env => { const X = Math.floor(env.word.x / 64) * 64, Y = Math.floor(env.word.y / 64) * 64; return env.j.tiles.findIndex(t => t[0] === X && t[1] === Y); };
  /* the main window's drawing (mock_main.work): a fibre from every tile to the root of the stepped tiles or of the sleeping ones */
  const scatter = (env, w, h, o = {}) => {
    const x0 = 30, x1 = w - 12, y0 = o.names ? 40 : 24, y1 = h - 48, rootY = h - 16, bx = p => x0 + (x1 - x0) * p / FULL, by = k => y1 - (y1 - y0) * k / EVERY;
    const fibre = (rx, x, y) => `M${f1(rx)},${rootY}C${f1(rx)},${f1(rootY - .62 * (rootY - y))} ${f1(x)},${f1(y + .3 * (rootY - y))} ${f1(x)},${f1(y)}`;
    const svg = sv('svg', { width: w, height: h, viewBox: `0 0 ${w} ${h}` });
    const yt = o.fine ? [0, 4, 8, 12, 16] : [0, 8, 16], xt = o.fine ? [0, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096] : [0, 1024, 2048, 3072, 4096];
    svg.append(sv('path', { class: 'k-c-grid', d: yt.map(k => `M${x0 - 6},${f1(by(k))}H${x1}`).join('') }), sv('path', { class: 'k-g-tick', d: xt.map(p => `M${f1(bx(p))},${y0 - 5}v5`).join('') }));
    yt.forEach(k => svg.append(tx(x0 - 10, by(k) + 3.5, String(k), 'end')));
    xt.forEach(p => svg.append(tx(bx(p), y0 - 9, N(p), p === FULL ? 'end' : 'middle')));
    if (o.names) svg.append(tx(0, 10, 'strips stepped, of 16', 'start', C.ink3, 'k-tag'), tx(x1, 10, 'live cells in the tile, of 4,096', 'end', C.ink3, 'k-tag'));
    /* the tiles stepped, their fibres and points, are lit and their root at the peak; the tiles asleep are not. The tile
       under the cursor is ringed, lit, a spark at its point */
    const r = o.r || 1.3, G = [[C.tiles, 'stepped', .3], ['var(--k-chrome2)', 'asleep', .76]].map(([colour, name, at]) => {
      const lit = name === 'stepped' ? 'lit' : null;
      const rx = x0 + (x1 - x0) * at, fib = sv('path', { class: 'k-c-fib', 'data-lit': lit }), pts = sv('path', { class: 'k-c-pt', 'data-lit': lit }), n = sv('tspan', { style: 'font-size:10px;fill:var(--c-ink3)' });
      svg.append(sv('g', { style: `--e:${colour}` }, [fib, pts, sv('circle', { class: 'k-g-ring', cx: rx, cy: rootY, r: 9 }), sv('circle', { class: 'k-c-dot', cx: rx, cy: rootY, r: 2.4, 'data-lit': lit && 'peak' })]),
        sv('text', { x: rx - 16, y: rootY + 4, 'text-anchor': 'end', style: `font:600 12px var(--c-font);fill:${name === 'stepped' ? colour : 'var(--c-ink2)'}` }, [name + ' ', n]));
      return { rx, fib, pts, n };
    });
    const nowP = sv('path', { class: 'k-c-now', 'data-lit': 'lit' }), nowC = sv('circle', { class: 'k-c-now', r: 4.5, 'data-lit': 'lit' }), sp = V.spark(), cur = cursor(env);
    svg.append(nowP, nowC, sp);
    return { svg, set() {
      const t = stats(env), d = [['', '', 0], ['', '', 0]];
      for (const [live, strips, stepped] of t) {
        const k = stepped ? 0 : 1, x = bx(live), y = by(strips);
        d[k][0] += fibre(G[k].rx, x, y); d[k][1] += `M${f1(x - r)},${f1(y)}a${r},${r} 0 1,0 ${2 * r},0a${r},${r} 0 1,0 ${-2 * r},0`; d[k][2]++;
      }
      G.forEach((g, k) => { g.fib.setAttribute('d', d[k][0]); g.pts.setAttribute('d', d[k][1]); g.n.textContent = d[k][2]; });
      const c = t[cur], x = bx(c[0]), y = by(c[1]);
      nowP.setAttribute('d', fibre(G[c[2] ? 0 : 1].rx, x, y)); spot(nowC, x, y); spot(sp, x, y);
    } };
  };
  const under = env => { const c = stats(env)[cursor(env)], T = env.j.tiles[c[3]]; return `under the cursor: tile ${T[0] / 64}, ${T[1] / 64}, ${N(c[0])} live cells, ${c[1]} strips stepped`; };
  const cost = env => `fetched every generation · ${V.time(env.j.cost.tiles + env.j.cost.cells)}`;
  V.def('viseng.work', {
    packs: ['a'], fps: 12, env: () => V.envA(), cost,
    steps: {
      1(body, env, s) {
        const r = V.read(`of ${env.j.held} tiles stepped`), m = V.meter(s.bw - 150, s.bh - 4, 3);
        body.append(row([r, el('div', null, m.svg, { style: 'margin-left:auto' })], 'v-end'));
        return () => { r.num.textContent = env.hist(env.g)[1]; const v = []; for (let g = env.g - m.n + 1; g <= env.g; g++) v.push(env.hist(g)[1]); m.set(v, env.j.held); };
      },
      2(body, env, s) {
        const p = scatter(env, s.bw, s.bh - 22, { names: true }), c = cap('', 'k-dim');
        body.append(col([p.svg, c], null, { style: '--g:6px' }));
        return () => { p.set(); c.textContent = under(env); };
      },
      3(body, env, s) {
        const p = scatter(env, s.bw, s.bh - 26, { names: true, fine: true, r: 1.8 }), c = cap('');
        body.append(col([p.svg, row([c, keys(key('--sw:var(--c-hot)', 'the tile under the cursor', 'is-ring'))], 'v-between')], null, { style: '--g:8px' }));
        return () => { p.set(); c.textContent = under(env); };
      },
      4(body, env) {
        const kv = V.kv(['This generation', ['g', 'generation'], ['held', 'tiles held', env.j.held], ['st', 'tiles stepped'], ['as', 'tiles asleep'], ['strips', 'strips stepped'], ['live', 'live cells in the tiles held'],
          'Under the cursor', ['tile', 'tile'], ['tl', 'live cells'], ['ts', 'strips stepped'], 'The engine', ['fetch', 'this visual\'s data take', V.time(env.j.cost.tiles + env.j.cost.cells)]]);
        const t = V.table(['tile', 'live cells', 'strips stepped', 'changed'], 'v-num');
        const L = V.wide(body, [kv, block('The tiles that stepped most', t)], [], [V.terms([TERMS.tile, TERMS.strip, TERMS.held, ['Asleep', 'A held tile the generation left out: none of its strips had to be stepped.'],
          ['Fibre', 'A line from a tile to the root of its kind, stepped or asleep: it carries no number, it shows at a glance how the tiles divide.']]),
          readFrom('The strips are each held tile\'s own report (', V.file('Universe::cell_tiles'), '); a tile\'s live cells are counted in the cells the viewport fetched.')]);
        const p = scatter(env, L.mw, 900, { names: true, fine: true, r: 3 });
        L.M.append(p.svg, keys(key('--sw:var(--c-hot)', 'the tile under the cursor', 'is-ring'), key(`--sw:${C.tiles}`, 'a tile the generation stepped', 'is-dot'), key('--sw:var(--k-chrome2)', 'a tile asleep', 'is-dot')));
        return () => {
          p.set(); const T = stats(env), c = T[cursor(env)]; let st = 0, strips = 0, live = 0;
          for (const [l, s2, f] of T) { st += f; strips += s2; live += l; }
          kv.put.g(N(env.g)); kv.put.st(st); kv.put.as(env.N - st); kv.put.strips(N(strips)); kv.put.live(N(live));
          kv.put.tile(`${env.j.tiles[c[3]][0] / 64}, ${env.j.tiles[c[3]][1] / 64}`); kv.put.tl(N(c[0])); kv.put.ts(`${c[1]} of 16`);
          t.fill(T.slice().sort((a, b) => b[1] - a[1] || b[0] - a[0]).slice(0, 18).map(r => ({ on: r[3] === c[3], cells: [`${env.j.tiles[r[3]][0] / 64}, ${env.j.tiles[r[3]][1] / 64}`, N(r[0]), r[1], pop16(env.chg(r[3]))] })));
        };
      },
    },
  });
}

// ---- viseng.events: the cells the events evaluate, a turmite on its highway ------------------------------------------------------------
{
  /* the cells, those that changed glowing; the cells evaluated framed, the frames at the peak, and a spark amid them: the
     turmite's head, where the events are handled */
  const picture = (env, z) => {
    const w = env.FW * z, h = env.FH * z, R = V.raster(env.FW, env.FH, z), ov = V.canvas(w, h, null, { light: true }), colour = V.css('--c-eng-events');
    const svg = sv('svg', { width: w, height: h, viewBox: `0 0 ${w} ${h}` }), sp = V.spark();
    svg.append(sp);
    return { e: V.stage(w, h, [R.c, ov, svg]), w, h, set() {
      R.cells(env.cells, env.FW, 0, 0, env.pal).flush();
      const c = ov.ctx, L = ov.lit; c.clearRect(0, 0, w, h); L.clearRect(0, 0, w, h); c.strokeStyle = colour; L.strokeStyle = V.LIT.peak; c.lineWidth = L.lineWidth = 1;
      let sx = 0, sy = 0;
      const n = env.events((x, y) => { c.strokeRect(x * z - 1.5, y * z - 1.5, z + 3, z + 3); L.strokeRect(x * z - 1.5, y * z - 1.5, z + 3, z + 3); sx += x; sy += y; });
      sp.style.display = n ? '' : 'none'; if (n) spot(sp, (sx / n + .5) * z, (sy / n + .5) * z);
    } };
  };
  /* the run so far: the cells evaluated a generation, and the cells of the grid the engine keeps */
  const chart = (env, w, h, full) => {
    const dx = V.decades(1, 1e5), dy = V.decades(1, 1e5);
    const P = V.plot({ w, h, l: 38, r: 10, t: 18, b: 30, x: { min: 1, max: 1e5, log: true, ticks: dx.major, minor: full ? dx.minor : null, fmt: V.ten(), label: 'generations run' },
      y: { min: 1, max: 1e5, log: true, ticks: dy.major, minor: full ? dy.minor : null, fmt: V.ten(), label: 'cells' } });
    const ev = g => Math.max(1, env.series(g));
    // the two series lit, a spark in the ring of each one's newest sample
    P.path('k-c-line', { style: `--e:${C.ev};stroke-width:1`, d: V.hull(P, 1, env.j.at, ev), 'data-lit': 'lit' });
    const tail = P.path('k-c-line', { style: `--e:${C.ev};stroke-width:1`, 'data-lit': 'lit' }), grid = P.path('k-c-line', { style: '--e:var(--c-ink);stroke-width:1;stroke-opacity:.8', 'data-lit': 'lit' });
    const d1 = sv('circle', { class: 'k-c-now', r: 3.5, 'data-lit': 'lit' }), d2 = sv('circle', { class: 'k-c-now', r: 3.5, 'data-lit': 'lit' }), s1 = V.spark(), s2 = V.spark();
    P.marks.append(d1, d2, s1, s2);
    return { svg: P.svg, set() {
      tail.setAttribute('d', V.hull(P, env.j.at, env.g, ev));
      let d = '', last = 0;
      for (const [from, cells] of env.j.grid) { if (from > env.g) break; d += (d ? `H${f1(P.X(from))}V` : `M${f1(P.X(from))},`) + f1(P.Y(cells)); last = cells; }
      grid.setAttribute('d', d + `H${f1(P.X(env.g))}`);
      const x = P.X(env.g), y1 = P.Y(ev(env.g)), y2 = P.Y(last);
      spot(d1, x, y1); spot(s1, x, y1); spot(d2, x, y2); spot(s2, x, y2);
    } };
  };
  const legend = () => keys(key(`--sw:${C.ev}`, 'cells evaluated, a generation', 'is-line'), key('--sw:var(--c-ink)', 'cells of the grid', 'is-line'));
  const TERM = [['Event', 'A cell whose neighbourhood changed in the generation before. The engine evaluates those cells and no others: a quiet universe costs nothing.'],
    ['Evaluated', 'A cell the rule was applied to in making the next generation. Framed in the raster.'],
    ['Grid', 'The rectangle of cells the engine keeps, grown when the pattern nears its edge.'],
    ['Turmite', 'A two-dimensional Turing machine: one head that reads the cell it stands on, writes, turns and steps. Here it builds a highway, a strip it lays down for ever.']];
  V.def('viseng.events', {
    packs: ['e'], fps: 12, env: () => V.envE(), cost: env => `fetched every generation · ${V.time(env.us)}`,
    steps: {
      1(body, env) {
        const r = V.read('');
        body.append(r);
        return () => { r.num.textContent = env.n; V.set(r.words, ['cells evaluated in this generation,', el('br'), `of a grid of ${N(env.grid(env.g))}`]); };
      },
      2(body, env) {
        const p = picture(env, 2), r = V.read('');
        r.words.style.whiteSpace = 'normal';
        body.append(row([p.e, el('div', 'v-col v-grow', [r, cap(''), keys(key(`--sw:${C.ev}`, 'evaluated', 'is-ring')), cap(env.file, 'k-file')], { style: '--g:10px' })], null, { style: '--g:14px' }));
        const g = body.querySelector('.k-cap');
        return () => { p.set(); r.num.textContent = env.n; V.set(r.words, 'cells evaluated'); g.textContent = `of a grid of ${N(env.grid(env.g))} cells`; };
      },
      3(body, env, s) {
        const p = picture(env, 3), ch = chart(env, s.bw - p.w - 16, p.h, true), c = cap('');
        body.append(col([row([p.e, ch.svg], null, { style: '--g:16px' }), row([c, keys(key(`--sw:${C.ev}`, 'evaluated', 'is-ring')), legend()], 'v-between')], null, { style: '--g:10px' }));
        return () => { p.set(); ch.set(); c.textContent = `${env.n} cells evaluated of a grid of ${N(env.grid(env.g))}`; };
      },
      4(body, env) {
        const p = picture(env, 6), j = env.j;
        const kv = V.kv(['This generation', ['g', 'generation'], ['n', 'cells evaluated'], ['grid', 'cells of the grid'], ['share', 'of the grid'], ['us', 'the events were fetched in'],
          'The run', ['gens', 'generations in the paper\'s run', N(j.gens)], ['sum', 'cells evaluated in it', N(j.evaluated)], ['mean', 'a generation', V.fx(j.evaluated / j.gens, 2)], ['pop', 'live cells at its end', N(j.population)],
          'The pattern', ['states', 'states of the rule', j.states]]);
        const t = V.table(['cell', 'x', 'y', 'state'], 'v-num');
        const L = V.wide(body, [kv, block('The cells evaluated', t)], [], [V.terms(TERM), readFrom('The cells are the viewport\'s own; the cells evaluated are the engine\'s list for the generation it makes next (',
          V.file('Universe::event_cells'), '). The run so far is the engine\'s count of every generation since ', V.file(j.pattern), ' was loaded, as the paper\'s Fig. 4 has it.')]);
        const ch = chart(env, L.mw - p.w - 24, p.h, true);
        L.M.append(row([p.e, ch.svg], null, { style: '--g:24px' }), row([keys(key(`--sw:${C.ev}`, 'a cell the events evaluate', 'is-ring')), legend(), cap('both axes logarithmic: a decade a step, the lines between at 2 to 9', 'k-dim')], 'v-between'));
        return () => {
          p.set(); ch.set(); const grid = env.grid(env.g), rows = [];
          env.events((x, y) => rows.push([rows.length + 1, x + env.fx, y + env.fy, env.cells[y * env.FW + x]]));
          kv.put.g(N(env.g)); kv.put.n(env.n); kv.put.grid(N(grid)); kv.put.share(V.pct(env.n, grid, 3)); kv.put.us(V.time(env.us));
          t.fill(rows);
        };
      },
    },
  });
}

// ---- the GPU's epoch: what envC plays ---------------------------------------------------------------------------------------------------
const REG = { x: 9, y: 12, nx: 27, ny: 32 };                 // the tiles the epoch's widest rectangle covers
const GPU_TERMS = {
  tile: ['GPU tile', 'A rectangle of 64 × 48 cells of the GPU\'s grid: the unit a workgroup steps.'],
  dispatch: ['Dispatch', 'One call to the GPU: every tile that is awake is stepped 16 generations by its own workgroup.'],
  epoch: ['Epoch', '32 dispatches, 512 generations. The grid is laid anew around the live cells at its start.'],
  awake: ['Awake', 'A tile that changed in the dispatch before, or lies beside one that did. A tile asleep is not stepped.'],
  rect: ['Rectangle', 'What a dispatch has to cover: the box of the live cells at the epoch\'s start, wider by 16 cells on every side for each dispatch since.'],
  list: ['List', 'From the epoch\'s ninth dispatch the GPU is handed the tiles awake as a list; before that it tests every tile of the rectangle.'],
};
const gpuGen = env => `generations ${N(env.g0)} to ${N(env.g)}`;
const gpuCost = env => `a dispatch of ${env.K} generations · ${N(env.C.rate)} generations a second`;
/* the frame's cells at the grid's scale, for a picture `tw` pixels a tile. The raster is only a source, drawn smaller
   into the picture's canvas (V.raster's `src`); `light` lights that canvas where cells changed in the dispatch, so that
   they glow there as cells do */
function gpuCells(env, tw) {
  const R = V.raster(env.FW, env.FH, 1, null, { src: true }), th = tw * .75;
  return { R, x: (env.ftx - REG.x) * tw, y: (env.fty - REG.y) * th, w: env.cols * tw, h: env.rows * th, put() { R.cells(env.c8, env.FW, 0, 0, env.pal).flush(); },
    light(L) { if (R.chg) { L.imageSmoothingEnabled = true; L.imageSmoothingQuality = 'high'; L.drawImage(R.chg, this.x, this.y, this.w, this.h); } } };
}
const tileOfCell = (env, cx, cy, tw) => [((cx - env.C.origin[0]) / env.TW - REG.x) * tw, ((cy - env.C.origin[1]) / env.TH - REG.y) * tw * .75];

// ---- viseng.epoch: each tile of the GPU's grid by the dispatches of the epoch that stepped it -------------------------------------------
{
  /* Lit: the frames of the tiles this dispatch stepped, those that changed at the peak; the cells that changed flash; the
     dispatch's rectangle, a spark at each corner. The counts are words, and their places are kept dark */
  const picture = (env, tw, o = {}) => {
    const th = tw * .75, w = REG.nx * tw, h = REG.ny * th, cv = V.canvas(w, h, null, { light: true, fall: true }), svg = sv('svg', { width: w, height: h, viewBox: `0 0 ${w} ${h}` });
    const [r, g, b] = V.rgb(V.css('--c-eng-gpu')), cells = gpuCells(env, tw), rect = sv('rect', { class: 'k-lead is-dash', 'data-lit': 'lit' });
    svg.append(rect);
    const ends = corners(svg);
    return { e: V.stage(w, h, [cv, svg]), w, h, set() {
      const c = cv.ctx, L = cv.lit, ntx = env.C.ntx; cells.put();
      c.clearRect(0, 0, w, h); L.clearRect(0, 0, w, h);
      for (let ty = 0; ty < REG.ny; ty++) for (let tx_ = 0; tx_ < REG.nx; tx_++) {
        const i = (REG.y + ty) * ntx + REG.x + tx_, n = env.count[i];
        if (n) { c.fillStyle = `rgba(${r},${g},${b},${(.1 + .5 * n / 32).toFixed(3)})`; c.fillRect(tx_ * tw, ty * th, tw, th); }
      }
      c.globalCompositeOperation = 'lighter'; c.imageSmoothingEnabled = true; c.imageSmoothingQuality = 'high';
      c.drawImage(cells.R.c, cells.x, cells.y, cells.w, cells.h);
      c.globalCompositeOperation = 'source-over';
      cells.light(L);
      c.fillStyle = 'rgba(108,141,224,.16)';
      for (let x = 0; x <= REG.nx; x++) c.fillRect(Math.min(w - 1, Math.round(x * tw)), 0, 1, h);
      for (let y = 0; y <= REG.ny; y++) c.fillRect(0, Math.min(h - 1, Math.round(y * th)), w, 1);
      c.strokeStyle = `rgb(${r},${g},${b})`; c.lineWidth = L.lineWidth = 1;
      for (const i of env.D.stepped) {
        const x = i % ntx - REG.x, y = Math.floor(i / ntx) - REG.y, q = [Math.round(x * tw) + 1.5, Math.round(y * th) + 1.5, Math.round(tw) - 2, Math.round(th) - 2];
        c.strokeRect(...q); L.strokeStyle = env.changed[i] ? V.LIT.peak : V.LIT.lit; L.strokeRect(...q);
      }
      if (o.counts) {
        c.font = `600 10px ${V.css('--c-font')}`; c.textAlign = 'center'; c.fillStyle = V.css('--c-ink');
        for (let ty = 0; ty < REG.ny; ty++) for (let tx_ = 0; tx_ < REG.nx; tx_++) {
          const n = env.count[(REG.y + ty) * ntx + REG.x + tx_], x = tx_ * tw + tw / 2, y = ty * th + th / 2 + 3.5;
          if (n) { c.fillText(n, x, y); const m = c.measureText(n).width; L.clearRect(x - m / 2 - 1, y - 9, m + 2, 12); }
        }
      }
      const R = env.D.rect, q = [(R[0] - REG.x) * tw + .5, (R[1] - REG.y) * th + .5, (R[2] - R[0]) * tw - 1, (R[3] - R[1]) * th - 1];
      rect.setAttribute('x', q[0]); rect.setAttribute('y', q[1]); rect.setAttribute('width', q[2]); rect.setAttribute('height', q[3]); ends(...q);
    } };
  };
  const scale = () => { const c = V.css('--c-eng-gpu'); return el('span', 'v-key', ['1', el('i', null, null, { style: `width:48px;background:linear-gradient(90deg,color-mix(in srgb,${c} 12%,transparent),color-mix(in srgb,${c} 60%,transparent))` }), '32 dispatches stepped it']); };
  const legend = () => keys(scale(), key(`--sw:${C.gpu}`, 'stepped by this dispatch', 'is-ring'), key('--sw:var(--c-hot)', 'its rectangle', 'is-line'));
  const perDispatch = (env, m) => { const v = []; for (let d = 0; d <= env.d; d++) v.push(env.C.dispatches[d].stepped.length); m.set(v, 96, true); };
  const how = env => env.D.listed ? 'the tiles awake, as a list' : 'every tile of its rectangle, tested';
  V.def('viseng.epoch', {
    packs: ['a', 'c'], fps: 3, env: () => V.envC(), gen: gpuGen, cost: gpuCost,
    steps: {
      1(body, env, s) {
        const r = V.read(''), m = V.meter(84, s.bh - 4, 3);
        r.words.style.cssText = 'max-width:none;white-space:nowrap'; r.room(3);
        body.append(row([r, el('div', null, m.svg, { style: 'margin-left:auto' })], 'v-end'));
        return () => { r.num.textContent = env.D.stepped.length; V.set(r.words, ['tiles stepped by', el('br'), `dispatch ${env.d + 1} of ${env.loop}`]); perDispatch(env, m); };
      },
      2(body, env) {
        const p = picture(env, 8.5), r = V.read('');
        r.words.style.whiteSpace = 'normal';
        r.classList.add('is-stack');
        body.append(col([row([p.e, el('div', 'v-col v-grow', [r, cap('')], { style: '--g:10px' })], null, { style: '--g:14px' }), legend()], null, { style: '--g:10px' }));
        const c = body.querySelector('.k-cap');
        return () => { p.set(); r.num.textContent = env.D.stepped.length; V.set(r.words, 'tiles stepped'); c.textContent = `by dispatch ${env.d + 1} of ${env.loop} of the epoch`; };
      },
      3(body, env) {
        const p = picture(env, 16);
        const kv = V.kv([['d', 'dispatch'], ['g', 'generations'], ['rect', 'its rectangle'], ['st', 'tiles stepped'], ['chg', 'tiles changed'], ['live', 'tiles with a live cell'], ['sum', 'tile-dispatches so far']]);
        const m = V.meter(256, 60, 8), mc = cap('tiles stepped, a bar a dispatch of the epoch\'s 32');
        body.append(row([p.e, el('div', 'v-col v-grow', [kv, el('div', null, [m.svg, mc], { style: 'display:grid;gap:4px' }), cap(''), legend()], { style: '--g:12px' })], null, { style: '--g:16px' }));
        const hw = body.querySelectorAll('.v-col>.k-cap')[0];
        return () => {
          p.set(); const D = env.D, R = D.rect;
          kv.put.d(`${env.d + 1} of ${env.loop}`); kv.put.g(`${N(env.g0)}–${N(env.g)}`); kv.put.rect(`${R[2] - R[0]} × ${R[3] - R[1]} tiles`); kv.put.st(D.stepped.length); kv.put.chg(D.changed); kv.put.live(D.live); kv.put.sum(N(env.sums.stepped));
          perDispatch(env, m); hw.textContent = `it steps ${how(env)}`;
        };
      },
      4(body, env) {
        const p = picture(env, 34, { counts: true }), Cj = env.C;
        const kv = V.kv(['This dispatch', ['d', 'dispatch'], ['g', 'generations'], ['how', 'it is handed'], ['rect', 'its rectangle'], ['st', 'tiles stepped'], ['chg', 'tiles that changed'], ['live', 'tiles with a live cell'],
          'The epoch so far', ['sum', 'tile-dispatches'], ['cov', 'tiles in their rectangles'], ['share', 'stepped, of those'], 'The grid', ['grid', 'tiles', `${Cj.ntx} × ${Cj.nty}`], ['tile', 'cells a tile', '64 × 48'],
          ['k', 'generations a dispatch', Cj.k], 'The session', ['rate', 'generations a second', N(Cj.rate)]]);
        const t = V.table(['dispatch', 'generations', 'rectangle', 'stepped', 'changed', 'live'], 'v-num', 32);
        const L = V.wide(body, [kv], [], [V.terms([GPU_TERMS.tile, GPU_TERMS.dispatch, GPU_TERMS.epoch, GPU_TERMS.awake, GPU_TERMS.rect, GPU_TERMS.list]),
          readFrom('The epoch\'s record of the GPU engine: for every dispatch its rectangle and the tiles it stepped. The page steps the same cells with the rule\'s network and finds the same tiles changed and live as the GPU reports.')]);
        L.M.append(row([p.e, el('div', 'v-col v-grow', [block('The dispatches of this epoch', t)])], null, { style: '--g:24px' }), legend());
        return () => {
          p.set(); const D = env.D, R = D.rect;
          kv.put.d(`${env.d + 1} of ${env.loop}`); kv.put.g(`${N(env.g0)}–${N(env.g)}`); kv.put.how(D.listed ? 'a list of the tiles awake' : 'its rectangle'); kv.put.rect(`${R[2] - R[0]} × ${R[3] - R[1]} tiles`);
          kv.put.st(D.stepped.length); kv.put.chg(D.changed); kv.put.live(D.live); kv.put.sum(N(env.sums.stepped)); kv.put.cov(N(env.sums.covered)); kv.put.share(V.pct(env.sums.stepped, env.sums.covered));
          t.fill(Cj.dispatches.slice(0, env.d + 1).map((q, d) => ({ on: d === env.d, cells: [d + 1, `${N(Cj.at + 16 * d)}–${N(Cj.at + 16 * d + 16)}`, `${q.rect[2] - q.rect[0]} × ${q.rect[3] - q.rect[1]}`, q.stepped.length, q.changed, q.live] })));
        };
      },
    },
  });
}

// ---- viseng.cone: the rectangle every dispatch of the epoch had to cover ------------------------------------------------------------------
{
  /* Lit: this dispatch's rectangle, a spark at each corner, where the cone has come to; the cells that changed flash. The
     rectangles before it and the live cells' box are history and stay as they are */
  const picture = (env, tw, o = {}) => {
    const th = tw * .75, w = REG.nx * tw, h = REG.ny * th, cv = V.canvas(w, h, null, { light: true, fall: true }), svg = sv('svg', { width: w, height: h + (o.names ? 20 : 0), viewBox: `0 0 ${w} ${h + (o.names ? 20 : 0)}` });
    const cells = gpuCells(env, tw), old = sv('path', { style: 'fill:none;stroke:var(--k-chrome2);stroke-opacity:.55;stroke-width:1' }), now = sv('rect', { class: 'k-lead', 'data-lit': 'lit' });
    const B = env.C.live_box, [bx0, by0] = tileOfCell(env, B[0], B[1], tw), [bx1, by1] = tileOfCell(env, B[2], B[3], tw);
    svg.append(old, sv('rect', { x: f1(bx0), y: f1(by0), width: f1(bx1 - bx0), height: f1(by1 - by0), style: 'fill:none;stroke:var(--c-accent);stroke-dasharray:2 3' }), now);
    const ends = corners(svg);
    if (o.names) {
      let d = '';
      for (let x = 0; x <= REG.nx; x += 3) { d += `M${Math.round(x * tw) + .5},${h}v4`; svg.append(tx(x * tw, h + 16, N(env.C.origin[0] + (REG.x + x) * 64), x === 0 ? 'start' : x >= REG.nx ? 'end' : 'middle')); }
      svg.append(sv('path', { class: 'k-g-tick', d }));
    }
    const rectOf = d => { const R = env.C.dispatches[d].rect; return [(R[0] - REG.x) * tw + .5, (R[1] - REG.y) * th + .5, (R[2] - R[0]) * tw - 1, (R[3] - R[1]) * th - 1]; };
    return { e: V.stage(w, h + (o.names ? 20 : 0), [cv, svg]), w, h, set() {
      const c = cv.ctx; cells.put(); c.clearRect(0, 0, w, h); cv.lit.clearRect(0, 0, w, h);
      if (o.grid) { c.fillStyle = 'rgba(108,141,224,.12)'; for (let x = 0; x <= REG.nx; x++) c.fillRect(Math.min(w - 1, Math.round(x * tw)), 0, 1, h); for (let y = 0; y <= REG.ny; y++) c.fillRect(0, Math.min(h - 1, Math.round(y * th)), w, 1); }
      c.imageSmoothingEnabled = true; c.imageSmoothingQuality = 'high'; c.drawImage(cells.R.c, cells.x, cells.y, cells.w, cells.h); cells.light(cv.lit);
      let d = ''; const seen = new Set();
      for (let k = 0; k < env.d; k++) { const q = rectOf(k), id = q.join(); if (!seen.has(id)) { seen.add(id); d += `M${q[0]},${q[1]}h${q[2]}v${q[3]}h${-q[2]}z`; } }
      old.setAttribute('d', d);
      const q = rectOf(env.d); now.setAttribute('x', q[0]); now.setAttribute('y', q[1]); now.setAttribute('width', q[2]); now.setAttribute('height', q[3]); ends(...q);
    } };
  };
  /* across and along time: the columns of cells each dispatch covers, and the lines a change can travel along, a cell a generation */
  const xt = (env, w, h) => {
    const Cj = env.C, x0 = Cj.origin[0] + REG.x * 64, x1 = x0 + REG.nx * 64, B = Cj.live_box;
    const P = V.plot({ w, h, l: 44, r: 10, t: 18, b: 30, x: { min: x0, max: x1, ticks: [-512, -256, 0, 256, 512, 768, 1024], fmt: v => N(v), label: 'cells across' },
      y: { min: 0, max: 512, ticks: [0, 64, 128, 192, 256, 320, 384, 448, 512], fmt: v => N(Cj.at + v), label: 'generation' } });
    const done = P.path(null, { style: `fill:${C.gpu};fill-opacity:.22` }), now = P.path(null, { style: `fill:${C.gpu};fill-opacity:.6`, 'data-lit': 'lit' });
    P.path('k-c-line', { style: 'stroke:var(--c-ink);stroke-width:1', d: P.line([[B[0], 0], [B[0] - 512, 512]]) + P.line([[B[2], 0], [B[2] + 512, 512]]) });
    P.path(null, { style: 'fill:none;stroke:var(--c-accent);stroke-dasharray:2 3', d: P.line([[B[0], 0], [B[0], 512]]) + P.line([[B[2], 0], [B[2], 512]]) });
    const front = [V.spark(), V.spark()];                     // this dispatch's band lit, a spark at each end of its newest generation
    P.marks.append(...front);
    const band = d => { const R = Cj.dispatches[d].rect, a = P.X(Cj.origin[0] + R[0] * 64), b = P.X(Cj.origin[0] + R[2] * 64), y0 = P.Y(16 * d), y1 = P.Y(16 * d + 16); return [`M${f1(a)},${f1(y0)}H${f1(b)}V${f1(y1)}H${f1(a)}z`, a, b, y1]; };
    return { svg: P.svg, set() {
      let d = ''; for (let k = 0; k < env.d; k++) d += band(k)[0];
      const [n, a, b, y] = band(env.d); done.setAttribute('d', d); now.setAttribute('d', n); spot(front[0], a, y); spot(front[1], b, y);
    } };
  };
  const grown = env => 16 * (env.d + 1);
  const legend = () => keys(key('--sw:var(--c-hot)', 'this dispatch\'s rectangle', 'is-line'), key('--sw:var(--k-chrome2)', 'the dispatches before it', 'is-line'), key('--sw:var(--c-accent)', 'the live cells\' box at the epoch\'s start', 'is-ring'));
  const area = env => { const R = env.D.rect; return (R[2] - R[0]) * (R[3] - R[1]); };
  V.def('viseng.cone', {
    packs: ['a', 'c'], fps: 3, env: () => V.envC(), gen: gpuGen, cost: gpuCost,
    steps: {
      1(body, env, s) {
        const r = V.read(''), m = V.meter(84, s.bh - 4, 3);
        r.words.style.maxWidth = '92px'; r.room(3);
        body.append(row([r, el('div', null, m.svg, { style: 'margin-left:auto' })], 'v-end'));
        return () => { const R = env.D.rect; r.num.textContent = area(env); V.set(r.words, `tiles to cover, ${R[2] - R[0]} × ${R[3] - R[1]}: dispatch ${env.d + 1}`);
          const v = []; for (let d = 0; d <= env.d; d++) { const q = env.C.dispatches[d].rect; v.push((q[2] - q[0]) * (q[3] - q[1])); } m.set(v, REG.nx * REG.ny, true); };
      },
      2(body, env) {
        const p = picture(env, 8.5), r = V.read('');
        r.words.style.whiteSpace = 'normal';
        r.classList.add('is-stack');
        body.append(col([row([p.e, el('div', 'v-col v-grow', [r, cap('')], { style: '--g:10px' })], null, { style: '--g:14px' }), legend()], null, { style: '--g:10px' }));
        const c = body.querySelector('.k-cap');
        return () => { p.set(); const R = env.D.rect; r.num.textContent = area(env); V.set(r.words, 'tiles to cover'); V.set(c, [`${R[2] - R[0]} × ${R[3] - R[1]} tiles`, el('br'), `in dispatch ${env.d + 1} of ${env.loop}`, el('br'), `${grown(env)} cells past the box, a side`]); };
      },
      3(body, env) {
        const p = picture(env, 16, { names: true, grid: true });
        const kv = V.kv([['d', 'dispatch'], ['g', 'generations'], ['rect', 'its rectangle'], ['cells', 'in cells'], ['grown', 'past the box, a side'], ['st', 'tiles it stepped'], ['share', 'of the rectangle']]);
        body.append(row([p.e, el('div', 'v-col v-grow', [kv, cap('the scale under the picture: cells across, a tick every three tiles of 64', 'k-dim'), legend()], { style: '--g:12px' })], null, { style: '--g:16px' }));
        return () => {
          p.set(); const D = env.D, R = D.rect;
          kv.put.d(`${env.d + 1} of ${env.loop}`); kv.put.g(`${N(env.g0)}–${N(env.g)}`); kv.put.rect(`${R[2] - R[0]} × ${R[3] - R[1]} tiles`); kv.put.cells(`${N((R[2] - R[0]) * 64)} × ${N((R[3] - R[1]) * 48)}`);
          kv.put.grown(`${grown(env)} cells`); kv.put.st(D.stepped.length); kv.put.share(V.pct(D.stepped.length, area(env)));
        };
      },
      4(body, env) {
        const p = picture(env, 26, { names: true, grid: true }), Cj = env.C, B = Cj.live_box;
        const kv = V.kv(['This dispatch', ['d', 'dispatch'], ['g', 'generations'], ['rect', 'its rectangle'], ['cells', 'in cells'], ['grown', 'past the box, a side'], ['st', 'tiles it stepped'], ['share', 'of the rectangle'],
          'The epoch', ['box', 'the live cells\' box at its start', `${N(B[2] - B[0])} × ${N(B[3] - B[1])} cells`], ['first', 'its first rectangle'], ['last', 'its last'], ['cov', 'tiles covered so far'], ['run', 'tiles stepped so far']]);
        const t = V.table(['dispatch', 'rectangle', 'tiles', 'stepped'], 'v-num', 16);
        const L = V.wide(body, [kv, block('The rectangles so far', t)], [], [V.terms([GPU_TERMS.rect, GPU_TERMS.dispatch, GPU_TERMS.epoch, GPU_TERMS.tile,
          ['Light cone', 'A change travels one cell a generation at most. Whatever lies further from the live cells than the generations run cannot have changed, so a dispatch need not look there.'], GPU_TERMS.awake]),
          readFrom('The epoch\'s record of the GPU engine: every dispatch\'s rectangle, in tiles of its grid, and the box the live cells had when the grid was laid.')]);
        const X = xt(env, L.mw - p.w - 24, p.h + 20);
        L.M.append(row([p.e, X.svg], null, { style: '--g:24px' }), row([legend(), keys(key(`--sw:${C.gpu};opacity:.6`, 'the columns a dispatch covers'), key('--sw:var(--c-ink)', 'as far as a change can have come', 'is-line'))], 'v-between'));
        const r0 = Cj.dispatches[0].rect, r1 = Cj.dispatches[Cj.dispatches.length - 1].rect;
        kv.put.first(`${r0[2] - r0[0]} × ${r0[3] - r0[1]} tiles`); kv.put.last(`${r1[2] - r1[0]} × ${r1[3] - r1[1]} tiles`);
        return () => {
          p.set(); X.set(); const D = env.D, R = D.rect;
          kv.put.d(`${env.d + 1} of ${env.loop}`); kv.put.g(`${N(env.g0)}–${N(env.g)}`); kv.put.rect(`${R[2] - R[0]} × ${R[3] - R[1]} tiles`); kv.put.cells(`${N((R[2] - R[0]) * 64)} × ${N((R[3] - R[1]) * 48)}`);
          kv.put.grown(`${grown(env)} cells`); kv.put.st(D.stepped.length); kv.put.share(V.pct(D.stepped.length, area(env))); kv.put.cov(N(env.sums.covered)); kv.put.run(N(env.sums.stepped));
          const rows = []; for (let d = Math.max(0, env.d - 15); d <= env.d; d++) { const q = Cj.dispatches[d].rect; rows.push({ on: d === env.d, cells: [d + 1, `${q[2] - q[0]} × ${q[3] - q[1]}`, (q[2] - q[0]) * (q[3] - q[1]), Cj.dispatches[d].stepped.length] }); }
          t.fill(rows);
        };
      },
    },
  });
}

// ---- viseng.lanes: one workgroup's sixteen generations, lane by lane ----------------------------------------------------------------------
{
  const keep = env => {                                   // the lanes run in each generation of the dispatch shown
    if (!env.byGen || env.gi === 0) env.byGen = [];
    if (env.gi > 0) env.byGen[env.gi - 1] = [env.ran, env.skipped];
  };
  const note = env => env.byGen;
  /* the window: the tile with the cells around it that its sixteen generations can depend on, and beside it a mark a lane.
     Lit: the lanes that ran and the tile's frame; the cells that changed glow; a spark at either edge of the band, in the
     gap beside the window (the drawing over the window reaches into it), moves in a row with every generation */
  const picture = (env, z, mw) => {
    const w = env.WW * z, h = env.WH * z, R = V.raster(env.WW, env.WH, z), ov = V.canvas(w, h), map = V.canvas(env.nw * mw, h, null, { light: true }), svg = sv('svg', { width: w + 12, height: h, viewBox: `0 0 ${w + 12} ${h}` });
    const [r, g, b] = V.rgb(V.css('--c-eng-gpu')), edge = [V.spark(), V.spark()];
    let d = '';
    for (let q = 1; q < env.nw; q++) d += `M${q * 32 * z + .5},0v${h}`;
    svg.append(sv('path', { style: 'fill:none;stroke:var(--k-chrome);stroke-opacity:.5', d }), sv('rect', { x: env.HX * z + .5, y: env.HY * z + .5, width: env.TW * z - 1, height: env.TH * z - 1, style: 'fill:none;stroke:var(--c-accent)', 'data-lit': 'lit' }), ...edge);
    return { e: row([V.stage(w, h, [R.c, ov, svg]), map], null, { style: '--g:12px' }), w: w + 12 + env.nw * mw, h, set() {
      R.cells(env.cells, env.WW, 0, 0, env.pal).flush();
      const c = ov.ctx, m = map.ctx, L = map.lit, nw = env.nw; c.clearRect(0, 0, w, h); m.clearRect(0, 0, map.width, h); L.clearRect(0, 0, map.width, h); L.fillStyle = V.LIT.lit;
      for (let rr = 0; rr < env.WH; rr++) for (let q = 0; q < nw; q++) {
        const s = env.gi ? env.lane[rr * nw + q] : 3;
        if (s === 0) { c.fillStyle = 'rgba(2,8,14,.72)'; c.fillRect(q * 32 * z, rr * z, 32 * z, z); }
        else if (s === 2) { c.fillStyle = `rgba(${r},${g},${b},.14)`; c.fillRect(q * 32 * z, rr * z, 32 * z, z); }
        m.fillStyle = s === 2 ? `rgb(${r},${g},${b})` : s === 1 ? 'rgba(108,141,224,.3)' : 'rgba(108,141,224,.08)';
        m.fillRect(q * mw, rr * z, mw - 1, Math.max(1, z - 1));
        if (s === 2) L.fillRect(q * mw, rr * z, mw - 1, Math.max(1, z - 1));
      }
      spot(edge[0], w + 6, Math.max(2, env.gi * z)); spot(edge[1], w + 6, Math.min(h - 2, (env.WH - env.gi) * z));
    } };
  };
  const legend = () => keys(key(`--sw:${C.gpu}`, 'a lane that ran'), key('--sw:rgba(108,141,224,.3)', 'skipped: its nine words are empty'), key('--sw:rgba(108,141,224,.08)', 'outside the band'), key('--sw:var(--c-accent)', 'the tile', 'is-ring'));
  const TERM = [['Workgroup', 'The GPU\'s unit of work for one tile: it loads the tile with the cells around it, steps them 16 generations on its own, and writes the tile back.'],
    ['Window', 'What a workgroup loads: the 64 × 48 tile, 32 cells more at the left and right and 16 above and below. Sixteen generations of the tile depend on nothing outside it.'],
    ['Lane', 'One word of 32 cells of one row of the window: 4 across, 80 down. A lane is one thread\'s work in a generation.'],
    ['Band', 'The rows a generation still has to step: one fewer above and below with every generation, since the rows at the edge no longer reach the tile.'],
    ['Skipped', 'A lane whose own word and the eight words around it are empty: it stays empty, and the thread does nothing.']];
  const gen = env => env.gi ? `generation ${N(env.g)} · ${env.gi} of ${env.K}` : `generation ${N(env.g)} · as loaded`;
  const cost = () => 'a generation a frame · computed for the visual';
  const inBand = env => env.gi ? (env.WH - 2 * env.gi) * env.nw : 0;
  V.def('viseng.lanes', {
    packs: ['a', 'c'], fps: 6, env: async () => V.noted(await V.envC(true), keep), gen, cost,
    steps: {
      1(body, env, s) {
        const r = V.read(''), m = V.meter(96, s.bh - 4, 6);
        body.append(row([r, el('div', null, m.svg, { style: 'margin-left:auto' })], 'v-end'));
        return () => { const v = note(env); r.num.textContent = env.gi ? env.ran : '–'; V.set(r.words, env.gi ? ['lanes ran in', el('br'), `generation ${env.gi} of ${env.K}`] : ['lanes: the window', el('br'), 'is loaded']); m.set(v.map(a => a[0]), 320, true); };
      },
      2(body, env) {
        const p = picture(env, 2, 8), r = V.read(''), c = cap('');
        body.append(col([row([p.e, el('div', 'v-col v-grow', [r, c], { style: '--g:8px' })], null, { style: '--g:12px' }), legend()], null, { style: '--g:10px' }));
        r.classList.add('is-stack');
        return () => { p.set(); note(env); r.num.textContent = env.gi ? env.ran : '–'; V.set(r.words, 'lanes ran'); c.textContent = env.gi ? `generation ${env.gi} of ${env.K} · ${env.skipped} skipped` : 'loaded from the grid'; };
      },
      3(body, env, s) {
        const p = picture(env, 4, 12), kv = V.kv([['g', 'generation'], ['band', 'rows in the band'], ['ran', 'lanes that ran'], ['skip', 'lanes skipped'], ['sum', 'ran, this dispatch']]);
        const m = V.meter(16 * 9, 64, 9), mc = cap('lanes that ran, a bar a generation of this dispatch');
        body.append(col([row([p.e, el('div', 'v-col v-grow', [kv, el('div', null, [m.svg, mc], { style: 'display:grid;gap:4px' })], { style: '--g:14px' })], null, { style: '--g:14px' }), legend()], null, { style: '--g:12px' }));
        return () => {
          p.set(); const v = note(env);
          kv.put.g(env.gi ? `${env.gi} of ${env.K}` : 'loaded'); kv.put.band(env.gi ? `${env.WH - 2 * env.gi} of ${env.WH}` : '–'); kv.put.ran(env.gi ? `${env.ran} of ${inBand(env)}` : '–'); kv.put.skip(env.gi ? env.skipped : '–'); kv.put.sum(N(env.totals.ran));
          m.set(v.map(a => a[0]), 320, true);
        };
      },
      4(body, env) {
        const p = picture(env, 10, 24), Cj = env.C, T = Cj.lanes_tile;
        const kv = V.kv(['The workgroup', ['tile', 'its tile, in the GPU\'s grid', `${T[0]}, ${T[1]}`], ['win', 'its window', `${env.WW} × ${env.WH} cells`], ['lanes', 'lanes', `${env.nw} × ${env.WH}`], ['d', 'dispatch'],
          'This generation', ['g', 'generation'], ['band', 'rows in the band'], ['ran', 'lanes that ran'], ['skip', 'lanes skipped'], 'The dispatch so far', ['sum', 'lanes that ran'], ['sk', 'lanes skipped'], ['all', 'had none been skipped'], ['ok', 'the tile it writes back']]);
        const t = V.table(['generation', 'rows in the band', 'ran', 'skipped'], 'v-num', env.K);
        const L = V.wide(body, [kv, block('The generations of this dispatch', t)], [], [V.terms(TERM.concat([GPU_TERMS.dispatch])),
          readFrom('Computed for the visual on the host, with the rule\'s own network: 16 generations of the window of one tile, as the GPU\'s workgroup steps them. The page checks the tile it ends with against the grid\'s.')]);
        L.M.append(p.e, legend());
        return () => {
          p.set(); const v = note(env);
          kv.put.d(`${env.d + 1} of ${env.loop}`); kv.put.g(env.gi ? `${N(env.g)}: ${env.gi} of ${env.K}` : `${N(env.g)}: loaded`); kv.put.band(env.gi ? `${env.WH - 2 * env.gi} of ${env.WH}` : '–');
          kv.put.ran(env.gi ? `${env.ran} of ${inBand(env)}` : '–'); kv.put.skip(env.gi ? env.skipped : '–'); kv.put.sum(N(env.totals.ran)); kv.put.sk(N(env.totals.skipped));
          let all = 0; for (let k = 1; k <= env.gi; k++) all += (env.WH - 2 * k) * env.nw; kv.put.all(N(all));
          kv.put.ok(env.tileOk ? 'is the grid\'s' : 'after generation 16');
          t.fill(v.map((a, k) => ({ on: k === env.gi - 1, cells: [N(env.g0 + k + 1), env.WH - 2 * (k + 1), a[0], a[1]] })));
        };
      },
    },
  });
}

// ---- wall time: the session envW plays ----------------------------------------------------------------------------------------------------
const SES = { T: 0, G: 1, RATE: 2, HOLD: 3, SG: 4, SS: 5, HELD: 6, CHG: 7, FR: 8 };
const sesIndex = (env, t = env.t) => { const S = env.j.session; return Math.min(S.rows.length - 1, Math.max(0, Math.floor(t / S.every + 1e-6))); };
const sesRow = (env, t) => env.j.session.rows[sesIndex(env, t)];
const engOf = (env, i) => V.ENG[env.j.engines[i]];
const swatch = (env, i, lit) => sw8(engOf(env, i).c, lit);
const sesGen = env => `generation ${N(sesRow(env)[SES.G])}`;
const sesCost = () => 'the session\'s status · read 20 times a second';
/* every race the session held: when, who held the state, who took it */
const racesOf = env => {
  if (!env.races) {
    const R = env.j.session.rows; env.races = [];
    for (let i = 1; i < R.length; i++) if (R[i][SES.HELD] !== R[i - 1][SES.HELD]) env.races.push({ t: R[i][0], n: R[i][SES.HELD], from: R[i - 1][SES.HOLD], to: R[i][SES.HOLD],
      changed: R[i][SES.CHG] !== R[i - 1][SES.CHG], g: R[i][SES.G], stride: R[i - 1][SES.SG], before: R[i - 1][SES.RATE], after: R[Math.min(R.length - 1, i + 4)][SES.RATE] });
  }
  return env.races;
};
const SES_TERMS = {
  holder: ['Holder', 'The engine that has the universe\'s state and steps it. Every engine is exact, so which one holds the state changes the speed and nothing else.'],
  race: ['Race', 'The holder against the other engines, all from one state: the first to finish a stride takes the state. Held when a timer runs out (a second at first, doubling to sixteen), when the pace changes twofold, and on asking.'],
  stride: ['Stride', 'The generations the holder runs before it looks up: long enough to be fast, short enough for a frame.'],
  rate: ['Rate', 'Generations a second, as the session measures them over its last strides.'],
};
const seconds = (a, b, step) => { const o = []; for (let v = a; v <= b + 1e-9; v += step) o.push(v); return o; };

// ---- viseng.holder: who held the state, and what it did to the speed ----------------------------------------------------------------------
{
  /* the band of holders along the last `span` seconds, and under it a series of the session. Lit: the series, its newest
     sample ringed with a spark in the ring; the band's part of now, the engine that holds the run, at the peak (a path of
     its own, so that the holders before it stay as they are) */
  const picture = (env, w, h, o = {}) => {
    const span = o.span || 60, S = env.j.session, stride = o.series === 'stride', top = o.band === false ? 18 : 40;
    const P = V.plot({ w, h, l: 44, r: 10, t: top, b: 30,
      x: { min: -span, max: 0, ticks: seconds(-span, 0, o.fine ? 5 : 15), fmt: v => v ? `−${-v} s` : 'now', label: 'seconds ago' },
      y: stride ? { min: 0, max: 576, ticks: [0, 64, 128, 192, 256, 320, 384, 448, 512, 576], label: 'generations a stride' }
        : { min: 0, max: 160000, ticks: o.fine ? [0, 20000, 40000, 60000, 80000, 100000, 120000, 140000, 160000] : [0, 40000, 80000, 120000, 160000], fmt: v => v ? (v / 1000) + 'k' : '0', label: 'generations a second' } });
    const col = stride ? SES.SG : SES.RATE, line = P.path('k-c-line', { style: 'stroke-width:1.1', 'data-lit': 'lit' }), dot = sv('circle', { class: 'k-c-now', r: 3.5, cx: P.X(0), 'data-lit': 'lit' }), sp = V.spark(1.6, { cx: f1(P.X(0)) });
    const bands = env.j.engines.map(e => sv('path', { style: `fill:var(${V.ENG[e].c})` })), cur = sv('path', { 'data-lit': 'peak' }), marks = sv('g'), by = 8;
    if (o.band !== false) { P.marks.append(...bands, cur); P.axes.append(tx(P.l - 7, by + 8, 'holds', 'end')); }
    P.marks.append(marks, dot, sp);
    return { svg: P.svg, set() {
      const t = env.t, i1 = sesIndex(env), i0 = Math.max(0, Math.ceil((t - span) / S.every - 1e-6)), R = S.rows, seg = bands.map(() => '');
      let d = '', now = '';
      for (let i = i0; i <= i1; i++) d += (d ? 'L' : 'M') + f1(P.X(R[i][0] - t)) + ',' + f1(P.Y(R[i][col]));
      line.setAttribute('d', d); dot.setAttribute('cy', P.Y(R[i1][col])); sp.setAttribute('cy', f1(P.Y(R[i1][col])));
      for (let i = i0; i <= i1;) {
        let k = i; while (k < i1 && R[k + 1][SES.HOLD] === R[i][SES.HOLD]) k++;
        const xa = P.X(R[i][0] - t), xb = k < i1 ? P.X(R[k + 1][0] - t) : P.X(0), s = `M${f1(xa)},${by}H${f1(Math.max(xb, xa + 1))}v8H${f1(xa)}z`;
        if (k === i1) now = s; else seg[R[i][SES.HOLD]] += s;
        i = k + 1;
      }
      bands.forEach((b, k) => b.setAttribute('d', seg[k]));
      cur.setAttribute('d', now); cur.style.fill = `var(${engOf(env, R[i1][SES.HOLD]).c})`;
      const kids = [];
      if (o.races) for (const r of racesOf(env)) {
        if (r.t > t || r.t < t - span) continue;
        const x = Math.round(P.X(r.t - t)) + .5;
        kids.push(sv('path', { class: r.changed ? 'k-c-now' : 'k-c-stem', style: r.changed ? 'stroke-width:1' : null, d: `M${x},${by + 9}v${r.changed ? 16 : 6}` }));
        if (r.changed && o.band !== false) kids.push(tx(x + 5, by + 24, `${engOf(env, r.to).name} takes the state`, x > P.r - 150 ? 'end' : 'start', 'var(--c-hot)'));
      }
      V.set(marks, kids);
    } };
  };
  const legend = (env, races) => keys(...[1, 2, 0].map(i => key(`--sw:var(${engOf(env, i).c})`, engOf(env, i).name)), key('--sw:var(--c-holo2)', 'the rate', 'is-line'), races ? key('--sw:var(--k-chrome)', 'a race held', 'is-line') : null);
  /* the holder among words; `lit`: its swatch lit, drawn again only when the holder changes (a lit drawing made anew every
     frame would have its light made anew too) */
  const who = (env, e, lit) => { const h = sesRow(env)[SES.HOLD]; if (lit) { if (e.__h === h) return; e.__h = h; } V.set(e, [swatch(env, h, lit), `${engOf(env, h).name} holds the state`]); };
  V.def('viseng.holder', {
    packs: ['w'], fps: 10, env: () => V.envW(90, 45, 20), gen: sesGen, cost: sesCost,
    steps: {
      1(body, env) {
        const r = V.read(''), w = el('span');
        r.words.style.maxWidth = 'none';
        body.append(r);
        return () => { r.num.textContent = N(sesRow(env)[SES.RATE]); who(env, w, 'peak'); V.set(r.words, ['generations a second', el('br'), w]); };
      },
      2(body, env, s) {
        const p = picture(env, s.bw, s.bh - 26), w = cap(''), n = cap('');
        body.append(col([p.svg, row([w, n], 'v-between')], null, { style: '--g:8px' }));
        return () => { p.set(); who(env, w); n.textContent = `${N(sesRow(env)[SES.RATE])} generations a second`; };
      },
      3(body, env, s) {
        const p = picture(env, s.bw, s.bh - 30, { fine: true, races: true }), w = cap('');
        body.append(col([p.svg, row([w, legend(env, true)], 'v-between v-mid')], null, { style: '--g:10px' }));
        return () => { p.set(); const r = sesRow(env); V.set(w, [swatch(env, r[SES.HOLD]), `${engOf(env, r[SES.HOLD]).name} holds the state · ${N(r[SES.RATE])} generations a second · ${r[SES.HELD]} races held`]); };
      },
      4(body, env) {
        const S = env.j.session;
        const kv = V.kv(['Now', ['t', 'into the session'], ['g', 'generation'], ['who', 'holds the state'], ['rate', 'generations a second'], ['sg', 'generations a stride'], ['ss', 'a stride takes'], ['fr', 'frames a second'],
          'The races', ['held', 'races held'], ['chg', 'won by another engine'], ['last', 'the last one'], 'The session', ['len', 'recorded', `${S.seconds} s`], ['gpu', 'the GPU was ready after', `${S.gpu_ready} s`], ['hold', 'the longest a race held up a stride', V.time(S.longest_hold_ms * 1000)]]);
        const t = V.table(['at', 'held by', 'won by', 'rate before', 'after'], 'v-num', 16);
        const L = V.wide(body, [kv], [], [V.terms([SES_TERMS.holder, SES_TERMS.race, SES_TERMS.stride, SES_TERMS.rate]), block('The races so far, the newest first', t),
          readFrom('The session\'s own status (', V.file('Session::status'), '): the holder, the rate and the stride, and its count of races. ', V.file('squares.rle'), ' at full speed from the moment it is loaded.')]);
        const p = picture(env, L.mw, 520, { span: 90, fine: true, races: true }), q = picture(env, L.mw, 420, { span: 90, fine: true, series: 'stride', band: false, races: false });
        L.M.append(row([legend(env, true), cap('the whole session: the band, the rate under it, and the stride the holder runs', 'k-dim')], 'v-between v-mid'), p.svg, q.svg);
        return () => {
          p.set(); q.set(); const r = sesRow(env), R = racesOf(env).filter(x => x.t <= env.t);
          kv.put.t(`${V.fx(env.t, 1)} s`); kv.put.g(N(r[SES.G])); kv.put.who([swatch(env, r[SES.HOLD]), engOf(env, r[SES.HOLD]).name]); kv.put.rate(N(r[SES.RATE])); kv.put.sg(N(r[SES.SG])); kv.put.ss(V.time(r[SES.SS] * 1e6)); kv.put.fr(V.fx(r[SES.FR], 0));
          kv.put.held(r[SES.HELD]); kv.put.chg(r[SES.CHG]); kv.put.last(R.length ? `${V.fx(env.t - R[R.length - 1].t, 1)} s ago` : 'none yet');
          t.fill(R.slice(-16).reverse().map(x => ({ on: x.changed, cells: [`${V.fx(x.t, 1)} s`, engOf(env, x.from).name, engOf(env, x.to).name, N(x.before), N(x.after)] })));
        };
      },
    },
  });
}

// ---- viseng.race: every race as a row ---------------------------------------------------------------------------------------------------------
{
  const NAMES = { recursion: 'recursion', cells: 'cells', gpu: 'gpu-tiles' };
  const eng = (env, i) => el('span', 'v-nowrap', [swatch(env, i), engOf(env, i).name]);
  const rowsOf = (env, n, cols) => racesOf(env).filter(x => x.t <= env.t).slice(-n).reverse().map(x => ({ on: x.changed, cells: cols(x) }));
  /* the session along time: a tick a race, the hot one where the state changed hands. Lit: the hot ticks and the line of
     now; a spark on the newest race's tick (before the first, at the foot of the line of now) */
  const line = (env, w) => {
    const h = 44, x0 = 4, x1 = w - 4, X = t => x0 + (x1 - x0) * t / env.j.session.seconds, svg = sv('svg', { width: w, height: h, viewBox: `0 0 ${w} ${h}` });
    let d = `M${x0},22.5H${x1}`, hot = '';
    for (let s = 0; s <= 90; s += 10) { d += `M${Math.round(X(s)) + .5},22v5`; svg.append(tx(X(s), 40, s + ' s', s === 0 ? 'start' : s === 90 ? 'end' : 'middle')); }
    const done = sv('path', { class: 'k-c-stem', style: 'stroke-opacity:1' }), hotP = sv('path', { class: 'k-c-now', style: 'stroke-width:1.5', 'data-lit': 'lit' }), now = sv('path', { class: 'k-lead', 'data-lit': 'lit' }), sp = V.spark();
    svg.append(sv('path', { class: 'k-g-tick', d }), done, hotP, now, sp);
    return { svg, set() {
      let a = '', last = null; hot = '';
      for (const r of racesOf(env)) { if (r.t > env.t) break; const x = Math.round(X(r.t)) + .5; if (r.changed) hot += `M${x},4v18`; else a += `M${x},10v12`; last = [x, r.changed ? 4 : 10]; }
      done.setAttribute('d', a); hotP.setAttribute('d', hot); now.setAttribute('d', `M${f1(X(env.t))},2v24`);
      if (last) spot(sp, ...last); else spot(sp, X(env.t), 22.5);
    } };
  };
  /* what a race of `L.generations` decides, from each engine timed alone on that run: how far each had come when the first one finished */
  const contend = (env, L, w) => {
    const es = ['gpu', 'recursion', 'cells'], best = Math.min(...es.map(e => L[e])), bw = w - 250;
    return el('div', null, es.map(e => {
      const far = best / L[e], i = env.j.engines.indexOf(NAMES[e]);
      return row([el('div', 'k-cap', eng(env, i), { style: 'width:92px;flex:none' }), el('div', null, el('i', null, null, { style: `display:block;height:8px;width:${Math.max(2, Math.round(bw * far))}px;background:var(${engOf(env, i).c})` }), { style: `width:${bw}px;flex:none;background:color-mix(in srgb,var(--k-chrome) 22%,transparent)` }),
        el('div', 'k-cap v-num', far === 1 ? `first, in ${V.time(L[e] * 1e6)}` : `${N(far * L.generations)} generations · ${V.fx(L[e] / best, 1)}× the time`, { style: 'flex:none' + (far === 1 ? ';color:var(--c-ink)' : '') })], 'v-mid', { style: '--g:10px' });
    }), { style: 'display:grid;gap:6px' });
  };
  const gap = '— a race\'s own times are not kept yet: these are each engine timed alone on the same run';
  V.def('viseng.race', {
    packs: ['w'], fps: 10, env: () => V.envW(90, 45, 20), gen: sesGen, cost: sesCost,
    steps: {
      1(body, env) {
        const r = V.read('');
        r.words.style.maxWidth = 'none';
        body.append(r);
        return () => { const s = sesRow(env); r.num.textContent = s[SES.HELD]; V.set(r.words, ['races held', el('br'), `the state changed hands ${s[SES.CHG] === 1 ? 'once' : s[SES.CHG] + '×'}`]); };
      },
      2(body, env, s) {
        const t = V.table(['at', 'held by', 'won by'], 'v-num', 5), l = line(env, s.bw), c = cap('');
        body.append(col([c, l.svg, t], null, { style: '--g:8px' }));
        return () => { l.set(); const S = sesRow(env); c.textContent = `${S[SES.HELD]} races held in ${V.fx(env.t, 1)} s · a tick a race`;
          t.fill(rowsOf(env, 5, x => [`${V.fx(x.t, 1)} s`, eng(env, x.from), x.changed ? eng(env, x.to) : [eng(env, x.to), ' · keeps it']])); };
      },
      3(body, env, s) {
        const t = V.table(['at', 'generation', 'stride then', 'held by', 'won by', 'rate before', 'after'], 'v-num', 7), l = line(env, s.bw), c = cap(''), L = env.j.lengths[0];
        body.append(col([c, l.svg, t, block(['A race of ', N(L.generations), ' generations: how far each engine had come when the first one finished'], [contend(env, L, s.bw), cap(gap, 'k-dim')])], null, { style: '--g:10px' }));
        return () => { l.set(); const S = sesRow(env); c.textContent = `${S[SES.HELD]} races held in ${V.fx(env.t, 1)} s · a tick a race, the tall one where the state changed hands`;
          t.fill(rowsOf(env, 7, x => [`${V.fx(x.t, 1)} s`, N(x.g), N(x.stride), eng(env, x.from), x.changed ? eng(env, x.to) : [eng(env, x.to), ' · keeps it'], N(x.before), N(x.after)])); };
      },
      4(body, env) {
        const S = env.j.session;
        const kv = V.kv(['Now', ['t', 'into the session'], ['g', 'generation'], ['who', 'holds the state'], ['rate', 'generations a second'], 'The races', ['held', 'races held'], ['chg', 'won by another engine'], ['kept', 'the holder kept the state'],
          ['last', 'the last one'], ['next', 'since then'], 'The session', ['gpu', 'the GPU was ready after', `${S.gpu_ready} s`], ['hold', 'the longest a race held up a stride', V.time(S.longest_hold_ms * 1000)]]);
        const t = V.table(['race', 'at', 'generation', 'stride then', 'held by', 'won by', 'rate before', 'after'], 'v-num', 26);
        const L = V.wide(body, [kv], [], [V.terms([SES_TERMS.race, SES_TERMS.holder, SES_TERMS.stride, ['Copy', 'What a race costs before it starts: the state handed to the engines that do not hold it. A state too large to hand over within the pause a stride may take is a race not held.']]),
          readFrom('The session counts its races and names the holder (', V.file('Session::status'), '); a row here is a change of that count. The times of the contenders within a race are not recorded yet: the bars are each engine alone on the same run, from ',
            V.file(env.j.log), '.')]);
        const l = line(env, L.mw), bw = Math.floor((L.mw - 48) / 3);
        L.M.append(cap('the session along time: a tick a race, the tall one where the state changed hands'), l.svg,
          row([el('div', 'v-grow', block('The races, the newest first', t)), el('div', null, block('A race by its length: how far each engine had come when the first one finished',
            env.j.lengths.map(q => el('div', null, [el('div', 'k-cap', [N(q.generations), ' generations · the race itself took ', V.time(q.race * 1e6)], { style: 'margin:10px 0 6px;color:var(--c-ink)' }), contend(env, q, 760)])).concat([cap(gap, 'k-dim')])), { style: 'width:760px;flex:none' })], null, { style: '--g:36px' }));
        return () => {
          l.set(); const r = sesRow(env), R = racesOf(env).filter(x => x.t <= env.t);
          kv.put.t(`${V.fx(env.t, 1)} s`); kv.put.g(N(r[SES.G])); kv.put.who(eng(env, r[SES.HOLD])); kv.put.rate(N(r[SES.RATE]));
          kv.put.held(r[SES.HELD]); kv.put.chg(r[SES.CHG]); kv.put.kept(r[SES.HELD] - r[SES.CHG]); kv.put.last(R.length ? `at ${V.fx(R[R.length - 1].t, 1)} s` : 'none yet'); kv.put.next(R.length ? `${V.fx(env.t - R[R.length - 1].t, 1)} s` : '–');
          t.fill(R.slice(-26).reverse().map(x => ({ on: x.changed, cells: [x.n, `${V.fx(x.t, 1)} s`, N(x.g), N(x.stride), eng(env, x.from), x.changed ? eng(env, x.to) : [eng(env, x.to), ' · keeps it'], N(x.before), N(x.after)] })));
        };
      },
    },
  });
}

// ---- viseng.film: the universe at each run length, kept as the run passes it ---------------------------------------------------------------
{
  /* the raster the run kept at 2^k, a pixel a cell: only a source, drawn smaller into the strip's canvases, and drawn
     once, so nothing in it changes (V.raster's `src`, `changed` false) */
  const fullOf = (env, k) => {
    env.full = env.full || {};
    if (!env.full[k]) {
      const [, , FW, FH] = env.j.frame, R = V.raster(FW, FH, 1, null, { src: true, changed: false });
      R.cells(env.W.b['s' + k], FW, 0, 0, env.pal || (env.pal = V.pal32(V.packs.a.j.palette))).flush(); env.full[k] = R.c;
    }
    return env.full[k];
  };
  const reached = env => env.j.film.filter(f => f.seconds <= env.t);
  const holderIx = (env, f) => env.j.engines.indexOf(f.holder);
  /* the newest raster kept carries a spark in its corner: white in the picture, at the peak in its light (`xs`: the
     picture's context and the light's, or the light's alone) */
  const dot = (xs, w) => { for (const x of xs) { x.fillStyle = x === xs[0] && xs.length > 1 ? '#fff' : V.LIT.peak; x.beginPath(); x.arc(w - 4, 4, 1.6, 0, 2 * Math.PI); x.fill(); } };
  /* the strip: a small raster a power of two, each drawn when the run passes it. A raster flashes as it is kept and falls
     back (its light is cleared in the frame after) */
  const strip = (env, tw, per, words, lines = 1) => {
    const [, , FW, FH] = env.j.frame, th = Math.round(tw * FH / FW), items = env.j.film.map(f => {
      const c = V.canvas(tw, th, null, { light: true, fall: true }), capt = el('div', 'k-cap v-num', null, { style: `min-height:${Math.max(14, 12 * lines)}px` }), e = el('div', null, [c, capt], { style: `width:${tw}px;display:grid;gap:4px` });
      c.style.outline = '1px solid ' + GRIDC; c.style.background = '#000';
      return { f, c, capt, e, on: null, now: false, fl: false };
    });
    return { e: el('div', null, items.map(i => i.e), { style: `display:grid;grid-template-columns:repeat(${per},${tw}px);gap:${tw > 200 ? '22px 16px' : tw > 100 ? '12px 10px' : '8px'}` }), set() {
      const R = reached(env), top = R[R.length - 1];
      for (const it of items) {
        const on = it.f.seconds <= env.t, now = on && it.f === top, x = it.c.ctx, L = it.c.lit;
        if (on === it.on && now === it.now) { if (it.fl) { it.fl = false; L.clearRect(0, 0, tw, th); if (now) dot([L], tw); } continue; }
        x.clearRect(0, 0, tw, th); L.clearRect(0, 0, tw, th);
        if (on) { x.imageSmoothingEnabled = true; x.imageSmoothingQuality = 'high'; x.drawImage(fullOf(env, it.f.k), 0, 0, tw, th); }
        it.fl = on && !it.on;
        if (it.fl) { L.fillStyle = V.LIT.flash; L.fillRect(0, 0, tw, th); }
        if (now) dot([x, L], tw);
        if (on !== it.on) { V.set(it.capt, on ? words(it.f) : el('span', 'k-dim', V.pow(2, it.f.k))); it.c.style.opacity = on ? 1 : .5; }
        it.on = on; it.now = now;
      }
    } };
  };
  const gen = env => { const r = reached(env); return `generation ${N(r.length ? r[r.length - 1].generation : 0)}`; };
  const cost = env => `a raster kept as the run passes each power of two · ${reached(env).length} of 11 kept`;
  const TERM = [['Run length', 'The generations run since the pattern was loaded. The strip keeps the universe at each power of two of it, from 1,024 generations on.'], SES_TERMS.stride, SES_TERMS.holder,
    ['Kept, not computed again', 'A raster is taken as the run passes the generation, with the time and the engine. A rewind starts the strip afresh.']];
  V.def('viseng.film', {
    packs: ['w', 'a'], fps: 20, env: () => V.envW(8, 5), gen, cost,
    steps: {
      1(body, env) {
        // the newest raster, flashing as it is kept, a spark in its corner
        const r = V.read(''), [, , FW, FH] = env.j.frame, c = V.canvas(56, Math.round(56 * FH / FW), null, { light: true, fall: true }); let last = -1, fl = false;
        c.style.outline = '1px solid ' + GRIDC;
        body.append(row([r, el('div', null, c, { style: 'margin-left:auto;padding-bottom:2px' })], 'v-end'));
        V.set(r.num, V.pow(2, 20)); r.hold();
        return () => {
          const R = reached(env), f = R[R.length - 1], w = c.width, h = c.height;
          V.set(r.num, f ? V.pow(2, f.k) : '–'); V.set(r.words, f ? ['generations, reached', el('br'), `in ${V.time(f.seconds * 1e6)}`] : ['the run has not passed ', V.pow(2, 10), ' yet']);
          if ((f ? f.k : 0) !== last) {
            last = f ? f.k : 0; c.ctx.clearRect(0, 0, w, h); c.lit.clearRect(0, 0, w, h);
            if (f) { c.ctx.imageSmoothingQuality = 'high'; c.ctx.drawImage(fullOf(env, f.k), 0, 0, w, h); c.lit.fillStyle = V.LIT.flash; c.lit.fillRect(0, 0, w, h); dot([c.ctx, c.lit], w); fl = true; }
          } else if (fl) { fl = false; c.lit.clearRect(0, 0, w, h); dot([c.lit], w); }
        };
      },
      2(body, env) {
        const p = strip(env, 88, 4, f => [V.pow(2, f.k), ' · ', V.time(f.seconds * 1e6)]);
        body.append(p.e);
        return () => p.set();
      },
      3(body, env) {
        const p = strip(env, 136, 5, f => [el('div', null, [el('b', null, V.pow(2, f.k), { style: 'color:var(--c-ink)' }), ' · ', V.time(f.seconds * 1e6)]), el('div', null, [swatch(env, holderIx(env, f)), engOf(env, holderIx(env, f)).name])], 2);
        body.append(p.e);
        return () => p.set();
      },
      4(body, env) {
        const kv = V.kv(['The run', ['n', 'rasters kept'], ['g', 'the newest, at generation'], ['t', 'reached in'], ['rate', 'generations a second, to there'], ['who', 'the engine that finished the stride'], ['pop', 'live cells there'],
          'The strip', ['from', 'from', V.pow(2, 10)], ['to', 'to', V.pow(2, 20)], ['size', 'a raster', `${env.j.frame[2]} × ${env.j.frame[3]} cells`]]);
        const t = V.table(['run length', 'generation', 'reached in', 'its stride', 'the stride took', 'engine', 'live cells'], 'v-num', env.j.film.length);
        const L = V.wide(body, [kv], [], [V.terms(TERM), readFrom('A run of ', V.file('squares.rle'), ' from its loading to ', V.pow(2, 20), ' generations at full speed, the engines racing as in any session: the universe is read as the run passes each power of two.')]);
        const p = strip(env, 320, 5, f => [el('div', null, [el('b', null, V.pow(2, f.k), { style: 'color:var(--c-ink)' }), ` · generation ${N(f.generation)} · reached in ${V.time(f.seconds * 1e6)}`]),
          el('div', null, [swatch(env, holderIx(env, f)), `${engOf(env, holderIx(env, f)).name} · ${N(f.population)} live cells`])], 2);
        L.M.append(p.e, block('The rasters kept so far', t));
        return () => {
          p.set(); const R = reached(env), f = R[R.length - 1];
          kv.put.n(`${R.length} of ${env.j.film.length}`); kv.put.g(f ? N(f.generation) : '–'); kv.put.t(f ? V.time(f.seconds * 1e6) : '–'); kv.put.rate(f ? N(f.generation / f.seconds) : '–'); kv.put.pop(f ? N(f.population) : '–');
          kv.put.who(f ? [swatch(env, holderIx(env, f)), engOf(env, holderIx(env, f)).name] : '–');
          t.fill(R.map((q, i) => ({ on: i === R.length - 1, cells: [V.pow(2, q.k), N(q.generation), V.time(q.seconds * 1e6), N(q.stride), V.time(q.stride_seconds * 1e6), [swatch(env, holderIx(env, q)), engOf(env, holderIx(env, q)).name], N(q.population)] })));
        };
      },
    },
  });
}

// ---- viseng.lengths: each engine alone and the race, timed by run length ----------------------------------------------------------------------
{
  const WHO = [['recursion', 'recursion', C.rec], ['cells', 'plain cells', C.tiles], ['gpu', 'GPU tiles', C.gpu], ['race', 'the race', 'var(--c-ink)']];
  /* the order the timings are taken in: the short runs first, each engine in turn and then the race; when each ends */
  const plan = env => {
    if (!env.plan) { let t = 0; env.plan = []; env.j.lengths.forEach((L, li) => WHO.forEach(([k], wi) => { env.plan.push({ li, wi, k, L, t0: t, t1: t + L[k] }); t += L[k]; })); env.total = t; }
    return env.plan;
  };
  const state = env => { const P = plan(env), done = P.filter(p => p.t1 <= env.t), cur = P[done.length] || null; return { P, done, cur }; };
  const chart = (env, w, h, o = {}) => {
    const xs = env.j.lengths.map(L => L.generations), dy = V.decades(1e-3, 100), speed = o.speed;
    const P = V.plot({ w, h, l: 46, r: 14, t: 18, b: 30,
      x: { min: 1024 / 1.5, max: 1048576 * 1.5, log: true, ticks: xs, minor: o.fine ? [2048, 8192, 32768, 131072, 524288] : null, fmt: V.two(), label: 'generations run', open: true },
      y: speed ? { min: 1e4, max: 1e6, log: true, ticks: [1e4, 1e5, 1e6], minor: V.decades(1e4, 1e6).minor, fmt: V.ten(), label: 'generations a second' }
        : { min: 1e-3, max: 100, log: true, ticks: dy.major, minor: o.fine ? dy.minor : null, fmt: v => v >= 1 ? N(v) + ' s' : v >= .01 ? (v * 1000) + ' ms' : '1 ms', label: 'time' } });
    const val = (p) => speed ? p.L.generations / p.L[p.k] : p.L[p.k];
    /* the lines and their marks lit; the ring of the timing being taken lit, a spark in it. With none being taken (and in
       the chart of speeds, where the ring is not drawn) the spark is on the newest mark */
    const S = WHO.map(([, , c], wi) => ({ line: P.path('k-c-line', { style: `stroke:${c};stroke-width:${wi === 3 ? 1.6 : 1.1}` + (wi === 3 ? ';stroke-dasharray:5 3' : ''), 'data-lit': 'lit' }), dots: P.path(null, { style: `fill:${c}`, 'data-lit': 'lit' }) }));
    const rise = sv('circle', { r: 4, style: 'fill:none;stroke:var(--c-hot);stroke-width:1.5', 'data-lit': 'lit' }), sp = V.spark();
    P.marks.append(rise, sp);
    return { svg: P.svg, set() {
      const { done, cur } = state(env), d = WHO.map(() => ['', '']);
      for (const p of done) { const x = P.X(p.L.generations), y = P.Y(val(p)); d[p.wi][0] += (d[p.wi][0] ? 'L' : 'M') + f1(x) + ',' + f1(y); d[p.wi][1] += `M${f1(x - 2.6)},${f1(y)}a2.6,2.6 0 1,0 5.2,0a2.6,2.6 0 1,0 -5.2,0`; }
      S.forEach((s, wi) => { s.line.setAttribute('d', d[wi][0]); s.dots.setAttribute('d', d[wi][1]); });
      if (cur && !speed) { rise.style.display = ''; rise.setAttribute('cx', P.X(cur.L.generations)); rise.setAttribute('cy', P.Y(Math.max(1e-3, env.t - cur.t0))); } else rise.style.display = 'none';
      const last = done[done.length - 1], at = cur && !speed ? [P.X(cur.L.generations), P.Y(Math.max(1e-3, env.t - cur.t0))] : last ? [P.X(last.L.generations), P.Y(val(last))] : null;
      sp.style.display = at ? '' : 'none'; if (at) spot(sp, ...at);
    } };
  };
  const legend = (more) => keys(...WHO.map(([, name, c], wi) => key(`--sw:${c}`, name, 'is-line')), more ? key('--sw:var(--c-hot)', 'being timed now', 'is-ring') : null);
  /* the share of the timing done, a bar: its fill lit, a spark at its end, where the timing has come to */
  const bar = (w) => {
    const f = sv('rect', { height: 4, width: 0, style: 'fill:var(--c-glow)', 'data-lit': 'lit' }), sp = V.spark(1.6, { cy: 2 });
    const e = sv('svg', { width: w, height: 4, viewBox: `0 0 ${w} 4`, style: 'overflow:visible' }, [sv('rect', { width: w, height: 4, style: 'fill:color-mix(in srgb,var(--k-chrome) 30%,transparent)' }), f, sp]);
    e.put = v => { const x = w * Math.min(1, v); f.setAttribute('width', f1(x)); spot(sp, Math.max(1.6, Math.min(w - 1.6, x)), 2); };
    return e;
  };
  const doing = (env, cur) => cur ? ['timing ', WHO[cur.wi][1], ' on ', V.pow(2, Math.log2(cur.L.generations)), ` generations: ${V.fx(env.t - cur.t0, env.t - cur.t0 < 1 ? 2 : 1)} s so far`] : 'every run length is timed';
  const gen = env => { const { done } = state(env); return `${done.length} of ${plan(env).length} timings taken`; };
  const cost = env => `on a copy of the universe · ${V.fx(Math.min(env.t, env.total), 1)} s of ${V.fx(env.total, 1)} s`;
  V.def('viseng.lengths', {
    packs: ['w'], fps: 10, env: async () => { const env = await V.envW(96, 96); plan(env); return env; }, gen, cost,
    steps: {
      1(body, env, s) {
        const r = V.read(''), b = bar(s.bw);
        r.words.style.maxWidth = 'none'; r.room(2);
        body.append(col([r, b], null, { style: '--g:6px' }));
        return () => { const { P, done, cur } = state(env); r.num.textContent = done.length; V.set(r.words, [`of ${P.length} timings taken`, el('br'), cur ? [WHO[cur.wi][1], ' on ', V.pow(2, Math.log2(cur.L.generations))] : 'all of them']); b.put(env.t / env.total); };
      },
      2(body, env, s) {
        const p = chart(env, s.bw, s.bh - 24);
        body.append(col([p.svg, legend()], null, { style: '--g:8px' }));
        return () => p.set();
      },
      3(body, env, s) {
        const p = chart(env, s.bw, s.bh - 56, { fine: true }), b = bar(s.bw), c = cap('');
        body.append(col([p.svg, legend(true), b, c], null, { style: '--g:8px' }));
        return () => { p.set(); const { cur } = state(env); b.put(env.t / env.total); V.set(c, doing(env, cur)); };
      },
      4(body, env) {
        const kv = V.kv(['The timing', ['n', 'timings taken'], ['t', 'time spent'], ['all', 'it will take', `${V.fx(env.total, 1)} s`], ['now', 'being timed'], ['on', 'on a run of'], ['so', 'so far'],
          'At the longest run timed', ['len', 'generations'], ['best', 'the fastest engine alone'], ['race', 'the race'], ['gain', 'the race against the slowest']]);
        const t = V.table(['generations'].concat(WHO.map(w => w[1])), 'v-num');
        const L = V.wide(body, [kv, block('Seconds, as they are measured', t)], [], [V.terms([['Run length', 'The generations run from the loaded pattern in one go. An engine\'s speed depends on it: the recursion needs a long run to pay for its memo, the GPU a run long enough to be worth its start.'],
          ['Alone', 'One engine made to run the whole length, the others off.'], ['The race', 'The engines as a session runs them: racing, the first to finish a stride taking the state.'], SES_TERMS.stride]),
          readFrom('Timed on a copy, beside the universe; the marks appear as each run ends, the longest last, and it can be stopped. Here they appear at the times the paper\'s log has for ', V.file('squares.rle'), ': ', V.file(env.j.log), '.')]);
        const half = Math.floor((L.mw - 24) / 2), p = chart(env, half, 760, { fine: true }), q = chart(env, half, 760, { fine: true, speed: true }), b = bar(L.mw), c = cap('');
        L.M.append(row([legend(true), cap('all axes logarithmic: a decade a step, the dashed lines between at 2 to 9', 'k-dim')], 'v-between v-mid'), row([p.svg, q.svg], null, { style: '--g:24px' }), b, c);
        return () => {
          p.set(); q.set(); const { P, done, cur } = state(env); b.put(env.t / env.total); V.set(c, doing(env, cur));
          kv.put.n(`${done.length} of ${P.length}`); kv.put.t(`${V.fx(Math.min(env.t, env.total), 1)} s`); kv.put.now(cur ? WHO[cur.wi][1] : 'nothing: it is done'); kv.put.on(cur ? [N(cur.L.generations), ' generations'] : '–'); kv.put.so(cur ? `${V.fx(env.t - cur.t0, 2)} s` : '–');
          const full = env.j.lengths.filter((_, li) => done.filter(p => p.li === li).length === WHO.length), last = full[full.length - 1];
          kv.put.len(last ? N(last.generations) : '–');
          if (last) { const alone = ['recursion', 'cells', 'gpu'].map(k => last[k]), bi = alone.indexOf(Math.min(...alone)); kv.put.best(`${WHO[bi][1]}, ${V.time(alone[bi] * 1e6)}`); kv.put.race(V.time(last.race * 1e6)); kv.put.gain(`${V.fx(Math.max(...alone) / last.race, 1)}× faster`); }
          else { kv.put.best('–'); kv.put.race('–'); kv.put.gain('–'); }
          t.fill(env.j.lengths.map((q2, li) => ({ on: cur && cur.li === li, cells: [N(q2.generations)].concat(WHO.map(([k], wi) => done.some(p => p.li === li && p.wi === wi) ? V.fx(q2[k], q2[k] < 1 ? 4 : 2) : cur && cur.li === li && cur.wi === wi ? '…' : '')) })));
        };
      },
    },
  });
}

// ---- viseng.machine: where the cells travel, and what the machine does meanwhile ---------------------------------------------------------
/* The paper's block diagram of the machine (research/tools/fig_gpu_tiles.py, `architecture`), lit by what the machine
   did while a session played (envM). Every pipe is drawn on one logarithmic scale, so many pixels a tenfold from
   1 MB/s: its outline is the rate measured on the link at start-up, its lit core the bytes a second it carries now.
   Measured: the processor's and the memory's counters (the system's), the card's and its link's (its driver's).
   Computed, and said to be: the bytes the tile kernel moves over the card's memory bus, and the frames' part of the
   link. Not counted by anything: the bytes over the host's memory bus. */
{
  const MB = 1e6, GB = 1e9, INK = 'var(--c-ink)', INK2 = 'var(--c-ink2)', CHROME = 'var(--k-chrome)', DIM = 'color-mix(in srgb,var(--c-holo2) 42%,transparent)';
  const rate = b => b >= 99.5e9 ? [N(b / GB), 'GB/s'] : b >= 9.995e9 ? [V.fx(b / GB, 1), 'GB/s'] : b >= 0.9995e9 ? [V.fx(b / GB, 2), 'GB/s'] : [N(b / MB), 'MB/s'];
  const gb = v => rate(v * GB).join(' ');                                              // a measured rate: the pack keeps them in GB/s
  const gib = mib => V.fx(mib / 1024, 2) + ' GiB', mibs = mib => mib >= 1000 ? gib(mib) : V.fx(mib, mib < 100 ? 1 : 0) + ' MiB';
  const pct = v => `${Math.round(v)} %`;
  const engOfRow = (env, r = env.r) => V.ENG[env.j.engines[r[env.col.holder]]];
  const onGpu = (env, r = env.r) => env.j.engines[r[env.col.holder]].startsWith('gpu');
  const coresOf = (env, r = env.r) => [r[env.col.core0], r[env.col.core1], r[env.col.core2], r[env.col.core3]];
  const mean = v => v.reduce((a, b) => a + b, 0) / v.length;
  /* computed, not measured: the tile kernel's dispatches a second, and the bytes its workgroups load and store */
  const dispatches = (env, r = env.r) => env.j.engines[r[env.col.holder]] === 'gpu-tiles' ? r[env.col.rate] / env.j.tile.k : 0;
  const tileBytes = (env, r = env.r) => dispatches(env, r) * r[env.col.woken] * (env.j.tile.read + env.j.tile.written);
  const frameBytes = (env, r = env.r) => r[env.col.frames] * env.j.frame_bytes;
  const pwid = (a, bps) => bps > MB ? a * Math.log10(bps / MB) : 0;
  const T = (x, y, s, anchor = 'start', fill = INK2, cls = 'k-cap') => sv('text', { class: cls, x: f1(x), y: f1(y), 'text-anchor': anchor, style: `fill:${fill}` }, s);
  /* the holder, its swatch among the words; `lit`: the swatch lit (and drawn again only when the holder changes, since a
     lit drawing made anew every frame would have its light made anew too) */
  const who = (env, e, more, lit) => { const E = engOfRow(env); if (lit) { if (e.__e === E) return; e.__e = E; } V.set(e, [sw8(E.c, lit), `${E.name} holds the state`].concat(more || [])); };

  /* the pieces of the drawing */
  const plate = (x, y, w, h, k = 10) => [sv('rect', { x, y, width: w, height: h, style: `fill:color-mix(in srgb,${CHROME} 6%,transparent);stroke:${CHROME};stroke-opacity:.4` }),
    sv('path', { style: 'fill:none;stroke:var(--c-holo2);stroke-width:1.5', d: `M${x},${y + k}V${y}h${k}M${x + w - k},${y}h${k}v${k}M${x + w},${y + h - k}v${k}h${-k}M${x + k},${y + h}h${-k}v${-k}` })];
  const box = (x, y, w, h) => sv('rect', { x: f1(x), y: f1(y), width: f1(w), height: f1(h), style: 'fill:color-mix(in srgb,var(--c-holo) 7%,transparent);stroke:var(--c-holo);stroke-opacity:.75' });
  /* a load: its arc lit, a spark at the arc's end, where the load is now */
  const gauge = (cx, cy, r, w) => {
    const arc = sv('circle', { class: 'k-g-arc', cx: f1(cx), cy: f1(cy), r, pathLength: 100, transform: `rotate(-90 ${f1(cx)} ${f1(cy)})`, style: `stroke-width:${w}`, 'data-lit': 'lit' }), tip = V.spark();
    const ticks = [0, 90, 180, 270].map(a => { const s = Math.sin(a * Math.PI / 180), c = -Math.cos(a * Math.PI / 180), a0 = r + w / 2 + 2, a1 = a0 + 3; return `M${f1(cx + s * a0)},${f1(cy + c * a0)}L${f1(cx + s * a1)},${f1(cy + c * a1)}`; }).join('');
    return { still: [sv('circle', { class: 'k-g-disc', cx: f1(cx), cy: f1(cy), r: r - w / 2 - 2 }), sv('circle', { class: 'k-g-ring', cx: f1(cx), cy: f1(cy), r }), sv('path', { class: 'k-g-tick', d: ticks })], lit: [arc], tip,
      set(v) { const u = Math.max(0, Math.min(100, v)), a = u / 50 * Math.PI; arc.setAttribute('stroke-dasharray', `${f1(u)} 100`); spot(tip, cx + r * Math.sin(a), cy - r * Math.cos(a)); } };   // one colour at any load: the warm ones are the engines'
  };
  /* a memory as sixteen squares of 1 GiB, filled from the first: `a` GiB in one colour (lit: this program's, or the
     engine's), on to `b` GiB in another */
  const memory = (x, y, cw, ch, cg, colA, colB) => {
    const still = [], lit = [], fa = [], fb = [];
    for (let i = 0; i < 16; i++) {
      const cx = x + (i % 8) * (cw + cg), cy = y + (i >> 3) * (ch + cg);
      const a = sv('rect', { x: f1(cx), y: f1(cy), height: ch, width: 0, style: `fill:${colA}`, 'data-lit': 'lit' }), b = sv('rect', { x: f1(cx), y: f1(cy), height: ch, width: 0, style: `fill:${colB}` });
      lit.push(b, a); still.push(sv('rect', { x: f1(cx), y: f1(cy), width: cw, height: ch, style: `fill:none;stroke:${CHROME};stroke-opacity:.8` }));
      fa.push(a); fb.push([b, cx]);
    }
    const part = (v, i) => Math.max(0, Math.min(1, v - i));
    return { still, lit, w: 8 * cw + 7 * cg, h: 2 * ch + cg, set(a, b) {
      for (let i = 0; i < 16; i++) { const pa = part(a, i), pb = Math.max(pa, part(b, i)); fa[i].setAttribute('width', f1(pa * cw)); fb[i][0].setAttribute('x', f1(fb[i][1] + pa * cw)); fb[i][0].setAttribute('width', f1((pb - pa) * cw)); }
    } };
  };
  /* a pipe from one point to another, level or upright: its outline `wm` wide, a core, and the packets running along
     it from the first point to the second (`both`: a second run coming back). The core is lit; the packets, the bytes
     on their way now, at the peak (`now`: how else) */
  const pipe = (x0, y0, x1, y1, wm, colour, o = {}) => {
    const level = y0 === y1, h = wm / 2, run = s => level ? `M${f1(x0)},${f1(y0 + s)}H${f1(x1)}` : `M${f1(x0 + s)},${f1(y0)}V${f1(y1)}`;
    const out = sv('path', { style: `fill:none;stroke:${CHROME};stroke-opacity:.95`, d: run(-h) + run(h) });
    const core = sv('path', { d: run(0), style: `fill:none;stroke:${colour};stroke-opacity:.34;stroke-width:0`, 'data-lit': 'lit' });
    const runs = (o.both ? [-2.5, 2.5] : [0]).map(s => sv('path', { d: run(s), style: `fill:none;stroke:${o.lit || colour};stroke-width:1.5;stroke-dasharray:3 11`, 'data-lit': o.now || 'peak' }));
    const none = o.none ? sv('path', { d: run(0), style: `fill:none;stroke:${CHROME};stroke-dasharray:2 4` }) : null;
    return { still: [out, none], lit: [core, ...runs], runs, set(w, t) {
      core.style.strokeWidth = f1(Math.min(wm, w));
      runs.forEach((p, i) => { p.style.visibility = w > 0 ? 'visible' : 'hidden'; p.style.strokeDashoffset = f1((i ? 1 : -1) * ((t * 56) % 14)); });
    } };
  };

  /* the whole machine: the host, the link, the card; `big`: with one SM enlarged beside the card */
  const full = (env, W, H, big) => {
    const j = env.j, Q = j.rates, c = env.col, TL = j.tile;
    const o = big ? { hw: 430, lz: 250, cw: 640, zg: 64, pad: 18, top: 44, bh: 240, ph: 132, r: 34, gw: 6, cw_: 40, ch: 34, cg: 6, sm: 26, sg: 4, gg: 24, ls: 19, a: 5, strip: 30, name: 'k-body', numc: 'k-num', ty: 28, in: 14, hd: 22, foot: 40, ch_: 6.3 }
      : { hw: 292, lz: 152, cw: W - 444, zg: 0, pad: 12, top: 28, bh: 166, ph: 84, r: 23, gw: 5, cw_: 27.5, ch: 30, cg: 4, sm: 18, sg: 3, gg: 16, ls: 14, a: 3, strip: 22, name: 'k-cap', numc: 'k-body', ty: 18, in: 10, hd: 16, foot: 30, ch_: 5.4 };
    const P = o.pad, hw = o.hw, cx = hw + o.lz, cw = o.cw, yb = o.top, ybb = yb + o.bh, ym = ybb + o.ph, yme = H - o.foot, a = o.a, ls = o.ls, rowY = H - (big ? 14 : 10);
    const still = [], lit = [], over = [];
    const t = (x, y, s, anchor, fill = INK2, cls = o.name) => { const e = T(x, y, s, anchor, fill, cls); over.push(e); return e; };
    const tg = (x, y, s, anchor) => t(x, y, s, anchor, C.ink3, 'k-tag');
    const sq = (x, y, col) => over.push(sv('rect', { x: f1(x), y: f1(y - 8), width: 8, height: 8, style: `fill:${col}` }));
    /* a part's lit pieces; `glow`: in a group of their own that glows. The glow is worked out again whenever its group changes,
       so the groups are small and the packets, which move at every frame, are in none */
    const use = (p, glow) => { still.push(...p.still); if (glow) lit.push(sv('g', { class: 'k-glow' }, p.lit)); else lit.push(...p.lit); return p; };
    /* names at the left, their numbers flush right: returns the numbers' texts */
    const list = (x0, x1, y, rows) => rows.map(([swc, name], i) => { if (swc) sq(x0, y + i * ls, swc); t(x0 + 14, y + i * ls, name); return t(x1, y + i * ls, '', 'end', INK); });
    const mark = (x, y) => { const m = [sv('rect', { x: f1(x), y: f1(y - 8), width: 8, height: 8, 'data-lit': 'peak' }), T(x + 14, y, '', 'start', INK, o.name)]; over.push(...m); return m; };   // the holder, at the peak

    // the host: its processor, its memory, the bus between
    still.push(...plate(.5, .5, hw - 1, H - 1), ...plate(cx + .5, .5, cw - 1, H - 1));
    tg(P, o.ty, 'host'); t(hw - P, o.ty, j.host.cpu, 'end');
    still.push(box(P, yb, hw - 2 * P, o.bh));
    tg(P + o.in, yb + o.hd, `processor · ${j.host.cores} cores`); tg(hw - P - o.in, yb + o.hd, `L3 cache ${j.host.l3_mb} MB`, 'end');
    const gcy = yb + o.bh / 2 + (big ? 6 : 4), gs = [], arcs = [];
    for (let i = 0; i < j.host.cores; i++) {
      const gx = P + (hw - 2 * P) * (i + .5) / j.host.cores, g = gauge(gx, gcy, o.r, o.gw);
      still.push(...g.still); arcs.push(...g.lit);
      gs.push([g, t(gx, gcy + (big ? 7 : 4), '', 'middle', INK, o.numc)]); tg(gx, gcy + o.r + (big ? 28 : 21), 'core ' + i, 'middle');
    }
    lit.push(sv('g', { class: 'k-glow' }, arcs), ...gs.map(([g]) => g.tip));
    t(P, rowY, 'all cores busy'); const allN = t(P + (big ? 140 : 118), rowY, '', 'end', INK);
    t(P + (big ? 190 : 140), rowY, 'by this program'); const procN = t(hw - P, rowY, '', 'end', INK);
    const hpx = hw / 2, hwm = pwid(a, Q.host_read * GB), hp = use(pipe(hpx, ym, hpx, ybb, hwm, C.holo, { none: true }));
    tg(hpx - hwm / 2 - 10, ybb + o.ph / 2 + 3, 'memory bus', 'end');
    const hx = hpx + hwm / 2 + 10, hy = ybb + o.ph / 2 - ls + 3;
    t(hx, hy, `measured ${gb(Q.host_read)} read`); t(hx, hy + ls, `nominal ${gb(Q.host_nominal)}`, 'start', C.ink3); t(hx, hy + 2 * ls, 'now: no counter for it', 'start', C.ink3);
    still.push(box(P, ym, hw - 2 * P, yme - ym));
    tg(P + o.in, ym + o.hd, `${j.host.ram} · ${j.host.ram_gb} GB`);
    const hc = use(memory(P + o.in, ym + o.hd + 10, o.cw_, o.ch, o.cg, C.glow, DIM), true);
    let y = ym + o.hd + 10 + hc.h + ls + 6;
    const [usedN, setN, hostN] = list(P + o.in, hw - P - o.in, y, [[DIM, 'in use, every program'], [C.glow, 'this program'], [null, 'of it, the engines\' own']]);
    const hmark = mark(P + o.in, y + 3 * ls + (big ? 8 : 6));

    // the link
    const x0 = hw - P, x1 = cx + P, xm = (x0 + x1) / 2, yu = yb + o.bh * .3, yd = yb + o.bh * .7, upW = pwid(a, Q.up * GB), dnW = pwid(a, Q.down * GB);
    // the link's packets are the sparks of the drawing: pale already, they are the bytes that cross now
    const up = use(pipe(x0, yu, x1, yu, upW, C.holo, { lit: C.glow, now: 'spark' })), dn = use(pipe(x1, yd, x0, yd, dnW, C.holo, { lit: C.glow, now: 'spark' }));
    const linkText = (py, wm, name, meas) => {
      tg(xm, py - wm / 2 - ls - 8, name, 'middle'); t(xm, py + wm / 2 + ls - 1, `measured ${gb(meas)}`, 'middle', C.ink3);
      return [t(xm + 2, py - wm / 2 - 6, '', 'end', INK, o.numc), t(xm + 7, py - wm / 2 - 6, '', 'start')];
    };
    const upT = linkText(yu, upW, 'host → GPU', Q.up), dnT = linkText(yd, dnW, 'GPU → host', Q.down);
    t(xm, ybb + o.hd, `the link: PCIe ${j.host.link_gen}.0 ×${j.host.link_width}`, 'middle'); t(xm, ybb + o.hd + ls, `nominal ${gb(Q.link_nominal)} each way`, 'middle', C.ink3);
    let frN = null;
    if (big) { t(xm, ybb + o.hd + 3 * ls, 'of GPU → host, the frames: computed', 'middle'); frN = t(xm, ybb + o.hd + 4 * ls + 2, '', 'middle', INK); }
    // how a pipe is read
    let ky = ym + o.hd; const kx = hw + (big ? 30 : 10);
    tg(kx, ky, 'a pipe\'s width'); ky += big ? 28 : 20;
    for (const [v, name] of [[1e7, '10 MB/s'], [1e9, '1 GB/s'], [1e11, '100 GB/s'], [1e13, '10,000 GB/s']]) {
      const w = pwid(a, v), top = ky - 5;                                    // a piece of pipe of that width, its words beside its middle
      still.push(sv('rect', { x: kx, y: f1(top), width: 24, height: f1(w), style: `fill:color-mix(in srgb,${CHROME} 22%,transparent)` }),
        sv('path', { d: `M${kx},${f1(top)}h24M${kx},${f1(top + w)}h24`, style: `fill:none;stroke:${CHROME}` }));
      t(kx + 32, top + w / 2 + 3.5, name, 'start', C.ink3); ky += Math.max(ls, w + 9);
    }
    ky += 8;
    still.push(sv('path', { d: `M${kx},${ky - 4}h24M${kx},${ky + 4}h24`, style: `fill:none;stroke:${CHROME}` })); t(kx + 32, ky + 3.5, 'the rate measured'); ky += ls + 4;
    still.push(sv('path', { d: `M${kx},${ky}h24`, style: `fill:none;stroke:${C.holo};stroke-opacity:.34;stroke-width:6` }), sv('path', { d: `M${kx},${ky}h24`, style: `fill:none;stroke:${C.glow};stroke-width:1.5;stroke-dasharray:3 11` }));
    t(kx + 32, ky + 3.5, 'bytes a second now'); ky += ls + 4;
    still.push(sv('path', { d: `M${kx},${ky}h24`, style: `fill:none;stroke:${CHROME};stroke-dasharray:2 4` })); t(kx + 32, ky + 3.5, 'not counted');

    // the card: the chip, its memory, the bus between
    tg(cx + P, o.ty, 'card'); t(cx + cw - P, o.ty, j.gpu.name, 'end');
    still.push(box(cx + P, yb, cw - 2 * P, o.bh));
    const G = j.gpu, nsm = G.gpc * G.tpc * G.sm_per_tpc, gw = G.tpc * o.sm + (G.tpc - 1) * o.sg, gridW = G.gpc * gw + (G.gpc - 1) * o.gg;
    const gx0 = cx + cw - P - o.in - gridW, gy = yb + o.hd + (big ? 30 : 24), gbot = gy + 2 * o.sm + o.sg;
    tg(cx + P + o.in, yb + o.hd, `chip ${G.die} · ${nsm} SM, ${G.cores} cores each`);
    t(cx + cw - P - o.in - (big ? 48 : 38), yb + o.hd, 'busy', 'end'); const loadN = t(cx + cw - P - o.in, yb + o.hd, '', 'end', INK);
    const sms = sv('g', { class: 'k-glow', style: `fill:${C.holo}`, 'data-lit': 'lit' }), smAt = [];   // lit as a group: its light keeps the group's fill-opacity, the load
    for (let g = 0; g < G.gpc; g++) {
      const sx = gx0 + g * (gw + o.gg);
      tg(sx + gw / 2, gy - 6, 'GPC ' + g, 'middle');
      for (let i = 0; i < G.tpc * G.sm_per_tpc; i++) {
        const x = sx + (i >> 1) * (o.sm + o.sg), yy = gy + (i & 1) * (o.sm + o.sg);
        sms.append(sv('rect', { x: f1(x), y: f1(yy), width: o.sm, height: o.sm })); smAt.push([x, yy]);
        still.push(sv('rect', { x: f1(x), y: f1(yy), width: o.sm, height: o.sm, style: 'fill:none;stroke:var(--c-holo);stroke-opacity:.6' }));
      }
    }
    lit.push(sms);
    still.push(sv('path', { class: 'k-g-fine', d: `M${f1(gx0)},${f1(gbot + 4)}H${f1(gx0 + gridW)}` }));
    still.push(sv('rect', { x: f1(cx + P), y: f1(yu - 16), width: big ? 14 : 9, height: f1(yd - yu + 32), style: 'fill:color-mix(in srgb,var(--c-holo2) 20%,transparent);stroke:var(--c-holo2)' }));
    const strip = (sy, left, right) => {
      still.push(sv('rect', { x: f1(gx0), y: f1(sy), width: f1(gridW), height: o.strip, style: 'fill:color-mix(in srgb,var(--c-holo2) 9%,transparent);stroke:var(--c-holo2);stroke-opacity:.8' }));
      t(gx0 + 8, sy + o.strip / 2 + 3.5, left, 'start', INK); t(gx0 + gridW - 8, sy + o.strip / 2 + 3.5, right, 'end');
    };
    strip(gbot + (big ? 14 : 9), `L2 cache · ${G.l2_mb} MB`, `measured ${gb(Q.l2_read)} read`);
    strip(ybb - o.strip - (big ? 10 : 6), 'memory interface', `${G.bus_bits} bits · nominal ${gb(Q.vram_nominal)}`);
    const way = smAt[G.tpc * G.sm_per_tpc + 1], px = way[0] + o.sm / 2, vwm = pwid(a, Q.vram_read * GB), vp = use(pipe(px, ym, px, ybb, vwm, C.gpu, { both: true }));
    /* a tile's way on, inside the chip: over the interface and the L2 into an SM, sixteen generations there, and back */
    const wayIn = [-2.5, 2.5].map(s => sv('path', { d: `M${f1(px + s)},${f1(ybb)}V${f1(way[1] + o.sm)}`, style: `fill:none;stroke:${C.gpu};stroke-width:1.5;stroke-dasharray:3 11`, 'data-lit': 'peak' }));
    const wayRing = sv('rect', { x: f1(way[0] - 2), y: f1(way[1] - 2), width: o.sm + 4, height: o.sm + 4, style: `fill:none;stroke:${C.gpu};stroke-width:1.5`, 'data-lit': 'peak' });
    lit.push(...wayIn, wayRing);
    tg(px - vwm / 2 - 10, ybb + o.ph / 2 + 3, 'memory bus', 'end');
    const vx0 = px + vwm / 2 + 10, vy = ybb + o.ph / 2 - 1.5 * ls + 3, nx = vx0 + (big ? 40 : 34);
    t(vx0, vy, big ? `measured ${gb(Q.vram_read)} read, ${gb(Q.vram_copy)} copied` : `measured ${gb(Q.vram_read)} read`);
    const vN = t(nx, vy + ls, '', 'end', INK), vU = t(nx + 4, vy + ls, '');
    const mcN = t(nx, vy + 2 * ls, '', 'end', INK); t(nx + 4, vy + 2 * ls, '% of the time its controller is busy');
    const sumT = t(vx0, vy + 3 * ls, '', 'start', C.ink3);
    still.push(box(cx + P, ym, cw - 2 * P, yme - ym));
    tg(cx + P + o.in, ym + o.hd, `GDDR7 · ${G.vram_gb} GB`);
    const vc = use(memory(cx + P + o.in, ym + o.hd + 10, o.cw_, o.ch, o.cg, C.gpu, DIM), true);
    const cl = cx + P + o.in, cr = cx + cw - P - o.in, cmid = cl + (cr - cl) / 2;
    const [a0, a1, b0, b1] = big ? [cl, cmid - 16, cmid + 16, cr] : [cl + vc.w + 20, cr, cl + vc.w + 20, cr];
    y = big ? ym + o.hd + 10 + vc.h + ls + 6 : ym + o.hd + 19;
    const [vramN, gridsN] = list(a0, a1, y, [[DIM, 'in use, every program'], [C.gpu, 'the engine\'s grids']]);
    const gmark = mark(a0, y + 2 * ls + (big ? 8 : 6));
    const gy2 = big ? y : y + 3 * ls + 12;
    const [gridN, liveN, wokeN] = list(b0, b1, gy2, [[null, 'its grid, in tiles'], [null, 'tiles with live cells'], [null, 'awake for the next dispatch']]);
    const foot = [['power', 'power', v => V.fx(v, 1) + ' W', .2], ['temperature', 'temperature', v => N(v) + ' °C', .23], ['clock', 'core clock', v => N(v) + ' MHz', .26], ['memory_clock', 'memory clock', v => N(v) + ' MHz', .31]];
    let fx = cx + P; const footN = foot.map(([k, name, fn, share], i) => { const w = (cw - 2 * P) * share, x = fx; fx += w; t(x, rowY, name); return [k, fn, t(x + w - (i < 3 ? (big ? 30 : 14) : 0), rowY, '', 'end', INK)]; });

    // one SM, enlarged
    let smCores = null, wgN = null, lanesN = null;
    if (big) {
      const zx = cx + cw + o.zg, zw = W - zx, zh = 560, per = G.cores / G.slices, slw = (zw - 2 * P) / G.slices, lanes = TL.window[0] / 32 * TL.window[1];
      still.push(...plate(zx + .5, .5, zw - 1, zh - 1));
      tg(zx + P, o.ty, `one SM of ${nsm}`); t(zx + zw - P, o.ty, `${G.slices} slices of ${per} cores`, 'end');
      const ly = gy - 21, turn = cx + cw + o.zg / 2;
      still.push(sv('path', { class: 'k-lead', d: `M${f1(way[0] - 2)},${f1(way[1] + o.sm / 2)}H${f1(way[0] - o.gg / 2)}V${f1(ly)}H${f1(turn)}V${f1(yb + 60)}H${f1(zx)}`, 'data-lit': 'lit' }));
      smCores = sv('g', { class: 'k-glow', style: `fill:${C.holo}`, 'data-lit': 'lit' });
      const part = (x, yy, w, name) => { still.push(sv('rect', { x: f1(x), y: f1(yy), width: f1(w), height: 18, style: `fill:none;stroke:${CHROME};stroke-opacity:.7` })); t(x + w / 2, yy + 13, name, 'middle', C.ink3, 'k-cap'); };
      for (let k = 0; k < G.slices; k++) {
        const sx = zx + P + k * slw, w = slw - 6, cs = (w - 14) / 4;
        still.push(box(sx, yb, w, o.bh));
        part(sx + 6, yb + 6, w - 12, 'warp sched.'); part(sx + 6, yb + 28, w - 12, 'registers');
        for (let i = 0; i < per; i++) smCores.append(sv('rect', { x: f1(sx + 7 + (i % 4) * cs), y: f1(yb + 54 + (i >> 2) * 15), width: f1(cs - 2), height: 12 }));
        t(sx + w / 2, yb + 54 + 8 * 15 + 10, `${per} cores`, 'middle', C.ink3, 'k-cap');
        part(sx + 6, yb + 54 + 8 * 15 + 18, w - 12, 'load/store'); part(sx + 6, yb + 54 + 8 * 15 + 40, w - 12, 'tensor');
        const w1 = pwid(a, Q.shared / nsm * GB);
        still.push(sv('path', { d: `M${f1(sx + w / 2 - w1 / 2)},${ybb}v30M${f1(sx + w / 2 + w1 / 2)},${ybb}v30`, style: `fill:none;stroke:${CHROME};stroke-opacity:.95` }));
      }
      lit.push(smCores);
      const l1y = ybb + 30, l1w = zw - 2 * P - 6;
      still.push(sv('rect', { x: f1(zx + P), y: l1y, width: f1(l1w), height: 30, style: 'fill:color-mix(in srgb,var(--c-holo2) 9%,transparent);stroke:var(--c-holo2);stroke-opacity:.8' }),
        sv('rect', { x: f1(zx + P), y: l1y, width: f1(l1w * TL.arrays / (G.l1_kb * 1024)), height: 30, style: `fill:${C.gpu}` }));
      t(zx + P + l1w - 8, l1y + 19, `L1 and shared memory · ${G.l1_kb} KB`, 'end', INK);
      y = l1y + 30 + 24;
      t(zx + P, y, `measured ${gb(Q.shared / nsm)} from workgroup memory`); y += ls;
      t(zx + P, y, `(${gb(Q.shared)} on ${nsm} SMs); global memory, in L1: ${gb(Q.l1_read)}`, 'start', C.ink3); y += ls + 8;
      sq(zx + P, y, C.gpu); t(zx + P + 14, y, `a workgroup's two arrays, to scale: ${V.fx(TL.arrays / 1024, 1)} KB`); y += ls;
      t(zx + P + 14, y, `its ${lanes} lanes run as ${lanes / 32} warps of 32`, 'start', C.ink3); y += ls + 8;
      wgN = t(zx + P + 62, y, '', 'end', INK); t(zx + P + 68, y, 'workgroups a second here, computed'); y += ls;
      lanesN = t(zx + P + 62, y, '', 'end', INK); t(zx + P + 68, y, 'million lanes stepped a second'); y += ls + 14;
      t(zx + P, y, 'Every SM is lit alike: the driver counts', 'start', C.ink3); t(zx + P, y + ls, 'one load for the whole chip.', 'start', C.ink3);
    }

    const svg = sv('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}` }, [sv('g', null, still.filter(Boolean)), sv('g', null, lit), sv('g', null, over)]);
    return { svg, set() {
      const r = env.r, cs = coresOf(env), L = r[c.load], E = engOfRow(env), g = onGpu(env), tb = tileBytes(env), upB = r[c.up] * MB, dnB = r[c.down] * MB;
      gs.forEach(([gg, num], i) => { gg.set(cs[i]); num.textContent = pct(cs[i]); });
      allN.textContent = pct(mean(cs)); procN.textContent = pct(r[c.process]);
      hc.set(r[c.set] / 1024, r[c.used] / 1024); usedN.textContent = gib(r[c.used]); setN.textContent = gib(r[c.set]); hostN.textContent = mibs(r[c.host]);
      const op = (.05 + .85 * L / 100).toFixed(3); sms.style.fillOpacity = op; loadN.textContent = pct(L);
      up.set(pwid(a, upB), env.t); dn.set(pwid(a, dnB), env.t); vp.set(pwid(a, tb), env.t); hp.set(0, env.t);
      for (const [[n, u], b] of [[upT, upB], [dnT, dnB]]) { const w = rate(b); n.textContent = w[0]; u.textContent = w[1]; }
      const w = rate(tb); vN.textContent = w[0]; vU.textContent = `${w[1]} now, computed:`; mcN.textContent = N(r[c.controller]);
      sumT.textContent = tb ? `${N(dispatches(env))} dispatches a second × ${r[c.woken]} tiles × ${N(TL.read + TL.written)} B` : 'no tile is being stepped';
      vc.set(r[c.grids] / 1024, r[c.vram] / 1024); vramN.textContent = gib(r[c.vram]); gridsN.textContent = mibs(r[c.grids]);
      const has = r[c.grids] > 0;
      gridN.textContent = has ? `${j.grid[0]} × ${j.grid[1]}` : '–'; liveN.textContent = has ? N(r[c.live]) : '–'; wokeN.textContent = has ? N(r[c.woken]) : '–';
      for (const [k, fn, e] of footN) e.textContent = fn(r[c[k]]);
      for (const [m, show] of [[hmark, !g], [gmark, g]]) { m[0].style.visibility = m[1].style.visibility = show ? 'visible' : 'hidden'; m[0].style.fill = `var(${E.c})`; m[1].textContent = show ? `${E.name} holds the state here` : ''; }
      wayIn.forEach((p, i) => { p.style.visibility = tb > 0 ? 'visible' : 'hidden'; p.style.strokeDashoffset = f1((i ? 1 : -1) * ((env.t * 56) % 14)); });
      wayRing.style.visibility = g ? 'visible' : 'hidden';
      if (frN) frN.textContent = rate(frameBytes(env)).join(' ');
      if (smCores) { smCores.style.fillOpacity = op; const wg = dispatches(env) * r[c.woken] / nsm; wgN.textContent = N(wg); lanesN.textContent = V.fx(wg * TL.window[0] / 32 * TL.window[1] * TL.k / 1e6, 1); }
    } };
  };

  /* the same machine, small: the loads, the memories in use, the link */
  const compact = (env, W) => {
    const j = env.j, Q = j.rates, c = env.col, G = j.gpu, a = 2.2, hw = 150, cx = W - 150, P = 9, H = 150, still = [], lit = [], over = [];
    const t = (x, y, s, anchor, fill = INK2, cls = 'k-cap') => { const e = T(x, y, s, anchor, fill, cls); over.push(e); return e; };
    const use = (p, glow) => { still.push(...p.still); if (glow) lit.push(sv('g', { class: 'k-glow' }, p.lit)); else lit.push(...p.lit); return p; };
    still.push(...plate(.5, .5, hw - 1, H - 1, 7), ...plate(cx + .5, .5, hw - 1, H - 1, 7));
    t(P, 15, 'host', 'start', C.ink3, 'k-tag'); const allN = t(hw - P, 15, '', 'end', INK);
    t(cx + P, 15, 'card', 'start', C.ink3, 'k-tag'); const loadN = t(cx + hw - P, 15, '', 'end', INK);
    const gs = [0, 1, 2, 3].map(i => gauge(P + (hw - 2 * P) * (i + .5) / 4, 44, 11, 4));
    for (const g of gs) still.push(...g.still);
    lit.push(sv('g', { class: 'k-glow' }, gs.flatMap(g => g.lit)), ...gs.map(g => g.tip));
    const sms = sv('g', { class: 'k-glow', style: `fill:${C.holo}`, 'data-lit': 'lit' }), per = G.tpc * G.sm_per_tpc, sx = cx + (hw - (per * 11 - 2)) / 2;
    for (let i = 0; i < G.gpc * per; i++) {
      const x = sx + (i % per) * 11, y = 28 + Math.floor(i / per) * 11;
      sms.append(sv('rect', { x: f1(x), y, width: 9, height: 9 })); still.push(sv('rect', { x: f1(x), y, width: 9, height: 9, style: 'fill:none;stroke:var(--c-holo);stroke-opacity:.6' }));
    }
    lit.push(sms);
    const hp = use(pipe(hw / 2, 86, hw / 2, 64, pwid(a, Q.host_read * GB), C.holo, { none: true })), vwm = pwid(a, Q.vram_read * GB), vp = use(pipe(cx + hw / 2, 86, cx + hw / 2, 64, vwm, C.gpu, { both: true }));
    const mw = 8 * 14 + 7 * 2.5, hc = use(memory((hw - mw) / 2, 88, 14, 10, 2.5, C.glow, DIM), true), vc = use(memory(cx + (hw - mw) / 2, 88, 14, 10, 2.5, C.gpu, DIM), true);
    const usedN = t(hw / 2, 126, '', 'middle', INK), vramN = t(cx + hw / 2, 126, '', 'middle', INK);
    t(hw / 2, 140, 'memory in use', 'middle', C.ink3, 'k-tag'); t(cx + hw / 2, 140, 'memory in use', 'middle', C.ink3, 'k-tag');
    const xm = W / 2, upW = pwid(a, Q.up * GB), dnW = pwid(a, Q.down * GB), up = use(pipe(hw, 42, cx, 42, upW, C.holo, { lit: C.glow, now: 'spark' })), dn = use(pipe(cx, 96, hw, 96, dnW, C.holo, { lit: C.glow, now: 'spark' }));
    const lt = (py, name) => { t(xm, py + 18, name, 'middle', C.ink3, 'k-tag'); return [t(xm + 2, py - 10, '', 'end', INK, 'k-body'), t(xm + 7, py - 10, '')]; };
    const upT = lt(42, 'host → GPU'), dnT = lt(96, 'GPU → host');
    const svg = sv('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}` }, [sv('g', null, still.filter(Boolean)), sv('g', null, lit), sv('g', null, over)]);
    return { svg, set() {
      const r = env.r, cs = coresOf(env), L = r[c.load], tb = tileBytes(env);
      gs.forEach((g, i) => g.set(cs[i])); allN.textContent = pct(mean(cs)); loadN.textContent = pct(L); sms.style.fillOpacity = (.05 + .85 * L / 100).toFixed(3);
      hc.set(r[c.set] / 1024, r[c.used] / 1024); vc.set(r[c.grids] / 1024, r[c.vram] / 1024);
      usedN.textContent = `${V.fx(r[c.used] / 1024, 1)} of ${V.fx(j.memory / 1024, 1)} GiB`; vramN.textContent = `${V.fx(r[c.vram] / 1024, 1)} of ${V.fx(j.vram / 1024, 1)} GiB`;
      up.set(pwid(a, r[c.up] * MB), env.t); dn.set(pwid(a, r[c.down] * MB), env.t); vp.set(pwid(a, tb), env.t); hp.set(0, env.t);
      for (const [[n, u], b] of [[upT, r[c.up] * MB], [dnT, r[c.down] * MB]]) { const w = rate(b); n.textContent = w[0]; u.textContent = w[1]; }
    } };
  };

  /* a minute of some of the counters: lines [fn(row), colour, dashes] against `y`, with marks at `refs` [value, words]. The
     lines are lit, a spark at each one's newest sample */
  const series = (env, w, h, o) => {
    const span = 60, P = V.plot({ w, h, l: o.l || 40, r: 10, t: 20, b: 30, x: { min: -span, max: 0, ticks: seconds(-span, 0, 15), fmt: v => v ? `−${-v} s` : 'now', label: 'seconds ago' }, y: o.y });
    for (const [v, words] of o.refs || []) { P.marks.append(sv('path', { class: 'k-c-stem', style: 'stroke-dasharray:5 4', d: `M${P.l},${f1(P.Y(v))}H${P.r}` })); P.axes.append(tx(P.r - 4, P.Y(v) - 4, words, 'end')); }
    const paths = o.lines.map(([, colour, dash, wide]) => P.path('k-c-line', { style: `stroke:${colour};stroke-width:${wide || 1.1}${dash ? ';stroke-dasharray:' + dash : ''}`, 'data-lit': 'lit' })), ends = o.lines.map(() => V.spark());
    P.marks.append(...ends);
    let was = -1;
    return { svg: P.svg, set() {
      const i1 = env.index(); if (i1 === was) return; was = i1;
      const R = env.j.rows, t0 = R[i1][0], i0 = Math.max(0, i1 - Math.round(span / env.j.every));
      o.lines.forEach(([fn], k) => { let d = ''; for (let i = i0; i <= i1; i++) d += (d ? 'L' : 'M') + f1(P.X(R[i][0] - t0)) + ',' + f1(P.Y(fn(R[i]))); paths[k].setAttribute('d', d); spot(ends[k], P.X(0), P.Y(fn(R[i1]))); });
    } };
  };
  const TERM = [
    ['Busy', 'The share of a stretch of time in which a part was at work: a core running any program, the card running any kernel, its memory controller reading or writing. For a core it is the half second before; for the card, what its driver last summed.'],
    ['Measured', 'The rate a link or a memory gave when it was timed on this machine, by reading and copying blocks of every size: the most it has been seen to carry. A pipe\'s outline.'],
    ['Nominal', 'The rate the part\'s specification gives: its lanes or bits, times the rate of one.'],
    ['Now', 'The bytes a second at this moment, a pipe\'s lit core. Over the link they are the driver\'s count, of every program. Over the card\'s memory bus they are computed from the engine\'s own counts. Over the host\'s memory bus nothing counts them.'],
    ['Dispatch', 'One run of the tile kernel on the card: every tile awake is loaded into an SM\'s shared memory with the cells around it, stepped 16 generations there, and stored.'],
  ];
  const gen = env => `generation ${N(env.r[env.col.generation])}`;
  const cost = () => 'the system\'s and the driver\'s counters · read 10 times a second';
  V.def('viseng.machine', {
    packs: ['m'], fps: 20, env: () => V.envM(30, 3), gen, cost,
    steps: {
      1(body, env) {
        const r = V.read(''), w = el('span'), c = env.col;
        r.words.style.maxWidth = 'none'; r.room(4);
        body.append(r);
        return () => { const g = onGpu(env); r.num.textContent = pct(g ? env.r[c.load] : mean(coresOf(env))); who(env, w, null, 'peak'); V.set(r.words, [g ? 'of the time the card is busy' : 'of the processor is busy', el('br'), w]); };
      },
      2(body, env, s) {
        const d = compact(env, s.bw), w = cap(''), n = cap(''), c = env.col;
        body.append(col([d.svg, row([w, n], 'v-between'), keys(key(`--sw:${DIM}`, 'memory in use'), key(`--sw:${C.glow}`, 'this program\'s'), key(`--sw:${C.gpu}`, 'the GPU engine\'s'), key(`--sw:${CHROME}`, 'a link\'s measured rate', 'is-ring'))], null, { style: '--g:9px' }));
        return () => { d.set(); who(env, w); n.textContent = `${N(env.r[c.rate])} generations a second`; };
      },
      3(body, env, s) {
        const d = full(env, s.bw, s.bh - 24, false), w = cap(''), c = env.col;
        body.append(col([d.svg, row([w, cap('a square of memory is 1 GiB · a pipe is 3 pixels wider for every tenfold, from 1 MB/s', 'k-dim')], 'v-between')], null, { style: '--g:10px' }));
        return () => { d.set(); who(env, w, ` · ${N(env.r[c.rate])} generations a second · ${N(env.r[c.frames])} frames a second`); };
      },
      4(body, env, s) {
        const j = env.j, Q = j.rates, c = env.col, TL = j.tile, nsm = j.gpu.gpc * j.gpu.tpc * j.gpu.sm_per_tpc;
        const kv = V.kv(['Now', ['t', 'into the recording'], ['g', 'generation'], ['who', 'holds the state'], ['rate', 'generations a second'], ['fr', 'frames a second'],
          'The processor, busy', ['c0', 'core 0'], ['c1', 'core 1'], ['c2', 'core 2'], ['c3', 'core 3'], ['all', 'all four'], ['proc', 'of all four, by this program'],
          'The host\'s memory', ['used', 'in use, every program'], ['set', 'this program'], ['host', 'of it, the engines\' own'],
          'The card', ['load', 'busy'], ['mc', 'its memory controller busy'], ['vram', 'memory in use, every program'], ['grids', 'the engine\'s grids'], ['pw', 'power'], ['temp', 'temperature'], ['clk', 'core clock'], ['mclk', 'memory clock'], ['fan', 'fan'],
          'The link', ['up', 'host → GPU'], ['down', 'GPU → host'], ['frm', 'of it the frames, computed'],
          'The tile kernel, computed', ['disp', 'dispatches a second'], ['woken', `tiles awake, of ${N(j.grid[0] * j.grid[1])}`], ['tb', 'over the card\'s memory bus'], ['share', 'of that bus\'s measured rate']]);
        const tb = V.table(['link', 'now', 'measured', 'nominal', 'used'], 'v-num', 6);
        const L = V.wide(body, [kv], [], [V.terms(TERM), block('Every link, by what it can carry', tb),
          readFrom('The processor\'s and the memory\'s counters are the system\'s; the card\'s and its link\'s are its driver\'s. Recorded while ', V.file(j.pattern), ` rested ${j.before} s, played at full speed for ${j.seconds} s and rested again. The rates measured are the paper's: `, V.file(j.log),
            `. A tile is ${N(TL.read + TL.written)} bytes a dispatch: ${N(TL.read)} loaded, ${N(TL.written)} stored. The universe is asked once a second for its tiles and the engines' bytes: ${V.time(j.asked_us)} each time.`)]);
        const dh = 700, d = full(env, L.mw, dh, true), cw = Math.floor((L.mw - 48) / 3), ch = Math.max(150, Math.floor((s.bh - 26 - dh - 3 * 18 - 2 * 24) / 2));
        const pc = v => v + ' %', lin = (max, step, fmt, label) => ({ min: 0, max, ticks: seconds(0, max, step), fmt, label });
        const dec = V.decades(1e6, 1e10);
        const charts = [
          ['The processor', [[C.holo, 'a core', 'is-line'], [C.glow, 'this program, of all four', 'is-line']], series(env, cw, ch, { y: lin(100, 25, pc, 'busy'),
            lines: [0, 1, 2, 3].map(i => [r => r[c.core0 + i], 'color-mix(in srgb,var(--c-holo2) 55%,transparent)']).concat([[r => r[c.process], C.glow, null, 1.5]]) })],
          ['The card', [[C.holo, 'the chip', 'is-line'], [C.glow, 'its memory controller', 'is-line']], series(env, cw, ch, { y: lin(100, 25, pc, 'busy'), lines: [[r => r[c.load], C.holo, null, 1.5], [r => r[c.controller], C.glow]] })],
          ['The link', [[C.holo, 'host → GPU', 'is-line'], [C.glow, 'GPU → host', 'is-line'], [C.ink3, 'of it the frames, computed', 'is-line']], series(env, cw, ch, { l: 58,
            y: { min: 1e6, max: 1e10, log: true, ticks: dec.major, minor: dec.minor, fmt: v => rate(v).join(' '), label: 'bytes a second' }, refs: [[Q.up * GB, `measured, to the GPU: ${gb(Q.up)}`], [Q.down * GB, `measured, to the host: ${gb(Q.down)}`]],
            lines: [[r => frameBytes(env, r), C.ink3, '2 3'], [r => r[c.up] * MB, C.holo, null, 1.5], [r => r[c.down] * MB, C.glow, null, 1.5]] })],
          ['The card\'s memory bus', [[C.gpu, 'the tiles\' bytes, computed', 'is-line']], series(env, cw, ch, { y: lin(10, 2, v => v, 'GB a second'), lines: [[r => tileBytes(env, r) / GB, C.gpu, null, 1.5]] })],
          ['Memory in use', [[C.holo, 'the host\'s', 'is-line'], [C.glow, 'of it this program', 'is-line'], [C.hot, 'the card\'s', 'is-line']], series(env, cw, ch, { y: lin(16, 4, v => v, 'GiB'),
            lines: [[r => r[c.used] / 1024, C.holo, null, 1.5], [r => r[c.set] / 1024, C.glow], [r => r[c.vram] / 1024, C.hot]] })],
          ['The card\'s power and heat', [[C.hot, 'watts', 'is-line'], [C.holo, '°C', 'is-line']], series(env, cw, ch, { y: lin(80, 20, v => v, 'watts, °C'), lines: [[r => r[c.power], C.hot, null, 1.5], [r => r[c.temperature], C.holo]] })],
        ];
        const cell = ([title, ks, p]) => col([row([cap(title), keys(...ks.map(([sw, name, cls]) => key(`--sw:${sw}`, name, cls)))], 'v-between v-mid'), p.svg], null, { style: `--g:6px;width:${cw}px;flex:none` });
        L.M.append(row([keys(key(`--sw:${DIM}`, 'memory in use'), key(`--sw:${C.glow}`, 'this program\'s'), key(`--sw:${C.gpu}`, 'GPU tiles: its grids, a tile\'s way')),
          cap('a square of memory is 1 GiB · a pipe is 5 pixels wider for every tenfold, from 1 MB/s', 'k-dim')], 'v-between v-mid'), d.svg,
          row(charts.slice(0, 3).map(cell), null, { style: '--g:24px' }), row(charts.slice(3).map(cell), null, { style: '--g:24px' }));
        return () => {
          d.set(); charts.forEach(x => x[2].set());
          const r = env.r, E = engOfRow(env), cs = coresOf(env), tbs = tileBytes(env), upB = r[c.up] * MB, dnB = r[c.down] * MB, words = b => rate(b).join(' ');
          kv.put.t(`${V.fx(env.t, 1)} s`); kv.put.g(N(r[c.generation])); kv.put.who([sw8(E.c), E.name]); kv.put.rate(N(r[c.rate])); kv.put.fr(N(r[c.frames]));
          cs.forEach((v, i) => kv.put['c' + i](pct(v))); kv.put.all(pct(mean(cs))); kv.put.proc(pct(r[c.process]));
          kv.put.used(gib(r[c.used])); kv.put.set(gib(r[c.set])); kv.put.host(mibs(r[c.host]));
          kv.put.load(pct(r[c.load])); kv.put.mc(pct(r[c.controller])); kv.put.vram(gib(r[c.vram])); kv.put.grids(mibs(r[c.grids])); kv.put.pw(V.fx(r[c.power], 1), 'W'); kv.put.temp(N(r[c.temperature]), '°C');
          kv.put.clk(N(r[c.clock]), 'MHz'); kv.put.mclk(N(r[c.memory_clock]), 'MHz'); kv.put.fan(pct(r[c.fan]));
          kv.put.up(words(upB)); kv.put.down(words(dnB)); kv.put.frm(words(frameBytes(env)));
          kv.put.disp(N(dispatches(env))); kv.put.woken(N(r[c.woken])); kv.put.tb(words(tbs)); kv.put.share(V.pct(tbs, Q.vram_read * GB, 1));
          const of = (b, m) => V.pct(b, m * GB, b < m * GB / 10 ? 1 : 0), no = V.td('–', 'is-dim');
          tb.fill([['host memory', V.td('not counted', 'is-dim'), gb(Q.host_read), gb(Q.host_nominal), no.cloneNode(true)], ['host → GPU', words(upB), gb(Q.up), gb(Q.link_nominal), of(upB, Q.up)],
            ['GPU → host', words(dnB), gb(Q.down), gb(Q.link_nominal), of(dnB, Q.down)], { on: tbs > 0, cells: ['card memory', words(tbs), gb(Q.vram_read), gb(Q.vram_nominal), of(tbs, Q.vram_read)] },
            ['L2 cache', no.cloneNode(true), gb(Q.l2_read), no.cloneNode(true), no.cloneNode(true)], [`an SM's own, of ${nsm}`, no.cloneNode(true), gb(Q.shared / nsm), no.cloneNode(true), no.cloneNode(true)]]);
        };
      },
    },
  });
}
})();
