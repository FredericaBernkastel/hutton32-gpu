/* GHL: the engines at work, as visuals. Copied to ui/mock/vis by ui/tools/mock_vis.py: edit ui/tools/vis/eng.js.
   Built on the paper's own panels: the strips of plain cells (research/tools/fig_tiles.py), the GPU's epoch and one
   workgroup (fig_gpu_tiles.py), the events (fig_events.py), the race by run length (fig_runlength.py). */
'use strict';
(() => {
const V = window.V, { el, sv, n: N, row, col, cap, tag } = V;
const C = { tiles: 'var(--c-eng-tiles)', gpu: 'var(--c-eng-gpu)', rec: 'var(--c-eng-recursion)', ev: 'var(--c-eng-events)', holo: 'var(--c-holo2)', hot: 'var(--c-hot)', glow: 'var(--c-glow)', ink3: 'var(--c-ink3)' };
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
  /* the lines of the run so far, and the part that grows while the page plays */
  const lines = (env, P, which) => which.map(k => {
    const [i, , c] = SER[k], f = g => Math.max(1, env.hist(g)[i]);
    P.path('k-c-line', { style: `--e:${c};stroke-width:1`, d: V.hull(P, 1, env.at, f) });
    const tail = P.path('k-c-line', { style: `--e:${c};stroke-width:1` }), dot = sv('circle', { class: 'k-c-now', r: 3.5 });
    P.marks.append(dot);
    return env2 => { const v = f(env2.g); tail.setAttribute('d', V.hull(P, env2.at, env2.g, f)); dot.setAttribute('cx', P.X(env2.g)); dot.setAttribute('cy', P.Y(v)); };
  });
  const ceiling = (env, P, text) => {
    const y = Math.round(P.Y(env.j.held * 16)) + .5;
    P.marks.append(sv('path', { class: 'k-lead is-dash', d: `M${P.l},${y}H${P.r}` }));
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
        const recent = SER.map(([i, , c]) => [i, Q.path('k-c-line', { style: `--e:${c};stroke-width:1.25` })]);
        L.M.append(row([V.keys(SER.map(([, name, c]) => [c, name, 'line'])), cap('both axes logarithmic: a decade a step, the lines between at 2 to 9')], 'v-between v-end'), P.svg, Q.svg);
        let sum = 0, lo = 1e9, hi = 0;
        for (let g = 1; g <= env.at; g++) { const v = env.strips(g); sum += v; if (v < lo) lo = v; if (v > hi) hi = v; }
        return () => {
          const [st, ti, ch] = env.hist(env.g), all = env.j.held * 16;
          kv.put.g(N(env.g)); kv.put.held(N(env.j.held)); kv.put.tiles(N(ti)); kv.put.strips(N(st)); kv.put.share(V.pct(st, all)); kv.put.chg(N(ch)); kv.put.cells(N(st * 256));
          kv.put.mean(V.fx(sum / env.at, 1)); kv.put.low(N(lo)); kv.put.high(N(hi));
          up.forEach(f => f(env));
          for (const [i, p] of recent) { let d = ''; for (let k = 0; k <= 256; k++) d += (k ? 'L' : 'M') + Q.X(k).toFixed(1) + ',' + Q.Y(env.hist(env.g - 256 + k)[i]).toFixed(1); p.setAttribute('d', d); }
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

// ---- viseng.tile: one tile of plain cells, enlarged, with its strips ---------------------------------------------------------------
{
  const tileOf = env => {
    const X = Math.floor(env.word.x / 64) * 64, Y = Math.floor(env.word.y / 64) * 64, i = env.j.tiles.findIndex(t => t[0] === X && t[1] === Y);
    if (i < 0) throw new Error('the tile under the cursor is not held');
    return { X, Y, i, fx: X - env.fx, fy: Y - env.fy, tx: X / 64, ty: Y / 64, buf: new Uint8Array(4096) };
  };
  const tv = env => env.tv || (env.tv = new DataView(env.A.b.tiles.buffer));
  const needAt = (env, f, i) => tv(env).getUint16((f * env.N + i) * 5, true), chgAt = (env, f, i) => tv(env).getUint16((f * env.N + i) * 5 + 2, true);
  /* the tile's cells, `z` pixels a cell (with `icons`, Golly's own at z - 1), and at its left edge a mark a strip: stepped,
     and beside it the ones of those that changed. The frame in the accent is the word under the cursor. */
  const picture = (env, T, z, o = {}) => {
    const es = 64 * z + (o.icons ? 1 : 0), sh = 4 * z, lab = o.names ? 46 : 0, low = o.names ? 18 : 0;
    const R = o.icons ? V.iconCells(64, 64, z - 1) : V.raster(64, 64, z);
    R.c.style.left = '10px';
    const svg = sv('svg', { width: es + 10 + lab, height: es + low, viewBox: `0 0 ${es + 10 + lab} ${es + low}` });
    let dl = '';
    for (let i = 1; i < 16; i++) dl += `M10,${i * sh + .5}h${es}`;
    const ps = sv('path', { style: `fill:${C.tiles};fill-opacity:.45` }), pc = sv('path', { style: `fill:${C.tiles}` });
    svg.append(sv('path', { style: `fill:none;stroke:${C.tiles};stroke-opacity:.2`, d: dl }), ps, pc, sv('rect', { class: 'k-g-tick', x: 9.5, y: -.5, width: es + 1, height: es + 1 }),
      sv('rect', { x: 10 + (env.word.x - T.X) * z - .5, y: (env.word.y - T.Y) * z - 1.5, width: 32 * z + 1, height: z + 3, style: 'fill:none;stroke:var(--c-accent)' }));
    if (o.names) {
      for (let i = 0; i < 16; i++) svg.append(tx(es + 16, i * sh + sh / 2 + 3.5, 'y ' + (T.Y + 4 * i)));
      for (const x of [0, 16, 32, 48, 63]) svg.append(tx(10 + x * z + (x === 63 ? z : 0), es + 14, 'x ' + (T.X + x), x === 63 ? 'end' : 'start'));
    }
    return { e: V.stage(es + 10 + lab, es + low, [R.c, svg]), set() {
      env.sim.read(T.fx, T.fy, 64, 64, T.buf);
      if (o.icons) R.draw(T.buf, GRIDC); else R.cells(T.buf, 64, 0, 0, env.pal).flush();
      const need = env.need(T.i), chg = env.chg(T.i); let a = '', b = '';
      for (let i = 0; i < 16; i++) { if (need >> i & 1) a += `M0,${i * sh + 1}h4v${sh - 2}h-4z`; if (chg >> i & 1) b += `M5,${i * sh + 1}h3v${sh - 2}h-3z`; }
      ps.setAttribute('d', a); pc.setAttribute('d', b);
    } };
  };
  const legend = () => keys(key(`--sw:${C.tiles};opacity:.45;width:4px`, 'strip stepped'), key(`--sw:${C.tiles};width:3px`, 'changed'), key('--sw:var(--c-accent)', 'the cursor\'s word', 'is-ring'));
  const liveOf = T => { let n = 0; for (const c of T.buf) if (c) n++; return n; };
  V.def('viseng.tile', {
    packs: ['a', 'icons'], fps: 12, env: () => V.envA(), cost: env => V.costA(env, 'tiles'),
    steps: {
      1(body, env) {
        const T = tileOf(env), r = V.read(''), bars = sv('svg', { width: 95, height: 30, viewBox: '0 0 95 30' }), b = Array.from({ length: 16 }, (_, i) => sv('rect', { x: i * 6, y: 0, width: 5, height: 30 }));
        bars.append(...b); r.words.style.maxWidth = '104px';
        body.append(row([r, el('div', null, bars, { style: 'margin-left:auto;padding-bottom:4px' })], 'v-end'));
        return () => {
          const need = env.need(T.i), chg = env.chg(T.i);
          r.num.textContent = pop16(need); V.set(r.words, [`of 16 strips of tile ${T.tx}, ${T.ty} stepped`, el('br'), `${pop16(chg)} changed`]);
          b.forEach((e, i) => { e.style.cssText = chg >> i & 1 ? `fill:${C.tiles}` : need >> i & 1 ? `fill:${C.tiles};fill-opacity:.45` : 'fill:var(--k-chrome);fill-opacity:.3'; });
        };
      },
      2(body, env) {
        const T = tileOf(env), p = picture(env, T, 4), r = V.read('');
        r.words.style.whiteSpace = 'normal';
        body.append(row([p.e, el('div', 'v-col v-grow', [r, legend(), cap(`tile ${T.tx}, ${T.ty} · cells x ${T.X} to ${T.X + 63}, y ${T.Y} to ${T.Y + 63} · 4 pixels a cell`, 'k-dim')], { style: '--g:12px' })], null, { style: '--g:14px' }));
        return () => { p.set(); r.num.textContent = pop16(env.need(T.i)); V.set(r.words, ['of 16 strips', el('br'), `stepped · ${pop16(env.chg(T.i))} changed`]); };
      },
      3(body, env) {
        const T = tileOf(env), p = picture(env, T, 7, { names: true });
        const kv = V.kv([['tile', 'tile', `${T.tx}, ${T.ty}`], ['x', 'cells across', `${T.X}–${T.X + 63}`], ['y', 'cells down', `${T.Y}–${T.Y + 63}`], ['live', 'live cells'], ['need', 'strips stepped'], ['chg', 'strips changed'], ['list', 'steps next generation']]);
        const m = V.meter(200, 56, 3), mc = cap('');
        body.append(row([p.e, side([kv, el('div', null, [m.svg, mc], { style: 'display:grid;gap:4px' }), legend()], 204)], null, { style: '--g:16px' }));
        return () => {
          p.set(); const need = env.need(T.i);
          kv.put.live(N(liveOf(T))); kv.put.need(`${pop16(need)} of 16`); kv.put.chg(pop16(env.chg(T.i))); kv.put.list(env.flag(T.i) & 2 ? 'yes' : 'no: it sleeps');
          const v = []; for (let f = Math.max(0, env.f - m.n + 1); f <= env.f; f++) v.push(pop16(needAt(env, f, T.i)));
          m.set(v, 16); mc.textContent = `strips this tile stepped, a bar a generation, since ${N(env.at + Math.max(0, env.f - m.n + 1))}`;
        };
      },
      4(body, env) {
        const T = tileOf(env), p = picture(env, T, 16, { names: true, icons: true });
        const kv = V.kv(['The tile', ['tile', 'tile', `${T.tx}, ${T.ty}`], ['x', 'cells across', `${T.X}–${T.X + 63}`], ['y', 'cells down', `${T.Y}–${T.Y + 63}`], ['g', 'generation'], ['live', 'live cells'],
          'Its last generation', ['need', 'strips stepped'], ['cells', 'cells stepped'], ['chg', 'strips changed'], ['list', 'steps next generation'], 'Since generation ' + N(env.at), ['sum', 'strips stepped'], ['mean', 'a generation, mean'],
          'The engine', ['fetch', 'this visual\'s data take', V.time(env.j.cost.tiles)]]);
        const t = V.table(['strip', 'rows', 'stepped', 'changed', 'live cells'], 'v-num');
        const L = V.wide(body, [kv, block('Its sixteen strips', t)], [], [V.terms([TERMS.tile, TERMS.strip, TERMS.changed, ['Sleeps', 'A tile none of whose strips has to be stepped is left out of the generation: no strip of it, and no strip beside it, changed in the generation before.'], TERMS.generation]),
          readFrom('Every held tile reports the strips its last generation stepped and those that changed (', V.file('Universe::cell_tiles'), '); the cells are the viewport\'s own. States are drawn with the icons of ', V.file('Hutton32b.rule'), ', which has the same states.')]);
        const Q = V.plot({ w: L.mw - 1100, h: 330, l: 30, r: 10, t: 18, b: 30, x: { min: 0, max: 256, ticks: [0, 64, 128, 192, 256], fmt: v => N(env.at + v), label: 'generation' },
          y: { min: 0, max: 16, ticks: [0, 4, 8, 12, 16], label: 'strips of this tile, a generation' } });
        const ln = Q.path('k-c-line', { style: `--e:${C.tiles};stroke-width:1.25` }), lc = Q.path('k-c-line', { style: `--e:${C.glow};stroke-width:1` });
        L.M.append(row([p.e, el('div', 'v-col', [Q.svg, keys(key(`--sw:${C.tiles}`, 'strips stepped', 'is-line'), key(`--sw:${C.glow}`, 'strips changed', 'is-line')), legend()], { style: '--g:12px' })], null, { style: '--g:24px' }));
        return () => {
          p.set(); const need = env.need(T.i), chg = env.chg(T.i);
          let sum = 0, a = '', b = '';
          for (let f = 0; f <= env.f; f++) { const n = pop16(needAt(env, f, T.i)), c = pop16(chgAt(env, f, T.i)); sum += n; a += (f ? 'L' : 'M') + f1(Q.X(f)) + ',' + f1(Q.Y(n)); b += (f ? 'L' : 'M') + f1(Q.X(f)) + ',' + f1(Q.Y(c)); }
          ln.setAttribute('d', a); lc.setAttribute('d', b);
          kv.put.g(N(env.g)); kv.put.live(N(liveOf(T))); kv.put.need(`${pop16(need)} of 16`); kv.put.cells(N(pop16(need) * 256)); kv.put.chg(pop16(chg)); kv.put.list(env.flag(T.i) & 2 ? 'yes' : 'no: it sleeps');
          kv.put.sum(N(sum)); kv.put.mean(V.fx(sum / (env.f + 1), 1));
          t.fill(Array.from({ length: 16 }, (_, i) => { let n = 0; for (let k = i * 256; k < i * 256 + 256; k++) if (T.buf[k]) n++;
            return { on: !!(chg >> i & 1), cells: [i, `${T.Y + 4 * i}–${T.Y + 4 * i + 3}`, need >> i & 1 ? 'yes' : '', chg >> i & 1 ? 'yes' : '', n] }; }));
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
    const r = o.r || 1.3, G = [[C.tiles, 'stepped', .3], ['var(--k-chrome2)', 'asleep', .76]].map(([colour, name, at]) => {
      const rx = x0 + (x1 - x0) * at, fib = sv('path', { class: 'k-c-fib' }), pts = sv('path', { class: 'k-c-pt' }), n = sv('tspan', { style: 'font-size:10px;fill:var(--c-ink3)' });
      svg.append(sv('g', { style: `--e:${colour}` }, [fib, pts, sv('circle', { class: 'k-g-ring', cx: rx, cy: rootY, r: 9 }), sv('circle', { class: 'k-c-dot', cx: rx, cy: rootY, r: 2.4 })]),
        sv('text', { x: rx - 16, y: rootY + 4, 'text-anchor': 'end', style: `font:600 12px var(--c-font);fill:${name === 'stepped' ? colour : 'var(--c-ink2)'}` }, [name + ' ', n]));
      return { rx, fib, pts, n };
    });
    const nowP = sv('path', { class: 'k-c-now' }), nowC = sv('circle', { class: 'k-c-now', r: 4.5 }), cur = cursor(env);
    svg.append(nowP, nowC);
    return { svg, set() {
      const t = stats(env), d = [['', '', 0], ['', '', 0]];
      for (const [live, strips, stepped] of t) {
        const k = stepped ? 0 : 1, x = bx(live), y = by(strips);
        d[k][0] += fibre(G[k].rx, x, y); d[k][1] += `M${f1(x - r)},${f1(y)}a${r},${r} 0 1,0 ${2 * r},0a${r},${r} 0 1,0 ${-2 * r},0`; d[k][2]++;
      }
      G.forEach((g, k) => { g.fib.setAttribute('d', d[k][0]); g.pts.setAttribute('d', d[k][1]); g.n.textContent = d[k][2]; });
      const c = t[cur], x = bx(c[0]), y = by(c[1]);
      nowP.setAttribute('d', fibre(G[c[2] ? 0 : 1].rx, x, y)); nowC.setAttribute('cx', x); nowC.setAttribute('cy', y);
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
  const picture = (env, z) => {
    const w = env.FW * z, h = env.FH * z, R = V.raster(env.FW, env.FH, z), ov = V.canvas(w, h), colour = V.css('--c-eng-events');
    return { e: V.stage(w, h, [R.c, ov]), w, h, set() {
      R.cells(env.cells, env.FW, 0, 0, env.pal).flush();
      const c = ov.ctx; c.clearRect(0, 0, w, h); c.strokeStyle = colour; c.lineWidth = 1;
      env.events((x, y) => c.strokeRect(x * z - 1.5, y * z - 1.5, z + 3, z + 3));
    } };
  };
  /* the run so far: the cells evaluated a generation, and the cells of the grid the engine keeps */
  const chart = (env, w, h, full) => {
    const dx = V.decades(1, 1e5), dy = V.decades(1, 1e5);
    const P = V.plot({ w, h, l: 38, r: 10, t: 18, b: 30, x: { min: 1, max: 1e5, log: true, ticks: dx.major, minor: full ? dx.minor : null, fmt: V.ten(), label: 'generations run' },
      y: { min: 1, max: 1e5, log: true, ticks: dy.major, minor: full ? dy.minor : null, fmt: V.ten(), label: 'cells' } });
    const ev = g => Math.max(1, env.series(g));
    P.path('k-c-line', { style: `--e:${C.ev};stroke-width:1`, d: V.hull(P, 1, env.j.at, ev) });
    const tail = P.path('k-c-line', { style: `--e:${C.ev};stroke-width:1` }), grid = P.path('k-c-line', { style: '--e:var(--c-ink);stroke-width:1;stroke-opacity:.8' });
    const d1 = sv('circle', { class: 'k-c-now', r: 3.5 }), d2 = sv('circle', { class: 'k-c-now', r: 3.5 });
    P.marks.append(d1, d2);
    return { svg: P.svg, set() {
      tail.setAttribute('d', V.hull(P, env.j.at, env.g, ev));
      let d = '', last = 0;
      for (const [from, cells] of env.j.grid) { if (from > env.g) break; d += (d ? `H${f1(P.X(from))}V` : `M${f1(P.X(from))},`) + f1(P.Y(cells)); last = cells; }
      grid.setAttribute('d', d + `H${f1(P.X(env.g))}`);
      d1.setAttribute('cx', P.X(env.g)); d1.setAttribute('cy', P.Y(ev(env.g))); d2.setAttribute('cx', P.X(env.g)); d2.setAttribute('cy', P.Y(last));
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
        body.append(row([r], 'v-end'));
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
/* the frame's cells at the grid's scale, for a picture `tw` pixels a tile */
function gpuCells(env, tw) {
  const R = V.raster(env.FW, env.FH, 1), th = tw * .75;
  return { R, x: (env.ftx - REG.x) * tw, y: (env.fty - REG.y) * th, w: env.cols * tw, h: env.rows * th, put() { R.cells(env.c8, env.FW, 0, 0, env.pal).flush(); } };
}
const tileOfCell = (env, cx, cy, tw) => [((cx - env.C.origin[0]) / env.TW - REG.x) * tw, ((cy - env.C.origin[1]) / env.TH - REG.y) * tw * .75];

// ---- viseng.epoch: each tile of the GPU's grid by the dispatches of the epoch that stepped it -------------------------------------------
{
  const picture = (env, tw, o = {}) => {
    const th = tw * .75, w = REG.nx * tw, h = REG.ny * th, cv = V.canvas(w, h), svg = sv('svg', { width: w, height: h, viewBox: `0 0 ${w} ${h}` });
    const [r, g, b] = V.rgb(V.css('--c-eng-gpu')), cells = gpuCells(env, tw), rect = sv('rect', { class: 'k-lead is-dash' });
    svg.append(rect);
    return { e: V.stage(w, h, [cv, svg]), w, h, set() {
      const c = cv.ctx, ntx = env.C.ntx; cells.put();
      c.clearRect(0, 0, w, h);
      for (let ty = 0; ty < REG.ny; ty++) for (let tx_ = 0; tx_ < REG.nx; tx_++) {
        const i = (REG.y + ty) * ntx + REG.x + tx_, n = env.count[i];
        if (n) { c.fillStyle = `rgba(${r},${g},${b},${(.1 + .5 * n / 32).toFixed(3)})`; c.fillRect(tx_ * tw, ty * th, tw, th); }
      }
      c.globalCompositeOperation = 'lighter'; c.imageSmoothingEnabled = true; c.imageSmoothingQuality = 'high';
      c.drawImage(cells.R.c, cells.x, cells.y, cells.w, cells.h);
      c.globalCompositeOperation = 'source-over';
      c.fillStyle = 'rgba(108,141,224,.16)';
      for (let x = 0; x <= REG.nx; x++) c.fillRect(Math.min(w - 1, Math.round(x * tw)), 0, 1, h);
      for (let y = 0; y <= REG.ny; y++) c.fillRect(0, Math.min(h - 1, Math.round(y * th)), w, 1);
      c.strokeStyle = `rgb(${r},${g},${b})`; c.lineWidth = 1;
      for (const i of env.D.stepped) { const x = i % ntx - REG.x, y = Math.floor(i / ntx) - REG.y; c.strokeRect(Math.round(x * tw) + 1.5, Math.round(y * th) + 1.5, Math.round(tw) - 2, Math.round(th) - 2); }
      if (o.counts) {
        c.font = `600 10px ${V.css('--c-font')}`; c.textAlign = 'center'; c.fillStyle = V.css('--c-ink');
        for (let ty = 0; ty < REG.ny; ty++) for (let tx_ = 0; tx_ < REG.nx; tx_++) { const n = env.count[(REG.y + ty) * ntx + REG.x + tx_]; if (n) c.fillText(n, tx_ * tw + tw / 2, ty * th + th / 2 + 3.5); }
      }
      const R = env.D.rect;
      rect.setAttribute('x', (R[0] - REG.x) * tw + .5); rect.setAttribute('y', (R[1] - REG.y) * th + .5); rect.setAttribute('width', (R[2] - R[0]) * tw - 1); rect.setAttribute('height', (R[3] - R[1]) * th - 1);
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
  const picture = (env, tw, o = {}) => {
    const th = tw * .75, w = REG.nx * tw, h = REG.ny * th, cv = V.canvas(w, h), svg = sv('svg', { width: w, height: h + (o.names ? 20 : 0), viewBox: `0 0 ${w} ${h + (o.names ? 20 : 0)}` });
    const cells = gpuCells(env, tw), old = sv('path', { style: 'fill:none;stroke:var(--k-chrome2);stroke-opacity:.55;stroke-width:1' }), now = sv('rect', { class: 'k-lead' });
    const B = env.C.live_box, [bx0, by0] = tileOfCell(env, B[0], B[1], tw), [bx1, by1] = tileOfCell(env, B[2], B[3], tw);
    svg.append(old, sv('rect', { x: f1(bx0), y: f1(by0), width: f1(bx1 - bx0), height: f1(by1 - by0), style: 'fill:none;stroke:var(--c-accent);stroke-dasharray:2 3' }), now);
    if (o.names) {
      let d = '';
      for (let x = 0; x <= REG.nx; x += 3) { d += `M${Math.round(x * tw) + .5},${h}v4`; svg.append(tx(x * tw, h + 16, N(env.C.origin[0] + (REG.x + x) * 64), x === 0 ? 'start' : x >= REG.nx ? 'end' : 'middle')); }
      svg.append(sv('path', { class: 'k-g-tick', d }));
    }
    const rectOf = d => { const R = env.C.dispatches[d].rect; return [(R[0] - REG.x) * tw + .5, (R[1] - REG.y) * th + .5, (R[2] - R[0]) * tw - 1, (R[3] - R[1]) * th - 1]; };
    return { e: V.stage(w, h + (o.names ? 20 : 0), [cv, svg]), w, h, set() {
      const c = cv.ctx; cells.put(); c.clearRect(0, 0, w, h);
      if (o.grid) { c.fillStyle = 'rgba(108,141,224,.12)'; for (let x = 0; x <= REG.nx; x++) c.fillRect(Math.min(w - 1, Math.round(x * tw)), 0, 1, h); for (let y = 0; y <= REG.ny; y++) c.fillRect(0, Math.min(h - 1, Math.round(y * th)), w, 1); }
      c.imageSmoothingEnabled = true; c.imageSmoothingQuality = 'high'; c.drawImage(cells.R.c, cells.x, cells.y, cells.w, cells.h);
      let d = ''; const seen = new Set();
      for (let k = 0; k < env.d; k++) { const q = rectOf(k), id = q.join(); if (!seen.has(id)) { seen.add(id); d += `M${q[0]},${q[1]}h${q[2]}v${q[3]}h${-q[2]}z`; } }
      old.setAttribute('d', d);
      const q = rectOf(env.d); now.setAttribute('x', q[0]); now.setAttribute('y', q[1]); now.setAttribute('width', q[2]); now.setAttribute('height', q[3]);
    } };
  };
  /* across and along time: the columns of cells each dispatch covers, and the lines a change can travel along, a cell a generation */
  const xt = (env, w, h) => {
    const Cj = env.C, x0 = Cj.origin[0] + REG.x * 64, x1 = x0 + REG.nx * 64, B = Cj.live_box;
    const P = V.plot({ w, h, l: 44, r: 10, t: 18, b: 30, x: { min: x0, max: x1, ticks: [-512, -256, 0, 256, 512, 768, 1024], fmt: v => N(v), label: 'cells across' },
      y: { min: 0, max: 512, ticks: [0, 64, 128, 192, 256, 320, 384, 448, 512], fmt: v => N(Cj.at + v), label: 'generation' } });
    const done = P.path(null, { style: `fill:${C.gpu};fill-opacity:.22` }), now = P.path(null, { style: `fill:${C.gpu};fill-opacity:.6` });
    P.path('k-c-line', { style: 'stroke:var(--c-ink);stroke-width:1', d: P.line([[B[0], 0], [B[0] - 512, 512]]) + P.line([[B[2], 0], [B[2] + 512, 512]]) });
    P.path(null, { style: 'fill:none;stroke:var(--c-accent);stroke-dasharray:2 3', d: P.line([[B[0], 0], [B[0], 512]]) + P.line([[B[2], 0], [B[2], 512]]) });
    const band = d => { const R = Cj.dispatches[d].rect, a = P.X(Cj.origin[0] + R[0] * 64), b = P.X(Cj.origin[0] + R[2] * 64), y0 = P.Y(16 * d), y1 = P.Y(16 * d + 16); return `M${f1(a)},${f1(y0)}H${f1(b)}V${f1(y1)}H${f1(a)}z`; };
    return { svg: P.svg, set() { let d = ''; for (let k = 0; k < env.d; k++) d += band(k); done.setAttribute('d', d); now.setAttribute('d', band(env.d)); } };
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
  /* the window: the tile with the cells around it that its sixteen generations can depend on, and beside it a mark a lane */
  const picture = (env, z, mw) => {
    const w = env.WW * z, h = env.WH * z, R = V.raster(env.WW, env.WH, z), ov = V.canvas(w, h), map = V.canvas(env.nw * mw, h), svg = sv('svg', { width: w, height: h, viewBox: `0 0 ${w} ${h}` });
    const [r, g, b] = V.rgb(V.css('--c-eng-gpu'));
    let d = '';
    for (let q = 1; q < env.nw; q++) d += `M${q * 32 * z + .5},0v${h}`;
    svg.append(sv('path', { style: 'fill:none;stroke:var(--k-chrome);stroke-opacity:.5', d }), sv('rect', { x: env.HX * z + .5, y: env.HY * z + .5, width: env.TW * z - 1, height: env.TH * z - 1, style: 'fill:none;stroke:var(--c-accent)' }));
    return { e: row([V.stage(w, h, [R.c, ov, svg]), map], null, { style: '--g:12px' }), w: w + 12 + env.nw * mw, h, set() {
      R.cells(env.cells, env.WW, 0, 0, env.pal).flush();
      const c = ov.ctx, m = map.ctx, nw = env.nw; c.clearRect(0, 0, w, h); m.clearRect(0, 0, map.width, h);
      for (let rr = 0; rr < env.WH; rr++) for (let q = 0; q < nw; q++) {
        const s = env.gi ? env.lane[rr * nw + q] : 3;
        if (s === 0) { c.fillStyle = 'rgba(2,8,14,.72)'; c.fillRect(q * 32 * z, rr * z, 32 * z, z); }
        else if (s === 2) { c.fillStyle = `rgba(${r},${g},${b},.14)`; c.fillRect(q * 32 * z, rr * z, 32 * z, z); }
        m.fillStyle = s === 2 ? `rgb(${r},${g},${b})` : s === 1 ? 'rgba(108,141,224,.3)' : 'rgba(108,141,224,.08)';
        m.fillRect(q * mw, rr * z, mw - 1, Math.max(1, z - 1));
      }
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
const swatch = (env, i) => el('i', null, null, { style: `display:inline-block;width:8px;height:8px;margin-right:6px;background:var(${engOf(env, i).c})` });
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
  /* the band of holders along the last `span` seconds, and under it a series of the session */
  const picture = (env, w, h, o = {}) => {
    const span = o.span || 60, S = env.j.session, stride = o.series === 'stride', top = o.band === false ? 18 : 40;
    const P = V.plot({ w, h, l: 44, r: 10, t: top, b: 30,
      x: { min: -span, max: 0, ticks: seconds(-span, 0, o.fine ? 5 : 15), fmt: v => v ? `−${-v} s` : 'now', label: 'seconds ago' },
      y: stride ? { min: 0, max: 576, ticks: [0, 64, 128, 192, 256, 320, 384, 448, 512, 576], label: 'generations a stride' }
        : { min: 0, max: 160000, ticks: o.fine ? [0, 20000, 40000, 60000, 80000, 100000, 120000, 140000, 160000] : [0, 40000, 80000, 120000, 160000], fmt: v => v ? (v / 1000) + 'k' : '0', label: 'generations a second' } });
    const col = stride ? SES.SG : SES.RATE, line = P.path('k-c-line', { style: 'stroke-width:1.1' }), dot = sv('circle', { class: 'k-c-now', r: 3.5, cx: P.X(0) });
    const bands = env.j.engines.map(e => sv('path', { style: `fill:var(${V.ENG[e].c})` })), marks = sv('g'), by = 8;
    if (o.band !== false) { P.marks.append(...bands); P.axes.append(tx(P.l - 7, by + 8, 'holds', 'end')); }
    P.marks.append(marks, dot);
    return { svg: P.svg, set() {
      const t = env.t, i1 = sesIndex(env), i0 = Math.max(0, Math.ceil((t - span) / S.every - 1e-6)), R = S.rows, seg = bands.map(() => '');
      let d = '';
      for (let i = i0; i <= i1; i++) d += (d ? 'L' : 'M') + f1(P.X(R[i][0] - t)) + ',' + f1(P.Y(R[i][col]));
      line.setAttribute('d', d); dot.setAttribute('cy', P.Y(R[i1][col]));
      for (let i = i0; i <= i1;) {
        let k = i; while (k < i1 && R[k + 1][SES.HOLD] === R[i][SES.HOLD]) k++;
        const xa = P.X(R[i][0] - t), xb = k < i1 ? P.X(R[k + 1][0] - t) : P.X(0);
        seg[R[i][SES.HOLD]] += `M${f1(xa)},${by}H${f1(Math.max(xb, xa + 1))}v8H${f1(xa)}z`; i = k + 1;
      }
      bands.forEach((b, k) => b.setAttribute('d', seg[k]));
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
  const who = (env, e) => { const r = sesRow(env); V.set(e, [swatch(env, r[SES.HOLD]), `${engOf(env, r[SES.HOLD]).name} holds the state`]); };
  V.def('viseng.holder', {
    packs: ['w'], fps: 10, env: () => V.envW(90, 45, 20), gen: sesGen, cost: sesCost,
    steps: {
      1(body, env) {
        const r = V.read(''), w = el('span');
        r.words.style.maxWidth = 'none';
        body.append(row([r], 'v-end'));
        return () => { r.num.textContent = N(sesRow(env)[SES.RATE]); who(env, w); V.set(r.words, ['generations a second', el('br'), w]); };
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
  /* the session along time: a tick a race, the hot one where the state changed hands */
  const line = (env, w) => {
    const h = 44, x0 = 4, x1 = w - 4, X = t => x0 + (x1 - x0) * t / env.j.session.seconds, svg = sv('svg', { width: w, height: h, viewBox: `0 0 ${w} ${h}` });
    let d = `M${x0},22.5H${x1}`, hot = '';
    for (let s = 0; s <= 90; s += 10) { d += `M${Math.round(X(s)) + .5},22v5`; svg.append(tx(X(s), 40, s + ' s', s === 0 ? 'start' : s === 90 ? 'end' : 'middle')); }
    const done = sv('path', { class: 'k-c-stem', style: 'stroke-opacity:1' }), hotP = sv('path', { class: 'k-c-now', style: 'stroke-width:1.5' }), now = sv('path', { class: 'k-lead' });
    svg.append(sv('path', { class: 'k-g-tick', d }), done, hotP, now);
    return { svg, set() {
      let a = ''; hot = '';
      for (const r of racesOf(env)) { if (r.t > env.t) break; const x = Math.round(X(r.t)) + .5; if (r.changed) hot += `M${x},4v18`; else a += `M${x},10v12`; }
      done.setAttribute('d', a); hotP.setAttribute('d', hot); now.setAttribute('d', `M${f1(X(env.t))},2v24`);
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
        body.append(row([r], 'v-end'));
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
  const fullOf = (env, k) => {                            // the raster the run kept at 2^k, a pixel a cell
    env.full = env.full || {};
    if (!env.full[k]) {
      const [, , FW, FH] = env.j.frame, R = V.raster(FW, FH, 1);
      R.cells(env.W.b['s' + k], FW, 0, 0, env.pal || (env.pal = V.pal32(V.packs.a.j.palette))).flush(); env.full[k] = R.c;
    }
    return env.full[k];
  };
  const reached = env => env.j.film.filter(f => f.seconds <= env.t);
  const holderIx = (env, f) => env.j.engines.indexOf(f.holder);
  /* the strip: a small raster a power of two, each drawn when the run passes it */
  const strip = (env, tw, per, words, lines = 1) => {
    const [, , FW, FH] = env.j.frame, th = Math.round(tw * FH / FW), items = env.j.film.map(f => {
      const c = V.canvas(tw, th), capt = el('div', 'k-cap v-num', null, { style: `min-height:${Math.max(14, 12 * lines)}px` }), e = el('div', null, [c, capt], { style: `width:${tw}px;display:grid;gap:4px` });
      c.style.outline = '1px solid ' + GRIDC; c.style.background = '#000';
      return { f, c, capt, e, on: null };
    });
    return { e: el('div', null, items.map(i => i.e), { style: `display:grid;grid-template-columns:repeat(${per},${tw}px);gap:${tw > 200 ? '22px 16px' : tw > 100 ? '12px 10px' : '8px'}` }), set() {
      for (const it of items) {
        const on = it.f.seconds <= env.t;
        if (on === it.on) continue;
        it.on = on; const x = it.c.ctx; x.clearRect(0, 0, tw, th);
        if (on) { x.imageSmoothingEnabled = true; x.imageSmoothingQuality = 'high'; x.drawImage(fullOf(env, it.f.k), 0, 0, tw, th); }
        V.set(it.capt, on ? words(it.f) : el('span', 'k-dim', V.pow(2, it.f.k)));
        it.c.style.opacity = on ? 1 : .5;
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
        const r = V.read(''), [, , FW, FH] = env.j.frame, c = V.canvas(56, Math.round(56 * FH / FW)); let last = -1;
        c.style.outline = '1px solid ' + GRIDC;
        body.append(row([r, el('div', null, c, { style: 'margin-left:auto;padding-bottom:2px' })], 'v-end'));
        V.set(r.num, V.pow(2, 20)); r.hold();
        return () => {
          const R = reached(env), f = R[R.length - 1];
          V.set(r.num, f ? V.pow(2, f.k) : '–'); V.set(r.words, f ? ['generations, reached', el('br'), `in ${V.time(f.seconds * 1e6)}`] : ['the run has not passed ', V.pow(2, 10), ' yet']);
          if ((f ? f.k : 0) !== last) { last = f ? f.k : 0; c.ctx.clearRect(0, 0, c.width, c.height); if (f) { c.ctx.imageSmoothingQuality = 'high'; c.ctx.drawImage(fullOf(env, f.k), 0, 0, c.width, c.height); } }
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
    const S = WHO.map(([, , c], wi) => ({ line: P.path('k-c-line', { style: `stroke:${c};stroke-width:${wi === 3 ? 1.6 : 1.1}` + (wi === 3 ? ';stroke-dasharray:5 3' : '') }), dots: P.path(null, { style: `fill:${c}` }) }));
    const rise = sv('circle', { r: 4, style: 'fill:none;stroke:var(--c-hot);stroke-width:1.5' });
    P.marks.append(rise);
    return { svg: P.svg, set() {
      const { done, cur } = state(env), d = WHO.map(() => ['', '']);
      for (const p of done) { const x = P.X(p.L.generations), y = P.Y(val(p)); d[p.wi][0] += (d[p.wi][0] ? 'L' : 'M') + f1(x) + ',' + f1(y); d[p.wi][1] += `M${f1(x - 2.6)},${f1(y)}a2.6,2.6 0 1,0 5.2,0a2.6,2.6 0 1,0 -5.2,0`; }
      S.forEach((s, wi) => { s.line.setAttribute('d', d[wi][0]); s.dots.setAttribute('d', d[wi][1]); });
      if (cur && !speed) { rise.style.display = ''; rise.setAttribute('cx', P.X(cur.L.generations)); rise.setAttribute('cy', P.Y(Math.max(1e-3, env.t - cur.t0))); } else rise.style.display = 'none';
    } };
  };
  const legend = (more) => keys(...WHO.map(([, name, c], wi) => key(`--sw:${c}`, name, 'is-line')), more ? key('--sw:var(--c-hot)', 'being timed now', 'is-ring') : null);
  const bar = (w) => { const i = el('i', null, null, { style: 'display:block;height:100%;background:var(--c-glow)' }), e = el('div', null, i, { style: `width:${w}px;height:4px;flex:none;background:color-mix(in srgb,var(--k-chrome) 30%,transparent)` }); e.put = f => { i.style.width = (100 * Math.min(1, f)).toFixed(1) + '%'; }; return e; };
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
})();
