/* GHL: the recursion's memo, as visuals. Copied to ui/mock/vis by ui/tools/mock_vis.py: edit ui/tools/vis/memo.js.
   Built on the paper's panels of the quadtree and its floor (research/tools/ghl_diagram.py: every node with live
   cells, each window the step computed drawn as the tile it gave) and of the memo's learning. A frame is one step of
   the recursion: 8 generations of `squares.rle`, from generation 20,480. */
'use strict';
(() => {
const V = window.V, { el, sv, n: N, row, col, cap, tag } = V;
const REC = 'var(--c-eng-recursion)', GRID = '#1B3550';
const TERMS = {
  node: ['Node', 'A square of the universe, 2ˡ cells a side at level l, held as the IDs of its four quarters. Two squares with the same cells are one node.'],
  id: ['ID', 'The number a node was given when it was first seen. Equal IDs mean equal cells, wherever and whenever they occur.'],
  memo: ['Memo', 'For a node, the node its middle becomes some generations later, kept once it has been computed. A step that finds it there computes nothing.'],
  floor: ['Floor', 'The level at which the recursion stops and steps cells with the rule\'s network: here a window of 16 × 16 cells, four generations, which gives its middle 8 × 8.'],
  window: ['Window', 'A square the step asks the result of. It is found in the memo, or made from the results of smaller windows, or, at the floor, computed.'],
  step: ['Step', 'One call of the recursion on the root: here 8 generations for every cell.'],
  wave: ['Wave', 'All windows of one level asked for at one moment of the step. The floor is reached twice: the first four generations, then the last four.'],
  slot: ['Slot', 'A place in a level\'s hash table. A node\'s home slot follows from its four IDs; if it is taken, the node lies in the next free slot.'],
};
const gen = env => `generation ${N(env.g)} · a step of 8`;
const cost = k => env => `fetched every step · ${V.time(env.B.cost[k])}`;
const hsl = (h, s, l) => { const f = n => { const k = (n + h * 12) % 12, a = s * Math.min(l, 1 - l); return Math.round(255 * (l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1)))); }; return V.abgr(f(0), f(8), f(4)); };
const dim = (pal, f) => { const p = pal.map(c => V.abgr((c & 255) * f, (c >> 8 & 255) * f, (c >> 16 & 255) * f)); p[0] = 0xFF000000; return p; };
/* light (vis.js): a drawing over a canvas, for the sparks a canvas cannot hold; and a spark put at [x, y], or hidden */
const layer = (w, h, kids) => sv('svg', { width: w, height: h, viewBox: `0 0 ${w} ${h}` }, kids);
const place = (k, p) => { if (!p) { k.setAttribute('visibility', 'hidden'); return; } k.removeAttribute('visibility'); k.setAttribute('cx', p[0].toFixed(1)); k.setAttribute('cy', p[1].toFixed(1)); };
/* the bar of a first step, the share it reads. Its end, where the share stands now, is a spark a pixel wide and as tall
   as the bar, with no light spread around it: the last pixel of the kit's mark of the end, which the bar draws after
   what it holds */
const prog = cls => {
  const f = el('i', null, sv('svg', { width: 1, height: 6, viewBox: '0 0 1 6', style: 'position:absolute;right:0;top:0;z-index:1' }, sv('rect', { class: 'v-spark', width: 1, height: 6, 'data-lit': 'spark', 'data-halo': 'none' })));
  const p = el('div', 'k-prog' + (cls ? ' ' + cls : ''), el('i', null, f), { style: 'width:96px;margin:0 0 8px auto' });
  p.set = v => f.style.setProperty('--v', v.toFixed(1) + '%');
  return p;
};

// ---- vismemo.tree: the universe as the quadtree holds it ------------------------------------------------------------------------
{
  const setup = async () => {
    const env = await V.envB(), I = V.packs.bids, n4 = I.j.n4, n5 = I.j.n5, n6 = I.j.n6, s4 = [0], s56 = [0];
    for (let f = 0; f < n4.length; f++) { s4.push(s4[f] + n4[f]); s56.push(s56[f] + n5[f] + n6[f]); }
    const dv = new DataView(I.b.ids56.buffer), TX = env.FW >> 4, TY = env.FH >> 4;
    env.TX = TX; env.TY = TY; env.ids = new Int32Array(TX * TY); env.was = new Int32Array(TX * TY).fill(-1); env.moved = new Uint8Array(TX * TY);
    const next = env.next;
    env.next = () => {
      next();
      const a = new Uint32Array(I.b.ids4.buffer, I.b.ids4.byteOffset + 4 * s4[env.f], n4[env.f]), c = env.c8, W = env.FW; let k = 0;
      const cnt = env.cnt = new Map();
      if (env.f === 0) env.was.fill(-1);
      for (let ty = 0; ty < TY; ty++) for (let tx = 0; tx < TX; tx++) {
        let any = 0;
        for (let y = 0; y < 16 && !any; y++) { const o = (ty * 16 + y) * W + tx * 16; for (let x = 0; x < 16; x++) if (c[o + x]) { any = 1; break; } }
        const i = ty * TX + tx, id = any ? a[k++] : 0;
        env.moved[i] = env.was[i] >= 0 && env.was[i] !== id ? 1 : 0; env.was[i] = id; env.ids[i] = id;
        if (id) cnt.set(id, (cnt.get(id) || 0) + 1);
      }
      if (k !== a.length) throw new Error('the non-empty tiles are not the lattice\'s');
      env.placed = k; env.distinct = cnt.size; env.changed = env.moved.reduce((s, v) => s + v, 0);
      // the nodes of 32 and of 64 cells: [x, y, id] in the frame
      const big = [[], []]; let o = s56[env.f] * 8;
      for (let l = 0; l < 2; l++) for (let i = 0; i < (l ? n6 : n5)[env.f]; i++, o += 8) big[l].push([dv.getInt16(o, true), dv.getInt16(o + 2, true), dv.getUint32(o + 4, true)]);
      env.big = big;
    };
    return env;
  };
  const colour = (id, k) => !id ? 0xFF000000 : k < 2 ? V.abgr(40, 54, 86) : hsl((id * 0.61803398875) % 1, .5, .36 + .07 * Math.min(3, Math.log2(k)));
  /* the tiles of 16 x 16 cells as squares of `q` pixels, a colour an ID that occurs more than once; a tile whose ID
     changed in the step is framed in white. Nothing here is lit on a display in HDR: the IDs are a map, and a frame of
     every ID that changed lit at the peak was a field of white boxes */
  const tiles = (env, q) => {
    const cv = V.canvas(env.TX * q, env.TY * q);
    return { cv, set() {
      const c = cv.ctx; c.clearRect(0, 0, cv.width, cv.height);
      for (let i = 0; i < env.ids.length; i++) {
        const id = env.ids[i]; if (!id) continue;
        const x = (i % env.TX) * q, y = ((i / env.TX) | 0) * q, v = colour(id, env.cnt.get(id));
        c.fillStyle = `rgb(${v & 255},${v >> 8 & 255},${v >> 16 & 255})`; c.fillRect(x, y, q - 1, q - 1);
        if (env.moved[i]) { c.fillStyle = '#fff'; c.fillRect(x, y, q - 1, 1); c.fillRect(x, y + q - 2, q - 1, 1); c.fillRect(x, y, 1, q - 1); c.fillRect(x + q - 2, y, 1, q - 1); }
      }
    } };
  };
  const KEYS = [['#28365A', 'an ID that occurs once in view'], ['linear-gradient(90deg,#3A8F7A,#7A5FC0,#B0884A)', 'an ID that 2 or more tiles share: a colour an ID'], ['#fff', 'the tile\'s ID changed in this step', 'ring']];
  V.def('vismemo.tree', {
    packs: ['a', 'b', 'bids'], fps: 3, env: setup, gen, cost: cost('ids'),
    steps: {
      1(body, env) {
        const r = V.read(''), p = el('div', 'k-prog', el('i', null, el('i')), { style: 'width:96px;margin:0 0 8px auto' });
        body.append(row([r, p], 'v-end'));
        return () => { V.txt(r.num, N(env.distinct)); V.set(r.words, ['distinct tiles of 16 × 16 cells', el('br'), `among ${N(env.placed)} that are not empty`]); p.firstChild.firstChild.style.setProperty('--v', (100 * env.distinct / env.placed).toFixed(1) + '%'); };
      },
      2(body, env) {
        const t = tiles(env, 7), n = cap('');
        body.append(col([n, t.cv, V.keys(KEYS.slice(0, 2).map(k => [k[0].startsWith('linear') ? '#7A5FC0' : k[0], k[1]]))], null, { style: '--g:8px' }));
        return () => { t.set(); V.txt(n, `level 4: tiles of 16 × 16 cells · ${N(env.distinct)} distinct among ${N(env.placed)} not empty`); };
      },
      3(body, env) {
        const t = tiles(env, 13), n = cap(''), m = cap('');
        body.append(col([row([n, m], 'v-between'), t.cv, V.keys([['#28365A', KEYS[0][1]], ['#7A5FC0', KEYS[1][1]], ['#fff', KEYS[2][1], 'ring']])], null, { style: '--g:8px' }));
        return () => { t.set(); V.txt(n, `level 4: a square a tile of 16 × 16 cells, ${env.TX} × ${env.TY} in view · ${N(env.distinct)} distinct among ${N(env.placed)} not empty`); V.txt(m, `${env.changed} IDs changed in this step`); };
      },
      4(body, env) {
        // the cells, dimmed a little and tinted by their tile's ID; nothing glows, those that changed included
        const P = 2, r = V.raster(env.FW, env.FH, P, null, { changed: false }), pal = dim(env.pal, .8), svg = sv('svg', { width: env.FW * P, height: env.FH * P }), st = V.stage(env.FW * P, env.FH * P, [r.c, svg]);
        const tint = V.canvas(env.FW * P, env.FH * P); tint.style.cssText += ';position:absolute;left:0;top:0;mix-blend-mode:screen;opacity:.55'; st.insertBefore(tint, svg);
        const p5 = sv('path', { class: 'k-g-fine' }), p6 = sv('path', { class: 'k-g-tick' }), pm = sv('path', { style: 'fill:none;stroke:#fff;stroke-width:1' }); svg.append(p5, p6, pm);
        const kv = V.kv(['After this step', ['g', 'generation'], ['root', 'the root', 'level 10: 1,024 cells a side'], ['placed', 'tiles of 16 × 16 not empty'], ['distinct', 'distinct among them'], ['share', 'share that is distinct'], ['most', 'the ID most tiles share'], ['moved', 'IDs changed in this step']]);
        const t = V.table(['level', 'side', 'not empty', 'distinct', 'nodes kept'], 'v-num');
        const mini = [5, 6].map(l => { const q = l === 5 ? 8 : 16, c = V.canvas(env.FW / (1 << l) * q + q, env.FH / (1 << l) * q + q); return [c, q, 1 << l]; });
        V.wide(body, [kv, el('div', null, [V.h('Every level in view'), t], { style: 'display:grid;gap:8px' })],
          [st, row([V.keys([['#7A5FC0', 'a tile of 16 × 16 cells tinted by its ID, where 2 or more share it'], ['#fff', 'its ID changed in this step', 'ring']]), cap('lines: the nodes of 32 and, heavier, of 64 cells · two pixels a cell')], 'v-between')],
          [V.terms([TERMS.node, TERMS.id, ['Distinct', 'Tiles with different cells. The fewer of them among the tiles in view, the more of the universe the memo has seen before.'], TERMS.step]),
           el('div', null, [V.h('The nodes of 32 cells, by ID'), mini[0][0], V.h('The nodes of 64 cells'), mini[1][0]], { style: 'display:grid;gap:8px' })]);
        return () => {
          r.cells(env.c8, env.FW, 0, 0, pal).flush();
          const c = tint.ctx; c.clearRect(0, 0, tint.width, tint.height); let dm = '';
          let top = 0, topId = 0;
          for (let i = 0; i < env.ids.length; i++) {
            const id = env.ids[i], k = env.cnt.get(id) || 0, x = (i % env.TX) * 16 * P, y = ((i / env.TX) | 0) * 16 * P;
            if (k > 1) { const v = colour(id, k); c.fillStyle = `rgb(${v & 255},${v >> 8 & 255},${v >> 16 & 255})`; c.fillRect(x, y, 16 * P, 16 * P); }
            if (k > top) { top = k; topId = id; }
            if (env.moved[i]) dm += `M${x + .5},${y + .5}h${16 * P - 1}v${16 * P - 1}h${1 - 16 * P}z`;
          }
          pm.setAttribute('d', dm);
          const boxes = (list, s) => list.map(([x, y]) => `M${x * P + .5},${y * P + .5}h${s * P}v${s * P}h${-s * P}z`).join('');
          p5.setAttribute('d', boxes(env.big[0], 32)); p6.setAttribute('d', boxes(env.big[1], 64));
          mini.forEach(([cv, q, side], l) => {
            const x = cv.ctx, cnt = new Map(); x.clearRect(0, 0, cv.width, cv.height);
            for (const b of env.big[l]) cnt.set(b[2], (cnt.get(b[2]) || 0) + 1);
            for (const [bx, by, id] of env.big[l]) { const v = colour(id, cnt.get(id)); x.fillStyle = `rgb(${v & 255},${v >> 8 & 255},${v >> 16 & 255})`; x.fillRect(Math.round(bx / side * q), Math.round(by / side * q), q - 1, q - 1); }
          });
          kv.put.g(N(env.g)); kv.put.placed(N(env.placed)); kv.put.distinct(N(env.distinct)); kv.put.share(V.pct(env.distinct, env.placed)); kv.put.most(`${N(topId)}: ${top} tiles`); kv.put.moved(env.changed);
          t.fill([[3, '8', N(env.row.base.placed), N(env.row.base.distinct), N(env.row.base.tiles)]].concat(env.row.tables.filter(x => x.placed).map(x => [x.level, N(x.side), N(x.placed), N(x.distinct), N(x.nodes)])));
        };
      },
    },
  });
}

// ---- vismemo.computed: what the last step had to compute, and what it found ----------------------------------------------------------
{
  /* a cell of the picture is 4 x 4 cells of the universe. 0 empty, 1 computed at the floor, 2.. found in the memo at level 4.. */
  const setup = async () => {
    const env = await V.envB(), QW = env.FW >> 2, QH = env.FH >> 2, cls = env.cls = new Uint8Array(QW * QH), next = env.next;
    env.QW = QW; env.QH = QH; env.shares = [];
    env.next = () => {
      next(); cls.fill(0);
      const hits = [], brutes = [];
      env.requests((l, o, w, cx, cy) => { if (o === 0) hits.push([l, cx, cy]); else if (o === 2) brutes.push([cx, cy]); });
      hits.sort((a, b) => b[0] - a[0]);
      const paint = (cx, cy, half, v) => { const x0 = Math.max(0, (cx - half) >> 2), y0 = Math.max(0, (cy - half) >> 2), x1 = Math.min(QW, (cx + half) >> 2), y1 = Math.min(QH, (cy + half) >> 2); for (let y = y0; y < y1; y++) cls.fill(v, y * QW + x0, y * QW + x1); };
      for (const [l, cx, cy] of hits) paint(cx, cy, 1 << (l - 2), Math.min(8, l - 2));
      for (const [cx, cy] of brutes) paint(cx, cy, 4, 1);
      env.first = brutes[0] || null;                          // the first window the step computed: where its spark is
      // a quad with no live cell before or after the step is empty, whatever was asked there
      const a = env.c0, b = env.c8, W = env.FW; let ne = 0, nc = 0, nf = 0;
      for (let qy = 0; qy < QH; qy++) for (let qx = 0; qx < QW; qx++) {
        let any = 0;
        for (let y = 0; y < 4 && !any; y++) { const o = (qy * 4 + y) * W + qx * 4; if (a[o] | a[o + 1] | a[o + 2] | a[o + 3] | b[o] | b[o + 1] | b[o + 2] | b[o + 3]) any = 1; }
        const i = qy * QW + qx;
        if (!any) { cls[i] = 0; ne++; } else if (cls[i] === 1) nc++; else nf++;
      }
      env.share = { empty: ne, computed: nc, found: nf, brutes: brutes.length, hits: hits.length };
      if (env.f === 0) env.shares.length = 0;
      env.shares[env.f] = nc + nf ? nc / (nc + nf) : 0;       // of the live area, every step since the run began again
    };
    return env;
  };
  const tone = v => v === 1 ? V.tok32('--c-hot') : V.abgr(...[[0, 0, 0], [0, 0, 0], [52, 60, 96], [66, 80, 128], [84, 104, 160], [104, 132, 192], [126, 160, 216], [150, 186, 233], [180, 210, 240]][v]);
  /* not cells but what the step did with each quad, drawn anew every step: nothing glows for having changed. What it
     computed at the floor (a new entry of the memo) stands at the peak; a spark marks the first window it computed */
  const picture = (env, q) => {
    const r = V.raster(env.QW, env.QH, q, null, { changed: false }), t = [0, 1, 2, 3, 4, 5, 6, 7, 8].map(tone), w = env.QW * q, h = env.QH * q, k = V.spark(1.6); t[0] = 0xFF000000;
    return { r, e: V.stage(w, h, [r.c, layer(w, h, k)]), set() {
      for (let i = 0; i < env.cls.length; i++) { const v = env.cls[i]; r.d[i] = t[v]; r.lit(i, v === 1 ? 255 : 0); }
      r.flush(); place(k, env.first && [env.first[0] * q / 4, env.first[1] * q / 4]);
    } };
  };
  const KEYS = [['var(--c-hot)', 'computed at the floor in this step'], ['#42507F', 'found in the memo: a window of 16 cells'], ['#96BAE9', 'found as part of a larger window, lighter the larger'], ['#000', 'empty']];
  const total = s => s.computed + s.found;
  V.def('vismemo.computed', {
    packs: ['a', 'b', 'breq'], fps: 3, env: setup, gen, cost: cost('outcomes'),
    steps: {
      1(body, env) {
        const r = V.read(''), p = prog('is-hot');
        body.append(row([r, p], 'v-end'));
        return () => { const s = env.share; V.txt(r.num, V.pct(s.computed, total(s))); V.set(r.words, ['of the live area was computed', el('br'), `${N(s.brutes)} windows at the floor`]); p.set(100 * s.computed / total(s)); };
      },
      2(body, env) {
        const p = picture(env, 2), n = cap('');
        body.append(col([n, p.e, V.keys(KEYS.slice(0, 3).map((k, i) => [k[0], ['computed in this step', 'found in the memo', 'found within a larger window'][i]]))], null, { style: '--g:8px' }));
        return () => { p.set(); const s = env.share; V.txt(n, `the last step: ${V.pct(s.computed, total(s))} of the live area computed, ${V.pct(s.found, total(s))} found in the memo`); };
      },
      3(body, env) {
        const p = picture(env, 3), n = cap(''), t = V.table(['windows of', 'asked', 'found', 'from parts', 'computed'], 'v-num');
        body.append(col([n, row([p.e, el('div', null, null)], null), V.keys(KEYS)], null, { style: '--g:8px' }));
        p.e.parentNode.lastChild.replaceWith(el('div', null, [t], { style: 'display:none' }));
        return () => { p.set(); const s = env.share; V.txt(n, `the step to generation ${N(env.g)}: ${N(s.brutes)} windows of 16 × 16 cells computed, ${N(s.hits)} windows found · of the live area ${V.pct(s.computed, total(s))} computed, ${V.pct(s.found, total(s))} found`); };
      },
      4(body, env) {
        /* the cells, dimmed under the outcomes, are cells: those that changed glow. The windows computed at the floor are
           framed in a lit line (the cells in them glow at the peak by themselves); a spark marks the first */
        const P = 2, r = V.raster(env.FW, env.FH, P), pal = dim(env.pal, .55), over = V.canvas(env.FW * P, env.FH * P, null, { light: true }), k = V.spark(2.5);
        const st = V.stage(env.FW * P, env.FH * P, [r.c, over, layer(env.FW * P, env.FH * P, k)]);
        over.style.cssText += ';position:absolute;left:0;top:0';
        const kv = V.kv(['The last step', ['g', 'to generation'], ['req', 'windows asked for'], ['hit', 'found in the memo'], ['desc', 'made from their parts'], ['brute', 'computed at the floor'], 'Of the live area',
          ['c', 'computed'], ['f', 'found'], 'Of the frame', ['e', 'empty'], 'The engine', ['us', 'the step took']]);
        const t = V.table(['level', 'side', 'asked', 'found', 'from parts', 'computed'], 'v-num'), m = V.meter(280, 80, 8), ml = cap('');
        V.wide(body, [kv, el('div', null, [V.h('Level by level'), t], { style: 'display:grid;gap:8px' })], [st, V.keys(KEYS)],
          [V.terms([TERMS.window, TERMS.memo, TERMS.floor, TERMS.step, ['Live area', 'The part of the frame that holds a live cell before or after the step, counted in squares of 4 × 4 cells.']]),
           el('div', null, [V.h('Computed share of the live area, step by step'), m.svg, ml], { style: 'display:grid;gap:8px' })]);
        return () => {
          r.cells(env.c8, env.FW, 0, 0, pal).flush();
          const c = over.ctx, L = over.lit, s = env.share, q = 4 * P; c.clearRect(0, 0, over.width, over.height); L.clearRect(0, 0, over.width, over.height);
          for (let i = 0; i < env.cls.length; i++) { const v = env.cls[i]; if (!v) continue; c.fillStyle = v === 1 ? 'rgba(218,139,100,.55)' : `rgba(130,190,233,${.05 + .035 * v})`; c.fillRect((i % env.QW) * q, ((i / env.QW) | 0) * q, q, q); }
          c.strokeStyle = V.css('--c-hot'); c.lineWidth = 1; L.strokeStyle = V.LIT.lit; L.lineWidth = 1;
          env.requests((l, o, w, cx, cy) => { if (o === 2) { c.strokeRect((cx - 4) * P + .5, (cy - 4) * P + .5, 8 * P - 1, 8 * P - 1); L.strokeRect((cx - 4) * P + .5, (cy - 4) * P + .5, 8 * P - 1, 8 * P - 1); } });
          place(k, env.first && [env.first[0] * P, env.first[1] * P]);
          const T = env.row.tables, sum = k => T.reduce((a, x) => a + x[k], 0);
          kv.put.g(N(env.g)); kv.put.req(N(env.row.requests)); kv.put.hit(N(sum('hit'))); kv.put.desc(N(sum('descend'))); kv.put.brute(N(sum('brute')));
          kv.put.c(V.pct(s.computed, total(s))); kv.put.f(V.pct(s.found, total(s))); kv.put.e(V.pct(s.empty, env.cls.length)); kv.put.us(V.time(env.row.us_step));
          t.fill(T.filter(x => x.hit + x.descend + x.brute).map(x => [x.level, N(x.side), N(x.hit + x.descend + x.brute), N(x.hit), N(x.descend), V.td(N(x.brute), x.brute ? 'is-hot' : 'is-dim')]));
          const hist = env.shares;
          m.set(hist, Math.max(...hist, .01)); V.txt(ml, `since generation ${N(env.at)}: a bar a step · the tallest ${V.pct(Math.max(...hist), 1)}`);
        };
      },
    },
  });
}

// ---- vismemo.node: one node, its four children, the one ID they give ---------------------------------------------------------------
{
  const OUT = ['found in the memo', 'made in this step'];
  const setup = async () => { const env = await V.envB(); env.cx = env.B.follow[0] - env.fx; env.cy = env.B.follow[1] - env.fy; return env; };
  const state = env => env.row.node.asked ? OUT[env.row.node.outcome ? 1 : 0] : 'not asked for in this step';
  /* the node's window of 32 x 32 cells before the step and the 16 x 16 it gives, at `size` pixels an icon (0: plain pixels of `px`) */
  const pair = (env, size, px) => {
    const a = new Uint8Array(1024), b = new Uint8Array(256);
    const A = size ? V.iconCells(32, 32, size) : V.raster(32, 32, px), Bc = size ? V.iconCells(16, 16, size) : V.raster(16, 16, px), p = size ? size + 1 : px;
    // the same 32 x 32 cells every step, so the cells that changed glow; the lines that part its quarters are lit
    const svg = sv('svg', { width: 32 * p + 1, height: 32 * p + 1 }, sv('path', { class: 'k-lead', d: `M${16 * p + .5},0V${32 * p}M0,${16 * p + .5}H${32 * p}`, 'data-lit': 'lit' })), st = V.stage(32 * p + 1, 32 * p + 1, [A.c, svg]);
    return { st, B: Bc.c, p, set() {
      for (let y = 0; y < 32; y++) for (let x = 0; x < 32; x++) a[y * 32 + x] = env.c0[(env.cy - 16 + y) * env.FW + env.cx - 16 + x];
      for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) b[y * 16 + x] = env.c8[(env.cy - 8 + y) * env.FW + env.cx - 8 + x];
      if (size) { A.draw(a, GRID); Bc.draw(b, GRID); } else { A.cells(a, 32, 0, 0, env.pal).flush(); Bc.cells(b, 16, 0, 0, env.pal).flush(); }
    } };
  };
  /* the steps of this page so far: found, made, or not asked for. The bar of this step is the entry now: at the peak
     when the step asked for it (found: a hit; made: a new entry), a spark in its middle */
  const band = (env, w, h, rs = 1.6) => {
    const cv = V.canvas(w, h, null, { light: true }), k = V.spark(rs, { cy: h / 2 });
    return { e: V.stage(w, h, [cv, layer(w, h, k)]), set() { const c = cv.ctx, L = cv.lit, n = env.loop, bw = Math.floor(w / n); c.clearRect(0, 0, w, h); L.clearRect(0, 0, w, h);
      for (let f = 0; f < n; f++) { const nd = env.B.rows[f].node; c.fillStyle = f > env.f ? 'rgba(108,141,224,.10)' : !nd.asked ? 'rgba(108,141,224,.28)' : nd.outcome ? V.css('--c-hot') : V.css('--c-holo2'); c.fillRect(f * bw, f === env.f ? 0 : 3, bw - 1, f === env.f ? h : h - 6); }
      if (env.row.node.asked) { L.fillStyle = V.LIT.peak; L.fillRect(env.f * bw, 0, bw - 1, h); }
      place(k, [env.f * bw + (bw - 1) / 2, h / 2]); } };
  };
  const BK = [['var(--c-holo2)', 'found in the memo'], ['var(--c-hot)', 'made in that step']];
  const ids = (k, cls) => el('div', 'k-file ' + (cls || ''), k.map(v => el('span', null, N(v))), { style: 'display:grid;grid-template-columns:auto auto;gap:2px 12px;justify-content:start' });
  V.def('vismemo.node', {
    packs: ['a', 'b', 'icons'], fps: 3, env: setup, gen, cost: cost('outcomes'),
    steps: {
      1(body, env, s) {
        const t = el('div', 'k-label', ''), b = band(env, s.bw, 10), n = cap('');
        body.append(col([t, b.e, n], null, { style: '--g:3px' }));
        return () => { V.txt(t, `node ${N(env.row.node.id)}: ${state(env)}`); b.set(); V.txt(n, `its entry in each step since generation ${N(env.at)}`); };
      },
      2(body, env, s) {
        const p = pair(env, 0, 4), key = ids([0, 0, 0, 0]), res = el('span', 'k-file', ''), t = el('div', 'k-label', ''), b = band(env, s.bw, 12);
        body.append(col([t, row([el('div', null, [p.st, cap('32 × 32 cells before the step')], { style: 'display:grid;gap:4px' }),
          el('div', null, [tag('its four quarters'), key, el('div', null, null, { style: 'height:6px' }), tag('8 generations give'), res, p.B, cap('its middle, 16 × 16')], { style: 'display:grid;gap:4px;align-content:start' })], null, { style: '--g:16px' }),
          el('div', null, [b.e, V.keys(BK)], { style: 'display:grid;gap:4px' })], null, { style: '--g:8px' }));
        return () => { p.set(); const nd = env.row.node; V.txt(t, `node ${N(nd.id)}: ${state(env)}`); V.set(key, nd.key.map(v => el('span', null, N(v)))); V.txt(res, 'node ' + N(nd.result)); b.set(); };
      },
      3(body, env, s) {
        const p = pair(env, 7, 0), key = ids([0, 0, 0, 0]), res = el('span', 'k-file', ''), t = el('div', 'k-label', ''), b = band(env, s.bw, 14), ar = el('div', 'k-file', null, { style: 'display:grid;grid-template-columns:repeat(4,auto);gap:3px 12px;justify-content:start' });
        body.append(col([t, row([el('div', null, [p.st, cap('the node: 32 × 32 cells before the step, in its four quarters')], { style: 'display:grid;gap:4px' }),
          el('div', null, [tag('the quarters\' IDs: the entry\'s key'), key, tag('8 generations give its middle'), res, p.B], { style: 'display:grid;gap:6px;align-content:start' }),
          el('div', null, [tag('the tiles of 16 cells around it'), ar, cap('warm: the node\'s own four', 'k-dim')], { style: 'display:grid;gap:6px;align-content:start' })], null, { style: '--g:22px' }),
          el('div', null, [b.e, row([V.keys(BK.concat([['rgba(108,141,224,.4)', 'not asked for']])), cap(`a bar a step of 8 generations, from generation ${N(env.at)}`)], 'v-between')], { style: 'display:grid;gap:4px' })], null, { style: '--g:10px' }));
        return () => { p.set(); const nd = env.row.node; V.txt(t, `node ${N(nd.id)} at x ${env.B.follow[0] - 16} to ${env.B.follow[0] + 15}, y ${env.B.follow[1] - 16} to ${env.B.follow[1] + 15}: ${state(env)}`);
          V.set(key, nd.key.map(v => el('span', null, N(v)))); V.txt(res, 'node ' + N(nd.result)); b.set();
          V.set(ar, nd.around.map((v, i) => el('span', [5, 6, 9, 10].includes(i) ? 'k-warm' : null, N(v)))); };
      },
      4(body, env) {
        const p = pair(env, 31, 0), key = ids([0, 0, 0, 0]), res = el('div', 'k-file', ''), t = el('div', 'k-num', ''), b = band(env, 32 * 30, 22, 2.5), ar = el('div', 'k-file', null, { style: 'display:grid;grid-template-columns:repeat(4,auto);gap:4px 16px;justify-content:start' });
        const kv = V.kv(['The node', ['id', 'ID'], ['lv', 'level', '5: 32 cells a side'], ['at', 'its middle', `x ${env.B.follow[0]}, y ${env.B.follow[1]}`], ['res', 'its result'], ['what', 'in this step'], ['g', 'to generation'], 'Its level\'s table',
          ['nodes', 'nodes of 32 cells kept'], ['results', 'of them with a result'], ['bytes', 'bytes a node', env.B.node_bytes], 'In this page\'s steps', ['asked', 'asked for'], ['found', 'found'], ['made', 'made']]);
        const tb = V.table(['to generation', 'key: the four quarters', 'result', ''], 'v-num', 16);
        tb.style.cssText = 'table-layout:fixed;width:100%'; [84, 0, 66, 50].forEach((w, i) => { if (w) tb.querySelector(`th:nth-child(${i + 1})`).style.width = w + 'px'; });   // columns of one width: IDs of five and of six digits come and go
        V.wide(body, [kv], [t, row([el('div', null, [p.st, cap('the node: 32 × 32 cells before the step · the lines part its four quarters')], { style: 'display:grid;gap:6px' }),
          el('div', null, [tag('the quarters\' IDs: the entry\'s key'), key, el('div', null, null, { style: 'height:8px' }), tag('8 generations give its middle: 16 × 16 cells'), res, p.B,
            el('div', null, null, { style: 'height:8px' }), tag('the tiles of 16 cells around it'), ar, cap('warm: the node\'s own four', 'k-dim')], { style: 'display:grid;gap:6px;align-content:start' })], null, { style: '--g:36px' }),
          el('div', null, [V.h('Its entry in each step'), b.e, V.keys(BK.concat([['rgba(108,141,224,.4)', 'not asked for']]))], { style: 'display:grid;gap:8px;margin-top:12px' })],
          [V.terms([TERMS.node, TERMS.id, TERMS.memo, ['Key', 'The four IDs of a node\'s quarters. The memo is looked up by them: equal quarters, equal result.'], TERMS.step]),
           el('div', null, [V.h('The last steps'), tb], { style: 'display:grid;gap:8px' })], 300, 440);
        return () => {
          p.set(); const nd = env.row.node, T5 = env.table(5);
          V.txt(t, `node ${N(nd.id)}: ${state(env)}`); V.set(key, nd.key.map(v => el('span', null, N(v)))); V.txt(res, 'node ' + N(nd.result)); b.set();
          V.set(ar, nd.around.map((v, i) => el('span', [5, 6, 9, 10].includes(i) ? 'k-warm' : null, N(v))));
          const R = env.B.rows.slice(0, env.f + 1);
          kv.put.id(N(nd.id)); kv.put.res(N(nd.result)); kv.put.what(state(env)); kv.put.g(N(env.g)); kv.put.nodes(N(T5.nodes)); kv.put.results(N(T5.results));
          kv.put.asked(`${R.filter(x => x.node.asked).length} of ${R.length}`); kv.put.found(R.filter(x => x.node.asked && !x.node.outcome).length); kv.put.made(R.filter(x => x.node.asked && x.node.outcome).length);
          tb.fill(R.slice(-16).reverse().map(x => ({ on: x === env.row, cells: [N(x.generation), V.td(el('span', 'k-file', V.fixed(x.node.key.map(N).join(' · ')))), V.td(el('span', 'k-file', V.fixed(N(x.node.result)))), V.td(x.node.asked ? (x.node.outcome ? 'made' : 'found') : '', x.node.outcome ? 'is-hot' : 'is-dim')] })));
        };
      },
    },
  });
}

// ---- vismemo.table: the floor's memo table, slot by slot ------------------------------------------------------------------------
{
  const setup = async () => {
    const env = await V.envB(), S = V.packs.bslots, dl = V.deltas(S.b.delta, env.loop - 1), next = env.next;
    env.slots = new Uint8Array(S.j.slots); env.fresh = []; env.since = 0;
    env.next = () => {
      next();
      if (env.f === 0) { env.slots.set(S.b.slots0); env.fresh = []; env.since = 0; }
      else { env.fresh = []; for (const v of dl[env.f - 1]) { const i = v >>> 8; if (!env.slots[i] && (v & 255)) env.fresh.push(i); env.slots[i] = v & 255; } env.since += env.fresh.length; }
      env.T = env.table(4);
    };
    return env;
  };
  const TONE = [0xFF000000, V.abgr(56, 76, 124), V.abgr(108, 141, 224), V.abgr(130, 190, 233), V.abgr(218, 139, 100)];
  const KEYS = [['#384C7C', 'a node in its home slot'], ['#6C8DE0', 'one slot from home'], ['#82BEE9', 'two'], ['var(--c-hot)', 'three or more'], ['#fff', 'entered in this step']];
  /* `side` x `side` slots from the table's first, a pixel a slot. Not cells: the white mark of a slot entered in a step
     goes with the next, and would glow a second time as it went. So nothing glows for having changed. A new entry is
     marked white three pixels wide, to be found, and its own slot, the middle pixel, is a spark: a pixel at the peak
     (white: 1000 nits), for as long as it is drawn */
  const picture = (env, side) => { const r = V.raster(side, side, 1, null, { changed: false }), on = []; return { r, set() {
    const s = env.slots, n = side * side; for (let i = 0; i < n; i++) { const v = s[i]; r.d[i] = TONE[v > 4 ? 4 : v]; }
    for (const o of on) r.lit(o, 0); on.length = 0;
    for (const i of env.fresh) if (i < n) { const x = i % side, y = (i / side) | 0; for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const xx = x + dx, yy = y + dy; if (xx >= 0 && xx < side && yy >= 0 && yy < side) r.d[yy * side + xx] = 0xFFFFFFFF; } r.lit(y * side + x, 255); on.push(y * side + x); }
    r.flush(); } }; };
  const load = env => V.pct(env.T.nodes, env.T.slots);
  V.def('vismemo.table', {
    packs: ['a', 'b', 'bslots'], fps: 3, env: setup, gen, cost: cost('map'),
    steps: {
      1(body, env) {
        const r = V.read(''), p = prog();
        body.append(row([r, p], 'v-end'));
        return () => { V.txt(r.num, load(env)); V.set(r.words, ['of the floor\'s slots are taken', el('br'), `${N(env.T.nodes)} of ${N(env.T.slots)}`]); p.set(100 * env.T.nodes / env.T.slots); };
      },
      2(body, env) {
        const p = picture(env, 256), n = cap(''), kv = V.kv([['load', 'slots taken'], ['fresh', 'entered in this step'], ['probes', 'slots read a lookup']]);
        body.append(col([n, row([p.r.c, el('div', null, [kv, el('div', 'v-keys', KEYS.map(k => el('span', 'v-key', [el('i', null, null, { style: `--sw:${k[0]}` }), k[1]])), { style: 'flex-direction:column;align-items:flex-start;gap:5px;margin-top:10px' })], { style: 'flex:1' })], null, { style: '--g:12px' })], null, { style: '--g:8px' }));
        return () => { p.set(); V.txt(n, `the table of the windows of 16 cells: its first 65,536 slots of ${N(env.T.slots)}, a pixel a slot`); kv.put.load(load(env)); kv.put.fresh(N(env.fresh.length)); kv.put.probes(V.fx(env.T.probes, 2)); };
      },
      3(body, env) {
        const p = picture(env, 512), n = cap(''), kv = V.kv([['slots', 'slots'], ['nodes', 'nodes'], ['load', 'slots taken'], ['bytes', 'bytes'], ['probes', 'slots read a lookup'], ['fresh', 'entered in this step']]), h = V.meter(180, 70, 22), hl = cap('');
        h.svg.querySelector('[data-lit]').removeAttribute('data-lit');      // bars by distance, not by time: the last is not the newest, and no spark
        body.append(col([n, row([p.r.c, el('div', null, [kv, el('div', null, [tag('nodes by their distance from home'), h.svg, hl], { style: 'display:grid;gap:5px;margin-top:14px' }),
          el('div', 'v-keys', KEYS.map(k => el('span', 'v-key', [el('i', null, null, { style: `--sw:${k[0]}` }), k[1]])), { style: 'flex-direction:column;align-items:flex-start;gap:5px;margin-top:14px' })], { style: 'flex:1' })], null, { style: '--g:18px' })], null, { style: '--g:8px' }));
        return () => { p.set(); const T = env.T; V.txt(n, `the table of the windows of 16 cells: its first 262,144 slots, 512 a row, a pixel a slot`);
          kv.put.slots(N(T.slots)); kv.put.nodes(N(T.nodes)); kv.put.load(load(env)); kv.put.bytes(V.bytes(T.bytes)); kv.put.probes(V.fx(T.probes, 3)); kv.put.fresh(N(env.fresh.length));
          const d = T.displacement.slice(0, 8); h.set(d.map(v => Math.log10(1 + v)), Math.log10(1 + d[0])); V.txt(hl, `0 to 7 slots, bars on a logarithmic scale: ${d.slice(0, 4).map(N).join(' · ')} …`); };
      },
      4(body, env) {
        const p = picture(env, 1024), T0 = env.T;
        const kv = V.kv(['The floor\'s table', ['g', 'after the step to'], ['slots', 'slots'], ['nodes', 'nodes'], ['load', 'slots taken'], ['bytes', 'bytes'], ['probes', 'slots read a lookup, mean'], ['far', 'the farthest from home'], ['fresh', 'entered in this step'], ['since', 'entered since this page began']]);
        const t = V.table(['level', 'side', 'slots', 'nodes', 'taken', 'bytes', 'probes'], 'v-num'), td = V.table(['slots from home', 'nodes', 'share'], 'v-num');
        V.wide(body, [kv, el('div', null, [V.h('Nodes by their distance from home'), td], { style: 'display:grid;gap:8px' })],
          [cap(`every slot of the table of the windows of 16 cells: 1,024 a row, the first slot at the top left, a pixel a slot`), p.r.c, V.keys(KEYS)],
          [V.terms([TERMS.slot, TERMS.node, TERMS.memo, ['Probes', 'The slots a lookup reads before it finds its node: one, and one more for every slot the node lies from home.'], TERMS.floor]),
           el('div', null, [V.h('The tables of every level'), t], { style: 'display:grid;gap:8px' })], 300, 420);
        return () => {
          p.set(); const T = env.T, since = env.since;
          kv.put.g('generation ' + N(env.g)); kv.put.slots(N(T.slots)); kv.put.nodes(N(T.nodes)); kv.put.load(load(env)); kv.put.bytes(V.bytes(T.bytes)); kv.put.probes(V.fx(T.probes, 4));
          kv.put.far(`${T.displacement.length - 1} slots`); kv.put.fresh(N(env.fresh.length)); kv.put.since(N(since));
          td.fill(T.displacement.map((v, i) => [i, N(v), V.pct(v, T.nodes, 2)]).slice(0, 14));
          t.fill(env.row.tables.map(x => [x.level, N(x.side), N(x.slots), N(x.nodes), V.pct(x.nodes, x.slots), V.bytes(x.bytes), V.fx(x.probes, 3)]));
        };
      },
    },
  });
}

// ---- vismemo.learning: how much of what is asked is new, level by level, as the run grows ----------------------------------------------
{
  const LV = [4, 5, 6, 7, 8, 9, 10], tone = l => `color-mix(in srgb,var(--c-eng-recursion) ${100 - (l - 4) * 11}%,var(--c-ink))`;
  /* per level, the points of the run so far: [generations run, share of its windows not found] */
  const setup = async () => {
    const env = await V.envB(), B = env.B;
    env.past = LV.map(l => B.spans.map(sp => { const o = 2 + (l - 4) * 3, t = sp[o] + sp[o + 1] + sp[o + 2]; return t ? [sp[1] * 8, (sp[o + 1] + sp[o + 2]) / t] : null; }).filter(Boolean));
    /* the steps kept one by one, up to the step shown, summed in spans as wide as the run's: an eighth of an octave. In
       spans of 16 steps the last 2,000 generations were seventeen points in six pixels of this axis, a line drawn over
       itself. The last span is the one the run is in, and grows with it */
    const edges = [0];
    for (let s = B.first - B.keep; edges[edges.length - 1] < B.keep + B.loop;) { s = Math.round(s * 2 ** .125); edges.push(Math.min(B.keep + B.loop, s - (B.first - B.keep))); }
    env.late = l => { const out = [], end = B.keep + env.f + 1;
      for (let e = 0; e + 1 < edges.length && edges[e] < end; e++) { const s1 = Math.min(end, edges[e + 1]); let m = 0, t = 0; for (let k = edges[e]; k < s1; k++) { const r = env.recent(k, l); m += r[1] + r[2]; t += r[0] + r[1] + r[2]; } if (t) out.push([(B.first - B.keep + s1) * 8, m / t]); }
      return out; };
    env.nowShare = l => { const t = env.table(l), a = t ? t.hit + t.descend + t.brute : 0; return a ? (t.descend + t.brute) / a : 0; };
    env.all = () => { let m = 0, t = 0; for (const x of env.row.tables) { m += x.descend + x.brute; t += x.hit + x.descend + x.brute; } return m / t; };
    env.alls = [];                                          // of every step since the run began again
    /* the windows asked for and not found in the whole run up to the step shown: what was before the steps played, and they */
    const base = [0, 0];
    for (const sp of B.spans) for (let k = 0; k < 11; k++) { base[0] += sp[2 + k * 3] + sp[3 + k * 3] + sp[4 + k * 3]; base[1] += sp[3 + k * 3] + sp[4 + k * 3]; }
    for (let s = 0; s < B.keep; s++) for (let l = 4; l <= 14; l++) { const r = env.recent(s, l); base[0] += r[0] + r[1] + r[2]; base[1] += r[1] + r[2]; }
    env.tot = [base[0], base[1]];
    return V.noted(env, () => {
      if (env.f === 0) { env.alls.length = 0; env.tot = [base[0], base[1]]; }
      env.alls[env.f] = env.all();
      for (const x of env.row.tables) { env.tot[0] += x.hit + x.descend + x.brute; env.tot[1] += x.descend + x.brute; }
    });
  };
  /* A lane a level, the largest windows on top, all on one axis of generations and each from 0 to 100 %. On one scale the
     lines of seven levels crossed one another all along the run, and none could be followed; in a lane of its own a line
     has nothing to cross, and when each level's share fell is read down the lanes. Under a line its lane is tinted. */
  const chart = (env, w, h, levels, full, names) => {
    const dx = V.decades(8, 1e5), n = levels.length, gap = 14;
    const P = V.plot({ w, h, l: 40, r: names ? 64 : 10, t: 16, b: 30, x: { min: 8, max: 1e5, log: true, ticks: [8, 100, 1000, 1e4, 1e5], minor: full ? dx.minor : null, fmt: V.ten(), label: 'generations run' },
      y: { min: 0, max: 1, label: 'windows not found in the memo' } });
    const lh = (P.ph - gap * (n - 1)) / n, areas = sv('g'), lines = sv('g'), dots = sv('g');
    let top = '', half = '', base = '';
    const tick = (y, s) => { base += `M${P.l - 4},${y + .5}H${P.l}`; P.axes.append(sv('text', { class: 'k-cap', x: P.l - 7, y: y + 4, 'text-anchor': 'end' }, s)); };
    const parts = levels.slice().reverse().map((l, k) => {
      const i = LV.indexOf(l), y1 = Math.round(P.t + (k + 1) * lh + k * gap), y0 = Math.round(y1 - lh), Y = v => y1 - v * (y1 - y0);
      const line = pts => pts.map((p, q) => (q ? 'L' : 'M') + P.X(p[0]).toFixed(1) + ',' + Y(p[1]).toFixed(1)).join('');
      const under = pts => line(pts) + `L${P.X(pts[pts.length - 1][0]).toFixed(1)},${y1}L${P.X(pts[0][0]).toFixed(1)},${y1}Z`;
      top += `M${P.l},${y0 + .5}H${P.r}`; if (k < n - 1) base += `M${P.l},${y1 + .5}H${P.r}`;
      tick(y0, '100 %'); tick(y1, '0');
      if (lh >= 80) { const ym = Math.round((y0 + y1) / 2); half += `M${P.l},${ym + .5}H${P.r}`; tick(ym, '50 %'); }
      const fill = `fill:${tone(l)};fill-opacity:.1`, stroke = `--e:${tone(l)};stroke-width:1.25`, past = env.past[i];
      areas.append(sv('path', { style: fill, d: under(past) })); lines.append(sv('path', { class: 'k-c-line', style: stroke, d: line(past), 'data-lit': 'lit' }));
      const ta = sv('path', { style: fill }), tail = sv('path', { class: 'k-c-line', style: stroke, 'data-lit': 'lit' }), dot = sv('circle', { class: 'k-c-dot', r: 2.5, style: `--e:${tone(l)}`, 'data-lit': 'spark' });
      areas.append(ta); lines.append(tail); dots.append(dot);
      if (names) P.axes.append(sv('text', { class: 'k-cap', x: P.r + 8, y: Math.round((y0 + y1) / 2) + 4 }, `${1 << l} cells`));
      return () => { const pts = [past[past.length - 1]].concat(env.late(l));
        tail.setAttribute('d', line(pts)); ta.setAttribute('d', under(pts)); dot.setAttribute('cx', P.X(pts[pts.length - 1][0]).toFixed(1)); dot.setAttribute('cy', Y(env.nowShare(l)).toFixed(1)); };
    });
    P.marks.append(sv('path', { class: 'v-minor', d: half }), sv('path', { class: 'k-c-grid', d: top }), areas, lines, dots);
    P.axes.append(sv('path', { class: 'v-axis', d: base }));
    return { P, set() { for (const f of parts) f(); } };
  };
  V.def('vismemo.learning', {
    packs: ['a', 'b'], fps: 3, env: setup, gen, cost: () => 'fetched every step · counted as the engine runs',
    steps: {
      1(body, env, s) {
        const r = V.read(''), m = V.meter(60, s.bh - 4, 3);
        r.words.style.maxWidth = '108px';
        body.append(row([r, el('div', null, m.svg, { style: 'margin-left:auto' })], 'v-end'));
        return () => { V.txt(r.num, V.pct(env.all(), 1, 0)); V.set(r.words, 'of the windows asked for were not in the memo'); m.set(env.alls, .6); };
      },
      2(body, env, s) {
        const c = chart(env, s.bw, s.bh - 22, [4, 6, 8], false, true);
        body.append(col([c.P.svg, V.keys([[tone(4), 'a lane: windows of one size, 0 to 100 %', 'line'], ['var(--c-eng-recursion)', 'this step alone', 'dot']])], null, { style: '--g:6px' }));
        return () => c.set();
      },
      3(body, env, s) {
        const c = chart(env, s.bw, s.bh - 34, LV, true, true);
        body.append(col([c.P.svg, row([V.keys([[tone(4), 'a lane a level, named by the side of its windows', 'line'], ['var(--c-eng-recursion)', 'this step alone', 'dot']]),
          el('div', 'k-cap', 'every lane 0 to 100 %: the share over a span of the run, an eighth of an octave wide. The last span is the one the run is in', { style: 'max-width:330px;text-align:right;flex:none' })], 'v-between')], null, { style: '--g:6px' }));
        return () => c.set();
      },
      4(body, env) {
        const kv = V.kv(['This step', ['g', 'to generation'], ['req', 'windows asked for'], ['miss', 'not found in the memo'], ['share', 'share'], ['brute', 'computed at the floor'], 'The run so far', ['steps', 'steps of 8 generations'], ['all', 'windows asked for'], ['missed', 'not found'], ['rate', 'share']]);
        const t = V.table(['level', 'side', 'asked', 'not found', 'share', 'the run: share'], 'v-num');
        const L = V.wide(body, [kv, el('div', null, [V.h('This step, level by level'), t], { style: 'display:grid;gap:8px' })], [],
          [V.terms([TERMS.memo, TERMS.window, TERMS.floor, ['Not found', 'A window whose result the memo did not hold: it was made from the results of its parts or, at the floor, computed. The share falls as the run meets what it has seen before.'], TERMS.step])], 340, 340);
        const c = chart(env, L.mw, 760, LV, true, true), m = V.meter(L.mw - 50, 150, 5), ml = cap('');
        L.M.append(row([V.keys([[tone(4), 'a lane a level, named by the side of its windows', 'line'], ['var(--c-eng-recursion)', 'this step alone', 'dot']]), cap('every lane 0 to 100 %: the share over a span of the run, an eighth of an octave wide. The last span is the one the run is in')], 'v-between'), c.P.svg,
          el('div', null, [V.h('Every step of the last 2,000 generations: windows not found, all levels'), el('div', null, m.svg, { style: 'padding-left:40px' }), ml], { style: 'display:grid;gap:6px' }));
        return () => {
          c.set(); const T = env.row.tables, B = env.B, tot = env.tot; let a = 0, mi = 0, br = 0;
          for (const x of T) { a += x.hit + x.descend + x.brute; mi += x.descend + x.brute; br += x.brute; }
          kv.put.g(N(env.g)); kv.put.req(N(a)); kv.put.miss(N(mi)); kv.put.share(V.pct(mi, a)); kv.put.brute(N(br)); kv.put.steps(N(env.g / 8)); kv.put.all(N(tot[0])); kv.put.missed(N(tot[1])); kv.put.rate(V.pct(tot[1], tot[0]));
          t.fill(T.filter(x => x.hit + x.descend + x.brute).map(x => { const i = LV.indexOf(x.level), lt = i >= 0 ? env.late(x.level) : []; return [x.level, N(x.side), N(x.hit + x.descend + x.brute), N(x.descend + x.brute), V.pct(x.descend + x.brute, x.hit + x.descend + x.brute), lt.length ? V.pct(lt[lt.length - 1][1], 1) : '']; }));
          const v = []; for (let s = Math.max(0, B.keep + env.f + 1 - m.n); s <= B.keep + env.f; s++) { let k = 0; for (let l = 4; l <= 14; l++) { const r = env.recent(s, l); k += r[1] + r[2]; } v.push(k); }
          m.set(v, Math.max(...v)); V.txt(ml, `a bar a step: generation ${N(env.g - 8 * (v.length - 1))} to ${N(env.g)} · the tallest bar ${N(Math.max(...v))} windows`);
        };
      },
    },
  });
}

// ---- vismemo.waves: one step, wave by wave -----------------------------------------------------------------------------------------
{
  /* the step's waves from the root down: [name, side, generations, asked, found, from parts, computed] */
  const waves = env => {
    const w = [], f = [[0, 0, 0], [0, 0, 0]];
    env.requests((l, o, wv) => { if (l === 4 && wv) f[wv - 1][o]++; });
    for (const t of env.row.tables.slice().reverse()) if (t.level > 4 && t.hit + t.descend + t.brute) w.push([`level ${t.level}`, t.side, 8, t.hit + t.descend + t.brute, t.hit, t.descend, t.brute]);
    f.forEach((x, i) => w.push([`floor, ${i ? 'last' : 'first'} 4`, 16, 4, x[0] + x[1] + x[2], x[0], x[1], x[2]]));
    return w;
  };
  const MAXROWS = 10;
  const bars = (env, w, rowH, full) => {
    const lab = full ? 150 : 104, num = full ? 120 : 44, bw = w - lab - num, h = MAXROWS * rowH + 34, svg = sv('svg', { width: w, height: h, viewBox: `0 0 ${w} ${h}` });
    /* light: the bars of what was not found are the step's work, lit; a spark rides the tip of the last wave's, where
       the step ended. The bars of what was asked lie under them, a tint, and are not */
    const X = v => lab + (v < 1 ? 0 : Math.log10(v) / Math.log10(2000) * bw), g = sv('g'), ax = sv('g'), k = V.spark(full ? 2.5 : 1.6); svg.append(ax, g, k);
    let d = '';
    for (const t of [1, 10, 100, 1000]) { const x = Math.round(X(t)) + .5; d += `M${x},0V${MAXROWS * rowH}`; ax.append(sv('text', { class: 'k-cap', x, y: MAXROWS * rowH + 14, 'text-anchor': 'middle' }, N(t))); }
    if (full) { let dm = ''; for (const dd of [1, 10, 100]) for (let m = 2; m < 10; m++) { const x = Math.round(X(m * dd)) + .5; dm += `M${x},0V${MAXROWS * rowH}`; } ax.append(sv('path', { class: 'v-minor', d: dm })); }
    ax.append(sv('path', { class: 'k-c-grid', d }), sv('text', { class: 'k-tag', x: w - num, y: h - 4, 'text-anchor': 'end' }, 'windows, logarithmic'));
    return { svg, set() {
      const W = waves(env); V.set(g, []);
      W.forEach(([name, side, gens, asked, hit, desc, brute], i) => {
        const y = i * rowH + 3, bh = rowH - 7, miss = desc + brute;
        g.append(sv('text', { class: 'k-cap', x: 0, y: y + bh / 2 + 3.5 }, full ? `${name} · ${N(side)} cells · ${gens} gen.` : gens === 4 ? `${name} gen.` : `${N(side)} cells`),
          sv('rect', { x: lab, y, width: Math.max(1, X(asked) - lab), height: bh, style: 'fill:var(--c-eng-recursion);fill-opacity:.38' }),
          sv('rect', { x: lab, y: y + (full ? bh / 2 : 0), width: miss ? Math.max(1, X(miss) - lab) : 0, height: full ? bh / 2 : bh, style: `fill:${brute ? 'var(--c-hot)' : 'var(--c-eng-recursion)'}`, 'data-lit': miss ? 'lit' : null }),
          sv('text', { class: 'k-cap', x: w - num + 8, y: y + bh / 2 + 3.5, style: 'fill:var(--c-ink)' }, full ? `${N(asked)} asked · ${N(miss)} not found` : N(asked)));
      });
      const i = W.length - 1, y = i * rowH + 3, bh = rowH - 7, L = W[i];
      place(k, L && (L[5] + L[6] ? [lab + Math.max(1, X(L[5] + L[6]) - lab), y + (full ? bh * .75 : bh / 2)] : [lab + Math.max(1, X(L[3]) - lab), y + bh / 2]));
    } };
  };
  const KEYS = [['color-mix(in srgb,var(--c-eng-recursion) 38%,transparent)', 'windows asked for'], ['var(--c-eng-recursion)', 'not found: made from their parts'], ['var(--c-hot)', 'not found: computed at the floor']];
  V.def('vismemo.waves', {
    packs: ['a', 'b', 'breq'], fps: 3, env: () => V.envB(), gen, cost: () => `fetched every step · ${V.time(V.packs.b.j.cost.outcomes)}`,
    steps: {
      1(body, env, s) {
        // and at the right, the windows asked for in each of the last steps: the newest bar, this step, is a spark
        const r = V.read(''), m = V.meter(48, s.bh - 4, 3), v = [];
        r.words.style.cssText = 'max-width:none;white-space:nowrap'; r.room(2);
        body.append(row([r, el('div', null, m.svg, { style: 'margin-left:auto' })], 'v-end'));
        return () => {
          const W = waves(env); V.txt(r.num, W.length); V.set(r.words, ['waves in the last step', el('br'), `${N(env.row.requests)} windows, ${N(W.reduce((a, x) => a + x[6], 0))} at the floor`]);
          v.length = 0; for (let t = Math.max(0, env.B.keep + env.f + 1 - m.n); t <= env.B.keep + env.f; t++) { let k = 0; for (let l = 4; l <= 14; l++) { const q = env.recent(t, l); k += q[0] + q[1] + q[2]; } v.push(k); }
          m.set(v, Math.max(...v));
        };
      },
      2(body, env, s) { const b = bars(env, s.bw, 21, false); body.append(col([b.svg, V.keys(KEYS.map(k => [k[0], k[1].replace('not found: ', '')]))], null, { style: '--g:6px' })); return () => b.set(); },
      3(body, env, s) {
        const b = bars(env, s.bw, 40, true), n = cap('');
        body.append(col([n, b.svg, V.keys(KEYS)], null, { style: '--g:10px' }));
        return () => { b.set(); V.txt(n, `the step to generation ${N(env.g)}, from the root down: a row a wave, with the side of its windows and the generations it stands for`); };
      },
      4(body, env) {
        const kv = V.kv(['The step', ['g', 'to generation'], ['waves', 'waves'], ['req', 'windows asked for'], ['hit', 'found in the memo'], ['desc', 'made from their parts'], ['brute', 'computed at the floor'], ['cells', 'cells stepped at the floor'], 'The engine', ['us', 'the step took'], ['kernel', 'the floor\'s kernel']]);
        const t = V.table(['wave', 'windows of', 'generations', 'asked', 'distinct', 'found', 'from parts', 'computed'], 'v-num');
        const L = V.wide(body, [kv], [], [V.terms([TERMS.wave, TERMS.window, TERMS.floor, TERMS.memo, TERMS.step])], 360, 340);
        const b = bars(env, L.mw, 62, true), m = V.meter(L.mw - 40, 150, 24), ml = cap('');
        L.M.append(cap('the last step from the root down: a row a wave · the root is one window of 1,024 cells; every wave asks for the windows the wave above could not find'), b.svg, V.keys(KEYS),
          el('div', null, [V.h('The waves in numbers'), t], { style: 'display:grid;gap:8px;margin-top:12px' }), el('div', null, [V.h('Windows asked for, step by step'), m.svg, ml], { style: 'display:grid;gap:6px;margin-top:12px' }));
        return () => {
          b.set(); const W = waves(env), T = env.row.tables, sum = k => T.reduce((a, x) => a + x[k], 0);
          kv.put.g(N(env.g)); kv.put.waves(W.length); kv.put.req(N(env.row.requests)); kv.put.hit(N(sum('hit'))); kv.put.desc(N(sum('descend'))); kv.put.brute(N(sum('brute'))); kv.put.cells(N(sum('brute') * 256 * 4));
          kv.put.us(V.time(env.row.us_step)); V.set(kv.lastChild, el('span', 'k-cap', 'the rule\'s network, a window of 16 × 16 in one register a plane', { style: 'white-space:normal;text-align:right;display:block;max-width:190px' }));
          t.fill(W.map(w => { const tb = T.find(x => x.side === w[1]); return [w[0], N(w[1]) + ' cells', w[2], N(w[3]), w[1] === 16 ? '' : N(tb.asked_distinct), N(w[4]), N(w[5]), V.td(N(w[6]), w[6] ? 'is-hot' : 'is-dim')]; }));
          const v = env.B.rows.slice(0, env.f + 1).map(x => x.requests); m.set(v, Math.max(...v)); V.txt(ml, `a bar a step since generation ${N(env.at)} · the tallest ${N(Math.max(...v))} windows`);
        };
      },
    },
  });
}

// ---- vismemo.floor: the windows the last step computed at the floor, with their cells ------------------------------------------------
{
  const brutes = env => { const b = []; env.requests((l, o, w, cx, cy) => { if (l === 4 && o === 2) b.push([w, cx, cy]); }); return b; };
  /* the windows side by side: each 16 x 16 cells as it was read, `px` pixels a cell, its middle 8 x 8 framed. The
     windows are others every step, so a pixel is not the same cell from step to step: nothing glows for having
     changed. The first window, the one looked at (step 4 enlarges it), has its live cells at the peak and a spark in
     its middle; the live cells of what each window gave, the memo's new entries, are lit */
  const mosaic = (env, w, h, px, withResult) => {
    const cw = 16 * px + (withResult ? 8 * px + 4 : 0), pitchX = cw + (px > 1 ? 6 : 2), pitchY = 16 * px + (px > 1 ? 6 : 2), cols = Math.floor((w + (px > 1 ? 6 : 2)) / pitchX), rows = Math.floor((h + (px > 1 ? 6 : 2)) / pitchY);
    const r = V.raster(cols * pitchX / px | 0, rows * pitchY / px | 0, px, null, { changed: false }), RW = r.cols, frame = V.tok32('--c-hot');
    const sk = V.spark(px > 2 ? 2.5 : 1.6), lit = [], light = (o, v) => { r.lit(o, v); lit.push(o); };
    return { r, e: V.stage(r.cols * px, r.rows * px, [r.c, layer(r.cols * px, r.rows * px, sk)]), cap: cols * rows, set() {
      const B = brutes(env), W = env.FW; r.d.fill(0);
      for (const o of lit) r.lit(o, 0); lit.length = 0;
      B.slice(0, cols * rows).forEach(([wv, cx, cy], i) => {
        const src = wv === 1 ? env.c0 : env.c4, dst = wv === 1 ? env.c4 : env.c8, ox = (i % cols) * pitchX / px | 0, oy = ((i / cols) | 0) * pitchY / px | 0;
        for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) { const c = src[(cy - 8 + y) * W + cx - 8 + x], o = (oy + y) * RW + ox + x; r.d[o] = c ? env.pal[c] : 0xFF0A1420; if (c && !i) light(o, 255); }
        if (px > 1) for (let k = 0; k < 8; k++) { for (const [x, y] of [[4 + k, 3], [4 + k, 12], [3, 4 + k], [12, 4 + k]]) { const o = (oy + y) * RW + ox + x; if (!src[(cy - 8 + y) * W + cx - 8 + x]) r.d[o] = V.abgr(70, 50, 44); } }
        if (withResult) for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) { const c = dst[(cy - 4 + y) * W + cx - 4 + x], o = (oy + 4 + y) * RW + ox + 16 + Math.ceil(4 / px) + x; r.d[o] = c ? env.pal[c] : 0xFF0A1420; if (c) light(o, 128); }
      });
      place(sk, B.length && [8 * px, 8 * px]);
      r.flush(); return B.length;
    } };
  };
  V.def('vismemo.floor', {
    packs: ['a', 'b', 'breq', 'icons'], fps: 3, env: () => V.envB(), gen, cost: () => `fetched every step · ${V.time(V.packs.b.j.cost.outcomes)}`,
    steps: {
      1(body, env, s) {
        // and at the right, the windows computed at the floor in each of the last steps: the newest bar, this step, is a spark
        const r = V.read(''), m = V.meter(42, s.bh - 4, 3), v = [];
        r.words.style.maxWidth = '150px'; r.room(3);                // a step computes 448 windows at the most here
        body.append(row([r, el('div', null, m.svg, { style: 'margin-left:auto' })], 'v-end'));
        return () => {
          const t = env.table(4); V.txt(r.num, N(t.brute)); V.set(r.words, ['windows of 16 × 16 cells computed', el('br'), `of ${N(t.hit + t.brute)} asked for at the floor`]);
          v.length = 0; for (let k = Math.max(0, env.B.keep + env.f + 1 - m.n); k <= env.B.keep + env.f; k++) v.push(env.recent(k, 4)[2]);
          m.set(v, Math.max(1, ...v));
        };
      },
      2(body, env, s) {
        const m = mosaic(env, s.bw, s.bh - 22, 1, false), n = cap('');
        body.append(col([n, m.e], null, { style: '--g:8px' }));
        return () => { const k = m.set(); V.txt(n, `the ${N(k)} windows the last step computed, a pixel a cell${k > m.cap ? ` · the first ${m.cap}` : ''}`); };
      },
      3(body, env, s) {
        const m = mosaic(env, s.bw, s.bh - 24, 2, false), n = cap('');
        body.append(col([n, m.e], null, { style: '--g:8px' }));
        return () => { const k = m.set(); V.txt(n, `the windows the last step computed: 16 × 16 cells each as it was read, two pixels a cell · the first ${Math.min(k, m.cap)} of ${N(k)} · four generations give the middle 8 × 8`); };
      },
      4(body, env) {
        const kv = V.kv(['The last step', ['g', 'to generation'], ['asked', 'asked for at the floor'], ['found', 'found in the memo'], ['brute', 'computed'], ['w1', 'in the first four generations'], ['w2', 'in the last four'], ['cells', 'cells stepped: 256 × 4 a window'],
          ['got', 'cells that gave: 64 a window'], 'The engine', ['us', 'the step took'], ['reg', 'a window', 'one register of 256 bits a plane']]);
        // the first window enlarged: another window every step, so nothing glows for having changed; it and what it gave are lit
        const one = V.iconCells(16, 16, 15, { changed: false }), res = V.iconCells(8, 8, 15, { changed: false }), planes = V.canvas(5 * (16 * 5 + 10), 16 * 5), a = new Uint8Array(256), b = new Uint8Array(64), which = cap('');
        const L = V.wide(body, [kv], [], [V.terms([TERMS.floor, TERMS.window, TERMS.memo, TERMS.wave]),
          el('div', null, [V.h('The first of them, enlarged'), which, one.c, cap('its five bit-planes: 16 rows of 16 bits each, one register a plane'), planes, cap('what its four generations give: its middle 8 × 8'), res.c], { style: 'display:grid;gap:8px' })], 320, 460);
        const m = mosaic(env, L.mw, 1150, 3, true), n = cap('');
        L.M.append(n, m.e);
        const on = V.css('--c-ink'), off = 'rgba(108,141,224,.2)';
        return () => {
          const k = m.set(), B = brutes(env), t = env.table(4);
          V.txt(n, `every window the last step computed: at the left its 16 × 16 cells as read, at the right the 8 × 8 its four generations gave · three pixels a cell${k > m.cap ? ` · the first ${m.cap} of ${N(k)}` : ''}`);
          kv.put.g(N(env.g)); kv.put.asked(N(t.hit + t.brute)); kv.put.found(N(t.hit)); kv.put.brute(N(t.brute)); kv.put.w1(N(B.filter(x => x[0] === 1).length)); kv.put.w2(N(B.filter(x => x[0] === 2).length));
          kv.put.cells(N(t.brute * 1024)); kv.put.got(N(t.brute * 64)); kv.put.us(V.time(env.row.us_step));
          if (!B.length) return;
          const [wv, cx, cy] = B[0], src = wv === 1 ? env.c0 : env.c4, dst = wv === 1 ? env.c4 : env.c8;
          for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) a[y * 16 + x] = src[(cy - 8 + y) * env.FW + cx - 8 + x];
          for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) b[y * 8 + x] = dst[(cy - 4 + y) * env.FW + cx - 4 + x];
          one.draw(a, GRID); res.draw(b, GRID); for (let i = 0; i < 256; i++) one.lit(i, a[i] ? 128 : 0); for (let i = 0; i < 64; i++) res.lit(i, b[i] ? 128 : 0);
          V.txt(which, `x ${cx - 8 + env.fx} to ${cx + 7 + env.fx}, y ${cy - 8 + env.fy} to ${cy + 7 + env.fy} · the ${wv === 1 ? 'first' : 'last'} four generations`);
          const c = planes.ctx; c.clearRect(0, 0, planes.width, planes.height);
          for (let p = 0; p < 5; p++) for (let i = 0; i < 256; i++) { c.fillStyle = a[i] >> p & 1 ? on : off; c.fillRect(p * 90 + (i % 16) * 5, ((i / 16) | 0) * 5, 4, 4); }
        };
      },
    },
  });
}
})();
