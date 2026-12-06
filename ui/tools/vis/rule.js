/* GHL: the rule as a circuit, as visuals. Copied to ui/mock/vis by ui/tools/mock_vis.py: edit ui/tools/vis/rule.js.
   Built on the paper's figure of the rule's forms (research/tools/fig_rule.py): the paths of a branching kernel, the
   loads of a lookup table, the gate network lit by one word of 32 cells; and on the network of the main window's
   mockup (ui/tools/mock_main.py). Every picture here is of the word under the cursor, in the generation shown. */
'use strict';
(() => {
const V = window.V, { el, sv, n: N, row, col, cap, tag } = V;
const OP = ['not', 'and', 'or', 'xor'], GRID = '#1B3550';
const lvl = c => c === 0 ? 0 : 1 + Math.min(3, (c - 1) >> 3);
const hot = () => V.css('--c-hot');
const TERMS = {
  word: ['Word', 'Thirty-two cells of one row, kept as one machine word a bit-plane: the engines step a word at once.'],
  plane: ['Bit-plane', 'One bit of every cell\'s state. A rule of 32 states has five planes; plane 0 is the lowest bit.'],
  network: ['Gate network', 'The rule compiled to AND, OR, XOR and NOT of the planes of a cell and its four neighbours. Evaluated on words, one pass computes 32 cells.'],
  gate: ['Gate', 'One AND, OR, XOR or NOT. Its output is a word: bit i is its value for cell i.'],
  level: ['Level', 'How many gates a signal has passed since the inputs. The deepest output of this network is at level 80.'],
  neighbours: ['Neighbourhood', 'The cell and the four cells that touch its sides: north, east, south and west, N, E, S and W in the drawing (von Neumann\'s).'],
  generation: ['Generation', 'One application of the rule to every cell at once.'],
};
const where = env => `the word at x ${env.word.x} to ${env.word.x + 31}, y ${env.word.y}`;
const mine = (env, every) => `${every} · ${V.time(env.ms * 1000)} in this page`;

/* a state as Golly draws it, with its number */
function chip(s, size = 15, more) {
  const c = el('canvas', 'v-px', null, { width: size, height: size, style: `width:${size}px;height:${size}px;background:#000;outline:1px solid ${GRID}` });
  if (s) c.getContext('2d').drawImage(V.icons[size], (s - 1) * size, 0, size, size, 0, 0, size, size);
  return el('span', 'v-key', [c, el('b', null, String(s)), more]);
}
/* the word's cells with `up` rows above and below, now and one generation on; changed cells are framed. Light: a cell
   that changed since the last generation glows by itself; a cell that changes, the one that is framed, glows at the peak
   in the colour it takes; with rows around it, the word itself is lit */
function wordCells(env, size, up) {
  const h = 2 * up + 1, now = V.iconCells(32, h, size), nxt = V.iconCells(32, h, size), a = new Uint8Array(32 * h), b = new Uint8Array(32 * h);
  return { now, nxt, a, b, h, set() {
    env.sim.read(env.word.q * 32, env.word.r - up, 32, h, a); env.sim.other(env.word.q * 32, env.word.r - up, 32, h, b);
    now.draw(a, GRID); nxt.draw(b, GRID);
    let ch = 0;
    for (let i = 0; i < 32 * h; i++) {
      const y = (i / 32) | 0, word = up && y === up ? 128 : 0;
      if (a[i] !== b[i]) { nxt.frame(i % 32, y, hot()); if (y === up) ch++; nxt.lit(i, 255); } else nxt.lit(i, word);
      now.lit(i, word);
    }
    return ch;
  } };
}
/* white points at the peak as one path, however many (one mask for all): put([[x, y], …]) */
const sparks = r => {
  const p = sv('path', { class: 'v-spark', 'data-lit': 'spark' });
  p.put = pts => { let d = ''; for (const [x, y] of pts) d += circle(x, y, r); if (p.getAttribute('d') !== d) p.setAttribute('d', d); };
  return p;
};
/* the light of a row of 32 squares `q` apart, each sw x sh, into a canvas's light drawn with 'lighter' (V.canvas): the bits
   of `lit` lit, those of `nw` (turned on) flashing at the peak and falling back, as a cell that changed does */
const lightBits = (l, x, y, q, sw, sh, lit, nw) => {
  if (lit) { l.fillStyle = V.LIT.lit; for (let i = 0; i < 32; i++) if (lit >>> i & 1) l.fillRect(x + i * q, y, sw, sh); }
  if (nw) { l.fillStyle = V.LIT.flash; for (let i = 0; i < 32; i++) if (nw >>> i & 1) l.fillRect(x + i * q, y, sw, sh); }
};
const rowNames = (env, up, pitch, pad = 0) => el('div', 'k-cap v-num', Array.from({ length: 2 * up + 1 }, (_, k) =>
  el('div', k === up ? null : 'k-dim', pitch >= 12 || k === up ? 'y ' + (env.word.y - up + k) : '', { style: `height:${pitch}px;line-height:${pitch}px;text-align:right` })), { style: `padding-top:${pad}px;width:38px` });
/* a row of 32 small squares, lit where a word's bit is one. `light`: on a display in HDR, the ones of a row put with `lit`
   are lit, and a bit that turned on since `before`, the word in the generation before (null: none), flashes at the peak */
function bitsCanvas(rows, q, gap = 1, light) {
  const c = V.canvas(32 * q, rows * (q + gap) - gap, null, light ? { light: true, fall: true } : {}), on = V.css('--c-ink'), off = 'rgba(108,141,224,.22)';
  if (light) c.lit.globalCompositeOperation = 'lighter';
  c.put = (r, word, lit, before = null) => {
    // a bit that turned on is white, a shade off the ink, so that its flash at the peak is white: 1000 nits
    const y = r * (q + gap), sh = q - (gap ? 0 : 1), nw = light && before != null ? (word & ~before) >>> 0 : 0;
    c.ctx.clearRect(0, y, c.width, q); for (let i = 0; i < 32; i++) { c.ctx.fillStyle = nw >>> i & 1 ? '#fff' : word >>> i & 1 ? on : off; c.ctx.fillRect(i * q, y, q - 1, sh); }
    if (light) { c.lit.clearRect(0, y, c.width, q); lightBits(c.lit, 0, y, q, q - 1, sh, lit ? word : 0, nw); }
  };
  c.wipe = () => c.ctx.clearRect(0, 0, c.width, c.height);
  return c;
}

// ---- the network's drawing, lit ----------------------------------------------------------------------------------------------
/* The drawing of the main window's mockup (ui/tools/mock_main.py, circuit()), alive: the same layout with the same least
   distances, the same classes for a wire and a gate, the same shapes, the same rows of squares a bit-plane and the same
   brackets; `L.u` scales all of it, and at 1 it is that drawing point for point.
   `key`: the layout of the step. `o.bits`: the rows of planes at its sides show the word's bits; else a bar of a share.
   `o.rows`: above the graph, the word now and the word it becomes, a square a cell. */
const GATE = {
  and: (x, y, b) => circle(x, y, 2.5 * b), not: (x, y, b) => circle(x, y, 1.5 * b),
  or: (x, y, b) => { const r = 2.2 * b; return `M${(x - r).toFixed(1)},${(y - r).toFixed(1)}h${(2 * r).toFixed(1)}v${(2 * r).toFixed(1)}h${(-2 * r).toFixed(1)}z`; },
  xor: (x, y, b) => { const r = (3.2 * b).toFixed(1); return `M${x.toFixed(1)},${(y - r).toFixed(1)}l${r},${r}l-${r},${r}l-${r},-${r}z`; },
};
function circle(x, y, r) { r = r.toFixed(1); return `M${(x - r).toFixed(1)},${y.toFixed(1)}a${r},${r} 0 1,0 ${2 * r},0a${r},${r} 0 1,0 ${-2 * r},0z`; }
const INK = (x, y, s, size = 10, anchor, fill = '--c-ink2') => sv('text', { x, y, 'text-anchor': anchor, style: `font:600 ${size}px var(--c-font);fill:var(${fill})` }, s);
function netDraw(env, key, o = {}) {
  const hold = o.hold || 3, bits = o.bits !== false, L = V.packs.net.j[key], net = env.net, nin = net.n_in, ns = nin + net.gates.length, u = L.u, q = L.q, mat = 32 * q, full = key === '4', small = u < 1;
  const svg = sv('svg', { viewBox: `0 0 ${L.w} ${L.h}` });
  const st = el('div', 'k-stage', svg, { style: `width:${L.w}px;height:${L.h}px` });
  // the wires: a curve a segment, in five paths by how lit
  const nW = L.wires.length / 5, curve = new Array(nW), wsig = new Int32Array(nW);
  for (let i = 0; i < nW; i++) {
    const [s, xa, ya, xb, yb] = L.wires.slice(5 * i, 5 * i + 5), m = (xb - xa) / 2;
    curve[i] = `M${xa},${ya}C${(xa + m).toFixed(1)},${ya} ${(xb - m).toFixed(1)},${yb} ${xb},${yb}`; wsig[i] = s;
  }
  const sw = small ? .75 : u > 1 ? 1.4 : 1;
  /* Light, on a display in HDR, is spent on the wires that move: a wire whose shade changed in the last `hold` moves of
     the values (drawn in another band than before; a generation of the word, a count of a share) glows at 1000 nits,
     white, in all four of its paths (a path's light is weighed by its own opacity, so the shades stay), and its gate at
     the peak in its own colour. Every other wire is drawn at under half its shade's strength and is not lit: lit by
     its shade alone, a wire that is one all the while was hardly darker than one that changed. About half the signals
     change their word with every generation, a tenth of them their shade: in the word 45 to 59 of some 320 wires that
     carry a one have changed it in the last three generations, in a share 0 to 7 at a count. The rows of bits are not
     lit. */
  const wst = k => (k && k < 4 ? `stroke-opacity:${[0, .35, .55, .8][k]};` : '') + (sw !== 1 ? `stroke-width:${((k ? .9 : .6) * sw).toFixed(2)}` : '') || null;
  // a wire that carries a one and has not moved: its shade at under half the strength
  const still = k => k ? `stroke-opacity:${[0, .15, .24, .34, .42][k]};` + (sw !== 1 ? `stroke-width:${(.9 * sw).toFixed(2)}` : '') : wst(0);
  const wp = [0, 1, 2, 3, 4].map(k => sv('path', { class: 'k-c-link' + (k ? ' is-on' : ''), style: still(k) }));
  const wn = [0, 1, 2, 3, 4].map(k => k ? sv('path', { class: 'k-c-link is-on', style: wst(k), 'data-lit': 'spark' }) : null);
  const frag = net.gates.map(([op], j) => GATE[OP[op]](L.pos[nin + j][0], L.pos[nin + j][1], u));
  const gst = k => k ? `fill-opacity:${[0, .45, .65, .85, 1][k]}` : null;
  const gp = [0, 1, 2, 3, 4].map(k => sv('path', { class: 'k-c-node' + (k ? ' is-on' : ''), style: gst(k) }));
  const gn = [0, 1, 2, 3, 4].map(k => k ? sv('path', { class: 'k-c-node is-on', style: gst(k), 'data-lit': 'peak' }) : null);
  svg.append(...[0, 1, 2, 3, 4].flatMap(k => [wp[k], wn[k]]).filter(Boolean), ...[0, 1, 2, 3, 4].flatMap(k => [gp[k], gn[k]]).filter(Boolean));
  /* the values as they were when they last moved, the shade each was drawn in then, how many moves ago that shade last
     changed, and whether it glows: a signal that carries a one now and changed its shade in the last `hold` moves.
     Weighed with every generation of the run, drawn or not (V.noted), from the first draw on, since a panel that had
     been away would otherwise be compared with the generation it last drew; a generation in which no value moved (a
     share is counted every few) is no move. `side` and `level` are of the run alone (the word's signals, or their
     counts), so they can be asked here */
  const cur = new Float64Array(ns), shade = new Int8Array(ns), age = new Uint8Array(ns).fill(255), nu = new Uint8Array(ns);
  let sideOf = null, levelOf = null;
  V.noted(env, () => {
    if (!sideOf) return;
    let moved = false;
    for (let i = 0; i < ns && !moved; i++) if (sideOf(i) !== cur[i]) moved = true;
    if (!moved) return;
    for (let i = 0; i < ns; i++) {
      const k = levelOf(i);
      age[i] = k !== shade[i] ? 0 : Math.min(255, age[i] + 1);
      nu[i] = k && age[i] < hold ? 1 : 0; shade[i] = k; cur[i] = sideOf(i);
    }
  });
  let seen = false;
  /* the rows of planes: a square a cell of the word, in ink where the plane's bit is one; in a share, a bar the share */
  const hh = 2.5 * u, f1 = v => v.toFixed(1);
  const squares = (x, y) => { const a = []; for (let i = 0; i < 32; i++) a.push(`M${f1(x + i * q)},${f1(y - hh)}h${q - 1}v${f1(2 * hh)}h${1 - q}z`); return a; };
  const bar = (x, y, w) => w > 0 ? `M${f1(x)},${f1(y - hh)}h${f1(w)}v${f1(2 * hh)}h${f1(-w)}z` : '';
  const rin = L.in_y.map(y => squares(L.mx, y)), rout = L.out_y.map(y => squares(L.ox, y));
  const offP = sv('path', { style: 'fill:var(--k-chrome);fill-opacity:.4' }), onP = sv('path', { style: 'fill:var(--c-ink)' });
  svg.append(offP, onP);
  // what is named: the inputs by the cell they come from, the outputs
  ['cell', 'N', 'E', 'S', 'W'].forEach((lab, g) => {
    const y0 = L.in_y[g * 5], y1 = L.in_y[g * 5 + 4], bx = L.mx - (full ? 34 : 6);
    svg.append(sv('path', { class: 'k-g-tick', d: `M${bx},${f1(y0 - hh)}h-3V${f1(y1 + hh)}h3` }), INK(bx - 8, (y0 + y1) / 2 + 3.5, lab, full ? 12 : 10, 'end'));
    if (full) for (let k = 0; k < 5; k++) svg.append(INK(L.mx - 8, L.in_y[g * 5 + k] + 3.5, net.names[g * 5 + k], 10, 'end', '--c-ink3'));
  });
  svg.append(INK(L.ox, Math.min(...L.out_y) - (small ? 8 : 12 * Math.min(u, 1.4)), small ? 'the cell, next' : 'the cell, next: a row a bit-plane', full ? 12 : 10));
  if (full) {
    for (let k = 0; k < 5; k++) svg.append(INK(L.ox + mat + 8, L.out_y[k] + 3.5, 'o' + k, 10, null, '--c-ink3'));
    // the levels, under the graph
    const xs = {};
    net.gates.forEach((_, j) => { const l = net.level[nin + j]; if (xs[l] == null) xs[l] = L.pos[nin + j][0]; });
    let d = '';
    for (const l of [1, 10, 20, 30, 40, 50, 60, 70, 80]) if (xs[l] != null) { d += `M${xs[l]},${L.bottom + 8}v5`; svg.append(INK(xs[l], L.bottom + 25, String(l), 10, 'middle', '--c-ink3')); }
    svg.append(sv('path', { class: 'k-g-tick', d }), INK(L.gx1, L.bottom + 40, 'level: the gates a signal has passed since the inputs', 10, 'end', '--c-ink3'));
  }
  // above the graph: the gates' shapes named, and the word, enlarged, with the word it becomes
  const rq = small ? 6 : 9, ry = small ? 5 : 4, rowX = L.ox + mat - 32 * rq + 1, cells = [[], []], was = [new Int16Array(32).fill(-1), new Int16Array(32).fill(-1)], ov = [];
  if (!full) {
    const big = small ? 1.1 : 1.4, pitch = small ? 44 : 52, yc = ry + rq + 5;
    OP.slice(1).concat(OP[0]).forEach((op, k) => {
      const x = L.gx0 + 6 + k * pitch;
      svg.append(sv('path', { class: 'k-c-node is-on', d: GATE[op](x, yc, big) }), INK(x + (small ? 8 : 10), yc + (small ? 3.5 : 4.5), op, small ? 10 : 12));
    });
    if (o.rows !== false) ['now', 'next'].forEach((lab, j) => {
      const y = ry + (rq + 5) * j;
      svg.append(INK(rowX - 10, y + rq - 1.5, lab, 10, 'end'));
      for (let i = 0; i < 32; i++) { const r = sv('rect', { x: rowX + i * rq, y, width: rq - 1, height: rq - 1, style: 'stroke:var(--k-chrome);stroke-width:.5' }); cells[j].push(r); svg.append(r); }
      /* a cell of the next word that changes glows at the peak in its colour: a square of that colour inside its line (the
         line would give the light its own colour), unseen on any other display */
      if (j) for (let i = 0; i < 32; i++) { const r = sv('rect', { x: rowX + i * rq + .25, y: y + .25, width: rq - 1.5, height: rq - 1.5 }); ov.push(r); svg.append(r); }
    });
  }
  return { e: st, L,
    /* level(i) → 0..4 for signal i; side(i) the signal's word, or its share */
    set(level, side) {
      // what changed its shade is weighed with every generation from here on, drawn or not (see `shade` above)
      if (!seen) { for (let i = 0; i < ns; i++) { nu[i] = 0; age[i] = 255; shade[i] = level(i); cur[i] = side(i); } seen = true; sideOf = side; levelOf = level; }
      const w = ['', '', '', '', ''], wN = ['', '', '', '', ''], g = ['', '', '', '', ''], gN = ['', '', '', '', ''];
      for (let i = 0; i < nW; i++) { const s = wsig[i], k = level(s); (nu[s] && k ? wN : w)[k] += curve[i]; }
      for (let j = 0; j < frag.length; j++) { const k = level(nin + j); (nu[nin + j] && k ? gN : g)[k] += frag[j]; }
      for (let k = 0; k < 5; k++) { wp[k].setAttribute('d', w[k]); gp[k].setAttribute('d', g[k]); if (k) { wn[k].setAttribute('d', wN[k]); gn[k].setAttribute('d', gN[k]); } }
      let on = '', off = '';
      const put = (rows, x, y, v) => {
        if (bits) for (let i = 0; i < 32; i++) { if (v >>> i & 1) on += rows[i]; else off += rows[i]; }
        else { off += bar(x, y, mat); on += bar(x, y, mat * v); }
      };
      for (let i = 0; i < nin; i++) put(rin[i], L.mx, L.in_y[i], side(i));
      for (let k = 0; k < 5; k++) put(rout[k], L.ox, L.out_y[k], side(net.out[k]));
      offP.setAttribute('d', off); onP.setAttribute('d', on);
      if (cells[0].length) {
        const rw = [env.wordRow(0), env.wordRow(0, true)];
        rw.forEach((a, j) => {
          for (let i = 0; i < 32; i++) if (was[j][i] !== a[i]) { was[j][i] = a[i]; const c = env.rgb[a[i]], f = `rgb(${c[0]},${c[1]},${c[2]})`; cells[j][i].style.fill = f; if (j) ov[i].style.fill = f; }
        });
        for (let i = 0; i < 32; i++) { const ch = rw[0][i] !== rw[1][i]; if (ch !== ov[i].hasAttribute('data-lit')) { if (ch) ov[i].setAttribute('data-lit', 'peak'); else ov[i].removeAttribute('data-lit'); } }
      }
    } };
}
const lit = names => el('div', 'v-keys', names.map((t, k) => el('span', 'v-key', [el('i', null, null, { style: `--sw:${k ? 'var(--c-hot)' : 'var(--k-chrome2)'};opacity:${[.55, .45, .65, .85, 1][k]}` }), t])));

// ---- visrule.word: the network computes the 32 cells under the cursor --------------------------------------------------------------
{
  // the word now and next; a cell that changes glows at the peak in the next one (and either flashes as it changes)
  const strips = (env, q) => { const a = V.raster(32, 1, q), b = V.raster(32, 1, q); return { a, b, set() {
    const x = env.wordRow(0), y = env.wordRow(0, true); a.cells(x, 32, 0, 0, env.pal).flush();
    for (let i = 0; i < 32; i++) b.lit(i, x[i] !== y[i] ? 255 : 0);
    b.cells(y, 32, 0, 0, env.pal).flush();
  } }; };
  const changes = env => { const a = env.wordRow(0), b = env.wordRow(0, true); let n = 0; for (let i = 0; i < 32; i++) if (a[i] !== b[i]) n++; return n; };
  const litCount = env => { const S = env.sim.S; let n = 0; for (let i = env.net.n_in; i < S.length; i++) if (S[i]) n++; return n; };
  const picture = (env, key) => {
    const D = netDraw(env, key), S = env.sim.S;
    return { D, set() { D.set(i => lvl(V.pop(S[i])), i => S[i]); } };
  };
  const LIT = ['one for no cell', '1 to 8 cells', '9 to 16', '17 to 24', '25 to 32'];
  const about = env => `${env.rule} · ${env.net.gates.length} gates · depth ${env.net.depth}`;
  V.def('visrule.word', {
    packs: ['a', 'net'], fps: 12, env: () => V.envA(), cost: env => V.costA(env, 'trace'),
    steps: {
      1(body, env) {
        const r = V.read('of 342 gates give a one for a cell'), s = strips(env, 2);
        r.words.style.maxWidth = '84px';
        body.append(row([r, el('div', null, [row([cap('now', 'k-dim'), s.a.c], 'v-mid', { style: '--g:6px;justify-content:flex-end' }), row([cap('next', 'k-dim'), s.b.c], 'v-mid', { style: '--g:6px;justify-content:flex-end' })],
          { style: 'display:grid;gap:5px;margin-left:auto;padding-bottom:4px' })], 'v-end'));
        return () => { V.txt(r.num, litCount(env)); s.set(); };
      },
      2(body, env) {
        const p = picture(env, '2'), n = cap('');
        body.append(col([p.D.e, row([cap(about(env)), n, cap('lit by how many of the 32 cells give a one', 'k-dim')], 'v-between')], null, { style: '--g:8px' }));
        return () => { p.set(); V.txt(n, `${changes(env)} of 32 cells change`); };
      },
      3(body, env) {
        const p = picture(env, '3'), n = cap('');
        body.append(col([p.D.e, row([cap(about(env)), n, lit(LIT)], 'v-between v-mid')], null, { style: '--g:10px' }));
        return () => { p.set(); V.txt(n, `${changes(env)} of 32 cells change · ${litCount(env)} of ${env.net.gates.length} gates are one for a cell`); };
      },
      4(body, env) {
        const p = picture(env, '4'), w = wordCells(env, 15, 0), S = env.sim.S, net = env.net;
        const kv = V.kv(['The word', ['g', 'generation'], ['at', 'cells', `x ${env.word.x}–${env.word.x + 31}, y ${env.word.y}`], ['chg', 'cells that change'], 'The network',
          ['gates', 'gates', N(net.gates.length)], ['in', 'inputs: 5 planes × 5 cells', net.n_in], ['depth', 'levels', net.depth], ['lit', 'gates one for a cell'], ['dark', 'gates one for no cell'],
          ['all', 'gates one for all 32'], 'By kind', ['and', 'AND, one for a cell'], ['or', 'OR'], ['xor', 'XOR'], ['not', 'NOT']]);
        const hist = V.meter(240, 90, 30, 'lit'), hl = cap('');      // its top class, the gates one for all 32, is lit
        const t = V.table(['gate', '', 'of', 'cells'], 'v-num');
        const L = V.wide(body, [kv, el('div', null, [V.h('Gates by the cells they are one for'), hist.svg, cap('none · 1–8 · 9–16 · 17–24 · 25–32 · all', 'k-dim'), hl], { style: 'display:grid;gap:8px' })],
          [row([cap('now'), w.now.c, cap('next'), w.nxt.c, el('div', null, kindKeys(env), { style: 'margin-left:auto' })], 'v-mid', { style: '--g:10px' }), p.D.e,
           row([cap(`${about(env)} · lit by how many of the 32 cells give a one`), lit(LIT)], 'v-between v-mid')],
          [V.terms([TERMS.network, TERMS.gate, TERMS.word, TERMS.plane, TERMS.level, TERMS.neighbours]), el('div', null, [V.h('The outputs and the gates before them'), t], { style: 'display:grid;gap:8px' })]);
        const sq = () => bitsCanvas(1, 3, 0);
        const shown = [...net.out, ...net.out.flatMap(o => net.gates[o - net.n_in].slice(1))].filter((v, i, a) => a.indexOf(v) === i).slice(0, 15);
        const cells = shown.map(sq);
        return () => {
          p.set(); const ch = w.set(); let lit_ = 0, all = 0; const by = [0, 0, 0, 0], h = [0, 0, 0, 0, 0, 0];
          for (let j = 0; j < net.gates.length; j++) { const c = V.pop(S[net.n_in + j]); if (c) { lit_++; by[net.gates[j][0]]++; } if (c === 32) all++; h[c === 32 ? 5 : lvl(c)]++; }
          kv.put.g(N(env.g)); kv.put.chg(`${ch} of 32`); kv.put.lit(lit_); kv.put.dark(net.gates.length - lit_); kv.put.all(all);
          OP.forEach((k, i) => kv.put[k](`${by[i]} of ${net.counts[k]}`));
          hist.set(h, Math.max(...h)); V.txt(hl, h.join(' · '));
          t.fill(shown.map((i, k) => { cells[k].put(0, S[i]); const g = i >= net.n_in ? net.gates[i - net.n_in] : null;
            return [(net.out.includes(i) ? 'o' + net.out.indexOf(i) + ' = ' : '') + net.names[i], g ? OP[g[0]] : 'input', g ? (g[0] ? net.names[g[1]] + ', ' + net.names[g[2]] : net.names[g[1]]) : '', V.td(cells[k])]; }));
        };
      },
    },
  });
}
function kindKeys(env) {
  const c = env.net.counts;
  return el('div', 'v-keys', OP.slice(1).concat(OP[0]).map(op => el('span', 'v-key', [sv('svg', { width: 12, height: 12, viewBox: '-6 -6 12 12' }, sv('path', { class: 'k-c-node is-on', d: GATE[op](0, 0, 1.4) })), `${op} ${c[op]}`])));
}

// ---- visrule.rows: every signal's value for the 32 cells, a row a signal ---------------------------------------------------------
{
  /* the rows: the 25 inputs, the 342 gates in the order they are evaluated, then the five outputs again */
  const order = env => { const o = []; for (let i = 0; i < env.net.names.length; i++) o.push(i); return o.concat(env.net.out); };
  /* Light: the outputs' ones are lit; a square that turned on in this generation flashes at the peak, as a cell that
     changed does; a spark sits on each bit the network sets, one in an output where the cell's own plane is zero */
  const flips = (S, net, k) => (S[net.out[k]] & ~S[k]) >>> 0;
  const blocks = (env, q, nb, h) => {
    const ord = order(env), per = Math.ceil(ord.length / nb), S = env.sim.S, w = 32 * q, gap = q >= 4 ? 44 : 26;
    const cv = V.canvas(nb * w + (nb - 1) * gap, per * q, null, { light: true, fall: true }), st = V.stage(cv.width, cv.height + (h ? 30 : 0), [cv]);
    const on = V.css('--c-ink'), off = 'rgba(108,141,224,.16)', warm = V.css('--c-hot');
    const svg = sv('svg', { width: cv.width, height: cv.height + 30 }), sp = sparks(1.6);
    cv.lit.globalCompositeOperation = 'lighter';
    svg.append(sp); st.append(svg);
    for (let b = 0; b < nb; b++) {
      const x = b * (w + gap), a = b * per, z = Math.min(ord.length, a + per) - 1;
      if (h) {
        svg.append(sv('text', { class: 'k-cap', x, y: cv.height + 12 }, 'cell 0'), sv('text', { class: 'k-cap', x: x + w, y: cv.height + 12, 'text-anchor': 'end' }, '31'),
          sv('text', { class: 'k-tag', x, y: cv.height + 26 }, q < 4 ? (a < 25 ? `in · 1–${z - 24}` : z >= ord.length - 5 ? `${a - 24}–342 · out` : `${a - 24}–${z - 24}`)
            : a < 25 ? `inputs, then gates 1–${z - 24}` : z >= ord.length - 5 ? `gates ${a - 24}–342, then the outputs` : `gates ${a - 24}–${z - 24}`));
      }
    }
    return { e: st, set() {
      const c = cv.ctx, l = cv.lit, sq = q > 2 ? q - 1 : q, pts = [];
      c.clearRect(0, 0, cv.width, cv.height); l.clearRect(0, 0, cv.width, cv.height);
      ord.forEach((s, r) => {
        const b = (r / per) | 0, x = b * (w + gap), y = (r % per) * q, v = S[s], out = r >= ord.length - 5, nw = env.S0 ? (v & ~env.S0[s]) >>> 0 : 0;
        for (let i = 0; i < 32; i++) { c.fillStyle = v >>> i & 1 ? (out ? warm : nw >>> i & 1 ? '#fff' : on) : off; c.fillRect(x + i * q, y, sq, sq); }
        if (q > 2 && s < 25 && r < 25) { c.fillStyle = 'rgba(69,186,203,.9)'; c.fillRect(x - 4, y, 2, q - 1); }
        lightBits(l, x, y, q, sq, sq, out ? v : 0, nw);
        if (out) { const t = flips(S, env.net, r - ord.length + 5); for (let i = 0; i < 32; i++) if (t >>> i & 1) pts.push([x + i * q + sq / 2, y + sq / 2]); }
      });
      sp.put(pts);
    } };
  };
  const total = env => { let n = 0; for (const v of env.sim.S) n += V.pop(v); return n; };
  V.def('visrule.rows', {
    packs: ['a'], fps: 12, env: () => V.envA(), cost: env => V.costA(env, 'trace'),
    steps: {
      1(body, env, s) {
        // a bar a cell of the word, not a sample of time: the bars of the cells that change in this generation are sparks
        const H = s.bh - 4, r = V.read('of 367 signals give a one'), m = V.meter(96, H, 3, null), chg = sv('path', { class: 'k-c-bar is-now', 'data-lit': 'spark' });
        m.svg.append(chg);
        r.words.style.maxWidth = '78px';
        body.append(row([r, el('div', null, m.svg, { style: 'margin-left:auto' })], 'v-end'));
        return () => { const S = env.sim.S; let n = 0; for (const v of S) if (v) n++; V.txt(r.num, n);
          const per = []; for (let i = 0; i < 32; i++) { let k = 0; for (const v of S) k += v >>> i & 1; per.push(k); } m.set(per, 367);
          const a = env.wordRow(0), b = env.wordRow(0, true); let d = '';
          for (let i = 0; i < 32; i++) if (a[i] !== b[i]) { const hh = Math.max(1, Math.round(per[i] / 367 * H)); d += `M${i * 3},${H - hh}h2v${hh}h-2z`; }
          chg.setAttribute('d', d); };
      },
      2(body, env) {
        const b = blocks(env, 2, 4, true), n = cap('');
        body.append(col([n, b.e, V.keys([['var(--c-ink)', 'one for that cell'], ['var(--c-hot)', 'the outputs: the cell, next']])], null, { style: '--g:8px' }));
        return () => { b.set(); V.txt(n, `${N(total(env))} of ${N(367 * 32)} squares lit · a row a signal · under a block: the gates in it`); };
      },
      3(body, env) {
        const b = blocks(env, 4, 4, true), n = cap('');
        body.append(col([row([n, V.keys([['var(--c-ink)', 'one for that cell'], ['var(--c-hot)', 'the outputs: the cell, next'], ['var(--c-cool)', 'an input']])], 'v-between'), b.e], null, { style: '--g:10px' }));
        return () => { b.set(); V.txt(n, `${N(total(env))} of ${N(367 * 32)} squares lit · ${where(env)}`); };
      },
      4(body, env) {
        const net = env.net, S = env.sim.S, per = 62, cw = 284, q = 3, rh = 18, ncol = Math.ceil(net.names.length / per);
        const kv = V.kv(['The word', ['g', 'generation'], ['at', 'cells', `x ${env.word.x}–${env.word.x + 31}, y ${env.word.y}`], 'Its signals', ['n', 'signals', net.names.length], ['lit', 'one for a cell'],
          ['sq', 'squares lit'], ['share', 'of all squares'], ['busy', 'the cell with most ones'], ['idle', 'the cell with fewest']]);
        const L = V.wide(body, [kv, V.keys([['var(--c-ink)', 'one for that cell'], ['var(--c-hot)', 'an output']])], [], [V.terms([TERMS.gate, TERMS.word, TERMS.plane, TERMS.level, TERMS.network]),
          el('p', 'k-body', ['A row: the signal\'s name, how it is made, its value for the word\'s 32 cells (cell 0 at the left) and for how many of them it is one. The signals stand in the order the engine evaluates them: ',
            'the 25 inputs first (c, n, e, s, w: the cell and its neighbours, 0 to 4: the plane).'], { style: 'margin:0' })], 260, 300);
        const cv = V.canvas(ncol * cw, per * rh, null, { light: true, fall: true }), sp = sparks(1.6), st = V.stage(ncol * cw, per * rh, [cv, sv('svg', { width: ncol * cw, height: per * rh }, sp)]), cnt = [];
        cv.lit.globalCompositeOperation = 'lighter';
        net.names.forEach((nm, i) => {
          const c = (i / per) | 0, r = i % per, g = i >= net.n_in ? net.gates[i - net.n_in] : null, x = c * cw, y = r * rh, o = net.out.indexOf(i);
          const e = el('div', 'k-cap v-abs v-nowrap', [el('b', o >= 0 ? 'k-warm' : null, nm, { style: 'display:inline-block;width:44px;color:' + (o >= 0 ? '' : 'var(--c-ink)') }),
            el('span', 'k-dim', g ? OP[g[0]] + ' ' + (g[0] ? net.names[g[1]] + ' ' + net.names[g[2]] : net.names[g[1]]) : 'input')], { style: `left:${x}px;top:${y + 3}px` });
          const k = el('div', 'k-cap v-abs v-num', '', { style: `left:${x + 140 + 32 * q + 6}px;top:${y + 3}px;width:18px;text-align:right` });
          st.append(e, k); cnt.push(k);
        });
        L.M.append(st);
        const on = V.css('--c-ink'), off = 'rgba(108,141,224,.16)', warm = V.css('--c-hot'), was = new Int32Array(net.names.length).fill(-1);
        return () => {
          const c = cv.ctx, l = cv.lit, pts = []; let lit_ = 0, sq = 0; const perCell = new Array(32).fill(0);
          c.clearRect(0, 0, cv.width, cv.height); l.clearRect(0, 0, cv.width, cv.height);
          for (let i = 0; i < S.length; i++) {
            const x = ((i / per) | 0) * cw + 140, y = (i % per) * rh + 4, v = S[i], k = net.out.indexOf(i), out = k >= 0, p = V.pop(v);
            const nw = env.S0 ? (v & ~env.S0[i]) >>> 0 : 0;     // a bit that turned on: white, as in the smaller steps
            for (let b = 0; b < 32; b++) { const one = v >>> b & 1; c.fillStyle = one ? (out ? warm : nw >>> b & 1 ? '#fff' : on) : off; c.fillRect(x + b * q, y, q - 1, 9); if (one) perCell[b]++; }
            // light as in the smaller steps: the outputs' ones lit, what turned on flashing, a spark on a bit the network sets
            lightBits(l, x, y, q, q - 1, 9, out ? v : 0, nw);
            if (out) { const t = flips(S, net, k); for (let b = 0; b < 32; b++) if (t >>> b & 1) pts.push([x + b * q + (q - 1) / 2, y + 4.5]); }
            if (p !== was[i]) { V.txt(cnt[i], p); was[i] = p; }
            if (v) lit_++; sq += p;
          }
          sp.put(pts);
          kv.put.g(N(env.g)); kv.put.lit(lit_); kv.put.sq(N(sq)); kv.put.share(V.pct(sq, S.length * 32));
          const hi = perCell.indexOf(Math.max(...perCell)), lo = perCell.indexOf(Math.min(...perCell));
          kv.put.busy(`cell ${hi}: ${perCell[hi]}`); kv.put.idle(`cell ${lo}: ${perCell[lo]}`);
        };
      },
    },
  });
}

// ---- visrule.cells: the word's cells with the rows around it, now and one generation on -------------------------------------------
{
  const present = (w) => [...new Set([...w.a, ...w.b])].filter(Boolean).sort((x, y) => x - y);
  /* every state the rule has, each in its place and lit where it is among the cells shown: a list of only those
     present would reflow as they come and go */
  const legend = (cols, w) => {
    const chips = []; for (let s = 1; s < 32; s++) chips.push(chip(s, 15));
    const e = el('div', null, chips, { style: `display:grid;grid-template-columns:repeat(${cols},${w}px);gap:4px 0` });
    e.set = st => { const on = new Set(st); chips.forEach((c, i) => { const o = on.has(i + 1) ? '1' : '.28'; if (c.style.opacity !== o) c.style.opacity = o; }); };
    return e;
  };
  const block = (env, w, up, lab) => row([rowNames(env, up, w.now.pitch), el('div', null, [w.now.c, cap(lab[0], 'k-dim'), el('div', null, null, { style: 'height:4px' }), w.nxt.c, cap(lab[1], 'k-dim')], { style: 'display:grid;gap:3px' })], null, { style: '--g:8px' });
  V.def('visrule.cells', {
    packs: ['a', 'icons'], fps: 12, env: () => V.envA(), cost: env => V.costA(env, 'planes'),
    steps: {
      1(body, env) {
        const w = wordCells(env, 7, 0), n = cap('');
        body.append(col([w.now.c, w.nxt.c, n], null, { style: '--g:4px' }));
        return () => { const ch = w.set(); V.txt(n, `the word and its next generation · ${ch} of 32 cells change`); };
      },
      2(body, env) {
        const w = wordCells(env, 7, 1), lg = legend(11, 34);
        body.append(col([block(env, w, 1, ['the word and the rows beside it', 'one generation on · framed: a cell that changes']), el('div', null, [tag('the states · lit: among these cells'), lg], { style: 'display:grid;gap:6px' })], null, { style: '--g:10px' }));
        return () => { w.set(); lg.set(present(w)); };
      },
      3(body, env) {
        const w = wordCells(env, 15, 1), lg = legend(4, 36), n = cap('');
        const ticks = el('div', 'k-cap v-num', [0, 8, 16, 24, 31].map(i => el('span', 'v-abs', 'x ' + (env.word.x + i), { style: `left:${46 + i * 16}px` })), { style: 'position:relative;height:13px' });
        body.append(col([ticks, row([block(env, w, 1, ['generation now: the word, between the rows above and below', 'one generation on · framed: a cell that changes']),
          el('div', null, [tag('the states · lit: in these rows'), lg], { style: 'display:grid;gap:8px;align-content:start' })], null, { style: '--g:20px' }), n], null, { style: '--g:6px' }));
        return () => { const ch = w.set(); lg.set(present(w)); V.txt(n, `${ch} of the word's 32 cells change in this generation · a state is drawn as Golly draws it, with the icons of Hutton32b.rule`); };
      },
      4(body, env) {
        const w = wordCells(env, 31, 5), up = 5, p = 32, lg = el('div', 'v-keys', null, { style: 'gap:6px 10px' });
        const kv = V.kv(['The word', ['g', 'generation'], ['at', 'cells', `x ${env.word.x}–${env.word.x + 31}, y ${env.word.y}`], ['live', 'live cells'], ['st', 'distinct states'], ['chg', 'cells that change'],
          ['same', 'cells that stay'], 'The rows beside it', ['up', 'changes in the row above'], ['dn', 'changes in the row below']]);
        const names = ['x', 'state', 'north', 'east', 'south', 'west', 'next'];
        const grid = el('div', 'k-cap v-num', null, { style: `display:grid;grid-template-columns:38px repeat(32,${p}px);gap:3px 0;text-align:center;margin-left:8px` });
        const cellsEl = names.map(nm => { const r = [el('div', 'k-dim', nm, { style: 'text-align:right;padding-right:8px' })]; for (let i = 0; i < 32; i++) r.push(el('div', null, '')); grid.append(...r); return r; });
        const L = V.wide(body, [kv, el('div', null, [V.h('The 32 states'), lg, cap('lit: present in the rows shown', 'k-dim')], { style: 'display:grid;gap:8px' })],
          [row([rowNames(env, up, p), el('div', null, [w.now.c, cap('generation now: the word in the middle row, five rows above and below'), el('div', null, null, { style: 'height:10px' }), w.nxt.c, cap('one generation on · framed: a cell that changes')], { style: 'display:grid;gap:4px' })], null, { style: '--g:8px' }),
            el('div', null, [V.h('The word, cell by cell: what the rule reads and what it gives'), grid], { style: 'display:grid;gap:10px;margin-top:10px' })],
          [V.terms([TERMS.word, TERMS.neighbours, TERMS.generation, ['State', 'A cell is in one of the rule\'s 32 states; state 0 is the empty cell. A state is drawn as Golly draws it at this zoom.']])]);
        const chips = []; for (let s = 1; s < 32; s++) { const c = chip(s, 15); chips.push(c); lg.append(c); }
        return () => {
          const ch = w.set(), a = w.a, b = w.b, o = up * 32, here = new Set([...a, ...b]);
          let live = 0, upc = 0, dn = 0; const st = new Set();
          for (let i = 0; i < 32; i++) {
            const v = [env.word.x + i, a[o + i], a[o - 32 + i], i < 31 ? a[o + i + 1] : env.sim.read(env.word.q * 32 + 32, env.word.r, 1, 1, new Uint8Array(1))[0], a[o + 32 + i],
              i ? a[o + i - 1] : env.sim.read(env.word.q * 32 - 1, env.word.r, 1, 1, new Uint8Array(1))[0], b[o + i]];
            v.forEach((x, k) => { const e = cellsEl[k][i + 1], t = k === 0 ? (i % 4 === 0 || i === 31 ? String(x) : '·') : String(x); if (e.textContent !== t) V.txt(e, t); });
            cellsEl[6][i + 1].className = v[6] !== v[1] ? 'k-warm' : ''; cellsEl[1][i + 1].style.color = 'var(--c-ink)';
            if (a[o + i]) { live++; st.add(a[o + i]); }
            if (a[o - 32 + i] !== b[o - 32 + i]) upc++; if (a[o + 32 + i] !== b[o + 32 + i]) dn++;
          }
          chips.forEach((c, i) => { c.style.opacity = here.has(i + 1) ? 1 : .28; });
          kv.put.g(N(env.g)); kv.put.live(`${live} of 32`); kv.put.st(st.size); kv.put.chg(ch); kv.put.same(32 - ch); kv.put.up(upc); kv.put.dn(dn);
        };
      },
    },
  });
}

// ---- visrule.planes: the word as its bit-planes, with the neighbour words the network reads ----------------------------------------
{
  /* plane k of the word `dq` words and `dr` rows from the cursor's */
  const wd = (env, k, dr = 0, dq = 0) => { const s = env.sim, q = env.word.q + dq, r = env.word.r + dr; return q < 0 || q >= s.nw || r < 0 || r >= s.H ? 0 : s.P[k][r * s.nw + q]; };
  const hexEl = () => el('span', 'k-file', '');
  V.def('visrule.planes', {
    packs: ['a'], fps: 12, env: () => V.envA(), cost: env => V.costA(env, 'planes'),
    steps: {
      /* Light: the word's ones are lit, and a bit that turned on in this generation flashes at the peak; where the words
         around it are drawn too, only the word's own bits are lit */
      1(body, env) {
        const c = bitsCanvas(5, 4, 1, true), n = cap('');
        body.append(row([c, n], 'v-end', { style: '--g:12px' }));
        return () => { let ones = 0; for (let k = 0; k < 5; k++) { c.put(k, wd(env, k), true, env.wordPrev(k)); ones += V.pop(wd(env, k)); } V.set(n, ['5 planes of 32 bits', el('br'), `${ones} bits are one`]); };
      },
      2(body, env) {
        const w = V.raster(32, 1, 8), c = bitsCanvas(5, 8, 3, true), hx = [0, 1, 2, 3, 4].map(hexEl);
        body.append(col([row([el('div', 'k-cap', 'cells', { style: 'width:42px' }), w.c], 'v-mid', { style: '--g:8px' }),
          row([el('div', 'k-cap', [0, 1, 2, 3, 4].map(k => el('div', null, 'plane ' + k, { style: 'height:11px;line-height:8px' })), { style: 'width:42px' }), c,
            el('div', null, hx.map(h => el('div', null, h, { style: 'height:11px;line-height:8px' })))], null, { style: '--g:8px' }),
          cap('a row a plane: bit i of the word is that bit of cell i\'s state · at the right the word as the engine holds it')], null, { style: '--g:10px' }));
        return () => { w.cells(env.wordRow(0), 32, 0, 0, env.pal).flush(); for (let k = 0; k < 5; k++) { c.put(k, wd(env, k), true, env.wordPrev(k)); V.txt(hx[k], V.hex(wd(env, k))); } };
      },
      3(body, env) {
        const w = V.raster(32, 1, 8), rows = [], q = 8;
        const grid = el('div', null, null, { style: 'display:grid;grid-template-columns:54px 46px auto auto;gap:3px 10px;align-items:center' });
        for (let k = 0; k < 5; k++) for (const [nm, dr] of [['north', -1], ['cell', 0], ['south', 1]]) {
          const c = V.canvas(34 * q + 8, q, null, { light: true, fall: true }), h = hexEl();
          c.lit.globalCompositeOperation = 'lighter';
          grid.append(el('div', 'k-cap', dr === 0 ? 'plane ' + k : '', { style: dr === -1 ? 'margin-top:8px' : '' }), el('div', 'k-cap k-dim', nm + ' ' + (nm === 'cell' ? 'c' : nm[0]) + k, { style: dr === -1 ? 'margin-top:8px' : '' }),
            el('div', null, c, { style: dr === -1 ? 'margin-top:8px' : '' }), el('div', null, h, { style: dr === -1 ? 'margin-top:8px' : '' }));
          rows.push([k, dr, c, h]);
        }
        body.append(col([row([el('div', 'k-cap', 'cells', { style: 'width:124px' }), w.c], 'v-mid', { style: '--g:8px' }), grid,
          cap('east and west are the cell\'s own row moved by one cell: the square at each end is the bit that comes in from the word beside it')], null, { style: '--g:8px' }));
        const on = V.css('--c-ink'), off = 'rgba(108,141,224,.22)', side = V.css('--c-cool');
        return () => {
          w.cells(env.wordRow(0), 32, 0, 0, env.pal).flush();
          for (const R of rows) {
            const [k, dr, c, h] = R, v = wd(env, k, dr), was = env.wordPrev(k, dr), l = wd(env, k, dr, -1) >>> 31, r = wd(env, k, dr, 1) & 1, x = c.ctx, lx = c.lit;
            x.clearRect(0, 0, c.width, c.height); lx.clearRect(0, 0, c.width, c.height);
            for (let i = 0; i < 32; i++) { x.fillStyle = v >>> i & 1 ? on : off; x.fillRect(q + 4 + i * q, 0, q - 1, q); }
            if (dr === 0) { x.fillStyle = l ? side : off; x.fillRect(0, 0, q - 1, q); x.fillStyle = r ? side : off; x.fillRect(33 * q + 8, 0, q - 1, q); }
            // the cell's own row lit, and the bits that come in from beside it; what turned on, in any row, flashes
            lightBits(lx, q + 4, 0, q, q - 1, q, dr === 0 ? v : 0, was != null ? (v & ~was) >>> 0 : 0);
            if (dr === 0) { lx.fillStyle = V.LIT.lit; if (l) lx.fillRect(0, 0, q - 1, q); if (r) lx.fillRect(33 * q + 8, 0, q - 1, q); }
            V.txt(h, V.hex(v));
          }
        };
      },
      4(body, env) {
        const w = wordCells(env, 31, 1), q = 14, on = V.css('--c-ink'), off = 'rgba(108,141,224,.22)', dim = 'rgba(108,141,224,.08)';
        const kv = V.kv(['The word', ['g', 'generation'], ['at', 'cells', `x ${env.word.x}–${env.word.x + 31}, y ${env.word.y}`], ['ones', 'bits at one, of 160'], 'What is fetched', ['words', 'words a plane', '9'],
          ['read', 'of them the network reads', '5'], ['bytes', 'bytes', '180']]);
        const t = V.table(['input', 'is', 'word', 'ones'], 'v-num');
        const planes = [];
        const stack = el('div', null, null, { style: 'display:grid;gap:18px' });
        for (let k = 0; k < 5; k++) {
          const c = V.canvas(3 * (32 * q + 14), 3 * (q + 3), null, { light: true, fall: true }), hx = el('div', 'k-file', '', { style: 'display:grid;grid-template-columns:repeat(3,auto);gap:3px 12px;align-content:start' });
          c.lit.globalCompositeOperation = 'lighter';
          stack.append(row([el('div', 'k-label', 'plane ' + k, { style: 'width:70px' }), c, hx], null, { style: '--g:14px' }));
          planes.push([c, hx, new Float64Array(9).fill(NaN)]);
        }
        const L = V.wide(body, [kv, el('div', null, [V.h('The 25 inputs of the network'), t], { style: 'display:grid;gap:8px' })],
          [row([rowNames(env, 1, 32), el('div', null, [w.now.c, cap('the word between the rows above and below, as cells')], { style: 'display:grid;gap:4px' })], null, { style: '--g:8px' }),
            el('div', null, [V.h('The same cells as the engine holds them: nine words a plane'), cap('the word in the middle, the words around it · dim: the corner words, which a rule of von Neumann\'s neighbourhood does not read'), stack], { style: 'display:grid;gap:12px;margin-top:8px' })],
          [V.terms([TERMS.plane, TERMS.word, TERMS.neighbours, ['Input', 'A word the network reads: plane k of the cell (c), of the row above (n) and below (s), and of the cell\'s own row moved one cell east (e) and west (w).']])]);
        return () => {
          w.set(); let ones = 0; const rowsT = [];
          for (let k = 0; k < 5; k++) {
            const [c, hx, pw] = planes[k], x = c.ctx, hv = [];
            x.clearRect(0, 0, c.width, c.height); c.lit.clearRect(0, 0, c.width, c.height);
            for (let dr = -1; dr <= 1; dr++) for (let dq = -1; dq <= 1; dq++) {
              const v = wd(env, k, dr, dq), corner = dr && dq, j = (dr + 1) * 3 + dq + 1, x0 = (dq + 1) * (32 * q + 14), y0 = (dr + 1) * (q + 3);
              for (let i = 0; i < 32; i++) { x.fillStyle = v >>> i & 1 ? (corner ? 'rgba(220,235,242,.35)' : on) : corner ? dim : off; x.fillRect(x0 + i * q, y0, q - 1, q); }
              // the word in the middle lit; a bit that turned on, in any of the nine, flashes
              lightBits(c.lit, x0, y0, q, q - 1, q, j === 4 ? v : 0, pw[j] === pw[j] ? (v & ~pw[j]) >>> 0 : 0); pw[j] = v;
              hv.push(el('span', corner ? 'k-dim' : null, V.hex(v)));
            }
            V.set(hx, hv); ones += V.pop(wd(env, k));
            const cc = wd(env, k), e = (cc >>> 1) | (wd(env, k, 0, 1) << 31), ww = (cc << 1) | (wd(env, k, 0, -1) >>> 31);
            for (const [nm, is, v] of [['c' + k, 'the word', cc], ['n' + k, 'the row above', wd(env, k, -1)], ['e' + k, 'moved east', e >>> 0], ['s' + k, 'the row below', wd(env, k, 1)], ['w' + k, 'moved west', ww >>> 0]])
              rowsT.push([nm, V.td(is, 'is-dim'), V.td(el('span', 'k-file', V.hex(v))), V.pop(v)]);
          }
          t.fill(rowsT); kv.put.g(N(env.g)); kv.put.ones(ones);
        };
      },
    },
  });
}

// ---- visrule.gate: one gate, and where in view it is one ----------------------------------------------------------------------------
{
  /* the gate shown: of those that are zero on empty cells and lie three levels or more in, the one that is one for
     the most cells of the first generation */
  const pick = async () => {
    const env = await V.envA({ count: true }), net = env.net, s = env.sim;
    s.eval({ count: true });
    let best = -1;
    for (let j = 0; j < net.gates.length; j++) { const i = net.n_in + j; if (!s.zero[i] && net.level[i] >= 3 && !net.out.includes(i) && (best < 0 || s.C[i] > s.C[best])) best = i; }
    env.gate = best; env.want = { trace: env.want.trace, gate: best };
    const g = net.gates[best - net.n_in];
    env.gateText = `${net.names[best]} = ${OP[g[0]]} ${g[0] ? net.names[g[1]] + ', ' + net.names[g[2]] : net.names[g[1]]} · level ${net.level[best]}`;
    return env;
  };
  /* the cells of a part of the frame, dimmed, with the cells where the gate is one in the warm colour. Light: those are
     lit; the word under the cursor, whose signals the other visuals trace, stands at the peak; a pixel that changed (a
     cell, or the gate turning on or off) glows by itself */
  const map = (env, cols, rows, px, x0, y0) => {
    const r = V.raster(cols, rows, px), dimp = env.pal.map(c => { const a = c & 255, b = c >> 8 & 255, g = c >> 16 & 255; return V.abgr(a * .42, b * .42, g * .42); }), [hr, hg, hb] = V.rgb(V.css('--c-hot')), H = V.abgr(hr, hg, hb);
    const wx = env.word.q * 32 - x0, wy = env.word.r - y0;
    dimp[0] = 0;
    return { r, set() {
      const s = env.sim, c = s.all(), G = s.G, W = env.FW; let n = 0;
      for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
        const xx = x0 + x, yy = y0 + y, one = G[yy * s.nw + (xx >> 5)] >>> (xx & 31) & 1;
        r.d[y * cols + x] = one ? H : dimp[c[yy * W + xx]]; n += one;   // a fifth of the view: a fill, not lit
      }
      if (wy >= 0 && wy < rows) for (let i = 0; i < 32; i++) if (wx + i >= 0 && wx + i < cols) r.lit(wy * cols + wx + i, 255);
      r.flush(); return n;
    } };
  };
  const count = env => { let n = 0; for (const v of env.sim.G) n += V.pop(v); return n; };
  const view = (env, w, h) => { const x0 = Math.max(0, Math.min(env.FW - w, env.word.x - env.fx + 16 - (w >> 1))), y0 = Math.max(0, Math.min(env.FH - h, env.word.r - (h >> 1))); return [x0, y0]; };
  V.def('visrule.gate', {
    packs: ['a'], fps: 10, env: pick, cost: env => mine(env, 'fetched every generation'),
    steps: {
      1(body, env) {
        // the reading alone: its words need two lines of 150 pixels, and the count of five figures leaves no room for a meter
        const r = V.read('');
        body.append(r);
        return () => { V.txt(r.num, N(count(env))); V.set(r.words, ['cells in view where the gate is one', el('br'), env.gateText]); };
      },
      2(body, env, s) {
        const w = s.bw, h = s.bh - 40, [x0, y0] = view(env, w, h), m = map(env, w, h, 1, x0, y0), n = cap('');
        body.append(col([n, m.r.c, V.keys([['var(--c-hot)', 'the gate is one for this cell'], ['#7A5A2A', 'other cells, dimmed']])], null, { style: '--g:7px' }));
        return () => { const k = m.set(); V.txt(n, `${env.gateText} · one for ${N(k)} cells here, ${N(count(env))} in the frame`); };
      },
      3(body, env, s) {
        const w = s.bw, h = s.bh - 62, [x0, y0] = view(env, w, h), m = map(env, w, h, 1, x0, y0), n = cap(''), net = env.net, g = net.gates[env.gate - net.n_in];
        body.append(col([row([el('div', 'k-label', env.gateText), n], 'v-between v-end'), m.r.c,
          row([V.keys([['var(--c-hot)', 'the gate is one for this cell'], ['#7A5A2A', 'other cells, dimmed']]), cap(`cells x ${x0 + env.fx} to ${x0 + env.fx + w - 1}, y ${y0 + env.fy} to ${y0 + env.fy + h - 1} · a pixel a cell`)], 'v-between')], null, { style: '--g:8px' }));
        return () => { const k = m.set(); V.txt(n, `one for ${N(k)} cells here · ${N(count(env))} of the frame's ${N(env.FW * env.FH)}`); };
      },
      4(body, env) {
        const m = map(env, env.FW, env.FH, 2, 0, 0), net = env.net, g = net.gates[env.gate - net.n_in];
        const kv = V.kv(['The gate', ['name', 'signal', net.names[env.gate]], ['op', 'made by', OP[g[0]].toUpperCase()], ['of', 'of', g[0] ? net.names[g[1]] + ', ' + net.names[g[2]] : net.names[g[1]]], ['lv', 'level', net.level[env.gate]],
          ['uses', 'gates that read it', net.gates.filter(x => x[1] === env.gate || x[2] === env.gate).length], 'In this generation', ['g', 'generation'], ['one', 'cells where it is one'], ['live', 'live cells in view'], ['share', 'of the live cells'], ['word', 'cells of the word']]);
        const t = V.table(['state', 'cells', 'where the gate is one'], 'v-num');
        const L = V.wide(body, [kv, el('div', null, [V.h('By the cell\'s state'), t], { style: 'display:grid;gap:8px' })],
          [m.r.c, row([V.keys([['var(--c-hot)', 'the gate is one for this cell'], ['#7A5A2A', 'other cells, dimmed']]), cap(`the frame: x ${env.fx} to ${env.fx + env.FW - 1}, y ${env.fy} to ${env.fy + env.FH - 1} · two pixels a cell`)], 'v-between')],
          [V.terms([TERMS.gate, TERMS.network, TERMS.level, TERMS.word, ['In view', 'The gate is evaluated for every cell the viewport shows, in the generation shown: the network runs once more on those words and keeps this one signal.']])]);
        return () => {
          m.set(); const s = env.sim, c = s.all(), G = s.G, by = new Int32Array(64); let live = 0, one = 0;
          for (let i = 0; i < c.length; i++) { const st = c[i]; if (st) live++; by[st * 2]++; if (G[(((i / env.FW) | 0)) * s.nw + ((i % env.FW) >> 5)] >>> ((i % env.FW) & 31) & 1) { by[st * 2 + 1]++; one++; } }
          kv.put.g(N(env.g)); kv.put.one(N(one)); kv.put.live(N(live)); kv.put.share(V.pct(one, live)); kv.put.word(`${V.pop(s.S[env.gate])} of 32`);
          const rows = []; for (let st = 0; st < 32; st++) if (by[st * 2 + 1]) rows.push([st, N(by[st * 2]), N(by[st * 2 + 1])]);
          rows.sort((a, b) => parseInt(String(b[2]).replace(/,/g, '')) - parseInt(String(a[2]).replace(/,/g, ''))); t.fill(rows.slice(0, 20));
        };
      },
    },
  });
}

// ---- visrule.share: how often each wire carries a one, over the cells in view --------------------------------------------------------
{
  const EVERY = 4, cut = [0, .01, .1, .5];
  const band = f => f <= 0 ? 0 : f <= cut[1] ? 1 : f <= cut[2] ? 2 : f <= cut[3] ? 3 : 4;
  const LIT = ['never one', 'up to 1 % of the cells', 'to 10 %', 'to 50 %', 'more'];
  const picture = (env, key) => { const D = netDraw(env, key, { bits: false, rows: false, hold: 1 }), n = env.FW * env.FH; return { D, set() { const Cn = env.sim.C; D.set(i => band(Cn[i] / n), i => Cn[i] / n); } }; };
  const carried = env => { let k = 0; for (const v of env.sim.C) if (v) k++; return k; };
  const cost = env => mine(env, `fetched every ${EVERY}th generation`);
  const gen = env => `generation ${N(env.counted)}`;
  V.def('visrule.share', {
    packs: ['a', 'net'], fps: 12, env: () => V.envA({ count: true }, EVERY), cost, gen,
    steps: {
      1(body, env, s) {
        const r = V.read('of 367 wires carry a one'), m = V.meter(100, s.bh - 4, 20, 'peak');   // a bar a band: the top band at the peak
        r.words.style.maxWidth = '80px';
        body.append(row([r, el('div', null, m.svg, { style: 'margin-left:auto' })], 'v-end'));
        return () => { V.txt(r.num, carried(env)); const h = [0, 0, 0, 0, 0], n = env.FW * env.FH; for (const v of env.sim.C) h[band(v / n)]++; m.set(h, Math.max(...h)); };
      },
      2(body, env) {
        const p = picture(env, '2'), n = cap('');
        body.append(col([p.D.e, row([n, cap('bars: the share for each input, left, and each output, right', 'k-dim')], 'v-between')], null, { style: '--g:8px' }));
        return () => { p.set(); V.txt(n, `lit by the share of the ${N(env.FW * env.FH)} cells in view for which a wire carries a one`); };
      },
      3(body, env) {
        const p = picture(env, '3'), n = cap('');
        body.append(col([p.D.e, row([n, lit(LIT)], 'v-between v-mid')], null, { style: '--g:10px' }));
        return () => { p.set(); V.txt(n, `${carried(env)} of 367 wires carry a one for a cell in view · lit by the share of the ${N(env.FW * env.FH)} cells in view; bars: the share for each input and output`); };
      },
      4(body, env) {
        const p = picture(env, '4'), net = env.net, n = env.FW * env.FH;
        const kv = V.kv(['In view', ['g', 'generation fetched'], ['cells', 'cells', N(n)], ['live', 'live cells'], 'The wires', ['n', 'wires', net.names.length], ['on', 'carry a one for a cell'], ['off', 'never one here'],
          ['half', 'one for more than half'], ['mean', 'mean share']]);
        const t = V.table(['wire', 'made by', 'cells', 'share'], 'v-num'), hist = V.meter(240, 90, 48, 'lit'), hl = cap('');
        const L = V.wide(body, [kv, el('div', null, [V.h('Wires by their share'), hist.svg, cap(LIT.join(' · '), 'k-dim'), hl], { style: 'display:grid;gap:8px' })],
          [cap(`a wire is lit by the share of the cells in view for which it carries a one · bars: that share for each input, left, and each output, right`), p.D.e, row([kindKeys(env), lit(LIT)], 'v-between')],
          [V.terms([TERMS.network, TERMS.gate, ['Share', 'Of the cells the viewport shows, the part for which the wire carries a one in this generation. An empty cell among empty cells counts: a NOT of an empty plane is one for it.'], TERMS.level]),
           el('div', null, [V.h('The gates that are one least often, and are one at all'), t], { style: 'display:grid;gap:8px' })]);
        return () => {
          p.set(); const Cn = env.sim.C; let on = 0, half = 0, sum = 0; const h = [0, 0, 0, 0, 0], idx = [];
          for (let i = 0; i < Cn.length; i++) { const f = Cn[i] / n; if (f > 0) { on++; if (i >= net.n_in) idx.push(i); } if (f > .5) half++; sum += f; h[band(f)]++; }
          let live = 0; for (const c of env.sim.all()) if (c) live++;
          kv.put.g(N(env.counted)); kv.put.live(N(live)); kv.put.on(on); kv.put.off(Cn.length - on); kv.put.half(half); kv.put.mean(V.pct(sum, Cn.length, 2));
          hist.set(h, Math.max(...h)); V.txt(hl, h.join(' · '));
          idx.sort((a, b) => Cn[a] - Cn[b]);
          t.fill(idx.slice(0, 18).map(i => { const g = net.gates[i - net.n_in]; return [net.names[i], V.td(OP[g[0]] + ' ' + (g[0] ? net.names[g[1]] + ' ' + net.names[g[2]] : net.names[g[1]]), 'is-dim'), N(Cn[i]), V.pct(Cn[i], n, 3)]; }));
        };
      },
    },
  });
}

// ---- visrule.paths: the paths a kernel that branches on a cell's own state takes for this word ---------------------------------------
/* Drawn as the tree such a kernel is: its one branch at the root, a path a state the rule has, a leaf a cell of the
   word, joined to the path it takes. Every state and every cell keeps its place, so nothing moves from a generation to
   the next: only which paths are lit, and how thick. (The paper's figure of the rule's forms, research/tools/fig_rule.py,
   draws a row a path taken; alive, that picture would change its height with every generation.) */
{
  const NS = 32;                                        // the states the rule has: the paths the kernel has
  const hist = [];                                      // [generation, paths taken, the states taken as bits], since the page began to play
  const note = env => {
    const a = env.wordRow(0), by = new Uint8Array(NS), a0 = env.wordRowPrev(), by0 = a0 && new Uint8Array(NS); let n = 0, mask = 0;
    for (let i = 0; i < 32; i++) if (!by[a[i]]++) { n++; mask |= 1 << a[i]; }
    if (a0) for (let i = 0; i < 32; i++) by0[a0[i]]++;
    return { a, by, a0, by0, n, mask: mask >>> 0 };     // a0, by0: the generation before, or null
  };
  const keep = env => { const v = note(env); if (hist.length && hist[hist.length - 1][0] > env.g) hist.length = 0; hist.push([env.g, v.n, v.mask]); if (hist.length > 513) hist.shift(); };
  /* a number in running words that keeps its width, so that the words after it stay where they are */
  const fig = ch => el('b', 'v-num', '', { style: `display:inline-block;min-width:${ch}ch;text-align:right;font-weight:inherit;color:var(--c-ink)` });
  const KEYS = [['var(--c-glow)', 'a path taken: the thicker, the more cells take it', 'line'], ['var(--k-chrome2)', 'a path no cell of the word takes', 'line']];
  const curve = (xa, ya, xb, yb) => { const m = (yb - ya) * .55; return `M${xa.toFixed(1)},${ya.toFixed(1)}C${xa.toFixed(1)},${(ya + m).toFixed(1)} ${xb.toFixed(1)},${(yb - m).toFixed(1)} ${xb.toFixed(1)},${yb.toFixed(1)}`; };
  /* o.p: the width of a place, o.size: the side of an icon, o.gut: the room for the rows' names, o.fan and o.drop: the
     heights of the two fans, o.w: the weight of a line, o.counts: the cells on a path under its state, o.names: the
     state's number too */
  const tree = (env, o) => {
    const { p, size, gut } = o, box = size + 2, W = gut + 32 * p, H0 = 9, rx = gut + 16 * p, ry = H0;
    const ys = ry + o.fan, under = o.counts ? (o.names ? 32 : 14) : 0, y1 = ys + box + under + 3, yc = y1 + o.drop, H = yc + box;
    const left = i => gut + i * p + ((p - box) >> 1), mid = i => left(i) + box / 2;
    /* Light: the paths taken are lit, their lines and joints, and a path taken now that was not in the generation before
       stands at the peak; a cell that changed flashes, as cells do, its state's icon too if its path is new, and a spark
       sits on the cell's leaf: it took another path */
    const svg = sv('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}` }), cs = V.canvas(W, H, 'v-px', { light: true, fall: true }), g = cs.ctx, sp = V.icons[size];
    const e = V.stage(W, H, [cs, svg]), spk = sparks(1.3 * o.w + .4);
    const trunkD = Array.from({ length: NS }, (_, s) => curve(rx, ry, mid(s), ys - 2));
    const off = sv('path', { class: 'k-c-link' }), trunks = trunkD.map(d => sv('path', { class: 'k-c-link is-on', d, style: 'display:none', 'data-lit': 'lit' }));
    const fib = sv('path', { class: 'k-c-link is-on', style: `stroke-width:${(.9 * o.w).toFixed(2)}`, 'data-lit': 'lit' }), joints = sv('path', { class: 'k-c-node is-on', 'data-lit': 'lit' });
    let leaves = ''; for (let i = 0; i < 32; i++) leaves += circle(mid(i), yc - 2, 1.3 * o.w);
    svg.append(off, ...trunks, fib, joints, sv('path', { class: 'k-c-node is-on', d: leaves + circle(rx, ry, 3.5 * Math.min(1.3, o.w + .2)) }), spk,
      INK(rx + 10, ry + 2, o.root, o.names ? 12 : 10),
      INK(gut - 8, ys + box / 2 + 3.5, o.names ? 'the states' : 'states', o.names ? 12 : 10, 'end'), INK(gut - 8, yc + box / 2 + 3.5, o.names ? 'the cells' : 'cells', o.names ? 12 : 10, 'end'));
    const num = (s, y, fill) => { const t = INK(mid(s), y, '', o.names ? 12 : 10, 'middle', fill); t.style.fontVariantNumeric = 'tabular-nums'; svg.append(t); return t; };
    const cnt = o.counts ? Array.from({ length: NS }, (_, s) => num(s, ys + box + (o.names ? 26 : 12), '--c-ink')) : null;
    if (o.names) for (let s = 0; s < NS; s++) V.txt(num(s, ys + box + 12, '--c-ink3'), s);
    const fd = new Array(NS * 32);
    const fibre = (s, i) => fd[s * 32 + i] || (fd[s * 32 + i] = curve(mid(s), y1, mid(i), yc - 2));
    const cell = (x, y, s, a) => { g.globalAlpha = a; g.fillStyle = GRID; g.fillRect(x, y, box, box); g.fillStyle = '#000'; g.fillRect(x + 1, y + 1, size, size); if (s) g.drawImage(sp, (s - 1) * size, 0, size, size, x + 1, y + 1, size, size); };
    const flash = (x, y) => { cs.lit.fillStyle = V.LIT.flash; cs.lit.fillRect(x + 1, y + 1, size, size); };
    return { e, W, H, set(v) {
      const { a, by, a0, by0 } = v, pts = []; let dOff = '', dF = '', dJ = '';
      g.clearRect(0, 0, W, H); cs.lit.clearRect(0, 0, W, H);
      for (let s = 0; s < NS; s++) {
        const on = by[s] > 0, nw = !!by0 && on && !by0[s], how = nw ? 'peak' : 'lit';
        cell(left(s), ys, s, on ? 1 : .32);
        trunks[s].style.display = on ? '' : 'none';
        if (trunks[s].getAttribute('data-lit') !== how) trunks[s].setAttribute('data-lit', how);
        if (nw) flash(left(s), ys);
        if (on) { trunks[s].style.strokeWidth = (o.w * Math.min(4.6, .9 + .3 * (by[s] - 1))).toFixed(2); dJ += circle(mid(s), y1, 1.6 * o.w); } else dOff += trunkD[s];
        if (cnt) { const t = on ? String(by[s]) : ''; if (cnt[s].textContent !== t) V.txt(cnt[s], t); }
      }
      for (let i = 0; i < 32; i++) { cell(left(i), yc, a[i], 1); dF += fibre(a[i], i); if (a0 && a[i] !== a0[i]) { flash(left(i), yc); pts.push([mid(i), yc - 2]); } }
      g.globalAlpha = 1;
      off.setAttribute('d', dOff); fib.setAttribute('d', dF); joints.setAttribute('d', dJ); spk.put(pts);
    } };
  };
  V.def('visrule.paths', {
    packs: ['a', 'icons'], fps: 12, env: async () => V.noted(await V.envA(), keep), cost: env => V.costA(env, 'planes'),
    steps: {
      1(body, env) {
        const r = V.read('paths taken, of the 32 the kernel has'), w = V.raster(32, 1, 3);
        r.words.style.maxWidth = '100px'; r.num.style.minWidth = '1.06em';
        body.append(row([r, el('div', null, w.c, { style: 'margin-left:auto;padding-bottom:6px' })], 'v-end'));
        return () => { const v = note(env); V.txt(r.num, v.n); w.cells(v.a, 32, 0, 0, env.pal).flush(); };
      },
      2(body, env) {
        const t = tree(env, { p: 10, size: 7, gut: 44, fan: 30, drop: 46, w: .8, root: 'the kernel\'s branch' }), k = fig(2);
        body.append(col([t.e, el('div', 'k-cap', [k, ' paths taken of 32: a kernel that branches on the cell\'s own state runs each in turn, for the cells that take it']), V.keys(KEYS)], null, { style: '--g:8px' }));
        return () => { const v = note(env); t.set(v); V.txt(k, v.n); };
      },
      3(body, env, s) {
        const t = tree(env, { p: 20, size: 15, gut: 56, fan: 44, drop: 108, w: 1, counts: true, root: 'the kernel: one branch, on the cell\'s own state' }), k = fig(2), l = fig(3);
        const mt = V.meter(s.bw - 60, 40, 6), ml = cap('');
        body.append(col([t.e, el('div', 'k-cap', [k, ' paths taken of 32, under each the cells that take it · lanes of a vector kernel would compute every path taken for every cell and keep one: ', l, ' lane results for 32 cells']),
          V.keys(KEYS), el('div', null, [mt.svg, ml], { style: 'display:grid;gap:4px;margin-top:4px' })], null, { style: '--g:8px' }));
        return () => { const v = note(env); t.set(v); V.txt(k, v.n); V.txt(l, v.n * 32);
          mt.set(hist.slice(-mt.n).map(h => h[1]), 12); V.txt(ml, `paths a generation, since this page began to play: generation ${N(hist[Math.max(0, hist.length - mt.n)][0])} to ${N(env.g)}`); };
      },
      4(body, env) {
        const t = tree(env, { p: 52, size: 31, gut: 78, fan: 110, drop: 340, w: 1.6, counts: true, names: true, root: 'the kernel: one branch, on the cell\'s own state' });
        const kv = V.kv(['The word', ['g', 'generation'], ['at', 'cells', `x ${env.word.x}–${env.word.x + 31}, y ${env.word.y}`], ['paths', 'paths taken, of 32'], ['big', 'the path most cells take'], ['one', 'paths of one cell'],
          'A vector kernel', ['lanes', 'lane results computed'], ['kept', 'of them kept', 32], ['net', 'the network instead', '342 gates, once'], 'Since the page began', ['lo', 'fewest paths'], ['hi', 'most paths']]);
        const HW = 513, HQ = 3, HR = 12, mt = V.meter(HW * HQ, 90, HQ), ml = cap('');
        // the history, a column a generation: shifted every frame, so it is lit by hand (V.canvas), the newest column at the peak
        const sc = V.canvas(HW, NS, 'v-px', { light: true });
        sc.style.cssText = `width:${HW * HQ}px;height:${NS * HR}px;background:rgba(108,141,224,.05);outline:1px solid ${GRID}`;
        const sx = sc.ctx, im = sx.createImageData(HW, NS), px = new Uint32Array(im.data.buffer);
        const ON = V.abgr(150, 178, 214), OFF = V.abgr(18, 28, 46);
        const names = el('div', 'k-cap v-num', [el('div', null, 'state 0'), el('div', null, 'state 31')], { style: `width:70px;height:${NS * HR}px;display:flex;flex-direction:column;justify-content:space-between;text-align:right;flex:none` });
        V.wide(body, [kv], [t.e, V.keys(KEYS.concat([['var(--c-ink3)', 'under a state: its number, and the cells of the word that are in it', 'dot']])),
          el('div', null, [V.h('Paths a generation, since this page began to play'), el('div', null, mt.svg, { style: 'padding-left:78px' }), ml,
            row([names, sc], null, { style: '--g:8px;margin-top:8px' }), el('div', 'k-cap', 'the same generations, a row a state: lit where a cell of the word was in that state, and the kernel took its path', { style: 'padding-left:78px' })], { style: 'display:grid;gap:6px;margin-top:10px' })],
          [V.terms([['Path', 'A kernel that branches on the cell\'s own state runs different code for each state: a path. In a word of 32 cells every distinct state is one path taken.'],
            ['The tree', 'The kernel\'s one branch is the root. A line leaves it for each of the rule\'s 32 states; a line joins every cell of the word to the state it is in. Places are fixed: from one generation to the next only the lines change.'],
            TERMS.word, TERMS.network,
            ['Why it matters', 'A branching kernel cannot step 32 cells at once unless they take one path. The network has no branches: its cost does not depend on the cells.']])]);
        return () => {
          const v = note(env), by = v.by; t.set(v);
          let big = 0, one = 0; for (let s = 0; s < NS; s++) { if (by[s] > by[big]) big = s; if (by[s] === 1) one++; }
          kv.put.g(N(env.g)); kv.put.paths(v.n); kv.put.big(`state ${big}: ${by[big]} cells`); kv.put.one(one); kv.put.lanes(v.n * 32);
          kv.put.lo(Math.min(...hist.map(h => h[1]))); kv.put.hi(Math.max(...hist.map(h => h[1])));
          const h = hist.slice(-HW), x0 = HW - h.length; px.fill(0);
          for (let i = 0; i < h.length; i++) for (let s = 0; s < NS; s++) px[s * HW + x0 + i] = h[i][2] >>> s & 1 ? ON : OFF;
          sx.putImageData(im, 0, 0);
          sc.lit.clearRect(0, 0, HW, NS); sc.lit.fillStyle = V.LIT.peak;
          for (let s = 0; s < NS; s++) if (h[h.length - 1][2] >>> s & 1) sc.lit.fillRect(HW - 1, s, 1, 1);
          mt.set(h.map(q => q[1]), 12); V.txt(ml, `paths taken · generation ${N(h[0][0])} to ${N(env.g)} · the scale ends at 12 paths`);
        };
      },
    },
  });
}

// ---- visrule.table: what a lookup table would load for this word, and for the cells in view ---------------------------------------------
{
  const BYTES = 1 << 25;                                  // 32^5 entries of one byte: the cell and its four neighbours
  /* the entries the cells in view address in this generation, once a frame for all steps */
  const scan = env => {
    if (env.scanAt === env.g) return env.sc;
    const s = env.sim, c = s.all(), W = env.FW, H = env.FH, seen = env.seen || (env.seen = new Uint8Array(BYTES >> 3)), list = [];
    const sc = env.sc || (env.sc = { bins: new Float64Array(1024), block: new Float64Array(32) }); sc.bins.fill(0); sc.block.fill(0);
    let empty = 0;
    for (let y = 1; y < H - 1; y++) for (let x = 1, o = y * W + 1; x < W - 1; x++, o++) {
      const a = c[o - 1] | c[o + W] << 5 | c[o + 1] << 10 | c[o - W] << 15 | c[o] << 20;
      if (!a) { empty++; continue; }
      sc.bins[a >>> 15]++; sc.block[a >>> 20]++;
      if (!(seen[a >>> 3] >>> (a & 7) & 1)) { seen[a >>> 3] |= 1 << (a & 7); list.push(a); }
    }
    for (const a of list) seen[a >>> 3] = 0;
    const lines = new Set(), pages = new Set(); for (const a of list) { lines.add(a >>> 6); pages.add(a >>> 12); }
    sc.entries = list.length + 1; sc.lines = lines.size + (lines.has(0) ? 0 : 1); sc.pages = pages.size + (pages.has(0) ? 0 : 1); sc.list = list; sc.empty = empty; sc.cells = (W - 2) * (H - 2);
    env.scanAt = env.g; return sc;
  };
  /* the word's 32 loads: [cell, own, north, east, south, west, address, next] */
  const loads = env => { const s = env.sim, q = env.word.q * 32, r = env.word.r, b = new Uint8Array(34 * 3); s.read(q - 1, r - 1, 34, 3, b); const nx = env.wordRow(0, true), out = [];
    for (let i = 0; i < 32; i++) { const o = 34 + 1 + i, c = b[o], n = b[o - 34], e = b[o + 1], so = b[o + 34], w = b[o - 1]; out.push([i, c, n, e, so, w, w | so << 5 | e << 10 | n << 15 | c << 20, nx[i]]); }
    return out; };
  /* the table as a bar of its bytes: a megabyte a block, one block for each state of the cell itself */
  const bar = (env, w, q, named) => {
    const top = q + 34, bh = named ? 26 : 16, h = top + bh + (named ? 30 : 16), cv = V.canvas(w, h), svg = sv('svg', { width: w, height: h }), st = V.stage(w, h, [cv, svg]);
    /* the word's loads: a fibre from each cell to its entry, a hairline in the colour of the cell's state (an empty cell's
       in the chrome's), lit in it; the entries they load in this generation are sparks. A path a state, made as a state
       first loads */
    const fans = new Map(), fanG = sv('g'), marks = sv('path', { class: 'k-c-now', style: 'stroke-width:1', 'data-lit': 'spark' }); svg.append(fanG, marks);
    const fanOf = s => {
      let p = fans.get(s);
      if (!p) { const c = env.rgb[s]; p = sv('path', { style: `fill:none;stroke-width:.5;stroke:${s ? `rgb(${c[0]},${c[1]},${c[2]})` : 'var(--k-chrome2)'}`, 'data-lit': 'lit' }); fans.set(s, p); fanG.append(p); }
      return p;
    };
    const fibre = (xa, ya, xb, yb) => { const m = (yb - ya) * .55; return `M${xa.toFixed(1)},${ya}C${xa.toFixed(1)},${(ya + m).toFixed(1)} ${xb.toFixed(1)},${(yb - m).toFixed(1)} ${xb.toFixed(1)},${yb}`; };
    const bw = w / 32, wx = Math.round((w - 32 * q) / 2);
    for (let b = 0; b <= 32; b += named ? 1 : 4) {
      if (b < 32 && named) svg.append(sv('text', { class: 'k-cap', x: (b + .5) * bw, y: top + bh + 12, 'text-anchor': 'middle' }, String(b)));
      else if (!named) svg.append(sv('text', { class: 'k-cap', x: b * bw, y: top + bh + 12, 'text-anchor': b === 32 ? 'end' : b ? 'middle' : 'start' }, b + ' MiB'));
    }
    if (named) svg.append(sv('text', { class: 'k-tag', x: 0, y: top + bh + 27 }, 'the state of the cell itself: a block of 1 MiB each · 32 MiB in all'));
    const word = q >= 8 ? V.iconCells(32, 1, q - 1) : V.raster(32, 1, q);
    word.c.style.cssText += `;position:absolute;left:${wx}px;top:0`; st.append(word.c);
    return { e: st, set() {
      const sc = scan(env), c = cv.ctx, L = loads(env), a = env.wordRow(0);
      c.clearRect(0, 0, w, h);
      for (let b = 0; b < 32; b++) { c.fillStyle = b & 1 ? 'rgba(108,141,224,.10)' : 'rgba(108,141,224,.18)'; c.fillRect(Math.round(b * bw), top, Math.round((b + 1) * bw) - Math.round(b * bw), bh); }
      const mx = Math.log(1 + Math.max(...sc.bins));
      for (let x = 0; x < w; x++) { let v = 0; const i0 = Math.floor(x / w * 1024), i1 = Math.max(i0 + 1, Math.floor((x + 1) / w * 1024)); for (let i = i0; i < i1; i++) v = Math.max(v, sc.bins[i]); if (v) { c.fillStyle = `rgba(130,190,233,${(.25 + .75 * Math.log(1 + v) / mx).toFixed(2)})`; c.fillRect(x, top + 1, 1, bh - 2); } }
      if (q >= 8) word.draw(a, GRID); else word.cells(a, 32, 0, 0, env.pal).flush();
      const d = new Map(); let m = '';
      for (const l of L) { const x = l[6] / BYTES * w, x0 = wx + l[0] * q + q / 2; d.set(l[1], (d.get(l[1]) || '') + fibre(x0, q + 3, x, top - 2)); m += `M${x.toFixed(1)},${top - 2}v${bh + 4}`; }
      for (const s of d.keys()) fanOf(s);
      for (const [s, p] of fans) { const v = d.get(s) || ''; if (p.getAttribute('d') !== v) p.setAttribute('d', v); }
      marks.setAttribute('d', m);
    } };
  };
  const cost = env => mine(env, 'fetched every generation');
  const distinct = L => new Set(L.map(l => l[6])).size;
  /* the key of the fibres: the colours of the rule's first states, as the fibres take them */
  const fibres = env => `linear-gradient(90deg,${[1, 2, 3, 4, 5].map(s => `rgb(${env.rgb[s].join(',')})`).join(',')})`;
  /* the megabyte drawn: that of the state most cells in view have; and its entries addressed since the page began to play */
  const block = env => {
    if (env.blk == null) { const sc = scan(env); let b = 1; for (let i = 1; i < 32; i++) if (sc.block[i] > sc.block[b]) b = i; env.blk = b; env.acc = new Uint8Array(1 << 20); }
    return env.blk;
  };
  const keep = env => { const blk = block(env); for (const a of scan(env).list) if (a >>> 20 === blk) env.acc[a & 0xFFFFF] = 1; };
  V.def('visrule.table', {
    packs: ['a', 'icons'], fps: 8, env: async () => V.noted(await V.envA(), keep), cost,
    steps: {
      1(body, env, s) {
        // and at the right, the cache lines of every generation since the page began: the newest bar, this one, is a spark
        const r = V.read(''), m = V.meter(42, s.bh - 4, 3), lines = e => new Set(loads(e).map(l => l[6] >>> 6)).size, hist = [];
        V.noted(env, e => { hist.push(lines(e)); if (hist.length > m.n) hist.shift(); });
        body.append(row([r, el('div', null, m.svg, { style: 'margin-left:auto' })], 'v-end'));
        return () => { const L = loads(env); V.txt(r.num, new Set(L.map(l => l[6] >>> 6)).size); V.set(r.words, ['cache lines of the table for the word\'s 32 loads', el('br'), `${distinct(L)} distinct entries of 33,554,432`]); m.set(hist, 32); };
      },
      2(body, env, s) {
        const b = bar(env, s.bw, 8, false), n = cap('');
        body.append(col([b.e, n, V.keys([[fibres(env), 'the word\'s 32 loads, in each cell\'s colour', 'line'], ['var(--c-holo2)', 'entries the cells in view address']])], null, { style: '--g:8px' }));
        return () => { b.set(); const sc = scan(env), L = loads(env); V.txt(n, `the word: ${distinct(L)} entries on ${new Set(L.map(l => l[6] >>> 6)).size} cache lines · in view: ${N(sc.entries)} entries on ${N(sc.pages)} pages of 4 KiB`); };
      },
      3(body, env, s) {
        const b = bar(env, s.bw, 16, true), sc0 = scan(env);
        const kv = V.kv([['we', 'the word: distinct entries'], ['wl', 'cache lines of 64 B'], ['wp', 'pages of 4 KiB'], ['ve', 'the cells in view: entries'], ['vl', 'cache lines'], ['vp', 'pages'], ['vb', 'bytes of the table on those pages']]);
        body.append(col([b.e, row([el('div', null, kv, { style: 'width:330px' }), el('div', null, [V.keys([[fibres(env), 'the word\'s 32 loads: a fibre from each cell to its entry, in the cell\'s colour', 'line'], ['var(--c-holo2)', 'entries the cells in view address, brighter where more cells do']]),
          el('p', 'k-body', 'An entry\'s address is made of the five states: the cell\'s own in the highest bits, then north, east, south, west. Cells in one state load from one megabyte.', { style: 'margin:10px 0 0' })], { style: 'flex:1' })], null, { style: '--g:28px' })], null, { style: '--g:14px' }));
        return () => { b.set(); const sc = scan(env), L = loads(env);
          kv.put.we(distinct(L)); kv.put.wl(new Set(L.map(l => l[6] >>> 6)).size); kv.put.wp(new Set(L.map(l => l[6] >>> 12)).size); kv.put.ve(N(sc.entries)); kv.put.vl(N(sc.lines)); kv.put.vp(N(sc.pages)); kv.put.vb(V.bytes(sc.pages * 4096)); };
      },
      4(body, env) {
        const blk = block(env);
        const kv = V.kv(['The table', ['size', 'entries, one byte each', N(BYTES)], ['mib', 'bytes', '32 MiB'], ['idx', 'an address', '25 bits'], 'The word', ['g', 'generation'], ['we', 'distinct entries'], ['wl', 'cache lines of 64 B'], ['wp', 'pages of 4 KiB'],
          'The cells in view', ['cells', 'cells'], ['empty', 'of them load entry 0'], ['ve', 'distinct entries'], ['vl', 'cache lines'], ['vp', 'pages'], ['vb', 'bytes on those pages']]);
        const t = V.table(['cell', 'own', 'N', 'E', 'S', 'W', 'address', 'line', 'page', 'gives'], 'v-num');
        const L = V.wide(body, [kv, el('div', null, [V.h(`The megabyte of state ${blk}`), cap(`every entry of the block as a point: across, the states to the south and west; down, to the north and east · bright: addressed in this generation; dim: since this page began to play`)], { style: 'display:grid;gap:8px' })],
          [], [V.terms([['Lookup table', 'The rule as one byte for every combination of a cell and its four neighbours: 32⁵ entries. A step is one load a cell.'],
            ['Cache line, page', 'The processor fetches memory 64 bytes at a time and maps it 4,096 bytes at a time. Loads spread over many lines and pages are slow; the network loads nothing.'], TERMS.word, TERMS.neighbours]),
          el('div', null, [V.h('The word\'s 32 loads'), t], { style: 'display:grid;gap:8px' })], 300, 470);
        /* the megabyte is a map of entries, not of cells: what changes there is not a cell that changed, so it does not
           glow by itself; the entries addressed in this generation are kept at the peak */
        const b = bar(env, L.mw, 32, true), mp = V.raster(1024, 1024, 1, null, { changed: false }), acc = env.acc, glow = [];
        L.M.append(b.e, row([mp.c, el('div', null, [cap(`state ${blk}: 1,048,576 entries, 1,024 a side`), cap('', 'k-dim')], { style: 'display:grid;gap:6px' })], 'v-end', { style: '--g:14px' }));
        const note = L.M.querySelectorAll('.k-cap'), dimc = V.abgr(60, 84, 140), hotc = V.tok32('--c-glow');
        return () => {
          b.set(); const sc = scan(env), Ld = loads(env); let nowN = 0;
          mp.d.fill(0xFF000000);
          for (const i of glow) mp.lit(i, 0);
          glow.length = 0;
          for (let i = 0; i < acc.length; i++) if (acc[i]) mp.d[i] = dimc;
          for (const a of sc.list) if (a >>> 20 === blk) { const i = a & 0xFFFFF, x = i & 1023, y = i >>> 10; nowN++; for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) { const xx = x + dx, yy = y + dy; if (xx >= 0 && xx < 1024 && yy >= 0 && yy < 1024) { mp.d[yy * 1024 + xx] = hotc; mp.lit(yy * 1024 + xx, 255); glow.push(yy * 1024 + xx); } } }
          mp.flush(); V.txt(note[note.length - 1], `${N(nowN)} entries addressed in this generation, drawn three pixels wide`);
          kv.put.g(N(env.g)); kv.put.we(distinct(Ld)); kv.put.wl(new Set(Ld.map(l => l[6] >>> 6)).size); kv.put.wp(new Set(Ld.map(l => l[6] >>> 12)).size);
          kv.put.cells(N(sc.cells)); kv.put.empty(N(sc.empty)); kv.put.ve(N(sc.entries)); kv.put.vl(N(sc.lines)); kv.put.vp(N(sc.pages)); kv.put.vb(V.bytes(sc.pages * 4096));
          t.fill(Ld.map(l => [l[0], l[1], l[2], l[3], l[4], l[5], V.td(el('span', 'k-file', V.hex(l[6], 7))), N(l[6] >>> 6), N(l[6] >>> 12), V.td(String(l[7]), l[7] !== l[1] ? 'is-hot' : null)]));
        };
      },
    },
  });
}
})();
