/* GHL: what the visuals' mockups run on. Copied to ui/mock/vis by ui/tools/mock_vis.py: edit ui/tools/vis/vis.js.

   A page is one visual at its four steps of detail. The data are packed by mock_vis.py from the engine's own dumps
   (data/*.js); what moves on a page is computed here from them, frame by frame, as the program would fetch it:
   the rule's network steps the cells (and is checked against the engine's cells before anything is drawn), and
   everything else is read from the dumps at the frame's generation. */
'use strict';
(() => {
const V = window.V = { packs: {}, defs: {}, conf: null, icons: {} };
V.pack = (name, j, z) => { V.packs[name] = { j, z, b: {}, ready: false }; };
V.def = (id, d) => { V.defs[id] = d; };

// ---- the page's pieces ------------------------------------------------------------------------------------------
const NS = 'http://www.w3.org/2000/svg';
function add(e, kids) {
  if (kids == null || kids === false) return;
  if (Array.isArray(kids)) kids.forEach(k => add(e, k));
  else if (kids instanceof Node) e.appendChild(kids);
  else e.appendChild(document.createTextNode(String(kids)));
}
function attrs(e, a) {
  for (const k in a || {}) {
    if (a[k] == null) continue;
    if (k === 'style') e.style.cssText = a[k]; else e.setAttribute(k, a[k]);
  }
}
V.el = (tag, cls, kids, a) => { const e = document.createElement(tag); if (cls) e.className = cls; attrs(e, a); add(e, kids); return e; };
V.sv = (tag, a, kids) => { const e = document.createElementNS(NS, tag); attrs(e, a); add(e, kids); return e; };
V.set = (e, kids) => { e.textContent = ''; add(e, kids); return e; };
const el = V.el, sv = V.sv;
V.row = (kids, cls, a) => el('div', 'v-row' + (cls ? ' ' + cls : ''), kids, a);
V.col = (kids, cls, a) => el('div', 'v-col' + (cls ? ' ' + cls : ''), kids, a);
V.cap = (t, cls) => el('div', 'k-cap' + (cls ? ' ' + cls : ''), t);
V.tag = (t, cls) => el('div', 'k-tag' + (cls ? ' ' + cls : ''), t);
V.h = t => el('h4', 'v-h', t);
V.file = t => el('span', 'k-file', t);
/* a token's colour, for a canvas */
const css = {};
V.css = name => css[name] || (css[name] = getComputedStyle(document.body).getPropertyValue(name).trim());
V.rgb = hex => { const v = parseInt(hex.replace('#', ''), 16); return [v >> 16 & 255, v >> 8 & 255, v & 255]; };
V.abgr = (r, g, b, a = 255) => ((a << 24) | (b << 16) | (g << 8) | r) >>> 0;
V.tok32 = (name, a = 255) => { const [r, g, b] = V.rgb(V.css(name)); return V.abgr(r, g, b, a); };

// ---- numbers as words ---------------------------------------------------------------------------------------------
V.n = x => Math.round(x).toLocaleString('en-US');
V.fx = (x, d = 1) => x.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
V.pct = (a, b, d = 1) => (b ? 100 * a / b : 0).toFixed(d) + ' %';
V.time = us => us < 9.95 ? V.fx(us, 1) + ' µs' : us < 999.5 ? V.n(us) + ' µs' : us < 9950 ? V.fx(us / 1000, 1) + ' ms' : us < 999500 ? V.n(us / 1000) + ' ms' : V.fx(us / 1e6, 2) + ' s';
V.bytes = b => b < 1024 ? V.n(b) + ' B' : b < 1048576 ? V.fx(b / 1024, 1) + ' KiB' : V.fx(b / 1048576, 1) + ' MiB';
V.hex = (x, d = 8) => (x >>> 0).toString(16).toUpperCase().padStart(d, '0');
V.pop = x => { x = x - ((x >>> 1) & 0x55555555); x = (x & 0x33333333) + ((x >>> 2) & 0x33333333); return (((x + (x >>> 4)) & 0x0F0F0F0F) * 0x01010101) >>> 24; };
/* a power of two or of ten, the exponent raised: the face has no raised digits */
V.pow = (base, e, svg) => svg
  ? [String(base), sv('tspan', { dy: '-0.45em', 'font-size': '68%' }, String(e)), sv('tspan', { dy: '0.31em' }, '​')]
  : [String(base), el('sup', null, String(e), { style: 'font-size:68%;line-height:0' })];

// ---- the data ---------------------------------------------------------------------------------------------------------
async function inflate(b64) {
  const s = atob(b64), a = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i);
  const r = new Response(new Blob([a]).stream().pipeThrough(new DecompressionStream('deflate')));
  return new Uint8Array(await r.arrayBuffer());
}
V.load = async names => {
  for (const n of names) {
    const p = V.packs[n];
    if (!p) throw new Error('no data pack ' + n);
    if (!p.ready) {
      for (const k in p.z) p.b[k] = await inflate(p.z[k]);
      p.z = null; p.ready = true;
    }
  }
  return names.map(n => V.packs[n]);
};
V.fnv = b => { let h = 0x811C9DC5; for (let i = 0; i < b.length; i++) h = Math.imul(h ^ b[i], 0x01000193); return h >>> 0; };
/* frames of changes: a count, then index << 8 | value */
V.deltas = (raw, frames) => {
  const dv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength), out = [];
  let off = 0;
  for (let f = 0; f < frames && off < raw.length; f++) {
    const c = dv.getUint32(off, true); out.push(new Uint32Array(raw.buffer.slice(raw.byteOffset + off + 4, raw.byteOffset + off + 4 + 4 * c))); off += 4 + 4 * c;
  }
  return out;
};

// ---- the rule's network on a grid of cells ---------------------------------------------------------------------------
/* Cells are kept as the engine keeps them: a word of 32 cells a plane, bit i the cell i of the word. `eval` computes
   the next generation from the current one, and with it whatever of the current one's signals a visual asked for:
   every signal of one word (`trace`), how many cells have each signal at one (`count`), one signal on every cell
   (`gate`). `advance` makes the next generation the current one. */
V.Sim = class {
  constructor(net, W, H) {
    this.net = net; this.W = W; this.H = H; this.nw = W >> 5; this.ns = net.names.length;
    const n = this.nw * H;
    this.P = [0, 1, 2, 3, 4].map(() => new Uint32Array(n));
    this.Q = [0, 1, 2, 3, 4].map(() => new Uint32Array(n));
    this.S = new Uint32Array(this.ns);          // the traced word's signals
    this.C = new Float64Array(this.ns);         // cells with each signal at one
    this.G = new Uint32Array(n);                // one signal, a bit a cell
    this.cells = new Uint8Array(W * H); this.stale = true;
    // what every signal is where the whole neighbourhood is empty: there the network is not evaluated
    const z = new Int32Array(this.ns);
    net.gates.forEach(([op, a, b], j) => { z[net.n_in + j] = op === 0 ? ~z[a] : op === 1 ? z[a] & z[b] : op === 2 ? z[a] | z[b] : z[a] ^ z[b]; });
    if (net.out.some(o => z[o] !== 0)) throw new Error('an empty neighbourhood does not stay empty');
    this.zero = z; this.fn = {};
  }
  /* The grid's loop is kept small: with every signal of a word stored or counted inside it, the browser's compiler
     gives the function up, and a generation takes 20 ms in place of 1 (a count, 110 ms in place of 8). So one word's
     signals are a function of their own, called for the traced word and, for a count, for every word that is not empty. */
  code(want) {
    const net = this.net, nm = net.names, L = [];
    const near = [0, 1, 2, 3, 4].map(k => `const c${k}=P${k}[i],n${k}=up?P${k}[i-nw]:0,s${k}=dn?P${k}[i+nw]:0,e${k}=(c${k}>>>1)|(q<nw-1?P${k}[i+1]<<31:0),w${k}=(c${k}<<1)|(q>0?P${k}[i-1]>>>31:0);`);
    const gates = net.gates.map(([op, a, b], j) => {
      const x = nm[a], y = nm[b];
      return `const ${nm[net.n_in + j]}=${op === 0 ? '~' + x : op === 1 ? x + '&' + y : op === 2 ? x + '|' + y : x + '^' + y};`;
    });
    const any = nm.slice(0, net.n_in).join('|');
    if (want.word) {
      L.push('const nw=this.nw,H=this.H,[P0,P1,P2,P3,P4]=this.P,S=this.S,up=r>0,dn=r<H-1,i=r*nw+q;', ...near);
      L.push(`if((${any})===0){` + nm.map((x, i) => `S[${i}]=${i < net.n_in ? x : this.zero[i]};`).join('') + 'return;}');
      L.push(...gates, nm.map((x, i) => `S[${i}]=${x};`).join(''));
      return L;
    }
    L.push('const nw=this.nw,H=this.H,[P0,P1,P2,P3,P4]=this.P,[Q0,Q1,Q2,Q3,Q4]=this.Q,G=this.G;let zw=0;');
    L.push('for(let r=0;r<H;r++){const b=r*nw,up=r>0,dn=r<H-1;for(let q=0;q<nw;q++){const i=b+q;', ...near);
    L.push(`if((${any})===0){Q0[i]=0;Q1[i]=0;Q2[i]=0;Q3[i]=0;Q4[i]=0;zw++;${want.gate ? 'G[i]=gz;' : ''}continue;}`);
    L.push(...gates);
    net.out.forEach((o, k) => L.push(`Q${k}[i]=${nm[o]};`));
    if (want.gate) L.push('G[i]=' + 'gsel(' + nm.map(x => x).join(',') + ');');
    L.push('}}return zw;');
    return L;
  }
  word() { return this.fn.word || (this.fn.word = new Function('r', 'q', this.code({ word: true }).join('\n'))); }
  count() {
    const { nw, H, S, C, ns, zero } = this, [P0, P1, P2, P3, P4] = this.P, word = this.word();
    let zw = 0;
    C.fill(0);
    for (let r = 0, i = 0; r < H; r++) for (let q = 0; q < nw; q++, i++) {
      let a = P0[i] | P1[i] | P2[i] | P3[i] | P4[i];
      if (r > 0) a |= P0[i - nw] | P1[i - nw] | P2[i - nw] | P3[i - nw] | P4[i - nw];
      if (r < H - 1) a |= P0[i + nw] | P1[i + nw] | P2[i + nw] | P3[i + nw] | P4[i + nw];
      if (q < nw - 1) a |= (P0[i + 1] | P1[i + 1] | P2[i + 1] | P3[i + 1] | P4[i + 1]) & 1;
      if (q > 0) a |= (P0[i - 1] | P1[i - 1] | P2[i - 1] | P3[i - 1] | P4[i - 1]) >>> 31;
      if (a === 0) { zw++; continue; }
      word.call(this, r, q);
      for (let k = 0; k < ns; k++) {
        let v = S[k];
        v = v - ((v >>> 1) & 0x55555555); v = (v & 0x33333333) + ((v >>> 2) & 0x33333333);
        C[k] += (((v + (v >>> 4)) & 0x0F0F0F0F) * 0x01010101) >>> 24;
      }
    }
    for (let k = 0; k < ns; k++) if (zero[k]) C[k] += zw * 32;
  }
  /* `o`: {trace: [row, word]}, {count: true}, {gate: signal} */
  eval(o = {}) {
    if (o.count) this.count();
    if (o.trace) this.word().call(this, o.trace[0], o.trace[1]);
    const key = o.gate != null ? 'g' + o.gate : '';
    let f = this.fn[key];
    if (!f) {
      let src = this.code({ gate: o.gate != null }).join('\n');
      if (o.gate != null) src = src.replace(/gsel\([^)]*\)/, this.net.names[o.gate]);
      f = this.fn[key] = new Function('gz', src);
    }
    this.zw = f.call(this, o.gate != null ? this.zero[o.gate] : 0);
  }
  advance() { const t = this.P; this.P = this.Q; this.Q = t; this.stale = true; }
  load(cells) {
    const { W, H, nw, P } = this;
    for (const p of P) p.fill(0);
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      const c = cells[y * W + x];
      if (c) { const i = y * nw + (x >> 5), b = 1 << (x & 31); for (let k = 0; k < 5; k++) if (c >> k & 1) P[k][i] |= b; }
    }
    this.stale = true;
  }
  /* the current generation's cells, a byte a cell */
  all() {
    if (!this.stale) return this.cells;
    const { W, H, nw, cells } = this, [a, b, c, d, e] = this.P;
    for (let r = 0, i = 0; r < H; r++) for (let q = 0; q < nw; q++, i++) {
      const o = r * W + q * 32, A = a[i], B = b[i], C = c[i], D = d[i], E = e[i];
      if ((A | B | C | D | E) === 0) { cells.fill(0, o, o + 32); continue; }
      for (let s = 0; s < 32; s++) cells[o + s] = (A >>> s & 1) | (B >>> s & 1) << 1 | (C >>> s & 1) << 2 | (D >>> s & 1) << 3 | (E >>> s & 1) << 4;
    }
    this.stale = false;
    return cells;
  }
  read(x0, y0, w, h, out, P = this.P) {
    const nw = this.nw, [a, b, c, d, e] = P;
    for (let y = 0; y < h; y++) {
      const yy = y0 + y;
      if (yy < 0 || yy >= this.H) { out.fill(0, y * w, (y + 1) * w); continue; }
      for (let x = 0; x < w; x++) {
        const xx = x0 + x;
        if (xx < 0 || xx >= this.W) { out[y * w + x] = 0; continue; }
        const i = yy * nw + (xx >> 5), s = xx & 31;
        out[y * w + x] = (a[i] >>> s & 1) | (b[i] >>> s & 1) << 1 | (c[i] >>> s & 1) << 2 | (d[i] >>> s & 1) << 3 | (e[i] >>> s & 1) << 4;
      }
    }
    return out;
  }
  /* the cells of the generation before (after an advance) or after (after an eval): the other buffer */
  other(x0, y0, w, h, out) { return this.read(x0, y0, w, h, out, this.Q); }
  population() { let n = 0; const [a, b, c, d, e] = this.P; for (let i = 0; i < a.length; i++) n += V.pop(a[i] | b[i] | c[i] | d[i] | e[i]); return n; }
};

// ---- cells as pixels ---------------------------------------------------------------------------------------------------
V.pal32 = pal => { const p = new Uint32Array(256); pal.forEach((c, i) => { p[i] = i ? V.abgr(c[0], c[1], c[2]) : 0; }); return p; };
/* a raster of cols x rows cells, `px` device pixels a cell: one pixel a cell on the canvas, enlarged whole */
V.raster = (cols, rows, px = 1, cls) => {
  const c = el('canvas', 'v-px' + (cls ? ' ' + cls : ''), null, { width: cols, height: rows, style: `width:${cols * px}px;height:${rows * px}px;background:#000` });
  const ctx = c.getContext('2d'), img = ctx.createImageData(cols, rows), d = new Uint32Array(img.data.buffer);
  return {
    c, cols, rows, px, d,
    /* cells of a grid `stride` wide, from (x0, y0) */
    cells(src, stride, x0, y0, pal) {
      for (let y = 0; y < rows; y++) { const o = (y0 + y) * stride + x0, t = y * cols; for (let x = 0; x < cols; x++) d[t + x] = pal[src[o + x]]; }
      return this;
    },
    flush() { ctx.putImageData(img, 0, 0); return this; },
  };
};
/* cells as Golly draws them enlarged: every state its icon, at 7, 15 or 31 pixels, a line of one pixel between */
V.iconCells = (cols, rows, size) => {
  const p = size + 1, c = el('canvas', 'v-px', null, { width: cols * p + 1, height: rows * p + 1, style: `width:${cols * p + 1}px;height:${rows * p + 1}px;background:#000` });
  const ctx = c.getContext('2d');
  return {
    c, cols, rows, pitch: p,
    draw(cells, grid) {
      ctx.clearRect(0, 0, c.width, c.height);
      if (grid) { ctx.fillStyle = grid; for (let x = 0; x <= cols; x++) ctx.fillRect(x * p, 0, 1, rows * p + 1); for (let y = 0; y <= rows; y++) ctx.fillRect(0, y * p, cols * p + 1, 1); }
      const sp = V.icons[size];
      for (let y = 0; y < rows; y++) for (let x = 0; x < cols; x++) {
        const s = cells[y * cols + x];
        if (s) ctx.drawImage(sp, (s - 1) * size, 0, size, size, x * p + 1, y * p + 1, size, size);
      }
    },
    /* a line around a cell */
    frame(x, y, colour) { ctx.fillStyle = colour; ctx.fillRect(x * p, y * p, p + 1, 1); ctx.fillRect(x * p, y * p + p, p + 1, 1); ctx.fillRect(x * p, y * p, 1, p + 1); ctx.fillRect(x * p + p, y * p, 1, p + 1); },
  };
};
V.loadIcons = () => {
  const I = V.packs.icons;
  if (!I || V.icons[7]) return;
  for (const size of I.j.sizes) {
    const c = el('canvas', null, null, { width: size * I.j.states, height: size }), ctx = c.getContext('2d'), img = ctx.createImageData(c.width, size);
    img.data.set(I.b['i' + size]); ctx.putImageData(img, 0, 0); V.icons[size] = c;
  }
};

// ---- a chart: axes, ticks, a grid; marks are the caller's -----------------------------------------------------------------
/* o: {w, h, l, r, t, b, x: {min, max, log, ticks, minor, fmt, label}, y: the same}. A tick is a value; `fmt` gives its
   words (a string, or nodes). Returns the scales and the layers to draw in. */
V.plot = (o) => {
  const l = o.l ?? 34, r = o.r ?? 8, t = o.t ?? 6, b = o.b ?? 20, pw = o.w - l - r, ph = o.h - t - b;
  const sc = (a, len, flip) => {
    const f = a.log ? Math.log10 : (v => v), lo = f(a.min), hi = f(a.max);
    return v => { const u = (f(Math.max(v, a.log ? a.min : -Infinity)) - lo) / (hi - lo); return flip ? t + ph - u * ph : l + u * pw; };
  };
  const X = sc(o.x, pw, false), Y = sc(o.y, ph, true);
  const svg = sv('svg', { width: o.w, height: o.h, viewBox: `0 0 ${o.w} ${o.h}` });
  const grid = sv('g'), marks = sv('g'), axes = sv('g');
  svg.append(grid, marks, axes);
  const P = (x0, y0, x1, y1) => `M${x0.toFixed(1)},${y0.toFixed(1)}L${x1.toFixed(1)},${y1.toFixed(1)}`;
  let d = '', dm = '', da = P(l, t + ph + .5, l + pw, t + ph + .5) + P(l - .5, t, l - .5, t + ph);
  for (const v of o.x.minor || []) dm += P(X(v), t, X(v), t + ph);
  for (const v of o.y.minor || []) dm += P(l, Y(v), l + pw, Y(v));
  for (const v of o.x.ticks || []) {
    const x = Math.round(X(v)) + .5;
    if (o.x.grid !== false) d += P(x, t, x, t + ph);
    da += P(x, t + ph, x, t + ph + 4);
    axes.append(sv('text', { class: 'k-cap', x, y: t + ph + 15, 'text-anchor': v === o.x.max && !o.x.open ? 'end' : v === o.x.min ? 'start' : 'middle' }, (o.x.fmt || V.n)(v)));
  }
  for (const v of o.y.ticks || []) {
    const y = Math.round(Y(v)) + .5;
    if (o.y.grid !== false) d += P(l, y, l + pw, y);
    da += P(l - 4, y, l, y);
    axes.append(sv('text', { class: 'k-cap', x: l - 7, y: y + 3.5, 'text-anchor': 'end' }, (o.y.fmt || V.n)(v)));
  }
  grid.append(sv('path', { class: 'v-minor', d: dm }), sv('path', { class: 'k-c-grid', d }));
  axes.append(sv('path', { class: 'v-axis', d: da }));
  if (o.x.label) axes.append(sv('text', { class: 'k-tag', x: l + pw, y: o.h - 1, 'text-anchor': 'end' }, o.x.label));
  if (o.y.label) axes.append(sv('text', { class: 'k-tag', x: l, y: t - 6, 'text-anchor': 'start' }, o.y.label));
  return {
    svg, X, Y, marks, axes, l, t, pw, ph, r: l + pw, bot: t + ph,
    path(cls, a) { const p = sv('path', Object.assign({ class: cls }, a)); marks.append(p); return p; },
    /* a line through points [x, y], in the chart's values */
    line(pts) { let s = ''; for (let i = 0; i < pts.length; i++) s += (i ? 'L' : 'M') + X(pts[i][0]).toFixed(1) + ',' + Y(pts[i][1]).toFixed(1); return s; },
  };
};
/* the ticks of a logarithmic axis from lo to hi: the powers of ten, and between them 2 to 9 */
V.decades = (lo, hi) => { const major = [], minor = []; for (let e = Math.ceil(Math.log10(lo) - 1e-9); 10 ** e <= hi * 1.0000001; e++) major.push(10 ** e); for (let e = Math.floor(Math.log10(lo)); 10 ** e < hi; e++) for (let m = 2; m < 10; m++) { const v = m * 10 ** e; if (v > lo && v < hi) minor.push(v); } return { major, minor }; };
V.ten = (svg = true) => v => { const e = Math.round(Math.log10(v)); return e < 4 ? V.n(v) : V.pow(10, e, svg); };
V.two = (svg = true) => v => V.pow(2, Math.round(Math.log2(v)), svg);

// ---- the pieces of a panel's body -----------------------------------------------------------------------------------------------
/* the one reading: a number and what it counts */
/* The face has no figures of one width (a 1 is three fifths of a 0), so a number that changes would push about
   whatever is set after it, and change the width of a column. V.fixed sets every digit in a place of one width: the
   reading, the numbers of a list (V.kv) and of a table (V.table) are written with it. The reading's box is also
   never narrower than it has been (`room(n)` keeps it for n digits from the start), so its words keep their place. */
V.fixed = t => typeof t === 'string' || typeof t === 'number' ? [...String(t)].map(ch => ch >= '0' && ch <= '9' ? el('i', 'v-d', ch) : ch) : t;
V.read = (words) => {
  const b = el('b'), s = el('span', null, words), e = el('div', 'v-read', [b, s]), text = Object.getOwnPropertyDescriptor(Node.prototype, 'textContent');
  let was = null, wide = 0;
  const shapes = new Set();
  const keep = () => { if (e.classList.contains('is-stack')) return 0; const w = b.offsetWidth; if (w > wide) { wide = w; b.style.minWidth = w + 'px'; } return w; };
  Object.defineProperty(b, 'textContent', { get() { return text.get.call(b); }, set(v) {
    const t = String(v ?? ''); if (t && t === was) return; was = t;
    b.replaceChildren(...V.fixed(t));
    /* The box is measured when the number takes a shape it has not had: its digits are of one width, so a number that
       differs in its digits alone is as wide. To measure lays the page out there and then, and the page around a frame
       with it: not a thing to do at every generation. */
    const shape = t.replace(/[0-9]/g, '0');
    if (t && !shapes.has(shape) && keep()) shapes.add(shape);
  } });
  e.num = b; e.words = s; e.hold = keep; e.room = n => { b.style.minWidth = (n * .53).toFixed(2) + 'em'; };
  return e;
};
V.keys = (items) => el('div', 'v-keys', items.map(([sw, text, kind]) => el('span', 'v-key', [el('i', kind ? 'is-' + kind : null, null, { style: `--sw:${sw}` }), text])));
/* names and numbers; returns the element and a setter per name */
V.kv = (rows) => {
  const e = el('div', 'v-kv'), set = {};
  for (const r of rows) {
    if (typeof r === 'string') { e.append(V.h(r)); continue; }
    const b = el('b');
    e.append(el('span', null, r[1]), b);
    set[r[0]] = (v, unit) => V.set(b, unit ? [V.fixed(v), el('small', null, unit)] : V.fixed(v));
    if (r[2] != null) set[r[0]](r[2], r[3]);
  }
  e.put = set; return e;
};
V.terms = (list) => el('dl', 'v-terms', list.map(([t, d]) => el('div', null, [el('dt', null, t), el('dd', null, d)])));
/* `rows`: the rows the table keeps room for. It is never shorter than it has been either: a list that grows and
   shrinks with the data moves what is under it. */
V.table = (head, cls, rows = 0) => {
  const tb = el('tbody'), t = el('table', 'v-t' + (cls ? ' ' + cls : ''), [el('thead', null, el('tr', null, head.map(h => el('th', null, h)))), tb]);
  let most = rows;
  t.fill = (list) => {
    tb.textContent = ''; for (const r of list) tb.append(el('tr', r.on ? 'is-on' : null, (r.cells || r).map(c => (c instanceof Node && c.tagName === 'TD') ? c : el('td', null, V.fixed(c)))));
    most = Math.max(most, list.length);
    for (let i = list.length; i < most; i++) tb.append(el('tr', 'is-pad', head.map((_, k) => el('td', null, k ? '' : '\u00a0'))));
  };
  return t;
};
V.td = (t, cls) => el('td', cls, t);
/* bars, one a sample, the newest at the right and lit: `bw` pixels a bar with a pixel between */
V.meter = (w, h, bw = 3) => {
  const n = Math.floor(w / bw), svg = sv('svg', { width: n * bw, height: h, viewBox: `0 0 ${n * bw} ${h}` }), p = sv('path', { class: 'k-c-bar' }), q = sv('path', { class: 'k-c-bar is-now' });
  svg.append(p, q);
  return { svg, n, w: n * bw, set(vals, max, left) {                // left: a bar a fixed place from the left, where the bars are parts of one whole
    let d = '', last = '';
    for (let i = 0; i < vals.length; i++) {
      const hh = Math.max(1, Math.round(vals[i] / max * h)), s = `M${(left ? i : n - vals.length + i) * bw},${h - hh}h${bw - 1}v${hh}h${1 - bw}z`;
      if (i === vals.length - 1) last = s; else d += s;
    }
    p.setAttribute('d', d); q.setAttribute('d', last);
  } };
};
/* a series against a plot's axes, as the lowest and the highest value of every pixel column: fn(i) for i in i0..i1 */
V.hull = (P, i0, i1, fn) => {
  let d = '', cx = null, lo = 0, hi = 0, a = 0, b = 0;
  const out = () => { if (cx != null) d += (d ? 'L' : 'M') + cx + ',' + a.toFixed(1) + (lo !== hi ? `L${cx},${lo.toFixed(1)}L${cx},${hi.toFixed(1)}L${cx},${b.toFixed(1)}` : ''); };
  for (let i = i0; i <= i1; i++) {
    const x = Math.round(P.X(i)), y = P.Y(fn(i));
    if (x !== cx) { out(); cx = x; lo = hi = a = y; }
    if (y < lo) lo = y; if (y > hi) hi = y; b = y;
  }
  out(); return d;
};
/* the layout of a maximized visual: the numbers at the left, the picture, the terms and what else at the right */
V.wide = (body, left, mid, right, lw = 300, rw = 340) => {
  const L = el('div', 'v-side', left, { style: `width:${lw}px` }), M = el('div', 'v-col v-grow', mid, { style: '--g:18px' }), R = el('div', 'v-side', right, { style: `width:${rw}px` });
  body.append(el('div', 'v-row', [L, M, R], { style: '--g:36px;height:100%' }));
  return { L, M, R, mw: body.clientWidth - lw - rw - 72 };
};
V.stage = (w, h, kids, a) => el('div', 'v-stage', kids, Object.assign({ style: `width:${w}px;height:${h}px` }, a));
V.canvas = (w, h, cls) => { const c = el('canvas', cls || null, null, { width: w, height: h, style: `width:${w}px;height:${h}px` }); c.ctx = c.getContext('2d'); return c; };

/* the layout, checked (a tool of the mockups' maker): what leaves its panel's body, and words that lie on words */
V.audit = () => {
  const out = [], box = e => e.getBoundingClientRect();
  for (const p of document.querySelectorAll('.v-panel')) {
    const step = p.dataset.step, B = box(p.querySelector('.v-body')), texts = [];
    const walk = document.createTreeWalker(p, NodeFilter.SHOW_TEXT);
    for (let n = walk.nextNode(); n; n = walk.nextNode()) {
      if (!n.textContent.trim()) continue;
      const pe = n.parentElement, cs = getComputedStyle(pe);
      if (cs.visibility === 'hidden' || cs.display === 'none' || pe.closest('.k-ctl')) continue;
      const r = document.createRange(); r.selectNodeContents(n);
      for (const b of r.getClientRects()) if (b.width > 1 && b.height > 1) texts.push({ b, t: n.textContent.trim().slice(0, 28), e: pe });
    }
    for (const e of p.querySelectorAll('.v-body *')) {
      if (e.children.length && !/^(canvas|svg)$/i.test(e.tagName)) continue;
      if (e.closest('svg') && e.tagName.toLowerCase() !== 'svg' && e.tagName.toLowerCase() !== 'text') continue;
      const b = box(e);
      if (!b.width || !b.height) continue;
      if (b.left < B.left - 1.5 || b.right > B.right + 1.5 || b.top < B.top - 1.5 || b.bottom > B.bottom + 1.5)
        out.push(`step ${step}: <${e.tagName.toLowerCase()}${e.className && e.className.baseVal == null ? '.' + String(e.className).split(' ')[0] : ''}> "${(e.textContent || '').trim().slice(0, 24)}" leaves the body by ${[B.left - b.left, b.right - B.right, B.top - b.top, b.bottom - B.bottom].map(v => Math.max(0, Math.round(v))).join('/')} (l/r/t/b)`);
    }
    for (let i = 0; i < texts.length; i++) for (let k = i + 1; k < texts.length; k++) {
      const a = texts[i].b, b = texts[k].b, w = Math.min(a.right, b.right) - Math.max(a.left, b.left), h = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
      if (w > 2 && h > 3 && texts[i].e !== texts[k].e && !texts[i].e.contains(texts[k].e) && !texts[k].e.contains(texts[i].e)) out.push(`step ${step}: "${texts[i].t}" lies on "${texts[k].t}" (${Math.round(w)} x ${Math.round(h)})`);
    }
  }
  return out;
};

// ---- a page ---------------------------------------------------------------------------------------------------------------------
const NOTES = { 1: 'its one reading', 2: 'its picture, with axes and a legend', 3: 'every mark named, a tick at every step of its scale',
  4: 'maximized: the numbers it is drawn from, its terms, the series the smaller steps left out' };
function panel(conf, n, w, h) {
  const lamp = el('i', `k-lamp is-${conf.family} is-on`, null, { style: `--p:${conf.mask}` });
  const ctl = el('span', 'k-ctl', conf.buttons.map(([icon, label]) => { const i = el('i', null, null, { title: label }); i.innerHTML = `<svg class="k-icon" aria-hidden="true"><use href="#i-${icon}"/></svg>`; return i; }));
  const head = n === 1 ? el('div', 'hd', [el('p', 'k-tag th', [lamp, conf.name]), ctl]) : el('div', 'hd', [el('div', 'k-head', [lamp, conf.name]), ctl]);
  const body = el('div', 'v-body'), gen = el('span', null, ' '), cost = el('span', null, ' ');   // the foot has its height before the body is measured
  const p = el('div', 'v-panel k-plate k-float k-s2 k-cut-tl k-cut-br k-bar-r k-panel k-pane', [head, body, el('div', 'v-foot k-cap', [gen, cost])],
    { style: `width:${w}px;height:${h}px`, 'data-step': n });
  return { p, body, gen, cost };
}
/* What a visual keeps of the run (a history, a sum since it began) is noted with every frame of the run, drawn or not.
   A panel off screen is not drawn: what a panel kept for itself had holes in it when the panel came back. */
V.noted = (env, fn) => { const next = env.next; env.next = () => { next(); fn(env); }; return env; };
V.start = async () => {
  const conf = V.conf, def = V.defs[conf.id], page = document.querySelector('.v-page');
  const hash = location.hash, mode = (hash.match(/small|max|embed/) || ['all'])[0];   // embed: all four in a frame of another page, each fitted to its width
  document.body.dataset.mode = mode;
  const still = V.still = /still/.test(hash) || matchMedia('(prefers-reduced-motion: reduce)').matches;
  const fail = e => { console.error(e); page.prepend(el('pre', 'v-err', String(e && e.stack || e))); };
  try {
    /* over the steps: where the visual is drawn, the part of the universe its data are of, what changes that part (mock_vis.py) */
    if (conf.where) { const w = el('div', 'v-where k-cap'); w.innerHTML = conf.where; page.append(w); }
    const steps = [];
    for (const n of [1, 2, 3, 4]) {
      if ((mode === 'small' && n === 4) || (mode === 'max' && n !== 4)) continue;
      const [w, h] = n === 4 ? [2560, 1372] : conf.sizes[n - 1];
      const P = panel(conf, n, w, h);
      const box = el('div', 'v-fit', P.p);
      const wrap = el('div', 'v-step', [el('div', 'v-note k-cap', [el('b', null, 'Step ' + n), NOTES[n], el('i', null, `${V.n(w)} × ${V.n(h)}`, { style: 'font-style:normal' })]), box], { 'data-step': n });
      page.append(wrap);
      steps.push(Object.assign(P, { n, w, h, wrap, box, seen: mode !== 'embed' }));    // in a frame, a panel plays once it is seen to be on screen
    }
    if (mode === 'embed') {
      /* a panel wider than the frame is drawn smaller, never cut; the frame's page is told the height this page needs */
      let was = -1;
      const fit = () => {
        const cs = getComputedStyle(page), W = page.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
        if (W === was) return; was = W;
        for (const s of steps) {
          const k = Math.min(1, W / s.w);
          s.p.style.transformOrigin = '0 0'; s.p.style.transform = k < 1 ? `scale(${k})` : '';
          s.box.style.width = Math.floor(s.w * k) + 'px'; s.box.style.height = Math.floor(s.h * k) + 'px';
        }
        if (parent !== window) parent.postMessage({ ghlVisual: conf.id, height: Math.ceil(page.getBoundingClientRect().height) }, '*');
      };
      fit(); addEventListener('resize', fit); new ResizeObserver(fit).observe(document.documentElement);
      addEventListener('message', e => { if (e.data && e.data.ghlFit) fit(); });       // the frame's page asks, when its own width changed
    }
    /* what starting the page takes, part by part, in ms */
    const T = V.times = { t: performance.now() }, lap = k => { const t = performance.now(); T[k] = Math.round(t - T.t); T.t = t; };
    if (document.fonts && document.fonts.ready) await document.fonts.ready;
    await V.load(Object.keys(V.packs));
    V.loadIcons(); lap('load');
    const env = await def.env(); lap('env');
    for (const s of steps) {
      s.bw = s.body.clientWidth; s.bh = s.body.clientHeight;
      s.update = def.steps[s.n](s.body, env, s) || (() => {}); lap('build' + s.n);
    }
    const io = new IntersectionObserver(es => { for (const e of es) { const s = steps.find(x => x.wrap === e.target); if (s) s.seen = e.isIntersecting; } });
    steps.forEach(s => io.observe(s.wrap));
    const draw = () => {
      for (const s of steps) {
        if (!s.seen && s.drawn) continue;
        s.update(env); s.drawn = true;
        V.set(s.gen, def.gen ? def.gen(env, s.n) : 'generation ' + V.n(env.g));
        const c = def.cost ? def.cost(env, s.n) : '';
        V.set(s.cost, s.n === 1 && typeof c === 'string' ? c.split(' · ').pop() : c);
      }
    };
    env.next(); lap('next'); draw(); lap('draw');
    V.env = env; V.steps = steps; V.tick = () => { env.next(); draw(); };
    document.body.dataset.ready = '1';
    if (!still) {
      let busy = false;
      setInterval(() => {
        if (busy || document.hidden || !steps.some(s => s.seen)) return;
        busy = true;
        try { V.tick(); } catch (e) { fail(e); } finally { busy = false; }
      }, 1000 / (def.fps || 10));
    }
  } catch (e) { fail(e); document.body.dataset.ready = 'error'; }
};
})();
