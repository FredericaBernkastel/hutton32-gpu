/* GHL: the runs the visuals' mockups are drawn from. Copied to ui/mock/vis by ui/tools/mock_vis.py: edit ui/tools/vis/env.js.

   A run is what a visual would fetch from the universe, frame by frame. Six of them:
     envA   plain cells, a generation a frame: the page steps `squares.rle` from generation 20,480 with the rule's network
     envB   the recursion, a step of 8 generations a frame: the same cells, with the engine's record of every request
     envC   the GPU's active tiles, a dispatch of 16 generations a frame (or a generation a frame, for one workgroup)
     envE   a turmite on the events, a generation a frame
     envW   wall time: a session, the races, the film, the timing by run length
     envM   wall time: a session with the machine's own counters beside it, ten samples a second
   Each checks the cells it computes against the engine's before anything is drawn, and again as it plays. */
'use strict';
(() => {
const V = window.V;

function simOf(A) {
  const j = A.j, sim = new V.Sim(j.net, j.frame[2], j.frame[3]);
  sim.load(A.b.cells0);
  for (let f = 1; f <= 8; f++) {
    sim.eval(); sim.advance();
    if (j.check[f] != null && V.fnv(sim.all()) !== j.check[f]) throw new Error(`the network's generation ${j.at + f} is not the engine's`);
  }
  sim.load(A.b.cells0);
  return sim;
}
function checkAt(sim, j, f) {
  if (j.check[f] != null && V.fnv(sim.all()) !== j.check[f]) throw new Error(`the network's generation ${j.at + f} is not the engine's`);
}
const base = A => {
  const j = A.j, [fx, fy, FW, FH] = j.frame;
  return { A, j, fx, fy, FW, FH, pal: V.pal32(j.palette), rgb: j.palette, net: j.net, at: j.at, g: j.at, f: -1, file: j.pattern, rule: j.rule,
    word: { x: j.word[0], y: j.word[1], q: (j.word[0] - fx) >> 5, r: j.word[1] - fy } };
};

// ---- plain cells ----------------------------------------------------------------------------------------------------------
/* `want`: what of the network is fetched with a generation (see Sim.eval); `every`: the counts are fetched with every
   so-many-th generation only */
V.envA = async (want = {}, every = 1) => {
  const A = V.packs.a, env = base(A), j = A.j, sim = env.sim = simOf(A), N = j.tiles.length;
  const T = new DataView(A.b.tiles.buffer), H = new DataView(A.b.hist.buffer);
  env.loop = j.loop; env.N = N; env.want = Object.assign({ trace: [env.word.r, env.word.q] }, want); env.every = every; env.counted = -1;
  /* a tile's strips in the generation shown: those stepped (a bit a strip of four rows), those that changed, and whether
     it was stepped at all and is on the list for the next generation */
  env.need = i => T.getUint16((env.f * N + i) * 5, true);
  env.chg = i => T.getUint16((env.f * N + i) * 5 + 2, true);
  env.flag = i => T.getUint8((env.f * N + i) * 5 + 4);
  /* a generation of the run so far: strips stepped, tiles stepped, strips changed */
  env.hist = g => [H.getUint16((g - 1) * 5, true), H.getUint8((g - 1) * 5 + 2), H.getUint16((g - 1) * 5 + 3, true)];
  env.strips = g => H.getUint16((g - 1) * 5, true);
  const live = new Uint16Array(N);
  env.live = () => {
    const c = sim.all(), W = env.FW;
    for (let i = 0; i < N; i++) {
      const x0 = j.tiles[i][0] - env.fx, y0 = j.tiles[i][1] - env.fy; let n = 0;
      for (let y = 0; y < 64; y++) { const o = (y0 + y) * W + x0; for (let x = 0; x < 64; x++) if (c[o + x]) n++; }
      live[i] = n;
    }
    return live;
  };
  const row = new Uint8Array(32);
  /* the 32 cells of the word, `dy` rows from it; `next`: one generation on */
  env.wordRow = (dy = 0, next = false) => Uint8Array.from(next ? sim.other(env.word.q * 32, env.word.r + dy, 32, 1, row) : sim.read(env.word.q * 32, env.word.r + dy, 32, 1, row));
  /* The generation before, around the word: its traced signals (env.S0) and the words of the five planes in the word's
     row and the rows and words beside it (env.wordPrev). What a visual shows as having turned on is weighed against
     these, so it is the same whether the visual was drawn in the generation before or not. Neither is there for the
     first generation of the run, nor where the run begins again. */
  const P0 = new Uint32Array(5 * 9), S0 = new Uint32Array(sim.S.length);
  let before = false;
  env.S0 = null;
  env.wordPrev = (k, dr = 0, dq = 0) => before ? P0[k * 9 + (dr + 1) * 3 + dq + 1] : null;
  /* the word's 32 cells the generation before, or null */
  env.wordRowPrev = () => { if (!before) return null; const o = new Uint8Array(32); for (let i = 0; i < 32; i++) for (let k = 0; k < 5; k++) o[i] |= (P0[k * 9 + 4] >>> i & 1) << k; return o; };
  env.next = () => {
    if (env.f >= 0) {
      for (let k = 0; k < 5; k++) for (let dr = -1; dr <= 1; dr++) for (let dq = -1; dq <= 1; dq++) {
        const q = env.word.q + dq, r = env.word.r + dr;
        P0[k * 9 + (dr + 1) * 3 + dq + 1] = q < 0 || q >= sim.nw || r < 0 || r >= sim.H ? 0 : sim.P[k][r * sim.nw + q];
      }
      S0.set(sim.S);
      sim.advance();
    }
    env.f++;
    before = env.f > 0;
    if (env.f >= env.loop) { env.f = 0; before = false; sim.load(A.b.cells0); } else checkAt(sim, j, env.f);
    env.S0 = before ? S0 : null;
    env.g = j.at + env.f;
    const w = Object.assign({}, env.want);
    if (w.count && env.f % env.every) delete w.count; else if (w.count) env.counted = env.g;
    const t = performance.now();
    sim.eval(w);
    env.ms = env.ms == null ? performance.now() - t : env.ms * .9 + (performance.now() - t) * .1;
  };
  return env;
};
V.costA = (env, key, every = 'fetched every generation') => `${every} · ${V.time(env.j.cost[key])}`;

// ---- the recursion ---------------------------------------------------------------------------------------------------------
V.envB = async () => {
  const A = V.packs.a, B = V.packs.b, env = base(A), j = A.j, sim = env.sim = simOf(A), n = env.FW * env.FH;
  env.B = B.j; env.loop = B.j.loop; env.step = 8;
  env.c0 = new Uint8Array(n); env.c4 = new Uint8Array(n); env.c8 = new Uint8Array(n);
  if (V.packs.breq) {
    const R = V.packs.breq, dv = new DataView(R.b.req.buffer), start = [0];
    for (const c of R.j.n) start.push(start[start.length - 1] + c);
    /* the step's requests: fn(level, outcome (0 found, 1 from its parts, 2 computed), wave, cx, cy), the centre in the frame */
    env.requests = fn => {
      for (let i = start[env.f]; i < start[env.f + 1]; i++) {
        const o = dv.getUint8(i * 6 + 1);
        fn(dv.getUint8(i * 6), o & 15, o >> 4, dv.getInt16(i * 6 + 2, true), dv.getInt16(i * 6 + 4, true));
      }
    };
  }
  const R = new DataView(B.b.recent.buffer);
  /* a step of the run's last ones (0 the oldest kept): hits, descends, brutes of a level */
  env.recent = (s, level) => { const o = (s * 33 + (level - 4) * 3) * 2; return [R.getUint16(o, true), R.getUint16(o + 2, true), R.getUint16(o + 4, true)]; };
  env.next = () => {
    env.f++;
    if (env.f >= env.loop || env.f === 0) { env.f = 0; sim.load(A.b.cells0); env.c8.set(sim.all()); }
    const t = env.c0; env.c0 = env.c8; env.c8 = t;
    for (let k = 0; k < 4; k++) { sim.eval(); sim.advance(); }
    env.c4.set(sim.all());
    for (let k = 0; k < 4; k++) { sim.eval(); sim.advance(); }
    env.c8.set(sim.all());
    checkAt(sim, j, 8 * (env.f + 1));
    env.row = B.j.rows[env.f]; env.g = env.row.generation; env.g0 = env.g - 8;
    env.table = l => env.row.tables.find(t => t.level === l);
  };
  return env;
};

// ---- the GPU's active tiles ---------------------------------------------------------------------------------------------
/* `lanes`: a generation a frame, with one tile's workgroup run beside the universe: its window of 4 x 80 lanes of one
   word, a band of rows that loses one above and one below with every generation, a lane whose nine words are empty
   skipped. Otherwise a dispatch a frame. */
V.envC = async (lanes = false) => {
  const A = V.packs.a, C = V.packs.c.j, env = base(A), j = A.j, sim = env.sim = simOf(A), n = env.FW * env.FH;
  const [TW, TH] = C.tile, K = C.k, NT = C.ntx * C.nty, [ftx, fty] = C.frame_tile, cols = env.FW / TW, rows = env.FH / TH;
  Object.assign(env, { C, TW, TH, K, d: -1, loop: C.dispatches.length, ftx, fty, cols, rows, count: new Uint8Array(NT), changed: new Uint8Array(NT),
    live: new Uint8Array(NT), now: new Uint8Array(NT), c0: new Uint8Array(n), c8: new Uint8Array(n), sums: { stepped: 0, changed: 0, live: 0, covered: 0 } });
  const flags = () => {
    const a = env.c0, b = env.c8, W = env.FW; let ch = 0, lv = 0;
    env.changed.fill(0); env.live.fill(0);
    for (let ty = 0; ty < rows; ty++) for (let tx = 0; tx < cols; tx++) {
      let c = 0, l = 0;
      for (let y = 0; y < TH && !(c && l); y++) { const o = (ty * TH + y) * W + tx * TW; for (let x = 0; x < TW; x++) { if (a[o + x] !== b[o + x]) c = 1; if (b[o + x]) l = 1; } }
      const i = (fty + ty) * C.ntx + ftx + tx; env.changed[i] = c; env.live[i] = l; ch += c; lv += l;
    }
    const D = C.dispatches[env.d];
    if (ch !== D.changed || lv !== D.live) throw new Error(`dispatch ${env.d}: ${ch} tiles changed and ${lv} live here, ${D.changed} and ${D.live} on the GPU`);
  };
  const begin = () => {
    env.d++;
    if (env.d >= env.loop || env.d === 0) { env.d = 0; sim.load(A.b.cells0); env.c8.set(sim.all()); env.count.fill(0); env.sums = { stepped: 0, changed: 0, live: 0, covered: 0 }; }
    const t = env.c0; env.c0 = env.c8; env.c8 = t;
    env.D = C.dispatches[env.d]; env.g0 = C.at + K * env.d;
    env.now.fill(0);
    for (const i of env.D.stepped) { env.now[i] = 1; env.count[i]++; }
  };
  const end = () => {
    env.c8.set(sim.all()); flags();
    const D = env.D, r = D.rect;
    env.sums.stepped += D.stepped.length; env.sums.changed += D.changed; env.sums.live += D.live; env.sums.covered += (r[2] - r[0]) * (r[3] - r[1]);
    if (env.d === 15) checkAt(sim, j, 256);
  };
  if (!lanes) {
    env.next = () => {
      begin();
      for (let k = 0; k < K; k++) { sim.eval(); sim.advance(); }
      env.g = env.g0 + K; end();
    };
    return env;
  }
  // one workgroup: the tile's window, stepped by the same network
  const [ltx, lty] = C.lanes_tile, HX = 32, HY = K, WW = TW + 2 * HX, WH = TH + 2 * HY, nw = WW >> 5;
  const win = new V.Sim(j.net, WW, WH), buf = new Uint8Array(WW * WH);
  const x0 = C.origin[0] + ltx * TW - HX - env.fx, y0 = C.origin[1] + lty * TH - HY - env.fy;   // the window in the frame
  Object.assign(env, { win, WW, WH, HX, HY, nw, wx0: x0, wy0: y0, ltx, lty, gi: K, lane: new Uint8Array(nw * WH), ran: 0, skipped: 0, tileOk: null,
    cells: new Uint8Array(WW * WH), totals: { ran: 0, skipped: 0 } });
  env.next = () => {
    if (env.gi >= K) {                                   // a new dispatch: the window is loaded from the grid
      if (env.d >= 0) end();
      begin(); env.gi = 0; env.g = env.g0;
      win.load(sim.read(x0, y0, WW, WH, buf)); env.cells.set(buf); env.lane.fill(0); env.ran = env.skipped = 0; env.totals = { ran: 0, skipped: 0 }; env.tileOk = null;
      return;
    }
    env.gi++; env.g = env.g0 + env.gi;
    const g = env.gi, P = win.P; let ran = 0, skipped = 0;
    env.lane.fill(0);
    for (let r = g; r < WH - g; r++) for (let q = 0; q < nw; q++) {
      let any = 0;
      for (let rr = r - 1; rr <= r + 1; rr++) for (let qq = Math.max(0, q - 1); qq <= Math.min(nw - 1, q + 1); qq++) { const i = rr * nw + qq; any |= P[0][i] | P[1][i] | P[2][i] | P[3][i] | P[4][i]; }
      env.lane[r * nw + q] = any ? 2 : 1; if (any) ran++; else skipped++;
    }
    win.eval();
    for (let k = 0; k < 5; k++) { for (let r = 0; r < WH; r++) if (r < g || r >= WH - g) for (let q = 0; q < nw; q++) win.Q[k][r * nw + q] = P[k][r * nw + q]; }
    win.advance(); win.read(0, 0, WW, WH, env.cells);
    env.ran = ran; env.skipped = skipped; env.totals.ran += ran; env.totals.skipped += skipped;
    sim.eval(); sim.advance();
    if (g === K) {                                        // the tile the workgroup writes back is the grid's
      const want = sim.read(x0 + HX, y0 + HY, TW, TH, new Uint8Array(TW * TH)); let ok = true;
      for (let y = 0; y < TH && ok; y++) for (let x = 0; x < TW; x++) if (env.cells[(y + HY) * WW + x + HX] !== want[y * TW + x]) { ok = false; break; }
      if (!ok) throw new Error(`dispatch ${env.d}: the workgroup's tile is not the grid's`);
      env.tileOk = true;
    }
  };
  return env;
};

// ---- a turmite on the events -----------------------------------------------------------------------------------------------
V.envE = async () => {
  const E = V.packs.e, j = E.j, [fx, fy, FW, FH] = j.frame;
  const dl = V.deltas(E.b.delta, j.frames - 1), ev = new DataView(E.b.events.buffer), at = [0];
  for (let f = 0, o = 0; f < j.frames; f++) { o += 4 + 4 * ev.getUint32(o, true); at.push(o); }
  const env = { E, j, fx, fy, FW, FH, pal: V.pal32(j.palette), rgb: j.palette, f: -1, loop: j.frames, cells: new Uint8Array(FW * FH), g: j.at, file: j.pattern, rule: j.rule };
  /* the cells the events evaluate in making the next generation: fn(x, y) in the frame */
  env.events = fn => { const o = at[env.f], c = ev.getUint32(o, true); for (let i = 0; i < c; i++) { const v = ev.getUint32(o + 4 + 4 * i, true); fn(v & 0xFFFF, v >>> 16); } return c; };
  env.series = g => E.b.series[g - 1];
  env.grid = g => { let a = j.grid[0][1]; for (const [from, cells] of j.grid) if (from <= g) a = cells; else break; return a; };
  env.next = () => {
    env.f++;
    if (env.f >= env.loop || env.f === 0) { env.f = 0; env.cells.set(E.b.cells0); }
    else for (const v of dl[env.f - 1]) env.cells[v >>> 8] = v & 255;
    env.g = j.at + env.f; env.n = j.rows[env.f][0]; env.us = j.rows[env.f][1];
  };
  return env;
};

// ---- wall time ----------------------------------------------------------------------------------------------------------------
/* `loop`: the seconds a page plays before it begins again; `still`: the moment shown when nothing moves */
V.envW = async (loop, still, from = 0) => {                         // from: the second of the session the page begins to play at
  const W = V.packs.w, env = { W, j: W.j, t: 0, loop, t0: performance.now(), turn: 0 };
  env.next = () => {
    if (V.still) { env.t = still; return; }
    const s = (performance.now() - env.t0) / 1000 + from;
    env.turn = Math.floor(s / loop); env.t = s - env.turn * loop;
  };
  return env;
};
// ---- the machine while a session plays ------------------------------------------------------------------------------------------
/* `still`: the moment shown when nothing moves; `from`: the second of the recording a page begins to play at. A row
   of the recording is `env.r`, its columns by name in `env.col`; `env.t` is the session's second, negative before
   it plays. */
V.envM = async (still, from = 0) => {
  const M = V.packs.m, j = M.j, col = {}, loop = j.before + j.seconds + j.after;
  j.columns.forEach((c, i) => { col[c] = i; });
  const env = { M, j, col, loop, t: 0, t0: performance.now(), file: j.pattern };
  env.index = (t = env.t) => Math.min(j.rows.length - 1, Math.max(0, Math.round((t + j.before) / j.every)));
  env.next = () => {
    env.t = V.still ? still : ((performance.now() - env.t0) / 1000 + from) % loop - j.before;
    env.r = j.rows[env.index()]; env.g = env.r[col.generation];
  };
  return env;
};
V.ENG = {
  recursion: { name: 'recursion', c: '--c-eng-recursion' }, cells: { name: 'plain cells', c: '--c-eng-tiles' }, 'gpu-tiles': { name: 'GPU tiles', c: '--c-eng-gpu' },
  events: { name: 'events', c: '--c-eng-events' }, gpu: { name: 'GPU tiles', c: '--c-eng-gpu' }, 'gpu-table': { name: 'GPU table', c: '--c-eng-gpu' },
};
})();
