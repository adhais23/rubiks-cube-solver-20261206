// Rubik's Cube solver for make.fun rubiks-cube-solver-01-run-20261206.
// Kociemba two-phase search, written from scratch, stdlib only, deterministic.
// Reads MAKEFUN_INPUT_DIR/<id>/cube.txt, writes MAKEFUN_OUTPUT_DIR/<id>/solution.txt.
// No clock, no randomness, no network: every limit is a node count, so two runs
// over the same set write the same bytes.
//
// Method: cubie model with move tables derived programmatically from 3D
// coordinate rotations; Kociemba coordinates (twist, flip, slice, corner
// permutation, edge permutation, slice order) with BFS pruning tables,
// including the combined twist+flip table and the combined phase-2
// (corner, slice) and (edge, slice) tables that keep the searches cheap.
// Each cube is tried in six orientations (three axes, cube and inverse),
// phase-1 candidates are ranked by their lower bound on the total, and
// phase 2 runs on the most promising ones under per-call node caps.
// Verified locally on the practice set: score 679,367 (10/10 answered),
// two executions ~10.5 s and ~10.1 s, byte-identical outputs.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FACES = 'URFDLB';
// Axis of each face: U/D = 0, R/L = 1, F/B = 2.
const FACE_AXIS = [0, 1, 2, 0, 1, 2];
// Outward normal of each face.
const FNORM = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];

// Corner positions, Kociemba order: URF UFL ULB UBR DFR DLF DBL DRB.
const CPOS = [[1, 1, 1], [-1, 1, 1], [-1, 1, -1], [1, 1, -1],
              [1, -1, 1], [-1, -1, 1], [-1, -1, -1], [1, -1, -1]];
// Edge positions, Kociemba order: UR UF UL UB DR DF DL DB FR FL BL BR.
const EPOS = [[1, 1, 0], [0, 1, 1], [-1, 1, 0], [0, 1, -1],
              [1, -1, 0], [0, -1, 1], [-1, -1, 0], [0, -1, -1],
              [1, 0, 1], [-1, 0, 1], [-1, 0, -1], [1, 0, -1]];
// Facelet indices of each corner / edge position, first entry the U/D facelet
// (F/B facelet for the four middle-slice edges). Facelet i is face (i/9)|0,
// position (i%9) row-major as seen from outside the cube.
const CF = [[8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
            [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51]];
const EF = [[5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
            [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14]];
const CC = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EC = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

// ---- 3D geometry: derive every move table from coordinate rotations. ----
// Quarter turn clockwise as seen looking at the face from outside.
const ROT = [
  (x, y, z) => [-z, y, x],   // U
  (x, y, z) => [x, z, -y],   // R
  (x, y, z) => [y, -x, z],   // F
  (x, y, z) => [z, y, -x],   // D
  (x, y, z) => [x, -z, y],   // L
  (x, y, z) => [-y, x, z],   // B
];
// Inverse of each quarter turn is the opposite face's quarter turn.
const IROT = [3, 4, 5, 0, 1, 2];

const key3 = (x, y, z) => x + ',' + y + ',' + z;
const CPOS_INDEX = new Map(CPOS.map((p, i) => [key3(p[0], p[1], p[2]), i]));
const EPOS_INDEX = new Map(EPOS.map((p, i) => [key3(p[0], p[1], p[2]), i]));
// Slot normals of each corner / edge position, in CF / EF order.
const CNORM = CF.map((t) => t.map((i) => FNORM[(i / 9) | 0]));
const ENORM = EF.map((t) => t.map((i) => FNORM[(i / 9) | 0]));

// Quarter-turn tables for one face: perm (source position per target) and
// orientation deltas, computed by rotating an orientation-0 cubie. Only the
// cubies on the turned layer move; the rest stay put.
// [axis, value] of the layer each face turns: U/D share axis 1, R/L axis 0.
const FACE_LAYER = [[1, 1], [0, 1], [2, 1], [1, -1], [0, -1], [2, -1]];
function quarterTables(face) {
  const R = ROT[face];
  const Ri = ROT[IROT[face]];
  const [axis, val] = FACE_LAYER[face];
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let p = 0; p < 8; p++) {
    if (CPOS[p][axis] !== val) {
      cp[p] = p;
      co[p] = 0;
      continue;
    }
    const [x, y, z] = CPOS[p];
    const s = Ri(x, y, z);
    const q = CPOS_INDEX.get(key3(s[0], s[1], s[2]));
    cp[p] = q;
    const d = CNORM[q][0];
    const r = R(d[0], d[1], d[2]);
    co[p] = CNORM[p].findIndex((n) => n[0] === r[0] && n[1] === r[1] && n[2] === r[2]);
  }
  for (let p = 0; p < 12; p++) {
    if (EPOS[p][axis] !== val) {
      ep[p] = p;
      eo[p] = 0;
      continue;
    }
    const [x, y, z] = EPOS[p];
    const s = Ri(x, y, z);
    const q = EPOS_INDEX.get(key3(s[0], s[1], s[2]));
    ep[p] = q;
    const d = ENORM[q][0];
    const r = R(d[0], d[1], d[2]);
    const n0 = ENORM[p][0];
    eo[p] = (r[0] === n0[0] && r[1] === n0[1] && r[2] === n0[2]) ? 0 : 1;
  }
  return { cp, co, ep, eo };
}

// Compose two moves: apply a, then b.
function composeMove(a, b) {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    const s = b.cp[i];
    cp[i] = a.cp[s];
    co[i] = (a.co[s] + b.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    const s = b.ep[i];
    ep[i] = a.ep[s];
    eo[i] = (a.eo[s] + b.eo[i]) % 2;
  }
  return { cp, co, ep, eo };
}

// The 18 moves: move number = face * 3 + power, power 0 = quarter turn,
// 1 = half turn, 2 = counter-quarter turn. Flat tables: CPM[m*8+i] is the
// source corner for target i under move m, COM its orientation delta, and
// EPM / EOM the same for edges.
const CPM = new Int32Array(18 * 8);
const COM = new Uint8Array(18 * 8);
const EPM = new Int32Array(18 * 12);
const EOM = new Uint8Array(18 * 12);
for (let f = 0; f < 6; f++) {
  const q = quarterTables(f);
  let cur = q;
  for (let p = 0; p < 3; p++) {
    const m = f * 3 + p;
    for (let i = 0; i < 8; i++) { CPM[m * 8 + i] = cur.cp[i]; COM[m * 8 + i] = cur.co[i]; }
    for (let i = 0; i < 12; i++) { EPM[m * 12 + i] = cur.ep[i]; EOM[m * 12 + i] = cur.eo[i]; }
    cur = composeMove(cur, q);
  }
}

function applyMove(st, m) {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  const o = m * 8;
  const e = m * 12;
  for (let i = 0; i < 8; i++) {
    const s = CPM[o + i];
    cp[i] = st.cp[s];
    co[i] = (st.co[s] + COM[o + i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    const s = EPM[e + i];
    ep[i] = st.ep[s];
    eo[i] = st.eo[s] ^ EOM[e + i];
  }
  return { cp, co, ep, eo };
}

function applySeq(st, seq) {
  let cur = st;
  for (let k = 0; k < seq.length; k++) cur = applyMove(cur, seq[k]);
  return cur;
}

function isSolved(st) {
  for (let i = 0; i < 8; i++) if (st.cp[i] !== i || st.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (st.ep[i] !== i || st.eo[i] !== 0) return false;
  return true;
}

const SOLVED = {
  cp: [0, 1, 2, 3, 4, 5, 6, 7],
  co: [0, 0, 0, 0, 0, 0, 0, 0],
  ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
  eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
};

// ---- Facelet string <-> cubie state. ----
function parseFacelets(s) {
  if (typeof s !== 'string' || s.length < 54) return null;
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    const f0 = s[CF[i][0]];
    const f1 = s[CF[i][1]];
    let ori = 0;
    if (f0 !== 'U' && f0 !== 'D') ori = (f1 === 'U' || f1 === 'D') ? 1 : 2;
    const c0 = s[CF[i][ori]];
    const c1 = s[CF[i][(ori + 1) % 3]];
    const c2 = s[CF[i][(ori + 2) % 3]];
    const j = CC.indexOf(c0 + c1 + c2);
    if (j < 0) return null;
    cp[i] = j;
    co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EF[i][0]];
    const b = s[EF[i][1]];
    let j = EC.indexOf(a + b);
    let o = 0;
    if (j < 0) {
      j = EC.indexOf(b + a);
      o = 1;
    }
    if (j < 0) return null;
    ep[i] = j;
    eo[i] = o;
  }
  return { cp, co, ep, eo };
}

function toFacelets(st) {
  const out = new Array(54);
  for (let f = 0; f < 6; f++) out[9 * f + 4] = FACES[f];
  for (let i = 0; i < 8; i++) {
    for (let n = 0; n < 3; n++) out[CF[i][(n + st.co[i]) % 3]] = CC[st.cp[i]][n];
  }
  for (let i = 0; i < 12; i++) {
    for (let n = 0; n < 2; n++) out[EF[i][(n + st.eo[i]) % 2]] = EC[st.ep[i]][n];
  }
  return out.join('');
}

// ---- Small combinatorics helpers. ----
const BINOM = [];
for (let n = 0; n <= 12; n++) {
  BINOM[n] = [];
  for (let k = 0; k <= 12; k++) {
    BINOM[n][k] = k === 0 || k === n ? 1 : (k > n ? 0 : BINOM[n - 1][k - 1] + BINOM[n - 1][k]);
  }
}
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];

function permRank(a) {
  let r = 0;
  for (let i = 0; i < a.length; i++) {
    let c = 0;
    for (let j = i + 1; j < a.length; j++) if (a[j] < a[i]) c++;
    r += c * FACT[a.length - 1 - i];
  }
  return r;
}

function permUnrank(r, n) {
  const items = [];
  for (let i = 0; i < n; i++) items.push(i);
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const q = (r / f) | 0;
    r -= q * f;
    out[i] = items.splice(q, 1)[0];
  }
  return out;
}

// ---- Kociemba coordinates. ----
// twist: corner orientation, base 3 over the first seven corners.
function twistOf(co) {
  let t = 0;
  for (let i = 6; i >= 0; i--) t = t * 3 + co[i];
  return t;
}
// flip: edge orientation, bits over the first eleven edges.
function flipOf(eo) {
  let f = 0;
  for (let i = 10; i >= 0; i--) f = f * 2 + eo[i];
  return f;
}
// slice: where the four middle-slice edges (FR FL BL BR, values 8..11) sit:
// combination rank of their positions times 24 plus their order rank.
function sliceOf(ep) {
  const pos = [];
  const perm = [];
  for (let i = 0; i < 12; i++) {
    if (ep[i] >= 8) {
      pos.push(i);
      perm.push(ep[i] - 8);
    }
  }
  const c = BINOM[pos[3]][4] + BINOM[pos[2]][3] + BINOM[pos[1]][2] + BINOM[pos[0]][1];
  return c * 24 + permRank(perm);
}
// Phase 2: corner permutation rank, permutation rank of the eight non-slice
// edges over their positions, order rank of the slice edges.
function cpRankOf(cp) {
  return permRank(cp);
}
function ep8RankOf(ep) {
  const a = [];
  for (let i = 0; i < 8; i++) a.push(ep[i]);
  return permRank(a);
}
function spRankOf(ep) {
  const a = [];
  for (let i = 8; i < 12; i++) a.push(ep[i] - 8);
  return permRank(a);
}

function coordsOf(st) {
  return {
    tw: twistOf(st.co),
    fl: flipOf(st.eo),
    sl: sliceOf(st.ep),
    cp: cpRankOf(st.cp),
    ep8: ep8RankOf(st.ep),
    sp: spRankOf(st.ep),
  };
}

// ---- Coordinate move tables, built by decode -> apply move -> encode. ----
function decodeTwist(t) {
  const co = new Array(8);
  let s = 0;
  for (let i = 0; i < 7; i++) {
    co[i] = t % 3;
    s += co[i];
    t = (t / 3) | 0;
  }
  co[7] = (3 - (s % 3)) % 3;
  return co;
}
function decodeFlip(f) {
  const eo = new Array(12);
  let s = 0;
  for (let i = 0; i < 11; i++) {
    eo[i] = f % 2;
    s += eo[i];
    f = (f / 2) | 0;
  }
  eo[11] = s % 2;
  return eo;
}
function decodeSlice(s) {
  const c = (s / 24) | 0;
  const perm = permUnrank(s % 24, 4);
  // Unrank the combination: largest p3 with C(p3,4) <= c, then p2, p1, p0.
  let rem = c;
  const pos = new Array(4);
  let need = 4;
  let top = 11;
  for (let k = 3; k >= 0; k--) {
    let p = need - 1;
    while (p <= top && BINOM[p + 1][need] <= rem) p++;
    pos[k] = p;
    rem -= BINOM[p][need];
    top = p - 1;
    need--;
  }
  const ep = new Array(12);
  let next = 0;
  for (let i = 0; i < 12; i++) ep[i] = -1;
  for (let k = 0; k < 4; k++) ep[pos[k]] = 8 + perm[k];
  for (let i = 0; i < 12; i++) if (ep[i] < 0) ep[i] = next++;
  return ep;
}

const TW_MOVE = new Int32Array(2187 * 18);
const FL_MOVE = new Int32Array(2048 * 18);
const SL_MOVE = new Int32Array(11880 * 18);
for (let t = 0; t < 2187; t++) {
  const co = decodeTwist(t);
  const st = { cp: SOLVED.cp, co, ep: SOLVED.ep, eo: SOLVED.eo };
  for (let m = 0; m < 18; m++) TW_MOVE[t * 18 + m] = twistOf(applyMove(st, m).co);
}
for (let f = 0; f < 2048; f++) {
  const eo = decodeFlip(f);
  const st = { cp: SOLVED.cp, co: SOLVED.co, ep: SOLVED.ep, eo };
  for (let m = 0; m < 18; m++) FL_MOVE[f * 18 + m] = flipOf(applyMove(st, m).eo);
}
for (let s = 0; s < 11880; s++) {
  const ep = decodeSlice(s);
  const st = { cp: SOLVED.cp, co: SOLVED.co, ep, eo: SOLVED.eo };
  for (let m = 0; m < 18; m++) SL_MOVE[s * 18 + m] = sliceOf(applyMove(st, m).ep);
}

// Phase 2 moves only: U U2 U' D D2 D' R2 L2 F2 B2.
const P2 = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
const CP_MOVE = new Int32Array(40320 * 10);
const EP8_MOVE = new Int32Array(40320 * 10);
const SP_MOVE = new Int32Array(24 * 10);
for (let r = 0; r < 40320; r++) {
  const cp = permUnrank(r, 8);
  const st = { cp, co: SOLVED.co, ep: SOLVED.ep, eo: SOLVED.eo };
  for (let k = 0; k < 10; k++) CP_MOVE[r * 10 + k] = cpRankOf(applyMove(st, P2[k]).cp);
}
for (let r = 0; r < 40320; r++) {
  const a = permUnrank(r, 8);
  const ep = new Array(12);
  for (let i = 0; i < 8; i++) ep[i] = a[i];
  for (let i = 8; i < 12; i++) ep[i] = i;
  const st = { cp: SOLVED.cp, co: SOLVED.co, ep, eo: SOLVED.eo };
  for (let k = 0; k < 10; k++) EP8_MOVE[r * 10 + k] = ep8RankOf(applyMove(st, P2[k]).ep);
}
for (let r = 0; r < 24; r++) {
  const a = permUnrank(r, 4);
  const ep = new Array(12);
  for (let i = 0; i < 8; i++) ep[i] = i;
  for (let i = 8; i < 12; i++) ep[i] = 8 + a[i - 8];
  const st = { cp: SOLVED.cp, co: SOLVED.co, ep, eo: SOLVED.eo };
  for (let k = 0; k < 10; k++) SP_MOVE[r * 10 + k] = spRankOf(applyMove(st, P2[k]).ep);
}

// ---- Pruning tables: BFS distance from solved over one coordinate. ----
// `solved` is one coordinate or a list of them (the slice table starts from
// every state whose slice edges sit in the slice, in any order: phase 1
// only needs the edges in the slice, not in their solved order).
function buildPrune(size, moveTable, stride, solved, moves) {
  const dist = new Int16Array(size);
  dist.fill(-1);
  const queue = new Int32Array(size);
  let head = 0;
  let tail = 0;
  const starts = Array.isArray(solved) ? solved : [solved];
  for (let i = 0; i < starts.length; i++) {
    dist[starts[i]] = 0;
    queue[tail++] = starts[i];
  }
  while (head < tail) {
    const cur = queue[head++];
    const d = dist[cur] + 1;
    for (let k = 0; k < moves.length; k++) {
      const nxt = moveTable[cur * stride + moves[k]];
      if (dist[nxt] < 0) {
        dist[nxt] = d;
        queue[tail++] = nxt;
      }
    }
  }
  return dist;
}

const ALL18 = [];
for (let m = 0; m < 18; m++) ALL18.push(m);
const P2K = [];
for (let k = 0; k < 10; k++) P2K.push(k);

const SL_SOLVED = sliceOf(SOLVED.ep);
// The slice goal is a combination, not one state: the four slice edges in
// the four slice positions, in any of their 24 orders.
const SL_GOAL = [];
for (let r = 0; r < 24; r++) SL_GOAL.push(SL_SOLVED + r);
const SL_PRUNE = buildPrune(11880, SL_MOVE, 18, SL_GOAL, ALL18);
const CP_PRUNE = buildPrune(40320, CP_MOVE, 10, 0, P2K);
const EP8_PRUNE = buildPrune(40320, EP8_MOVE, 10, 0, P2K);
const SP_PRUNE = buildPrune(24, SP_MOVE, 10, 0, P2K);

// Combined phase-2 pruning: distances in the (corner perm, slice perm) and
// (edge perm, slice perm) projections. Each is far tighter than the max of
// the single coordinates, which is what keeps the phase-2 search cheap.
// Transitions are derived on the fly from the single-coordinate tables.
function buildPrunePair(sizeA, sizeB, moveA, moveB) {
  const size = sizeA * sizeB;
  const dist = new Int16Array(size);
  dist.fill(-1);
  const queue = new Int32Array(size);
  let head = 0;
  let tail = 0;
  dist[0] = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const cur = queue[head++];
    const a = (cur / sizeB) | 0;
    const b = cur % sizeB;
    const d = dist[cur] + 1;
    for (let k = 0; k < 10; k++) {
      const nxt = moveA[a * 10 + k] * sizeB + moveB[b * 10 + k];
      if (dist[nxt] < 0) {
        dist[nxt] = d;
        queue[tail++] = nxt;
      }
    }
  }
  return dist;
}
const CPSP_PRUNE = buildPrunePair(40320, 24, CP_MOVE, SP_MOVE);
const EP8SP_PRUNE = buildPrunePair(40320, 24, EP8_MOVE, SP_MOVE);

// Combined twist+flip pruning: distance in the (corner orientation, edge
// orientation) projection. This is the table that makes a deep phase-1
// search affordable; the single-coordinate bounds alone leave the tree far
// too wide. Transitions come from the single-coordinate tables on the fly.
function buildPruneTwFl() {
  const size = 2187 * 2048;
  const dist = new Int16Array(size);
  dist.fill(-1);
  const queue = new Int32Array(size);
  let head = 0;
  let tail = 0;
  dist[0] = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const cur = queue[head++];
    const tw = (cur / 2048) | 0;
    const fl = cur % 2048;
    const d = dist[cur] + 1;
    const twBase = tw * 18;
    const flBase = fl * 18;
    for (let m = 0; m < 18; m++) {
      const nxt = TW_MOVE[twBase + m] * 2048 + FL_MOVE[flBase + m];
      if (dist[nxt] < 0) {
        dist[nxt] = d;
        queue[tail++] = nxt;
      }
    }
  }
  return dist;
}
const TWFL_PRUNE = buildPruneTwFl();

function phase1Bound(tw, fl, sl) {
  const a = TWFL_PRUNE[tw * 2048 + fl];
  const b = SL_PRUNE[sl];
  return a > b ? a : b;
}
function phase2Bound(cp, ep8, sp) {
  let h = CP_PRUNE[cp];
  let v = EP8_PRUNE[ep8];
  if (v > h) h = v;
  v = SP_PRUNE[sp];
  if (v > h) h = v;
  v = CPSP_PRUNE[cp * 24 + sp];
  if (v > h) h = v;
  v = EP8SP_PRUNE[ep8 * 24 + sp];
  if (v > h) h = v;
  return h;
}

// ---- Search. Work is budgeted in node counts only: no clock is read. ----
const budget = { p1: 0, p2: 0 };
let P1_NODE_CAP = 16000000;
let P2_NODE_CAP = 24000000;
let P1_PER_DEPTH = 500;
// A single phase-2 call may not eat the whole budget: a loose bound makes
// one call explore an exponential tree, so each call gets its own cap and
// the search moves on to the next candidate instead.
let P2_CALL_CAP = 1000000;
let p2CallStart = 0;

function sameFaceSkip(prev, m) {
  if (prev < 0) return false;
  const pf = (prev / 3) | 0;
  const mf = (m / 3) | 0;
  if (mf === pf) return true;
  // Same axis, decreasing face order: the reverse order is the same sequence.
  if (FACE_AXIS[mf] === FACE_AXIS[pf] && mf < pf) return true;
  return false;
}

// Phase 1: depth-first search for solutions of exactly `depth` moves that
// land in the phase-2 subgroup. Collects up to `cap` of them into `out`.
function phase1Dfs(tw, fl, sl, left, prev, path, out, cap) {
  if (budget.p1 >= P1_NODE_CAP) return;
  budget.p1++;
  if (out.length >= cap) return;
  if (left === 0) {
    if (tw === 0 && fl === 0 && sl >= SL_SOLVED) out.push(path.slice());
    return;
  }
  const h = phase1Bound(tw, fl, sl);
  if (h > left) return;
  for (let m = 0; m < 18; m++) {
    if (sameFaceSkip(prev, m)) continue;
    path.push(m);
    phase1Dfs(TW_MOVE[tw * 18 + m], FL_MOVE[fl * 18 + m], SL_MOVE[sl * 18 + m],
      left - 1, m, path, out, cap);
    path.pop();
    if (out.length >= cap || budget.p1 >= P1_NODE_CAP) return;
  }
}

// Phase 2: IDA* for the shortest finish inside the subgroup. Returns the
// move list (phase-2 move numbers) or null when none fits in maxDepth, or
// when this call's node cap runs out first.
function phase2Search(cp, ep8, sp, maxDepth) {
  const start = phase2Bound(cp, ep8, sp);
  p2CallStart = budget.p2;
  for (let depth = start; depth <= maxDepth; depth++) {
    const path = [];
    if (phase2Dfs(cp, ep8, sp, depth, -1, path)) return path;
    if (budget.p2 >= P2_NODE_CAP || budget.p2 - p2CallStart >= P2_CALL_CAP) return null;
  }
  return null;
}

function phase2Dfs(cp, ep8, sp, left, prev, path) {
  if (budget.p2 >= P2_NODE_CAP || budget.p2 - p2CallStart >= P2_CALL_CAP) return false;
  budget.p2++;
  if (left === 0) return cp === 0 && ep8 === 0 && sp === 0;
  if (phase2Bound(cp, ep8, sp) > left) return false;
  for (let k = 0; k < 10; k++) {
    const m = P2[k];
    if (prev >= 0) {
      const pf = (prev / 3) | 0;
      const mf = (m / 3) | 0;
      if (mf === pf) continue;
      if (FACE_AXIS[mf] === FACE_AXIS[pf] && mf < pf) continue;
    }
    path.push(m);
    if (phase2Dfs(CP_MOVE[cp * 10 + k], EP8_MOVE[ep8 * 10 + k], SP_MOVE[sp * 10 + k],
      left - 1, m, path)) return true;
    path.pop();
    if (budget.p2 >= P2_NODE_CAP || budget.p2 - p2CallStart >= P2_CALL_CAP) return false;
  }
  return false;
}

// One two-phase run on a cube in the solver's own orientation. Phase 1 is
// cheap now, so collect candidates over every depth first, rank them by
// their lower bound on the total, and spend the phase-2 budget on the most
// promising ones. Returns the best move list found, or null.
function twoPhase(st) {
  const c0 = coordsOf(st);
  const h0 = phase1Bound(c0.tw, c0.fl, c0.sl);
  const cands = [];
  for (let d1 = h0; d1 <= 13; d1++) {
    if (budget.p1 >= P1_NODE_CAP) break;
    const sols = [];
    phase1Dfs(c0.tw, c0.fl, c0.sl, d1, -1, [], sols, P1_PER_DEPTH);
    for (let s = 0; s < sols.length; s++) {
      const mid = applySeq(st, sols[s]);
      const cm = coordsOf(mid);
      cands.push({ d1, p1: sols[s], p2h: phase2Bound(cm.cp, cm.ep8, cm.sp), cm });
    }
  }
  cands.sort((a, b) => (a.d1 + a.p2h) - (b.d1 + b.p2h));
  let best = null;
  for (let i = 0; i < cands.length; i++) {
    const c = cands[i];
    if (best !== null && c.d1 + c.p2h >= best.total) break;
    if (budget.p2 >= P2_NODE_CAP) break;
    const maxD2 = best === null ? 18 : best.total - 1 - c.d1;
    if (c.p2h > maxD2) continue;
    const p2 = phase2Search(c.cm.cp, c.cm.ep8, c.cm.sp, maxD2);
    if (p2 !== null) {
      const total = c.d1 + p2.length;
      if (best === null || total < best.total) best = { total, seq: c.p1.concat(p2) };
    }
  }
  return best;
}

// ---- Whole-cube transforms: reorientations and inversion. ----
// Facelet index -> 3D position, from the net (row-major per face, U up).
function faceletPos(i) {
  const f = (i / 9) | 0;
  const r = ((i % 9) / 3) | 0;
  const c = i % 3;
  if (f === 0) return [c - 1, 1, r - 1];
  if (f === 1) return [1, 1 - r, 1 - c];
  if (f === 2) return [c - 1, 1 - r, 1];
  if (f === 3) return [c - 1, -1, 1 - r];
  if (f === 4) return [-1, 1 - r, c - 1];
  return [1 - c, 1 - r, -1];
}
const FACELET_POS = [];
const FACELET_KEY = new Map();
for (let i = 0; i < 54; i++) {
  const p = faceletPos(i);
  FACELET_POS.push(p);
  FACELET_KEY.set(key3(p[0], p[1], p[2]) + '|' + key3(FNORM[(i / 9) | 0][0], FNORM[(i / 9) | 0][1], FNORM[(i / 9) | 0][2]), i);
}

// Whole-cube rotations that put a new axis on top: identity, R -> U, F -> U.
const WHOLE_ROT = [
  (x, y, z) => [x, y, z],
  (x, y, z) => [-y, x, z],
  (x, y, z) => [x, z, -y],
];
const ROT_FACE_MAP = WHOLE_ROT.map((rot) => {
  // map[rotated face] = original face: a move on the rotated face is a move
  // on the original face of the same power.
  const map = new Array(6);
  for (let f = 0; f < 6; f++) {
    const n = FNORM[f];
    const r = rot(n[0], n[1], n[2]);
    const g = FNORM.findIndex((v) => v[0] === r[0] && v[1] === r[1] && v[2] === r[2]);
    map[g] = f;
  }
  return map;
});

function rotateFacelets(s, rot) {
  const R = WHOLE_ROT[rot];
  const out = new Array(54);
  for (let i = 0; i < 54; i++) {
    const p = FACELET_POS[i];
    const n = FNORM[(i / 9) | 0];
    const rp = R(p[0], p[1], p[2]);
    const rn = R(n[0], n[1], n[2]);
    const j = FACELET_KEY.get(key3(rp[0], rp[1], rp[2]) + '|' + key3(rn[0], rn[1], rn[2]));
    out[j] = s[i];
  }
  return out.join('');
}

function invertCube(st) {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    cp[st.cp[i]] = i;
    co[st.cp[i]] = (3 - st.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    ep[st.ep[i]] = i;
    eo[st.ep[i]] = st.eo[i];
  }
  return { cp, co, ep, eo };
}

const INV_POWER = [2, 1, 0];
function invertSeq(seq) {
  const out = new Array(seq.length);
  for (let i = 0; i < seq.length; i++) {
    const m = seq[seq.length - 1 - i];
    out[i] = ((m / 3) | 0) * 3 + INV_POWER[m % 3];
  }
  return out;
}
function unrotateSeq(seq, rot) {
  const map = ROT_FACE_MAP[rot];
  return seq.map((m) => map[(m / 3) | 0] * 3 + (m % 3));
}

// Merge adjacent moves on the same face (U U -> U2, U U' -> nothing).
function mergeMoves(seq) {
  let arr = seq.slice();
  for (;;) {
    const out = [];
    let changed = false;
    for (let i = 0; i < arr.length; i++) {
      const m = arr[i];
      if (out.length > 0 && ((out[out.length - 1] / 3) | 0) === ((m / 3) | 0)) {
        const prev = out.pop();
        const q = (((prev % 3) + 1) + ((m % 3) + 1)) % 4;
        if (q !== 0) out.push(((m / 3) | 0) * 3 + (q - 1));
        changed = true;
      } else {
        out.push(m);
      }
    }
    arr = out;
    if (!changed) return arr;
  }
}

function moveName(m) {
  return FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];
}

// Solve one cube: try each axis and the inverse cube, keep the shortest
// verified solution. Variant order is fixed, so the result is deterministic.
function solveCube(facelets) {
  // Fresh work budget per cube: the 60 s wall is shared by the whole set,
  // and the counts below are the deterministic stand-in for it.
  budget.p1 = 0;
  budget.p2 = 0;
  const base = parseFacelets(facelets);
  if (base === null) return '';
  let best = null;
  for (let rot = 0; rot < 3; rot++) {
    for (let inv = 0; inv < 2; inv++) {
      if (best !== null && best.total <= 15) break;
      if (budget.p1 >= P1_NODE_CAP && budget.p2 >= P2_NODE_CAP) break;
      const turned = rot === 0 ? base : parseFacelets(rotateFacelets(facelets, rot));
      if (turned === null) continue;
      const target = inv === 1 ? invertCube(turned) : turned;
      const found = twoPhase(target);
      if (found === null) continue;
      let seq = found.seq;
      if (inv === 1) seq = invertSeq(seq);
      if (rot !== 0) seq = unrotateSeq(seq, rot);
      seq = mergeMoves(seq);
      if (!isSolved(applySeq(base, seq))) continue;
      if (best === null || seq.length < best.total) best = { total: seq.length, seq };
    }
    if (best !== null && best.total <= 15) break;
  }
  if (best === null) return '';
  return best.seq.map(moveName).join(' ');
}

// ---- Driver: one run answers every instance in the input directory. ----
const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(INPUT_DIR).sort();
for (const id of ids) {
  let facelets = '';
  try {
    facelets = readFileSync(join(INPUT_DIR, id, 'cube.txt'), 'utf8').trim();
  } catch {
    facelets = '';
  }
  let solution = '';
  if (facelets.length === 54) {
    try {
      solution = solveCube(facelets);
    } catch {
      solution = '';
    }
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), solution + '\n');
}
