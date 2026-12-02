import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split(/\r?\n/);
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const parseClue = (l: string) => (l.trim() === '' || l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(parseClue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(parseClue),
  };
}

/**
 * Exact O(L*K) line-consistency DP: sets forced cells in `line` and returns valid block start indices.
 */
function lineDeduce(line: Int8Array, clue: number[]): { ok: boolean; starts: number[][] } {
  const L = line.length;
  const K = clue.length;
  if (K === 0) {
    for (let i = 0; i < L; i++) {
      if (line[i] === 1) return { ok: false, starts: [] };
      line[i] = 0;
    }
    return { ok: true, starts: [] };
  }
  const onesPref = new Int32Array(L + 1);
  const zerosPref = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    onesPref[i + 1] = onesPref[i]! + (line[i] === 1 ? 1 : 0);
    zerosPref[i + 1] = zerosPref[i]! + (line[i] === 0 ? 1 : 0);
  }
  const stride = L + 1;
  const pref = new Uint8Array((K + 1) * stride);
  const suff = new Uint8Array((K + 1) * stride);
  for (let p = 0; p <= L; p++) {
    if (onesPref[p] === 0) pref[p] = 1;
    if (onesPref[L] === onesPref[p]) suff[K * stride + p] = 1;
  }
  for (let k = 1; k <= K; k++) {
    const len = clue[k - 1]!;
    const prevOff = (k - 1) * stride;
    const curOff = k * stride;
    for (let p = len; p <= L; p++) {
      let ok = 0;
      if (p > len && line[p - 1] !== 1 && pref[curOff + p - 1]) ok = 1;
      else if (zerosPref[p] === zerosPref[p - len]) {
        if (k === 1) {
          if (pref[prevOff + p - len]) ok = 1;
        } else if (p - len - 1 >= 0 && line[p - len - 1] !== 1 && pref[prevOff + p - len - 1]) {
          ok = 1;
        }
      }
      pref[curOff + p] = ok;
    }
  }
  if (!pref[K * stride + L]) return { ok: false, starts: [] };

  for (let k = K - 1; k >= 0; k--) {
    const len = clue[k]!;
    const nextOff = (k + 1) * stride;
    const curOff = k * stride;
    for (let p = L - len; p >= 0; p--) {
      let ok = 0;
      if (line[p] !== 1 && suff[curOff + p + 1]) ok = 1;
      else if (zerosPref[p + len] === zerosPref[p]) {
        if (k === K - 1) {
          if (suff[nextOff + p + len]) ok = 1;
        } else if (p + len + 1 <= L && line[p + len] !== 1 && suff[nextOff + p + len + 1]) {
          ok = 1;
        }
      }
      suff[curOff + p] = ok;
    }
  }

  const fillDiff = new Int32Array(L + 1);
  const canEmpty = new Uint8Array(L);
  const starts: number[][] = Array.from({ length: K }, () => []);
  for (let p = 0; p < L; p++) {
    if (line[p] === 1) continue;
    for (let k = 0; k <= K; k++) {
      if (pref[k * stride + p] && suff[k * stride + p + 1]) {
        canEmpty[p] = 1;
        break;
      }
    }
  }
  for (let k = 0; k < K; k++) {
    const len = clue[k]!;
    const prevOff = k * stride;
    const nextOff = (k + 1) * stride;
    for (let s = 0; s + len <= L; s++) {
      if (zerosPref[s + len] !== zerosPref[s]) continue;
      if (k > 0) {
        if (s === 0 || line[s - 1] === 1 || !pref[prevOff + s - 1]) continue;
      } else if (onesPref[s]! > 0) {
        continue;
      }
      if (k + 1 < K) {
        if (s + len >= L || line[s + len] === 1 || !suff[nextOff + s + len + 1]) continue;
      } else if (onesPref[L] !== onesPref[s + len]) {
        continue;
      }
      starts[k]!.push(s);
      fillDiff[s]!++;
      fillDiff[s + len]!--;
      if (s > 0) canEmpty[s - 1] = 1;
      if (s + len < L) canEmpty[s + len] = 1;
    }
  }
  let f = 0;
  for (let p = 0; p < L; p++) {
    f += fillDiff[p]!;
    if (f > 0 && !canEmpty[p]) line[p] = 1;
    else if (f === 0 && canEmpty[p]) line[p] = 0;
    else if (f === 0 && !canEmpty[p]) return { ok: false, starts: [] };
  }
  return { ok: true, starts };
}

/**
 * Deterministic 2-Watched-Literal CDCL SAT Solver with inline binary implication propagation,
 * recursive 1-UIP conflict clause minimization, LBD clause database reduction, and VSIDS heap.
 */
class CDCL {
  numVars = 0;
  decisionVar: Uint8Array = new Uint8Array(0);
  clauses: (Int32Array | null)[] = [];
  learntList: { idx: number; lbd: number }[] = [];
  binImps: number[][] = [];
  watches: number[][] = [];

  val!: Int8Array;
  level!: Int32Array;
  reason!: Int32Array;
  phase!: Uint8Array;
  activity!: Float64Array;
  varInc = 1.0;

  heap: number[] = [];
  heapPos!: Int32Array;
  trail: number[] = [];
  trailLim: number[] = [];
  qHead = 0;
  seen!: Uint8Array;
  lbdStamp!: Int32Array;
  lbdCur = 0;
  lockedBuf!: Uint8Array;
  redStack: number[] = [];
  learntBuf: number[] = [];
  toClearBuf: number[] = [];
  conflicts = 0;

  newVar(canDecide = true): number {
    const v = this.numVars++;
    this.watches.push([], []);
    this.binImps.push([], []);
    if (v >= this.decisionVar.length) {
      const n = new Uint8Array(Math.max(512, this.decisionVar.length * 2));
      n.set(this.decisionVar);
      this.decisionVar = n;
    }
    this.decisionVar[v] = canDecide ? 1 : 0;
    return v;
  }

  static lit(v: number, neg: boolean): number {
    return (v << 1) | (neg ? 1 : 0);
  }

  addClause(lits: number[], lbd = 0): number {
    if (lits.length === 0) return -2;
    const cIdx = this.clauses.length;
    const arr = Int32Array.from(lits);
    this.clauses.push(arr);
    if (arr.length === 2) {
      const a = arr[0]!;
      const b = arr[1]!;
      this.binImps[a ^ 1]!.push(b, cIdx);
      this.binImps[b ^ 1]!.push(a, cIdx);
      if (lbd > 0) this.learntList.push({ idx: cIdx, lbd });
    } else if (arr.length >= 3) {
      this.watches[arr[0]!]!.push(cIdx, arr[1]!);
      this.watches[arr[1]!]!.push(cIdx, arr[0]!);
      if (lbd > 0) this.learntList.push({ idx: cIdx, lbd });
    }
    return cIdx;
  }

  private percolateUp(i: number): void {
    const v = this.heap[i]!;
    const act = this.activity[v]!;
    while (i > 0) {
      const p = (i - 1) >> 1;
      const pv = this.heap[p]!;
      if (this.activity[pv]! >= act) break;
      this.heap[i] = pv;
      this.heapPos[pv] = i;
      i = p;
    }
    this.heap[i] = v;
    this.heapPos[v] = i;
  }

  private percolateDown(i: number): void {
    const n = this.heap.length;
    const v = this.heap[i]!;
    const act = this.activity[v]!;
    while (true) {
      let c = (i << 1) + 1;
      if (c >= n) break;
      if (c + 1 < n && this.activity[this.heap[c + 1]!]! > this.activity[this.heap[c]!]!) c++;
      const cv = this.heap[c]!;
      if (act >= this.activity[cv]!) break;
      this.heap[i] = cv;
      this.heapPos[cv] = i;
      i = c;
    }
    this.heap[i] = v;
    this.heapPos[v] = i;
  }

  private heapInsert(v: number): void {
    if (!this.decisionVar[v] || this.heapPos[v]! >= 0) return;
    const i = this.heap.length;
    this.heap.push(v);
    this.heapPos[v] = i;
    this.percolateUp(i);
  }

  private heapPop(): number {
    while (this.heap.length > 0) {
      const top = this.heap[0]!;
      const last = this.heap.pop()!;
      this.heapPos[top] = -1;
      if (this.heap.length > 0) {
        this.heap[0] = last;
        this.heapPos[last] = 0;
        this.percolateDown(0);
      }
      if (this.val[top] === -1) return top;
    }
    return -1;
  }

  private litVal(l: number): number {
    const v = this.val[l >>> 1]!;
    return v < 0 ? -1 : v ^ (l & 1);
  }

  private enqueue(l: number, rsn: number): boolean {
    const v = l >>> 1;
    const want = (l & 1) ^ 1;
    if (this.val[v]! >= 0) return this.val[v] === want;
    this.val[v] = want;
    this.level[v] = this.trailLim.length;
    this.reason[v] = rsn;
    this.phase[v] = want;
    this.trail.push(l);
    return true;
  }

  private propagate(): number {
    while (this.qHead < this.trail.length) {
      const p = this.trail[this.qHead++]!;
      const bList = this.binImps[p]!;
      for (let i = 0; i < bList.length; i += 2) {
        const imp = bList[i]!;
        const v = imp >>> 1;
        const want = (imp & 1) ^ 1;
        const cur = this.val[v]!;
        if (cur < 0) {
          this.val[v] = want;
          this.level[v] = this.trailLim.length;
          this.reason[v] = bList[i + 1]!;
          this.phase[v] = want;
          this.trail.push(imp);
        } else if (cur !== want) {
          return bList[i + 1]!;
        }
      }

      const falseLit = p ^ 1;
      const wList = this.watches[falseLit]!;
      let i = 0;
      let j = 0;
      const wLen = wList.length;
      while (i < wLen) {
        const cIdx = wList[i++]!;
        const blocker = wList[i++]!;
        const c = this.clauses[cIdx];
        if (!c) continue;
        if (this.litVal(blocker) === 1) {
          wList[j++] = cIdx;
          wList[j++] = blocker;
          continue;
        }
        if (c[0] === falseLit) {
          c[0] = c[1]!;
          c[1] = falseLit;
        }
        const first = c[0]!;
        const firstVal = this.litVal(first);
        if (firstVal === 1) {
          wList[j++] = cIdx;
          wList[j++] = first;
          continue;
        }
        let foundWatch = false;
        for (let k = 2; k < c.length; k++) {
          if (this.litVal(c[k]!) !== 0) {
            c[1] = c[k]!;
            c[k] = falseLit;
            this.watches[c[1]!]!.push(cIdx, first);
            foundWatch = true;
            break;
          }
        }
        if (foundWatch) continue;
        wList[j++] = cIdx;
        wList[j++] = first;
        if (firstVal === 0) {
          while (i < wLen) {
            wList[j++] = wList[i++]!;
            wList[j++] = wList[i++]!;
          }
          wList.length = j;
          return cIdx;
        }
        this.enqueue(first, cIdx);
      }
      wList.length = j;
    }
    return -1;
  }

  private bumpVar(v: number): void {
    this.activity[v]! += this.varInc;
    if (this.activity[v]! > 1e100) {
      for (let i = 0; i < this.numVars; i++) this.activity[i]! *= 1e-100;
      this.varInc *= 1e-100;
    }
    if (this.heapPos[v]! >= 0) this.percolateUp(this.heapPos[v]!);
  }

  private litRedundant(p: number, abstractLevels: number): boolean {
    const stack = this.redStack;
    stack.length = 0;
    stack.push(p);
    const toClear = this.toClearBuf;
    const top = toClear.length;
    while (stack.length > 0) {
      const cIdx = this.reason[stack.pop()! >>> 1]!;
      const c = this.clauses[cIdx]!;
      for (let i = 0; i < c.length; i++) {
        const q = c[i]!;
        const qv = q >>> 1;
        if (this.litVal(q) !== 0) continue;
        if (!this.seen[qv] && this.level[qv]! > 0) {
          if (this.reason[qv]! >= 0 && ((1 << (this.level[qv]! & 31)) & abstractLevels) !== 0) {
            this.seen[qv] = 1;
            stack.push(q);
            toClear.push(qv);
          } else {
            for (let k = top; k < toClear.length; k++) this.seen[toClear[k]!] = 0;
            toClear.length = top;
            return false;
          }
        }
      }
    }
    return true;
  }

  private analyze(conflIdx: number): { btLevel: number; lbd: number } {
    const learnt = this.learntBuf;
    const toClear = this.toClearBuf;
    learnt.length = 1;
    toClear.length = 0;
    let pathC = 0;
    let p = -1;
    let idx = this.trail.length - 1;
    const curLevel = this.trailLim.length;

    let cIdx = conflIdx;
    do {
      const c = this.clauses[cIdx]!;
      const pv = p === -1 ? -1 : p >>> 1;
      for (let j = 0; j < c.length; j++) {
        const q = c[j]!;
        const qv = q >>> 1;
        if (qv === pv) continue;
        if (!this.seen[qv] && this.level[qv]! > 0) {
          this.bumpVar(qv);
          this.seen[qv] = 1;
          toClear.push(qv);
          if (this.level[qv]! >= curLevel) pathC++;
          else learnt.push(q);
        }
      }
      while (!this.seen[this.trail[idx]! >>> 1]) idx--;
      p = this.trail[idx]!;
      idx--;
      cIdx = this.reason[p >>> 1]!;
      this.seen[p >>> 1] = 0;
      pathC--;
    } while (pathC > 0);

    learnt[0] = p ^ 1;
    let abstractLevels = 0;
    for (let i = 1; i < learnt.length; i++) abstractLevels |= 1 << (this.level[learnt[i]! >>> 1]! & 31);
    let outLen = 1;
    for (let i = 1; i < learnt.length; i++) {
      const q = learnt[i]!;
      if (this.reason[q >>> 1]! < 0 || !this.litRedundant(q, abstractLevels)) {
        learnt[outLen++] = q;
      }
    }
    learnt.length = outLen;
    for (let k = 0; k < toClear.length; k++) this.seen[toClear[k]!] = 0;

    this.lbdCur++;
    let lbd = 1;
    let btLevel = 0;
    if (learnt.length > 1) {
      let maxIdx = 1;
      for (let i = 1; i < learnt.length; i++) {
        const lvl = this.level[learnt[i]! >>> 1]!;
        if (lvl > this.level[learnt[maxIdx]! >>> 1]!) maxIdx = i;
        if (this.lbdStamp[lvl] !== this.lbdCur) {
          this.lbdStamp[lvl] = this.lbdCur;
          lbd++;
        }
      }
      const tmp = learnt[1]!;
      learnt[1] = learnt[maxIdx]!;
      learnt[maxIdx] = tmp;
      btLevel = this.level[learnt[1]! >>> 1]!;
    }
    return { btLevel, lbd };
  }

  private reduceDB(): void {
    if (this.lockedBuf.length < this.clauses.length) {
      this.lockedBuf = new Uint8Array(Math.max(this.clauses.length * 2, 1024));
    } else {
      this.lockedBuf.fill(0, 0, this.clauses.length);
    }
    const locked = this.lockedBuf;
    for (let v = 0; v < this.numVars; v++) {
      const r = this.reason[v]!;
      if (r >= 0) locked[r] = 1;
    }
    this.learntList.sort((a, b) => a.lbd - b.lbd);
    const keep: { idx: number; lbd: number }[] = [];
    const limit = this.learntList.length >>> 1;
    for (let i = 0; i < this.learntList.length; i++) {
      const item = this.learntList[i]!;
      const c = this.clauses[item.idx];
      if (!c) continue;
      if (c.length <= 2 || item.lbd <= 3 || c.length <= 4 || locked[item.idx] || i < limit) {
        keep.push(item);
      } else {
        this.clauses[item.idx] = null;
      }
    }
    this.learntList = keep;
  }

  private cancelUntil(lvl: number): void {
    if (this.trailLim.length <= lvl) return;
    const target = this.trailLim[lvl]!;
    for (let i = this.trail.length - 1; i >= target; i--) {
      const v = this.trail[i]! >>> 1;
      this.val[v] = -1;
      this.reason[v] = -1;
      this.heapInsert(v);
    }
    this.trail.length = target;
    this.qHead = target;
    this.trailLim.length = lvl;
  }

  solve(maxConflicts: number): boolean {
    this.val = new Int8Array(this.numVars).fill(-1);
    this.level = new Int32Array(this.numVars);
    this.reason = new Int32Array(this.numVars).fill(-1);
    this.phase = new Uint8Array(this.numVars);
    this.activity = new Float64Array(this.numVars);
    this.seen = new Uint8Array(this.numVars);
    this.lbdStamp = new Int32Array(this.numVars + 2);
    this.heapPos = new Int32Array(this.numVars).fill(-1);
    this.lockedBuf = new Uint8Array(Math.max(this.clauses.length * 2, 1024));

    for (let i = 0; i < this.clauses.length; i++) {
      const c = this.clauses[i]!;
      if (c.length === 1 && !this.enqueue(c[0]!, i)) return false;
    }
    for (let v = 0; v < this.numVars; v++) {
      if (this.val[v] === -1 && this.decisionVar[v]) this.heapInsert(v);
    }

    let conflictBudget = 64;
    let lubyU = 1;
    let lubyV = 1;
    let maxLearnts = 6000;

    while (this.conflicts < maxConflicts) {
      const confl = this.propagate();
      if (confl >= 0) {
        this.conflicts++;
        if (this.trailLim.length === 0) return false;
        const { btLevel, lbd } = this.analyze(confl);
        this.cancelUntil(btLevel);
        const learnt = this.learntBuf;
        if (learnt.length === 1) {
          this.enqueue(learnt[0]!, -1);
        } else {
          const cIdx = this.addClause(learnt, lbd);
          this.enqueue(learnt[0]!, cIdx);
        }
        this.varInc *= 1.05;
        if (this.learntList.length >= maxLearnts) {
          this.reduceDB();
          maxLearnts = Math.floor(maxLearnts * 1.15);
        }
        if (this.conflicts >= conflictBudget) {
          this.cancelUntil(0);
          if ((lubyU & -lubyU) === lubyV) {
            lubyU++;
            lubyV = 1;
          } else {
            lubyV <<= 1;
          }
          conflictBudget = this.conflicts + 64 * lubyV;
        }
      } else {
        let bestV = this.heapPop();
        if (bestV < 0) {
          for (let v = 0; v < this.numVars; v++) {
            if (this.val[v] === -1) {
              this.decisionVar[v] = 1;
              this.heapInsert(v);
              bestV = v;
              break;
            }
          }
          if (bestV < 0) return true;
        }
        this.trailLim.push(this.trail.length);
        this.enqueue(CDCL.lit(bestV, this.phase[bestV] === 0), -1);
      }
    }
    return false;
  }
}

function solvePuzzle(p: Puzzle, maxConflicts: number): { grid: Int8Array; conflicts: number } {
  const { width: W, height: H, rows, cols } = p;
  const grid = new Int8Array(W * H).fill(-1);
  let changed = true;
  while (changed) {
    changed = false;
    for (let y = 0; y < H; y++) {
      const line = grid.subarray(y * W, (y + 1) * W);
      const copy = Int8Array.from(line);
      lineDeduce(copy, rows[y]!);
      for (let x = 0; x < W; x++) {
        if (copy[x] !== line[x]) {
          grid[y * W + x] = copy[x]!;
          changed = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      const line = new Int8Array(H);
      for (let y = 0; y < H; y++) line[y] = grid[y * W + x]!;
      const copy = Int8Array.from(line);
      lineDeduce(copy, cols[x]!);
      for (let y = 0; y < H; y++) {
        if (copy[y] !== line[y]) {
          grid[y * W + x] = copy[y]!;
          changed = true;
        }
      }
    }
  }

  let unknown = 0;
  for (let i = 0; i < W * H; i++) if (grid[i] === -1) unknown++;
  if (unknown === 0) return { grid, conflicts: 0 };

  const sat = new CDCL();
  const cells = new Int32Array(W * H);
  for (let i = 0; i < W * H; i++) {
    cells[i] = sat.newVar(grid[i] === -1);
    if (grid[i]! >= 0) sat.addClause([CDCL.lit(cells[i]!, grid[i] === 0)]);
  }

  function encodeLine(L: number, clue: number[], getCellVar: (pos: number) => number, lineState: Int8Array) {
    const K = clue.length;
    if (K === 0) return;
    const { starts } = lineDeduce(Int8Array.from(lineState), clue);
    const ge: number[][] = [];
    for (let b = 0; b < K; b++) {
      const m = starts[b]!.length;
      const gArr = new Array<number>(m).fill(-1);
      for (let i = 1; i < m; i++) {
        gArr[i] = sat.newVar(true);
        if (i > 1) sat.addClause([CDCL.lit(gArr[i - 1]!, false), CDCL.lit(gArr[i]!, true)]);
      }
      ge.push(gArr);
    }

    for (let b = 0; b + 1 < K; b++) {
      const len = clue[b]!;
      const listA = starts[b]!;
      const listB = starts[b + 1]!;
      let j = 0;
      for (let i = 1; i < listA.length; i++) {
        const reqB = listA[i]! + len + 1;
        while (j < listB.length && listB[j]! < reqB) j++;
        if (j > 0 && j < listB.length) {
          sat.addClause([CDCL.lit(ge[b]![i]!, true), CDCL.lit(ge[b + 1]![j]!, false)]);
        }
      }
    }

    const coverList: number[][] = Array.from({ length: L }, () => []);
    for (let b = 0; b < K; b++) {
      const len = clue[b]!;
      const list = starts[b]!;
      const m = list.length;
      if (m === 1) {
        for (let pos = list[0]!; pos < list[0]! + len; pos++) {
          coverList[pos] = [-1];
          if (lineState[pos] !== 1) sat.addClause([CDCL.lit(getCellVar(pos), false)]);
        }
        continue;
      }
      const gArr = ge[b]!;
      for (let pos = 0; pos < L; pos++) {
        if (lineState[pos] === 0 || coverList[pos]?.[0] === -1) continue;
        let iLo = -1;
        let iHi = -1;
        for (let i = 0; i < m; i++) {
          const s = list[i]!;
          if (s <= pos && pos < s + len) {
            if (iLo < 0) iLo = i;
            iHi = i;
          }
        }
        if (iLo < 0) continue;
        const hasLo = iLo > 0;
        const hasHi = iHi + 1 < m;
        if (!hasLo && !hasHi) {
          coverList[pos] = [-1];
          if (lineState[pos] !== 1) sat.addClause([CDCL.lit(getCellVar(pos), false)]);
          continue;
        }
        const ib = sat.newVar(false);
        coverList[pos]!.push(ib);
        if (lineState[pos] === -1) sat.addClause([CDCL.lit(ib, true), CDCL.lit(getCellVar(pos), false)]);
        if (hasLo && hasHi) {
          sat.addClause([CDCL.lit(ib, true), CDCL.lit(gArr[iLo]!, false)]);
          sat.addClause([CDCL.lit(ib, true), CDCL.lit(gArr[iHi + 1]!, true)]);
          sat.addClause([CDCL.lit(gArr[iLo]!, true), CDCL.lit(gArr[iHi + 1]!, false), CDCL.lit(ib, false)]);
        } else if (hasLo) {
          sat.addClause([CDCL.lit(ib, true), CDCL.lit(gArr[iLo]!, false)]);
          sat.addClause([CDCL.lit(gArr[iLo]!, true), CDCL.lit(ib, false)]);
        } else {
          sat.addClause([CDCL.lit(ib, true), CDCL.lit(gArr[iHi + 1]!, true)]);
          sat.addClause([CDCL.lit(gArr[iHi + 1]!, false), CDCL.lit(ib, false)]);
        }
      }
    }

    for (let pos = 0; pos < L; pos++) {
      if (lineState[pos] === 0 || coverList[pos]?.[0] === -1) continue;
      const cl = lineState[pos] === 1 ? [] : [CDCL.lit(getCellVar(pos), true)];
      for (const ib of coverList[pos]!) cl.push(CDCL.lit(ib, false));
      sat.addClause(cl);
    }
  }

  for (let y = 0; y < H; y++) {
    encodeLine(W, rows[y]!, (x) => cells[y * W + x]!, grid.subarray(y * W, (y + 1) * W));
  }
  for (let x = 0; x < W; x++) {
    const colState = new Int8Array(H);
    for (let y = 0; y < H; y++) colState[y] = grid[y * W + x]!;
    encodeLine(H, cols[x]!, (y) => cells[y * W + x]!, colState);
  }

  if (sat.solve(maxConflicts)) {
    const out = new Int8Array(W * H);
    for (let i = 0; i < W * H; i++) out[i] = sat.val[cells[i]!] === 1 ? 1 : 0;
    return { grid: out, conflicts: sat.conflicts };
  }
  return { grid, conflicts: sat.conflicts };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const items = readdirSync(I)
  .sort()
  .map((id) => {
    const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    return { id, p, size: p.width * p.height };
  })
  .sort((a, b) => a.size - b.size || (a.id < b.id ? -1 : 1));

// Deterministic conflict budget across all puzzles so outputs are 100% reproducible byte-for-byte
let remainingConflictBudget = 65000;
let remPuzzles = items.length;

for (const it of items) {
  const cap = Math.floor(remainingConflictBudget / remPuzzles);
  const { grid, conflicts } = solvePuzzle(it.p, cap);
  remainingConflictBudget -= conflicts;
  remPuzzles--;

  const lines: string[] = [];
  for (let y = 0; y < it.p.height; y++) {
    let row = '';
    for (let x = 0; x < it.p.width; x++) row += grid[y * it.p.width + x] === 1 ? '#' : '.';
    lines.push(row);
  }
  mkdirSync(join(O, it.id), { recursive: true });
  writeFileSync(join(O, it.id, 'solution.txt'), lines.join('\n') + '\n');
}
