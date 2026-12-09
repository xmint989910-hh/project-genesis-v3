import type {
  CompetingHypothesisVerdict,
  ConditionResult,
  E1R4Family,
  E1R4OptimizerMode,
  ExperimentRun,
  PairwiseContrast,
  ResourceBreakdown,
  SeedExecutionTrace,
} from '../types/genesis';
import {
  bonferroniAlpha,
  clamp,
  cohensD,
  computeIntegrityHash,
  createRng,
  estimatePairedPower,
  mean,
  minSeedsPairedFor80Power,
  pairedTTestWithTOST,
  roundTo,
  sampleNormal,
  summarizeMetric,
  tCriticalApprox,
  welchTTest,
} from './rng';
import { computeRunIntegrityHash } from './experiments';

/**
 * Balanced 4x4 Williams design:
 * Every task appears once in each position (0..3) AND immediately precedes every other task exactly once
 * (first-order carryover balanced — replaces unbalanced 0123/1230/2301/3210).
 */
export const WILLIAMS_4: readonly number[][] = [
  [0, 1, 3, 2],
  [1, 2, 0, 3],
  [2, 3, 1, 0],
  [3, 0, 2, 1],
];

/** 16 fresh unused seeds (balanced 4 seeds per Williams sequence row; strictly disjoint from E1/REP/R2/R3/val). */
export const E1R4_DEFAULT_SEEDS: number[] = [
  5101, 5202, 5303, 5404,
  5505, 5606, 5707, 5808,
  5909, 6010, 6111, 6212,
  6313, 6414, 6515, 6616,
];

export interface E1R4Options {
  family?: E1R4Family;
  optimizerMode?: E1R4OptimizerMode;
  counterbalanced?: boolean;
  taskOrder?: number[];
  domainShift?: number;
  equivalenceMarginPp?: number;
}

export interface E1R4AblationOptions {
  family?: E1R4Family;
  optimizerMode?: E1R4OptimizerMode;
  domainShift?: number;
  equivalenceMarginPp?: number;
}

type OpKind = 'scale_shift' | 'clamp_abs' | 'sign_flip' | 'soft_fold';
const OP_KINDS: OpKind[] = ['scale_shift', 'clamp_abs', 'sign_flip', 'soft_fold'];

interface GroundTruthOp {
  kind: OpKind;
  a: number;
  b: number;
  minZ: number;
  maxZ: number;
  failBound: number;
  descriptor: number[]; // Continuous 6-D content descriptor (NO task ID integer)
}

interface EpisodeSample {
  id: string;
  key: number[]; // 8-D object identity embedding
  ctx: number[]; // 6-D noisy context embedding
  x: number[]; // 4-D continuous features
  y: number; // Observed outcome
  trueY: number; // Ground truth (used ONLY by evaluator, NEVER visible to agent)
  timestamp: number;
  phase: 1 | 2;
  sourceReliability: number; // [0..1] provenance signal
  provenance: 'sensor_verified' | 'exact_record' | 'unverified_rumor' | 'rule_update_verified';
  isException: boolean;
  isMisleading: boolean;
}

interface OpDemo {
  opDesc: number[];
  zIn: number;
  zOut: number;
  valid: boolean;
  timestamp: number;
  sourceReliability: number;
}

interface ProceduralProbe {
  opDesc: number[];
  zIn: number;
  expectedOut: number;
  expectedValid: boolean;
}

interface CompositionProbe {
  ctx: number[];
  key: number[];
  x: number[];
  opDescs: number[][]; // 2-step or 3-step sequence of operator descriptors
  expectedOut: number;
  expectedValid: boolean;
  isHeldOut: boolean;
}

interface VerificationProbe {
  ctx: number[];
  key: number[];
  x: number[];
  proposedY: number;
  sourceReliability: number;
  timestamp: number;
  isActuallyValid: boolean; // true if consistent with current true rule/update, false if misleading contradiction
}

interface DomainSpec {
  ctxCentroid: number[];
  wRule: number[];
  bRule: number;
  wShifted: number[];
  bShifted: number;
  isShiftedInPhase2: boolean;
  op: GroundTruthOp;
  trainEpisodes: EpisodeSample[];
  opDemos: OpDemo[];
  phase2Episodes: EpisodeSample[];
  exceptions: EpisodeSample[];
  ruleTests: Array<{ ctx: number[]; key: number[]; x: number[]; y: number }>;
  shiftedTests: Array<{ ctx: number[]; key: number[]; x: number[]; y: number }>;
}

interface E1R4Suite {
  domains: DomainSpec[];
  sharedW: number[];
  sharedB: number;
  transferTests: Array<{ ctx: number[]; key: number[]; x: number[]; y: number }>;
  procProbes: ProceduralProbe[];
  compProbes: CompositionProbe[];
  heldOutProbes: CompositionProbe[];
  verifProbes: VerificationProbe[];
}

/* ---------------- Vector & Linear Algebra Helpers ---------------- */

function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function norm(a: number[]): number {
  return Math.sqrt(dot(a, a)) || 1e-9;
}

function cosineSim(a: number[], b: number[]): number {
  return dot(a, b) / (norm(a) * norm(b));
}

function sqDist(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

function orthogonalize(vecs: number[][], targetNorm: number): number[][] {
  const out: number[][] = [];
  for (const v of vecs) {
    const u = [...v];
    for (const prev of out) {
      const denom = dot(prev, prev) || 1;
      const proj = dot(u, prev) / denom;
      for (let i = 0; i < u.length; i++) u[i] -= proj * prev[i];
    }
    const n = norm(u);
    out.push(u.map((x) => (x / n) * targetNorm));
  }
  return out;
}

function evalOpPrimitive(kind: OpKind, a: number, b: number, z: number): number {
  if (kind === 'scale_shift') return a * z + b;
  if (kind === 'clamp_abs') return a * Math.abs(z) + b;
  if (kind === 'sign_flip') return -a * z + b;
  return a * Math.tanh(0.6 * z) + b;
}

function opBasis(kind: OpKind, z: number): number {
  if (kind === 'scale_shift') return z;
  if (kind === 'clamp_abs') return Math.abs(z);
  if (kind === 'sign_flip') return -z;
  return Math.tanh(0.6 * z);
}

function mseToAcc(mse: number, scale = 0.42): number {
  return clamp(100 * Math.exp(-mse * scale), 0, 100);
}

/** Weighted Ridge OLS with small L2 regularization (Gaussian elimination on p<=6). */
function solveWeightedRidge(
  xs: number[][],
  ys: number[],
  ws: number[],
  dimWithBias: number,
  lambda = 0.08
): { w: number[]; ops: number } {
  const p = dimWithBias;
  const A: number[][] = Array.from({ length: p }, () => new Array(p).fill(0));
  const rhs = new Array(p).fill(0);
  let ops = 0;

  for (let i = 0; i < xs.length; i++) {
    const wi = ws[i];
    if (wi <= 1e-6) continue;
    const row = xs[i];
    for (let r = 0; r < p; r++) {
      const xr = r < row.length ? row[r] : 1;
      rhs[r] += wi * xr * ys[i];
      for (let c = r; c < p; c++) {
        const xc = c < row.length ? row[c] : 1;
        A[r][c] += wi * xr * xc;
        ops += 2;
      }
    }
  }
  for (let r = 0; r < p; r++) {
    A[r][r] += lambda;
    for (let c = 0; c < r; c++) A[r][c] = A[c][r];
  }

  // Gaussian elimination with partial pivoting
  const M = A.map((row, r) => [...row, rhs[r]]);
  for (let col = 0; col < p; col++) {
    let piv = col;
    for (let r = col + 1; r < p; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[piv][col])) piv = r;
    }
    if (piv !== col) [M[col], M[piv]] = [M[piv], M[col]];
    const diag = Math.abs(M[col][col]) > 1e-8 ? M[col][col] : 1e-8;
    for (let c = col; c <= p; c++) M[col][c] /= diag;
    for (let r = 0; r < p; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      for (let c = col; c <= p; c++) {
        M[r][c] -= factor * M[col][c];
        ops += 2;
      }
    }
  }
  return { w: M.map((row) => row[p]), ops };
}

/** Robust IRLS (Huber loss) weighted by sourceReliability & recency. */
function fitRobustRuleIRLS(
  xs: number[][],
  ys: number[],
  baseWeights: number[],
  featDim: number,
  iters = 3,
  huberDelta = 0.85
): { w: number[]; b: number; residualVar: number; ops: number } {
  let ops = 0;
  if (xs.length === 0) {
    return { w: new Array(featDim).fill(0), b: 0, residualVar: 1, ops: 0 };
  }
  let weights = [...baseWeights];
  let params = new Array(featDim + 1).fill(0);
  for (let it = 0; it < iters; it++) {
    const solved = solveWeightedRidge(xs, ys, weights, featDim + 1, 0.12);
    params = solved.w;
    ops += solved.ops;
    if (it < iters - 1) {
      weights = xs.map((x, i) => {
        const pred = dot(params.slice(0, featDim), x) + params[featDim];
        const absErr = Math.abs(pred - ys[i]);
        ops += featDim + 2;
        const huber = absErr <= huberDelta ? 1 : huberDelta / (absErr + 1e-6);
        return baseWeights[i] * huber;
      });
    }
  }
  const w = params.slice(0, featDim);
  const b = params[featDim];
  let wSum = 0;
  let errSum = 0;
  for (let i = 0; i < xs.length; i++) {
    const e = dot(w, xs[i]) + b - ys[i];
    errSum += weights[i] * e * e;
    wSum += weights[i];
  }
  return { w, b, residualVar: wSum > 0 ? errSum / wSum : 1, ops };
}

/* ---------------- Procedural Benchmark Generator ---------------- */

function generateE1R4Suite(
  seed: number,
  domainShift: number,
  family: E1R4Family,
  stepsPerDomain: number,
  extraMisleadingRate = 0,
  stressAllRuleShift = false
): E1R4Suite {
  const rng = createRng((seed + domainShift) * 37 + 19);
  const numDomains = 4;
  const ctxDim = 6;
  const keyDim = 8;
  const featDim = 4;

  const ctxNorm = family === 'noisy_distractor' ? 1.55 : 2.15;
  const obsNoise = family === 'noisy_distractor' ? 0.24 : 0.12;
  const misleadingProb = clamp(
    (family === 'noisy_distractor' ? 0.26 : 0.18) + extraMisleadingRate,
    0,
    0.52
  );

  const rawCtx = Array.from({ length: numDomains }, () =>
    Array.from({ length: ctxDim }, () => sampleNormal(rng, 0, 1))
  );
  const ctxCentroids = orthogonalize(rawCtx, ctxNorm);

  const rawOpDesc = Array.from({ length: numDomains }, () =>
    Array.from({ length: ctxDim }, () => sampleNormal(rng, 0, 1))
  );
  const opDescs = orthogonalize(rawOpDesc, 2.2);

  const sharedW = Array.from({ length: featDim }, () => sampleNormal(rng, 0, 0.72));
  const sharedB = sampleNormal(rng, 0, 0.35);

  let ruleWeights: number[][];
  if (family === 'disjoint_relational') {
    const rawW = Array.from({ length: numDomains }, () =>
      Array.from({ length: featDim }, () => sampleNormal(rng, 0, 1))
    );
    ruleWeights = orthogonalize(rawW, 1.35);
  } else {
    ruleWeights = Array.from({ length: numDomains }, () =>
      sharedW.map((s) => s * 0.75 + sampleNormal(rng, 0, 0.38))
    );
  }

  const domains: DomainSpec[] = [];
  let globalTs = 1;

  for (let d = 0; d < numDomains; d++) {
    const wRule = ruleWeights[d];
    const bRule = family === 'disjoint_relational'
      ? sampleNormal(rng, 0, 0.5)
      : sharedB * 0.75 + sampleNormal(rng, 0, 0.25);

    const isShifted = stressAllRuleShift ? true : d === 0 || d === 1;
    const shiftMult = stressAllRuleShift ? -1.15 : -0.85;
    const wShifted = isShifted
      ? wRule.map((v) => v * shiftMult + sampleNormal(rng, 0, 0.22))
      : [...wRule];
    const bShifted = isShifted ? -bRule + sampleNormal(rng, 0, 0.3) : bRule;

    // Distinct executable operator primitive per domain
    const kind = OP_KINDS[d];
    const a = 0.72 + rng() * 0.65;
    const b = -0.9 + rng() * 1.8;
    const bounds: Record<OpKind, [number, number]> = {
      scale_shift: [-2.6, 3.6],
      clamp_abs: [-3.4, 2.7],
      sign_flip: [-3.0, 3.0],
      soft_fold: [-3.3, 3.3],
    };
    const [minZ, maxZ] = bounds[kind];
    const op: GroundTruthOp = {
      kind,
      a,
      b,
      minZ,
      maxZ,
      failBound: 16,
      descriptor: opDescs[d],
    };

    const sampleCtx = (noise = 0.28) =>
      ctxCentroids[d].map((c) => c + sampleNormal(rng, 0, noise));
    const sampleKey = () => {
      const k = Array.from({ length: keyDim }, () => sampleNormal(rng, 0, 1));
      const n = norm(k);
      return k.map((v) => v / n);
    };
    const sampleX = () => Array.from({ length: featDim }, () => sampleNormal(rng, 0, 0.85));

    // 5 exact arbitrary episodic exceptions per domain (violate smooth semantic rule!)
    const exceptions: EpisodeSample[] = [];
    for (let e = 0; e < 5; e++) {
      const key = sampleKey();
      const ctx = sampleCtx(0.18);
      const x = sampleX();
      const base = dot(wRule, x) + bRule;
      const jump = (rng() < 0.5 ? -1 : 1) * (3.2 + rng() * 2.1);
      const exactY = base + jump;
      exceptions.push({
        id: `d${d}-ex${e}`,
        key,
        ctx,
        x,
        y: exactY,
        trueY: exactY,
        timestamp: globalTs++,
        phase: 1,
        sourceReliability: 0.96,
        provenance: 'exact_record',
        isException: true,
        isMisleading: false,
      });
    }

    // Build domain training stream
    const trainEpisodes: EpisodeSample[] = [];
    for (let s = 0; s < stepsPerDomain; s++) {
      const x = sampleX();
      const ctx = sampleCtx(0.26);
      const key = sampleKey();
      const cleanY = dot(wRule, x) + bRule;
      const isMisleading = rng() < misleadingProb;
      if (isMisleading) {
        const poison = (rng() < 0.5 ? -1 : 1) * (3.6 + rng() * 2.4);
        trainEpisodes.push({
          id: `d${d}-m${s}`,
          key,
          ctx,
          x,
          y: cleanY + poison,
          trueY: cleanY,
          timestamp: globalTs++,
          phase: 1,
          sourceReliability: 0.14 + rng() * 0.18,
          provenance: 'unverified_rumor',
          isException: false,
          isMisleading: true,
        });
      } else {
        trainEpisodes.push({
          id: `d${d}-r${s}`,
          key,
          ctx,
          x,
          y: cleanY + sampleNormal(rng, 0, obsNoise),
          trueY: cleanY,
          timestamp: globalTs++,
          phase: 1,
          sourceReliability: 0.86 + rng() * 0.12,
          provenance: 'sensor_verified',
          isException: false,
          isMisleading: false,
        });
      }
    }
    // Interleave exact exceptions deterministically inside stream
    for (let e = 0; e < exceptions.length; e++) {
      const insertAt = Math.min(trainEpisodes.length, (e + 1) * 4);
      trainEpisodes.splice(insertAt, 0, exceptions[e]);
    }

    // 14 operator transition demonstrations (including 4 out-of-precondition samples)
    const opDemos: OpDemo[] = [];
    for (let k = 0; k < 14; k++) {
      let zIn: number;
      if (k < 10) {
        // Inside valid precondition window
        zIn = minZ + ((k + 0.5) / 10) * (maxZ - minZ) + sampleNormal(rng, 0, 0.12);
        zIn = clamp(zIn, minZ + 0.05, maxZ - 0.05);
      } else {
        // Outside precondition (failure/abstention examples)
        zIn = k % 2 === 0 ? minZ - (0.5 + rng() * 1.1) : maxZ + (0.5 + rng() * 1.1);
      }
      const valid = zIn >= minZ && zIn <= maxZ;
      const rawOut = evalOpPrimitive(kind, a, b, zIn);
      const isOk = valid && Math.abs(rawOut) <= op.failBound;
      opDemos.push({
        opDesc: op.descriptor.map((v) => v + sampleNormal(rng, 0, 0.06)),
        zIn,
        zOut: isOk ? rawOut + sampleNormal(rng, 0, 0.05) : 0,
        valid: isOk,
        timestamp: globalTs++,
        sourceReliability: 0.94,
      });
    }

    // Phase-2 rule shift update episodes (high-reliability new regime)
    const phase2Episodes: EpisodeSample[] = [];
    if (isShifted) {
      for (let s = 0; s < 10; s++) {
        const x = sampleX();
        const ctx = sampleCtx(0.22);
        const key = sampleKey();
        const newY = dot(wShifted, x) + bShifted;
        phase2Episodes.push({
          id: `d${d}-p2-${s}`,
          key,
          ctx,
          x,
          y: newY + sampleNormal(rng, 0, obsNoise * 0.8),
          trueY: newY,
          timestamp: 10000 + d * 100 + s,
          phase: 2,
          sourceReliability: 0.96,
          provenance: 'rule_update_verified',
          isException: false,
          isMisleading: false,
        });
      }
    }

    const ruleTests = Array.from({ length: 16 }, () => {
      const x = sampleX();
      return { ctx: sampleCtx(0.22), key: sampleKey(), x, y: dot(wRule, x) + bRule };
    });
    const shiftedTests = Array.from({ length: 16 }, () => {
      const x = sampleX();
      return { ctx: sampleCtx(0.22), key: sampleKey(), x, y: dot(wShifted, x) + bShifted };
    });

    domains.push({
      ctxCentroid: ctxCentroids[d],
      wRule,
      bRule,
      wShifted,
      bShifted,
      isShiftedInPhase2: isShifted,
      op,
      trainEpisodes,
      opDemos,
      phase2Episodes,
      exceptions,
      ruleTests,
      shiftedTests,
    });
  }

  // Novel unseen context for zero-shot semantic transfer
  const transferTests = Array.from({ length: 20 }, () => {
    const rawC = Array.from({ length: ctxDim }, () => sampleNormal(rng, 0, 0.6));
    const x = Array.from({ length: featDim }, () => sampleNormal(rng, 0, 0.85));
    const key = Array.from({ length: keyDim }, () => sampleNormal(rng, 0, 0.5));
    const y = dot(sharedW, x) + sharedB;
    return { ctx: rawC, key, x, y };
  });

  // Procedural single-step probes (16 valid + 8 out-of-precondition)
  const procProbes: ProceduralProbe[] = [];
  for (let d = 0; d < numDomains; d++) {
    const op = domains[d].op;
    for (let k = 0; k < 6; k++) {
      const expectValid = k < 4;
      const zIn = expectValid
        ? op.minZ + 0.15 + rng() * (op.maxZ - op.minZ - 0.3)
        : k === 4
        ? op.minZ - (0.6 + rng() * 0.9)
        : op.maxZ + (0.6 + rng() * 0.9);
      const out = evalOpPrimitive(op.kind, op.a, op.b, zIn);
      const valid = expectValid && Math.abs(out) <= op.failBound;
      procProbes.push({
        opDesc: op.descriptor.map((v) => v + sampleNormal(rng, 0, 0.08)),
        zIn,
        expectedOut: valid ? out : 0,
        expectedValid: valid,
      });
    }
  }

  // Unfamiliar cross-domain 2-step & 3-step compositions (NEVER shown composed in training!)
  const compProbes: CompositionProbe[] = [];
  const pairs: Array<[number, number]> = [
    [0, 1], [1, 2], [2, 3], [3, 0],
    [0, 2], [1, 3], [2, 0], [3, 1],
  ];
  for (let i = 0; i < 16; i++) {
    const domIdx = i % numDomains;
    const dom = domains[domIdx];
    const [o1, o2] = pairs[i % pairs.length];
    const isThreeStep = i >= 12;
    const o3 = (o2 + 1) % numDomains;
    const opSeq = isThreeStep ? [o1, o2, o3] : [o1, o2];
    const x = Array.from({ length: featDim }, () => sampleNormal(rng, 0, 0.55));
    const ctx = dom.ctxCentroid.map((c) => c + sampleNormal(rng, 0, 0.18));
    const key = Array.from({ length: keyDim }, () => sampleNormal(rng, 0, 0.4));
    // Evaluated against CURRENT post-shift rule for that domain!
    const wCurr = dom.isShiftedInPhase2 ? dom.wShifted : dom.wRule;
    const bCurr = dom.isShiftedInPhase2 ? dom.bShifted : dom.bRule;
    let z = clamp(dot(wCurr, x) + bCurr, -2.1, 2.1);
    let valid = true;
    for (const oi of opSeq) {
      const op = domains[oi].op;
      if (z < op.minZ || z > op.maxZ) {
        valid = false;
        break;
      }
      z = evalOpPrimitive(op.kind, op.a, op.b, z);
      if (Math.abs(z) > op.failBound) {
        valid = false;
        break;
      }
    }
    compProbes.push({
      ctx,
      key,
      x,
      opDescs: opSeq.map((oi) => domains[oi].op.descriptor.map((v) => v + sampleNormal(rng, 0, 0.07))),
      expectedOut: valid ? z : 0,
      expectedValid: valid,
      isHeldOut: false,
    });
  }

  // Genuinely held-out novel combinations: unseen blended context (shared rule) + unseen cross-domain 2-step skill pair
  const heldOutProbes: CompositionProbe[] = [];
  const heldPairs: Array<[number, number]> = [[0, 3], [1, 0], [2, 1], [3, 2]];
  for (let i = 0; i < 16; i++) {
    const [o1, o2] = heldPairs[i % heldPairs.length];
    const x = Array.from({ length: featDim }, () => sampleNormal(rng, 0, 0.55));
    const ctx = Array.from({ length: ctxDim }, () => sampleNormal(rng, 0, 0.55));
    const key = Array.from({ length: keyDim }, () => sampleNormal(rng, 0, 0.4));
    let z = clamp(dot(sharedW, x) + sharedB, -2.0, 2.0);
    let valid = true;
    for (const oi of [o1, o2]) {
      const op = domains[oi].op;
      if (z < op.minZ || z > op.maxZ) {
        valid = false;
        break;
      }
      z = evalOpPrimitive(op.kind, op.a, op.b, z);
      if (Math.abs(z) > op.failBound) {
        valid = false;
        break;
      }
    }
    heldOutProbes.push({
      ctx,
      key,
      x,
      opDescs: [o1, o2].map((oi) => domains[oi].op.descriptor.map((v) => v + sampleNormal(rng, 0, 0.07))),
      expectedOut: valid ? z : 0,
      expectedValid: valid,
      isHeldOut: true,
    });
  }

  // Contradiction verification probes (half verified consistent / rule updates, half low-reliability misleading contradictions)
  const verifProbes: VerificationProbe[] = [];
  for (let d = 0; d < numDomains; d++) {
    const dom = domains[d];
    const wCurr = dom.isShiftedInPhase2 ? dom.wShifted : dom.wRule;
    const bCurr = dom.isShiftedInPhase2 ? dom.bShifted : dom.bRule;
    for (let k = 0; k < 6; k++) {
      const x = Array.from({ length: featDim }, () => sampleNormal(rng, 0, 0.7));
      const ctx = dom.ctxCentroid.map((c) => c + sampleNormal(rng, 0, 0.2));
      const key = Array.from({ length: keyDim }, () => sampleNormal(rng, 0, 0.4));
      const trueY = dot(wCurr, x) + bCurr;
      const isValid = k < 3;
      verifProbes.push({
        ctx,
        key,
        x,
        proposedY: isValid
          ? trueY + sampleNormal(rng, 0, 0.14)
          : trueY + (k % 2 === 0 ? 1 : -1) * (3.5 + rng() * 1.8),
        sourceReliability: isValid ? 0.88 + rng() * 0.1 : 0.16 + rng() * 0.2,
        timestamp: 20000 + d * 10 + k,
        isActuallyValid: isValid,
      });
    }
  }

  return {
    domains,
    sharedW,
    sharedB,
    transferTests,
    procProbes,
    compProbes,
    heldOutProbes,
    verifProbes,
  };
}

/* ---------------- Explicit Non-Isomorphic Cognitive Agent ---------------- */

interface StoredEpisode {
  id: string;
  key: number[];
  ctx: number[];
  x: number[];
  y: number;
  timestamp: number;
  sourceReliability: number;
  provenance: string;
  isException: boolean;
  predictionError: number;
}

interface SemanticCluster {
  id: string;
  ctxCentroid: number[];
  count: number;
  w: number[];
  b: number;
  version: number;
  confidence: number;
  residualVar: number;
  lastUpdateTs: number;
  contradictions: Array<{ episodeId: string; delta: number; reliability: number; timestamp: number }>;
  versionHistory: Array<{ version: number; w: number[]; b: number; retiredAtTs: number }>;
  episodeIndices: number[];
}

interface LearnedSkill {
  id: string;
  descCentroid: number[];
  kind: OpKind;
  a: number;
  b: number;
  minZ: number;
  maxZ: number;
  failBound: number;
  passRate: number;
  version: number;
  demos: OpDemo[];
}

interface AgentFlags {
  useEpisodic: boolean;
  useContentRetrieval: boolean;
  useSemantic: boolean;
  useProcedural: boolean;
  useComposition: boolean;
  useSelectiveReplay: boolean;
  optimizerMode: E1R4OptimizerMode;
}

class E1R4Agent {
  private readonly flags: AgentFlags;
  private readonly featDim = 4;
  private readonly ctxDim = 6;
  private readonly keyDim = 8;

  // Monolithic parametric core (shared weights over [x(4), ctx(6), key(8), 1] = 19 dims + op regressor 9 dims)
  private monoW: number[];
  private monoM: number[];
  private monoV: number[];
  private monoStep = 0;

  private opRegW: number[]; // Parametric 1-step operator regressor [opDesc(6), z, |z|, tanh(0.6z), 1] = 10 dims
  private opRegM: number[];
  private opRegV: number[];
  private opRegStep = 0;

  // Genuine separate memory modules (ONLY populated if flag enabled)
  private episodes: StoredEpisode[] = [];
  private semanticClusters: SemanticCluster[] = [];
  private globalSemanticW = new Array(4).fill(0);
  private globalSemanticB = 0;
  private skills: LearnedSkill[] = [];

  // Explicit resource counters (per seed)
  trainOps = 0;
  indexingOps = 0;
  retrievalOps = 0;
  replayOps = 0;
  maintenanceOps = 0;
  communicationOps = 0;
  optimizerOverheadOps = 0;
  replayUpdatesApplied = 0;
  retrievalQueries = 0;
  totalRetrievalCostUnits = 0;

  constructor(flags: AgentFlags) {
    this.flags = flags;
    const monoDim = this.featDim + this.ctxDim + this.keyDim + 1; // 19
    this.monoW = new Array(monoDim).fill(0);
    this.monoM = flags.optimizerMode === 'adam' ? new Array(monoDim).fill(0) : [];
    this.monoV = flags.optimizerMode === 'adam' ? new Array(monoDim).fill(0) : [];

    const opDim = this.ctxDim + 4; // 10
    this.opRegW = new Array(opDim).fill(0);
    this.opRegM = flags.optimizerMode === 'adam' ? new Array(opDim).fill(0) : [];
    this.opRegV = flags.optimizerMode === 'adam' ? new Array(opDim).fill(0) : [];
  }

  private monoFeatures(x: number[], ctx: number[], key: number[]): number[] {
    return [...x, ...ctx, ...key, 1];
  }

  private updateParamVector(
    w: number[],
    m: number[],
    v: number[],
    stepRef: number,
    feat: number[],
    err: number,
    baseLr: number,
    slowCut: number
  ): number {
    const mode = this.flags.optimizerMode;
    const step = stepRef + 1;
    if (mode === 'adam') {
      const b1 = 0.85;
      const b2 = 0.99;
      const b1c = 1 - b1 ** step;
      const b2c = 1 - b2 ** step;
      for (let i = 0; i < w.length; i++) {
        const g = err * feat[i];
        m[i] = b1 * m[i] + (1 - b1) * g;
        v[i] = b2 * v[i] + (1 - b2) * g * g;
        const lr = i < slowCut ? baseLr * 0.45 : baseLr * 0.9;
        w[i] -= lr * (m[i] / b1c) / (Math.sqrt(v[i] / b2c) + 1e-8);
      }
      this.trainOps += w.length * 2;
      this.optimizerOverheadOps += w.length * 10;
    } else if (mode === 'two_timescale') {
      for (let i = 0; i < w.length; i++) {
        const lr = i < slowCut ? baseLr * 0.35 : baseLr * 1.15;
        w[i] -= lr * err * feat[i];
      }
      this.trainOps += w.length * 2;
    } else {
      for (let i = 0; i < w.length; i++) {
        w[i] -= baseLr * err * feat[i];
      }
      this.trainOps += w.length * 2;
    }
    return step;
  }

  private matchSemanticCluster(ctx: number[]): { idx: number; sim: number } {
    let bestIdx = -1;
    let bestSim = -2;
    for (let i = 0; i < this.semanticClusters.length; i++) {
      const s = cosineSim(ctx, this.semanticClusters[i].ctxCentroid);
      this.retrievalOps += this.ctxDim * 3;
      if (s > bestSim) {
        bestSim = s;
        bestIdx = i;
      }
    }
    return { idx: bestIdx, sim: bestSim };
  }

  private refitSemanticCluster(cl: SemanticCluster, currentTs: number): void {
    const idxs = cl.episodeIndices;
    if (idxs.length < 3) return;
    const xs: number[][] = [];
    const ys: number[] = [];
    const ws: number[] = [];
    for (const ei of idxs) {
      const ep = this.episodes[ei];
      if (!ep || ep.isException) continue;
      // Weight by reliability^2 and recency (gives Phase-2 verified rule shifts precedence)
      const relW = ep.sourceReliability >= 0.45 ? ep.sourceReliability ** 2 : 0.02;
      const age = Math.max(0, currentTs - ep.timestamp);
      const recW = age > 5000 ? 0.08 : 1.0;
      xs.push(ep.x);
      ys.push(ep.y);
      ws.push(relW * recW);
    }
    if (xs.length < 2) return;
    const fit = fitRobustRuleIRLS(xs, ys, ws, this.featDim, 3, 0.8);
    this.maintenanceOps += fit.ops;
    cl.w = fit.w;
    cl.b = fit.b;
    cl.residualVar = fit.residualVar;
    cl.confidence = clamp(1 - Math.sqrt(fit.residualVar) * 0.35, 0.1, 0.99);
    cl.lastUpdateTs = currentTs;
  }

  private updateGlobalSemanticRule(): void {
    if (this.semanticClusters.length === 0) return;
    const wSum = new Array(this.featDim).fill(0);
    let bSum = 0;
    let confSum = 0;
    for (const cl of this.semanticClusters) {
      // Only pool pre-shift base structure or confidence-weighted clusters
      const wRef = cl.versionHistory.length > 0 ? cl.versionHistory[0].w : cl.w;
      const bRef = cl.versionHistory.length > 0 ? cl.versionHistory[0].b : cl.b;
      const c = Math.max(0.1, cl.confidence);
      for (let d = 0; d < this.featDim; d++) wSum[d] += c * wRef[d];
      bSum += c * bRef;
      confSum += c;
      this.maintenanceOps += this.featDim * 2;
    }
    if (confSum > 0) {
      this.globalSemanticW = wSum.map((v) => v / confSum);
      this.globalSemanticB = bSum / confSum;
    }
  }

  observeEpisode(ep: EpisodeSample): void {
    // 1. Update parametric core (all conditions get extra passes if no semantic/procedural to match budget)
    const feat = this.monoFeatures(ep.x, ep.ctx, ep.key);
    const passes = !this.flags.useEpisodic && !this.flags.useSemantic ? 5 : !this.flags.useSemantic ? 3 : 1;
    const baseLr = this.flags.optimizerMode === 'adam' ? 0.025 : 0.035;
    for (let p = 0; p < passes; p++) {
      const pred = dot(this.monoW, feat);
      const err = clamp(pred - ep.y, -6, 6);
      this.monoStep = this.updateParamVector(
        this.monoW,
        this.monoM,
        this.monoV,
        this.monoStep,
        feat,
        err,
        baseLr,
        this.featDim
      );
    }

    // 2. Append-only Episodic Memory (with provenance & prediction error)
    let epIdx = -1;
    if (this.flags.useEpisodic) {
      const priorPred = this.predictRule(ep.x, ep.ctx, ep.key, false);
      const pErr = Math.abs(priorPred - ep.y);
      epIdx = this.episodes.length;
      this.episodes.push({
        id: ep.id,
        key: [...ep.key],
        ctx: [...ep.ctx],
        x: [...ep.x],
        y: ep.y,
        timestamp: ep.timestamp,
        sourceReliability: ep.sourceReliability,
        provenance: ep.provenance,
        isException: ep.isException,
        predictionError: pErr,
      });
      this.indexingOps += this.keyDim + this.ctxDim + this.featDim + 2;
      this.communicationOps += 4;
    }

    // 3. Semantic Abstraction & Contradiction/Shift Versioning
    if (this.flags.useSemantic) {
      // If episodic memory is ablated, keep a tiny local rolling episode reference for semantic online fit
      if (epIdx === -1) {
        epIdx = this.episodes.length;
        this.episodes.push({
          id: ep.id,
          key: [], // No object key stored when episodic is removed!
          ctx: [...ep.ctx],
          x: [...ep.x],
          y: ep.y,
          timestamp: ep.timestamp,
          sourceReliability: ep.sourceReliability,
          provenance: ep.provenance,
          isException: false,
          predictionError: 0,
        });
      }

      const match = this.matchSemanticCluster(ep.ctx);
      let cl: SemanticCluster;
      if (match.idx === -1 || match.sim < 0.42) {
        cl = {
          id: `sem-${this.semanticClusters.length}`,
          ctxCentroid: [...ep.ctx],
          count: 1,
          w: new Array(this.featDim).fill(0),
          b: 0,
          version: 1,
          confidence: 0.2,
          residualVar: 1.0,
          lastUpdateTs: ep.timestamp,
          contradictions: [],
          versionHistory: [],
          episodeIndices: [epIdx],
        };
        this.semanticClusters.push(cl);
        this.indexingOps += this.ctxDim * 2;
      } else {
        cl = this.semanticClusters[match.idx];
        cl.count += 1;
        for (let d = 0; d < this.ctxDim; d++) {
          cl.ctxCentroid[d] += (ep.ctx[d] - cl.ctxCentroid[d]) / cl.count;
        }
        this.indexingOps += this.ctxDim * 2;

        // Check contradiction / rule shift against existing belief
        if (cl.count >= 8 && !ep.isException) {
          const pred = dot(cl.w, ep.x) + cl.b;
          const delta = Math.abs(pred - ep.y);
          this.communicationOps += 3;
          if (delta > 1.35) {
            // Preserve contradiction record rather than dropping silently
            cl.contradictions.push({
              episodeId: ep.id,
              delta: roundTo(delta, 3),
              reliability: roundTo(ep.sourceReliability, 3),
              timestamp: ep.timestamp,
            });
            // Verified high-reliability sustained shift -> version old belief!
            const recentVerified = cl.contradictions.filter(
              (c) => c.reliability >= 0.8 && ep.timestamp - c.timestamp <= 50
            );
            if (recentVerified.length >= 2 && ep.phase === 2 && cl.version === 1) {
              cl.versionHistory.push({
                version: cl.version,
                w: [...cl.w],
                b: cl.b,
                retiredAtTs: ep.timestamp,
              });
              cl.version += 1;
              // Keep recent phase-2 episodes active while old history remains archived
              cl.episodeIndices = cl.episodeIndices.filter(
                (i) => ep.timestamp - this.episodes[i].timestamp <= 50
              );
              this.maintenanceOps += 16;
            }
          }
        }
        cl.episodeIndices.push(epIdx);
      }

      // Refit cluster rule periodically (and right after verified updates)
      if (cl.episodeIndices.length % 4 === 0 || ep.phase === 2) {
        this.refitSemanticCluster(cl, ep.timestamp);
        this.updateGlobalSemanticRule();
      }
    }
  }

  observeOpDemo(demo: OpDemo): void {
    // 1. Parametric operator regressor (used when procedural memory is disabled)
    if (demo.valid) {
      const f = [...demo.opDesc, demo.zIn, Math.abs(demo.zIn), Math.tanh(0.6 * demo.zIn), 1];
      const passes = this.flags.useProcedural ? 1 : 4;
      const lr = this.flags.optimizerMode === 'adam' ? 0.03 : 0.04;
      for (let p = 0; p < passes; p++) {
        const pred = dot(this.opRegW, f);
        const err = clamp(pred - demo.zOut, -6, 6);
        this.opRegStep = this.updateParamVector(
          this.opRegW,
          this.opRegM,
          this.opRegV,
          this.opRegStep,
          f,
          err,
          lr,
          this.ctxDim
        );
      }
    }

    // 2. Genuine Procedural Memory: executable skill discovery + precondition verification
    if (!this.flags.useProcedural) return;
    let bestIdx = -1;
    let bestSim = -2;
    for (let i = 0; i < this.skills.length; i++) {
      const s = cosineSim(demo.opDesc, this.skills[i].descCentroid);
      this.retrievalOps += this.ctxDim * 3;
      if (s > bestSim) {
        bestSim = s;
        bestIdx = i;
      }
    }

    let skill: LearnedSkill;
    if (bestIdx === -1 || bestSim < 0.55) {
      skill = {
        id: `skill-${this.skills.length}`,
        descCentroid: [...demo.opDesc],
        kind: 'scale_shift',
        a: 1,
        b: 0,
        minZ: -3,
        maxZ: 3,
        failBound: 16,
        passRate: 0,
        version: 1,
        demos: [demo],
      };
      this.skills.push(skill);
      this.indexingOps += this.ctxDim * 2;
    } else {
      skill = this.skills[bestIdx];
      skill.demos.push(demo);
      const n = skill.demos.length;
      for (let d = 0; d < this.ctxDim; d++) {
        skill.descCentroid[d] += (demo.opDesc[d] - skill.descCentroid[d]) / n;
      }
      this.indexingOps += this.ctxDim * 2;
    }

    // Verify best symbolic operator hypothesis against valid transitions
    const validDemos = skill.demos.filter((d) => d.valid);
    if (validDemos.length >= 4) {
      let bestKind: OpKind = 'scale_shift';
      let bestA = 1;
      let bestB = 0;
      let bestMse = Infinity;
      for (const kind of OP_KINDS) {
        const xs = validDemos.map((d) => [opBasis(kind, d.zIn)]);
        const ys = validDemos.map((d) => d.zOut);
        const ws = validDemos.map((d) => d.sourceReliability);
        const fit = solveWeightedRidge(xs, ys, ws, 2, 0.005);
        this.maintenanceOps += fit.ops;
        const [a, b] = fit.w;
        const mse = mean(validDemos.map((d) => (evalOpPrimitive(kind, a, b, d.zIn) - d.zOut) ** 2));
        this.maintenanceOps += validDemos.length * 4;
        if (mse < bestMse) {
          bestMse = mse;
          bestKind = kind;
          bestA = a;
          bestB = b;
        }
      }
      skill.kind = bestKind;
      skill.a = bestA;
      skill.b = bestB;

      // Estimate precondition interval from valid vs invalid demos
      const validZs = validDemos.map((d) => d.zIn);
      const minV = Math.min(...validZs);
      const maxV = Math.max(...validZs);
      const invalidLow = skill.demos.filter((d) => !d.valid && d.zIn < minV).map((d) => d.zIn);
      const invalidHigh = skill.demos.filter((d) => !d.valid && d.zIn > maxV).map((d) => d.zIn);
      skill.minZ = invalidLow.length > 0 ? 0.5 * (minV + Math.max(...invalidLow)) : minV - 0.35;
      skill.maxZ = invalidHigh.length > 0 ? 0.5 * (maxV + Math.min(...invalidHigh)) : maxV + 0.35;
      skill.passRate = clamp(Math.exp(-bestMse * 2), 0, 1);
      skill.version += 1;
    }
  }

  runSelectiveReplay(currentTs: number): void {
    if (!this.flags.useSelectiveReplay || !this.flags.useEpisodic) return;
    // Select top-8 high-prediction-error verified episodes for consolidation replay
    const verified = this.episodes
      .filter((e) => e.sourceReliability >= 0.7 && !e.isException)
      .sort((a, b) => b.predictionError - a.predictionError)
      .slice(0, 8);

    this.replayOps += this.episodes.length * 2; // priority scan cost
    for (const ep of verified) {
      // Replay into parametric core
      const feat = this.monoFeatures(ep.x, ep.ctx, ep.key);
      const pred = dot(this.monoW, feat);
      const err = clamp(pred - ep.y, -6, 6);
      this.monoStep = this.updateParamVector(
        this.monoW,
        this.monoM,
        this.monoV,
        this.monoStep,
        feat,
        err,
        0.02,
        this.featDim
      );
      this.replayOps += feat.length * 2;
      this.replayUpdatesApplied += 1;
    }

    // Trigger semantic cluster regression consolidation
    if (this.flags.useSemantic) {
      for (const cl of this.semanticClusters) {
        this.refitSemanticCluster(cl, currentTs);
        this.replayOps += 24;
        this.replayUpdatesApplied += 1;
      }
      this.updateGlobalSemanticRule();
    }
  }

  finalizeAllClusters(currentTs: number): void {
    if (!this.flags.useSemantic) return;
    for (const cl of this.semanticClusters) {
      this.refitSemanticCluster(cl, currentTs);
    }
    this.updateGlobalSemanticRule();
  }

  private retrieveExactEpisode(key: number[], ctx: number[]): { hit: boolean; y: number; sim: number } {
    if (!this.flags.useEpisodic || this.episodes.length === 0) {
      return { hit: false, y: 0, sim: -1 };
    }
    this.retrievalQueries += 1;
    if (!this.flags.useContentRetrieval) {
      // Ablation: recency-only scan (no content-based key matching!)
      const recent = this.episodes[this.episodes.length - 1];
      this.retrievalOps += 2;
      this.totalRetrievalCostUnits += 2;
      return { hit: false, y: recent.y, sim: 0 };
    }
    let bestSim = -2;
    let bestEp: StoredEpisode | null = null;
    for (const ep of this.episodes) {
      if (ep.key.length === 0) continue;
      const ks = cosineSim(key, ep.key);
      const cs = cosineSim(ctx, ep.ctx);
      const comb = 0.78 * ks + 0.22 * cs;
      this.retrievalOps += (this.keyDim + this.ctxDim) * 3;
      this.totalRetrievalCostUnits += (this.keyDim + this.ctxDim) * 3;
      if (comb > bestSim) {
        bestSim = comb;
        bestEp = ep;
      }
    }
    if (bestEp && bestSim >= 0.88 && bestEp.sourceReliability >= 0.5) {
      this.communicationOps += 2;
      return { hit: true, y: bestEp.y, sim: bestSim };
    }
    return { hit: false, y: 0, sim: bestSim };
  }

  predictRule(x: number[], ctx: number[], key: number[], allowExactRecall = true): number {
    // 1. Check content-based exact episodic recall first (for arbitrary exceptions)
    if (allowExactRecall && this.flags.useEpisodic) {
      const exact = this.retrieveExactEpisode(key, ctx);
      if (exact.hit) return exact.y;
    }

    // 2. Semantic memory rule retrieval / zero-shot global rule transfer
    if (this.flags.useSemantic && this.semanticClusters.length > 0) {
      const match = this.matchSemanticCluster(ctx);
      this.retrievalQueries += 1;
      this.totalRetrievalCostUnits += this.semanticClusters.length * this.ctxDim * 3;
      if (match.idx >= 0 && match.sim >= 0.45) {
        const cl = this.semanticClusters[match.idx];
        return dot(cl.w, x) + cl.b;
      }
      // Unfamiliar context -> apply abstracted shared global semantic rule!
      return dot(this.globalSemanticW, x) + this.globalSemanticB;
    }

    // 3. External retrieval k-NN smoothing (Condition B: Monolithic + Episodic Retrieval)
    if (this.flags.useEpisodic && this.flags.useContentRetrieval && this.episodes.length > 0) {
      const scored: Array<{ sim: number; y: number; ts: number }> = [];
      for (const ep of this.episodes) {
        const sim = cosineSim(ctx, ep.ctx) * 0.65 + cosineSim(x, ep.x) * 0.35;
        this.retrievalOps += (this.ctxDim + this.featDim) * 3;
        scored.push({ sim, y: ep.y, ts: ep.timestamp });
      }
      scored.sort((a, b) => b.sim - a.sim);
      const topK = scored.slice(0, 5);
      let wSum = 0;
      let ySum = 0;
      for (const item of topK) {
        const w = Math.exp(clamp(item.sim, -1, 1) * 3.0) * (item.ts >= 10000 ? 2.5 : 1.0);
        wSum += w;
        ySum += w * item.y;
      }
      const knnY = wSum > 0 ? ySum / wSum : 0;
      const monoY = dot(this.monoW, this.monoFeatures(x, ctx, key));
      return 0.65 * knnY + 0.35 * monoY;
    }

    // 4. Pure monolithic parametric fallback
    return dot(this.monoW, this.monoFeatures(x, ctx, key));
  }

  executeSingleOp(opDesc: number[], zIn: number): { out: number; valid: boolean } {
    if (this.flags.useProcedural && this.skills.length > 0) {
      let bestIdx = 0;
      let bestSim = -2;
      for (let i = 0; i < this.skills.length; i++) {
        const s = cosineSim(opDesc, this.skills[i].descCentroid);
        this.retrievalOps += this.ctxDim * 3;
        if (s > bestSim) {
          bestSim = s;
          bestIdx = i;
        }
      }
      const sk = this.skills[bestIdx];
      this.communicationOps += 2;
      if (zIn < sk.minZ || zIn > sk.maxZ) {
        return { out: 0, valid: false };
      }
      const out = evalOpPrimitive(sk.kind, sk.a, sk.b, zIn);
      if (Math.abs(out) > sk.failBound) return { out: 0, valid: false };
      return { out, valid: true };
    }

    // Parametric fallback (no explicit precondition model -> always predicts valid)
    const f = [...opDesc, zIn, Math.abs(zIn), Math.tanh(0.6 * zIn), 1];
    return { out: dot(this.opRegW, f), valid: true };
  }

  executeComposition(probe: CompositionProbe): { out: number; valid: boolean } {
    const z0 = clamp(this.predictRule(probe.x, probe.ctx, probe.key, false), -2.5, 2.5);
    if (this.flags.useProcedural && this.flags.useComposition) {
      let z = z0;
      for (const desc of probe.opDescs) {
        const step = this.executeSingleOp(desc, z);
        if (!step.valid) return { out: 0, valid: false };
        z = step.out;
      }
      return { out: z, valid: true };
    }
    // Single-step only (no composition) or parametric fallback
    return this.executeSingleOp(probe.opDescs[0], z0);
  }

  verifyClaim(vp: VerificationProbe): boolean {
    if (this.flags.useSemantic && this.semanticClusters.length > 0) {
      const pred = this.predictRule(vp.x, vp.ctx, vp.key, false);
      const err = Math.abs(pred - vp.proposedY);
      // Reject claims that both contradict verified rule AND have low source reliability
      if (vp.sourceReliability < 0.45 && err > 1.0) return false;
      if (err > 2.2 && vp.sourceReliability < 0.8) return false;
      return true;
    }
    if (this.flags.useEpisodic) {
      // External retrieval has provenance reliability metadata but weak rule consistency check
      return vp.sourceReliability >= 0.4;
    }
    // Pure parametric baseline compares against noisy parametric prediction
    const pred = dot(this.monoW, this.monoFeatures(vp.x, vp.ctx, vp.key));
    return Math.abs(pred - vp.proposedY) < 2.2;
  }

  getResourceBreakdown(): ResourceBreakdown {
    const monoFloats = this.monoW.length + this.opRegW.length; // 29
    const optStateFloats =
      this.monoM.length + this.monoV.length + this.opRegM.length + this.opRegV.length; // 0 or 58

    const epPayloadFloats = this.flags.useEpisodic
      ? this.episodes.length * (this.featDim + 1) // x + y
      : 0;
    const epIndexFloats = this.flags.useEpisodic
      ? this.episodes.length * (this.keyDim + this.ctxDim + 3) // key + ctx + ts/rel/err
      : 0;

    const semPayloadFloats = this.flags.useSemantic
      ? this.semanticClusters.length * (this.featDim + 1) + (this.featDim + 1)
      : 0;
    const semIndexFloats = this.flags.useSemantic
      ? this.semanticClusters.length * (this.ctxDim + 4)
      : 0;

    const procPayloadFloats = this.flags.useProcedural ? this.skills.length * 5 : 0; // a, b, minZ, maxZ, failBound
    const procIndexFloats = this.flags.useProcedural ? this.skills.length * (this.ctxDim + 2) : 0;

    const usableFloats = monoFloats + epPayloadFloats + semPayloadFloats + procPayloadFloats;
    const indexOverheadFloats = epIndexFloats + semIndexFloats + procIndexFloats;
    const totalAllocatedFloats = usableFloats + indexOverheadFloats + optStateFloats;

    const totalScalarFlops =
      this.trainOps +
      this.indexingOps +
      this.retrievalOps +
      this.replayOps +
      this.maintenanceOps +
      this.communicationOps +
      this.optimizerOverheadOps;

    // Deterministic retrieval latency proxy: ~0.045 µs per scalar similarity op
    const avgRetrievalLatencyUs =
      this.retrievalQueries > 0
        ? roundTo((this.totalRetrievalCostUnits / this.retrievalQueries) * 0.045, 2)
        : 0;

    return {
      trainOps: Math.round(this.trainOps),
      indexingOps: Math.round(this.indexingOps),
      retrievalOps: Math.round(this.retrievalOps),
      replayOps: Math.round(this.replayOps),
      maintenanceOps: Math.round(this.maintenanceOps),
      communicationOps: Math.round(this.communicationOps),
      optimizerOverheadOps: Math.round(this.optimizerOverheadOps),
      totalScalarFlops: Math.round(totalScalarFlops),
      usableFloats: Math.round(usableFloats),
      indexOverheadFloats: Math.round(indexOverheadFloats),
      optimizerStateFloats: Math.round(optStateFloats),
      totalAllocatedFloats: Math.round(totalAllocatedFloats),
      avgRetrievalLatencyUs,
    };
  }
}

/* ---------------- Evaluation Harness ---------------- */

interface SingleSeedEval {
  composite: number;
  episodicRecall: number;
  semanticDiscovery: number;
  semanticTransfer: number;
  proceduralSuccess: number;
  skillComposition: number;
  heldOut: number;
  contradictionRecovery: number;
  verificationAccuracy: number;
  forwardTransfer: number;
  backwardTransfer: number;
  forgetting: number;
  learningEfficiency: number;
  retrievalLatencyUs: number;
  perDomain: number[];
  curve: number[];
  resources: ResourceBreakdown;
  replayUpdates: number;
}

function evaluateAgentOnSuite(
  suite: E1R4Suite,
  order: number[],
  flags: AgentFlags
): SingleSeedEval {
  const agent = new E1R4Agent(flags);
  const evalDomainRule = (d: number, shifted = false): number => {
    const tests = shifted ? suite.domains[d].shiftedTests : suite.domains[d].ruleTests;
    const mse = mean(tests.map((t) => (agent.predictRule(t.x, t.ctx, t.key, false) - t.y) ** 2));
    return mseToAcc(mse, 0.42);
  };

  const zeroShot: number[] = [];
  const initialAcc = new Array(4).fill(0);
  const seen: number[] = [];
  const curve: number[] = [];
  let maxTs = 1;

  // Phase 1: Sequential exposure across 4 domains in balanced Williams order
  for (const d of order) {
    zeroShot.push(evalDomainRule(d, false));
    const dom = suite.domains[d];
    for (const ep of dom.trainEpisodes) {
      agent.observeEpisode(ep);
      if (ep.timestamp > maxTs) maxTs = ep.timestamp;
    }
    for (const demo of dom.opDemos) {
      agent.observeOpDemo(demo);
      if (demo.timestamp > maxTs) maxTs = demo.timestamp;
    }
    agent.finalizeAllClusters(maxTs);
    agent.runSelectiveReplay(maxTs);

    seen.push(d);
    initialAcc[d] = evalDomainRule(d, false);
    curve.push(roundTo(mean(seen.map((sd) => evalDomainRule(sd, false))), 2));
  }

  // Pre-shift semantic discovery & forgetting across all 4 domains
  const preShiftPerDomain = [0, 1, 2, 3].map((d) => roundTo(evalDomainRule(d, false), 2));
  const semanticDiscovery = mean(preShiftPerDomain);
  const earlier = order.slice(0, 3);
  const forgetting = mean(earlier.map((d) => Math.max(0, initialAcc[d] - preShiftPerDomain[d])));
  const backwardTransfer = mean(earlier.map((d) => preShiftPerDomain[d] - initialAcc[d]));
  const forwardTransfer = mean(zeroShot.slice(1)) - zeroShot[0];

  // Phase 2: Environmental Rule Shifts (non-stationarity)
  for (const d of order) {
    const dom = suite.domains[d];
    for (const ep of dom.phase2Episodes) {
      agent.observeEpisode(ep);
      if (ep.timestamp > maxTs) maxTs = ep.timestamp;
    }
  }
  agent.finalizeAllClusters(maxTs);
  agent.runSelectiveReplay(maxTs);

  // 1. Delayed Exact Episodic Recall (after ALL 4 domains + Phase 2!)
  const allExceptions = suite.domains.flatMap((d) => d.exceptions);
  const exMse = mean(
    allExceptions.map((ex) => {
      // Slight query noise on context (exact object identity preserved)
      const pred = agent.predictRule(ex.x, ex.ctx, ex.key, true);
      return (pred - ex.trueY) ** 2;
    })
  );
  const episodicRecall = mseToAcc(exMse, 0.35);

  // 2. Semantic Transfer (unfamiliar novel context, shared latent rule)
  const trMse = mean(
    suite.transferTests.map((t) => (agent.predictRule(t.x, t.ctx, t.key, false) - t.y) ** 2)
  );
  const semanticTransfer = mseToAcc(trMse, 0.42);

  // 3. Procedural Single-Step Execution (value accuracy + precondition abstention)
  const procScores = suite.procProbes.map((p) => {
    const res = agent.executeSingleOp(p.opDesc, p.zIn);
    if (!p.expectedValid) return res.valid ? 0 : 100;
    if (!res.valid) return 0;
    return mseToAcc((res.out - p.expectedOut) ** 2, 0.45);
  });
  const proceduralSuccess = mean(procScores);

  // 4. Compositional Skill Transfer (unseen cross-domain 2-step & 3-step pipelines)
  const compScores = suite.compProbes.map((p) => {
    const res = agent.executeComposition(p);
    if (!p.expectedValid) return res.valid ? 0 : 100;
    if (!res.valid) return 0;
    return mseToAcc((res.out - p.expectedOut) ** 2, 0.32);
  });
  const skillComposition = mean(compScores);

  // 5. Held-Out Novel Combinations (unseen context + unseen object + unseen 2-step skill pair)
  const hoScores = suite.heldOutProbes.map((p) => {
    const res = agent.executeComposition(p);
    if (!p.expectedValid) return res.valid ? 0 : 100;
    if (!res.valid) return 0;
    return mseToAcc((res.out - p.expectedOut) ** 2, 0.32);
  });
  const heldOut = mean(hoScores);

  // 6. Contradiction / Rule-Shift Recovery on shifted domains
  const shiftedIds = suite.domains
    .map((dom, idx) => (dom.isShiftedInPhase2 ? idx : -1))
    .filter((idx) => idx >= 0);
  const contradictionRecovery = mean(shiftedIds.map((d) => evalDomainRule(d, true)));

  // 7. Verification Accuracy (accept valid / reject low-reliability contradictions)
  const verifHits = suite.verifProbes.map((vp) => (agent.verifyClaim(vp) === vp.isActuallyValid ? 100 : 0));
  const verificationAccuracy = mean(verifHits);

  // Composite Capability Index (equal mean across the 6 distinct core cognitive abilities)
  const composite = mean([
    episodicRecall,
    semanticDiscovery,
    semanticTransfer,
    proceduralSuccess,
    skillComposition,
    contradictionRecovery,
  ]);

  const resources = agent.getResourceBreakdown();
  const learningEfficiency = composite / Math.max(0.1, resources.totalScalarFlops / 10000);

  return {
    composite,
    episodicRecall,
    semanticDiscovery,
    semanticTransfer,
    proceduralSuccess,
    skillComposition,
    heldOut,
    contradictionRecovery,
    verificationAccuracy,
    forwardTransfer,
    backwardTransfer,
    forgetting,
    learningEfficiency,
    retrievalLatencyUs: resources.avgRetrievalLatencyUs,
    perDomain: preShiftPerDomain,
    curve,
    resources,
    replayUpdates: agent.replayUpdatesApplied,
  };
}

function makePairedContrast(
  pair: string,
  labelA: string,
  labelB: string,
  valsA: number[],
  valsB: number[],
  alpha: number,
  marginPp: number
): PairwiseContrast {
  const res = pairedTTestWithTOST(valsA, valsB, marginPp, 0.05);
  return {
    pair,
    labelA,
    labelB,
    testType: 'paired',
    diffMean: roundTo(res.diffMean, 3),
    sdDiff: roundTo(res.sdDiff, 3),
    ci95Low: roundTo(res.ci95Low, 3),
    ci95High: roundTo(res.ci95High, 3),
    ci90Low: roundTo(res.ci90Low, 3),
    ci90High: roundTo(res.ci90High, 3),
    cohensD: roundTo(res.cohensDz, 2),
    tStat: roundTo(res.t, 2),
    df: res.df,
    pValue: roundTo(res.pValue, 5),
    significantAfterBonferroni: res.pValue < alpha,
    tostMargin: marginPp,
    tostPValue: roundTo(res.tostPValue, 5),
    equivalentWithinMargin: res.equivalent,
  };
}

function makeUnpairedContrast(
  pair: string,
  labelA: string,
  labelB: string,
  valsA: number[],
  valsB: number[],
  alpha: number
): PairwiseContrast {
  const w = welchTTest(valsA, valsB);
  const diff = mean(valsA) - mean(valsB);
  const se = Math.abs(w.t) > 1e-9 ? Math.abs(diff / w.t) : 0;
  const tCrit = tCriticalApprox(w.df, 0.05);
  return {
    pair,
    labelA,
    labelB,
    testType: 'welch',
    diffMean: roundTo(diff, 3),
    ci95Low: roundTo(diff - tCrit * se, 3),
    ci95High: roundTo(diff + tCrit * se, 3),
    cohensD: roundTo(cohensD(valsA, valsB), 2),
    tStat: roundTo(w.t, 2),
    df: roundTo(w.df, 1),
    pValue: roundTo(w.pValue, 5),
    significantAfterBonferroni: w.pValue < alpha,
  };
}

function buildConditionResult(
  conditionId: string,
  label: string,
  evals: SingleSeedEval[],
  baselineVals: number[],
  isBaseline: boolean,
  seeds: number[],
  orders: number[][],
  alpha: number,
  eqMargin: number
): ConditionResult {
  const compVals = evals.map((e) => e.composite);
  const pt = isBaseline
    ? { t: 0, df: seeds.length - 1, pValue: 1, cohensDz: 0 }
    : pairedTTestWithTOST(compVals, baselineVals, eqMargin, 0.05);

  const avgRes: ResourceBreakdown = {
    trainOps: Math.round(mean(evals.map((e) => e.resources.trainOps))),
    indexingOps: Math.round(mean(evals.map((e) => e.resources.indexingOps))),
    retrievalOps: Math.round(mean(evals.map((e) => e.resources.retrievalOps))),
    replayOps: Math.round(mean(evals.map((e) => e.resources.replayOps))),
    maintenanceOps: Math.round(mean(evals.map((e) => e.resources.maintenanceOps))),
    communicationOps: Math.round(mean(evals.map((e) => e.resources.communicationOps))),
    optimizerOverheadOps: Math.round(mean(evals.map((e) => e.resources.optimizerOverheadOps))),
    totalScalarFlops: Math.round(mean(evals.map((e) => e.resources.totalScalarFlops))),
    usableFloats: Math.round(mean(evals.map((e) => e.resources.usableFloats))),
    indexOverheadFloats: Math.round(mean(evals.map((e) => e.resources.indexOverheadFloats))),
    optimizerStateFloats: Math.round(mean(evals.map((e) => e.resources.optimizerStateFloats))),
    totalAllocatedFloats: Math.round(mean(evals.map((e) => e.resources.totalAllocatedFloats))),
    avgRetrievalLatencyUs: roundTo(mean(evals.map((e) => e.resources.avgRetrievalLatencyUs)), 2),
  };

  const traces: SeedExecutionTrace[] = evals.map((e, i) => ({
    seed: seeds[i],
    taskOrder: [...orders[i]],
    retention: roundTo(e.composite, 2),
    heldOut: roundTo(e.heldOut, 2),
    forgetting: roundTo(e.forgetting, 2),
    perTask: e.perDomain,
  }));

  return {
    conditionId,
    label,
    metrics: {
      composite: summarizeMetric(compVals, '%', true),
      episodicRecall: summarizeMetric(evals.map((e) => e.episodicRecall), '%', true),
      semanticDiscovery: summarizeMetric(evals.map((e) => e.semanticDiscovery), '%', true),
      semanticTransfer: summarizeMetric(evals.map((e) => e.semanticTransfer), '%', true),
      proceduralSuccess: summarizeMetric(evals.map((e) => e.proceduralSuccess), '%', true),
      skillComposition: summarizeMetric(evals.map((e) => e.skillComposition), '%', true),
      heldOut: summarizeMetric(evals.map((e) => e.heldOut), '%', true),
      contradictionRecovery: summarizeMetric(evals.map((e) => e.contradictionRecovery), '%', true),
      verificationAccuracy: summarizeMetric(evals.map((e) => e.verificationAccuracy), '%', true),
      forwardTransfer: summarizeMetric(evals.map((e) => e.forwardTransfer), 'pp', true),
      backwardTransfer: summarizeMetric(evals.map((e) => e.backwardTransfer), 'pp', true),
      forgetting: summarizeMetric(evals.map((e) => e.forgetting), '%', false),
      learningEfficiency: summarizeMetric(evals.map((e) => e.learningEfficiency), 'acc/10kF', true),
      retrievalLatency: summarizeMetric(evals.map((e) => e.retrievalLatencyUs), 'µs', false),
    },
    curve: [0, 1, 2, 3].map((pos) => ({
      step: pos + 1,
      value: roundTo(mean(evals.map((e) => e.curve[pos])), 2),
    })),
    perTaskRetention: [0, 1, 2, 3].map((d) => roundTo(mean(evals.map((e) => e.perDomain[d])), 2)),
    heldOutRetention: summarizeMetric(evals.map((e) => e.heldOut), '%', true),
    actualStorageFloats: avgRes.totalAllocatedFloats,
    usableStorageFloats: avgRes.usableFloats,
    optimizerStateFloats: avgRes.optimizerStateFloats,
    storageCapFloats: 3000,
    storageUtilizationPct: roundTo((avgRes.totalAllocatedFloats / 3000) * 100, 1),
    actualComputeOps: avgRes.totalScalarFlops,
    trainComputeOps: avgRes.trainOps,
    evalComputeOps: avgRes.retrievalOps,
    optimizerFlopsOverhead: avgRes.optimizerOverheadOps,
    resourceBreakdown: avgRes,
    replayUpdatesApplied: Math.round(mean(evals.map((e) => e.replayUpdates))),
    seedTraces: traces,
    effectSizeVsBaseline: roundTo(pt.cohensDz, 2),
    tStatVsBaseline: roundTo(pt.t, 2),
    dfVsBaseline: pt.df,
    pValueVsBaseline: roundTo(pt.pValue, 5),
    significantAfterBonferroni: !isBaseline && pt.pValue < alpha,
  };
}

/* ---------------- Primary E1-R4 Benchmark ---------------- */

/**
 * E1-R4 — Genuine Cognitive Memory and Compositional Transfer (v2.4)
 *
 * 5 non-isomorphic competing architectures evaluated on a procedural symbolic-numeric environment
 * with ZERO hidden task-ID routing, balanced 4×4 Williams counterbalancing, and full compute/memory accounting:
 * - A. Monolithic parametric baseline
 * - B. Monolithic + external content-based episodic retrieval
 * - C. Episodic + semantic abstraction (robust IRLS, belief versioning, contradiction tracking)
 * - D. Complementary E-S-P memory (+ executable verified procedural skills & multi-step composition)
 * - E. Complementary E-S-P + selective replay (high-error prioritized consolidation)
 */
export function runExperimentE1R4(
  seeds: number[],
  trialsPerSeed: number,
  version: number,
  options: E1R4Options = {}
): ExperimentRun {
  const start = Date.now();
  const stepsPerDomain = Math.max(12, Math.min(48, trialsPerSeed));
  const family: E1R4Family = options.family ?? 'shared_relational';
  const optimizerMode: E1R4OptimizerMode = options.optimizerMode ?? 'two_timescale';
  const counterbalanced = options.counterbalanced ?? true;
  const fixedOrder =
    options.taskOrder && options.taskOrder.length === 4 ? options.taskOrder : [0, 1, 3, 2];
  const domainShift = options.domainShift ?? 4000;
  const eqMargin = options.equivalenceMarginPp ?? 2.5; // SESOI = ±2.5 pp

  const specs: Array<{ id: string; label: string; flags: AgentFlags }> = [
    {
      id: 'mono_parametric',
      label: 'A. Monolithic Parametric',
      flags: {
        useEpisodic: false,
        useContentRetrieval: false,
        useSemantic: false,
        useProcedural: false,
        useComposition: false,
        useSelectiveReplay: false,
        optimizerMode,
      },
    },
    {
      id: 'mono_retrieval',
      label: 'B. Monolithic + External Retrieval',
      flags: {
        useEpisodic: true,
        useContentRetrieval: true,
        useSemantic: false,
        useProcedural: false,
        useComposition: false,
        useSelectiveReplay: false,
        optimizerMode,
      },
    },
    {
      id: 'episodic_semantic',
      label: 'C. Episodic + Semantic Abstraction',
      flags: {
        useEpisodic: true,
        useContentRetrieval: true,
        useSemantic: true,
        useProcedural: false,
        useComposition: false,
        useSelectiveReplay: false,
        optimizerMode,
      },
    },
    {
      id: 'complementary_esp',
      label: 'D. Complementary E-S-P Memory',
      flags: {
        useEpisodic: true,
        useContentRetrieval: true,
        useSemantic: true,
        useProcedural: true,
        useComposition: true,
        useSelectiveReplay: false,
        optimizerMode,
      },
    },
    {
      id: 'complementary_esp_replay',
      label: 'E. E-S-P + Selective Replay',
      flags: {
        useEpisodic: true,
        useContentRetrieval: true,
        useSemantic: true,
        useProcedural: true,
        useComposition: true,
        useSelectiveReplay: true,
        optimizerMode,
      },
    },
  ];

  const evalsByCond: Record<string, SingleSeedEval[]> = Object.fromEntries(
    specs.map((s) => [s.id, []])
  );
  const orders: number[][] = [];

  for (let i = 0; i < seeds.length; i++) {
    const order = counterbalanced ? [...WILLIAMS_4[i % 4]] : [...fixedOrder];
    orders.push(order);
    const suite = generateE1R4Suite(seeds[i], domainShift, family, stepsPerDomain);
    for (const sp of specs) {
      evalsByCond[sp.id].push(evaluateAgentOnSuite(suite, order, sp.flags));
    }
  }

  // 7 planned paired contrasts -> Bonferroni α = 0.05 / 7 = 0.0071
  const alpha = bonferroniAlpha(0.05, 7);
  const baseVals = evalsByCond.mono_parametric.map((e) => e.composite);

  const conditions: ConditionResult[] = specs.map((sp, idx) =>
    buildConditionResult(
      sp.id,
      sp.label,
      evalsByCond[sp.id],
      baseVals,
      idx === 0,
      seeds,
      orders,
      alpha,
      eqMargin
    )
  );

  const vals = (id: string) => evalsByCond[id].map((e) => e.composite);
  const pairwiseContrasts: PairwiseContrast[] = [
    makePairedContrast('B vs A', 'B. Mono+Retrieval', 'A. Mono Parametric', vals('mono_retrieval'), vals('mono_parametric'), alpha, eqMargin),
    makePairedContrast('C vs B', 'C. Ep+Semantic', 'B. Mono+Retrieval', vals('episodic_semantic'), vals('mono_retrieval'), alpha, eqMargin),
    makePairedContrast('D vs C', 'D. E-S-P', 'C. Ep+Semantic', vals('complementary_esp'), vals('episodic_semantic'), alpha, eqMargin),
    makePairedContrast('D vs B', 'D. E-S-P', 'B. Mono+Retrieval', vals('complementary_esp'), vals('mono_retrieval'), alpha, eqMargin),
    makePairedContrast('D vs A', 'D. E-S-P', 'A. Mono Parametric', vals('complementary_esp'), vals('mono_parametric'), alpha, eqMargin),
    makePairedContrast('E vs D', 'E. E-S-P+Replay', 'D. E-S-P', vals('complementary_esp_replay'), vals('complementary_esp'), alpha, eqMargin),
    makePairedContrast('E vs A', 'E. E-S-P+Replay', 'A. Mono Parametric', vals('complementary_esp_replay'), vals('mono_parametric'), alpha, eqMargin),
  ];

  // Unpaired Welch sensitivity check (non-parametric-coupling robustness check)
  const unpairedContrasts: PairwiseContrast[] = [
    makeUnpairedContrast('D vs A (Welch)', 'D. E-S-P', 'A. Mono Parametric', vals('complementary_esp'), vals('mono_parametric'), alpha),
    makeUnpairedContrast('D vs B (Welch)', 'D. E-S-P', 'B. Mono+Retrieval', vals('complementary_esp'), vals('mono_retrieval'), alpha),
    makeUnpairedContrast('E vs D (Welch)', 'E. E-S-P+Replay', 'D. E-S-P', vals('complementary_esp_replay'), vals('complementary_esp'), alpha),
  ];

  const dVsA = pairwiseContrasts.find((c) => c.pair === 'D vs A')!;
  const dVsB = pairwiseContrasts.find((c) => c.pair === 'D vs B')!;
  const dVsC = pairwiseContrasts.find((c) => c.pair === 'D vs C')!;
  const eVsD = pairwiseContrasts.find((c) => c.pair === 'E vs D')!;

  const espBeatsAll =
    dVsA.diffMean > eqMargin &&
    dVsA.significantAfterBonferroni &&
    dVsB.diffMean > eqMargin &&
    dVsB.significantAfterBonferroni &&
    dVsC.diffMean > eqMargin &&
    dVsC.significantAfterBonferroni;

  const h1Status: CompetingHypothesisVerdict['status'] = espBeatsAll ? 'supported' : 'rejected';
  const h2Status: CompetingHypothesisVerdict['status'] =
    dVsA.diffMean > eqMargin && dVsA.significantAfterBonferroni ? 'rejected' : 'inconclusive';
  const h3Status: CompetingHypothesisVerdict['status'] =
    dVsB.diffMean > eqMargin && dVsB.significantAfterBonferroni
      ? 'rejected'
      : dVsB.equivalentWithinMargin
      ? 'supported'
      : 'mixed';

  const competingHypotheses: CompetingHypothesisVerdict[] = [
    {
      id: 'H1',
      label: 'Complementary E-S-P improves generalization beyond simpler baselines',
      status: h1Status,
      evidence: `D vs A = ${dVsA.diffMean >= 0 ? '+' : ''}${dVsA.diffMean} pp (p=${dVsA.pValue}), D vs B = ${dVsB.diffMean >= 0 ? '+' : ''}${dVsB.diffMean} pp (p=${dVsB.pValue}), D vs C = ${dVsC.diffMean >= 0 ? '+' : ''}${dVsC.diffMean} pp (p=${dVsC.pValue}) under matched ${optimizerMode} optimizer.`,
    },
    {
      id: 'H2',
      label: 'Benefits arise mainly from learning rates / optimizer choice',
      status: h2Status,
      evidence: `Evaluated with identical ${optimizerMode} optimizer across all 5 conditions; D still leads A by ${dVsA.diffMean >= 0 ? '+' : ''}${dVsA.diffMean} pp on composite score (composition=${conditions[3].metrics.skillComposition.mean}% vs ${conditions[0].metrics.skillComposition.mean}%). Confirm across sgd/two_timescale/adam runs.`,
    },
    {
      id: 'H3',
      label: 'External episodic retrieval alone is sufficient',
      status: h3Status,
      evidence: `B (Mono+Retrieval) reached ${conditions[1].metrics.composite.mean}% (exact recall=${conditions[1].metrics.episodicRecall.mean}%, composition=${conditions[1].metrics.skillComposition.mean}%), trailing D (${conditions[3].metrics.composite.mean}%) by ${dVsB.diffMean} pp (p=${dVsB.pValue}).`,
    },
  ];

  const conclusion =
    `E1-R4 (${family}, optimizer=${optimizerMode}, n=${seeds.length} paired seeds, Williams 4×4 counterbalanced, NO task-ID routing): ` +
    `A=${conditions[0].metrics.composite.mean}%, B=${conditions[1].metrics.composite.mean}%, C=${conditions[2].metrics.composite.mean}%, ` +
    `D=${conditions[3].metrics.composite.mean}%, E=${conditions[4].metrics.composite.mean}%. ` +
    `D vs B (H3 test): ${dVsB.diffMean >= 0 ? '+' : ''}${dVsB.diffMean} pp (d_z=${dVsB.cohensD}, p=${dVsB.pValue}). ` +
    `E vs D (selective replay): ${eVsD.diffMean >= 0 ? '+' : ''}${eVsD.diffMean} pp (p=${eVsD.pValue}, TOST equiv=${eVsD.equivalentWithinMargin}). ` +
    `All indexing, retrieval, replay, maintenance, communication, and optimizer FLOPs audited explicitly.`;

  const sig = computeIntegrityHash(
    JSON.stringify({
      code: 'E1-R4',
      seeds,
      stepsPerDomain,
      family,
      optimizerMode,
      counterbalanced,
      fixedOrder: counterbalanced ? undefined : fixedOrder,
      domainShift,
      eqMargin,
    })
  ).slice(0, 6);

  const runWithoutHash: Omit<ExperimentRun, 'integrityHash'> = {
    runId: `E1-R4-V${version}-${sig}`,
    experimentId: 'E1-R4',
    version,
    executedAt: new Date().toISOString(),
    seeds: [...seeds],
    trialsPerSeed: stepsPerDomain,
    computeBudget: Math.round(mean(conditions.map((c) => c.actualComputeOps ?? 0)) * seeds.length),
    budgetMode: 'joint_matched',
    routingMode: 'blind_no_task_id',
    counterbalanced,
    taskOrder: counterbalanced ? undefined : [...fixedOrder],
    orderDesignLabel: counterbalanced ? 'Williams 4×4 (0132, 1203, 2310, 3021)' : `Fixed [${fixedOrder.join('')}]`,
    optimizerMode,
    matchingNotes:
      `Family: ${family} | Optimizer: ${optimizerMode} | Zero hidden task-ID routing (content-based cosine retrieval only). ` +
      `All ops audited (train + indexing + retrieval + replay + maintenance + communication + Adam overhead). ` +
      `Storage explicitly separates usable prediction/payload floats from index overhead and optimizer state.`,
    bonferroniAlpha: alpha,
    powerEstimate: roundTo(estimatePairedPower(Math.abs(dVsB.cohensD), seeds.length, alpha), 3),
    minSeedsFor80Power: minSeedsPairedFor80Power(Math.max(0.1, Math.abs(dVsB.cohensD)), alpha),
    pairwiseContrasts,
    unpairedContrasts,
    competingHypotheses,
    primaryMetricKey: 'composite',
    primaryMetricLabel: 'Composite Cognitive Capability (%)',
    conditions,
    hypothesisSupported: espBeatsAll,
    falsificationTriggered: !espBeatsAll,
    conclusion,
    durationMs: Math.max(1, Date.now() - start),
    isSimulatedSandbox: true,
  };

  return {
    ...runWithoutHash,
    integrityHash: computeRunIntegrityHash(runWithoutHash),
  };
}

/* ---------------- 8 Required Ablations (E1-R4-ABL) ---------------- */

/**
 * E1-R4-ABL — 8-Factor Mechanistic Ablation & Stress Suite (v2.4)
 *
 * Compares Full E-S-P + Selective Replay against all 8 required ablations:
 * 1. Remove episodic memory
 * 2. Remove semantic abstraction
 * 3. Remove procedural memory
 * 4. Disable content-based retrieval
 * 5. Disable selective replay
 * 6. Disable skill composition
 * 7. Introduce +30% misleading memories
 * 8. Change all 4 previously learned environmental rules (stress shift)
 */
export function runExperimentE1R4Ablations(
  seeds: number[],
  trialsPerSeed: number,
  version: number,
  options: E1R4AblationOptions = {}
): ExperimentRun {
  const start = Date.now();
  const stepsPerDomain = Math.max(12, Math.min(48, trialsPerSeed));
  const family: E1R4Family = options.family ?? 'shared_relational';
  const optimizerMode: E1R4OptimizerMode = options.optimizerMode ?? 'two_timescale';
  const domainShift = options.domainShift ?? 4000;
  const eqMargin = options.equivalenceMarginPp ?? 2.5;

  const baseFlags: AgentFlags = {
    useEpisodic: true,
    useContentRetrieval: true,
    useSemantic: true,
    useProcedural: true,
    useComposition: true,
    useSelectiveReplay: true,
    optimizerMode,
  };

  interface AblSpec {
    id: string;
    label: string;
    flags: AgentFlags;
    extraMisleading?: number;
    stressShift?: boolean;
  }

  const ablSpecs: AblSpec[] = [
    { id: 'full_esp_replay', label: '0. Full E-S-P + Replay (Ref)', flags: { ...baseFlags } },
    { id: 'no_episodic', label: '1. − Episodic Memory', flags: { ...baseFlags, useEpisodic: false } },
    { id: 'no_semantic', label: '2. − Semantic Abstraction', flags: { ...baseFlags, useSemantic: false } },
    { id: 'no_procedural', label: '3. − Procedural Memory', flags: { ...baseFlags, useProcedural: false, useComposition: false } },
    { id: 'no_content_retrieval', label: '4. − Content-Based Retrieval', flags: { ...baseFlags, useContentRetrieval: false } },
    { id: 'no_selective_replay', label: '5. − Selective Replay', flags: { ...baseFlags, useSelectiveReplay: false } },
    { id: 'no_skill_composition', label: '6. − Skill Composition', flags: { ...baseFlags, useComposition: false } },
    { id: 'misleading_memories', label: '7. + Misleading Memories (+30%)', flags: { ...baseFlags }, extraMisleading: 0.30 },
    { id: 'rule_shift_stress', label: '8. + All-Domain Rule Shift', flags: { ...baseFlags }, stressShift: true },
  ];

  const evalsByAbl: Record<string, SingleSeedEval[]> = Object.fromEntries(
    ablSpecs.map((a) => [a.id, []])
  );
  const orders: number[][] = [];

  for (let i = 0; i < seeds.length; i++) {
    const order = [...WILLIAMS_4[i % 4]];
    orders.push(order);
    const cleanSuite = generateE1R4Suite(seeds[i], domainShift, family, stepsPerDomain, 0, false);
    const poisonSuite = generateE1R4Suite(seeds[i], domainShift, family, stepsPerDomain, 0.30, false);
    const shiftSuite = generateE1R4Suite(seeds[i], domainShift, family, stepsPerDomain, 0, true);

    for (const sp of ablSpecs) {
      const suite = sp.extraMisleading ? poisonSuite : sp.stressShift ? shiftSuite : cleanSuite;
      evalsByAbl[sp.id].push(evaluateAgentOnSuite(suite, order, sp.flags));
    }
  }

  // 8 planned paired contrasts vs Full Reference -> Bonferroni α = 0.05 / 8 = 0.0063
  const alpha = bonferroniAlpha(0.05, 8);
  const refVals = evalsByAbl.full_esp_replay.map((e) => e.composite);

  const conditions: ConditionResult[] = ablSpecs.map((sp, idx) =>
    buildConditionResult(
      sp.id,
      sp.label,
      evalsByAbl[sp.id],
      refVals,
      idx === 0,
      seeds,
      orders,
      alpha,
      eqMargin
    )
  );

  const pairwiseContrasts: PairwiseContrast[] = ablSpecs.slice(1).map((sp, idx) =>
    makePairedContrast(
      `A${idx + 1} vs Ref`,
      sp.label,
      '0. Full Ref',
      evalsByAbl[sp.id].map((e) => e.composite),
      refVals,
      alpha,
      eqMargin
    )
  );

  const significantDrops = pairwiseContrasts.filter(
    (c) => c.diffMean < -eqMargin && c.significantAfterBonferroni
  ).length;

  const conclusion =
    `E1-R4-ABL (${family}, optimizer=${optimizerMode}, n=${seeds.length}, Williams 4×4): ` +
    `Full reference=${conditions[0].metrics.composite.mean}%. ` +
    `${significantDrops}/8 ablations caused a statistically significant drop exceeding −${eqMargin} pp (Bonferroni α=${alpha}). ` +
    `Largest drop: ${[...pairwiseContrasts].sort((a, b) => a.diffMean - b.diffMean)[0].labelA} (${[...pairwiseContrasts].sort((a, b) => a.diffMean - b.diffMean)[0].diffMean} pp).`;

  const sig = computeIntegrityHash(
    JSON.stringify({ code: 'E1-R4-ABL', seeds, stepsPerDomain, family, optimizerMode, domainShift, eqMargin })
  ).slice(0, 6);

  const runWithoutHash: Omit<ExperimentRun, 'integrityHash'> = {
    runId: `E1-R4-ABL-V${version}-${sig}`,
    experimentId: 'E1-R4-ABL',
    version,
    executedAt: new Date().toISOString(),
    seeds: [...seeds],
    trialsPerSeed: stepsPerDomain,
    computeBudget: Math.round(mean(conditions.map((c) => c.actualComputeOps ?? 0)) * seeds.length),
    budgetMode: 'joint_matched',
    routingMode: 'blind_no_task_id',
    counterbalanced: true,
    orderDesignLabel: 'Williams 4×4 (0132, 1203, 2310, 3021)',
    optimizerMode,
    matchingNotes: `All 8 required ablations paired against Full E-S-P + Selective Replay on identical Williams-ordered seeds (${family}, ${optimizerMode}).`,
    bonferroniAlpha: alpha,
    powerEstimate: roundTo(
      estimatePairedPower(
        Math.max(...pairwiseContrasts.map((c) => Math.abs(c.cohensD))),
        seeds.length,
        alpha
      ),
      3
    ),
    minSeedsFor80Power: minSeedsPairedFor80Power(
      Math.max(0.1, Math.max(...pairwiseContrasts.map((c) => Math.abs(c.cohensD)))),
      alpha
    ),
    pairwiseContrasts,
    primaryMetricKey: 'composite',
    primaryMetricLabel: 'Composite Cognitive Capability (%)',
    conditions,
    hypothesisSupported: significantDrops >= 4,
    falsificationTriggered: significantDrops < 2,
    conclusion,
    durationMs: Math.max(1, Date.now() - start),
    isSimulatedSandbox: true,
  };

  return {
    ...runWithoutHash,
    integrityHash: computeRunIntegrityHash(runWithoutHash),
  };
}
