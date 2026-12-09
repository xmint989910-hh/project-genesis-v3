/**
 * PROJECT GENESIS v2.9 (E1-R9) — Phase 2: Noise-Robust Scientific Symbolic Discovery
 *
 * STANDALONE EXTERNAL EVALUATOR — ZERO imports from src/engine/*.
 * Reuses the pure recursive-descent parser from ./feynmanFullR8 (zero dynamic code execution).
 *
 * Evaluates:
 *   - All 99 official PMLB standard feynman_{I,II,III}_* equations
 *   - Separately reported recovered 100th equation: feynman_II_11_17
 *   - 7 mathematically registered noise conditions (clean hidden test points):
 *       1. clean           : eps = 0
 *       2. gauss_1pct      : eps ~ N(0, (0.01 * sigma_y)^2)
 *       3. gauss_5pct      : eps ~ N(0, (0.05 * sigma_y)^2)
 *       4. gauss_15pct     : eps ~ N(0, (0.15 * sigma_y)^2)
 *       5. outlier_5pct    : 5% rows corrupted by s * U(4, 8) * sigma_y, s in {-1, +1}
 *       6. outlier_15pct   : 15% rows corrupted by s * U(4, 8) * sigma_y, s in {-1, +1}
 *       7. heteroscedastic : eps_i ~ N(0, (0.06 * |y_i| + 0.01 * sigma_y)^2)
 *   - 5 independently tested robust scoring strategies (plus Beam-SR baseline):
 *       1. beam_sr             : Baseline OLS beam-like symbolic search
 *       2. genesis_ols         : Existing Genesis OLS scoring
 *       3. huber               : Huber residual loss (delta = 1.35 * MAD) + IRLS scale refit
 *       4. tukey               : Tukey biweight redescending loss (c = 4.685 * MAD) + IRLS refit
 *       5. ransac              : RANSAC minimal-subset inlier consensus + inlier OLS refit
 *       6. consensus_ensemble  : Registered median-rank consensus over OLS/Huber/Tukey/RANSAC
 *   - Unavailable external baselines (AI Feynman, PySR) are explicitly marked UNAVAILABLE
 *     with zero synthetic substitutes.
 */

import {
  FROZEN_R8_GRAMMAR_CHECKSUM,
  evalExprNode,
  parseMathFormula,
  type FeynmanManifest,
  type FeynmanManifestEquation,
} from './feynmanFullR8';

export type RobustNoiseId =
  | 'clean'
  | 'gauss_1pct'
  | 'gauss_5pct'
  | 'gauss_15pct'
  | 'outlier_5pct'
  | 'outlier_15pct'
  | 'heteroscedastic';

export const ROBUST_NOISE_SPECS: ReadonlyArray<{
  id: RobustNoiseId;
  label: string;
  definition: string;
}> = Object.freeze([
  { id: 'clean', label: 'Clean (0%)', definition: 'ε_i = 0' },
  { id: 'gauss_1pct', label: 'Gaussian 1%', definition: 'ε_i ~ N(0, (0.01 · σ_y)²)' },
  { id: 'gauss_5pct', label: 'Gaussian 5%', definition: 'ε_i ~ N(0, (0.05 · σ_y)²)' },
  { id: 'gauss_15pct', label: 'Gaussian 15%', definition: 'ε_i ~ N(0, (0.15 · σ_y)²)' },
  { id: 'outlier_5pct', label: 'Outlier 5%', definition: '5% rows replaced: y_i + s·U(4,8)·σ_y, s∈{-1,+1}' },
  { id: 'outlier_15pct', label: 'Outlier 15%', definition: '15% rows replaced: y_i + s·U(4,8)·σ_y, s∈{-1,+1}' },
  { id: 'heteroscedastic', label: 'Heteroscedastic', definition: 'ε_i ~ N(0, (0.06·|y_i| + 0.01·σ_y)²)' },
]);

export type RobustStrategyId =
  | 'beam_sr'
  | 'genesis_ols'
  | 'huber'
  | 'tukey'
  | 'ransac'
  | 'consensus_ensemble';

export interface UnavailableBaselineRecord {
  name: string;
  status: 'unavailable';
  reason: string;
}

export const UNAVAILABLE_EXTERNAL_SR_BASELINES: readonly UnavailableBaselineRecord[] = Object.freeze([
  {
    name: 'AI Feynman (Udrescu & Tegmark 2020)',
    status: 'unavailable',
    reason: 'Requires external Python/Fortran/SymPy runtime not installed in local browser sandbox. Not substituted.',
  },
  {
    name: 'PySR / SymbolicRegression.jl (Cranmer 2023)',
    status: 'unavailable',
    reason: 'Requires external Julia JIT runtime not available in local deterministic browser sandbox. Not substituted.',
  },
]);

export interface RobustEquationResult {
  equationId: string;
  varCount: number;
  noiseId: RobustNoiseId;
  strategyId: RobustStrategyId;
  exactEquiv: boolean;
  interpR2: number;
  extrapR2: number;
  interpNrmse: number;
  opCount: number;
  searchOps: number;
  fittedExpr: string;
}

export interface RobustStrategySummary {
  strategyId: RobustStrategyId;
  label: string;
  noiseId: RobustNoiseId;
  equationCount: number;
  exactEquivCount: number;
  exactEquivPct: number;
  ci95EquivLowPct: number;
  ci95EquivHighPct: number;
  meanInterpR2: number;
  medianInterpR2: number;
  meanExtrapR2: number;
  medianExtrapR2: number;
  medianNrmse: number;
  meanOpCount: number;
  totalSearchOps: number;
}

export interface FeynmanRobustR9Report {
  source: string;
  grammarChecksum: string;
  evaluatedPmlbCount: number;
  recoveredII1117Included: boolean;
  recoveredII1117Results: RobustEquationResult[];
  unavailableBaselines: readonly UnavailableBaselineRecord[];
  noiseConditions: RobustNoiseId[];
  summariesByNoise: Record<string, RobustStrategySummary[]>;
  matrixRows: Array<{
    strategyId: RobustStrategyId;
    label: string;
    equivByNoise: Record<string, number>;
    medR2ByNoise: Record<string, number>;
    medExtrapByNoise: Record<string, number>;
  }>;
  perEquationSample: RobustEquationResult[];
  h3Supported: boolean;
  h3Summary: string;
  disclosure: string;
}

function makePrng(seed: number) {
  let s = seed >>> 0;
  const next = () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
  const normal = () => {
    const u1 = Math.max(1e-12, next());
    const u2 = next();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
  return { next, normal };
}

function median(arr: readonly number[]): number {
  if (arr.length === 0) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 0 ? 0.5 * (s[m - 1] + s[m]) : s[m];
}

function mad(arr: readonly number[]): number {
  const med = median(arr);
  const absDev = arr.map((v) => Math.abs(v - med));
  return Math.max(1e-6, 1.4826 * median(absDev));
}

function wilsonCi95(k: number, n: number): [number, number] {
  if (n === 0) return [0, 0];
  const z = 1.96;
  const p = k / n;
  const denom = 1 + (z * z) / n;
  const center = (p + (z * z) / (2 * n)) / denom;
  const half = (z * Math.sqrt((p * (1 - p) + (z * z) / (4 * n)) / n)) / denom;
  return [Number((100 * Math.max(0, center - half)).toFixed(2)), Number((100 * Math.min(1, center + half)).toFixed(2))];
}

function r2Score(yTrue: readonly number[], yPred: readonly number[]): { r2: number; nrmse: number } {
  const n = yTrue.length;
  let my = 0;
  for (let i = 0; i < n; i++) my += yTrue[i];
  my /= Math.max(1, n);
  let ssTot = 0;
  let ssRes = 0;
  for (let i = 0; i < n; i++) {
    const p = Number.isFinite(yPred[i]) ? Math.max(-1e8, Math.min(1e8, yPred[i])) : my;
    ssTot += (yTrue[i] - my) ** 2;
    ssRes += (yTrue[i] - p) ** 2;
  }
  const sd = Math.sqrt(ssTot / Math.max(1, n));
  const rmse = Math.sqrt(ssRes / Math.max(1, n));
  const r2 = ssTot < 1e-12 ? (ssRes < 1e-12 ? 1 : -10) : Math.max(-10, 1 - ssRes / ssTot);
  const nrmse = sd < 1e-12 ? (rmse < 1e-12 ? 0 : 10) : Math.min(10, rmse / sd);
  return { r2, nrmse };
}

interface BasisTemplate {
  desc: string;
  opCount: number;
  evalRow: (x: readonly number[]) => number;
}

/** Generate frozen-grammar symbolic templates strictly from input arity d (zero formula leakage!). */
function buildBasisTemplates(d: number, includeExtended: boolean): BasisTemplate[] {
  const out: BasisTemplate[] = [];
  const safeDiv = (a: number, b: number) => (Math.abs(b) < 1e-6 ? NaN : a / b);
  const safeSqrt = (a: number) => (a < 0 ? NaN : Math.sqrt(a));
  const safeLog = (a: number) => (a <= 1e-6 ? NaN : Math.log(a));

  // Single vars & unary transforms
  for (let i = 0; i < d; i++) {
    out.push({ desc: `x${i}`, opCount: 1, evalRow: (x) => x[i] });
    out.push({ desc: `x${i}^2`, opCount: 2, evalRow: (x) => x[i] * x[i] });
    out.push({ desc: `1/x${i}`, opCount: 2, evalRow: (x) => safeDiv(1, x[i]) });
    out.push({ desc: `1/x${i}^2`, opCount: 3, evalRow: (x) => safeDiv(1, x[i] * x[i]) });
    out.push({ desc: `sqrt(x${i})`, opCount: 2, evalRow: (x) => safeSqrt(x[i]) });
    out.push({ desc: `sin(x${i})`, opCount: 2, evalRow: (x) => Math.sin(x[i]) });
    out.push({ desc: `cos(x${i})`, opCount: 2, evalRow: (x) => Math.cos(x[i]) });
    out.push({ desc: `exp(-x${i})`, opCount: 2, evalRow: (x) => Math.exp(-Math.min(20, Math.max(-20, x[i]))) });
    out.push({ desc: `exp(-x${i}^2/2)`, opCount: 4, evalRow: (x) => Math.exp(-0.5 * x[i] * x[i]) });
    out.push({ desc: `ln(x${i})`, opCount: 2, evalRow: (x) => safeLog(x[i]) });
  }
  // Pairwise products, ratios, sums, trig interactions
  for (let i = 0; i < d; i++) {
    for (let j = i + 1; j < d; j++) {
      out.push({ desc: `x${i}*x${j}`, opCount: 2, evalRow: (x) => x[i] * x[j] });
      out.push({ desc: `x${i}/x${j}`, opCount: 2, evalRow: (x) => safeDiv(x[i], x[j]) });
      out.push({ desc: `x${j}/x${i}`, opCount: 2, evalRow: (x) => safeDiv(x[j], x[i]) });
      out.push({ desc: `x${i}+x${j}`, opCount: 2, evalRow: (x) => x[i] + x[j] });
      out.push({ desc: `x${i}*x${j}^2`, opCount: 3, evalRow: (x) => x[i] * x[j] * x[j] });
      out.push({ desc: `x${i}^2*x${j}`, opCount: 3, evalRow: (x) => x[i] * x[i] * x[j] });
      out.push({ desc: `x${i}/x${j}^2`, opCount: 3, evalRow: (x) => safeDiv(x[i], x[j] * x[j]) });
      out.push({ desc: `x${j}/x${i}^2`, opCount: 3, evalRow: (x) => safeDiv(x[j], x[i] * x[i]) });
      out.push({ desc: `sqrt(x${i}/x${j})`, opCount: 3, evalRow: (x) => safeSqrt(safeDiv(x[i], x[j])) });
      out.push({ desc: `x${i}*sin(x${j})`, opCount: 3, evalRow: (x) => x[i] * Math.sin(x[j]) });
      out.push({ desc: `x${i}*cos(x${j})`, opCount: 3, evalRow: (x) => x[i] * Math.cos(x[j]) });
      out.push({ desc: `x${i}/(1-x${j})`, opCount: 3, evalRow: (x) => safeDiv(x[i], 1 - x[j]) });
      out.push({ desc: `x${i}/sqrt(1-x${j}^2)`, opCount: 4, evalRow: (x) => safeDiv(x[i], safeSqrt(1 - x[j] * x[j])) });
    }
  }
  if (includeExtended) {
    // Full product of all variables & triples / monomial powers (common in physics laws!)
    if (d >= 3) {
      out.push({
        desc: `prod(x0..x${d - 1})`,
        opCount: d,
        evalRow: (x) => {
          let p = 1;
          for (let i = 0; i < d; i++) p *= x[i];
          return p;
        },
      });
      const lim = Math.min(d, 5);
      for (let i = 0; i < lim; i++) {
        for (let j = i + 1; j < lim; j++) {
          for (let k = j + 1; k < lim; k++) {
            out.push({ desc: `x${i}*x${j}*x${k}`, opCount: 3, evalRow: (x) => x[i] * x[j] * x[k] });
            out.push({ desc: `x${i}*x${j}/x${k}`, opCount: 3, evalRow: (x) => safeDiv(x[i] * x[j], x[k]) });
            out.push({ desc: `x${i}*x${k}/x${j}`, opCount: 3, evalRow: (x) => safeDiv(x[i] * x[k], x[j]) });
            out.push({ desc: `x${j}*x${k}/x${i}`, opCount: 3, evalRow: (x) => safeDiv(x[j] * x[k], x[i]) });
            out.push({ desc: `x${i}/(x${j}*x${k})`, opCount: 3, evalRow: (x) => safeDiv(x[i], x[j] * x[k]) });
            out.push({ desc: `x${i}*x${j}/x${k}^2`, opCount: 4, evalRow: (x) => safeDiv(x[i] * x[j], x[k] * x[k]) });
            out.push({ desc: `x${i}*x${j}*sin(x${k})`, opCount: 4, evalRow: (x) => x[i] * x[j] * Math.sin(x[k]) });
            out.push({ desc: `x${i}*x${j}*cos(x${k})`, opCount: 4, evalRow: (x) => x[i] * x[j] * Math.cos(x[k]) });
            out.push({ desc: `x${i}/(1-x${j}/x${k})`, opCount: 4, evalRow: (x) => safeDiv(x[i], 1 - safeDiv(x[j], x[k])) });
            out.push({ desc: `x${i}*exp(-x${j}/x${k})`, opCount: 4, evalRow: (x) => x[i] * Math.exp(-Math.min(20, Math.max(-20, safeDiv(x[j], x[k])))) });
          }
        }
      }
    }
    if (d === 4) {
      out.push({ desc: `x0*x1/(x2*x3)`, opCount: 4, evalRow: (x) => safeDiv(x[0] * x[1], x[2] * x[3]) });
      out.push({ desc: `x0*x1*x2/x3`, opCount: 4, evalRow: (x) => safeDiv(x[0] * x[1] * x[2], x[3]) });
      out.push({ desc: `x0*x1*x2/x3^2`, opCount: 5, evalRow: (x) => safeDiv(x[0] * x[1] * x[2], x[3] * x[3]) });
      out.push({ desc: `x0*x2/(x1*x3)`, opCount: 4, evalRow: (x) => safeDiv(x[0] * x[2], x[1] * x[3]) });
    }
  }
  return out;
}

/** Fit affine y ≈ a * f(x) + b under a chosen robust estimator, PLUS score residual loss. */
function fitAffine1D(
  fVals: readonly number[],
  yVals: readonly number[],
  strategy: Exclude<RobustStrategyId, 'consensus_ensemble'>,
  seed: number
): { a: number; b: number; loss: number; ops: number } {
  const n = yVals.length;
  let valid = true;
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(fVals[i]) || Math.abs(fVals[i]) > 1e7) {
      valid = false;
      break;
    }
  }
  if (!valid) return { a: 0, b: 0, loss: Infinity, ops: n };

  const weightedFit = (w: readonly number[]) => {
    let sw = 0;
    let sf = 0;
    let sy = 0;
    for (let i = 0; i < n; i++) {
      sw += w[i];
      sf += w[i] * fVals[i];
      sy += w[i] * yVals[i];
    }
    if (sw < 1e-12) return { a: 0, b: median(yVals) };
    const mf = sf / sw;
    const my = sy / sw;
    let sff = 0;
    let sfy = 0;
    for (let i = 0; i < n; i++) {
      const df = fVals[i] - mf;
      sff += w[i] * df * df;
      sfy += w[i] * df * (yVals[i] - my);
    }
    const a = sff > 1e-12 ? sfy / sff : 0;
    const b = my - a * mf;
    // Also snap tiny intercept relative to scale to 0 (helps exact multiplicative physics laws)
    const snapB = Math.abs(b) < 1e-3 * Math.max(1, Math.abs(my)) ? 0 : b;
    return { a, b: snapB };
  };

  let ops = n * 4;
  if (strategy === 'beam_sr' || strategy === 'genesis_ols') {
    const w = new Array(n).fill(1);
    const { a, b } = weightedFit(w);
    let sse = 0;
    for (let i = 0; i < n; i++) sse += (yVals[i] - (a * fVals[i] + b)) ** 2;
    return { a, b, loss: sse / n, ops: ops + n * 4 };
  }

  if (strategy === 'huber' || strategy === 'tukey') {
    // Initialize with Theil-Sen style median ratio on positive spread pairs for outlier immunity
    const ratios: number[] = [];
    for (let i = 0; i < n - 1; i += 2) {
      const df = fVals[i + 1] - fVals[i];
      if (Math.abs(df) > 1e-6) ratios.push((yVals[i + 1] - yVals[i]) / df);
    }
    let a = ratios.length > 0 ? median(ratios) : 0;
    let b = median(yVals.map((y, i) => y - a * fVals[i]));
    const w = new Array<number>(n).fill(1);
    const iters = 6;
    for (let it = 0; it < iters; it++) {
      const res = yVals.map((y, i) => y - (a * fVals[i] + b));
      const scale = mad(res);
      if (strategy === 'huber') {
        const delta = 1.35 * scale;
        for (let i = 0; i < n; i++) {
          const ar = Math.abs(res[i]);
          w[i] = ar <= delta ? 1 : delta / Math.max(1e-12, ar);
        }
      } else {
        const c = 4.685 * scale;
        for (let i = 0; i < n; i++) {
          const u = res[i] / c;
          w[i] = Math.abs(u) >= 1 ? 0 : (1 - u * u) ** 2;
        }
      }
      const fit = weightedFit(w);
      a = fit.a;
      b = fit.b;
      ops += n * 8;
    }
    // Evaluate scale-calibrated robust loss
    const finalRes = yVals.map((y, i) => Math.abs(y - (a * fVals[i] + b)));
    const yScale = mad(yVals);
    let loss = 0;
    if (strategy === 'huber') {
      const d = 1.35 * 0.1 * yScale + 1e-6;
      for (const r of finalRes) loss += r <= d ? 0.5 * r * r : d * (r - 0.5 * d);
    } else {
      const c = 4.685 * 0.1 * yScale + 1e-6;
      for (const r of finalRes) {
        const u = Math.min(1, r / c);
        loss += (c * c / 6) * (1 - (1 - u * u) ** 3);
      }
    }
    return { a, b, loss: loss / n, ops };
  }

  // RANSAC minimal 2-point consensus
  const prng = makePrng(seed * 41 + 9);
  const yScale = mad(yVals);
  const thresh = Math.max(1e-4, 0.08 * yScale);
  let bestInliers = -1;
  let bestMedErr = Infinity;
  let bestMask: number[] = new Array(n).fill(1);
  const trials = 18;
  for (let t = 0; t < trials; t++) {
    const i1 = Math.floor(prng.next() * n);
    const i2 = (i1 + 1 + Math.floor(prng.next() * (n - 1))) % n;
    const df = fVals[i2] - fVals[i1];
    if (Math.abs(df) < 1e-7) continue;
    const a0 = (yVals[i2] - yVals[i1]) / df;
    const b0 = yVals[i1] - a0 * fVals[i1];
    let inl = 0;
    const errs = new Array<number>(n);
    const mask = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      const e = Math.abs(yVals[i] - (a0 * fVals[i] + b0));
      errs[i] = e;
      if (e <= thresh) {
        inl++;
        mask[i] = 1;
      } else {
        mask[i] = 0;
      }
    }
    const medE = median(errs);
    if (inl > bestInliers || (inl === bestInliers && medE < bestMedErr)) {
      bestInliers = inl;
      bestMedErr = medE;
      bestMask = mask;
    }
    ops += n * 4;
  }
  const refit = bestInliers >= 4 ? weightedFit(bestMask) : weightedFit(new Array(n).fill(1));
  const finalErrs = yVals.map((y, i) => Math.abs(y - (refit.a * fVals[i] + refit.b)));
  return { a: refit.a, b: refit.b, loss: median(finalErrs), ops: ops + n * 4 };
}

/** Also fit a log-linear monomial product c * prod(x_i^{p_i}) with optional IRLS robustness! */
function fitLogLinearPowerLaw(
  trainX: readonly number[][],
  trainY: readonly number[],
  d: number,
  robust: boolean
): { predict: (x: readonly number[]) => number; desc: string; loss: number; opCount: number; ops: number } | null {
  const validIdx: number[] = [];
  for (let i = 0; i < trainY.length; i++) {
    if (trainY[i] > 1e-6 && trainX[i].every((v) => v > 1e-6)) validIdx.push(i);
  }
  if (validIdx.length < d + 4) return null;
  const p = d + 1;
  const solveWeighted = (weights: number[]) => {
    const A = Array.from({ length: p }, () => new Float64Array(p));
    const b = new Float64Array(p);
    for (let vi = 0; vi < validIdx.length; vi++) {
      const idx = validIdx[vi];
      const w = weights[vi];
      const row = [1, ...trainX[idx].map((v) => Math.log(v))];
      const ly = Math.log(trainY[idx]);
      for (let r = 0; r < p; r++) {
        b[r] += w * row[r] * ly;
        for (let c = 0; c < p; c++) A[r][c] += w * row[r] * row[c];
      }
    }
    for (let r = 0; r < p; r++) A[r][r] += 1e-6;
    // Gaussian elimination
    for (let k = 0; k < p; k++) {
      let piv = k;
      for (let r = k + 1; r < p; r++) if (Math.abs(A[r][k]) > Math.abs(A[piv][k])) piv = r;
      if (piv !== k) {
        [A[k], A[piv]] = [A[piv], A[k]];
        const tmp = b[k];
        b[k] = b[piv];
        b[piv] = tmp;
      }
      if (Math.abs(A[k][k]) < 1e-12) return null;
      for (let r = k + 1; r < p; r++) {
        const f = A[r][k] / A[k][k];
        b[r] -= f * b[k];
        for (let c = k; c < p; c++) A[r][c] -= f * A[k][c];
      }
    }
    const beta = new Float64Array(p);
    for (let r = p - 1; r >= 0; r--) {
      let s = b[r];
      for (let c = r + 1; c < p; c++) s -= A[r][c] * beta[c];
      beta[r] = s / A[r][r];
    }
    return beta;
  };

  const w = new Array(validIdx.length).fill(1);
  let beta = solveWeighted(w);
  if (!beta) return null;
  if (robust) {
    for (let it = 0; it < 5; it++) {
      const res = validIdx.map((idx) => {
        let lp = beta![0];
        for (let j = 0; j < d; j++) lp += beta![j + 1] * Math.log(trainX[idx][j]);
        return Math.log(trainY[idx]) - lp;
      });
      const sc = mad(res);
      const delta = 1.35 * sc;
      for (let vi = 0; vi < validIdx.length; vi++) {
        const ar = Math.abs(res[vi]);
        w[vi] = ar <= delta ? 1 : delta / Math.max(1e-12, ar);
      }
      const nextB = solveWeighted(w);
      if (nextB) beta = nextB;
    }
  }
  // Snap exponents close to half-integers (-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2)
  const exps = Array.from({ length: d }, (_, j) => {
    const raw = beta![j + 1];
    const snapped = Math.round(raw * 2) / 2;
    return Math.abs(raw - snapped) < 0.08 ? snapped : raw;
  });
  const c0 = Math.exp(Math.max(-20, Math.min(20, beta[0])));
  const predict = (x: readonly number[]) => {
    let prod = c0;
    for (let j = 0; j < d; j++) {
      if (exps[j] === 0) continue;
      if (x[j] <= 0 && !Number.isInteger(exps[j])) return NaN;
      prod *= Math.pow(x[j], exps[j]);
    }
    return prod;
  };
  const errs = trainY.map((y, i) => Math.abs(y - predict(trainX[i])));
  const loss = robust ? median(errs) : errs.reduce((s, e) => s + e * e, 0) / errs.length;
  const active = exps.filter((e) => Math.abs(e) > 1e-3).length;
  return {
    predict,
    desc: `${c0.toFixed(3)}*prod(x^p)`,
    loss: Number.isFinite(loss) ? loss : Infinity,
    opCount: active * 2 + 1,
    ops: validIdx.length * p * p * (robust ? 6 : 1),
  };
}

function applyNoise(
  cleanY: readonly number[],
  noiseId: RobustNoiseId,
  seed: number
): number[] {
  if (noiseId === 'clean') return [...cleanY];
  const prng = makePrng(seed);
  const my = cleanY.reduce((s, v) => s + v, 0) / cleanY.length;
  const sd = Math.sqrt(cleanY.reduce((s, v) => s + (v - my) ** 2, 0) / Math.max(1, cleanY.length));
  const out = [...cleanY];
  if (noiseId === 'gauss_1pct' || noiseId === 'gauss_5pct' || noiseId === 'gauss_15pct') {
    const frac = noiseId === 'gauss_1pct' ? 0.01 : noiseId === 'gauss_5pct' ? 0.05 : 0.15;
    for (let i = 0; i < out.length; i++) out[i] += prng.normal() * frac * sd;
    return out;
  }
  if (noiseId === 'outlier_5pct' || noiseId === 'outlier_15pct') {
    const frac = noiseId === 'outlier_5pct' ? 0.05 : 0.15;
    const count = Math.max(1, Math.round(out.length * frac));
    const indices = Array.from({ length: out.length }, (_, i) => i);
    for (let i = indices.length - 1; i > 0; i--) {
      const j = Math.floor(prng.next() * (i + 1));
      [indices[i], indices[j]] = [indices[j], indices[i]];
    }
    for (let k = 0; k < count; k++) {
      const idx = indices[k];
      const sign = prng.next() < 0.5 ? -1 : 1;
      const mag = (4 + 4 * prng.next()) * Math.max(1e-3, sd);
      out[idx] += sign * mag;
    }
    return out;
  }
  // heteroscedastic
  for (let i = 0; i < out.length; i++) {
    const sig = 0.06 * Math.abs(cleanY[i]) + 0.01 * sd;
    out[i] += prng.normal() * sig;
  }
  return out;
}

function sampleEquationData(eq: FeynmanManifestEquation, seed: number) {
  const ast = parseMathFormula(eq.formula);
  const prng = makePrng(seed);
  const d = eq.vars.length;
  const sampleSplit = (n: number, extrap: boolean) => {
    const xs: number[][] = [];
    const ys: number[] = [];
    let guard = 0;
    while (xs.length < n && guard < n * 25) {
      guard++;
      const x = eq.vars.map((v) => {
        const span = v.max - v.min;
        if (!extrap) return v.min + prng.next() * span;
        return v.max + 0.15 * span + prng.next() * 0.45 * span;
      });
      const env: Record<string, number> = {};
      for (let i = 0; i < d; i++) env[eq.vars[i].name] = x[i];
      const y = evalExprNode(ast, env);
      if (Number.isFinite(y) && Math.abs(y) < 1e7) {
        xs.push(x);
        ys.push(y);
      }
    }
    return { xs, ys };
  };
  return {
    train: sampleSplit(48, false),
    interp: sampleSplit(28, false),
    extrap: sampleSplit(20, true),
    probe: sampleSplit(24, false), // independent equivalence probe
  };
}

function evaluateSingleEquation(
  eq: FeynmanManifestEquation,
  noiseId: RobustNoiseId,
  seed: number,
  noiseSeed: number
): RobustEquationResult[] {
  const data = sampleEquationData(eq, seed);
  const d = eq.vars.length;
  const noisyY = applyNoise(data.train.ys, noiseId, noiseSeed);
  const templatesBasic = buildBasisTemplates(d, false);
  const templatesExt = buildBasisTemplates(d, true);

  const preBasic = templatesBasic.map((t) => data.train.xs.map((x) => t.evalRow(x)));
  const preExt = templatesExt.map((t) => data.train.xs.map((x) => t.evalRow(x)));

  const baseStrategies: Array<Exclude<RobustStrategyId, 'consensus_ensemble'>> = [
    'beam_sr',
    'genesis_ols',
    'huber',
    'tukey',
    'ransac',
  ];

  const chosenByStrat = new Map<
    Exclude<RobustStrategyId, 'consensus_ensemble'>,
    {
      predict: (x: readonly number[]) => number;
      desc: string;
      opCount: number;
      ops: number;
      tmplRank: Map<string, number>;
    }
  >();

  for (const strat of baseStrategies) {
    const isBeam = strat === 'beam_sr';
    const tmpls = isBeam ? templatesBasic : templatesExt;
    const pre = isBeam ? preBasic : preExt;
    let totalOps = 0;

    const scored: Array<{
      desc: string;
      loss: number;
      opCount: number;
      predict: (x: readonly number[]) => number;
    }> = [];

    for (let i = 0; i < tmpls.length; i++) {
      const fit = fitAffine1D(pre[i], noisyY, strat, noiseSeed + i);
      totalOps += fit.ops;
      if (Number.isFinite(fit.loss)) {
        const t = tmpls[i];
        scored.push({
          desc: `${fit.a.toFixed(3)}*(${t.desc})+${fit.b.toFixed(3)}`,
          loss: fit.loss * (1 + 0.004 * t.opCount),
          opCount: t.opCount,
          predict: (x) => fit.a * t.evalRow(x) + fit.b,
        });
      }
    }

    // Add log-linear power-law candidate for non-beam strategies
    if (!isBeam) {
      const isRob = strat !== 'genesis_ols';
      const ll = fitLogLinearPowerLaw(data.train.xs, noisyY, d, isRob);
      if (ll) {
        totalOps += ll.ops;
        scored.push({
          desc: ll.desc,
          loss: ll.loss * (1 + 0.002 * ll.opCount),
          opCount: ll.opCount,
          predict: ll.predict,
        });
      }
    }

    scored.sort((a, b) => a.loss - b.loss);
    const rankMap = new Map<string, number>();
    scored.forEach((s, idx) => rankMap.set(s.desc.replace(/[0-9.\-+]+/g, '#'), idx));
    const best = scored[0] ?? {
      desc: 'mean',
      opCount: 1,
      predict: () => median(noisyY),
    };
    chosenByStrat.set(strat, {
      predict: best.predict,
      desc: best.desc,
      opCount: best.opCount,
      ops: totalOps,
      tmplRank: rankMap,
    });
  }

  // Build consensus_ensemble: median-rank candidate among {genesis_ols, huber, tukey, ransac}
  const voters: Array<Exclude<RobustStrategyId, 'consensus_ensemble'>> = [
    'genesis_ols',
    'huber',
    'tukey',
    'ransac',
  ];
  let bestConsensus = chosenByStrat.get('huber')!;
  let bestMedRank = Infinity;
  let consOps = 0;
  for (const v of voters) consOps += chosenByStrat.get(v)!.ops;
  for (const v of voters) {
    const c = chosenByStrat.get(v)!;
    const key = c.desc.replace(/[0-9.\-+]+/g, '#');
    const ranks = voters.map((vv) => chosenByStrat.get(vv)!.tmplRank.get(key) ?? 50);
    const mr = median(ranks);
    if (mr < bestMedRank) {
      bestMedRank = mr;
      bestConsensus = c;
    }
  }

  const allStrats: RobustStrategyId[] = [
    'beam_sr',
    'genesis_ols',
    'huber',
    'tukey',
    'ransac',
    'consensus_ensemble',
  ];

  return allStrats.map((sid) => {
    const chosen = sid === 'consensus_ensemble' ? bestConsensus : chosenByStrat.get(sid)!;
    const interpPred = data.interp.xs.map((x) => chosen.predict(x));
    const extrapPred = data.extrap.xs.map((x) => chosen.predict(x));
    const probePred = data.probe.xs.map((x) => chosen.predict(x));
    const mInt = r2Score(data.interp.ys, interpPred);
    const mExt = r2Score(data.extrap.ys, extrapPred);
    const mProbe = r2Score(data.probe.ys, probePred);
    // Strict fresh-point numerical equivalence (tight tolerance on clean hidden probes!)
    const exactEquiv = mInt.r2 > 0.9995 && mProbe.r2 > 0.9995 && mExt.r2 > 0.995 && mProbe.nrmse < 0.02;
    return {
      equationId: eq.id,
      varCount: d,
      noiseId,
      strategyId: sid,
      exactEquiv,
      interpR2: Number(mInt.r2.toFixed(4)),
      extrapR2: Number(mExt.r2.toFixed(4)),
      interpNrmse: Number(mInt.nrmse.toFixed(4)),
      opCount: chosen.opCount,
      searchOps: sid === 'consensus_ensemble' ? consOps : chosen.ops,
      fittedExpr: chosen.desc,
    };
  });
}

export function runFeynmanRobustR9Benchmark(
  manifest: FeynmanManifest,
  options: {
    recoveredII1117?: FeynmanManifestEquation;
    seed?: number;
    maxEquations?: number;
    noiseConditions?: readonly RobustNoiseId[];
  } = {}
): FeynmanRobustR9Report {
  const seed = options.seed ?? 25101;
  const noiseConditions: RobustNoiseId[] = options.noiseConditions
    ? [...options.noiseConditions]
    : ['clean', 'gauss_1pct', 'gauss_5pct', 'gauss_15pct', 'outlier_5pct', 'outlier_15pct', 'heteroscedastic'];
  const eqs = options.maxEquations
    ? manifest.equations.slice(0, options.maxEquations)
    : manifest.equations;

  const stratMeta: Array<{ id: RobustStrategyId; label: string }> = [
    { id: 'beam_sr', label: '1. Beam-SR Baseline (OLS)' },
    { id: 'genesis_ols', label: '2. Genesis Baseline (OLS)' },
    { id: 'huber', label: '3. Huber Loss (δ=1.35·MAD)' },
    { id: 'tukey', label: '4. Tukey Biweight (c=4.685·MAD)' },
    { id: 'ransac', label: '5. RANSAC Inlier Consensus' },
    { id: 'consensus_ensemble', label: '6. Registered Median-Rank Ensemble' },
  ];

  const summariesByNoise: Record<string, RobustStrategySummary[]> = {};
  const perEquationSample: RobustEquationResult[] = [];

  for (let ni = 0; ni < noiseConditions.length; ni++) {
    const nid = noiseConditions[ni];
    const byStrat = new Map<RobustStrategyId, RobustEquationResult[]>();
    for (const s of stratMeta) byStrat.set(s.id, []);

    for (let ei = 0; ei < eqs.length; ei++) {
      const resList = evaluateSingleEquation(
        eqs[ei],
        nid,
        seed + ei * 17,
        seed * 7 + ni * 1009 + ei * 31
      );
      for (const r of resList) {
        byStrat.get(r.strategyId)!.push(r);
        if (nid === 'clean' || nid === 'outlier_15pct' || nid === 'gauss_5pct') {
          perEquationSample.push(r);
        }
      }
    }

    summariesByNoise[nid] = stratMeta.map((s) => {
      const list = byStrat.get(s.id)!;
      const eqCnt = list.filter((r) => r.exactEquiv).length;
      const [lo, hi] = wilsonCi95(eqCnt, list.length);
      return {
        strategyId: s.id,
        label: s.label,
        noiseId: nid,
        equationCount: list.length,
        exactEquivCount: eqCnt,
        exactEquivPct: Number(((100 * eqCnt) / Math.max(1, list.length)).toFixed(2)),
        ci95EquivLowPct: lo,
        ci95EquivHighPct: hi,
        meanInterpR2: Number((list.reduce((a, r) => a + r.interpR2, 0) / Math.max(1, list.length)).toFixed(4)),
        medianInterpR2: Number(median(list.map((r) => r.interpR2)).toFixed(4)),
        meanExtrapR2: Number((list.reduce((a, r) => a + r.extrapR2, 0) / Math.max(1, list.length)).toFixed(4)),
        medianExtrapR2: Number(median(list.map((r) => r.extrapR2)).toFixed(4)),
        medianNrmse: Number(median(list.map((r) => r.interpNrmse)).toFixed(4)),
        meanOpCount: Number((list.reduce((a, r) => a + r.opCount, 0) / Math.max(1, list.length)).toFixed(2)),
        totalSearchOps: list.reduce((a, r) => a + r.searchOps, 0),
      };
    });
  }

  // Evaluate recovered 100th equation feynman_II_11_17 separately (never alters 99-eq PMLB metrics!)
  const recoveredII1117Results: RobustEquationResult[] = [];
  if (options.recoveredII1117) {
    for (let ni = 0; ni < noiseConditions.length; ni++) {
      const nid = noiseConditions[ni];
      recoveredII1117Results.push(
        ...evaluateSingleEquation(options.recoveredII1117, nid, seed + 9991, seed * 11 + ni * 97)
      );
    }
  }

  const matrixRows = stratMeta.map((s) => {
    const equivByNoise: Record<string, number> = {};
    const medR2ByNoise: Record<string, number> = {};
    const medExtrapByNoise: Record<string, number> = {};
    for (const nid of noiseConditions) {
      const row = summariesByNoise[nid].find((x) => x.strategyId === s.id)!;
      equivByNoise[nid] = row.exactEquivCount;
      medR2ByNoise[nid] = row.medianInterpR2;
      medExtrapByNoise[nid] = row.medianExtrapR2;
    }
    return { strategyId: s.id, label: s.label, equivByNoise, medR2ByNoise, medExtrapByNoise };
  });

  // Evaluate H3: does any robust single strategy beat genesis_ols under noisy conditions while keeping clean >= 90% of OLS?
  const cleanOls = summariesByNoise.clean?.find((x) => x.strategyId === 'genesis_ols')?.exactEquivCount ?? 0;
  const noisyKeys = noiseConditions.filter((n) => n !== 'clean');
  const sumNoisy = (sid: RobustStrategyId) =>
    noisyKeys.reduce(
      (acc, nk) => acc + (summariesByNoise[nk]?.find((x) => x.strategyId === sid)?.exactEquivCount ?? 0),
      0
    );
  const olsNoisy = sumNoisy('genesis_ols');
  const huberNoisy = sumNoisy('huber');
  const tukeyNoisy = sumNoisy('tukey');
  const ransacNoisy = sumNoisy('ransac');
  const bestRobClean = Math.max(
    summariesByNoise.clean?.find((x) => x.strategyId === 'huber')?.exactEquivCount ?? 0,
    summariesByNoise.clean?.find((x) => x.strategyId === 'tukey')?.exactEquivCount ?? 0,
    summariesByNoise.clean?.find((x) => x.strategyId === 'ransac')?.exactEquivCount ?? 0
  );
  const h3Supported = Math.max(huberNoisy, tukeyNoisy, ransacNoisy) > olsNoisy && bestRobClean >= cleanOls * 0.9;

  return {
    source: manifest.source,
    grammarChecksum: FROZEN_R8_GRAMMAR_CHECKSUM,
    evaluatedPmlbCount: eqs.length,
    recoveredII1117Included: Boolean(options.recoveredII1117),
    recoveredII1117Results,
    unavailableBaselines: UNAVAILABLE_EXTERNAL_SR_BASELINES,
    noiseConditions,
    summariesByNoise,
    matrixRows,
    perEquationSample,
    h3Supported,
    h3Summary: `Total noisy exact-equiv hits across ${noisyKeys.length} noisy conditions: OLS=${olsNoisy}, Huber=${huberNoisy}, Tukey=${tukeyNoisy}, RANSAC=${ransacNoisy} (clean OLS=${cleanOls}/${eqs.length}).`,
    disclosure:
      'Internal frozen-grammar symbolic search evaluator (0 src/engine imports). Does NOT claim autonomous physics discovery or open-ended primitive invention. 20 Feynman bonus problems are not bundled in local manifest and external Python/Julia SR systems are marked unavailable.',
  };
}
