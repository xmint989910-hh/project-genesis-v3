import type { MetricSummary } from '../types/genesis';

/**
 * Deterministic Mulberry32 PRNG for reproducible scientific runs.
 */
export function createRng(seed: number): () => number {
  let state = (seed >>> 0) || 1;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Standard normal sample via Box-Muller transform.
 */
export function sampleNormal(rng: () => number, mean = 0, stdDev = 1): number {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return mean + z * stdDev;
}

export function roundTo(value: number, decimals = 3): number {
  if (!Number.isFinite(value)) return 0;
  const factor = Math.pow(10, decimals);
  return Math.round(value * factor) / factor;
}

export function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

export function mean(values: number[]): number {
  if (values.length === 0) return 0;
  return values.reduce((acc, v) => acc + v, 0) / values.length;
}

export function stdDev(values: number[]): number {
  if (values.length < 2) return 0;
  const m = mean(values);
  const variance = values.reduce((acc, v) => acc + (v - m) ** 2, 0) / (values.length - 1);
  return Math.sqrt(variance);
}

/**
 * Approximate two-tailed 95% confidence interval using t-critical approximation.
 */
export function summarizeMetric(
  values: number[],
  unit: string,
  higherIsBetter: boolean,
  decimals = 3
): MetricSummary {
  const n = values.length;
  const m = mean(values);
  const sd = stdDev(values);
  // t_{0.975, df} table for small n, 1.96 for larger n
  const tCrit =
    n <= 2 ? 12.706 :
    n === 3 ? 4.303 :
    n === 4 ? 3.182 :
    n === 5 ? 2.776 :
    n <= 8 ? 2.365 :
    n <= 12 ? 2.201 :
    n <= 20 ? 2.093 : 1.96;
  const margin = n > 1 ? tCrit * (sd / Math.sqrt(n)) : 0;
  return {
    mean: roundTo(m, decimals),
    stdDev: roundTo(sd, decimals),
    ci95Low: roundTo(m - margin, decimals),
    ci95High: roundTo(m + margin, decimals),
    unit,
    higherIsBetter,
  };
}

/**
 * Pooled Cohen's d effect size (treatment vs baseline).
 */
export function cohensD(treatment: number[], baseline: number[]): number {
  if (treatment.length < 2 || baseline.length < 2) return 0;
  const m1 = mean(treatment);
  const m2 = mean(baseline);
  const s1 = stdDev(treatment);
  const s2 = stdDev(baseline);
  const n1 = treatment.length;
  const n2 = baseline.length;
  const pooled = Math.sqrt(((n1 - 1) * s1 * s1 + (n2 - 1) * s2 * s2) / (n1 + n2 - 2));
  if (pooled < 1e-9) return m1 === m2 ? 0 : Math.sign(m1 - m2) * 5;
  return roundTo((m1 - m2) / pooled, 2);
}

/**
 * Welch's t-statistic for unequal variances.
 */
export function welchT(treatment: number[], baseline: number[]): number {
  if (treatment.length < 2 || baseline.length < 2) return 0;
  const m1 = mean(treatment);
  const m2 = mean(baseline);
  const v1 = stdDev(treatment) ** 2;
  const v2 = stdDev(baseline) ** 2;
  const se = Math.sqrt(v1 / treatment.length + v2 / baseline.length);
  if (se < 1e-9) return 0;
  return roundTo((m1 - m2) / se, 2);
}

export function bonferroniAlpha(baseAlpha: number, comparisons: number): number {
  return roundTo(baseAlpha / Math.max(1, comparisons), 4);
}

/**
 * Lanczos approximation of ln(Gamma(z)) for exact Student-t p-value computation.
 */
function logGamma(z: number): number {
  const g = 7;
  const p = [
    0.99999999999980993, 676.5203681218851, -1259.1392167224028,
    771.32342877765313, -176.61502916214059, 12.507343278686905,
    -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7,
  ];
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  }
  let x = p[0];
  const zm1 = z - 1;
  for (let i = 1; i < g + 2; i++) {
    x += p[i] / (zm1 + i);
  }
  const t = zm1 + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (zm1 + 0.5) * Math.log(t) - t + Math.log(x);
}

/**
 * Regularized incomplete beta function I_x(a, b) via Lentz continued fraction.
 */
function regularizedBeta(x: number, a: number, b: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(
    logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x)
  );
  if (x < (a + 1) / (a + b + 2)) {
    return (bt * betacf(x, a, b)) / a;
  }
  return 1 - (bt * betacf(1 - x, b, a)) / b;
}

function betacf(x: number, a: number, b: number): number {
  const maxIter = 120;
  const eps = 3e-12;
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < 1e-30) d = 1e-30;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= maxIter; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < 1e-30) d = 1e-30;
    c = 1 + aa / c;
    if (Math.abs(c) < 1e-30) c = 1e-30;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < 1e-30) d = 1e-30;
    c = 1 + aa / c;
    if (Math.abs(c) < 1e-30) c = 1e-30;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < eps) break;
  }
  return h;
}

/**
 * Two-tailed Welch-Satterthwaite t-test returning t, degrees of freedom, and exact p-value.
 */
export function welchTTest(
  treatment: number[],
  baseline: number[]
): { t: number; df: number; pValue: number } {
  const n1 = treatment.length;
  const n2 = baseline.length;
  if (n1 < 2 || n2 < 2) return { t: 0, df: 1, pValue: 1 };
  const m1 = mean(treatment);
  const m2 = mean(baseline);
  const v1 = stdDev(treatment) ** 2;
  const v2 = stdDev(baseline) ** 2;
  const s1 = v1 / n1;
  const s2 = v2 / n2;
  const se = Math.sqrt(s1 + s2);
  if (se < 1e-12) {
    return { t: m1 === m2 ? 0 : Math.sign(m1 - m2) * 99, df: n1 + n2 - 2, pValue: m1 === m2 ? 1 : 0 };
  }
  const t = (m1 - m2) / se;
  const num = (s1 + s2) ** 2;
  const den = (s1 ** 2) / (n1 - 1) + (s2 ** 2) / (n2 - 1);
  const df = Math.max(1, den < 1e-12 ? n1 + n2 - 2 : num / den);
  const x = df / (df + t * t);
  const pValue = clamp(regularizedBeta(x, df / 2, 0.5), 0, 1);
  return {
    t: roundTo(t, 2),
    df: roundTo(df, 1),
    pValue: roundTo(pValue, 5),
  };
}

/**
 * Standard normal CDF via Abramowitz-Stegun error-function approximation.
 */
function normalCdf(z: number): number {
  const sign = z < 0 ? -1 : 1;
  const x = Math.abs(z) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * x);
  const a1 = 0.254829592;
  const a2 = -0.284496736;
  const a3 = 1.421413741;
  const a4 = -1.453152027;
  const a5 = 1.061405429;
  const erf = 1 - ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t * Math.exp(-x * x);
  return 0.5 * (1 + sign * erf);
}

/**
 * Approximate two-sided z critical value for common Bonferroni alphas.
 */
function zCriticalForAlpha(alpha: number): number {
  if (alpha <= 0.001) return 3.291;
  if (alpha <= 0.005) return 2.807;
  if (alpha <= 0.01) return 2.576;
  if (alpha <= 0.0167) return 2.394;
  if (alpha <= 0.025) return 2.241;
  return 1.96;
}

/**
 * Two-sample normal-approximation power estimate (0..1) for effect size |d| and n per group.
 */
export function estimateStatisticalPower(
  effectSizeD: number,
  nPerGroup: number,
  alpha = 0.05
): number {
  const absD = Math.abs(effectSizeD);
  if (nPerGroup < 2 || absD < 1e-6) return roundTo(alpha, 3);
  const zCrit = zCriticalForAlpha(alpha);
  const ncp = absD * Math.sqrt(nPerGroup / 2);
  const power = 1 - normalCdf(zCrit - ncp) + normalCdf(-zCrit - ncp);
  return roundTo(clamp(power, 0, 1), 3);
}

/**
 * Minimum seeds per group required to reach 80% statistical power at given two-sided alpha.
 */
export function minSeedsFor80Power(effectSizeD: number, alpha = 0.05): number {
  const absD = Math.abs(effectSizeD);
  if (absD < 0.05) return 999;
  const zAlpha = zCriticalForAlpha(alpha);
  const zBeta = 0.8416; // 80% power
  return Math.max(3, Math.ceil((2 * (zAlpha + zBeta) ** 2) / (absD * absD)));
}

/**
 * Deterministic dual-32-bit FNV-1a integrity digest for tamper detection on experiment records.
 */
export function computeIntegrityHash(input: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;
  for (let i = 0; i < input.length; i++) {
    const ch = input.charCodeAt(i);
    h1 ^= ch;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= ch + (i & 0xff);
    h2 = Math.imul(h2, 0x85ebca6b);
  }
  const part1 = (h1 >>> 0).toString(16).padStart(8, '0');
  const part2 = (h2 >>> 0).toString(16).padStart(8, '0');
  return `${part1}${part2}`.toUpperCase();
}

/**
 * Ordinary least squares fit y = slope * x + intercept.
 */
export function fitLinearOLS(xs: number[], ys: number[]): { slope: number; intercept: number; r2: number } {
  const n = Math.min(xs.length, ys.length);
  if (n < 2) return { slope: 0, intercept: ys[0] ?? 0, r2: 0 };
  const mx = mean(xs.slice(0, n));
  const my = mean(ys.slice(0, n));
  let cov = 0;
  let varX = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    cov += dx * (ys[i] - my);
    varX += dx * dx;
  }
  const slope = varX < 1e-10 ? 0 : cov / varX;
  const intercept = my - slope * mx;
  let ssRes = 0;
  let ssTot = 0;
  for (let i = 0; i < n; i++) {
    const pred = slope * xs[i] + intercept;
    ssRes += (ys[i] - pred) ** 2;
    ssTot += (ys[i] - my) ** 2;
  }
  const r2 = ssTot < 1e-10 ? 1 : 1 - ssRes / ssTot;
  return { slope, intercept, r2 };
}

/**
 * Multiple linear regression with ridge regularization for 2 predictors: y = b0 + b1*x1 + b2*x2.
 */
export function fitTwoVarRidge(
  x1: number[],
  x2: number[],
  y: number[],
  lambda = 1e-4
): { b0: number; b1: number; b2: number } {
  const n = y.length;
  if (n < 3) return { b0: mean(y), b1: 0, b2: 0 };
  const mx1 = mean(x1);
  const mx2 = mean(x2);
  const my = mean(y);
  let s11 = lambda;
  let s22 = lambda;
  let s12 = 0;
  let s1y = 0;
  let s2y = 0;
  for (let i = 0; i < n; i++) {
    const d1 = x1[i] - mx1;
    const d2 = x2[i] - mx2;
    const dy = y[i] - my;
    s11 += d1 * d1;
    s22 += d2 * d2;
    s12 += d1 * d2;
    s1y += d1 * dy;
    s2y += d2 * dy;
  }
  const det = s11 * s22 - s12 * s12;
  if (Math.abs(det) < 1e-12) return { b0: my, b1: 0, b2: 0 };
  const b1 = (s22 * s1y - s12 * s2y) / det;
  const b2 = (-s12 * s1y + s11 * s2y) / det;
  const b0 = my - b1 * mx1 - b2 * mx2;
  return { b0, b1, b2 };
}

/**
 * Exact Student-t cumulative distribution function P(T <= t) for df > 0.
 */
function studentTCdf(t: number, df: number): number {
  const x = df / (df + t * t);
  const ib = regularizedBeta(x, df / 2, 0.5);
  return t >= 0 ? 1 - 0.5 * ib : 0.5 * ib;
}

/**
 * Inverse normal approximation of t critical value (Cornish-Fisher expansion)
 * for accurate paired 95% and 90% confidence intervals across df >= 2.
 */
export function tCriticalApprox(df: number, twoTailedAlpha: number): number {
  const z =
    twoTailedAlpha <= 0.01
      ? 2.5758
      : twoTailedAlpha <= 0.05
      ? 1.96
      : twoTailedAlpha <= 0.1
      ? 1.6449
      : 1.96;
  const g1 = (z ** 3 + z) / (4 * df);
  const g2 = (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df * df);
  return z + g1 + g2;
}

export interface PairedTostResult {
  n: number;
  diffMean: number;
  sdDiff: number;
  seDiff: number;
  cohensDz: number;
  t: number;
  df: number;
  pValue: number;
  ci95Low: number;
  ci95High: number;
  ci90Low: number;
  ci90High: number;
  tostMargin: number;
  tostPLower: number;
  tostPUpper: number;
  tostPValue: number;
  equivalent: boolean;
}

/**
 * Exact paired Student t-test (common random numbers) + Two One-Sided Tests (TOST)
 * equivalence analysis against symmetric margin [-margin, +margin] at one-sided alpha = tostAlpha.
 */
export function pairedTTestWithTOST(
  a: number[],
  b: number[],
  margin = 2.0,
  tostAlpha = 0.05
): PairedTostResult {
  const n = Math.min(a.length, b.length);
  if (n < 2) {
    return {
      n,
      diffMean: 0,
      sdDiff: 0,
      seDiff: 0,
      cohensDz: 0,
      t: 0,
      df: 1,
      pValue: 1,
      ci95Low: 0,
      ci95High: 0,
      ci90Low: 0,
      ci90High: 0,
      tostMargin: margin,
      tostPLower: 1,
      tostPUpper: 1,
      tostPValue: 1,
      equivalent: false,
    };
  }
  const diffs = Array.from({ length: n }, (_, i) => a[i] - b[i]);
  const m = mean(diffs);
  const sd = stdDev(diffs);
  const se = sd / Math.sqrt(n);
  const df = n - 1;

  // Handle exact algebraic equivalence (zero variance across all paired seeds!)
  if (se < 1e-12) {
    const insideMargin = Math.abs(m) < margin;
    return {
      n,
      diffMean: roundTo(m, 4),
      sdDiff: 0,
      seDiff: 0,
      cohensDz: m === 0 ? 0 : Math.sign(m) * 99,
      t: m === 0 ? 0 : Math.sign(m) * 99,
      df,
      pValue: m === 0 ? 1 : 0,
      ci95Low: roundTo(m, 4),
      ci95High: roundTo(m, 4),
      ci90Low: roundTo(m, 4),
      ci90High: roundTo(m, 4),
      tostMargin: margin,
      tostPLower: m > -margin ? 0 : 1,
      tostPUpper: m < margin ? 0 : 1,
      tostPValue: insideMargin ? 0 : 1,
      equivalent: insideMargin,
    };
  }

  const t = m / se;
  const pTwo = clamp(2 * (1 - studentTCdf(Math.abs(t), df)), 0, 1);
  const dz = m / sd;
  const t95 = tCriticalApprox(df, 0.05);
  const t90 = tCriticalApprox(df, 0.1);

  // TOST: H01: diff <= -margin (upper tail) and H02: diff >= +margin (lower tail)
  const tLower = (m - -margin) / se;
  const tUpper = (m - margin) / se;
  const pLower = clamp(1 - studentTCdf(tLower, df), 0, 1);
  const pUpper = clamp(studentTCdf(tUpper, df), 0, 1);
  const pTost = Math.max(pLower, pUpper);

  return {
    n,
    diffMean: roundTo(m, 3),
    sdDiff: roundTo(sd, 3),
    seDiff: roundTo(se, 3),
    cohensDz: roundTo(dz, 2),
    t: roundTo(t, 2),
    df,
    pValue: roundTo(pTwo, 5),
    ci95Low: roundTo(m - t95 * se, 3),
    ci95High: roundTo(m + t95 * se, 3),
    ci90Low: roundTo(m - t90 * se, 3),
    ci90High: roundTo(m + t90 * se, 3),
    tostMargin: margin,
    tostPLower: roundTo(pLower, 5),
    tostPUpper: roundTo(pUpper, 5),
    tostPValue: roundTo(pTost, 5),
    equivalent: pTost < tostAlpha,
  };
}

/**
 * Paired normal-approximation statistical power for Cohen's d_z and n paired seeds.
 */
export function estimatePairedPower(
  cohensDz: number,
  nSeeds: number,
  alpha = 0.05
): number {
  const absD = Math.abs(cohensDz);
  if (nSeeds < 2 || absD < 1e-6) return roundTo(alpha, 3);
  const zCrit = zCriticalForAlpha(alpha);
  const ncp = absD * Math.sqrt(nSeeds);
  return roundTo(clamp(1 - normalCdf(zCrit - ncp) + normalCdf(-zCrit - ncp), 0, 1), 3);
}

/**
 * Minimum paired seeds needed for >= 80% power at two-tailed alpha.
 */
export function minSeedsPairedFor80Power(cohensDz: number, alpha = 0.05): number {
  const absD = Math.abs(cohensDz);
  if (absD < 0.05) return 999;
  for (let n = 3; n <= 500; n++) {
    if (estimatePairedPower(absD, n, alpha) >= 0.8) return n;
  }
  return 500;
}

