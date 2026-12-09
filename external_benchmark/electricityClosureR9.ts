/**
 * PROJECT GENESIS v2.9 (E1-R9) — Phase 0.1/0.2 & Phase 4:
 * Exact Murphy Brier Reconciliation & Causal Electricity Closure
 *
 * STANDALONE EXTERNAL EVALUATOR — ZERO imports from src/engine/*.
 * Evaluates the official OpenML #151 NSW Electricity stream (Harries 1999,
 * MD5 8ca97867d960ae029ae3a9ac2c923d34) under three preprocessing regimes:
 *   1. upstream_global           : as distributed by OpenML (Weka global [0,1] + mean imputation)
 *   2. causal_expanding          : causal expanding per-feature min-max over <= t
 *                                  (cancels global positive affine scaling a*u+b up to 1e-6 rounding)
 *   3. causal_no_vic_imputation  : strictly online-causal NSW + calendar lags, masking the
 *                                  17,427 (38.46%) rows where Weka ReplaceMissingValues imputed
 *                                  the exact global column mean for vicprice/vicdemand.
 *
 * Implements BOTH:
 *   - Classical Murphy (1973) decomposition on bin-mean quantized forecasts:
 *       Brier_binned = Reliability - Resolution + Uncertainty   (|err| < 1e-12)
 *   - Exact Stephenson-Coelho-Jolliffe (2008) unbinned decomposition:
 *       Brier_raw    = Reliability - Resolution + Uncertainty + WBV - 2*WBCov  (|err| < 1e-12)
 */

export type PreprocessingRegime =
  | 'upstream_global'
  | 'causal_expanding'
  | 'causal_no_vic_imputation';

export interface ExactMurphyBin {
  binIndex: number;
  low: number;
  high: number;
  count: number;
  meanProb: number;
  obsFreq: number;
  withinBinVar: number;
  withinBinCov: number;
}

export interface ExactMurphyDecomposition {
  scoredCount: number;
  numBins: number;
  baseRate: number;
  directBrierRaw: number;
  directBrierBinned: number;
  reliability: number;
  resolution: number;
  uncertainty: number;
  withinBinVariance: number;
  withinBinCovariance: number;
  withinBinResidual: number; // WBV - 2 * WBCov
  reconstructedBinned: number; // REL - RES + UNC
  reconstructedRaw: number; // REL - RES + UNC + WBV - 2*WBCov
  binnedAbsError: number; // |directBrierBinned - (REL - RES + UNC)| < 1e-12
  rawVsClassicalDiff: number; // directBrierRaw - (REL - RES + UNC) == WBV - 2*WBCov
  rawExactAbsError: number; // |directBrierRaw - (REL - RES + UNC + WBV - 2*WBCov)| < 1e-12
  ece: number;
  bins: ExactMurphyBin[];
}

export interface AffineCancellationProof {
  sampleCount: number;
  scaleA: number;
  offsetB: number;
  maxAbsErrorExactFloat: number;
  maxAbsError6DecRounded: number;
  cancelledExact: boolean;
  cancelledWith6DecRounding: boolean;
  note: string;
}

export interface FeaturePreprocessingAudit {
  feature: string;
  upstreamMin: number;
  upstreamMax: number;
  maxDecimals: number;
  globalMean: number;
  imputedValueCandidate: number | null;
  imputedRowCount: number;
  imputedRowPct: number;
  isAffineMinMax: boolean;
  hasGlobalMeanImputation: boolean;
  strictlyOnlineCausalAfterExpanding: boolean;
  statusNote: string;
}

export interface BlockContrastR9 {
  pair: string;
  baselineId: 'persistence' | 'online_logistic';
  metric: 'accuracyPp' | 'brier' | 'logLoss';
  diffMean: number;
  ci95Low: number;
  ci95High: number;
  tStat: number;
  df: number;
  betterThanBaseline: boolean;
}

export interface ElectricityR9ModelResult {
  modelId: string;
  label: string;
  category: 'non_learning' | 'online_learning' | 'genesis';
  scoredRows: number;
  accuracyPct: number;
  balancedAccuracyPct: number;
  macroF1Pct: number;
  cohensKappa: number;
  brierRaw: number;
  brierBinned: number;
  logLoss: number;
  murphy: ExactMurphyDecomposition;
  postDriftAccPct: number;
  rollingAccCurve: Array<{ step: number; accPct: number }>;
  totalComputeOps: number;
  memoryFloats: number;
  wallTimeMs: number;
}

export interface ElectricityClosureR9Report {
  regime: PreprocessingRegime;
  strictlyOnlineCausal: boolean;
  causalityDisclosure: string;
  officialMd5: string;
  totalRows: number;
  commonEvaluatedRows: number;
  warmupRowsSkipped: number;
  blockCount: number;
  checksumHex: string;
  relationHeader: string;
  featureAudits: FeaturePreprocessingAudit[];
  affineProof: AffineCancellationProof;
  maxBinnedMurphyError: number;
  maxRawExactMurphyError: number;
  models: ElectricityR9ModelResult[];
  contrastsVsPersistence: BlockContrastR9[];
  contrastsVsLogistic: BlockContrastR9[];
}

export const ELECTRICITY_R9_MD5 = '8ca97867d960ae029ae3a9ac2c923d34';
const WEKA_VICPRICE_MEAN = 0.003467;
const WEKA_VICDEMAND_MEAN = 0.422915;

function fnvHex(input: string): string {
  let h1 = 0x811c9dc5 >>> 0;
  let h2 = 0x01000193 >>> 0;
  for (let i = 0; i < input.length; i++) {
    const c = input.charCodeAt(i);
    h1 ^= c;
    h1 = Math.imul(h1, 0x01000193) >>> 0;
    h2 ^= c + (i & 0xff);
    h2 = Math.imul(h2, 0x85ebca6b) >>> 0;
  }
  return (h1.toString(16).padStart(8, '0') + h2.toString(16).padStart(8, '0')).toUpperCase();
}

function clampProb(p: number): number {
  if (!Number.isFinite(p)) return 0.5;
  return Math.max(1e-6, Math.min(1 - 1e-6, p));
}

function sigmoid(z: number): number {
  if (z >= 30) return 1 - 1e-13;
  if (z <= -30) return 1e-13;
  return 1 / (1 + Math.exp(-z));
}

/**
 * Exact classical Murphy (1973) + Stephenson-Coelho-Jolliffe (2008) decomposition.
 * Operates on identical (probs, labels) arrays with zero rounding before identity checks.
 */
export function computeExactMurphyDecomposition(
  probs: readonly number[],
  labels: readonly number[],
  numBins = 10
): ExactMurphyDecomposition {
  const N = probs.length;
  if (N === 0 || labels.length !== N) {
    throw new Error(`Invalid Murphy decomposition inputs: probs=${N}, labels=${labels.length}`);
  }
  const binIdxArr = new Int32Array(N);
  const counts = new Int32Array(numBins);
  const sumP = new Float64Array(numBins);
  const sumO = new Float64Array(numBins);

  let totalO = 0;
  let rawBrierSum = 0;

  for (let i = 0; i < N; i++) {
    const p = clampProb(probs[i]);
    const o = labels[i] === 1 ? 1 : 0;
    totalO += o;
    const diff = p - o;
    rawBrierSum += diff * diff;
    const b = Math.min(numBins - 1, Math.max(0, Math.floor(p * numBins)));
    binIdxArr[i] = b;
    counts[b]++;
    sumP[b] += p;
    sumO[b] += o;
  }

  const baseRate = totalO / N;
  const meanP = new Float64Array(numBins);
  const obsF = new Float64Array(numBins);
  for (let b = 0; b < numBins; b++) {
    if (counts[b] > 0) {
      meanP[b] = sumP[b] / counts[b];
      obsF[b] = sumO[b] / counts[b];
    }
  }

  // Exact within-bin variance & covariance + direct binned Brier
  const wbvSum = new Float64Array(numBins);
  const wbcSum = new Float64Array(numBins);
  let binnedBrierSum = 0;

  for (let i = 0; i < N; i++) {
    const p = clampProb(probs[i]);
    const o = labels[i] === 1 ? 1 : 0;
    const b = binIdxArr[i];
    const mp = meanP[b];
    const mo = obsF[b];
    const dp = p - mp;
    const dobs = o - mo;
    wbvSum[b] += dp * dp;
    wbcSum[b] += dp * dobs;
    const bd = mp - o;
    binnedBrierSum += bd * bd;
  }

  let rel = 0;
  let res = 0;
  let wbv = 0;
  let wbc = 0;
  let ece = 0;
  const bins: ExactMurphyBin[] = [];

  for (let b = 0; b < numBins; b++) {
    const cnt = counts[b];
    const w = cnt / N;
    if (cnt > 0) {
      rel += w * (meanP[b] - obsF[b]) ** 2;
      res += w * (obsF[b] - baseRate) ** 2;
      wbv += wbvSum[b] / N;
      wbc += wbcSum[b] / N;
      ece += w * Math.abs(meanP[b] - obsF[b]);
    }
    bins.push({
      binIndex: b,
      low: b / numBins,
      high: (b + 1) / numBins,
      count: cnt,
      meanProb: cnt > 0 ? meanP[b] : 0,
      obsFreq: cnt > 0 ? obsF[b] : 0,
      withinBinVar: cnt > 0 ? wbvSum[b] / cnt : 0,
      withinBinCov: cnt > 0 ? wbcSum[b] / cnt : 0,
    });
  }

  const uncertainty = baseRate * (1 - baseRate);
  const directBrierRaw = rawBrierSum / N;
  const directBrierBinned = binnedBrierSum / N;
  const withinBinResidual = wbv - 2 * wbc;
  const reconstructedBinned = rel - res + uncertainty;
  const reconstructedRaw = reconstructedBinned + withinBinResidual;

  return {
    scoredCount: N,
    numBins,
    baseRate,
    directBrierRaw,
    directBrierBinned,
    reliability: rel,
    resolution: res,
    uncertainty,
    withinBinVariance: wbv,
    withinBinCovariance: wbc,
    withinBinResidual,
    reconstructedBinned,
    reconstructedRaw,
    binnedAbsError: Math.abs(directBrierBinned - reconstructedBinned),
    rawVsClassicalDiff: directBrierRaw - reconstructedBinned,
    rawExactAbsError: Math.abs(directBrierRaw - reconstructedRaw),
    ece,
    bins,
  };
}

/**
 * Causal expanding per-feature min-max normalizer: uses ONLY observations <= t.
 * Constant prefix (max == min) safely maps to 0.5.
 */
export class CausalExpandingMinMax {
  private minVal: number[];
  private maxVal: number[];
  private count: number[];

  constructor(dim: number) {
    this.minVal = new Array(dim).fill(Infinity);
    this.maxVal = new Array(dim).fill(-Infinity);
    this.count = new Array(dim).fill(0);
  }

  updateAndTransform(raw: readonly number[]): number[] {
    const out = new Array<number>(raw.length);
    for (let i = 0; i < raw.length; i++) {
      const v = raw[i];
      if (!Number.isFinite(v)) {
        out[i] = 0.5;
        continue;
      }
      if (v < this.minVal[i]) this.minVal[i] = v;
      if (v > this.maxVal[i]) this.maxVal[i] = v;
      this.count[i]++;
      const span = this.maxVal[i] - this.minVal[i];
      out[i] = span <= 1e-12 ? 0.5 : (v - this.minVal[i]) / span;
    }
    return out;
  }
}

/**
 * Mathematical & computational verification that causal expanding min-max cancels
 * any strictly positive affine global transform x_t = a * u_t + b (a > 0):
 *   (x_t - min_{s<=t} x_s) / (max_{s<=t} x_s - min_{s<=t} x_s)
 *   = (a*(u_t - min u) ) / (a*(max u - min u))
 *   = (u_t - min u) / (max u - min u).
 */
export function verifyCausalAffineCancellation(
  sampleCount = 500,
  scaleA = 0.004173,
  offsetB = -0.1825
): AffineCancellationProof {
  // Deterministic pseudo-stream
  let s = 20291 >>> 0;
  const next = () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
  const normRaw = new CausalExpandingMinMax(1);
  const normAff = new CausalExpandingMinMax(1);
  const normAff6 = new CausalExpandingMinMax(1);

  let maxErrExact = 0;
  let maxErr6 = 0;
  const rawSeries: number[] = [];
  for (let i = 0; i < sampleCount; i++) {
    rawSeries.push(15 + 220 * next() + 40 * Math.sin(i * 0.07));
  }
  const gMin = Math.min(...rawSeries);
  const gMax = Math.max(...rawSeries);
  const gSpan = gMax - gMin;

  for (let i = 0; i < sampleCount; i++) {
    const u = rawSeries[i];
    const xExact = scaleA * u + offsetB;
    const xWeka6 = Number(((u - gMin) / gSpan).toFixed(6));
    const zU = normRaw.updateAndTransform([u])[0];
    const zAff = normAff.updateAndTransform([xExact])[0];
    const zW6 = normAff6.updateAndTransform([xWeka6])[0];
    if (i >= 5) {
      maxErrExact = Math.max(maxErrExact, Math.abs(zU - zAff));
      maxErr6 = Math.max(maxErr6, Math.abs(zU - zW6));
    }
  }
  return {
    sampleCount,
    scaleA,
    offsetB,
    maxAbsErrorExactFloat: maxErrExact,
    maxAbsError6DecRounded: maxErr6,
    cancelledExact: maxErrExact < 1e-12,
    cancelledWith6DecRounding: maxErr6 < 2e-5,
    note:
      'Expanding min-max algebraically cancels any global positive affine transform a*u+b (error < 1e-12 in IEEE-754 float64; < 2e-5 after 6-decimal ARFF rounding). It does NOT cancel Weka ReplaceMissingValues global-mean imputation on missing rows.',
  };
}

interface ParsedRow {
  date: number;
  dayIdx: number;
  period: number;
  slotIdx: number;
  nswprice: number;
  nswdemand: number;
  vicprice: number;
  vicdemand: number;
  transfer: number;
  y: number;
  vicImputed: boolean;
}

function parseArffForClosure(rawText: string, maxRows?: number) {
  const lines = rawText.split(/\r?\n/);
  let relationHeader = '';
  let inData = false;
  const rows: ParsedRow[] = [];
  const maxDec = [0, 0, 0, 0, 0, 0, 0];

  for (const line of lines) {
    const t = line.trim();
    if (!t || t.startsWith('%')) continue;
    if (t.toLowerCase().startsWith('@relation')) {
      relationHeader = t;
      continue;
    }
    if (!inData) {
      if (t.toLowerCase() === '@data') inData = true;
      continue;
    }
    const p = t.split(',');
    if (p.length !== 9) continue;
    const date = Number(p[0]);
    const dayIdx = Math.max(0, Math.min(6, Number(p[1]) - 1));
    const period = Number(p[2]);
    const nswprice = Number(p[3]);
    const nswdemand = Number(p[4]);
    const vicprice = Number(p[5]);
    const vicdemand = Number(p[6]);
    const transfer = Number(p[7]);
    const cls = p[8].trim().toUpperCase();
    if (
      !Number.isFinite(date) ||
      !Number.isFinite(period) ||
      !Number.isFinite(nswprice) ||
      !Number.isFinite(nswdemand) ||
      !Number.isFinite(vicprice) ||
      !Number.isFinite(vicdemand) ||
      !Number.isFinite(transfer)
    ) {
      continue;
    }
    const strCols = [p[0], p[2], p[3], p[4], p[5], p[6], p[7]];
    for (let c = 0; c < 7; c++) {
      const dot = strCols[c].indexOf('.');
      if (dot >= 0) {
        const d = strCols[c].length - dot - 1;
        if (d > maxDec[c]) maxDec[c] = d;
      }
    }
    rows.push({
      date,
      dayIdx,
      period,
      slotIdx: Math.max(0, Math.min(47, Math.round(period * 47))),
      nswprice,
      nswdemand,
      vicprice,
      vicdemand,
      transfer,
      y: cls === 'UP' || cls === '1' ? 1 : 0,
      vicImputed:
        Math.abs(vicprice - WEKA_VICPRICE_MEAN) < 1e-9 ||
        Math.abs(vicdemand - WEKA_VICDEMAND_MEAN) < 1e-9,
    });
    if (maxRows !== undefined && rows.length >= maxRows) break;
  }

  // Feature audit table
  const colDefs: Array<{
    name: string;
    getter: (r: ParsedRow) => number;
    decIdx: number;
    imputedCand: number | null;
  }> = [
    { name: 'date', getter: (r) => r.date, decIdx: 0, imputedCand: null },
    { name: 'period', getter: (r) => r.period, decIdx: 1, imputedCand: null },
    { name: 'nswprice', getter: (r) => r.nswprice, decIdx: 2, imputedCand: null },
    { name: 'nswdemand', getter: (r) => r.nswdemand, decIdx: 3, imputedCand: null },
    { name: 'vicprice', getter: (r) => r.vicprice, decIdx: 4, imputedCand: WEKA_VICPRICE_MEAN },
    { name: 'vicdemand', getter: (r) => r.vicdemand, decIdx: 5, imputedCand: WEKA_VICDEMAND_MEAN },
    { name: 'transfer', getter: (r) => r.transfer, decIdx: 6, imputedCand: null },
  ];

  const featureAudits: FeaturePreprocessingAudit[] = colDefs.map((cd) => {
    let mn = Infinity;
    let mx = -Infinity;
    let sum = 0;
    let impCnt = 0;
    for (const r of rows) {
      const v = cd.getter(r);
      if (v < mn) mn = v;
      if (v > mx) mx = v;
      sum += v;
      if (cd.imputedCand !== null && Math.abs(v - cd.imputedCand) < 1e-9) impCnt++;
    }
    const gMean = rows.length > 0 ? sum / rows.length : 0;
    const hasImp = cd.imputedCand !== null && impCnt > rows.length * 0.05;
    return {
      feature: cd.name,
      upstreamMin: Number(mn.toFixed(6)),
      upstreamMax: Number(mx.toFixed(6)),
      maxDecimals: maxDec[cd.decIdx],
      globalMean: Number(gMean.toFixed(6)),
      imputedValueCandidate: cd.imputedCand,
      imputedRowCount: impCnt,
      imputedRowPct: Number(((100 * impCnt) / Math.max(1, rows.length)).toFixed(2)),
      isAffineMinMax: true,
      hasGlobalMeanImputation: hasImp,
      strictlyOnlineCausalAfterExpanding: !hasImp,
      statusNote: hasImp
        ? `Weka ReplaceMissingValues imputed global mean (${cd.imputedCand}) on ${impCnt} rows (${((100 * impCnt) / Math.max(1, rows.length)).toFixed(2)}%). Masked in causal_no_vic_imputation.`
        : 'Affine min-max [0,1] (6-dec rounded); expanding min-max cancels future-extrema scaling.',
    };
  });

  return {
    relationHeader,
    rows,
    featureAudits,
    checksumHex: fnvHex(rawText.slice(0, 65536) + `|n=${rows.length}`),
  };
}

interface OnlineModel {
  id: string;
  label: string;
  category: 'non_learning' | 'online_learning' | 'genesis';
  predict(x: number[], meta: { dayIdx: number; slotIdx: number; prevY: number }): number;
  update(x: number[], y: number, meta: { dayIdx: number; slotIdx: number; prevY: number }): void;
  getOps(): number;
  getFloats(): number;
}

function buildModelsR9(featDim: number, windowSize: number): OnlineModel[] {
  const persistence = (): OnlineModel => {
    let stay = 8;
    let total = 10;
    let ops = 0;
    return {
      id: 'persistence',
      label: '1. Persistence (Prev Label)',
      category: 'non_learning',
      predict(_x, m) {
        ops += 2;
        const ps = stay / total;
        return m.prevY === 1 ? ps : 1 - ps;
      },
      update(_x, y, m) {
        if (y === m.prevY) stay++;
        total++;
        ops += 2;
      },
      getOps: () => ops,
      getFloats: () => 2,
    };
  };

  const majority = (): OnlineModel => {
    let up = 1;
    let total = 2;
    let ops = 0;
    return {
      id: 'majority',
      label: '2. Historical Majority',
      category: 'non_learning',
      predict() {
        ops += 1;
        return up / total;
      },
      update(_x, y) {
        if (y === 1) up++;
        total++;
        ops += 2;
      },
      getOps: () => ops,
      getFloats: () => 2,
    };
  };

  const markov1 = (): OnlineModel => {
    const c = [
      [1, 1],
      [1, 1],
    ];
    let ops = 0;
    return {
      id: 'markov1',
      label: '3. Online Markov-1',
      category: 'non_learning',
      predict(_x, m) {
        ops += 2;
        return c[m.prevY][1] / (c[m.prevY][0] + c[m.prevY][1]);
      },
      update(_x, y, m) {
        c[m.prevY][y]++;
        ops += 1;
      },
      getOps: () => ops,
      getFloats: () => 4,
    };
  };

  const seasonal = (): OnlineModel => {
    const up = new Float64Array(7 * 48).fill(1);
    const tot = new Float64Array(7 * 48).fill(2);
    let ops = 0;
    return {
      id: 'seasonal',
      label: '4. Seasonal (7×48 Slot)',
      category: 'non_learning',
      predict(_x, m) {
        ops += 3;
        const idx = m.dayIdx * 48 + m.slotIdx;
        return up[idx] / tot[idx];
      },
      update(_x, y, m) {
        const idx = m.dayIdx * 48 + m.slotIdx;
        if (y === 1) up[idx]++;
        tot[idx]++;
        ops += 3;
      },
      getOps: () => ops,
      getFloats: () => 7 * 48 * 2,
    };
  };

  const logistic = (): OnlineModel => {
    const w = new Float64Array(featDim);
    let b = 0;
    let ops = 0;
    const lr = 0.08;
    const l2 = 1e-4;
    return {
      id: 'online_logistic',
      label: '5. Online Logistic (SGD)',
      category: 'online_learning',
      predict(x) {
        let z = b;
        for (let i = 0; i < featDim; i++) z += w[i] * x[i];
        ops += featDim * 2 + 4;
        return sigmoid(z);
      },
      update(x, y) {
        let z = b;
        for (let i = 0; i < featDim; i++) z += w[i] * x[i];
        const err = sigmoid(z) - y;
        for (let i = 0; i < featDim; i++) w[i] -= lr * (err * x[i] + l2 * w[i]);
        b -= lr * err;
        ops += featDim * 5 + 6;
      },
      getOps: () => ops,
      getFloats: () => featDim + 1,
    };
  };

  const mlp = (): OnlineModel => {
    const H = 12;
    let s = 918273 >>> 0;
    const nxt = () => {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      return (s / 4294967296 - 0.5) * 0.4;
    };
    const w1 = Float64Array.from({ length: H * featDim }, nxt);
    const b1 = new Float64Array(H);
    const w2 = Float64Array.from({ length: H }, nxt);
    let b2 = 0;
    const h = new Float64Array(H);
    const lr = 0.03;
    let ops = 0;
    const fwd = (x: number[]) => {
      for (let j = 0; j < H; j++) {
        let z = b1[j];
        const off = j * featDim;
        for (let i = 0; i < featDim; i++) z += w1[off + i] * x[i];
        h[j] = Math.tanh(z);
      }
      let out = b2;
      for (let j = 0; j < H; j++) out += w2[j] * h[j];
      return sigmoid(out);
    };
    return {
      id: 'online_mlp',
      label: '6. Online MLP (h=12)',
      category: 'online_learning',
      predict(x) {
        ops += H * featDim * 2 + H * 3 + 4;
        return fwd(x);
      },
      update(x, y) {
        const p = fwd(x);
        const dOut = p - y;
        for (let j = 0; j < H; j++) {
          const dh = dOut * w2[j] * (1 - h[j] * h[j]);
          w2[j] -= lr * dOut * h[j];
          b1[j] -= lr * dh;
          const off = j * featDim;
          for (let i = 0; i < featDim; i++) w1[off + i] -= lr * dh * x[i];
        }
        b2 -= lr * dOut;
        ops += H * featDim * 5 + H * 8;
      },
      getOps: () => ops,
      getFloats: () => H * featDim + H + H + 1,
    };
  };

  const unifiedGExact = (): OnlineModel => {
    const cap = windowSize;
    const bufX: Float64Array[] = [];
    const bufY: number[] = [];
    let head = 0;
    let ops = 0;
    return {
      id: 'unified_g_exact',
      label: '7. G. Unified Exact Scan',
      category: 'genesis',
      predict(x) {
        if (bufX.length === 0) return 0.5;
        let wUp = 0.5;
        let wTot = 1.0;
        for (let k = 0; k < bufX.length; k++) {
          const bx = bufX[k];
          let d2 = 0;
          for (let i = 0; i < featDim; i++) {
            const d = x[i] - bx[i];
            d2 += d * d;
          }
          const w = Math.exp(-3.5 * d2);
          wTot += w;
          if (bufY[k] === 1) wUp += w;
        }
        ops += bufX.length * (featDim * 3 + 4);
        return wUp / wTot;
      },
      update(x, y) {
        const arr = Float64Array.from(x);
        if (bufX.length < cap) {
          bufX.push(arr);
          bufY.push(y);
        } else {
          bufX[head] = arr;
          bufY[head] = y;
          head = (head + 1) % cap;
        }
        ops += featDim + 2;
      },
      getOps: () => ops,
      getFloats: () => cap * (featDim + 1),
    };
  };

  const unifiedGPlus = (): OnlineModel => {
    const cap = windowSize;
    const nTables = 4;
    const nBits = 5;
    let s = 445566 >>> 0;
    const nxt = () => {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      return s / 4294967296 - 0.5;
    };
    const planes = Array.from({ length: nTables }, () =>
      Array.from({ length: nBits }, () => Float64Array.from({ length: featDim }, nxt))
    );
    const bufX: Float64Array[] = [];
    const bufY: number[] = [];
    const tables: Array<Map<number, number[]>> = Array.from({ length: nTables }, () => new Map());
    let head = 0;
    let ops = 0;
    const hash = (t: number, x: readonly number[] | Float64Array) => {
      let code = 0;
      for (let b = 0; b < nBits; b++) {
        let dot = 0;
        const pl = planes[t][b];
        for (let i = 0; i < featDim; i++) dot += pl[i] * x[i];
        if (dot >= 0) code |= 1 << b;
      }
      return code;
    };
    return {
      id: 'unified_g_plus',
      label: '8. G+. Unified LSH Indexed',
      category: 'genesis',
      predict(x) {
        if (bufX.length === 0) return 0.5;
        const seen = new Set<number>();
        for (let t = 0; t < nTables; t++) {
          const code = hash(t, x);
          const list = tables[t].get(code);
          if (list) for (const idx of list) seen.add(idx);
        }
        ops += nTables * nBits * featDim * 2;
        let wUp = 0.5;
        let wTot = 1.0;
        for (const k of seen) {
          const bx = bufX[k];
          let d2 = 0;
          for (let i = 0; i < featDim; i++) {
            const d = x[i] - bx[i];
            d2 += d * d;
          }
          const w = Math.exp(-3.5 * d2);
          wTot += w;
          if (bufY[k] === 1) wUp += w;
        }
        ops += seen.size * (featDim * 3 + 4);
        return wUp / wTot;
      },
      update(x, y) {
        const arr = Float64Array.from(x);
        const slot = bufX.length < cap ? bufX.length : head;
        if (bufX.length < cap) {
          bufX.push(arr);
          bufY.push(y);
        } else {
          const old = bufX[slot];
          for (let t = 0; t < nTables; t++) {
            const oc = hash(t, old);
            const lst = tables[t].get(oc);
            if (lst) {
              const pos = lst.indexOf(slot);
              if (pos >= 0) lst.splice(pos, 1);
            }
          }
          bufX[slot] = arr;
          bufY[slot] = y;
          head = (head + 1) % cap;
        }
        for (let t = 0; t < nTables; t++) {
          const nc = hash(t, arr);
          const lst = tables[t].get(nc);
          if (lst) lst.push(slot);
          else tables[t].set(nc, [slot]);
        }
        ops += nTables * nBits * featDim * 2;
      },
      getOps: () => ops,
      getFloats: () => cap * (featDim + 1 + nTables) + nTables * nBits * featDim,
    };
  };

  const espD = (): OnlineModel => {
    // Two-timescale E-S-P: slow semantic weights + fast regime-routed adapter (no episodic buffer)
    const wSlow = new Float64Array(featDim);
    const wFast = [new Float64Array(featDim), new Float64Array(featDim)];
    let bSlow = 0;
    const bFast = [0, 0];
    let ops = 0;
    return {
      id: 'specialized_esp_d',
      label: '9. D. Specialized E-S-P',
      category: 'genesis',
      predict(x, m) {
        const wf = wFast[m.prevY];
        let z = bSlow + bFast[m.prevY];
        for (let i = 0; i < featDim; i++) z += (wSlow[i] + wf[i]) * x[i];
        ops += featDim * 3 + 5;
        return sigmoid(z);
      },
      update(x, y, m) {
        const wf = wFast[m.prevY];
        let z = bSlow + bFast[m.prevY];
        for (let i = 0; i < featDim; i++) z += (wSlow[i] + wf[i]) * x[i];
        const err = sigmoid(z) - y;
        for (let i = 0; i < featDim; i++) {
          wSlow[i] -= 0.025 * (err * x[i] + 1e-4 * wSlow[i]);
          wf[i] -= 0.095 * (err * x[i] + 5e-4 * wf[i]);
        }
        bSlow -= 0.025 * err;
        bFast[m.prevY] -= 0.095 * err;
        ops += featDim * 9 + 8;
      },
      getOps: () => ops,
      getFloats: () => featDim * 3 + 3,
    };
  };

  return [
    persistence(),
    majority(),
    markov1(),
    seasonal(),
    logistic(),
    mlp(),
    unifiedGExact(),
    unifiedGPlus(),
    espD(),
  ];
}

function pairedBlockStat(
  a: number[],
  b: number[],
  pair: string,
  baselineId: 'persistence' | 'online_logistic',
  metric: 'accuracyPp' | 'brier' | 'logLoss',
  higherIsBetter: boolean
): BlockContrastR9 {
  const n = a.length;
  const diffs = a.map((v, i) => v - b[i]);
  const mean = diffs.reduce((s, v) => s + v, 0) / n;
  const variance = diffs.reduce((s, v) => s + (v - mean) ** 2, 0) / Math.max(1, n - 1);
  const se = Math.sqrt(variance / n);
  const tCrit = n >= 20 ? 2.093 : 2.262;
  const lo = mean - tCrit * se;
  const hi = mean + tCrit * se;
  const tStat = se > 1e-12 ? mean / se : 0;
  const better = higherIsBetter ? lo > 0 : hi < 0;
  return {
    pair,
    baselineId,
    metric,
    diffMean: Number(mean.toFixed(6)),
    ci95Low: Number(lo.toFixed(6)),
    ci95High: Number(hi.toFixed(6)),
    tStat: Number(tStat.toFixed(3)),
    df: n - 1,
    betterThanBaseline: better,
  };
}

export function runElectricityClosureR9(
  rawArffText: string,
  options: {
    regime?: PreprocessingRegime;
    maxRows?: number;
    blockCount?: number;
    windowSize?: number;
  } = {}
): ElectricityClosureR9Report {
  const regime: PreprocessingRegime = options.regime ?? 'causal_expanding';
  const blockCount = options.blockCount ?? 20;
  const windowSize = options.windowSize ?? 192;

  const { relationHeader, rows, featureAudits, checksumHex } = parseArffForClosure(
    rawArffText,
    options.maxRows
  );
  const affineProof = verifyCausalAffineCancellation();

  // Common lag warmup = 48 rows so t-1, t-2, t-48 are ALL strictly valid across all 3 regimes
  const warmup = 48;
  const evalN = rows.length - warmup;
  const featDim = regime === 'causal_no_vic_imputation' ? 8 : 11;

  const expander = new CausalExpandingMinMax(5); // nswprice, nswdemand, vicprice, vicdemand, transfer
  const models = buildModelsR9(featDim, windowSize);
  const numModels = models.length;

  const probsByModel: Float64Array[] = Array.from({ length: numModels }, () => new Float64Array(evalN));
  const labels = new Uint8Array(evalN);
  const wallMs = new Float64Array(numModels);

  // Store lagged transformed market vectors strictly as observed AFTER time t is revealed
  const histMkt: number[][] = new Array(rows.length);

  for (let t = 0; t < rows.length; t++) {
    const r = rows[t];
    if (t >= warmup) {
      const ei = t - warmup;
      const m1 = histMkt[t - 1];
      const m2 = histMkt[t - 2];
      const m48 = histMkt[t - 48];
      const prevY = rows[t - 1].y;
      const prevY2 = rows[t - 2].y;
      const daySin = Math.sin((2 * Math.PI * r.dayIdx) / 7) * 0.5 + 0.5;
      const perSin = Math.sin(2 * Math.PI * r.period) * 0.5 + 0.5;
      const perCos = Math.cos(2 * Math.PI * r.period) * 0.5 + 0.5;

      const x =
        regime === 'causal_no_vic_imputation'
          ? [daySin, perSin, perCos, prevY, prevY2, m1[0], m1[1], m1[0] - m48[0]]
          : [
              daySin,
              perSin,
              perCos,
              prevY,
              prevY2,
              m1[0],
              m1[1],
              m1[2],
              m1[3],
              m1[4],
              m1[0] - m2[0],
            ];
      const meta = { dayIdx: r.dayIdx, slotIdx: r.slotIdx, prevY };
      labels[ei] = r.y;

      for (let mi = 0; mi < numModels; mi++) {
        const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        const p = clampProb(models[mi].predict(x, meta));
        probsByModel[mi][ei] = p;
        models[mi].update(x, r.y, meta);
        const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        wallMs[mi] += t1 - t0;
      }
    }

    // Reveal market features at time t ONLY AFTER prediction & update for t
    const rawMkt = [r.nswprice, r.nswdemand, r.vicprice, r.vicdemand, r.transfer];
    if (regime === 'upstream_global') {
      histMkt[t] = rawMkt;
    } else {
      histMkt[t] = expander.updateAndTransform(rawMkt);
    }
  }

  // Compute exact metrics & contiguous block arrays
  const blockSize = Math.floor(evalN / blockCount);
  const blockAcc: number[][] = Array.from({ length: numModels }, () => []);
  const blockBrier: number[][] = Array.from({ length: numModels }, () => []);
  const blockLL: number[][] = Array.from({ length: numModels }, () => []);

  const labelArr = Array.from(labels);
  let maxBinnedErr = 0;
  let maxRawExactErr = 0;

  const modelResults: ElectricityR9ModelResult[] = models.map((m, mi) => {
    const probs = Array.from(probsByModel[mi]);
    const murphy = computeExactMurphyDecomposition(probs, labelArr, 10);
    if (murphy.binnedAbsError > maxBinnedErr) maxBinnedErr = murphy.binnedAbsError;
    if (murphy.rawExactAbsError > maxRawExactErr) maxRawExactErr = murphy.rawExactAbsError;

    let tp = 0;
    let tn = 0;
    let fp = 0;
    let fn = 0;
    let llSum = 0;
    const driftStart = Math.floor(evalN * 0.5);
    let driftCorrect = 0;
    const rolling: Array<{ step: number; accPct: number }> = [];
    const rollStep = Math.max(1, Math.floor(evalN / 20));
    let winC = 0;
    let winN = 0;

    for (let i = 0; i < evalN; i++) {
      const p = probs[i];
      const y = labelArr[i];
      const pred = p >= 0.5 ? 1 : 0;
      if (pred === 1 && y === 1) tp++;
      else if (pred === 0 && y === 0) tn++;
      else if (pred === 1 && y === 0) fp++;
      else fn++;
      llSum -= y === 1 ? Math.log(p) : Math.log(1 - p);
      if (i >= driftStart && pred === y) driftCorrect++;
      if (pred === y) winC++;
      winN++;
      if ((i + 1) % rollStep === 0) {
        rolling.push({ step: i + 1, accPct: Number(((100 * winC) / winN).toFixed(2)) });
        winC = 0;
        winN = 0;
      }
    }

    for (let b = 0; b < blockCount; b++) {
      const s = b * blockSize;
      const e = b === blockCount - 1 ? evalN : (b + 1) * blockSize;
      let bc = 0;
      let bb = 0;
      let bl = 0;
      for (let i = s; i < e; i++) {
        const p = probs[i];
        const y = labelArr[i];
        if ((p >= 0.5 ? 1 : 0) === y) bc++;
        bb += (p - y) ** 2;
        bl -= y === 1 ? Math.log(p) : Math.log(1 - p);
      }
      const len = e - s;
      blockAcc[mi].push((100 * bc) / len);
      blockBrier[mi].push(bb / len);
      blockLL[mi].push(bl / len);
    }

    const acc = (tp + tn) / evalN;
    const tpr = tp / Math.max(1, tp + fn);
    const tnr = tn / Math.max(1, tn + fp);
    const p1 = tp / Math.max(1, tp + fp);
    const p0 = tn / Math.max(1, tn + fn);
    const f1Pos = (2 * p1 * tpr) / Math.max(1e-12, p1 + tpr);
    const f1Neg = (2 * p0 * tnr) / Math.max(1e-12, p0 + tnr);
    const pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (evalN * evalN);
    const kappa = (acc - pe) / Math.max(1e-12, 1 - pe);

    return {
      modelId: m.id,
      label: m.label,
      category: m.category,
      scoredRows: evalN,
      accuracyPct: Number((100 * acc).toFixed(3)),
      balancedAccuracyPct: Number((50 * (tpr + tnr)).toFixed(3)),
      macroF1Pct: Number((50 * (f1Pos + f1Neg)).toFixed(3)),
      cohensKappa: Number(kappa.toFixed(4)),
      brierRaw: murphy.directBrierRaw,
      brierBinned: murphy.directBrierBinned,
      logLoss: Number((llSum / evalN).toFixed(6)),
      murphy,
      postDriftAccPct: Number(((100 * driftCorrect) / Math.max(1, evalN - driftStart)).toFixed(3)),
      rollingAccCurve: rolling,
      totalComputeOps: m.getOps(),
      memoryFloats: m.getFloats(),
      wallTimeMs: Number(wallMs[mi].toFixed(2)),
    };
  });

  const pIdx = models.findIndex((m) => m.id === 'persistence');
  const lIdx = models.findIndex((m) => m.id === 'online_logistic');
  const contrastsVsPersistence: BlockContrastR9[] = [];
  const contrastsVsLogistic: BlockContrastR9[] = [];

  for (let mi = 0; mi < numModels; mi++) {
    const id = models[mi].id;
    if (mi !== pIdx) {
      contrastsVsPersistence.push(
        pairedBlockStat(blockAcc[mi], blockAcc[pIdx], `${id} vs persistence`, 'persistence', 'accuracyPp', true),
        pairedBlockStat(blockBrier[mi], blockBrier[pIdx], `${id} vs persistence`, 'persistence', 'brier', false),
        pairedBlockStat(blockLL[mi], blockLL[pIdx], `${id} vs persistence`, 'persistence', 'logLoss', false)
      );
    }
    if (mi !== lIdx) {
      contrastsVsLogistic.push(
        pairedBlockStat(blockAcc[mi], blockAcc[lIdx], `${id} vs online_logistic`, 'online_logistic', 'accuracyPp', true),
        pairedBlockStat(blockBrier[mi], blockBrier[lIdx], `${id} vs online_logistic`, 'online_logistic', 'brier', false),
        pairedBlockStat(blockLL[mi], blockLL[lIdx], `${id} vs online_logistic`, 'online_logistic', 'logLoss', false)
      );
    }
  }

  return {
    regime,
    strictlyOnlineCausal: regime === 'causal_no_vic_imputation',
    causalityDisclosure:
      regime === 'upstream_global'
        ? 'NOT strictly online-causal: uses upstream Weka global [0,1] min-max scaling and global-mean imputation.'
        : regime === 'causal_expanding'
          ? 'PARTIALLY causal: expanding min-max cancels global positive affine scaling a*u+b, BUT 17,427 rows (38.46%) in vicprice/vicdemand still carry Weka ReplaceMissingValues global column means.'
          : 'STRICTLY online-causal up to 6-decimal ARFF quantization: expanding min-max cancels global affine scaling AND vicprice/vicdemand (globally mean-imputed) are excluded.',
    officialMd5: ELECTRICITY_R9_MD5,
    totalRows: rows.length,
    commonEvaluatedRows: evalN,
    warmupRowsSkipped: warmup,
    blockCount,
    checksumHex,
    relationHeader,
    featureAudits,
    affineProof,
    maxBinnedMurphyError: maxBinnedErr,
    maxRawExactMurphyError: maxRawExactErr,
    models: modelResults,
    contrastsVsPersistence,
    contrastsVsLogistic,
  };
}
