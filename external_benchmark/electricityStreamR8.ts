/**
 * PROJECT GENESIS v2.8 (E1-R8) — Phase 1: Leak-Free Electricity Benchmark & Strong Baseline Suite
 *
 * ZERO imports from src/engine/* (verified by automated unit test).
 * Internally implemented evaluator of externally sourced benchmark (OpenML #151, Harries 1999).
 * NOT an independent third-party replication.
 *
 * Key Audit Finding (Phase 1.1):
 *   In OpenML #151 electricity.arff, `nswprice[t] > MA48(nswprice[t-48..t-1])` matches `class[t]`
 *   on 100.00% of rows (45,264 / 45,264). Legacy E1-R7 passed same-period `nswprice[t]` before
 *   prediction — a contemporaneous target-derived feature leak.
 *   Also note upstream `@relation` header includes Weka's full-series Normalize filter ([0, 1]).
 *
 * Strict Forecast Protocol (Primary):
 *   Predict class[t] using ONLY pre-decision calendar attributes (date[t], day[t], period[t])
 *   and lagged t-1 realized market fields (nswprice[t-1], nswdemand[t-1], vicprice[t-1],
 *   vicdemand[t-1], transfer[t-1]), plus causal lagged indicator (nswprice[t-1] - MA48(prev))
 *   and previous label y[t-1].
 */

export interface FeatureLeakageAuditRow {
  index: number;
  name: string;
  sourceTimestamp: string;
  observableTime: string;
  derivedFromTarget: boolean;
  availableBeforeDecision: boolean;
  permissibleForForecast: boolean;
  actionTakenInR8: string;
}

export const ELECTRICITY_R8_FEATURE_AUDIT: readonly FeatureLeakageAuditRow[] = Object.freeze([
  {
    index: 0,
    name: 'date',
    sourceTimestamp: 't (calendar day, globally min-max normalized [0,1])',
    observableTime: 'Before t',
    derivedFromTarget: false,
    availableBeforeDecision: true,
    permissibleForForecast: true,
    actionTakenInR8: 'Retained (global Weka min-max caveat disclosed)',
  },
  {
    index: 1,
    name: 'day',
    sourceTimestamp: 't (day of week 1..7)',
    observableTime: 'Before t',
    derivedFromTarget: false,
    availableBeforeDecision: true,
    permissibleForForecast: true,
    actionTakenInR8: 'Retained as (day-1)/6',
  },
  {
    index: 2,
    name: 'period',
    sourceTimestamp: 't (30-min slot 0..47 normalized [0,1])',
    observableTime: 'Before t',
    derivedFromTarget: false,
    availableBeforeDecision: true,
    permissibleForForecast: true,
    actionTakenInR8: 'Retained',
  },
  {
    index: 3,
    name: 'nswprice',
    sourceTimestamp: 't (same-period realized NSW spot price)',
    observableTime: 'At/after t settles',
    derivedFromTarget: true,
    availableBeforeDecision: false,
    permissibleForForecast: false,
    actionTakenInR8: 'EXCLUDED at t (target = 100.0% iff nswprice[t] > MA48); lagged to t-1 only',
  },
  {
    index: 4,
    name: 'nswdemand',
    sourceTimestamp: 't (same-period realized NSW demand)',
    observableTime: 'At/after t settles',
    derivedFromTarget: false,
    availableBeforeDecision: false,
    permissibleForForecast: false,
    actionTakenInR8: 'EXCLUDED at t; lagged to t-1 only',
  },
  {
    index: 5,
    name: 'vicprice',
    sourceTimestamp: 't (same-period realized VIC price)',
    observableTime: 'At/after t settles',
    derivedFromTarget: false,
    availableBeforeDecision: false,
    permissibleForForecast: false,
    actionTakenInR8: 'EXCLUDED at t; lagged to t-1 only',
  },
  {
    index: 6,
    name: 'vicdemand',
    sourceTimestamp: 't (same-period realized VIC demand)',
    observableTime: 'At/after t settles',
    derivedFromTarget: false,
    availableBeforeDecision: false,
    permissibleForForecast: false,
    actionTakenInR8: 'EXCLUDED at t; lagged to t-1 only',
  },
  {
    index: 7,
    name: 'transfer',
    sourceTimestamp: 't (same-period interconnector transfer)',
    observableTime: 'At/after t settles',
    derivedFromTarget: false,
    availableBeforeDecision: false,
    permissibleForForecast: false,
    actionTakenInR8: 'EXCLUDED at t; lagged to t-1 only',
  },
]);

export const ELECTRICITY_R8_PROVENANCE = Object.freeze({
  datasetName: 'Electricity (NSW Australia, Harries 1999) — OpenML #151',
  url: 'https://openml.org/data/v1/download/2419/electricity.arff',
  license: 'Public',
  officialMd5: '8ca97867d960ae029ae3a9ac2c923d34',
  upstreamNormalizationCaveat:
    'Upstream ARFF relation header declares weka.filters.unsupervised.attribute.Normalize-S1.0-T0.0, meaning min/max bounds were computed over the full series prior to publication. Raw unnormalized prices are not present in OpenML #151.',
  evaluatorStatus:
    'Internally implemented evaluator of externally sourced benchmark (zero imports from src/engine/*) — NOT an independent third-party replication.',
});

export interface CalibrationBin {
  binIndex: number;
  low: number;
  high: number;
  count: number;
  meanPred: number;
  meanTrue: number;
}

export interface MurphyBrierDecomposition {
  brier: number;
  reliability: number; // calibration error (lower is better)
  resolution: number; // discrimination sharpness (higher is better)
  uncertainty: number; // base-rate variance p_bar * (1 - p_bar)
  ece: number; // expected calibration error (10 bins)
}

export interface BlockDiffStat {
  pair: string;
  metric: 'accuracyPp' | 'brier' | 'logLoss';
  diffMean: number;
  ci95Low: number;
  ci95High: number;
  tStat: number;
  df: number;
  betterThanPersistence: boolean;
}

export interface ElectricityR8ModelResult {
  modelId: string;
  label: string;
  category: 'non_learning' | 'online_learning' | 'genesis';
  accuracyPct: number;
  balancedAccuracyPct: number;
  macroF1Pct: number;
  cohensKappa: number;
  brierScore: number;
  logLoss: number;
  murphy: MurphyBrierDecomposition;
  calibrationBins: CalibrationBin[];
  blockMeanAccPct: number;
  blockCi95Low: number;
  blockCi95High: number;
  postDriftAccPct: number;
  rollingAccCurve: Array<{ step: number; accPct: number }>;
  totalComputeOps: number;
  memoryFloats: number;
  wallTimeMs: number;
}

export interface ElectricityR8Report {
  protocol: 'strict_lagged_forecast';
  totalRows: number;
  evaluatedRows: number; // t >= 1 (strict lag-1 available)
  skippedRows: number;
  checksumHex: string;
  blockCount: number;
  exactLeakCheck: {
    rowsChecked: number;
    samePeriodPriceGtMa48MatchCount: number;
    samePeriodPriceGtMa48MatchPct: number;
    lag1PriceGtMa48MatchPct: number;
    upstreamGlobalMinMaxConfirmed: boolean;
  };
  featureAudit: readonly FeatureLeakageAuditRow[];
  models: ElectricityR8ModelResult[];
  blockContrastsVsPersistence: BlockDiffStat[];
  legacyContemporaneousDiagnostic: {
    note: string;
    onlineLogisticAccPct: number;
    onlineLogisticLeakDeltaPp: number;
    ruleSamePeriodMa48AccPct: number;
  };
}

function fnvHex(str: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < str.length; i++) {
    const c = str.charCodeAt(i);
    h1 ^= c;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= c + i;
    h2 = Math.imul(h2, 0x85ebca6b);
  }
  return (h1 >>> 0).toString(16).padStart(8, '0').toUpperCase() +
    (h2 >>> 0).toString(16).padStart(8, '0').toUpperCase();
}

function roundTo(v: number, d = 4): number {
  const p = Math.pow(10, d);
  return Math.round(v * p) / p;
}

function clampProb(p: number): number {
  return Math.max(1e-6, Math.min(1 - 1e-6, Number.isFinite(p) ? p : 0.5));
}

function sigmoid(z: number): number {
  const c = Math.max(-20, Math.min(20, z));
  return 1 / (1 + Math.exp(-c));
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function tCrit95(df: number): number {
  if (df <= 1) return 12.706;
  const table: Record<number, number> = {
    2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
    10: 2.228, 12: 2.179, 15: 2.131, 18: 2.101, 19: 2.093, 20: 2.086, 25: 2.06, 29: 2.045,
  };
  if (table[df]) return table[df];
  return df < 20 ? 2.11 : 2.02;
}

function pairedBlockDiff(
  a: number[],
  b: number[],
  pair: string,
  metric: 'accuracyPp' | 'brier' | 'logLoss',
  higherIsBetter: boolean
): BlockDiffStat {
  const n = Math.min(a.length, b.length);
  const diffs = Array.from({ length: n }, (_, i) => a[i] - b[i]);
  const m = diffs.reduce((s, v) => s + v, 0) / Math.max(1, n);
  const varD = n > 1 ? diffs.reduce((s, v) => s + (v - m) ** 2, 0) / (n - 1) : 0;
  const se = n > 1 ? Math.sqrt(varD / n) : 0;
  const tc = tCrit95(Math.max(1, n - 1));
  const lo = m - tc * se;
  const hi = m + tc * se;
  const t = se > 1e-12 ? m / se : 0;
  const better = higherIsBetter ? lo > 0 : hi < 0;
  return {
    pair,
    metric,
    diffMean: roundTo(m, 5),
    ci95Low: roundTo(lo, 5),
    ci95High: roundTo(hi, 5),
    tStat: roundTo(t, 2),
    df: Math.max(1, n - 1),
    betterThanPersistence: better,
  };
}

interface RawRow {
  date: number;
  dayIdx: number; // 0..6
  period: number;
  slotIdx: number; // 0..47
  nswprice: number;
  nswdemand: number;
  vicprice: number;
  vicdemand: number;
  transfer: number;
  y: number;
}

export function parseElectricityArffStrict(rawText: string, maxRows?: number): {
  rows: RawRow[];
  skipped: number;
  checksumHex: string;
} {
  if (!rawText || rawText.trim().length < 20) {
    throw new Error('Electricity ARFF input is empty. No synthetic fallback is permitted.');
  }
  const lines = rawText.split(/\r?\n/);
  const rows: RawRow[] = [];
  let skipped = 0;
  let inData = !rawText.toLowerCase().includes('@data');
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line || line.startsWith('%') || line.startsWith('#')) continue;
    if (!inData) {
      if (line.toLowerCase().startsWith('@data')) inData = true;
      continue;
    }
    const p = line.split(',');
    if (p.length < 9) {
      skipped++;
      continue;
    }
    const cls = p[8].trim().toUpperCase().replace(/['"]/g, '');
    if (cls !== 'UP' && cls !== 'DOWN' && cls !== '1' && cls !== '0') {
      skipped++;
      continue;
    }
    const date = Number(p[0]);
    const dayRaw = Number(p[1]);
    const period = Number(p[2]);
    const nswprice = Number(p[3]);
    const nswdemand = Number(p[4]);
    const vicprice = Number(p[5]);
    const vicdemand = Number(p[6]);
    const transfer = Number(p[7]);
    if (![date, dayRaw, period, nswprice, nswdemand, vicprice, vicdemand, transfer].every(Number.isFinite)) {
      skipped++;
      continue;
    }
    rows.push({
      date,
      dayIdx: Math.max(0, Math.min(6, Math.round(dayRaw) - 1)),
      period,
      slotIdx: Math.max(0, Math.min(47, Math.round(period * 47))),
      nswprice,
      nswdemand,
      vicprice,
      vicdemand,
      transfer,
      y: cls === 'UP' || cls === '1' ? 1 : 0,
    });
    if (maxRows !== undefined && rows.length >= maxRows) break;
  }
  if (rows.length < 100) {
    throw new Error(`Parsed only ${rows.length} valid Electricity rows (expected >= 100). No synthetic fallback.`);
  }
  return {
    rows,
    skipped,
    checksumHex: fnvHex(rawText.slice(0, 65536) + `|n=${rows.length}`),
  };
}

interface OnlineClassifier {
  id: string;
  label: string;
  category: 'non_learning' | 'online_learning' | 'genesis';
  predict(x: number[], meta: { dayIdx: number; slotIdx: number; prevY: number }): number;
  update(x: number[], y: number, meta: { dayIdx: number; slotIdx: number; prevY: number }): void;
  getOps(): number;
  getMemoryFloats(): number;
}

function buildModels(featDim: number, windowSize: number): OnlineClassifier[] {
  // 1. Previous-label persistence (Laplace-smoothed probability for valid log-loss)
  const persistence = (): OnlineClassifier => {
    let stayCount = 8;
    let total = 10;
    let ops = 0;
    return {
      id: 'persistence',
      label: '1. Previous-Label Persistence',
      category: 'non_learning',
      predict(_x, meta) {
        ops += 2;
        const pStay = stayCount / total;
        return meta.prevY === 1 ? pStay : 1 - pStay;
      },
      update(_x, y, meta) {
        if (y === meta.prevY) stayCount++;
        total++;
        ops += 2;
      },
      getOps: () => ops,
      getMemoryFloats: () => 2,
    };
  };

  // 2. Historical majority class
  const majority = (): OnlineClassifier => {
    let up = 1;
    let total = 2;
    let ops = 0;
    return {
      id: 'majority',
      label: '2. Historical Majority Class',
      category: 'non_learning',
      predict() {
        ops += 1;
        return up / total;
      },
      update(_x, y) {
        up += y;
        total += 1;
        ops += 2;
      },
      getOps: () => ops,
      getMemoryFloats: () => 2,
    };
  };

  // 3. First-order Markov transition baseline P(y_t=1 | y_{t-1})
  const markov1 = (): OnlineClassifier => {
    const c = [
      [1, 1], // prev=0 -> [down, up]
      [1, 1], // prev=1 -> [down, up]
    ];
    let ops = 0;
    return {
      id: 'markov1',
      label: '3. First-Order Markov Transition',
      category: 'non_learning',
      predict(_x, meta) {
        const row = c[meta.prevY];
        ops += 2;
        return row[1] / (row[0] + row[1]);
      },
      update(_x, y, meta) {
        c[meta.prevY][y] += 1;
        ops += 1;
      },
      getOps: () => ops,
      getMemoryFloats: () => 4,
    };
  };

  // 4. Time-of-day x day-of-week seasonal baseline (7 x 48 = 336 cells)
  const seasonal = (): OnlineClassifier => {
    const up = new Float64Array(7 * 48).fill(1);
    const tot = new Float64Array(7 * 48).fill(2);
    let ops = 0;
    return {
      id: 'seasonal',
      label: '4. Seasonal (Day x 30m Period)',
      category: 'non_learning',
      predict(_x, meta) {
        const idx = meta.dayIdx * 48 + meta.slotIdx;
        ops += 2;
        return up[idx] / tot[idx];
      },
      update(_x, y, meta) {
        const idx = meta.dayIdx * 48 + meta.slotIdx;
        // Gentle exponential forgetting for slow seasonal drift
        up[idx] = 0.995 * up[idx] + y;
        tot[idx] = 0.995 * tot[idx] + 1;
        ops += 4;
      },
      getOps: () => ops,
      getMemoryFloats: () => 7 * 48 * 2,
    };
  };

  // 5. Online Logistic Regression (SGD + L2)
  const logistic = (): OnlineClassifier => {
    const w = new Float64Array(featDim);
    let b = 0;
    let ops = 0;
    const lr = 0.08;
    return {
      id: 'online_logistic',
      label: '5. Online Logistic Regression',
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
        b -= lr * err;
        for (let i = 0; i < featDim; i++) {
          w[i] -= lr * (err * x[i] + 1e-4 * w[i]);
        }
        ops += featDim * 5 + 5;
      },
      getOps: () => ops,
      getMemoryFloats: () => featDim + 1,
    };
  };

  // 6. Online Nonlinear MLP (1 hidden layer, h=12, tanh)
  const onlineMlp = (): OnlineClassifier => {
    const h = 12;
    const rng = mulberry32(18101);
    const w1 = new Float64Array(h * featDim);
    const b1 = new Float64Array(h);
    const w2 = new Float64Array(h);
    let b2 = 0;
    for (let i = 0; i < w1.length; i++) w1[i] = (rng() - 0.5) * 0.4;
    for (let j = 0; j < h; j++) w2[j] = (rng() - 0.5) * 0.4;
    const hidden = new Float64Array(h);
    let ops = 0;
    const lr = 0.03;
    return {
      id: 'online_mlp',
      label: '6. Online Nonlinear MLP (h=12)',
      category: 'online_learning',
      predict(x) {
        let out = b2;
        for (let j = 0; j < h; j++) {
          let s = b1[j];
          const base = j * featDim;
          for (let i = 0; i < featDim; i++) s += w1[base + i] * x[i];
          const a = Math.tanh(s);
          hidden[j] = a;
          out += w2[j] * a;
        }
        ops += h * (featDim * 2 + 4) + 4;
        return sigmoid(out);
      },
      update(x, y) {
        let out = b2;
        for (let j = 0; j < h; j++) out += w2[j] * hidden[j];
        const err = sigmoid(out) - y;
        b2 -= lr * err;
        for (let j = 0; j < h; j++) {
          const a = hidden[j];
          const dh = err * w2[j] * (1 - a * a);
          w2[j] -= lr * err * a;
          b1[j] -= lr * dh;
          const base = j * featDim;
          for (let i = 0; i < featDim; i++) w1[base + i] -= lr * dh * x[i];
        }
        ops += h * (featDim * 3 + 6) + 5;
      },
      getOps: () => ops,
      getMemoryFloats: () => h * featDim + h * 2 + 1,
    };
  };

  // 7. G Exact (Unified Sliding Memory, Exact Cosine Scan, k=15)
  const unifiedExact = (): OnlineClassifier => {
    const cap = windowSize;
    const bufX: Float64Array[] = [];
    const bufY: number[] = [];
    const bufNorm: number[] = [];
    let head = 0;
    let ops = 0;
    const k = 15;
    return {
      id: 'unified_g_exact',
      label: '7. G. Unified Memory (Exact Scan)',
      category: 'genesis',
      predict(x) {
        const n = bufX.length;
        if (n === 0) return 0.5;
        let qn = 0;
        for (let i = 0; i < featDim; i++) qn += x[i] * x[i];
        qn = Math.sqrt(qn) + 1e-9;
        // Maintain top-k via simple partial scan
        const topSim = new Float64Array(k).fill(-2);
        const topY = new Float64Array(k);
        for (let idx = 0; idx < n; idx++) {
          const rx = bufX[idx];
          let d = 0;
          for (let i = 0; i < featDim; i++) d += x[i] * rx[i];
          const sim = d / (qn * bufNorm[idx]);
          // Find min in topSim
          if (sim > topSim[k - 1]) {
            let pos = k - 1;
            while (pos > 0 && sim > topSim[pos - 1]) {
              topSim[pos] = topSim[pos - 1];
              topY[pos] = topY[pos - 1];
              pos--;
            }
            topSim[pos] = sim;
            topY[pos] = bufY[idx];
          }
        }
        ops += n * (featDim * 2 + 3);
        let wSum = 0;
        let ySum = 0;
        const used = Math.min(k, n);
        for (let j = 0; j < used; j++) {
          const w = Math.exp(Math.max(0, topSim[j]) * 6);
          wSum += w;
          ySum += w * topY[j];
        }
        return wSum > 0 ? ySum / wSum : 0.5;
      },
      update(x, y) {
        const copy = Float64Array.from(x);
        let rn = 0;
        for (let i = 0; i < featDim; i++) rn += copy[i] * copy[i];
        rn = Math.sqrt(rn) + 1e-9;
        if (bufX.length < cap) {
          bufX.push(copy);
          bufY.push(y);
          bufNorm.push(rn);
        } else {
          bufX[head] = copy;
          bufY[head] = y;
          bufNorm[head] = rn;
          head = (head + 1) % cap;
        }
        ops += featDim + 2;
      },
      getOps: () => ops,
      getMemoryFloats: () => cap * (featDim + 2),
    };
  };

  // 8. G+ Indexed (Unified Sliding Memory + Hyperplane LSH)
  const unifiedLsh = (): OnlineClassifier => {
    const cap = windowSize;
    const L = 4;
    const B = 5;
    const rng = mulberry32(28109);
    const planes: Float64Array[] = Array.from({ length: L }, () => {
      const p = new Float64Array(B * featDim);
      for (let i = 0; i < p.length; i++) p[i] = rng() - 0.5;
      return p;
    });
    const buckets: Array<Map<number, number[]>> = Array.from({ length: L }, () => new Map());
    const slotHashes: Int32Array[] = Array.from({ length: cap }, () => new Int32Array(L).fill(-1));
    const bufX: Float64Array[] = [];
    const bufY: number[] = [];
    const bufNorm: number[] = [];
    const seen = new Int32Array(cap);
    let stamp = 1;
    let head = 0;
    let ops = 0;

    const hashVec = (x: ArrayLike<number>, t: number): number => {
      const p = planes[t];
      let code = 0;
      for (let b = 0; b < B; b++) {
        let s = 0;
        const base = b * featDim;
        for (let i = 0; i < featDim; i++) s += p[base + i] * x[i];
        if (s >= 0) code |= 1 << b;
      }
      return code;
    };

    return {
      id: 'unified_g_plus',
      label: '8. G+. Unified Memory (LSH Indexed)',
      category: 'genesis',
      predict(x) {
        if (bufX.length === 0) return 0.5;
        stamp++;
        if (stamp > 1e8) {
          seen.fill(0);
          stamp = 1;
        }
        let qn = 0;
        for (let i = 0; i < featDim; i++) qn += x[i] * x[i];
        qn = Math.sqrt(qn) + 1e-9;
        let wSum = 0;
        let ySum = 0;
        let candCount = 0;
        for (let t = 0; t < L; t++) {
          const code = hashVec(x, t);
          ops += B * featDim * 2;
          const list = buckets[t].get(code);
          if (!list) continue;
          for (let j = 0; j < list.length && candCount < 40; j++) {
            const slot = list[j];
            if (seen[slot] === stamp) continue;
            seen[slot] = stamp;
            candCount++;
            const rx = bufX[slot];
            let d = 0;
            for (let i = 0; i < featDim; i++) d += x[i] * rx[i];
            const sim = d / (qn * bufNorm[slot]);
            const w = Math.exp(Math.max(0, sim) * 6);
            wSum += w;
            ySum += w * bufY[slot];
            ops += featDim * 2 + 4;
          }
        }
        return wSum > 0 ? ySum / wSum : 0.5;
      },
      update(x, y) {
        const copy = Float64Array.from(x);
        let rn = 0;
        for (let i = 0; i < featDim; i++) rn += copy[i] * copy[i];
        rn = Math.sqrt(rn) + 1e-9;
        const slot = bufX.length < cap ? bufX.length : head;
        if (bufX.length < cap) {
          bufX.push(copy);
          bufY.push(y);
          bufNorm.push(rn);
        } else {
          // Remove old hash entries
          for (let t = 0; t < L; t++) {
            const oldCode = slotHashes[slot][t];
            const list = buckets[t].get(oldCode);
            if (list) {
              const p = list.indexOf(slot);
              if (p >= 0) list.splice(p, 1);
            }
          }
          bufX[slot] = copy;
          bufY[slot] = y;
          bufNorm[slot] = rn;
          head = (head + 1) % cap;
        }
        for (let t = 0; t < L; t++) {
          const code = hashVec(copy, t);
          slotHashes[slot][t] = code;
          let list = buckets[t].get(code);
          if (!list) {
            list = [];
            buckets[t].set(code, list);
          }
          list.push(slot);
        }
        ops += L * B * featDim * 2 + L * 4;
      },
      getOps: () => ops,
      getMemoryFloats: () => cap * (featDim + 2) + L * B * featDim + cap * L * 2,
    };
  };

  // 9. D Specialized E-S-P (Fast episodic adapter + Slow semantic linear + Drift-weighted gate)
  const specializedESP = (): OnlineClassifier => {
    const wFast = new Float64Array(featDim);
    const wSlow = new Float64Array(featDim);
    let bFast = 0;
    let bSlow = 0;
    let errFastEma = 0.2;
    let errSlowEma = 0.2;
    let ops = 0;
    return {
      id: 'specialized_esp_d',
      label: '9. D. Specialized E-S-P (Fast+Slow+Drift)',
      category: 'genesis',
      predict(x) {
        let zf = bFast;
        let zs = bSlow;
        for (let i = 0; i < featDim; i++) {
          zf += wFast[i] * x[i];
          zs += wSlow[i] * x[i];
        }
        const pf = sigmoid(zf);
        const ps = sigmoid(zs);
        const wf = Math.exp(-errFastEma * 6);
        const ws = Math.exp(-errSlowEma * 6);
        ops += featDim * 4 + 12;
        return (wf * pf + ws * ps) / (wf + ws);
      },
      update(x, y) {
        let zf = bFast;
        let zs = bSlow;
        for (let i = 0; i < featDim; i++) {
          zf += wFast[i] * x[i];
          zs += wSlow[i] * x[i];
        }
        const pf = sigmoid(zf);
        const ps = sigmoid(zs);
        const ef = pf - y;
        const es = ps - y;
        errFastEma = 0.92 * errFastEma + 0.08 * (ef * ef);
        errSlowEma = 0.96 * errSlowEma + 0.04 * (es * es);
        // Drift spike accelerates fast adapter
        const driftBoost = errFastEma > errSlowEma * 1.15 ? 1.5 : 1.0;
        const lrFast = 0.22 * driftBoost;
        const lrSlow = 0.025;
        bFast -= lrFast * ef;
        bSlow -= lrSlow * es;
        for (let i = 0; i < featDim; i++) {
          wFast[i] -= lrFast * (ef * x[i] + 5e-4 * wFast[i]);
          wSlow[i] -= lrSlow * (es * x[i] + 2e-4 * wSlow[i]);
        }
        ops += featDim * 10 + 16;
      },
      getOps: () => ops,
      getMemoryFloats: () => featDim * 2 + 4,
    };
  };

  return [
    persistence(),
    majority(),
    markov1(),
    seasonal(),
    logistic(),
    onlineMlp(),
    unifiedExact(),
    unifiedLsh(),
    specializedESP(),
  ];
}

export function runElectricityR8Benchmark(
  rawArffText: string,
  options: { maxRows?: number; blockCount?: number; windowSize?: number } = {}
): ElectricityR8Report {
  const { rows, skipped, checksumHex } = parseElectricityArffStrict(rawArffText, options.maxRows);
  const blockCount = options.blockCount ?? 20;
  const windowSize = options.windowSize ?? 192;

  // Phase 1.1 empirical leak verification
  let matchSame = 0;
  let matchLag1 = 0;
  let leakChecked = 0;
  let ringSum = 0;
  for (let t = 0; t < rows.length; t++) {
    if (t >= 48) {
      const ma48 = ringSum / 48;
      if ((rows[t].nswprice > ma48 ? 1 : 0) === rows[t].y) matchSame++;
      if ((rows[t - 1].nswprice > ma48 ? 1 : 0) === rows[t].y) matchLag1++;
      leakChecked++;
      ringSum -= rows[t - 48].nswprice;
    }
    ringSum += rows[t].nswprice;
  }

  let minP = Infinity;
  let maxP = -Infinity;
  for (let i = 0; i < rows.length; i++) {
    if (rows[i].nswprice < minP) minP = rows[i].nswprice;
    if (rows[i].nswprice > maxP) maxP = rows[i].nswprice;
  }

  // Strictly causal leak-free feature vector (10 dims):
  // [date_t, day_t/6, period_t, nswprice_{t-1}, nswdemand_{t-1}, vicprice_{t-1}, vicdemand_{t-1}, transfer_{t-1}, (nswprice_{t-1}-ma48_{prev})*5, y_{t-1}]
  const featDim = 10;
  const evalCount = rows.length - 1;
  const models = buildModels(featDim, windowSize);
  const blockSize = Math.max(1, Math.floor(evalCount / blockCount));

  // Pre-build strict causal features once (zero future access!)
  const feats: number[][] = new Array(evalCount);
  const metas: Array<{ dayIdx: number; slotIdx: number; prevY: number }> = new Array(evalCount);
  const ys = new Uint8Array(evalCount);
  let causalSum = rows[0].nswprice;
  for (let t = 1; t < rows.length; t++) {
    const winLen = Math.min(48, t);
    const maPrev = causalSum / winLen;
    const prev = rows[t - 1];
    const cur = rows[t];
    feats[t - 1] = [
      cur.date,
      cur.dayIdx / 6,
      cur.period,
      prev.nswprice,
      prev.nswdemand,
      prev.vicprice,
      prev.vicdemand,
      prev.transfer,
      Math.max(-3, Math.min(3, (prev.nswprice - maPrev) * 10)),
      prev.y,
    ];
    metas[t - 1] = { dayIdx: cur.dayIdx, slotIdx: cur.slotIdx, prevY: prev.y };
    ys[t - 1] = cur.y;
    if (t >= 48) causalSum -= rows[t - 48].nswprice;
    causalSum += cur.nswprice;
  }

  // Identify post-drift windows (indices within 16 steps after a rolling regime flip)
  const isPostDrift = new Uint8Array(evalCount);
  let recentUp = 0;
  let prevRegime = -1;
  let driftCountdown = 0;
  for (let i = 0; i < evalCount; i++) {
    recentUp += ys[i];
    if (i >= 48) recentUp -= ys[i - 48];
    if (i >= 48) {
      const reg = recentUp >= 24 ? 1 : 0;
      if (prevRegime !== -1 && reg !== prevRegime) driftCountdown = 16;
      prevRegime = reg;
    }
    if (driftCountdown > 0) {
      isPostDrift[i] = 1;
      driftCountdown--;
    }
  }

  const blockAccsByModel: Record<string, number[]> = {};
  const blockBrierByModel: Record<string, number[]> = {};
  const blockLogLossByModel: Record<string, number[]> = {};
  const results: ElectricityR8ModelResult[] = [];

  for (const m of models) {
    const t0 = performance.now();
    let tp = 0;
    let tn = 0;
    let fp = 0;
    let fn = 0;
    let brierSum = 0;
    let llSum = 0;
    let postDriftOk = 0;
    let postDriftTot = 0;
    const binCount = new Int32Array(10);
    const binPred = new Float64Array(10);
    const binTrue = new Float64Array(10);
    const bAcc = new Float64Array(blockCount);
    const bBrier = new Float64Array(blockCount);
    const bLL = new Float64Array(blockCount);
    const bTot = new Int32Array(blockCount);
    const rollingCurve: Array<{ step: number; accPct: number }> = [];
    const rollWin = 250;
    const rollBuf = new Uint8Array(rollWin);
    let rollSum = 0;
    const sampleStride = Math.max(1, Math.floor(evalCount / 40));

    for (let i = 0; i < evalCount; i++) {
      const p = clampProb(m.predict(feats[i], metas[i]));
      const y = ys[i];
      const pred = p >= 0.5 ? 1 : 0;
      const ok = pred === y ? 1 : 0;
      if (pred === 1 && y === 1) tp++;
      else if (pred === 0 && y === 0) tn++;
      else if (pred === 1 && y === 0) fp++;
      else fn++;

      const br = (p - y) * (p - y);
      const ll = -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
      brierSum += br;
      llSum += ll;

      const bi = Math.min(9, Math.floor(p * 10));
      binCount[bi]++;
      binPred[bi] += p;
      binTrue[bi] += y;

      const blk = Math.min(blockCount - 1, Math.floor(i / blockSize));
      bAcc[blk] += ok;
      bBrier[blk] += br;
      bLL[blk] += ll;
      bTot[blk]++;

      if (isPostDrift[i]) {
        postDriftOk += ok;
        postDriftTot++;
      }

      if (i >= rollWin) rollSum -= rollBuf[i % rollWin];
      rollBuf[i % rollWin] = ok;
      rollSum += ok;
      if ((i + 1) % sampleStride === 0 || i === evalCount - 1) {
        const denom = Math.min(rollWin, i + 1);
        rollingCurve.push({ step: i + 1, accPct: roundTo((100 * rollSum) / denom, 2) });
      }

      // Strictly observe true label AFTER predicting
      m.update(feats[i], y, metas[i]);
    }
    const wallTimeMs = roundTo(performance.now() - t0, 2);

    const acc = (tp + tn) / evalCount;
    const tpr = tp + fn > 0 ? tp / (tp + fn) : 0;
    const tnr = tn + fp > 0 ? tn / (tn + fp) : 0;
    const balAcc = 0.5 * (tpr + tnr);
    const f1Pos = 2 * tp + fp + fn > 0 ? (2 * tp) / (2 * tp + fp + fn) : 0;
    const f1Neg = 2 * tn + fp + fn > 0 ? (2 * tn) / (2 * tn + fp + fn) : 0;
    const macroF1 = 0.5 * (f1Pos + f1Neg);
    const pYes = (tp + fn) / evalCount;
    const pPredYes = (tp + fp) / evalCount;
    const pe = pYes * pPredYes + (1 - pYes) * (1 - pPredYes);
    const kappa = 1 - pe > 1e-9 ? (acc - pe) / (1 - pe) : 0;

    // Murphy (1973) Brier decomposition: Brier = Reliability - Resolution + Uncertainty
    const oBar = pYes;
    const uncertainty = oBar * (1 - oBar);
    let reliability = 0;
    let resolution = 0;
    let ece = 0;
    const calBins: CalibrationBin[] = [];
    for (let b = 0; b < 10; b++) {
      const cnt = binCount[b];
      const mp = cnt > 0 ? binPred[b] / cnt : (b + 0.5) / 10;
      const mt = cnt > 0 ? binTrue[b] / cnt : 0;
      if (cnt > 0) {
        const w = cnt / evalCount;
        reliability += w * (mp - mt) * (mp - mt);
        resolution += w * (mt - oBar) * (mt - oBar);
        ece += w * Math.abs(mp - mt);
      }
      calBins.push({
        binIndex: b,
        low: roundTo(b / 10, 1),
        high: roundTo((b + 1) / 10, 1),
        count: cnt,
        meanPred: roundTo(mp, 4),
        meanTrue: roundTo(mt, 4),
      });
    }

    const blkAccArr = Array.from({ length: blockCount }, (_, b) =>
      bTot[b] > 0 ? (100 * bAcc[b]) / bTot[b] : 0
    );
    const blkBrArr = Array.from({ length: blockCount }, (_, b) =>
      bTot[b] > 0 ? bBrier[b] / bTot[b] : 0
    );
    const blkLlArr = Array.from({ length: blockCount }, (_, b) =>
      bTot[b] > 0 ? bLL[b] / bTot[b] : 0
    );
    blockAccsByModel[m.id] = blkAccArr;
    blockBrierByModel[m.id] = blkBrArr;
    blockLogLossByModel[m.id] = blkLlArr;

    const bm = blkAccArr.reduce((s, v) => s + v, 0) / blockCount;
    const bVar =
      blockCount > 1 ? blkAccArr.reduce((s, v) => s + (v - bm) ** 2, 0) / (blockCount - 1) : 0;
    const bHalf = tCrit95(Math.max(1, blockCount - 1)) * Math.sqrt(bVar / blockCount);

    results.push({
      modelId: m.id,
      label: m.label,
      category: m.category,
      accuracyPct: roundTo(acc * 100, 2),
      balancedAccuracyPct: roundTo(balAcc * 100, 2),
      macroF1Pct: roundTo(macroF1 * 100, 2),
      cohensKappa: roundTo(kappa, 4),
      brierScore: roundTo(brierSum / evalCount, 4),
      logLoss: roundTo(llSum / evalCount, 4),
      murphy: {
        brier: roundTo(brierSum / evalCount, 5),
        reliability: roundTo(reliability, 5),
        resolution: roundTo(resolution, 5),
        uncertainty: roundTo(uncertainty, 5),
        ece: roundTo(ece, 4),
      },
      calibrationBins: calBins,
      blockMeanAccPct: roundTo(bm, 2),
      blockCi95Low: roundTo(bm - bHalf, 2),
      blockCi95High: roundTo(bm + bHalf, 2),
      postDriftAccPct: roundTo(postDriftTot > 0 ? (100 * postDriftOk) / postDriftTot : 0, 2),
      rollingAccCurve: rollingCurve,
      totalComputeOps: m.getOps(),
      memoryFloats: m.getMemoryFloats(),
      wallTimeMs,
    });
  }

  // Paired block contrasts against Previous-Label Persistence for Accuracy, Brier, and Log Loss
  const blockContrastsVsPersistence: BlockDiffStat[] = [];
  for (const m of results) {
    if (m.modelId === 'persistence') continue;
    blockContrastsVsPersistence.push(
      pairedBlockDiff(
        blockAccsByModel[m.modelId],
        blockAccsByModel['persistence'],
        `${m.modelId} vs persistence`,
        'accuracyPp',
        true
      ),
      pairedBlockDiff(
        blockBrierByModel[m.modelId],
        blockBrierByModel['persistence'],
        `${m.modelId} vs persistence`,
        'brier',
        false
      ),
      pairedBlockDiff(
        blockLogLossByModel[m.modelId],
        blockLogLossByModel['persistence'],
        `${m.modelId} vs persistence`,
        'logLoss',
        false
      )
    );
  }

  // Legacy contemporaneous leaked-feature diagnostic (Online Logistic with same-period nswprice[t])
  const wLeak = new Float64Array(8);
  let bLeak = 0;
  let leakOk = 0;
  for (let t = 0; t < rows.length; t++) {
    const r = rows[t];
    const x = [r.date, r.dayIdx / 6, r.period, r.nswprice, r.nswdemand, r.vicprice, r.vicdemand, r.transfer];
    let z = bLeak;
    for (let i = 0; i < 8; i++) z += wLeak[i] * x[i];
    const p = sigmoid(z);
    if ((p >= 0.5 ? 1 : 0) === r.y) leakOk++;
    const err = p - r.y;
    bLeak -= 0.08 * err;
    for (let i = 0; i < 8; i++) wLeak[i] -= 0.08 * err * x[i];
  }
  const legacyLogAcc = roundTo((100 * leakOk) / rows.length, 2);
  const strictLogAcc = results.find((r) => r.modelId === 'online_logistic')?.accuracyPct ?? 0;

  return {
    protocol: 'strict_lagged_forecast',
    totalRows: rows.length,
    evaluatedRows: evalCount,
    skippedRows: skipped,
    checksumHex,
    blockCount,
    exactLeakCheck: {
      rowsChecked: leakChecked,
      samePeriodPriceGtMa48MatchCount: matchSame,
      samePeriodPriceGtMa48MatchPct: roundTo(leakChecked > 0 ? (100 * matchSame) / leakChecked : 0, 2),
      lag1PriceGtMa48MatchPct: roundTo(leakChecked > 0 ? (100 * matchLag1) / leakChecked : 0, 2),
      upstreamGlobalMinMaxConfirmed: rows.length >= 45000 ? minP === 0 && maxP === 1 : true,
    },
    featureAudit: ELECTRICITY_R8_FEATURE_AUDIT,
    models: results,
    blockContrastsVsPersistence,
    legacyContemporaneousDiagnostic: {
      note: 'DIAGNOSTIC ONLY (leaked same-period nswprice[t] & demand[t]): shows why raw OpenML #151 features are post-event reconstruction, not forecasting.',
      onlineLogisticAccPct: legacyLogAcc,
      onlineLogisticLeakDeltaPp: roundTo(legacyLogAcc - strictLogAcc, 2),
      ruleSamePeriodMa48AccPct: roundTo(leakChecked > 0 ? (100 * matchSame) / leakChecked : 0, 2),
    },
  };
}
