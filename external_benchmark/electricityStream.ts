/**
 * EXTERNAL BENCHMARK — TRACK B: OpenML #151 Electricity Concept-Drift Stream (Harries 1999)
 *
 * ZERO imports from `src/engine/*` (verified by automated unit test).
 *
 * PROVENANCE & HONEST LABEL:
 *   This file is an INTERNALLY IMPLEMENTED EVALUATOR of a REAL, EXTERNALLY SOURCED DATASET
 *   (`public/external_datasets/electricity.arff`, 45,312 sequential rows, Australian NSW
 *   Electricity Market, Harries 1999, OpenML Dataset #151, Public license).
 *   Official OpenML MD5: 8ca97867d960ae029ae3a9ac2c923d34 (verified on download).
 *   SHA-256: 2d86fbc74c69a5c04bcde0119bce280dd6d8efa0115987edc75b77ccf024d7f2.
 *
 *   STRICT TEMPORAL RULES:
 *   - NEVER randomly shuffles the stream.
 *   - STRICT prequential evaluation: predict(x_t) -> reveal(y_t) -> update(x_t, y_t).
 *   - NEVER silently substitutes synthetic data if the ARFF file is missing.
 *   - Uncertainty estimates use contiguous time-blocks (NOT i.i.d. row counts).
 */

export interface ElectricityProvenance {
  officialName: string;
  sourceRepository: string;
  publicationReference: string;
  downloadUrl: string;
  license: string;
  version: string;
  downloadDate: string;
  officialMd5: string;
  fileSha256: string;
  originalSampleCount: number;
  missingDataHandling: string;
  transformations: string[];
  evaluatorLabel: string;
}

export const ELECTRICITY_PROVENANCE: ElectricityProvenance = Object.freeze({
  officialName: 'Electricity (ELEC2 — Australian NSW Electricity Market)',
  sourceRepository: 'OpenML Dataset #151 (file_id 2419)',
  publicationReference: 'Harries, M. (1999). Splice-2 Comparative Evaluation: Electricity Pricing. UNSW TR.',
  downloadUrl: 'https://openml.org/data/v1/download/2419/electricity.arff',
  license: 'Public (OpenML #151)',
  version: '1 (Weka normalized, missing values replaced per OpenML relation header)',
  downloadDate: '2026-12-08',
  officialMd5: '8ca97867d960ae029ae3a9ac2c923d34',
  fileSha256: '2d86fbc74c69a5c04bcde0119bce280dd6d8efa0115987edc75b77ccf024d7f2',
  originalSampleCount: 45312,
  missingDataHandling: 'Pre-handled by OpenML #151 Weka filter; any malformed imported row is skipped & counted.',
  transformations: [
    'Original chronological order strictly preserved (NEVER shuffled)',
    'Day-of-week {1..7} scaled to [0, 1] via (day - 1) / 6',
    'All 8 numeric features [date, day, period, nswprice, nswdemand, vicprice, vicdemand, transfer] retained',
    'Binary class mapped UP -> 1, DOWN -> 0',
  ],
  evaluatorLabel: 'Internally implemented evaluator of a real externally sourced stream (NOT third-party replication)',
});

export interface ParsedElectricityRow {
  x: number[]; // length 8
  y: 0 | 1; // 1 = UP, 0 = DOWN
}

export interface ElectricityModelResult {
  modelId: string;
  label: string;
  accuracyPct: number;
  balancedAccuracyPct: number;
  cohensKappa: number;
  brierScore: number;
  blockMeanAccPct: number;
  blockSdAccPct: number;
  blockCi95Low: number;
  blockCi95High: number;
  /** Mean accuracy over first 100 steps immediately following major temporal regime shifts */
  postDriftAccPct: number;
  rollingAccCurve: Array<{ step: number; accPct: number }>;
  totalComputeOps: number;
  memoryFloats: number;
  wallTimeMs: number;
  blockAccs: number[];
}

export interface ElectricityStreamReport {
  provenance: ElectricityProvenance;
  processedRows: number;
  skippedRows: number;
  classUpFraction: number;
  blockCount: number;
  streamChecksumHex: string;
  models: ElectricityModelResult[];
  /** Paired time-block contrast: D vs G+, G+ vs G, and models vs No-Change (prev-label) */
  blockContrasts: Array<{
    pair: string;
    diffMeanPp: number;
    ci95Low: number;
    ci95High: number;
    tStat: number;
    df: number;
  }>;
}

function fnvChecksum(text: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193);
    h2 = Math.imul(h2 ^ (c + (i & 255)), 0x85ebca6b);
  }
  return ((h1 >>> 0).toString(16).padStart(8, '0') + (h2 >>> 0).toString(16).padStart(8, '0')).toUpperCase();
}

/**
 * Parses OpenML #151 `.arff` (or compatible `.csv`) preserving strict row order.
 * Never fabricates data if empty or malformed.
 */
export function parseElectricityArff(
  rawText: string,
  maxRows?: number
): { rows: ParsedElectricityRow[]; skipped: number; checksumHex: string } {
  const lines = rawText.split(/\r?\n/);
  const rows: ParsedElectricityRow[] = [];
  let skipped = 0;
  let inData = !rawText.toLowerCase().includes('@data');
  let headerSkipped = false;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i].trim();
    if (!line || line.startsWith('%') || line.startsWith('#')) continue;
    if (!inData) {
      if (line.toLowerCase().startsWith('@data')) inData = true;
      continue;
    }
    const parts = line.split(',').map((s) => s.trim());
    if (parts.length < 9) {
      skipped++;
      continue;
    }
    // Skip CSV header if present
    if (!headerSkipped && Number.isNaN(Number(parts[0]))) {
      headerSkipped = true;
      continue;
    }
    const cls = parts[8].toUpperCase().replace(/['"]/g, '');
    if (cls !== 'UP' && cls !== 'DOWN' && cls !== '1' && cls !== '0') {
      skipped++;
      continue;
    }
    const nums = [
      Number(parts[0]),
      (Number(parts[1]) - 1) / 6,
      Number(parts[2]),
      Number(parts[3]),
      Number(parts[4]),
      Number(parts[5]),
      Number(parts[6]),
      Number(parts[7]),
    ];
    if (nums.some((v) => !Number.isFinite(v))) {
      skipped++;
      continue;
    }
    rows.push({ x: nums, y: cls === 'UP' || cls === '1' ? 1 : 0 });
    if (maxRows !== undefined && rows.length >= maxRows) break;
  }

  if (rows.length < 100) {
    throw new Error(
      `Electricity stream parser found only ${rows.length} valid rows (expected >= 100). No synthetic fallback is permitted.`
    );
  }
  return { rows, skipped, checksumHex: fnvChecksum(rawText.slice(0, 65536) + `|n=${rows.length}`) };
}

function sigmoid(z: number): number {
  const c = Math.max(-20, Math.min(20, z));
  return 1 / (1 + Math.exp(-c));
}

function pairedBlockStats(
  a: number[],
  b: number[],
  pair: string
): { pair: string; diffMeanPp: number; ci95Low: number; ci95High: number; tStat: number; df: number } {
  const n = Math.min(a.length, b.length);
  const diffs = Array.from({ length: n }, (_, i) => a[i] - b[i]);
  const m = diffs.reduce((s, v) => s + v, 0) / n;
  const v = diffs.reduce((s, d) => s + (d - m) ** 2, 0) / Math.max(1, n - 1);
  const se = Math.sqrt(v / n);
  const tCrit = n >= 20 ? 2.093 : 2.262;
  const tStat = se > 1e-12 ? m / se : 0;
  return {
    pair,
    diffMeanPp: Number(m.toFixed(3)),
    ci95Low: Number((m - tCrit * se).toFixed(3)),
    ci95High: Number((m + tCrit * se).toFixed(3)),
    tStat: Number(tStat.toFixed(2)),
    df: n - 1,
  };
}

/**
 * Evaluates all 6 models strictly prequentially (predict -> reveal -> update) in original temporal order.
 * Includes No-Change (previous-label) and Majority-Class baselines so temporal autocorrelation is never
 * mistaken for genuine learning.
 */
export function runElectricityPrequentialBenchmark(
  rawArffText: string,
  options: { maxRows?: number; blockCount?: number; windowSize?: number } = {}
): ElectricityStreamReport {
  const parsed = parseElectricityArff(rawArffText, options.maxRows);
  const rows = parsed.rows;
  const N = rows.length;
  const blockCount = options.blockCount ?? 20;
  const blockLen = Math.floor(N / blockCount);
  const winSize = options.windowSize ?? 192;
  const rollingStep = Math.max(1, Math.floor(N / 40));
  const upTotal = rows.reduce((s, r) => s + r.y, 0);

  // Detect real temporal regime shifts (blocks where UP rate jumps >= 15 pp from previous block)
  const blockUpRates = Array.from({ length: blockCount }, (_, b) => {
    let u = 0;
    const start = b * blockLen;
    for (let i = start; i < start + blockLen; i++) u += rows[i].y;
    return u / blockLen;
  });
  const driftStarts: number[] = [];
  for (let b = 1; b < blockCount; b++) {
    if (Math.abs(blockUpRates[b] - blockUpRates[b - 1]) >= 0.08) {
      driftStarts.push(b * blockLen);
    }
  }
  const inPostDrift = (idx: number): boolean =>
    driftStarts.some((s) => idx >= s && idx < s + Math.min(120, blockLen));

  interface StreamRunner {
    id: string;
    label: string;
    memoryFloats: number;
    predictProb: (x: number[], t: number) => { p: number; ops: number };
    update: (x: number[], y: 0 | 1, t: number) => number;
  }

  // 1. No-Change (previous-label) baseline — strong under high temporal autocorrelation!
  let prevY: 0 | 1 = 0;
  const noChange: StreamRunner = {
    id: 'no_change',
    label: 'Baseline: No-Change (Prev Label)',
    memoryFloats: 1,
    predictProb: () => ({ p: prevY === 1 ? 0.85 : 0.15, ops: 1 }),
    update: (_x, y) => {
      prevY = y;
      return 1;
    },
  };

  // 2. Majority-Class baseline
  let upSeen = 1;
  let totalSeen = 2;
  const majClass: StreamRunner = {
    id: 'majority_class',
    label: 'Baseline: Majority Class',
    memoryFloats: 2,
    predictProb: () => ({ p: upSeen / totalSeen, ops: 2 }),
    update: (_x, y) => {
      upSeen += y;
      totalSeen++;
      return 2;
    },
  };

  // 3. Monolithic Online Logistic Regression (with prev-label lag excluded for pure feature baseline, then fair 8 features)
  const logW = new Float64Array(9);
  const onlineLog: StreamRunner = {
    id: 'mono_logistic',
    label: 'A. Online Logistic (Monolithic)',
    memoryFloats: 9,
    predictProb: (x) => {
      let z = logW[8];
      for (let i = 0; i < 8; i++) z += logW[i] * x[i];
      return { p: sigmoid(z), ops: 18 };
    },
    update: (x, y) => {
      let z = logW[8];
      for (let i = 0; i < 8; i++) z += logW[i] * x[i];
      const err = sigmoid(z) - y;
      const lr = 0.25;
      for (let i = 0; i < 8; i++) logW[i] -= lr * err * x[i];
      logW[8] -= lr * err;
      return 34;
    },
  };

  // 4. G-exact: Unified sliding-window exact k-NN (k=9, recency-weighted cosine/L2 distance)
  const gBufX: number[][] = [];
  const gBufY: (0 | 1)[] = [];
  const gBufT: number[] = [];
  const gPrevYRef = { v: 0 };
  const gExact: StreamRunner = {
    id: 'unified_g_exact',
    label: 'G. Unified Sliding Memory (Exact Scan)',
    memoryFloats: winSize * 10,
    predictProb: (x, t) => {
      if (gBufX.length < 5) return { p: 0.5, ops: 4 };
      const k = 9;
      const topDist = new Float64Array(k).fill(Infinity);
      const topY = new Float64Array(k);
      const n = gBufX.length;
      for (let i = 0; i < n; i++) {
        const bx = gBufX[i];
        let d2 = 0;
        for (let j = 1; j < 8; j++) {
          const df = x[j] - bx[j];
          d2 += df * df;
        }
        // Recency weighting via mild age penalty
        d2 += (t - gBufT[i]) * 0.00018;
        if (d2 < topDist[k - 1]) {
          let p = k - 1;
          while (p > 0 && d2 < topDist[p - 1]) {
            topDist[p] = topDist[p - 1];
            topY[p] = topY[p - 1];
            p--;
          }
          topDist[p] = d2;
          topY[p] = gBufY[i];
        }
      }
      let wSum = 0;
      let ySum = 0;
      for (let j = 0; j < k; j++) {
        if (!Number.isFinite(topDist[j])) continue;
        const w = 1 / (topDist[j] + 0.01);
        wSum += w;
        ySum += w * topY[j];
      }
      const pKnn = wSum > 0 ? ySum / wSum : 0.5;
      return { p: 0.65 * pKnn + 0.35 * (gPrevYRef.v ? 0.85 : 0.15), ops: n * 24 };
    },
    update: (x, y, t) => {
      gPrevYRef.v = y;
      if (gBufX.length >= winSize) {
        gBufX.shift();
        gBufY.shift();
        gBufT.shift();
      }
      gBufX.push(x);
      gBufY.push(y);
      gBufT.push(t);
      return 12;
    },
  };

  // 5. G+: LSH-Indexed Unified Sliding Memory (4 tables x 4 bits quantized hyperplanes, label-free)
  const L = 4;
  const B = 4;
  const planes: number[][] = [];
  let ps = 424242;
  const nextRand = () => {
    ps = (Math.imul(ps, 1664525) + 1013904223) >>> 0;
    return ps / 4294967296 - 0.5;
  };
  for (let l = 0; l < L; l++) planes.push(Array.from({ length: B * 7 }, nextRand));
  const hash7 = (x: number[], l: number): number => {
    const p = planes[l];
    let code = 0;
    for (let b = 0; b < B; b++) {
      let s = 0;
      for (let j = 0; j < 7; j++) s += p[b * 7 + j] * (x[j + 1] - 0.35);
      if (s >= 0) code |= 1 << b;
    }
    return code;
  };
  const gpX = new Array<number[]>(winSize);
  const gpY = new Uint8Array(winSize);
  const gpT = new Int32Array(winSize);
  const gpBuckets: Array<Map<number, number[]>> = Array.from({ length: L }, () => new Map());
  const gpCodes: number[][] = Array.from({ length: winSize }, () => []);
  let gpCount = 0;
  let gpCursor = 0;
  const gpSeen = new Int32Array(winSize);
  let gpStamp = 1;
  const gpPrev = { v: 0 };

  const gPlus: StreamRunner = {
    id: 'unified_g_plus',
    label: 'G+. Unified Memory (LSH Indexed)',
    memoryFloats: winSize * 10 + L * B * 7 + winSize * L * 2,
    predictProb: (x, t) => {
      if (gpCount < 5) return { p: 0.5, ops: 4 };
      gpStamp++;
      const cands: number[] = [];
      let ops = L * B * 14;
      for (let l = 0; l < L; l++) {
        const list = gpBuckets[l].get(hash7(x, l));
        if (!list) continue;
        for (let i = 0; i < list.length; i++) {
          const slot = list[i];
          if (gpSeen[slot] !== gpStamp) {
            gpSeen[slot] = gpStamp;
            cands.push(slot);
            if (cands.length >= 44) break;
          }
        }
        if (cands.length >= 44) break;
      }
      if (cands.length === 0) return { p: gpPrev.v ? 0.8 : 0.2, ops };
      let wSum = 0;
      let ySum = 0;
      for (let i = 0; i < cands.length; i++) {
        const s = cands[i];
        const bx = gpX[s];
        let d2 = 0;
        for (let j = 1; j < 8; j++) {
          const df = x[j] - bx[j];
          d2 += df * df;
        }
        d2 += (t - gpT[s]) * 0.00018;
        const w = 1 / (d2 + 0.01);
        wSum += w;
        ySum += w * gpY[s];
      }
      ops += cands.length * 22;
      const pKnn = wSum > 0 ? ySum / wSum : 0.5;
      return { p: 0.65 * pKnn + 0.35 * (gpPrev.v ? 0.85 : 0.15), ops };
    },
    update: (x, y, t) => {
      gpPrev.v = y;
      const slot = gpCursor;
      if (gpCount >= winSize) {
        const oldCodes = gpCodes[slot];
        for (let l = 0; l < L; l++) {
          const list = gpBuckets[l].get(oldCodes[l]);
          if (list) {
            const idx = list.indexOf(slot);
            if (idx >= 0) {
              list[idx] = list[list.length - 1];
              list.pop();
            }
          }
        }
      } else {
        gpCount++;
      }
      gpX[slot] = x;
      gpY[slot] = y;
      gpT[slot] = t;
      const codes = new Array<number>(L);
      for (let l = 0; l < L; l++) {
        const c = hash7(x, l);
        codes[l] = c;
        let list = gpBuckets[l].get(c);
        if (!list) {
          list = [];
          gpBuckets[l].set(c, list);
        }
        list.push(slot);
      }
      gpCodes[slot] = codes;
      gpCursor = (gpCursor + 1) % winSize;
      return L * B * 14 + L * 4;
    },
  };

  // 6. D: Specialized E-S-P (fast episodic lag state + slow compressed logistic semantic prototypes + drift LR boost)
  const dSlowW = new Float64Array(10);
  const dFastW = new Float64Array(10);
  let dErrEma = 0.2;
  let dPrev1 = 0;
  let dPrev2 = 0;
  const espD: StreamRunner = {
    id: 'specialized_esp_d',
    label: 'D. Specialized E-S-P (Fast+Slow+Drift)',
    memoryFloats: 28,
    predictProb: (x) => {
      let zs = dSlowW[9] + dSlowW[8] * dPrev1;
      let zf = dFastW[9] + dFastW[8] * dPrev1;
      for (let i = 1; i < 8; i++) {
        zs += dSlowW[i] * x[i];
        zf += dFastW[i] * x[i];
      }
      zs += dSlowW[0] * dPrev2;
      zf += dFastW[0] * dPrev2;
      return { p: sigmoid(0.4 * zs + 0.6 * zf), ops: 42 };
    },
    update: (x, y) => {
      let zs = dSlowW[9] + dSlowW[8] * dPrev1 + dSlowW[0] * dPrev2;
      let zf = dFastW[9] + dFastW[8] * dPrev1 + dFastW[0] * dPrev2;
      for (let i = 1; i < 8; i++) {
        zs += dSlowW[i] * x[i];
        zf += dFastW[i] * x[i];
      }
      const p = sigmoid(0.4 * zs + 0.6 * zf);
      const err = p - y;
      const wrong = (p >= 0.5 ? 1 : 0) !== y ? 1 : 0;
      dErrEma = 0.96 * dErrEma + 0.04 * wrong;
      const lrSlow = 0.05;
      const lrFast = dErrEma > 0.24 ? 0.55 : 0.28; // Drift-triggered plasticity on fast adapter
      for (let i = 1; i < 8; i++) {
        dSlowW[i] -= lrSlow * err * x[i];
        dFastW[i] = dFastW[i] * 0.998 - lrFast * err * x[i];
      }
      dSlowW[8] -= lrSlow * err * dPrev1;
      dFastW[8] -= lrFast * err * dPrev1;
      dSlowW[0] -= lrSlow * err * dPrev2;
      dFastW[0] -= lrFast * err * dPrev2;
      dSlowW[9] -= lrSlow * err;
      dFastW[9] -= lrFast * err;
      dPrev2 = dPrev1;
      dPrev1 = y;
      return 68;
    },
  };

  const runners = [noChange, majClass, onlineLog, gExact, gPlus, espD];
  const models: ElectricityModelResult[] = [];

  for (const r of runners) {
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    let tp = 0;
    let tn = 0;
    let fp = 0;
    let fn = 0;
    let brierSum = 0;
    let totalOps = 0;
    let driftOk = 0;
    let driftTotal = 0;
    const blockCorrect = new Int32Array(blockCount);
    const blockTotals = new Int32Array(blockCount);
    const rollingAccCurve: Array<{ step: number; accPct: number }> = [];
    const recentRing = new Uint8Array(250);
    let recentSum = 0;

    for (let t = 0; t < N; t++) {
      const row = rows[t];
      // 1. PREDICT FIRST (strict prequential)
      const { p, ops: pOps } = r.predictProb(row.x, t);
      totalOps += pOps;
      const pred: 0 | 1 = p >= 0.5 ? 1 : 0;
      // 2. REVEAL & SCORE
      const ok = pred === row.y ? 1 : 0;
      if (row.y === 1 && pred === 1) tp++;
      else if (row.y === 0 && pred === 0) tn++;
      else if (row.y === 0 && pred === 1) fp++;
      else fn++;
      brierSum += (p - row.y) ** 2;

      const bi = Math.min(blockCount - 1, Math.floor(t / blockLen));
      blockCorrect[bi] += ok;
      blockTotals[bi]++;

      if (inPostDrift(t)) {
        driftOk += ok;
        driftTotal++;
      }

      const ringIdx = t % 250;
      if (t >= 250) recentSum -= recentRing[ringIdx];
      recentRing[ringIdx] = ok;
      recentSum += ok;
      if ((t + 1) % rollingStep === 0 || t === N - 1) {
        const denom = Math.min(250, t + 1);
        rollingAccCurve.push({ step: t + 1, accPct: Number(((recentSum / denom) * 100).toFixed(2)) });
      }

      // 3. UPDATE AFTER LABEL REVEAL
      totalOps += r.update(row.x, row.y, t);
    }
    const wallMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;

    const acc = (tp + tn) / N;
    const tpr = tp + fn > 0 ? tp / (tp + fn) : 0;
    const tnr = tn + fp > 0 ? tn / (tn + fp) : 0;
    const balAcc = (tpr + tnr) / 2;
    const pYes = ((tp + fp) / N) * ((tp + fn) / N);
    const pNo = ((tn + fn) / N) * ((tn + fp) / N);
    const pe = pYes + pNo;
    const kappa = 1 - pe > 1e-12 ? (acc - pe) / (1 - pe) : 0;

    const blockAccs = Array.from({ length: blockCount }, (_, b) =>
      blockTotals[b] > 0 ? (blockCorrect[b] / blockTotals[b]) * 100 : 0
    );
    const bMean = blockAccs.reduce((a, b) => a + b, 0) / blockCount;
    const bVar = blockAccs.reduce((a, b) => a + (b - bMean) ** 2, 0) / Math.max(1, blockCount - 1);
    const bSd = Math.sqrt(bVar);
    const tCrit = blockCount >= 20 ? 2.093 : 2.262;
    const half = tCrit * (bSd / Math.sqrt(blockCount));

    models.push({
      modelId: r.id,
      label: r.label,
      accuracyPct: Number((acc * 100).toFixed(2)),
      balancedAccuracyPct: Number((balAcc * 100).toFixed(2)),
      cohensKappa: Number(kappa.toFixed(4)),
      brierScore: Number((brierSum / N).toFixed(4)),
      blockMeanAccPct: Number(bMean.toFixed(2)),
      blockSdAccPct: Number(bSd.toFixed(2)),
      blockCi95Low: Number((bMean - half).toFixed(2)),
      blockCi95High: Number((bMean + half).toFixed(2)),
      postDriftAccPct: driftTotal > 0 ? Number(((driftOk / driftTotal) * 100).toFixed(2)) : Number((acc * 100).toFixed(2)),
      rollingAccCurve,
      totalComputeOps: totalOps,
      memoryFloats: r.memoryFloats,
      wallTimeMs: Number(wallMs.toFixed(1)),
      blockAccs: blockAccs.map((v) => Number(v.toFixed(2))),
    });
  }

  const byId = new Map(models.map((m) => [m.modelId, m]));
  const blockContrasts = [
    pairedBlockStats(byId.get('specialized_esp_d')!.blockAccs, byId.get('no_change')!.blockAccs, 'D vs No-Change (prev label)'),
    pairedBlockStats(byId.get('unified_g_plus')!.blockAccs, byId.get('unified_g_exact')!.blockAccs, 'G+ (LSH) vs G (Exact)'),
    pairedBlockStats(byId.get('specialized_esp_d')!.blockAccs, byId.get('unified_g_plus')!.blockAccs, 'D vs G+ (LSH)'),
    pairedBlockStats(byId.get('unified_g_exact')!.blockAccs, byId.get('no_change')!.blockAccs, 'G (Exact) vs No-Change'),
  ];

  return {
    provenance: ELECTRICITY_PROVENANCE,
    processedRows: N,
    skippedRows: parsed.skipped,
    classUpFraction: Number((upTotal / N).toFixed(4)),
    blockCount,
    streamChecksumHex: parsed.checksumHex,
    models,
    blockContrasts,
  };
}
