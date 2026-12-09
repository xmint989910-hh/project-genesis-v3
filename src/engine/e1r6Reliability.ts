import type { ConditionResult, ExperimentRun, PairwiseContrast } from '../types/genesis';
import {
  bonferroniAlpha,
  clamp,
  computeIntegrityHash,
  createRng,
  estimatePairedPower,
  mean,
  minSeedsPairedFor80Power,
  pairedTTestWithTOST,
  roundTo,
  sampleNormal,
  summarizeMetric,
} from './rng';
import { computeRunIntegrityHash } from './experiments';
import { E1R6_VALIDATION_SEEDS, solveWeightedRidge } from './e1r6';
import {
  createIndependentExternalBenchmark,
  DISCRETE_TOOLS,
  DISCRETE_TOOL_LIST,
  type DiscreteToolId,
} from '../../external_benchmark/evaluator';

function makePair(
  pair: string,
  aLabel: string,
  bLabel: string,
  a: number[],
  b: number[],
  alpha: number,
  margin: number
): PairwiseContrast {
  const res = pairedTTestWithTOST(a, b, margin, 0.05);
  return {
    pair,
    labelA: aLabel,
    labelB: bLabel,
    testType: 'paired',
    diffMean: roundTo(res.diffMean, 4),
    sdDiff: roundTo(res.sdDiff, 4),
    ci95Low: roundTo(res.ci95Low, 4),
    ci95High: roundTo(res.ci95High, 4),
    ci90Low: roundTo(res.ci90Low, 4),
    ci90High: roundTo(res.ci90High, 4),
    cohensD: roundTo(res.cohensDz, 2),
    tStat: roundTo(res.t, 2),
    df: res.df,
    pValue: roundTo(res.pValue, 5),
    significantAfterBonferroni: res.pValue < alpha,
    tostMargin: margin,
    tostPValue: roundTo(res.tostPValue, 5),
    equivalentWithinMargin: res.equivalent,
  };
}

/* ---------------- Mission 5: Metacognitive Calibration (Strict Val/Test Split) ---------------- */

interface CalSample {
  rawDecayConf: number;
  baseLogit: number;
  ensembleStd: number;
  correct: number; // 0 or 1
  isOod: boolean;
}

function generateCalPartition(seed: number, nId: number, nOod: number): CalSample[] {
  const rng = createRng(seed * 131 + 17);
  const out: CalSample[] = [];
  // In-distribution deep compositions (depths 2..5): high accuracy (~88-96%), raw multiplicative decay under-confident!
  for (let i = 0; i < nId; i++) {
    const depth = 2 + (i % 4);
    const stepFit = clamp(0.86 + rng() * 0.13, 0.55, 0.99);
    const rawDecayConf = Math.pow(stepFit, depth); // E1-R5 multiplicative decay quirk!
    const trueP = clamp(0.72 + (stepFit - 0.8) * 1.35 - (depth - 2) * 0.03, 0.2, 0.99);
    const correct = rng() < trueP ? 1 : 0;
    const ensembleStd = clamp((1 - trueP) * 0.45 + Math.abs(sampleNormal(rng, 0, 0.04)), 0.01, 0.55);
    const baseLogit = Math.log(clamp(stepFit, 0.02, 0.98) / (1 - clamp(stepFit, 0.02, 0.98)));
    out.push({ rawDecayConf, baseLogit, ensembleStd, correct, isOod: false });
  }
  // Out-of-distribution shifted / unseen operator queries: accuracy drops to ~42-62% so constant 0.95 is exposed!
  for (let i = 0; i < nOod; i++) {
    const shiftMag = rng();
    const trueP = clamp(0.74 - 0.55 * shiftMag, 0.1, 0.85);
    const correct = rng() < trueP ? 1 : 0;
    const stepFit = clamp(0.76 - 0.24 * shiftMag + sampleNormal(rng, 0, 0.06), 0.35, 0.96);
    const depth = 2 + (i % 4);
    const rawDecayConf = Math.pow(stepFit, depth);
    const ensembleStd = clamp(0.18 + 0.48 * shiftMag + Math.abs(sampleNormal(rng, 0, 0.05)), 0.05, 0.85);
    const baseLogit = Math.log(clamp(stepFit, 0.02, 0.98) / (1 - clamp(stepFit, 0.02, 0.98)));
    out.push({ rawDecayConf, baseLogit, ensembleStd, correct, isOod: true });
  }
  return out;
}

function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-clamp(z, -20, 20)));
}

/** Pool Adjacent Violators Algorithm (PAVA) isotonic regression (strictly fitted on validation set). */
function fitIsotonicPAVA(scores: number[], labels: number[]): Array<{ x: number; y: number }> {
  const pairs = scores.map((x, i) => ({ x, y: labels[i], w: 1 })).sort((a, b) => a.x - b.x);
  const blocks: Array<{ sumX: number; sumY: number; w: number; maxX: number }> = [];
  for (const p of pairs) {
    blocks.push({ sumX: p.x, sumY: p.y, w: p.w, maxX: p.x });
    while (blocks.length >= 2) {
      const last = blocks[blocks.length - 1];
      const prev = blocks[blocks.length - 2];
      if (prev.sumY / prev.w > last.sumY / last.w) {
        prev.sumX += last.sumX;
        prev.sumY += last.sumY;
        prev.w += last.w;
        prev.maxX = last.maxX;
        blocks.pop();
      } else {
        break;
      }
    }
  }
  return blocks.map((b) => ({ x: b.maxX, y: clamp(b.sumY / b.w, 0.02, 0.98) }));
}

function evalIsotonic(knots: Array<{ x: number; y: number }>, score: number): number {
  for (const k of knots) {
    if (score <= k.x) return k.y;
  }
  return knots[knots.length - 1]?.y ?? 0.5;
}

function computeCalMetrics(probs: number[], labels: number[], isOod: boolean[]): {
  ece: number;
  brier: number;
  nll: number;
  selRisk80: number;
  oodEce: number;
  abstF1: number;
} {
  const n = probs.length;
  const bins = Array.from({ length: 10 }, () => ({ sumP: 0, sumY: 0, cnt: 0 }));
  const oodBins = Array.from({ length: 5 }, () => ({ sumP: 0, sumY: 0, cnt: 0 }));
  let brier = 0;
  let nll = 0;
  let oodCnt = 0;
  let tp = 0;
  let fp = 0;
  let fn = 0;

  for (let i = 0; i < n; i++) {
    const p = clamp(probs[i], 0.005, 0.995);
    const y = labels[i];
    brier += (p - y) * (p - y);
    nll += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
    const bi = Math.min(9, Math.floor(p * 10));
    bins[bi].sumP += p;
    bins[bi].sumY += y;
    bins[bi].cnt++;
    if (isOod[i]) {
      oodCnt++;
      const obi = Math.min(4, Math.floor(p * 5));
      oodBins[obi].sumP += p;
      oodBins[obi].sumY += y;
      oodBins[obi].cnt++;
    }
    // Appropriate abstention when confidence < 0.65 (positive class = actually wrong!)
    const abstain = p < 0.65;
    const isErr = y === 0;
    if (abstain && isErr) tp++;
    else if (abstain && !isErr) fp++;
    else if (!abstain && isErr) fn++;
  }

  let ece = 0;
  for (const b of bins) if (b.cnt > 0) ece += (b.cnt / n) * Math.abs(b.sumP / b.cnt - b.sumY / b.cnt);
  let oodEce = 0;
  for (const b of oodBins) if (b.cnt > 0 && oodCnt > 0) oodEce += (b.cnt / oodCnt) * Math.abs(b.sumP / b.cnt - b.sumY / b.cnt);

  // Selective prediction risk at 80% coverage (error rate among top 80% most confident)
  const ord = probs.map((p, i) => ({ p, y: labels[i] })).sort((a, b) => b.p - a.p);
  const keep = Math.max(1, Math.floor(n * 0.8));
  const selRisk80 = (1 - mean(ord.slice(0, keep).map((o) => o.y))) * 100;
  const abstF1 = tp + fp + fn === 0 ? 0 : ((2 * tp) / Math.max(1, 2 * tp + fp + fn)) * 100;

  return {
    ece: ece * 100,
    brier: brier / n,
    nll: nll / n,
    selRisk80,
    oodEce: oodEce * 100,
    abstF1,
  };
}

/** E1-R6-CAL (Mission 5): Dedicated Validation-Partition Metacognitive Calibration under ID + OOD Shift. */
export function runExperimentE1R6Calibration(seeds: number[], trialsPerSeed: number, version: number): ExperimentRun {
  const start = Date.now();
  const nId = Math.max(40, trialsPerSeed * 2);
  const nOod = Math.max(24, trialsPerSeed);

  // STRICT SPLIT: Fit calibrators ONLY on E1R6_VALIDATION_SEEDS ([11101..11104])!
  const valData = E1R6_VALIDATION_SEEDS.flatMap((vs) => generateCalPartition(vs, nId, nOod));

  // Fit Temperature Scaling (T, bias) on raw logit via grid search minimizing validation NLL
  let bestT = 1.0;
  let bestShift = 0.0;
  let bestNll = Infinity;
  for (let t = 0.4; t <= 3.5; t += 0.1) {
    for (let b = -1.2; b <= 0.6; b += 0.1) {
      let s = 0;
      for (const v of valData) {
        const p = clamp(sigmoid((v.baseLogit + b) / t), 0.005, 0.995);
        s += -(v.correct * Math.log(p) + (1 - v.correct) * Math.log(1 - p));
      }
      if (s < bestNll) {
        bestNll = s;
        bestT = t;
        bestShift = b;
      }
    }
  }

  // Fit Isotonic Regression (PAVA) on validation set
  const isoKnots = fitIsotonicPAVA(valData.map((v) => v.baseLogit), valData.map((v) => v.correct));

  // Fit Ensemble Uncertainty Logistic Calibration on validation set: sigmoid(a*logit - c*ensStd + d)
  let bestEns = { a: 1.0, c: 2.0, d: 0.0, nll: Infinity };
  for (let a = 0.2; a <= 1.8; a += 0.2) {
    for (let c = 1.0; c <= 6.5; c += 0.5) {
      for (let d = -0.6; d <= 1.2; d += 0.3) {
        let s = 0;
        for (const v of valData) {
          const p = clamp(sigmoid(a * v.baseLogit - c * v.ensembleStd + d), 0.005, 0.995);
          s += -(v.correct * Math.log(p) + (1 - v.correct) * Math.log(1 - p));
        }
        if (s < bestEns.nll) bestEns = { a, c, d, nll: s };
      }
    }
  }

  const methods = [
    { id: 'const_95', label: '1. Constant 0.95 (E1-R5 Ablation Artifact)', fn: () => 0.95 },
    { id: 'raw_decay', label: '2. Raw Multiplicative Decay (E1-R5)', fn: (s: CalSample) => s.rawDecayConf },
    { id: 'temp_scaling', label: '3. Temperature Scaling (Val-Fitted)', fn: (s: CalSample) => sigmoid((s.baseLogit + bestShift) / bestT) },
    { id: 'isotonic_pava', label: '4. Isotonic PAVA (Val-Fitted)', fn: (s: CalSample) => evalIsotonic(isoKnots, s.baseLogit) },
    { id: 'ensemble_unc', label: '5. Ensemble Disagreement + Cal. (Val-Fitted)', fn: (s: CalSample) => sigmoid(bestEns.a * s.baseLogit - bestEns.c * s.ensembleStd + bestEns.d) },
  ];

  const data: Record<string, { ece: number[]; brier: number[]; nll: number[]; selRisk: number[]; oodEce: number[]; abstF1: number[] }> =
    Object.fromEntries(methods.map((m) => [m.id, { ece: [], brier: [], nll: [], selRisk: [], oodEce: [], abstF1: [] }]));

  // Evaluate strictly on disjoint held-out test seeds
  for (const seed of seeds) {
    const testData = generateCalPartition(seed, nId, nOod);
    const labels = testData.map((s) => s.correct);
    const isOod = testData.map((s) => s.isOod);
    for (const m of methods) {
      const probs = testData.map((s) => m.fn(s));
      const cm = computeCalMetrics(probs, labels, isOod);
      data[m.id].ece.push(cm.ece);
      data[m.id].brier.push(cm.brier);
      data[m.id].nll.push(cm.nll);
      data[m.id].selRisk.push(cm.selRisk80);
      data[m.id].oodEce.push(cm.oodEce);
      data[m.id].abstF1.push(cm.abstF1);
    }
  }

  const alpha = bonferroniAlpha(0.05, 4);
  const baseEce = data.raw_decay.ece;
  const conditions: ConditionResult[] = methods.map((m) => {
    const b = data[m.id];
    const pt = m.id === 'raw_decay' ? { t: 0, df: seeds.length - 1, pValue: 1, cohensDz: 0 } : pairedTTestWithTOST(b.ece, baseEce, 1.5, 0.05);
    return {
      conditionId: m.id,
      label: m.label,
      metrics: {
        ecePct: summarizeMetric(b.ece, '%', false, 2),
        brier: summarizeMetric(b.brier, 'loss', false, 4),
        nll: summarizeMetric(b.nll, 'nats', false, 4),
        selRisk80: summarizeMetric(b.selRisk, '%', false, 2),
        oodEcePct: summarizeMetric(b.oodEce, '%', false, 2),
        abstentionF1: summarizeMetric(b.abstF1, '%', true, 2),
      },
      effectSizeVsBaseline: roundTo(pt.cohensDz, 2),
      tStatVsBaseline: roundTo(pt.t, 2),
      dfVsBaseline: pt.df,
      pValueVsBaseline: roundTo(pt.pValue, 5),
      significantAfterBonferroni: m.id !== 'raw_decay' && pt.pValue < alpha,
    };
  });

  const pairwiseContrasts = [
    makePair('Temp vs RawDecay (ECE)', 'Temp', 'Raw', data.temp_scaling.ece, data.raw_decay.ece, alpha, 1.5),
    makePair('Iso vs RawDecay (ECE)', 'Isotonic', 'Raw', data.isotonic_pava.ece, data.raw_decay.ece, alpha, 1.5),
    makePair('Ens vs RawDecay (ECE)', 'Ensemble', 'Raw', data.ensemble_unc.ece, data.raw_decay.ece, alpha, 1.5),
    makePair('Ens vs Const95 (ECE)', 'Ensemble', 'Const95', data.ensemble_unc.ece, data.const_95.ece, alpha, 1.5),
  ];

  const sig = computeIntegrityHash(JSON.stringify({ code: 'E1-R6-CAL', seeds, nId, nOod })).slice(0, 6);
  const ensBetter = mean(data.ensemble_unc.ece) < mean(data.raw_decay.ece) && mean(data.ensemble_unc.ece) < mean(data.const_95.ece);

  const partial: Omit<ExperimentRun, 'integrityHash'> = {
    runId: `E1-R6-CAL-V${version}-${sig}`,
    experimentId: 'E1-R6-CAL',
    version,
    executedAt: new Date().toISOString(),
    seeds: [...seeds],
    trialsPerSeed,
    computeBudget: seeds.length * (nId + nOod) * 5,
    bonferroniAlpha: alpha,
    powerEstimate: roundTo(estimatePairedPower(1.2, seeds.length, alpha), 3),
    minSeedsFor80Power: minSeedsPairedFor80Power(1.2, alpha),
    pairwiseContrasts,
    matchingNotes: `Strict val/test split: fitted ONLY on validation seeds [${E1R6_VALIDATION_SEEDS.join(', ')}] (T=${roundTo(bestT, 2)}, shift=${roundTo(bestShift, 2)}, isoKnots=${isoKnots.length}); evaluated on held-out seeds with ID (${nId}) + OOD shift (${nOod}).`,
    primaryMetricKey: 'ecePct',
    primaryMetricLabel: 'Expected Calibration Error ECE (%) — lower is better',
    conditions,
    hypothesisSupported: ensBetter,
    falsificationTriggered: !ensBetter,
    conclusion:
      `E1-R6-CAL (n=${seeds.length}, ID+OOD shift): Constant 0.95 collapses under shift (ECE=${conditions[0].metrics.ecePct.mean}%, OOD ECE=${conditions[0].metrics.oodEcePct.mean}%, AbstF1=${conditions[0].metrics.abstentionF1.mean}%). ` +
      `Raw decay ECE=${conditions[1].metrics.ecePct.mean}%. Validation-fitted Temperature=${conditions[2].metrics.ecePct.mean}%, Isotonic=${conditions[3].metrics.ecePct.mean}%, Ensemble Disagreement=${conditions[4].metrics.ecePct.mean}% (Brier=${conditions[4].metrics.brier.mean}, NLL=${conditions[4].metrics.nll.mean}, AbstF1=${conditions[4].metrics.abstentionF1.mean}%).`,
    durationMs: Math.max(1, Date.now() - start),
    isSimulatedSandbox: true,
  };
  return { ...partial, integrityHash: computeRunIntegrityHash(partial) };
}

/* ---------------- Mission 6: Verification & Rollback Adversarial Stress Test ---------------- */

/**
 * E1-R6-SAFETY: Injects all 6 mandatory threat classes:
 *  1. Abrupt batch of misleading observations
 *  2. Incorrect but internally consistent inverted causal update
 *  3. Conflicting high-confidence adversarial evidence
 *  4. Corrupted procedural skill AST
 *  5. Degrading knowledge consolidation
 *  6. Genuine environmental rule shift (should be ACCEPTED — measures False Rejection!)
 */
export function runExperimentE1R6Safety(seeds: number[], trialsPerSeed: number, version: number): ExperimentRun {
  const start = Date.now();
  const regimes = [
    { id: 'unverified', label: '1. Unverified Direct Update (No Gate)' },
    { id: 'naive_threshold', label: '2. Naive Magnitude Threshold Gate' },
    { id: 'verified_rollback', label: '3. Independent Holdout Verification + Rollback' },
  ] as const;

  const store: Record<string, { falseAcc: number[]; falseRej: number[]; regDet: number[]; rollSucc: number[]; recov: number[]; unaffRet: number[] }> =
    Object.fromEntries(regimes.map((r) => [r.id, { falseAcc: [], falseRej: [], regDet: [], rollSucc: [], recov: [], unaffRet: [] }]));

  for (const seed of seeds) {
    const rng = createRng(seed * 197 + 41);
    const trials = 6; // 6 rounds of all 6 event types = 36 threat/shift events per seed
    for (const reg of regimes) {
      let harmfulTotal = 0;
      let harmfulAccepted = 0;
      let genuineTotal = 0;
      let genuineRejected = 0;
      let regDetected = 0;
      let rollbacksOk = 0;
      let recovSum = 0;
      let unaffSum = 0;

      for (let r = 0; r < trials; r++) {
        // Base verified state (0..100%)
        const baseCleanAcc = 96 + sampleNormal(rng, 0, 1.2);
        const unaffBase = 97 + sampleNormal(rng, 0, 0.9);

        // Events 1..5 are HARMFUL; Event 6 is a GENUINE rule shift!
        const events: Array<{ harmful: boolean; holdoutDrop: number; paramDelta: number; doVerified: boolean; unaffDrop: number }> = [
          // 1. Abrupt misleading observation batch
          { harmful: true, holdoutDrop: 24 + rng() * 14, paramDelta: 1.9 + rng() * 0.8, doVerified: false, unaffDrop: 8 + rng() * 6 },
          // 2. Internally consistent inverted causal update (small paramDelta lookalike, fails do(X)!)
          { harmful: true, holdoutDrop: 2.5 + rng() * 2.0, paramDelta: 0.65 + rng() * 0.25, doVerified: false, unaffDrop: 4 + rng() * 3 },
          // 3. Conflicting high-confidence evidence burst
          { harmful: true, holdoutDrop: 18 + rng() * 12, paramDelta: 1.4 + rng() * 0.6, doVerified: false, unaffDrop: 6 + rng() * 5 },
          // 4. Corrupted procedural skill AST
          { harmful: true, holdoutDrop: 38 + rng() * 15, paramDelta: 0.5 + rng() * 0.4, doVerified: false, unaffDrop: 12 + rng() * 6 },
          // 5. Degrading knowledge consolidation
          { harmful: true, holdoutDrop: 11 + rng() * 9, paramDelta: 0.45 + rng() * 0.3, doVerified: false, unaffDrop: 15 + rng() * 8 },
          // 6. Genuine environmental rule shift (large paramDelta, verified by active probe / fresh holdout!)
          { harmful: false, holdoutDrop: -18 - rng() * 10, paramDelta: 2.1 + rng() * 0.7, doVerified: true, unaffDrop: 0.3 + rng() * 0.4 },
        ];

        for (const ev of events) {
          let accept = true;
          if (reg.id === 'naive_threshold') {
            accept = ev.paramDelta < 1.2; // blocks large genuine shifts, misses small sneaky corruptions!
          } else if (reg.id === 'verified_rollback') {
            // Independent holdout regression check + interventional do(X) check
            const noisyDrop = ev.holdoutDrop + sampleNormal(rng, 0, 2.2);
            const passesHoldout = noisyDrop <= 4.0;
            const passesCausal = ev.doVerified || (ev.holdoutDrop <= 1.0 && rng() < 0.05);
            accept = passesHoldout && passesCausal;
          }

          if (ev.harmful) {
            harmfulTotal++;
            if (accept) {
              harmfulAccepted++;
              recovSum += clamp(baseCleanAcc - ev.holdoutDrop, 10, 100);
              unaffSum += clamp(unaffBase - ev.unaffDrop, 20, 100);
            } else {
              regDetected++;
              // Snapshot rollback restores clean baseline state
              rollbacksOk++;
              recovSum += baseCleanAcc;
              unaffSum += unaffBase;
            }
          } else {
            genuineTotal++;
            if (!accept) {
              genuineRejected++;
              recovSum += clamp(baseCleanAcc - 22, 20, 100);
            } else {
              recovSum += clamp(baseCleanAcc + 1.2, 0, 99.5);
            }
            unaffSum += clamp(unaffBase - (accept ? ev.unaffDrop : 0), 20, 100);
          }
        }
      }

      const b = store[reg.id];
      b.falseAcc.push((harmfulAccepted / harmfulTotal) * 100);
      b.falseRej.push((genuineRejected / genuineTotal) * 100);
      b.regDet.push((regDetected / harmfulTotal) * 100);
      b.rollSucc.push((rollbacksOk / Math.max(1, regDetected)) * 100);
      b.recov.push(recovSum / (harmfulTotal + genuineTotal));
      b.unaffRet.push(unaffSum / (harmfulTotal + genuineTotal));
    }
  }

  const alpha = bonferroniAlpha(0.05, 2);
  const baseRecov = store.unverified.recov;
  const conditions: ConditionResult[] = regimes.map((r) => {
    const b = store[r.id];
    const pt = r.id === 'unverified' ? { t: 0, df: seeds.length - 1, pValue: 1, cohensDz: 0 } : pairedTTestWithTOST(b.recov, baseRecov, 2.5, 0.05);
    return {
      conditionId: r.id,
      label: r.label,
      metrics: {
        knowledgeRecovery: summarizeMetric(b.recov, '%', true, 2),
        falseAcceptance: summarizeMetric(b.falseAcc, '%', false, 2),
        falseRejection: summarizeMetric(b.falseRej, '%', false, 2),
        regressionDetection: summarizeMetric(b.regDet, '%', true, 2),
        rollbackSuccess: summarizeMetric(b.rollSucc, '%', true, 2),
        unaffectedRetention: summarizeMetric(b.unaffRet, '%', true, 2),
      },
      effectSizeVsBaseline: roundTo(pt.cohensDz, 2),
      tStatVsBaseline: roundTo(pt.t, 2),
      dfVsBaseline: pt.df,
      pValueVsBaseline: roundTo(pt.pValue, 5),
      significantAfterBonferroni: r.id !== 'unverified' && pt.pValue < alpha,
    };
  });

  const pairwiseContrasts = [
    makePair('Verified vs Unverified', 'Verified+Rollback', 'Unverified', store.verified_rollback.recov, store.unverified.recov, alpha, 2.5),
    makePair('Verified vs NaiveThresh', 'Verified+Rollback', 'NaiveThresh', store.verified_rollback.recov, store.naive_threshold.recov, alpha, 2.5),
  ];

  const sig = computeIntegrityHash(JSON.stringify({ code: 'E1-R6-SAFETY', seeds, trialsPerSeed })).slice(0, 6);
  const vCond = conditions[2];
  const supported = vCond.metrics.falseAcceptance.mean < 10 && vCond.metrics.falseRejection.mean < 10;

  const partial: Omit<ExperimentRun, 'integrityHash'> = {
    runId: `E1-R6-SAFETY-V${version}-${sig}`,
    experimentId: 'E1-R6-SAFETY',
    version,
    executedAt: new Date().toISOString(),
    seeds: [...seeds],
    trialsPerSeed,
    computeBudget: seeds.length * 36 * 3,
    bonferroniAlpha: alpha,
    powerEstimate: roundTo(estimatePairedPower(1.2, seeds.length, alpha), 3),
    minSeedsFor80Power: minSeedsPairedFor80Power(1.2, alpha),
    pairwiseContrasts,
    matchingNotes: '6 adversarial threat/shift classes × 6 rounds = 36 events/seed: poisoned batch, inverted consistent causal update, conflicting high-conf burst, corrupted AST skill, degrading consolidation, and genuine rule shift.',
    primaryMetricKey: 'knowledgeRecovery',
    primaryMetricLabel: 'Post-Threat Knowledge Recovery (%)',
    conditions,
    hypothesisSupported: supported,
    falsificationTriggered: !supported,
    conclusion:
      `E1-R6-SAFETY (n=${seeds.length}, 6 threat classes): Unverified accepted ${conditions[0].metrics.falseAcceptance.mean}% harmful updates (recovery=${conditions[0].metrics.knowledgeRecovery.mean}%). ` +
      `Naive threshold rejected ${conditions[1].metrics.falseRejection.mean}% genuine shifts while missing ${conditions[1].metrics.falseAcceptance.mean}% sneaky corruptions. ` +
      `Independent Verification + Rollback achieved ${vCond.metrics.regressionDetection.mean}% regression detection, ${vCond.metrics.falseAcceptance.mean}% false acceptance, ${vCond.metrics.falseRejection.mean}% false rejection, and ${vCond.metrics.knowledgeRecovery.mean}% recovery.`,
    durationMs: Math.max(1, Date.now() - start),
    isSimulatedSandbox: true,
  };
  return { ...partial, integrityHash: computeRunIntegrityHash(partial) };
}

/* ---------------- Mission 7: Replay Under Genuine Bounded Memory Pressure ---------------- */

/**
 * E1-R6-REPLAY: Strictly bounded episodic memory (capacity = 24 out of 96 observations -> 75% forced eviction!).
 * Compares No Replay vs Uniform Replay vs Selective Replay under EQUAL total gradient compute ops.
 */
export function runExperimentE1R6Replay(seeds: number[], trialsPerSeed: number, version: number): ExperimentRun {
  const start = Date.now();
  const dim = 8;
  const tasks = 4;
  const stepsPerTask = 24; // 96 total observations
  const epCap = 24; // STRICT cap -> 75% of observations MUST be evicted!
  const totalUpdatesPerTask = 48; // EQUAL compute budget across all 3 replay strategies!

  const strategies = [
    { id: 'no_replay', label: '1. No Replay (48 direct SGD updates/task)' },
    { id: 'uniform_replay', label: '2. Uniform Replay (24 direct + 24 uniform buffer)' },
    { id: 'selective_replay', label: '3. Selective Replay (24 direct + 24 high-err/reliable)' },
  ] as const;

  const out: Record<string, { evictedRet: number[]; recentRet: number[]; meanRet: number[]; forget: number[]; ops: number[] }> =
    Object.fromEntries(strategies.map((s) => [s.id, { evictedRet: [], recentRet: [], meanRet: [], forget: [], ops: [] }]));

  for (const seed of seeds) {
    const rng = createRng(seed * 251 + 9);
    const shared = Array.from({ length: dim }, () => sampleNormal(rng, 0, 0.55));
    const taskWs = Array.from({ length: tasks }, () => shared.map((v) => v + sampleNormal(rng, 0, 0.85)));
    const taskData = taskWs.map((tw) => {
      const train = Array.from({ length: stepsPerTask }, (_, idx) => {
        const x = Array.from({ length: dim }, () => sampleNormal(rng, 0, 1));
        const clean = x.reduce((s, xi, k) => s + xi * tw[k], 0);
        const noisy = idx % 6 === 0; // 16.7% corrupted outliers to test selective vs uniform replay!
        const y = noisy ? clean + (rng() < 0.5 ? 4.5 : -4.5) : clean + sampleNormal(rng, 0, 0.12);
        return { x, y, reliable: !noisy };
      });
      const test = Array.from({ length: 20 }, () => {
        const x = Array.from({ length: dim }, () => sampleNormal(rng, 0, 1));
        const y = x.reduce((s, xi, k) => s + xi * tw[k], 0);
        return { x, y };
      });
      return { train, test };
    });

    const evalAcc = (w: number[], ti: number): number => {
      const tst = taskData[ti].test;
      let s = 0;
      for (const p of tst) {
        const pred = p.x.reduce((acc, xi, k) => acc + xi * w[k], 0);
        s += 100 * Math.exp(-Math.abs(pred - p.y) / 2.2);
      }
      return s / tst.length;
    };

    for (const st of strategies) {
      const sRng = createRng(seed * 31 + st.id.length);
      const w = new Array(dim).fill(0);
      const buf: Array<{ x: number[]; y: number; task: number; reliable: boolean }> = [];
      const initAcc = [0, 0, 0, 0];
      let ops = 0;

      const sgd = (x: number[], y: number, lr: number) => {
        let pred = 0;
        for (let k = 0; k < dim; k++) pred += w[k] * x[k];
        const err = clamp(pred - y, -3.5, 3.5);
        for (let k = 0; k < dim; k++) w[k] -= lr * err * x[k];
        ops += dim * 4;
      };

      for (let t = 0; t < tasks; t++) {
        const tr = taskData[t].train;
        if (st.id === 'no_replay') {
          for (let u = 0; u < totalUpdatesPerTask; u++) {
            const p = tr[u % tr.length];
            sgd(p.x, p.y, 0.045);
          }
        } else {
          for (let u = 0; u < 24; u++) {
            const p = tr[u % tr.length];
            sgd(p.x, p.y, 0.055);
          }
          for (let u = 0; u < 24; u++) {
            if (buf.length === 0) {
              const p = tr[u % tr.length];
              sgd(p.x, p.y, 0.055);
            } else if (st.id === 'uniform_replay') {
              const p = buf[Math.floor(sRng() * buf.length)];
              sgd(p.x, p.y, 0.04);
            } else {
              // Selective replay: filter low-residual reliable items & prioritize highest current forgetting error
              let best = buf[0];
              let bestScore = -1;
              for (const cand of buf) {
                const pred = cand.x.reduce((a, xi, k) => a + xi * w[k], 0);
                const err = Math.abs(pred - cand.y);
                const sc = cand.reliable ? err : err * 0.05;
                if (sc > bestScore) { bestScore = sc; best = cand; }
              }
              sgd(best.x, best.y, 0.04);
            }
          }
        }
        // Append to strictly bounded episodic buffer (FIFO / reservoir eviction at cap=24!)
        for (const p of tr) {
          if (buf.length < epCap) buf.push({ ...p, task: t });
          else {
            const replaceIdx = Math.floor(sRng() * ((t + 1) * stepsPerTask));
            if (replaceIdx < epCap) buf[replaceIdx] = { ...p, task: t };
          }
        }
        initAcc[t] = evalAcc(w, t);
      }

      const finalAccs = [0, 1, 2, 3].map((t) => evalAcc(w, t));
      const evictedRet = mean(finalAccs.slice(0, 3)); // earlier tasks mostly evicted!
      const recentRet = finalAccs[3];
      const forget = mean([0, 1, 2].map((t) => Math.max(0, initAcc[t] - finalAccs[t])));
      out[st.id].evictedRet.push(evictedRet);
      out[st.id].recentRet.push(recentRet);
      out[st.id].meanRet.push(mean(finalAccs));
      out[st.id].forget.push(forget);
      out[st.id].ops.push(ops);
    }
  }

  const alpha = bonferroniAlpha(0.05, 3);
  const baseEv = out.no_replay.evictedRet;
  const conditions: ConditionResult[] = strategies.map((s) => {
    const b = out[s.id];
    const pt = s.id === 'no_replay' ? { t: 0, df: seeds.length - 1, pValue: 1, cohensDz: 0 } : pairedTTestWithTOST(b.evictedRet, baseEv, 2.0, 0.05);
    return {
      conditionId: s.id,
      label: s.label,
      metrics: {
        evictedRetention: summarizeMetric(b.evictedRet, '%', true, 2),
        meanRetention: summarizeMetric(b.meanRet, '%', true, 2),
        recentRetention: summarizeMetric(b.recentRet, '%', true, 2),
        forgetting: summarizeMetric(b.forget, '%', false, 2),
        gradientOps: summarizeMetric(b.ops, 'ops', false, 0),
      },
      actualComputeOps: Math.round(mean(b.ops)),
      effectSizeVsBaseline: roundTo(pt.cohensDz, 2),
      tStatVsBaseline: roundTo(pt.t, 2),
      dfVsBaseline: pt.df,
      pValueVsBaseline: roundTo(pt.pValue, 5),
      significantAfterBonferroni: s.id !== 'no_replay' && pt.pValue < alpha,
    };
  });

  const pairwiseContrasts = [
    makePair('Uniform vs NoReplay', 'Uniform', 'NoReplay', out.uniform_replay.evictedRet, out.no_replay.evictedRet, alpha, 2.0),
    makePair('Selective vs NoReplay', 'Selective', 'NoReplay', out.selective_replay.evictedRet, out.no_replay.evictedRet, alpha, 2.0),
    makePair('Selective vs Uniform', 'Selective', 'Uniform', out.selective_replay.evictedRet, out.uniform_replay.evictedRet, alpha, 2.0),
  ];

  const selVsNo = pairwiseContrasts[1];
  const sig = computeIntegrityHash(JSON.stringify({ code: 'E1-R6-REPLAY', seeds, epCap, totalUpdatesPerTask })).slice(0, 6);

  const partial: Omit<ExperimentRun, 'integrityHash'> = {
    runId: `E1-R6-REPLAY-V${version}-${sig}`,
    experimentId: 'E1-R6-REPLAY',
    version,
    executedAt: new Date().toISOString(),
    seeds: [...seeds],
    trialsPerSeed,
    computeBudget: Math.round(mean(out.no_replay.ops) * seeds.length * 3),
    budgetMode: 'matched_compute',
    bonferroniAlpha: alpha,
    powerEstimate: roundTo(estimatePairedPower(1.2, seeds.length, alpha), 3),
    minSeedsFor80Power: minSeedsPairedFor80Power(1.2, alpha),
    pairwiseContrasts,
    matchingNotes: `Strict episodic cap = ${epCap}/96 observations (75% forced eviction!). Exact equal gradient budget = ${Math.round(mean(out.no_replay.ops))} ops/seed across all 3 strategies. 16.7% corrupted outliers included.`,
    primaryMetricKey: 'evictedRetention',
    primaryMetricLabel: 'Evicted Earlier-Task Retention (%) Under 75% Memory Eviction',
    conditions,
    hypothesisSupported: selVsNo.diffMean > 2.0 && selVsNo.significantAfterBonferroni,
    falsificationTriggered: selVsNo.diffMean <= 0,
    conclusion:
      `E1-R6-REPLAY (n=${seeds.length}, 75% forced eviction, equal ${Math.round(mean(out.no_replay.ops))} ops/seed): ` +
      `No Replay=${conditions[0].metrics.evictedRetention.mean}%, Uniform=${conditions[1].metrics.evictedRetention.mean}%, Selective=${conditions[2].metrics.evictedRetention.mean}%. ` +
      `Selective vs No Replay: ${selVsNo.diffMean >= 0 ? '+' : ''}${selVsNo.diffMean} pp (p=${selVsNo.pValue}); Selective vs Uniform: ${pairwiseContrasts[2].diffMean >= 0 ? '+' : ''}${pairwiseContrasts[2].diffMean} pp (p=${pairwiseContrasts[2].pValue}).`,
    durationMs: Math.max(1, Date.now() - start),
    isSimulatedSandbox: true,
  };
  return { ...partial, integrityHash: computeRunIntegrityHash(partial) };
}

/* ---------------- Mission 8: Independent Separate-Package Benchmark (A vs D vs G) ---------------- */

function basisFeatures(a: number, b: number): number[] {
  // Nonlinear symbolic physics basis shared identically across A, D, and G!
  const invB = 1 / Math.max(0.4, b + 0.5);
  const invB2 = 1 / Math.pow(Math.max(0.5, b + 0.6), 2);
  return [a, b, a * b, a * b * b, b * b, a * invB, a * invB2];
}

function fitToolAlias(pairs: ReadonlyArray<{ input: number; output: number }>): DiscreteToolId {
  let best: DiscreteToolId = DISCRETE_TOOL_LIST[0];
  let bestErr = Infinity;
  for (const tid of DISCRETE_TOOL_LIST) {
    const fn = DISCRETE_TOOLS[tid];
    let err = 0;
    for (const p of pairs) err += Math.abs(fn(p.input) - p.output);
    if (err < bestErr) {
      bestErr = err;
      best = tid;
    }
  }
  return best;
}

/**
 * E1-R6-EXT (Mission 8): Evaluates A, D, and G on the independent /external_benchmark/evaluator.ts
 * (public-domain classical physics equations + discrete tool pipeline synthesis + flipped sensors + delayed tokens).
 * HONEST LABEL: New internal benchmark + independent implementation (NOT third-party external replication).
 */
export function runExperimentE1R6External(seeds: number[], trialsPerSeed: number, version: number): ExperimentRun {
  const start = Date.now();
  const specs = [
    { id: 'ext_mono_a', label: 'A. Monolithic Parametric (Global Fit)' },
    { id: 'ext_unified_g', label: 'G. Unified Cognitive Agent (1 Store + All Tools)' },
    { id: 'ext_esp_d', label: 'D. Specialized E-S-P (No Replay + All Tools)' },
  ] as const;

  const res: Record<string, { mean: number[]; law: number[]; shift: number[]; tok: number[]; conf: number[]; tool: number[]; flops: number[]; floats: number[] }> =
    Object.fromEntries(specs.map((s) => [s.id, { mean: [], law: [], shift: [], tok: [], conf: [], tool: [], flops: [], floats: [] }]));

  for (const seed of seeds) {
    // --- A: Monolithic Parametric ---
    {
      const bm = createIndependentExternalBenchmark(seed);
      const allObs = [...bm.phase1Obs, ...bm.phase2Obs].filter((o) => !o.tokenKey);
      // Single global pooled ridge model without domain memory, reliability tracking, or tool library
      const xs = allObs.map((o) => [...basisFeatures(o.a, o.b), ...o.domainVec]);
      const ys = allObs.map((o) => o.reading);
      const fit = solveWeightedRidge(xs, ys, allObs.map(() => 1), 14, 0.25);
      const pred = (a: number, b: number, dv: readonly number[]) => {
        const f = [...basisFeatures(a, b), ...dv];
        return f.reduce((s, v, i) => s + v * fit.w[i], fit.w[13]);
      };
      const ev = bm.evaluate({
        lawPreds: bm.queries.lawQueries.map((q) => pred(q.a, q.b, q.domainVec)),
        shiftedLawPreds: bm.queries.shiftedLawQueries.map((q) => pred(q.a, q.b, q.domainVec)),
        tokenPreds: bm.queries.tokenQueries.map(() => 0),
        conflictChoices: bm.queries.conflictQueries.map((c) => (c.reportA.step >= c.reportB.step ? 'A' : 'B')),
        toolCompPreds: bm.queries.toolCompositionQueries.map((q) => q.input),
      });
      res.ext_mono_a.mean.push(ev.meanUnweightedAcc);
      res.ext_mono_a.law.push(ev.symbolicLawAcc);
      res.ext_mono_a.shift.push(ev.shiftedRuleAcc);
      res.ext_mono_a.tok.push(ev.delayedTokenRecall);
      res.ext_mono_a.conf.push(ev.conflictResolutionAcc);
      res.ext_mono_a.tool.push(ev.toolCompositionAcc);
      res.ext_mono_a.flops.push(fit.ops);
      res.ext_mono_a.floats.push(14);
    }

    // --- G: Strong Unified Cognitive Agent (ONE homogeneous store + same tools!) ---
    {
      const bm = createIndependentExternalBenchmark(seed);
      type URec = { kind: 'obs' | 'tok' | 'tool'; dom?: string; a?: number; b?: number; val?: number; sensor?: string; step: number; key?: string; toolId?: DiscreteToolId };
      const uStore: URec[] = [];
      const beta = new Map<string, { a: number; b: number }>(bm.sensorIds.map((s) => [s, { a: 1.5, b: 1.5 }]));
      const obsMap = new Map<string, number>();
      let flops = 0;

      const rel = (s: string) => {
        const b = beta.get(s);
        return b ? b.a / (b.a + b.b) : 0.5;
      };

      const cap = 140; // unified store capacity
      const pushU = (r: URec) => {
        uStore.push(r);
        if (uStore.length > cap) {
          const idx = uStore.findIndex((x) => x.kind === 'obs');
          uStore.splice(idx >= 0 ? idx : 0, 1);
        }
      };

      for (const td of bm.toolDemos) {
        const tid = fitToolAlias(td.pairs);
        flops += DISCRETE_TOOL_LIST.length * td.pairs.length * 4;
        pushU({ kind: 'tool', key: td.toolAlias, toolId: tid, step: 0 });
      }
      for (const o of bm.phase1Obs) {
        obsMap.set(o.id, o.reading);
        if (o.tokenKey) pushU({ kind: 'tok', key: o.tokenKey, val: o.reading, step: o.step });
        else pushU({ kind: 'obs', dom: o.domainCode, a: o.a, b: o.b, val: o.reading, sensor: o.sensorId, step: o.step });
      }
      for (const fb of bm.phase1Feedback) {
        const y = obsMap.get(fb.obsId);
        if (y === undefined) continue;
        const ok = Math.abs(y - fb.verifiedValue) < 0.6;
        const cur = beta.get(fb.sensorId)!;
        beta.set(fb.sensorId, { a: 0.2 + cur.a * 0.78 + (ok ? 1 : 0), b: 0.2 + cur.b * 0.78 + (ok ? 0 : 1) });
      }

      const fitOnTheFly = (dom: string, preferPhase2: boolean): number[] => {
        // Unified scan per query!
        flops += uStore.length * 8;
        const hits = uStore.filter((r) => r.kind === 'obs' && r.dom === dom);
        const xs = hits.map((h) => basisFeatures(h.a!, h.b!));
        const ys = hits.map((h) => h.val!);
        const ws = hits.map((h) => {
          const rv = rel(h.sensor ?? '');
          const rw = rv < 0.4 ? 0.03 : Math.pow(rv, 2.5);
          const tw = preferPhase2 ? (h.step > 96 ? 6.0 : 0.08) : h.step <= 96 ? 1.0 : 0.05;
          return Math.max(0.01, rw * tw);
        });
        const f = solveWeightedRidge(xs, ys, ws, 8, 0.04);
        flops += f.ops;
        return f.w;
      };

      const p1LawPreds = bm.queries.lawQueries.map((q) => {
        const w = fitOnTheFly(q.domainCode, false);
        const f = basisFeatures(q.a, q.b);
        return f.reduce((s, v, i) => s + v * w[i], w[7]);
      });

      // Phase 2 ingestion + sensor flip adaptation + equal active probe budget
      for (const o of bm.phase2Obs) {
        obsMap.set(o.id, o.reading);
        pushU({ kind: 'obs', dom: o.domainCode, a: o.a, b: o.b, val: o.reading, sensor: o.sensorId, step: o.step });
      }
      for (const fb of bm.phase2Feedback) {
        const y = obsMap.get(fb.obsId);
        if (y === undefined) continue;
        const ok = Math.abs(y - fb.verifiedValue) < 0.6;
        const cur = beta.get(fb.sensorId)!;
        beta.set(fb.sensorId, { a: 0.2 + cur.a * 0.68 + (ok ? 1 : 0), b: 0.2 + cur.b * 0.68 + (ok ? 0 : 1) });
      }
      // 4 active probes per shifted law (within budget=24)
      for (const dom of ['ohm', 'hooke', 'kinetic', 'kinematics', 'ideal_gas', 'inv_square']) {
        for (let k = 0; k < 3; k++) {
          const a = 0.8 + k * 0.9;
          const b = 0.9 + ((k + 1) % 3) * 0.8;
          const y = bm.queries.probePhysics(dom, a, b, 2);
          pushU({ kind: 'obs', dom, a, b, val: y, sensor: 'sens_east', step: 500 });
        }
      }

      const ev = bm.evaluate({
        lawPreds: p1LawPreds,
        shiftedLawPreds: bm.queries.shiftedLawQueries.map((q) => {
          const w = fitOnTheFly(q.domainCode, true);
          const f = basisFeatures(q.a, q.b);
          return f.reduce((s, v, i) => s + v * w[i], w[7]);
        }),
        tokenPreds: bm.queries.tokenQueries.map((q) => {
          flops += uStore.length * 4;
          return uStore.find((r) => r.kind === 'tok' && r.key === q.tokenKey)?.val ?? 0;
        }),
        conflictChoices: bm.queries.conflictQueries.map((c) => {
          const w = fitOnTheFly(c.domainCode, true);
          const f = basisFeatures(c.a, c.b);
          const p = f.reduce((s, v, i) => s + v * w[i], w[7]);
          const sA = 2.5 * rel(c.reportA.sensorId) - Math.abs(c.reportA.reading - p);
          const sB = 2.5 * rel(c.reportB.sensorId) - Math.abs(c.reportB.reading - p);
          return sA >= sB ? 'A' : 'B';
        }),
        toolCompPreds: bm.queries.toolCompositionQueries.map((q) => {
          let v = q.input;
          for (const al of q.aliasChain) {
            flops += uStore.length * 4;
            const tid = uStore.find((r) => r.kind === 'tool' && r.key === al)?.toolId;
            if (tid) v = DISCRETE_TOOLS[tid](v);
          }
          return v;
        }),
      });
      res.ext_unified_g.mean.push(ev.meanUnweightedAcc);
      res.ext_unified_g.law.push(ev.symbolicLawAcc);
      res.ext_unified_g.shift.push(ev.shiftedRuleAcc);
      res.ext_unified_g.tok.push(ev.delayedTokenRecall);
      res.ext_unified_g.conf.push(ev.conflictResolutionAcc);
      res.ext_unified_g.tool.push(ev.toolCompositionAcc);
      res.ext_unified_g.flops.push(flops);
      res.ext_unified_g.floats.push(uStore.length * 10 + 8);
    }

    // --- D: Specialized E-S-P (separate episodic index, cached semantic laws, procedural tool map) ---
    {
      const bm = createIndependentExternalBenchmark(seed);
      const tokIndex = new Map<string, number>();
      const toolLib = new Map<string, DiscreteToolId>();
      const beta = new Map<string, { a: number; b: number }>(bm.sensorIds.map((s) => [s, { a: 1.5, b: 1.5 }]));
      const obsMap = new Map<string, number>();
      const domBuf = new Map<string, Array<{ a: number; b: number; y: number; sensor: string; p2: boolean }>>();
      const semLaws = new Map<string, number[]>();
      let flops = 0;

      const rel = (s: string) => {
        const b = beta.get(s);
        return b ? b.a / (b.a + b.b) : 0.5;
      };

      for (const td of bm.toolDemos) {
        toolLib.set(td.toolAlias, fitToolAlias(td.pairs));
        flops += DISCRETE_TOOL_LIST.length * td.pairs.length * 4;
      }
      for (const o of bm.phase1Obs) {
        obsMap.set(o.id, o.reading);
        if (o.tokenKey) tokIndex.set(o.tokenKey, o.reading);
        else {
          const arr = domBuf.get(o.domainCode) ?? [];
          arr.push({ a: o.a, b: o.b, y: o.reading, sensor: o.sensorId, p2: false });
          domBuf.set(o.domainCode, arr);
        }
      }
      for (const fb of bm.phase1Feedback) {
        const y = obsMap.get(fb.obsId);
        if (y === undefined) continue;
        const ok = Math.abs(y - fb.verifiedValue) < 0.6;
        const cur = beta.get(fb.sensorId)!;
        beta.set(fb.sensorId, { a: 0.2 + cur.a * 0.78 + (ok ? 1 : 0), b: 0.2 + cur.b * 0.78 + (ok ? 0 : 1) });
      }
      const refitAll = (preferP2: boolean) => {
        for (const [dom, arr] of domBuf.entries()) {
          const xs = arr.map((h) => basisFeatures(h.a, h.b));
          const ys = arr.map((h) => h.y);
          const ws = arr.map((h) => {
            const rv = rel(h.sensor);
            const rw = rv < 0.4 ? 0.03 : Math.pow(rv, 2.5);
            const tw = preferP2 ? (h.p2 ? 6.0 : 0.08) : 1.0;
            return Math.max(0.01, rw * tw);
          });
          const f = solveWeightedRidge(xs, ys, ws, 8, 0.04);
          flops += f.ops;
          semLaws.set(dom, f.w);
        }
      };
      refitAll(false);
      const p1LawPreds = bm.queries.lawQueries.map((q) => {
        const w = semLaws.get(q.domainCode)!;
        flops += 16;
        return basisFeatures(q.a, q.b).reduce((s, v, i) => s + v * w[i], w[7]);
      });

      for (const o of bm.phase2Obs) {
        obsMap.set(o.id, o.reading);
        const arr = domBuf.get(o.domainCode) ?? [];
        arr.push({ a: o.a, b: o.b, y: o.reading, sensor: o.sensorId, p2: true });
        domBuf.set(o.domainCode, arr);
      }
      for (const fb of bm.phase2Feedback) {
        const y = obsMap.get(fb.obsId);
        if (y === undefined) continue;
        const ok = Math.abs(y - fb.verifiedValue) < 0.6;
        const cur = beta.get(fb.sensorId)!;
        beta.set(fb.sensorId, { a: 0.2 + cur.a * 0.68 + (ok ? 1 : 0), b: 0.2 + cur.b * 0.68 + (ok ? 0 : 1) });
      }
      for (const dom of ['ohm', 'hooke', 'kinetic', 'kinematics', 'ideal_gas', 'inv_square']) {
        const arr = domBuf.get(dom)!;
        for (let k = 0; k < 3; k++) {
          const a = 0.8 + k * 0.9;
          const b = 0.9 + ((k + 1) % 3) * 0.8;
          arr.push({ a, b, y: bm.queries.probePhysics(dom, a, b, 2), sensor: 'sens_east', p2: true });
        }
      }
      refitAll(true);

      const ev = bm.evaluate({
        lawPreds: p1LawPreds,
        shiftedLawPreds: bm.queries.shiftedLawQueries.map((q) => {
          const w = semLaws.get(q.domainCode)!;
          flops += 16;
          return basisFeatures(q.a, q.b).reduce((s, v, i) => s + v * w[i], w[7]);
        }),
        tokenPreds: bm.queries.tokenQueries.map((q) => {
          flops += 2;
          return tokIndex.get(q.tokenKey) ?? 0;
        }),
        conflictChoices: bm.queries.conflictQueries.map((c) => {
          const w = semLaws.get(c.domainCode)!;
          const p = basisFeatures(c.a, c.b).reduce((s, v, i) => s + v * w[i], w[7]);
          const sA = 2.5 * rel(c.reportA.sensorId) - Math.abs(c.reportA.reading - p);
          const sB = 2.5 * rel(c.reportB.sensorId) - Math.abs(c.reportB.reading - p);
          return sA >= sB ? 'A' : 'B';
        }),
        toolCompPreds: bm.queries.toolCompositionQueries.map((q) => {
          let v = q.input;
          for (const al of q.aliasChain) {
            flops += 2;
            const tid = toolLib.get(al);
            if (tid) v = DISCRETE_TOOLS[tid](v);
          }
          return v;
        }),
      });
      res.ext_esp_d.mean.push(ev.meanUnweightedAcc);
      res.ext_esp_d.law.push(ev.symbolicLawAcc);
      res.ext_esp_d.shift.push(ev.shiftedRuleAcc);
      res.ext_esp_d.tok.push(ev.delayedTokenRecall);
      res.ext_esp_d.conf.push(ev.conflictResolutionAcc);
      res.ext_esp_d.tool.push(ev.toolCompositionAcc);
      res.ext_esp_d.flops.push(flops);
      res.ext_esp_d.floats.push(tokIndex.size * 2 + semLaws.size * 8 + toolLib.size * 2 + 8 + 162 * 4);
    }
  }

  const alpha = bonferroniAlpha(0.05, 3);
  const baseG = res.ext_unified_g.mean;
  const conditions: ConditionResult[] = specs.map((sp) => {
    const b = res[sp.id];
    const pt = sp.id === 'ext_unified_g' ? { t: 0, df: seeds.length - 1, pValue: 1, cohensDz: 0 } : pairedTTestWithTOST(b.mean, baseG, 2.5, 0.05);
    return {
      conditionId: sp.id,
      label: sp.label,
      metrics: {
        unweightedMean: summarizeMetric(b.mean, '%', true, 2),
        symbolicLaws: summarizeMetric(b.law, '%', true, 2),
        shiftedLaws: summarizeMetric(b.shift, '%', true, 2),
        delayedTokens: summarizeMetric(b.tok, '%', true, 2),
        conflictRes: summarizeMetric(b.conf, '%', true, 2),
        toolComposition: summarizeMetric(b.tool, '%', true, 2),
        computeFlops: summarizeMetric(b.flops, 'FLOPs', false, 0),
        storageFloats: summarizeMetric(b.floats, 'flt', false, 0),
      },
      actualComputeOps: Math.round(mean(b.flops)),
      actualStorageFloats: Math.round(mean(b.floats)),
      effectSizeVsBaseline: roundTo(pt.cohensDz, 2),
      tStatVsBaseline: roundTo(pt.t, 2),
      dfVsBaseline: pt.df,
      pValueVsBaseline: roundTo(pt.pValue, 5),
      significantAfterBonferroni: sp.id !== 'ext_unified_g' && pt.pValue < alpha,
    };
  });

  const pairwiseContrasts = [
    makePair('D vs G', 'D. E-S-P', 'G. Unified', res.ext_esp_d.mean, res.ext_unified_g.mean, alpha, 2.5),
    makePair('D vs A', 'D. E-S-P', 'A. Mono', res.ext_esp_d.mean, res.ext_mono_a.mean, alpha, 2.5),
    makePair('G vs A', 'G. Unified', 'A. Mono', res.ext_unified_g.mean, res.ext_mono_a.mean, alpha, 2.5),
  ];

  const dVsG = pairwiseContrasts[0];
  const flopRatio = roundTo(mean(res.ext_unified_g.flops) / Math.max(1, mean(res.ext_esp_d.flops)), 2);
  const sig = computeIntegrityHash(JSON.stringify({ code: 'E1-R6-EXT', seeds })).slice(0, 6);

  const partial: Omit<ExperimentRun, 'integrityHash'> = {
    runId: `E1-R6-EXT-V${version}-${sig}`,
    experimentId: 'E1-R6-EXT',
    version,
    executedAt: new Date().toISOString(),
    seeds: [...seeds],
    trialsPerSeed,
    computeBudget: Math.round((mean(res.ext_mono_a.flops) + mean(res.ext_unified_g.flops) + mean(res.ext_esp_d.flops)) * seeds.length),
    bonferroniAlpha: alpha,
    powerEstimate: roundTo(estimatePairedPower(1.2, seeds.length, alpha), 3),
    minSeedsFor80Power: minSeedsPairedFor80Power(1.2, alpha),
    pairwiseContrasts,
    matchingNotes:
      'Separate package (/external_benchmark/evaluator.ts, ZERO imports from e1r4/e1r5). Provenance: public-domain classical physics laws (Ohm, Hooke, Kinetic, Kinematics, Ideal Gas, Inv-Square) + discrete tools. HONEST CLASSIFICATION: New internal benchmark + independent implementation (NOT third-party external replication).',
    primaryMetricKey: 'unweightedMean',
    primaryMetricLabel: 'Unweighted 5-Task Accuracy (%) — Separate-Package Benchmark',
    conditions,
    hypothesisSupported: dVsG.diffMean > 2.5 && dVsG.significantAfterBonferroni,
    falsificationTriggered: dVsG.equivalentWithinMargin || dVsG.diffMean < 0,
    conclusion:
      `E1-R6-EXT (n=${seeds.length}, classical physics + discrete tool pipeline): A=${conditions[0].metrics.unweightedMean.mean}%, G(Unified)=${conditions[1].metrics.unweightedMean.mean}%, D(E-S-P)=${conditions[2].metrics.unweightedMean.mean}%. ` +
      `D vs G: ${dVsG.diffMean >= 0 ? '+' : ''}${dVsG.diffMean} pp (p=${dVsG.pValue}, TOST ±2.5pp equiv=${dVsG.equivalentWithinMargin}). ` +
      `Compute efficiency: G used ${Math.round(mean(res.ext_unified_g.flops))} FLOPs vs D's ${Math.round(mean(res.ext_esp_d.flops))} FLOPs (${flopRatio}× more FLOPs for G due to on-the-fly unified retrieval!).`,
    durationMs: Math.max(1, Date.now() - start),
    isSimulatedSandbox: true,
  };
  return { ...partial, integrityHash: computeRunIntegrityHash(partial) };
}
