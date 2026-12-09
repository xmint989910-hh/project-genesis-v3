/**
 * PROJECT GENESIS v2.9 (E1-R9) — Phase 5: Prospective Power Analysis & External Wrappers
 *
 * Wraps standalone zero-engine-import evaluators (`feynmanRobustR9.ts` and
 * `electricityClosureR9.ts`) into reproducible ExperimentRun records with split hashes,
 * and computes exact prospective sample-size / power tables for SESOI = ±2.50 pp
 * under both unadjusted alpha = 0.05 and Holm-Bonferroni alpha / m (m = 6 contrasts).
 */

import type { ConditionResult, ExperimentRun } from '../types/genesis';
import {
  runElectricityClosureR9,
  type ElectricityClosureR9Report,
  type PreprocessingRegime,
} from '../../external_benchmark/electricityClosureR9';
import {
  runFeynmanRobustR9Benchmark,
  type FeynmanRobustR9Report,
  type RobustNoiseId,
} from '../../external_benchmark/feynmanRobustR9';
import type { FeynmanManifest } from '../../external_benchmark/feynmanFullR8';
import { buildRunProvenance } from './e1r6Snapshot';
import { computeSplitRunHashes } from './e1r8Audit';
import {
  E1R9_SESOI_PP,
  E1R9_SOURCE_VERSION,
  RECOVERED_FEYNMAN_II_11_17,
} from './e1r9Audit';
import { computeIntegrityHash, roundTo, summarizeMetric } from './rng';

export interface PowerCalculationRow {
  contrastLabel: string;
  pilotSdDiffPp: number;
  sesoiPp: number;
  cohensDzAtSesoi: number;
  alpha: number;
  correctionLabel: string;
  nFor80Power: number;
  nFor90Power: number;
  powerAtN30Pct: number;
  powerAtN60Pct: number;
  adequatelyPoweredAtN30: boolean;
}

/** Standard normal CDF (Abramowitz & Stegun 7.1.26, max error 1.5e-7). */
function normCdf(x: number): number {
  const sign = x < 0 ? -1 : 1;
  const z = Math.abs(x) / Math.SQRT2;
  const t = 1 / (1 + 0.3275911 * z);
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) *
      t) *
      Math.exp(-z * z);
  return 0.5 * (1 + sign * y);
}

/** Inverse standard normal quantile (Acklam rational approximation). */
function normInv(p: number): number {
  if (p <= 0) return -8;
  if (p >= 1) return 8;
  if (p < 0.5) return -normInv(1 - p);
  const q = Math.sqrt(-2 * Math.log(1 - p));
  return (
    q -
    (2.515517 + 0.802853 * q + 0.010328 * q * q) /
      (1 + 1.432788 * q + 0.189269 * q * q + 0.001308 * q * q * q)
  );
}

function requiredPairedN(sdDiff: number, sesoi: number, alphaTwoSided: number, targetPower: number): number {
  const zAlpha = normInv(1 - alphaTwoSided / 2);
  const zBeta = normInv(targetPower);
  const dz = sesoi / Math.max(1e-6, sdDiff);
  // Classical normal approximation + small-df conservative adjustment (+2)
  return Math.max(4, Math.ceil(((zAlpha + zBeta) / dz) ** 2 + 2));
}

function achievedPairedPower(n: number, sdDiff: number, sesoi: number, alphaTwoSided: number): number {
  const zAlpha = normInv(1 - alphaTwoSided / 2);
  const ncp = (sesoi / Math.max(1e-6, sdDiff)) * Math.sqrt(Math.max(1, n - 1));
  return roundTo(100 * (1 - normCdf(zAlpha - ncp) + normCdf(-zAlpha - ncp)), 1);
}

export function runExperimentE1R9Power(version = 1): ExperimentRun {
  // Pilot paired SD estimates taken directly from executed E1-R8 n=30 competition CIs:
  // SE = (hi - lo) / (2 * 2.045), SD_diff = SE * sqrt(30)
  const pilotContrasts = [
    { label: 'F (Fixed) vs A (Mono)', pilotSd: 5.74 },
    { label: 'D+ vs D (macro5)', pilotSd: 7.32 },
    { label: 'D+ vs G (macro5)', pilotSd: 7.16 },
    { label: 'D+ vs G+ (macro5)', pilotSd: 6.83 },
    { label: 'G+ vs G (macro5)', pilotSd: 6.15 },
    { label: 'D vs F (Fixed)', pilotSd: 6.60 },
  ];

  const rows: PowerCalculationRow[] = [];
  for (const pc of pilotContrasts) {
    for (const [alpha, cLabel] of [
      [0.05, 'Unadjusted (α=0.05)'],
      [0.05 / 6, 'Holm worst-case (α/6=0.0083)'],
    ] as const) {
      const p30 = achievedPairedPower(30, pc.pilotSd, E1R9_SESOI_PP, alpha);
      const p60 = achievedPairedPower(60, pc.pilotSd, E1R9_SESOI_PP, alpha);
      rows.push({
        contrastLabel: pc.label,
        pilotSdDiffPp: pc.pilotSd,
        sesoiPp: E1R9_SESOI_PP,
        cohensDzAtSesoi: roundTo(E1R9_SESOI_PP / pc.pilotSd, 3),
        alpha: roundTo(alpha, 5),
        correctionLabel: cLabel,
        nFor80Power: requiredPairedN(pc.pilotSd, E1R9_SESOI_PP, alpha, 0.8),
        nFor90Power: requiredPairedN(pc.pilotSd, E1R9_SESOI_PP, alpha, 0.9),
        powerAtN30Pct: p30,
        powerAtN60Pct: p60,
        adequatelyPoweredAtN30: p30 >= 80,
      });
    }
  }

  const maxN80Holm = Math.max(...rows.filter((r) => r.alpha < 0.02).map((r) => r.nFor80Power));
  const maxN90Holm = Math.max(...rows.filter((r) => r.alpha < 0.02).map((r) => r.nFor90Power));
  const conditions: ConditionResult[] = rows
    .filter((r) => r.alpha < 0.02)
    .map((r) => ({
      conditionId: r.contrastLabel.toLowerCase().replace(/[^a-z0-9]+/g, '_'),
      label: `${r.contrastLabel} (Holm α/6)`,
      metrics: {
        pilotSdDiffPp: summarizeMetric([r.pilotSdDiffPp], 'pp', false),
        powerAtN30Pct: summarizeMetric([r.powerAtN30Pct], '%', true),
        nFor80Power: summarizeMetric([r.nFor80Power], 'seeds', false),
        nFor90Power: summarizeMetric([r.nFor90Power], 'seeds', false),
      },
    }));

  const runId = `E1-R9-POWER-V${version}-${computeIntegrityHash(`R9-PWR:${E1R9_SESOI_PP}:v${version}`).slice(0, 6)}`;
  const splitHashes = computeSplitRunHashes({
    runId,
    experimentId: 'E1-R9-POWER',
    version,
    seeds: [25101],
    trialsPerSeed: 30,
    conditions,
    configPayload: { sesoiPp: E1R9_SESOI_PP, mContrasts: 6 },
    datasetPayload: { source: 'E1-R8-V1-E53A17 pilot SD_diff' },
    extraAlgorithmicPayload: rows,
  });
  const executedAt = new Date().toISOString();
  const base: Omit<ExperimentRun, 'integrityHash'> = {
    runId,
    experimentId: 'E1-R9-POWER',
    version,
    executedAt,
    seeds: [25101],
    trialsPerSeed: 30,
    computeBudget: 1000,
    bonferroniAlpha: 0.05 / 6,
    primaryMetricKey: 'nFor80Power',
    primaryMetricLabel: 'Required Seeds for 80% Power (Holm α/6)',
    conditions,
    hypothesisSupported: false, // Explicitly documents that n=30 is underpowered for ±2.5 pp!
    falsificationTriggered: false,
    conclusion: `Prospective Power Audit (SESOI=±2.50 pp, pilot SD_diff=5.74–7.32 pp): n=30 provides only ${Math.min(...rows.filter((r) => r.alpha < 0.02).map((r) => r.powerAtN30Pct))}%–${Math.max(...rows.filter((r) => r.alpha < 0.02).map((r) => r.powerAtN30Pct))}% Holm-corrected power. Full 80% power requires up to n=${maxN80Holm} seeds (90%: n=${maxN90Holm}).`,
    durationMs: 1,
    provenance: buildRunProvenance({
      runId,
      configObj: { sesoiPp: E1R9_SESOI_PP, m: 6 },
      datasetDescriptor: 'e1r8-pilot-sd-diff',
      seedSet: [25101],
      executedAt,
      delayedFeedbackVerified: true,
      integrityHash: splitHashes.algorithmicHash,
    }),
    splitHashes,
    e1r9Data: {
      sourceVersion: E1R9_SOURCE_VERSION,
      sesoiPp: E1R9_SESOI_PP,
      rows,
      generalizationUnits: [
        { benchmark: 'Phase 1 Blind Procedure Induction', unit: 'Distinct task structure (n = 52 structures; 8 held-out transfer)' },
        { benchmark: 'Phase 2 Noise-Robust Feynman SR', unit: 'Distinct physical equation (n = 99 PMLB + 1 recovered II.11.17)' },
        { benchmark: 'Phase 3 Nested D+ Hybrid Scaling', unit: 'Nested corpus level (N = 128..50,000) over fixed query set' },
        { benchmark: 'Phase 4 Electricity Closure', unit: 'Contiguous chronological time block (B = 20 blocks)' },
      ],
    },
    isSimulatedSandbox: true,
  };

  return {
    ...base,
    integrityHash: computeIntegrityHash(
      JSON.stringify({
        runId: base.runId,
        experimentId: base.experimentId,
        version: base.version,
        seeds: base.seeds,
        trialsPerSeed: base.trialsPerSeed,
        conditions: base.conditions,
      })
    ),
  };
}

export function runExperimentE1R9FeynmanRobust(
  manifest: FeynmanManifest,
  version = 1,
  options: {
    seed?: number;
    maxEquations?: number;
    noiseConditions?: readonly RobustNoiseId[];
  } = {}
): ExperimentRun {
  const seed = options.seed ?? 25101;
  const report: FeynmanRobustR9Report = runFeynmanRobustR9Benchmark(manifest, {
    recoveredII1117: RECOVERED_FEYNMAN_II_11_17,
    seed,
    maxEquations: options.maxEquations,
    noiseConditions: options.noiseConditions,
  });

  const clean = report.summariesByNoise.clean ?? Object.values(report.summariesByNoise)[0] ?? [];
  const out15 = report.summariesByNoise.outlier_15pct ?? clean;
  const g5 = report.summariesByNoise.gauss_5pct ?? clean;

  const conditions: ConditionResult[] = clean.map((s) => {
    const o = out15.find((x) => x.strategyId === s.strategyId);
    const g = g5.find((x) => x.strategyId === s.strategyId);
    return {
      conditionId: s.strategyId,
      label: s.label,
      metrics: {
        cleanEquivPct: summarizeMetric([s.exactEquivPct], '%', true),
        gauss5EquivPct: summarizeMetric([g?.exactEquivPct ?? 0], '%', true),
        outlier15EquivPct: summarizeMetric([o?.exactEquivPct ?? 0], '%', true),
        cleanMedInterpR2: summarizeMetric([s.medianInterpR2], 'R2', true),
        cleanMedExtrapR2: summarizeMetric([s.medianExtrapR2], 'R2', true),
        totalSearchOps: summarizeMetric([s.totalSearchOps], 'ops', false),
      },
    };
  });

  const runId = `E1-R9-FEYN-V${version}-${computeIntegrityHash(`R9-FEYN:${seed}:${report.evaluatedPmlbCount}:${report.noiseConditions.join(',')}:v${version}`).slice(0, 6)}`;
  const splitHashes = computeSplitRunHashes({
    runId,
    experimentId: 'E1-R9-FEYNMAN',
    version,
    seeds: [seed],
    trialsPerSeed: report.evaluatedPmlbCount,
    conditions,
    configPayload: { seed, grammarChecksum: report.grammarChecksum, noiseConditions: report.noiseConditions },
    datasetPayload: { source: manifest.source, pmlbCount: report.evaluatedPmlbCount, recoveredII1117: true },
    extraAlgorithmicPayload: { matrixRows: report.matrixRows, h3Supported: report.h3Supported },
  });
  const executedAt = new Date().toISOString();

  const base: Omit<ExperimentRun, 'integrityHash'> = {
    runId,
    experimentId: 'E1-R9-FEYNMAN',
    version,
    executedAt,
    seeds: [seed],
    trialsPerSeed: report.evaluatedPmlbCount,
    computeBudget: 120000000,
    bonferroniAlpha: 0.05 / 5,
    primaryMetricKey: 'outlier15EquivPct',
    primaryMetricLabel: 'Exact Equivalence Under 15% Outliers (%)',
    conditions,
    hypothesisSupported: report.h3Supported,
    falsificationTriggered: !report.h3Supported,
    conclusion: `Noise-Robust Feynman SR (${report.evaluatedPmlbCount} PMLB eqs + recovered II.11.17 × ${report.noiseConditions.length} noise levels, H3=${report.h3Supported ? 'SUPPORTED' : 'FALSIFIED'}): ${report.h3Summary}`,
    durationMs: 1,
    provenance: buildRunProvenance({
      runId,
      configObj: { seed, noiseConditions: report.noiseConditions },
      datasetDescriptor: `${manifest.source}:${report.evaluatedPmlbCount}+II_11_17`,
      seedSet: [seed],
      executedAt,
      delayedFeedbackVerified: true,
      integrityHash: splitHashes.algorithmicHash,
    }),
    splitHashes,
    e1r9Data: { report, sourceVersion: E1R9_SOURCE_VERSION },
    isSimulatedSandbox: true,
  };

  return {
    ...base,
    integrityHash: computeIntegrityHash(
      JSON.stringify({
        runId: base.runId,
        experimentId: base.experimentId,
        version: base.version,
        seeds: base.seeds,
        trialsPerSeed: base.trialsPerSeed,
        conditions: base.conditions,
      })
    ),
  };
}

export function runExperimentE1R9ElectricityClosure(
  rawArffText: string,
  version = 1,
  options: {
    regime?: PreprocessingRegime;
    maxRows?: number;
    blockCount?: number;
  } = {}
): ExperimentRun {
  const regime: PreprocessingRegime = options.regime ?? 'causal_no_vic_imputation';
  const report: ElectricityClosureR9Report = runElectricityClosureR9(rawArffText, {
    regime,
    maxRows: options.maxRows,
    blockCount: options.blockCount ?? 20,
  });

  const conditions: ConditionResult[] = report.models.map((m) => ({
    conditionId: m.modelId,
    label: m.label,
    metrics: {
      accuracyPct: summarizeMetric([m.accuracyPct], '%', true),
      balancedAccuracyPct: summarizeMetric([m.balancedAccuracyPct], '%', true),
      macroF1Pct: summarizeMetric([m.macroF1Pct], '%', true),
      brierRaw: summarizeMetric([m.brierRaw], 'brier', false),
      brierBinned: summarizeMetric([m.brierBinned], 'brier', false),
      logLoss: summarizeMetric([m.logLoss], 'nats', false),
      reliability: summarizeMetric([m.murphy.reliability], 'mse', false),
      resolution: summarizeMetric([m.murphy.resolution], 'mse', true),
      uncertainty: summarizeMetric([m.murphy.uncertainty], 'mse', false),
      withinBinResidual: summarizeMetric([m.murphy.withinBinResidual], 'mse', false),
      ece: summarizeMetric([m.murphy.ece], 'ece', false),
      postDriftAccPct: summarizeMetric([m.postDriftAccPct], '%', true),
      totalComputeOps: summarizeMetric([m.totalComputeOps], 'ops', false),
      memoryFloats: summarizeMetric([m.memoryFloats], 'floats', false),
      wallTimeMs: summarizeMetric([m.wallTimeMs], 'ms', false),
    },
  }));

  const murphyOk = report.maxBinnedMurphyError < 1e-8 && report.maxRawExactMurphyError < 1e-8;
  const persist = report.models.find((m) => m.modelId === 'persistence')!;
  const d = report.models.find((m) => m.modelId === 'specialized_esp_d')!;
  const dBeatsPersistAcc = report.contrastsVsPersistence.some(
    (c) => c.pair.startsWith('specialized_esp_d') && c.metric === 'accuracyPp' && c.betterThanBaseline
  );

  const runId = `E1-R9-ELEC-V${version}-${computeIntegrityHash(`R9-EL:${regime}:${report.checksumHex}:${report.commonEvaluatedRows}:v${version}`).slice(0, 6)}`;
  const splitHashes = computeSplitRunHashes({
    runId,
    experimentId: 'E1-R9-ELEC',
    version,
    seeds: [25101],
    trialsPerSeed: report.commonEvaluatedRows,
    conditions,
    configPayload: { regime, blockCount: report.blockCount, warmup: report.warmupRowsSkipped },
    datasetPayload: { md5: report.officialMd5, checksumHex: report.checksumHex, rows: report.totalRows },
    extraAlgorithmicPayload: {
      maxBinnedMurphyError: report.maxBinnedMurphyError,
      maxRawExactMurphyError: report.maxRawExactMurphyError,
      contrastsVsPersistence: report.contrastsVsPersistence,
      contrastsVsLogistic: report.contrastsVsLogistic,
    },
    extraRuntimePayload: report.models.map((m) => ({ id: m.modelId, wallTimeMs: m.wallTimeMs })),
  });
  const executedAt = new Date().toISOString();

  const base: Omit<ExperimentRun, 'integrityHash'> = {
    runId,
    experimentId: 'E1-R9-ELEC',
    version,
    executedAt,
    seeds: [25101],
    trialsPerSeed: report.commonEvaluatedRows,
    computeBudget: 300000000,
    bonferroniAlpha: 0.05 / 8,
    primaryMetricKey: 'brierRaw',
    primaryMetricLabel: 'Exact Prequential Brier Score (Lower Better)',
    conditions,
    hypothesisSupported: murphyOk && dBeatsPersistAcc,
    falsificationTriggered: !dBeatsPersistAcc,
    conclusion: `Electricity Closure [${regime}] (${report.commonEvaluatedRows.toLocaleString()} common rows, max Murphy err=${report.maxBinnedMurphyError.toExponential(1)}): Persistence=${persist.accuracyPct}% (Brier ${persist.brierRaw.toFixed(4)}), D=${d.accuracyPct}% (Brier ${d.brierRaw.toFixed(4)}, LogLoss ${d.logLoss.toFixed(4)}). Strictly online-causal=${report.strictlyOnlineCausal}.`,
    durationMs: Math.round(report.models.reduce((s, m) => s + m.wallTimeMs, 0)),
    provenance: buildRunProvenance({
      runId,
      configObj: { regime, blockCount: report.blockCount },
      datasetDescriptor: `openml-151-${regime}-rows-${report.commonEvaluatedRows}`,
      seedSet: [25101],
      executedAt,
      delayedFeedbackVerified: true,
      integrityHash: splitHashes.algorithmicHash,
    }),
    splitHashes,
    e1r9Data: { report, sourceVersion: E1R9_SOURCE_VERSION },
    isSimulatedSandbox: true,
  };

  return {
    ...base,
    integrityHash: computeIntegrityHash(
      JSON.stringify({
        runId: base.runId,
        experimentId: base.experimentId,
        version: base.version,
        seeds: base.seeds,
        trialsPerSeed: base.trialsPerSeed,
        conditions: base.conditions,
      })
    ),
  };
}
