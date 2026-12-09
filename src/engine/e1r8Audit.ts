/**
 * PROJECT GENESIS v2.8 (E1-R8) — Phase 0: Validity Audits, 4-Way SESOI & Split Hashes
 *
 * Implements:
 * 0.1 E1-R7 A/F baseline-duplication audit (without modifying frozen E1-R7 records).
 * 0.2 Corrected 4-way SESOI classification separating:
 *     - difference from zero (two-tailed paired t + Holm-Bonferroni)
 *     - practical equivalence (TOST: 90% CI strictly inside [-SESOI, +SESOI])
 *     - exceeds SESOI (minimum-effect test: 95% CI strictly outside [-SESOI, +SESOI])
 *     - inconclusive / boundary-overlapping contrasts.
 * 0.3 Deterministic split hashing: algorithmicHash (ZERO wall-clock dependence),
 *     runtimeProfileHash, datasetProvenanceHash, and configHash.
 */

import type { ExperimentRun } from '../types/genesis';
import { createSealedE1R5Benchmark } from './e1r5Grammar';
import { computeIntegrityHash, createRng, roundTo, sampleNormal } from './rng';
import { getExecutionEnvironmentLabel } from './e1r6Snapshot';

export const E1R8_SOURCE_VERSION = 'genesis-v2.8.0-e1r8';
export const E1R8_SESOI_PP = 2.5;

/** 30 fresh independent paired seeds strictly disjoint from all E1..E1-R7 & validation seeds. */
export const E1R8_DEFAULT_SEEDS: number[] = Array.from({ length: 30 }, (_, i) => 18101 + i * 103);

export type FourWaySesoiCode =
  | 'exceeds_sesoi'
  | 'different_overlaps_sesoi'
  | 'different_yet_equivalent'
  | 'equivalent_within_sesoi'
  | 'inconclusive';

export interface FourWaySesoiResult {
  code: FourWaySesoiCode;
  label: string;
  differentFromZero: boolean;
  equivalentWithinSesoi: boolean;
  exceedsSesoi: boolean;
  minEffectPValue: number;
}

/**
 * Normal-tail helper for directional minimum-effect test against +/- SESOI boundary.
 */
function normalCdfApprox(z: number): number {
  const t = 1 / (1 + 0.2316419 * Math.abs(z));
  const d = 0.3989422804014327 * Math.exp((-z * z) / 2);
  const poly =
    t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  const p = 1 - d * poly;
  return z >= 0 ? p : 1 - p;
}

/**
 * Exact 4-way statistical + SESOI decision rule (Phase 0.2).
 * NEVER labels an effect as "exceeds SESOI" unless the 95% CI lies strictly outside [-sesoi, +sesoi]
 * (or equivalently directional minimum-effect test rejects |delta| <= sesoi).
 */
export function classifyFourWaySesoi(params: {
  diffMean: number;
  sdDiff: number;
  n: number;
  ci95Low: number;
  ci95High: number;
  holmSignificant: boolean;
  equivalentWithinSesoi: boolean;
  sesoiMargin?: number;
}): FourWaySesoiResult {
  const margin = params.sesoiMargin ?? E1R8_SESOI_PP;
  const se = params.n > 1 ? Math.max(1e-9, params.sdDiff / Math.sqrt(params.n)) : 1e9;
  // Minimum-effect test (MET): H0: |mu| <= margin vs H1: |mu| > margin
  const zExcess = (Math.abs(params.diffMean) - margin) / se;
  const minEffectPValue = roundTo(Math.max(0, Math.min(1, 1 - normalCdfApprox(zExcess))), 5);

  const strictlyOutsideCi95 = params.ci95Low > margin || params.ci95High < -margin;
  const exceedsSesoi = Boolean(params.holmSignificant && strictlyOutsideCi95);

  if (params.holmSignificant && params.equivalentWithinSesoi) {
    return {
      code: 'different_yet_equivalent',
      label: 'Differs from zero, yet practically equivalent within +/-2.5 pp SESOI',
      differentFromZero: true,
      equivalentWithinSesoi: true,
      exceedsSesoi: false,
      minEffectPValue,
    };
  }
  if (exceedsSesoi) {
    return {
      code: 'exceeds_sesoi',
      label: 'Differs from zero AND proven to exceed +/-2.5 pp SESOI (95% CI outside boundary)',
      differentFromZero: true,
      equivalentWithinSesoi: false,
      exceedsSesoi: true,
      minEffectPValue,
    };
  }
  if (params.holmSignificant && !params.equivalentWithinSesoi) {
    return {
      code: 'different_overlaps_sesoi',
      label: 'Differs from zero, but 95% CI overlaps +/-2.5 pp SESOI (inconclusive vs SESOI)',
      differentFromZero: true,
      equivalentWithinSesoi: false,
      exceedsSesoi: false,
      minEffectPValue,
    };
  }
  if (!params.holmSignificant && params.equivalentWithinSesoi) {
    return {
      code: 'equivalent_within_sesoi',
      label: 'Practically equivalent within +/-2.5 pp SESOI (not statistically different from zero)',
      differentFromZero: false,
      equivalentWithinSesoi: true,
      exceedsSesoi: false,
      minEffectPValue,
    };
  }
  return {
    code: 'inconclusive',
    label: 'Inconclusive (neither difference from zero nor equivalence established)',
    differentFromZero: false,
    equivalentWithinSesoi: false,
    exceedsSesoi: false,
    minEffectPValue,
  };
}

/** Frozen E1-R7 confirmatory records preserved verbatim for Phase 0.2 re-audit. */
export const E1R7_FROZEN_SNAPSHOT = Object.freeze({
  sourceVersion: 'genesis-v2.7.0-e1r7',
  seedsCount: 30,
  seedRange: '12101..15030 (step 101)',
  runs: Object.freeze({
    algebraic_native: { runId: 'E1-R7-V1-0D7C07', nodeHash: '0335A97010C881D3', chromiumHash: '866605D2A5712A4A' },
    algebraic_matched: { runId: 'E1-R7-V1-C22CE7', nodeHash: '1ED465B95175A4F0' },
    conditional_native: { runId: 'E1-R7-V1-333D9F', nodeHash: '0A7647348C0DBF6B' },
    adversarial_native: { runId: 'E1-R7-V1-4774FB', nodeHash: 'FC75AEF9ADF5F431' },
    retrieval_scaling: { runId: 'E1-R7-SCALE-V1-184891', nodeHash: '88F98E83A6472759' },
    noise_aware_replay: { runId: 'E1-R7-REPLAY-V1-C60342', nodeHash: '8873718EA80850D1' },
    adversarial_safety: { runId: 'E1-R7-SAFETY-V1-7C5530', nodeHash: 'B8F29D5D7FBADFCB' },
    feynman_12: { runId: 'E1-R7-FEYNMAN-V1-001DEE', nodeHash: '30C3C747B5E7AC6F' },
    electricity_legacy_leaked: { runId: 'E1-R7-ELEC-V1-A6539F', nodeHash: 'E7BAEE62615C23A6' },
  }),
  matchedResourceContrastsRaw: Object.freeze([
    {
      pair: 'G+ vs G (macro5, matched)',
      diffMean: -2.511,
      sdDiff: 2.859,
      n: 30,
      ci95Low: -3.579,
      ci95High: -1.442,
      ci90Low: -3.398,
      ci90High: -1.623,
      pValue: 0.00004,
      holmAdjustedP: 0.00012,
      holmSignificant: true,
      tostPValue: 0.508,
      equivalentWithinSesoi: false,
      legacyLabel: 'Statistically different from zero (not equivalent within SESOI) [misread as exceeding SESOI]',
    },
    {
      pair: 'D vs G+ (macro5, matched)',
      diffMean: 2.588,
      sdDiff: 3.749,
      n: 30,
      ci95Low: 1.188,
      ci95High: 3.988,
      ci90Low: 1.425,
      ci90High: 3.751,
      pValue: 0.00072,
      holmAdjustedP: 0.00144,
      holmSignificant: true,
      tostPValue: 0.55072,
      equivalentWithinSesoi: false,
      legacyLabel: 'Statistically different from zero (not equivalent within SESOI) [misread as exceeding SESOI]',
    },
    {
      pair: 'D vs G (macro5, matched)',
      diffMean: 0.077,
      sdDiff: 3.514,
      n: 30,
      ci95Low: -1.209,
      ci95High: 1.364,
      ci90Low: -0.991,
      ci90High: 1.146,
      pValue: 0.90281,
      holmAdjustedP: 0.90281,
      holmSignificant: false,
      tostPValue: 0.0003,
      equivalentWithinSesoi: true,
      legacyLabel: 'Practically equivalent within SESOI (not statistically different from zero)',
    },
    {
      pair: 'G+ vs A (macro5, matched)',
      diffMean: 17.214,
      sdDiff: 4.211,
      n: 30,
      ci95Low: 15.642,
      ci95High: 18.786,
      ci90Low: 15.908,
      ci90High: 18.52,
      pValue: 0,
      holmAdjustedP: 0,
      holmSignificant: true,
      tostPValue: 1,
      equivalentWithinSesoi: false,
      legacyLabel: 'Statistically different from zero (not equivalent within SESOI)',
    },
    {
      pair: 'D vs F (macro5, matched)',
      diffMean: 19.802,
      sdDiff: 4.642,
      n: 30,
      ci95Low: 18.069,
      ci95High: 21.535,
      ci90Low: 18.362,
      ci90High: 21.242,
      pValue: 0,
      holmAdjustedP: 0,
      holmSignificant: true,
      tostPValue: 1,
      equivalentWithinSesoi: false,
      legacyLabel: 'Statistically different from zero (not equivalent within SESOI)',
    },
  ]),
});

export interface CorrectedContrastAuditRow {
  pair: string;
  diffMean: number;
  ci95: [number, number];
  ci90: [number, number];
  holmAdjustedP: number;
  tostPValue: number;
  minEffectPValue: number;
  differentFromZero: boolean;
  equivalentWithinSesoi: boolean;
  exceedsSesoi: boolean;
  legacyLabel: string;
  correctedCode: FourWaySesoiCode;
  correctedLabel: string;
  correctionNote: string;
}

export function auditE1R7MatchedResourceContrasts(): CorrectedContrastAuditRow[] {
  return E1R7_FROZEN_SNAPSHOT.matchedResourceContrastsRaw.map((c) => {
    const fw = classifyFourWaySesoi({
      diffMean: c.diffMean,
      sdDiff: c.sdDiff,
      n: c.n,
      ci95Low: c.ci95Low,
      ci95High: c.ci95High,
      holmSignificant: c.holmSignificant,
      equivalentWithinSesoi: c.equivalentWithinSesoi,
      sesoiMargin: E1R8_SESOI_PP,
    });
    const overlapsBoundary = fw.code === 'different_overlaps_sesoi';
    return {
      pair: c.pair,
      diffMean: c.diffMean,
      ci95: [c.ci95Low, c.ci95High],
      ci90: [c.ci90Low, c.ci90High],
      holmAdjustedP: c.holmAdjustedP,
      tostPValue: c.tostPValue,
      minEffectPValue: fw.minEffectPValue,
      differentFromZero: fw.differentFromZero,
      equivalentWithinSesoi: fw.equivalentWithinSesoi,
      exceedsSesoi: fw.exceedsSesoi,
      legacyLabel: c.legacyLabel,
      correctedCode: fw.code,
      correctedLabel: fw.label,
      correctionNote: overlapsBoundary
        ? `RECLASSIFIED: 95% CI [${c.ci95Low}, ${c.ci95High}] crosses +/-${E1R8_SESOI_PP} pp boundary (min-effect p=${fw.minEffectPValue}). Proven != 0, NOT proven to exceed SESOI.`
        : fw.code === 'exceeds_sesoi'
          ? `CONFIRMED: 95% CI lies strictly outside +/-${E1R8_SESOI_PP} pp boundary.`
          : `CONFIRMED: 90% CI lies strictly inside +/-${E1R8_SESOI_PP} pp boundary.`,
    };
  });
}

/**
 * Phase 0.1 — Versioned audit of E1-R7 A vs F baseline duplication.
 * Mirrors exact E1-R7 SpecializedOrBaselineR7 MLP initialization & update path to inspect
 * parameter checksums, tool calls, and prediction traces without altering frozen E1-R7 code.
 */
export interface BaselineAuditProfile {
  baselineId: 'A' | 'F';
  label: string;
  architectureConfig: string;
  forwardFunction: string;
  trainableParams: number;
  initParamChecksum: string;
  postTrainParamChecksum: string;
  parameterUpdates: number;
  toolInvocations: number;
  retrievedRecords: number;
  optimizerOps: number;
  samplePredictions: number[];
  novelOpToolUsed: boolean;
  distinctFromAOnPrimaryAxes: boolean;
}

export interface E1R7BaselineAuditReport {
  auditVersion: string;
  auditedSourceFile: string;
  auditSeed: number;
  profiles: [BaselineAuditProfile, BaselineAuditProfile];
  identicalInitChecksum: boolean;
  identicalPostTrainChecksum: boolean;
  identicalPrimaryPredictionsCount: number;
  totalSampleQueries: number;
  rootCauseSummary: string;
  remediationInE1R8: string;
}

function runLegacyMlpTrace(seed: number, hidden: number, isF: boolean): BaselineAuditProfile {
  const inputDim = 18;
  const rng = createRng(seed * 17 + 3);
  const scale = Math.sqrt(2 / (inputDim + hidden));
  const w1 = Array.from({ length: hidden * inputDim }, () => sampleNormal(rng, 0, scale));
  const b1 = new Array(hidden).fill(0);
  const w2 = Array.from({ length: hidden }, () => sampleNormal(rng, 0, scale));
  let b2 = 0;

  const checksum = () =>
    computeIntegrityHash(
      [...w1, ...b1, ...w2, b2].map((v) => v.toFixed(8)).join(',')
    );
  const initParamChecksum = checksum();
  const trainableParams = w1.length + b1.length + w2.length + 1;

  const bench = createSealedE1R5Benchmark(seed, 3000, 'algebraic_shifted', 24);
  const m1 = new Array(w1.length).fill(0);
  const v1 = new Array(w1.length).fill(0);
  const m2 = new Array(w2.length).fill(0);
  const v2 = new Array(w2.length).fill(0);
  let step = 0;
  let updates = 0;
  let optOps = 0;
  const lr = 0.014;

  const trainObs = (x: number[], y: number) => {
    step++;
    updates++;
    const h = new Array(hidden).fill(0);
    for (let j = 0; j < hidden; j++) {
      let s = b1[j];
      const base = j * inputDim;
      for (let i = 0; i < inputDim; i++) s += w1[base + i] * (x[i] ?? 0);
      h[j] = Math.tanh(s);
    }
    let out = b2;
    for (let j = 0; j < hidden; j++) out += w2[j] * h[j];
    const err = out - y;
    const bc1 = 1 - Math.pow(0.9, step);
    const bc2 = 1 - Math.pow(0.999, step);
    b2 -= lr * err;
    for (let j = 0; j < hidden; j++) {
      const g2 = err * h[j];
      m2[j] = 0.9 * m2[j] + 0.1 * g2;
      v2[j] = 0.999 * v2[j] + 0.001 * g2 * g2;
      w2[j] -= (lr * (m2[j] / bc1)) / (Math.sqrt(v2[j] / bc2) + 1e-8);
      const dh = err * w2[j] * (1 - h[j] * h[j]);
      b1[j] -= lr * dh;
      const base = j * inputDim;
      for (let i = 0; i < inputDim; i++) {
        const g1 = dh * (x[i] ?? 0);
        const idx = base + i;
        m1[idx] = 0.9 * m1[idx] + 0.1 * g1;
        v1[idx] = 0.999 * v1[idx] + 0.001 * g1 * g1;
        w1[idx] -= (lr * (m1[idx] / bc1)) / (Math.sqrt(v1[idx] / bc2) + 1e-8);
      }
    }
    optOps += trainableParams * 6;
  };

  for (const st of bench.domainStreams) {
    for (const o of st.observations) trainObs([...o.x, ...o.ctx, ...o.key], o.y);
    for (const o of st.phase2Observations) trainObs([...o.x, ...o.ctx, ...o.key], o.y);
  }

  const predict = (x: number[]): number => {
    let out = b2;
    for (let j = 0; j < hidden; j++) {
      let s = b1[j];
      const base = j * inputDim;
      for (let i = 0; i < inputDim; i++) s += w1[base + i] * (x[i] ?? 0);
      out += w2[j] * Math.tanh(s);
    }
    return roundTo(out, 6);
  };

  const samplePredictions = bench.queries.transferQueries
    .slice(0, 8)
    .map((q) => predict([...q.x, ...q.ctx, ...q.key]));

  return {
    baselineId: isF ? 'F' : 'A',
    label: isF ? 'F. Neural MLP + Stateless Tool (E1-R7)' : 'A. Monolithic Parametric (E1-R7)',
    architectureConfig: `SimpleAdamMLP(in=18, hidden=${hidden}, tanh, lr=0.014, seed=${seed}*17+3)`,
    forwardFunction:
      'SpecializedOrBaselineR7.predictRule: if (this.kind !== "D") return this.mlp.predict([...x, ...ctx, ...key])',
    trainableParams,
    initParamChecksum,
    postTrainParamChecksum: checksum(),
    parameterUpdates: updates,
    toolInvocations: isF ? bench.queries.novelOpTasks.length : 0,
    retrievedRecords: 0,
    optimizerOps: optOps,
    samplePredictions,
    novelOpToolUsed: isF,
    distinctFromAOnPrimaryAxes: false,
  };
}

export function runE1R7BaselineDuplicationAudit(seed = 12101): E1R7BaselineAuditReport {
  const hidden = 26; // E1-R7 medium tier mlpHidden
  const profA = runLegacyMlpTrace(seed, hidden, false);
  const profF = runLegacyMlpTrace(seed, hidden, true);
  let identicalCount = 0;
  for (let i = 0; i < profA.samplePredictions.length; i++) {
    if (profA.samplePredictions[i] === profF.samplePredictions[i]) identicalCount++;
  }
  return {
    auditVersion: 'E1-R7-BASELINE-AUDIT-V1',
    auditedSourceFile: 'src/engine/e1r7Retrieval.ts (SpecializedOrBaselineR7)',
    auditSeed: seed,
    profiles: [profA, profF],
    identicalInitChecksum: profA.initParamChecksum === profF.initParamChecksum,
    identicalPostTrainChecksum: profA.postTrainParamChecksum === profF.postTrainParamChecksum,
    identicalPrimaryPredictionsCount: identicalCount,
    totalSampleQueries: profA.samplePredictions.length,
    rootCauseSummary:
      'In E1-R7, A and F shared the exact same class branch (if (this.kind !== "D")), identical MLP seed (seed*17+3), identical observe/predictRule/executeSingleOp/executeDeepComposition/fitCausalModel/resolveContradiction paths, and zero feedback/opDemo training. F ONLY differed inside induceNovelOperator() (+17,328 FLOPs calling synthesizeSharedAst on 2 novel ops), which is NOT one of the five primary endpoints (macro5 uses heldOutGeneralization). Therefore A and F were NOT independent baselines on E1-R7 primary metrics.',
    remediationInE1R8:
      'E1-R8 keeps frozen E1-R7 untouched and introduces a genuinely independent F baseline: distinct neural seed & wider controller capacity, dedicated online operator-prediction MLP trained on opDemos, stateless symbolic AST synthesizer invoked on procedural & novel-op queries, and active causal do(X) tool access.',
  };
}

/**
 * Phase 0.3 — Separate deterministic algorithmic hash from wall-clock runtime profile hash.
 */
const RUNTIME_ONLY_KEYS = new Set([
  'wallLatencyUs',
  'wallTimeMs',
  'wallDurationMs',
  'indexBuildWallMs',
  'wallLatencyMedianUs',
  'wallLatencyP95Us',
  'avgRetrievalLatencyUs',
  'executedAt',
  'executionEnvironment',
  'durationMs',
]);

function stripRuntimeFields(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(stripRuntimeFields);
  if (value && typeof value === 'object') {
    const out: Record<string, unknown> = {};
    for (const k of Object.keys(value as Record<string, unknown>).sort()) {
      if (RUNTIME_ONLY_KEYS.has(k)) continue;
      out[k] = stripRuntimeFields((value as Record<string, unknown>)[k]);
    }
    return out;
  }
  return value;
}

function extractRuntimeFields(value: unknown, prefix = ''): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  if (Array.isArray(value)) {
    value.forEach((v, i) => Object.assign(out, extractRuntimeFields(v, `${prefix}[${i}]`)));
  } else if (value && typeof value === 'object') {
    for (const k of Object.keys(value as Record<string, unknown>).sort()) {
      const val = (value as Record<string, unknown>)[k];
      const path = prefix ? `${prefix}.${k}` : k;
      if (RUNTIME_ONLY_KEYS.has(k)) {
        out[path] = val;
      } else if (val && typeof val === 'object') {
        Object.assign(out, extractRuntimeFields(val, path));
      }
    }
  }
  return out;
}

export function computeSplitRunHashes(params: {
  runId: string;
  experimentId: string;
  version: number;
  seeds: number[];
  trialsPerSeed: number;
  conditions: ExperimentRun['conditions'];
  pairwiseContrasts?: ExperimentRun['pairwiseContrasts'];
  configPayload: unknown;
  datasetPayload: unknown;
  extraAlgorithmicPayload?: unknown;
  extraRuntimePayload?: unknown;
}): {
  algorithmicHash: string;
  runtimeProfileHash: string;
  datasetProvenanceHash: string;
  configHash: string;
} {
  const algoObj = stripRuntimeFields({
    runId: params.runId,
    experimentId: params.experimentId,
    version: params.version,
    seeds: params.seeds,
    trialsPerSeed: params.trialsPerSeed,
    conditions: params.conditions,
    pairwiseContrasts: params.pairwiseContrasts ?? [],
    extra: params.extraAlgorithmicPayload ?? null,
  });
  const runtimeObj = {
    environment: getExecutionEnvironmentLabel(),
    extracted: extractRuntimeFields(params.conditions),
    extra: params.extraRuntimePayload ?? null,
  };
  return {
    algorithmicHash: computeIntegrityHash(JSON.stringify(algoObj)),
    runtimeProfileHash: computeIntegrityHash(JSON.stringify(runtimeObj)),
    datasetProvenanceHash: computeIntegrityHash(JSON.stringify(params.datasetPayload)),
    configHash: computeIntegrityHash(JSON.stringify(params.configPayload)),
  };
}
