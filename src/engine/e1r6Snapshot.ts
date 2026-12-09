/**
 * Permanent frozen reference snapshot and Phase 0 audit for E1-R6 (Project Genesis v2.6),
 * plus Phase 6 confirmatory statistical utilities (Holm-Bonferroni step-down correction,
 * three-way statistical/SESOI claim classification, 90%-power prospective paired-t sizing,
 * and structured run-provenance records).
 *
 * Pre-fix artifacts (where fb.outcomeY was read instead of fb.verifiedY in e1r6.ts lines 521 & 880)
 * are preserved permanently alongside verified post-fix outputs. Never overwrite historical records.
 */

import { computeIntegrityHash, roundTo, tCriticalApprox } from './rng';

export type ThreeWayClaim =
  | 'statistically_different_beyond_sesoi'
  | 'different_yet_practically_equivalent'
  | 'practically_equivalent_no_sig_diff'
  | 'insufficient_evidence';

export type EpistemicLabel =
  | 'Observed'
  | 'Supported interpretation'
  | 'Unresolved'
  | 'Falsified'
  | 'Speculative';

export interface RunProvenance {
  runId: string;
  sourceVersion: string;
  configHash: string;
  datasetHash: string;
  seedSet: number[];
  executedAt: string;
  delayedFeedbackVerified: boolean;
  executionEnvironment: string;
  integrityHash?: string;
}

export interface HolmResult {
  index: number;
  rawP: number;
  adjustedP: number;
  thresholdAlpha: number;
  significant: boolean;
  rank: number;
}

export interface FiveAxisEntry {
  axisId: 'episodic' | 'semantic' | 'procedural' | 'causal' | 'reliability';
  axisLabel: string;
  primaryEndpointLabel: string;
  primaryScore: number;
  unit: string;
  diagnostics: Array<{ label: string; value: number; unit: string }>;
}

export interface FiveAxisProfile {
  conditionId: string;
  label: string;
  axes: FiveAxisEntry[];
  /** Equal-weight 20%-per-axis descriptive macro-average ONLY. Never replaces the 5 axes. */
  descriptiveMacroAvg: number;
  safetyGateStatus: 'not_evaluated' | 'pass' | 'fail';
}

export const GENESIS_SOURCE_VERSION = 'genesis-v2.7.0-e1r7';

export function getExecutionEnvironmentLabel(): string {
  const isNode = typeof process !== 'undefined' && Boolean(process.versions?.node);
  if (isNode) {
    return `Node.js ${process.versions.node} (${process.platform}/${process.arch}) — wall-clock performance.now()`;
  }
  const ua = typeof navigator !== 'undefined' ? navigator.userAgent : 'browser-js';
  return `Browser JS runtime (${ua.slice(0, 64)}) — wall-clock performance.now()`;
}

/**
 * Step-down Holm-Bonferroni multiple-comparison correction.
 * Controls family-wise error rate (FWER) at `familyAlpha` with uniformly greater power than Bonferroni.
 */
export function applyHolmCorrection(pValues: number[], familyAlpha = 0.05): HolmResult[] {
  const m = pValues.length;
  if (m === 0) return [];
  const indexed = pValues.map((rawP, index) => ({
    index,
    rawP: Number.isFinite(rawP) ? Math.max(0, Math.min(1, rawP)) : 1,
  }));
  indexed.sort((a, b) => a.rawP - b.rawP);

  const out: HolmResult[] = new Array(m);
  let rejectedSoFar = true;
  let runningMaxAdj = 0;

  for (let k = 0; k < m; k++) {
    const mult = m - k;
    const thresholdAlpha = familyAlpha / mult;
    const rawAdj = Math.min(1, indexed[k].rawP * mult);
    runningMaxAdj = Math.max(runningMaxAdj, rawAdj);
    const sig = rejectedSoFar && indexed[k].rawP <= thresholdAlpha;
    if (!sig) rejectedSoFar = false;

    out[indexed[k].index] = {
      index: indexed[k].index,
      rawP: indexed[k].rawP,
      adjustedP: roundTo(runningMaxAdj, 6),
      thresholdAlpha: roundTo(thresholdAlpha, 6),
      significant: sig,
      rank: k + 1,
    };
  }
  return out;
}

/**
 * Strictly separates statistical difference from zero vs practical equivalence within the SESOI.
 * Never describes a statistically significant effect as nonsignificant merely because |diff| < SESOI.
 */
export function classifyThreeWayClaim(
  statisticallySignificant: boolean,
  equivalentWithinSesoi: boolean
): { code: ThreeWayClaim; label: string } {
  if (statisticallySignificant && equivalentWithinSesoi) {
    return {
      code: 'different_yet_practically_equivalent',
      label: 'Statistically different from zero, yet practically equivalent within SESOI',
    };
  }
  if (statisticallySignificant && !equivalentWithinSesoi) {
    return {
      code: 'statistically_different_beyond_sesoi',
      label: 'Statistically different from zero (not equivalent within SESOI)',
    };
  }
  if (!statisticallySignificant && equivalentWithinSesoi) {
    return {
      code: 'practically_equivalent_no_sig_diff',
      label: 'Practically equivalent within SESOI (not statistically different from zero)',
    };
  }
  return {
    code: 'insufficient_evidence',
    label: 'Insufficient evidence to establish either difference or equivalence',
  };
}

function normalCdf(z: number): number {
  const t = 1 / (1 + 0.2316419 * Math.abs(z));
  const d = 0.3989422804014327 * Math.exp((-z * z) / 2);
  const poly =
    t * (0.31938153 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  const p = 1 - d * poly;
  return z >= 0 ? p : 1 - p;
}

/**
 * Prospective two-tailed paired Student-t power using shifted-t normal approximation
 * with non-centrality parameter lambda = |d_z| * sqrt(n) and df = n - 1.
 */
export function computeProspectivePowerPairedT(dz: number, n: number, twoTailedAlpha = 0.05): number {
  if (n < 3 || dz <= 0) return twoTailedAlpha;
  const df = n - 1;
  const tCrit = tCriticalApprox(df, twoTailedAlpha);
  const ncp = Math.abs(dz) * Math.sqrt(n);
  // Patnaik / Welch normal approximation to non-central t tail
  const denom = Math.sqrt(1 + (tCrit * tCrit) / (2 * df));
  const zUpper = (ncp - tCrit * (1 - 1 / (4 * df))) / denom;
  const zLower = (-ncp - tCrit * (1 - 1 / (4 * df))) / denom;
  return roundTo(Math.max(0, Math.min(1, normalCdf(zUpper) + normalCdf(zLower))), 4);
}

export function minNForPowerPairedT(
  dz: number,
  twoTailedAlpha = 0.05,
  targetPower = 0.9,
  maxN = 500
): number {
  if (dz <= 0) return maxN;
  for (let n = 4; n <= maxN; n++) {
    if (computeProspectivePowerPairedT(dz, n, twoTailedAlpha) >= targetPower) return n;
  }
  return maxN;
}

export function buildRunProvenance(params: {
  runId: string;
  configObj: unknown;
  datasetDescriptor: string;
  seedSet: number[];
  executedAt: string;
  delayedFeedbackVerified: boolean;
  integrityHash?: string;
}): RunProvenance {
  return {
    runId: params.runId,
    sourceVersion: GENESIS_SOURCE_VERSION,
    configHash: computeIntegrityHash(JSON.stringify(params.configObj)),
    datasetHash: computeIntegrityHash(params.datasetDescriptor),
    seedSet: [...params.seedSet],
    executedAt: params.executedAt,
    delayedFeedbackVerified: params.delayedFeedbackVerified,
    executionEnvironment: getExecutionEnvironmentLabel(),
    integrityHash: params.integrityHash,
  };
}

/**
 * Permanent Phase 0 audit & frozen snapshot of E1-R6 (v2.6), preserving BOTH pre-fix
 * (`fb.outcomeY` undefined) and verified post-fix (`fb.verifiedY`) artifacts.
 */
export const E1R6_FROZEN_SNAPSHOT = Object.freeze({
  auditedAtMilestone: 'v2.7',
  sourceVersionAtFix: 'genesis-v2.6.0-postfix',
  delayedFeedbackBugAudit: {
    defectDescription:
      'UnifiedCognitiveAgentG.observeFeedback (src/engine/e1r6.ts:521) and SpecializedEspAgent.observeFeedback (src/engine/e1r6.ts:880) accessed fb.outcomeY instead of fb.verifiedY (defined on AgentOutcomeFeedback in src/engine/e1r5Grammar.ts:172). Because fb.outcomeY was undefined, Math.abs(rec.y - undefined) < 0.75 evaluated to false on every delayed-feedback call, penalizing every source as inaccurate.',
    detectionMethod: 'Caught by TypeScript strict typecheck (`tsc --noEmit` via `lint_applet`) during v2.6 verification.',
    currentCodebaseOutcomeYOccurrences: 0,
    affectedCodePaths: [
      'src/engine/e1r6.ts:521 (UnifiedCognitiveAgentG.observeFeedback) — FIXED to fb.verifiedY',
      'src/engine/e1r6.ts:880 (SpecializedEspAgent.observeFeedback) — FIXED to fb.verifiedY',
    ],
    unaffectedCodePaths: [
      'src/engine/e1r5Grammar.ts:172,500,561 (always emitted verifiedY)',
      'src/engine/e1r5.ts:697-723 (always consumed fb.verifiedY; E1-R5 unaffected)',
      'src/engine/e1r6.ts runExperimentE1R6Decouple (uses internal ground-truth flip feedback, not AgentOutcomeFeedback.outcomeY)',
      'src/engine/e1r6Reliability.ts (CAL, SAFETY, REPLAY, EXT — never touched AgentOutcomeFeedback.outcomeY)',
    ],
    cachedOutputReuse:
      'No cached or persisted pre-fix outputs were reused in the v2.6 final report. All affected runs (E1-R6 across 3 families and E1-R6-SCALE) were re-executed from scratch after the fix; pre-fix hashes are preserved below strictly as audit artifacts.',
    experimentDisposition: [
      {
        experimentId: 'E1-R6 (algebraic_shifted)',
        affectedByBug: true,
        preFixArtifact: { runId: 'E1-R6-V1-365864', integrityHash: '08839AA06A38D729', G: 87.52, D: 87.60, sourceRelCalG: 58.92, sourceRelCalD: 53.55 },
        postFixVerified: { runId: 'E1-R6-V1-365864', integrityHash: '4AD65986373A9033', G: 91.94, D: 93.36, sourceRelCalG: 86.91, sourceRelCalD: 90.72 },
        reportedInV26: 'post-fix verified',
      },
      {
        experimentId: 'E1-R6 (conditional_branching)',
        affectedByBug: true,
        preFixArtifact: { runId: 'E1-R6-V1-6C581E', integrityHash: 'AAAB872182A92CE9', G: 87.10, D: 87.14 },
        postFixVerified: { runId: 'E1-R6-V1-6C581E', integrityHash: '11B9E4B0EA4195D5', G: 91.71, D: 93.17 },
        reportedInV26: 'post-fix verified',
      },
      {
        experimentId: 'E1-R6 (adversarial_sources)',
        affectedByBug: true,
        preFixArtifact: { runId: 'E1-R6-V1-58FA64', integrityHash: '99AA44A8C27D20FD', G: 87.08, D: 87.17 },
        postFixVerified: { runId: 'E1-R6-V1-58FA64', integrityHash: '9DCECC8BF556D86C', G: 91.36, D: 92.83 },
        reportedInV26: 'post-fix verified',
      },
      {
        experimentId: 'E1-R6-SCALE (algebraic_shifted)',
        affectedByBug: true,
        preFixArtifact: { runId: 'E1-R6-SCALE-V1-3B3F81', integrityHash: 'ABA0B10D8C389991', gHigh: 88.19, dHigh: 87.75 },
        postFixVerified: { runId: 'E1-R6-SCALE-V1-3B3F81', integrityHash: 'CD07FFA049FDB3A1', gHigh: 92.24, dHigh: 93.51 },
        reportedInV26: 'post-fix verified',
      },
      {
        experimentId: 'E1-R6-DECOUPLE',
        affectedByBug: false,
        preFixArtifact: null,
        postFixVerified: { runId: 'E1-R6-DECOUPLE-V1-82F955', integrityHash: 'AE756133CAE3C5D1' },
        reportedInV26: 'unaffected, verified',
      },
      {
        experimentId: 'E1-R6-CAL',
        affectedByBug: false,
        preFixArtifact: null,
        postFixVerified: { runId: 'E1-R6-CAL-V1-D39AB2', integrityHash: 'D1FFEE53FE8A7EB2' },
        reportedInV26: 'unaffected, verified',
      },
      {
        experimentId: 'E1-R6-SAFETY',
        affectedByBug: false,
        preFixArtifact: null,
        postFixVerified: { runId: 'E1-R6-SAFETY-V1-D3DAD9', integrityHash: '200E4B66C9A3F2E4' },
        reportedInV26: 'unaffected, verified',
      },
      {
        experimentId: 'E1-R6-REPLAY',
        affectedByBug: false,
        preFixArtifact: null,
        postFixVerified: { runId: 'E1-R6-REPLAY-V1-01D407', integrityHash: '1102F649C4A04093' },
        reportedInV26: 'unaffected, verified',
      },
      {
        experimentId: 'E1-R6-EXT',
        affectedByBug: false,
        preFixArtifact: null,
        postFixVerified: { runId: 'E1-R6-EXT-V1-325493', integrityHash: '900B46E89558CC7D' },
        reportedInV26: 'unaffected, verified',
      },
    ],
  },
  recoveredStatisticalAssumptions: {
    sampleSizeN: 12,
    independentUnit: 'Random seed (paired common random numbers across architectures, Williams 4x4 carryover-balanced domain order)',
    testSeeds: [9101, 9202, 9303, 9404, 9505, 9606, 9707, 9808, 9909, 10010, 10111, 10212] as const,
    validationSeedsDisjoint: [11101, 11102, 11103, 11104] as const,
    pairedTestDefinition: 'Two-tailed paired Student-t test on per-seed differences d_i = X_A,i - X_B,i with df = n - 1 = 11; t = mean(d) / (sd(d) / sqrt(n)).',
    confidenceIntervalMethod: 'Symmetric Student-t CI: mean(d) +/- t_(0.975, df=11) * (sd(d) / sqrt(n)) for 95% CI; t_(0.95, df=11) for 90% TOST CI.',
    sesoiEquivalenceMarginPp: 2.5,
    tostDefinition: 'Schuirmann Two One-Sided Tests (alpha = 0.05 per side, corresponding to 90% CI fully inside [-2.5, +2.5] percentage points); t_lower = (mean(d) + 2.5) / SE, t_upper = (2.5 - mean(d)) / SE, p_TOST = max(p_lower, p_upper).',
    effectSizeDefinition: 'Paired Cohen d_z = mean(d) / sd(d) (standardized mean difference of paired per-seed deltas).',
    multipleComparisonProcedure: 'Family-wise Bonferroni correction: alpha_adj = 0.05 / K planned contrasts per experiment family.',
    perExperimentAlphas: [
      { experiment: 'E1-R6 (6 planned contrasts)', K: 6, alphaAdj: 0.0083 },
      { experiment: 'E1-R6-DECOUPLE (7 planned contrasts)', K: 7, alphaAdj: 0.0071 },
      { experiment: 'E1-R6-CAL (4 planned contrasts)', K: 4, alphaAdj: 0.0125 },
      { experiment: 'E1-R6-SAFETY (2 planned contrasts)', K: 2, alphaAdj: 0.0250 },
      { experiment: 'E1-R6-REPLAY (3 planned contrasts)', K: 3, alphaAdj: 0.0167 },
      { experiment: 'E1-R6-EXT (3 planned contrasts)', K: 3, alphaAdj: 0.0167 },
    ],
    noteOnPowerAtN12: 'With n = 12 at alpha = 0.0083, prospective power is 0.44 for d_z = 0.80, 0.72 for d_z = 1.00, and 0.90 for d_z = 1.25. Thus E1-R6 was underpowered for small-to-moderate effects; E1-R7 upgrades to n = 30 paired seeds.',
  },
});
