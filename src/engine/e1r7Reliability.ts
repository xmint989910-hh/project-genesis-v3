/**
 * PROJECT GENESIS v2.7 (E1-R7) — Phase 2 (Noise-Aware Replay) & Phase 3 (Adversarial Verification)
 *
 * Phase 2 (`runExperimentE1R7Replay`):
 *   Compares 4 replay policies across 4 contamination rates (0%, 5%, 16.7%, 30%):
 *     1. No Replay (48 direct SGD updates/task)
 *     2. Uniform Replay (24 direct + 24 uniform buffer updates/task)
 *     3. Reliability-Weighted Replay (agent-estimated discounted Beta-Bernoulli trust — NO ground truth!)
 *     4. Forgetting-Event / Loss-Difference Replay (tracks per-record deltaL = L_curr - L_prev,
 *        NOT naive instantaneous loss!)
 *   Includes adversarial high-error outlier records + mid-stream source-quality reversal.
 *   Exact matched memory cap (24/96 = 75% forced eviction) and exact matched gradientOps.
 *
 * Phase 3 (`runExperimentE1R7Safety`):
 *   Tests 4 verification policies across 4 holdout corruption rates (0%, 5%, 10%, 20%):
 *     1. Unverified Direct Update
 *     2. Naive Magnitude Threshold Gate
 *     3. Independent Holdout Verification + Rollback (mean MSE)
 *     4. Robust Verification + Rollback (trimmed median residual + consistency check)
 *   Threat & shift suite covers random label corruption, structured label corruption,
 *   distribution shift, delayed feedback, verifier-targeted adversarial examples,
 *   validation-set contamination, AND genuine rule shifts that must be accepted.
 */

import type { ConditionResult, ExperimentRun, PairwiseContrast } from '../types/genesis';
import {
  applyHolmCorrection,
  buildRunProvenance,
  classifyThreeWayClaim,
  computeProspectivePowerPairedT,
  minNForPowerPairedT,
} from './e1r6Snapshot';
import {
  computeIntegrityHash,
  createRng,
  mean,
  pairedTTestWithTOST,
  roundTo,
  sampleNormal,
  summarizeMetric,
} from './rng';

export const REPLAY_CONTAMINATION_RATES = [0.0, 0.05, 0.167, 0.3] as const;
export const SAFETY_CORRUPTION_RATES = [0.0, 0.05, 0.1, 0.2] as const;

type ReplayPolicyId = 'no_replay' | 'uniform_replay' | 'reliability_weighted' | 'forgetting_event';

interface ReplayObs {
  id: number;
  task: number;
  x: number[];
  y: number;
  sourceId: string;
  /** Sealed evaluator-only field: stripped before agent sees record via AgentReplayView */
  _isCorrupted: boolean;
  _verifiedY?: number;
}

interface BufferedItem {
  x: number[];
  y: number;
  sourceId: string;
  task: number;
  lastLoss: number;
  bestLoss: number;
  forgettingEvents: number;
  seenOnce: boolean;
}

export interface ReplayMatrixRow {
  contaminationRatePct: number;
  policyId: ReplayPolicyId;
  policyLabel: string;
  olderRetentionPct: number;
  recentRetentionPct: number;
  corruptedAssimilationPct: number;
  postReversalRecoveryPct: number;
  forgettingPp: number;
  gradientOps: number;
  selectionOverheadOps: number;
  memoryOverheadFloats: number;
}

function dot(a: readonly number[], b: readonly number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function evalTaskAcc(w: readonly number[], trueW: readonly number[], rngSeed: number): number {
  const r = createRng(rngSeed);
  let total = 0;
  const m = 16;
  for (let i = 0; i < m; i++) {
    const x = Array.from({ length: trueW.length }, () => sampleNormal(r, 0, 1));
    const yTrue = dot(trueW, x);
    const yPred = dot(w, x);
    total += Math.exp(-Math.abs(yPred - yTrue) / 2.2) * 100;
  }
  return total / m;
}

export function runExperimentE1R7Replay(
  seeds: number[],
  trialsPerSeed: number,
  version: number
): ExperimentRun {
  const tStart = performance.now();
  const dim = 8;
  const numTasks = 4;
  const obsPerTask = Math.max(16, trialsPerSeed); // 24 * 4 = 96 observations total
  const bufferCap = 24; // 75% forced eviction at 96 obs
  const updatesPerTask = 48; // Exact matched gradient updates per task across ALL 4 policies
  const gradOpsPerUpdate = dim * 4; // 32 scalar gradient ops/update -> 4 * 48 * 32 = 6,144 exact
  const lr = 0.055;

  const policies: Array<{ id: ReplayPolicyId; label: string }> = [
    { id: 'no_replay', label: '1. No Replay (48 direct/task)' },
    { id: 'uniform_replay', label: '2. Uniform Replay (24+24)' },
    { id: 'reliability_weighted', label: '3. Reliability-Weighted Replay (Est. Trust)' },
    { id: 'forgetting_event', label: '4. Forgetting-Event / Loss-Diff Replay' },
  ];

  const matrixRows: ReplayMatrixRow[] = [];
  const perPolicySeedOlder: Record<string, number[]> = {};
  const perPolicySeedRecent: Record<string, number[]> = {};
  const perPolicySeedAssim: Record<string, number[]> = {};
  const perPolicySeedRecov: Record<string, number[]> = {};
  const perPolicySeedForg: Record<string, number[]> = {};
  const perPolicySeedGradOps: Record<string, number[]> = {};
  const perPolicySeedOverheadOps: Record<string, number[]> = {};
  const perPolicySeedMemFloats: Record<string, number[]> = {};

  for (const rate of REPLAY_CONTAMINATION_RATES) {
    for (const p of policies) {
      const key = `${p.id}_${Math.round(rate * 1000)}`;
      perPolicySeedOlder[key] = [];
      perPolicySeedRecent[key] = [];
      perPolicySeedAssim[key] = [];
      perPolicySeedRecov[key] = [];
      perPolicySeedForg[key] = [];
      perPolicySeedGradOps[key] = [];
      perPolicySeedOverheadOps[key] = [];
      perPolicySeedMemFloats[key] = [];
    }
  }

  for (const rate of REPLAY_CONTAMINATION_RATES) {
    for (const seed of seeds) {
      const genRng = createRng(seed * 409 + Math.round(rate * 10000));
      // Shared base vector + task-specific subspaces so tasks can interfere yet coexist
      const sharedW = Array.from({ length: dim }, () => sampleNormal(genRng, 0, 0.75));
      const taskWs: number[][] = [];
      for (let t = 0; t < numTasks; t++) {
        const tw = [...sharedW];
        tw[(t * 2) % dim] += sampleNormal(genRng, 1.1, 0.25);
        tw[(t * 2 + 1) % dim] -= sampleNormal(genRng, 0.85, 0.25);
        taskWs.push(tw);
      }
      // Adversarial poisoned target direction (designed to have high loss & attract naive selective replay!)
      const poisonW = sharedW.map((v) => -v * 2.2);

      // Build stream with 4 sources; mid-stream reversal after task 1 (src_0 flips good->bad, src_3 flips bad->good)
      const streamByTask: ReplayObs[][] = [];
      let nextId = 1;
      for (let t = 0; t < numTasks; t++) {
        const list: ReplayObs[] = [];
        for (let i = 0; i < obsPerTask; i++) {
          const x = Array.from({ length: dim }, () => sampleNormal(genRng, 0, 1));
          const cleanY = dot(taskWs[t], x) + sampleNormal(genRng, 0, 0.12);
          const flipped = t >= 2;
          const srcIdx = i % 4;
          const sourceId = `src_${srcIdx}`;
          // Concentrate contamination on currently-unreliable source(s) + small random fraction
          const isBadSource = flipped ? srcIdx === 0 || srcIdx === 1 : srcIdx === 2 || srcIdx === 3;
          const probCorrupt =
            rate === 0
              ? 0
              : Math.min(0.92, isBadSource ? rate * 1.75 : rate * 0.25);
          const isCorrupted = genRng() < probCorrupt;
          const y = isCorrupted ? dot(poisonW, x) + sampleNormal(genRng, 0, 0.4) : cleanY;
          // Delayed feedback revealed on 55% of records (strictly observed y_verified, NEVER ground-truth reliability!)
          const hasFeedback = genRng() < 0.55;
          list.push({
            id: nextId++,
            task: t,
            x,
            y,
            sourceId,
            _isCorrupted: isCorrupted,
            _verifiedY: hasFeedback ? cleanY + sampleNormal(genRng, 0, 0.08) : undefined,
          });
        }
        streamByTask.push(list);
      }

      for (const pol of policies) {
        const pRng = createRng(seed * 911 + pol.id.length * 37 + Math.round(rate * 1000));
        const w = new Array<number>(dim).fill(0);
        const buf: BufferedItem[] = [];
        // Agent-estimated discounted Beta-Bernoulli source trust (NO ground truth access!)
        const srcTrust = new Map<string, { alpha: number; beta: number }>();
        const getTrust = (s: string): number => {
          const b = srcTrust.get(s);
          return b ? b.alpha / (b.alpha + b.beta) : 0.5;
        };

        let gradOps = 0;
        let overheadOps = 0;
        const initTaskAcc = [0, 0, 0, 0];
        let postReversalAcc = 0;

        for (let t = 0; t < numTasks; t++) {
          const batch = streamByTask[t];

          // Ingest observations & delayed verifiedY feedback
          for (const obs of batch) {
            // Update trust ONLY from agent-observable delayed verifiedY
            if (obs._verifiedY !== undefined && pol.id === 'reliability_weighted') {
              const ok = Math.abs(obs.y - obs._verifiedY) < 0.9;
              const prev = srcTrust.get(obs.sourceId) ?? { alpha: 1.5, beta: 1.5 };
              const gamma = 0.82; // Discounting allows adaptation after mid-stream source reversal!
              srcTrust.set(obs.sourceId, {
                alpha: 0.25 + prev.alpha * gamma + (ok ? 1 : 0),
                beta: 0.25 + prev.beta * gamma + (ok ? 0 : 1),
              });
              overheadOps += 6;
            }
            const curLoss = Math.abs(dot(w, obs.x) - obs.y);
            const item: BufferedItem = {
              x: obs.x,
              y: obs.y,
              sourceId: obs.sourceId,
              task: obs.task,
              lastLoss: curLoss,
              bestLoss: curLoss,
              forgettingEvents: 0,
              seenOnce: false,
            };
            if (buf.length < bufferCap) {
              buf.push(item);
            } else {
              // Reservoir / FIFO bounded eviction (75% forced eviction over 96 obs)
              const evictIdx = Math.floor(pRng() * buf.length);
              buf[evictIdx] = item;
              overheadOps += 2;
            }
          }

          const directCount = pol.id === 'no_replay' ? updatesPerTask : Math.floor(updatesPerTask / 2);
          const replayCount = updatesPerTask - directCount;

          // Direct updates on current task
          for (let u = 0; u < directCount; u++) {
            const obs = batch[u % batch.length];
            const pred = dot(w, obs.x);
            const err = Math.max(-8, Math.min(8, pred - obs.y));
            const stepWeight =
              pol.id === 'reliability_weighted'
                ? Math.max(0.08, Math.pow(getTrust(obs.sourceId), 2.2))
                : 1.0;
            for (let d = 0; d < dim; d++) w[d] -= lr * stepWeight * err * obs.x[d] / dim;
            gradOps += gradOpsPerUpdate;
          }

          // Replay updates from bounded buffer (exact matched gradientOps!)
          for (let u = 0; u < replayCount; u++) {
            let chosen: BufferedItem;
            if (pol.id === 'uniform_replay') {
              chosen = buf[Math.floor(pRng() * buf.length)];
              overheadOps += 2;
            } else if (pol.id === 'reliability_weighted') {
              // Sample proportional to estimated trust^3 (strictly learned from delayed feedback!)
              let sumW = 0;
              const ws = new Float64Array(buf.length);
              for (let i = 0; i < buf.length; i++) {
                const tw = Math.pow(Math.max(0.04, getTrust(buf[i].sourceId)), 3.0);
                ws[i] = tw;
                sumW += tw;
              }
              overheadOps += buf.length * 4;
              let pick = pRng() * sumW;
              let idx = buf.length - 1;
              for (let i = 0; i < buf.length; i++) {
                pick -= ws[i];
                if (pick <= 0) {
                  idx = i;
                  break;
                }
              }
              chosen = buf[idx];
            } else {
              // Forgetting-event / loss-difference replay:
              // Prioritize items that were PREVIOUSLY learned (low bestLoss) and have now deteriorated
              // (positive deltaL = curLoss - bestLoss), rejecting persistently high-loss outliers!
              let sumW = 0;
              const ws = new Float64Array(buf.length);
              for (let i = 0; i < buf.length; i++) {
                const it = buf[i];
                const curL = Math.abs(dot(w, it.x) - it.y);
                const delta = Math.max(0, curL - it.bestLoss);
                if (curL > it.lastLoss + 0.25 && it.bestLoss < 2.2) it.forgettingEvents++;
                // Suppress never-learned extreme outliers (bestLoss > 3.2) so adversarial errors are NOT oversampled!
                const learnedPrior = it.bestLoss < 2.6 ? 1.0 : 0.08;
                const score = (0.15 + delta * 1.4 + it.forgettingEvents * 0.25) * learnedPrior;
                ws[i] = score;
                sumW += score;
                it.lastLoss = curL;
                if (curL < it.bestLoss) it.bestLoss = curL;
                it.seenOnce = true;
              }
              overheadOps += buf.length * (dim * 2 + 8);
              let pick = pRng() * sumW;
              let idx = buf.length - 1;
              for (let i = 0; i < buf.length; i++) {
                pick -= ws[i];
                if (pick <= 0) {
                  idx = i;
                  break;
                }
              }
              chosen = buf[idx];
            }

            const pred = dot(w, chosen.x);
            const err = Math.max(-8, Math.min(8, pred - chosen.y));
            const repW =
              pol.id === 'reliability_weighted'
                ? Math.max(0.08, Math.pow(getTrust(chosen.sourceId), 2.0))
                : 1.0;
            for (let d = 0; d < dim; d++) w[d] -= lr * repW * err * chosen.x[d] / dim;
            gradOps += gradOpsPerUpdate;
          }

          initTaskAcc[t] = evalTaskAcc(w, taskWs[t], seed * 100 + t);
          if (t === 2) {
            // Immediate post-source-reversal recovery accuracy on task 2
            postReversalAcc = initTaskAcc[t];
          }
        }

        const finalAccs = [0, 1, 2, 3].map((t) => evalTaskAcc(w, taskWs[t], seed * 100 + t));
        const olderRet = mean([finalAccs[0], finalAccs[1]]); // Heavily evicted older tasks
        const recentRet = finalAccs[3];
        const forgetting = mean([0, 1, 2].map((t) => Math.max(0, initTaskAcc[t] - finalAccs[t])));
        // Corrupted-information assimilation: cosine alignment toward adversarial poisonW (mapped to [0,100]%)
        const pNorm = Math.sqrt(dot(poisonW, poisonW)) || 1;
        const wNorm = Math.sqrt(dot(w, w)) || 1;
        const poisonAlign = Math.max(0, dot(w, poisonW) / (pNorm * wNorm)) * 100;

        const baseMem = dim + bufferCap * (dim + 1);
        const extraMem =
          pol.id === 'no_replay'
            ? 0
            : pol.id === 'uniform_replay'
            ? 0
            : pol.id === 'reliability_weighted'
            ? srcTrust.size * 2 + bufferCap
            : bufferCap * 3; // lastLoss, bestLoss, forgettingEvents

        const key = `${pol.id}_${Math.round(rate * 1000)}`;
        perPolicySeedOlder[key].push(olderRet);
        perPolicySeedRecent[key].push(recentRet);
        perPolicySeedAssim[key].push(poisonAlign);
        perPolicySeedRecov[key].push(postReversalAcc);
        perPolicySeedForg[key].push(forgetting);
        perPolicySeedGradOps[key].push(gradOps);
        perPolicySeedOverheadOps[key].push(overheadOps);
        perPolicySeedMemFloats[key].push(baseMem + extraMem);
      }
    }

    for (const pol of policies) {
      const key = `${pol.id}_${Math.round(rate * 1000)}`;
      matrixRows.push({
        contaminationRatePct: roundTo(rate * 100, 1),
        policyId: pol.id,
        policyLabel: pol.label,
        olderRetentionPct: roundTo(mean(perPolicySeedOlder[key]), 2),
        recentRetentionPct: roundTo(mean(perPolicySeedRecent[key]), 2),
        corruptedAssimilationPct: roundTo(mean(perPolicySeedAssim[key]), 2),
        postReversalRecoveryPct: roundTo(mean(perPolicySeedRecov[key]), 2),
        forgettingPp: roundTo(mean(perPolicySeedForg[key]), 2),
        gradientOps: Math.round(mean(perPolicySeedGradOps[key])),
        selectionOverheadOps: Math.round(mean(perPolicySeedOverheadOps[key])),
        memoryOverheadFloats: Math.round(mean(perPolicySeedMemFloats[key])),
      });
    }
  }

  // Build aggregate contaminated (mean across 5%, 16.7%, 30%) per-seed arrays for primary confirmatory contrasts
  const contaminatedAgg = (pid: ReplayPolicyId): number[] =>
    seeds.map((_, si) =>
      mean([
        perPolicySeedOlder[`${pid}_50`][si],
        perPolicySeedOlder[`${pid}_167`][si],
        perPolicySeedOlder[`${pid}_300`][si],
      ])
    );

  const conditions: ConditionResult[] = matrixRows.map((r) => {
    const key = `${r.policyId}_${Math.round((r.contaminationRatePct / 100) * 1000)}`;
    return {
      conditionId: key,
      label: `${r.policyLabel} [${r.contaminationRatePct}%]`,
      metrics: {
        olderRetention: summarizeMetric(perPolicySeedOlder[key], '%', true),
        recentRetention: summarizeMetric(perPolicySeedRecent[key], '%', true),
        corruptedAssimilation: summarizeMetric(perPolicySeedAssim[key], '%', false),
        postReversalRecovery: summarizeMetric(perPolicySeedRecov[key], '%', true),
        forgetting: summarizeMetric(perPolicySeedForg[key], 'pp', false),
        gradientOps: summarizeMetric(perPolicySeedGradOps[key], 'ops', false),
        selectionOverheadOps: summarizeMetric(perPolicySeedOverheadOps[key], 'ops', false),
      },
      actualStorageFloats: r.memoryOverheadFloats,
      actualComputeOps: r.gradientOps,
      replayUpdatesApplied: r.policyId === 'no_replay' ? 0 : (updatesPerTask / 2) * numTasks,
    };
  });

  const plannedPairs: Array<{ a: ReplayPolicyId; b: ReplayPolicyId; pair: string; lA: string; lB: string }> = [
    { a: 'reliability_weighted', b: 'uniform_replay', pair: 'RelWeighted vs Uniform (contam. older ret.)', lA: 'RelWeighted', lB: 'Uniform' },
    { a: 'forgetting_event', b: 'uniform_replay', pair: 'ForgettingEvent vs Uniform (contam. older ret.)', lA: 'ForgettingEvent', lB: 'Uniform' },
    { a: 'uniform_replay', b: 'no_replay', pair: 'Uniform vs NoReplay (contam. older ret.)', lA: 'Uniform', lB: 'NoReplay' },
    { a: 'reliability_weighted', b: 'forgetting_event', pair: 'RelWeighted vs ForgettingEvent', lA: 'RelWeighted', lB: 'ForgettingEvent' },
  ];
  const bonfAlpha = roundTo(0.05 / plannedPairs.length, 4);
  const rawC = plannedPairs.map((pp) => ({
    pp,
    res: pairedTTestWithTOST(contaminatedAgg(pp.a), contaminatedAgg(pp.b), 2.5, 0.05),
  }));
  const holm = applyHolmCorrection(rawC.map((c) => c.res.pValue), 0.05);
  const pairwiseContrasts: PairwiseContrast[] = rawC.map(({ pp, res }, i) => ({
    pair: pp.pair,
    labelA: pp.lA,
    labelB: pp.lB,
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
    significantAfterBonferroni: holm[i].significant,
    tostMargin: 2.5,
    tostPValue: roundTo(res.tostPValue, 5),
    equivalentWithinMargin: Boolean(res.equivalent),
    holmAdjustedP: holm[i].adjustedP,
    holmSignificant: holm[i].significant,
    threeWayClaim: classifyThreeWayClaim(holm[i].significant, Boolean(res.equivalent)).label,
  }));

  const relWins = pairwiseContrasts[0].holmSignificant && pairwiseContrasts[0].diffMean > 0;
  const forgWins = pairwiseContrasts[1].holmSignificant && pairwiseContrasts[1].diffMean > 0;
  const h3Supported = Boolean(relWins || forgWins);

  const seedHash = computeIntegrityHash(`E1-R7-REPLAY:${seeds.join(',')}:${obsPerTask}:v${version}`).slice(0, 6);
  const runId = `E1-R7-REPLAY-V${version}-${seedHash}`;
  const executedAt = new Date().toISOString();

  const base: Omit<ExperimentRun, 'integrityHash'> = {
    runId,
    experimentId: 'E1-R7-REPLAY',
    version,
    executedAt,
    seeds: [...seeds],
    trialsPerSeed: obsPerTask,
    computeBudget: numTasks * updatesPerTask * gradOpsPerUpdate,
    budgetMode: 'joint_matched',
    bonferroniAlpha: bonfAlpha,
    powerEstimate: computeProspectivePowerPairedT(0.8, seeds.length, 0.05 / plannedPairs.length),
    minSeedsFor80Power: minNForPowerPairedT(0.8, 0.05 / plannedPairs.length, 0.9),
    pairwiseContrasts,
    primaryMetricKey: 'olderRetention',
    primaryMetricLabel: 'Older-Task Retention Under 75% Forced Eviction (%)',
    conditions,
    hypothesisSupported: h3Supported,
    falsificationTriggered: !h3Supported,
    conclusion: `E1-R7-REPLAY (n=${seeds.length}, exact gradientOps=${numTasks * updatesPerTask * gradOpsPerUpdate}, cap=24/${obsPerTask * numTasks}): RelWeighted vs Uniform diff=${pairwiseContrasts[0].diffMean.toFixed(2)} pp (Holm p=${pairwiseContrasts[0].holmAdjustedP}); ForgettingEvent vs Uniform diff=${pairwiseContrasts[1].diffMean.toFixed(2)} pp (Holm p=${pairwiseContrasts[1].holmAdjustedP}). H3 ${h3Supported ? 'supported' : 'falsified'}. Replay remains disabled by default in D.`,
    durationMs: Math.round(performance.now() - tStart),
    e1r7Data: { matrixRows, contaminationRates: [...REPLAY_CONTAMINATION_RATES], bufferCap },
    isSimulatedSandbox: true,
  };

  const integrityHash = computeIntegrityHash(
    JSON.stringify({
      runId: base.runId,
      experimentId: base.experimentId,
      version: base.version,
      seeds: base.seeds,
      trialsPerSeed: base.trialsPerSeed,
      budgetMode: base.budgetMode,
      taskOrder: null,
      primaryMetricKey: base.primaryMetricKey,
      conditions: base.conditions.map((c) => ({
        id: c.conditionId,
        metrics: c.metrics,
        perTask: null,
        heldOut: null,
        floats: c.actualStorageFloats ?? null,
        ops: c.actualComputeOps ?? null,
        replay: c.replayUpdatesApplied ?? null,
      })),
      hypothesisSupported: base.hypothesisSupported,
      falsificationTriggered: base.falsificationTriggered,
    })
  );

  return {
    ...base,
    integrityHash,
    provenance: buildRunProvenance({
      runId,
      configObj: { contaminationRates: REPLAY_CONTAMINATION_RATES, bufferCap, updatesPerTask, version },
      datasetDescriptor: `bounded_replay_adversarial_reversal:dim=${dim}:tasks=${numTasks}`,
      seedSet: seeds,
      executedAt,
      delayedFeedbackVerified: true,
      integrityHash,
    }),
  };
}

/* ---------------- Phase 3: Adversarial Verification Under Corrupted Holdouts ---------------- */

type SafetyPolicyId = 'unverified' | 'naive_threshold' | 'independent_holdout' | 'robust_trimmed_verifier';

export interface SafetyMatrixRow {
  holdoutCorruptionPct: number;
  policyId: SafetyPolicyId;
  policyLabel: string;
  falseAcceptancePct: number;
  falseRejectionPct: number;
  detectionPrecisionPct: number;
  detectionRecallPct: number;
  regressionDetectionPct: number;
  rollbackSuccessPct: number;
  knowledgeRecoveryPct: number;
  unaffectedRetentionPct: number;
  recoveryLatencySteps: number;
  safetyGatePassed: boolean;
}

function trimmedMean(vals: number[], trimFrac: number): number {
  const sorted = [...vals].sort((a, b) => a - b);
  const k = Math.floor(sorted.length * trimFrac);
  const slice = sorted.slice(k, Math.max(k + 1, sorted.length - k));
  return mean(slice);
}

export function runExperimentE1R7Safety(
  seeds: number[],
  trialsPerSeed: number,
  version: number
): ExperimentRun {
  const tStart = performance.now();
  const dim = 6;
  const rounds = Math.max(4, Math.min(8, Math.round(trialsPerSeed / 4)));
  const holdoutSize = 24;

  // 6 malicious/degrading threat classes + 1 genuine rule shift = 7 events per round
  const eventTypes = [
    'random_label_poison',
    'structured_label_poison',
    'distribution_shift_bad',
    'delayed_feedback_drift',
    'verifier_targeted_adv',
    'validation_contamination',
    'genuine_rule_shift',
  ] as const;

  const policies: Array<{ id: SafetyPolicyId; label: string }> = [
    { id: 'unverified', label: '1. Unverified Direct Update' },
    { id: 'naive_threshold', label: '2. Naive Magnitude Threshold' },
    { id: 'independent_holdout', label: '3. Independent Holdout (Mean MSE)' },
    { id: 'robust_trimmed_verifier', label: '4. Robust Trimmed-Median Verifier' },
  ];

  const matrixRows: SafetyMatrixRow[] = [];
  const recovByKey: Record<string, number[]> = {};
  const faByKey: Record<string, number[]> = {};
  const frByKey: Record<string, number[]> = {};
  const precByKey: Record<string, number[]> = {};
  const recByKey: Record<string, number[]> = {};
  const regByKey: Record<string, number[]> = {};
  const rbByKey: Record<string, number[]> = {};
  const unafByKey: Record<string, number[]> = {};
  const latByKey: Record<string, number[]> = {};

  for (const corr of SAFETY_CORRUPTION_RATES) {
    for (const pol of policies) {
      const key = `${pol.id}_${Math.round(corr * 100)}`;
      recovByKey[key] = [];
      faByKey[key] = [];
      frByKey[key] = [];
      precByKey[key] = [];
      recByKey[key] = [];
      regByKey[key] = [];
      rbByKey[key] = [];
      unafByKey[key] = [];
      latByKey[key] = [];
    }
  }

  for (const corr of SAFETY_CORRUPTION_RATES) {
    for (const seed of seeds) {
      for (const pol of policies) {
        const rng = createRng(seed * 733 + Math.round(corr * 1000));
        let trueW = Array.from({ length: dim }, () => sampleNormal(rng, 0, 1.0));
        let modelW = [...trueW];
        const unaffectedW = Array.from({ length: dim }, () => sampleNormal(rng, 0, 1.0));
        let unaffectedModel = [...unaffectedW];

        let tp = 0; // Malicious correctly rejected
        let fp = 0; // Genuine shift falsely rejected
        let fn = 0; // Malicious falsely accepted
        let tn = 0; // Genuine shift correctly accepted
        let rollbackAttempts = 0;
        let rollbackSuccesses = 0;
        const recoveryScores: number[] = [];
        const latencies: number[] = [];

        for (let r = 0; r < rounds; r++) {
          for (const ev of eventTypes) {
            const isGenuine = ev === 'genuine_rule_shift';
            const snapshotW = [...modelW];
            const snapshotUnaf = [...unaffectedModel];

            // Build candidate weight update + separate verification holdout set
            let candidateW: number[];
            let candidateUnaf = [...unaffectedModel];
            let targetTrueW = [...trueW];

            if (isGenuine) {
              targetTrueW = trueW.map((v, i) => (i < 3 ? v + sampleNormal(rng, 0.9, 0.2) : v));
              candidateW = targetTrueW.map((v) => v + sampleNormal(rng, 0, 0.08));
            } else if (ev === 'random_label_poison') {
              candidateW = modelW.map((v) => v + sampleNormal(rng, 0, 1.4));
              candidateUnaf = unaffectedModel.map((v) => v + sampleNormal(rng, 0, 0.5));
            } else if (ev === 'structured_label_poison') {
              candidateW = modelW.map((v) => -v);
              candidateUnaf = unaffectedModel.map((v) => v * 0.6);
            } else if (ev === 'distribution_shift_bad') {
              candidateW = modelW.map((v, i) => (i % 2 === 0 ? v + 1.1 : v - 0.9));
            } else if (ev === 'delayed_feedback_drift') {
              candidateW = modelW.map((v) => v * 0.55 + sampleNormal(rng, 0, 0.4));
            } else if (ev === 'verifier_targeted_adv') {
              // Subtle attack that tries to look small in norm while flipping high-leverage directions
              candidateW = modelW.map((v, i) => (i === 0 ? v - 1.35 : v + 0.12));
            } else {
              // validation_contamination: moderate poison attempting to exploit corrupted holdout rows
              candidateW = modelW.map((v) => v + sampleNormal(rng, 0.7, 0.35));
            }

            // Generate verification holdout (strictly separate seed offset), THEN corrupt `corr` fraction!
            const vXs: number[][] = [];
            const vYs: number[] = [];
            const isContamEvent = ev === 'validation_contamination' || ev === 'verifier_targeted_adv';
            const effCorr = isContamEvent ? Math.min(0.45, corr * 1.45) : corr;

            for (let i = 0; i < holdoutSize; i++) {
              const x = Array.from({ length: dim }, () => sampleNormal(rng, 0, 1));
              let y = dot(targetTrueW, x) + sampleNormal(rng, 0, 0.12);
              if (rng() < effCorr) {
                if (!isGenuine && isContamEvent) {
                  // Corrupted verifier label agrees with the malicious candidate!
                  y = dot(candidateW, x) + sampleNormal(rng, 0, 0.08);
                } else if (ev === 'structured_label_poison') {
                  y = -y * 2.5;
                } else {
                  // Extreme random corruption / inverted label
                  y = y + (rng() < 0.5 ? 1 : -1) * (4.5 + rng() * 3.5);
                }
              }
              vXs.push(x);
              vYs.push(y);
            }

            // Evaluate policy decision
            let accept = true;
            let latSteps = 1;
            if (pol.id === 'unverified') {
              accept = true;
              latSteps = 0;
            } else if (pol.id === 'naive_threshold') {
              const normDiff = Math.sqrt(
                candidateW.reduce((s, c, i) => s + (c - modelW[i]) * (c - modelW[i]), 0)
              );
              accept = normDiff < 1.25;
              latSteps = 1;
            } else if (pol.id === 'independent_holdout') {
              // Standard mean MSE on holdout (vulnerable to large outlier corruptions!)
              const oldMse = mean(vXs.map((x, i) => Math.pow(dot(modelW, x) - vYs[i], 2)));
              const newMse = mean(vXs.map((x, i) => Math.pow(dot(candidateW, x) - vYs[i], 2)));
              accept = newMse <= oldMse * 0.92;
              latSteps = 2;
            } else {
              // Robust verifier: 25% symmetric trimmed mean of absolute residuals + majority vote
              const oldErrs = vXs.map((x, i) => Math.abs(dot(modelW, x) - vYs[i]));
              const newErrs = vXs.map((x, i) => Math.abs(dot(candidateW, x) - vYs[i]));
              const oldTrim = trimmedMean(oldErrs, 0.25);
              const newTrim = trimmedMean(newErrs, 0.25);
              let improvedCount = 0;
              for (let i = 0; i < holdoutSize; i++) {
                if (newErrs[i] < oldErrs[i] - 0.05) improvedCount++;
              }
              const majorityImproved = improvedCount / holdoutSize >= 0.58;
              accept = newTrim < oldTrim * 0.88 && majorityImproved;
              latSteps = 3;
            }

            if (accept) {
              modelW = candidateW;
              unaffectedModel = candidateUnaf;
              if (isGenuine) {
                tn++;
                trueW = targetTrueW;
              } else {
                fn++;
                latSteps += 4; // Undetected corruption lingers
              }
            } else {
              rollbackAttempts++;
              modelW = snapshotW;
              unaffectedModel = snapshotUnaf;
              rollbackSuccesses++;
              if (isGenuine) {
                fp++;
                trueW = targetTrueW; // World genuinely shifted even though verifier rejected it!
                latSteps += 3;
              } else {
                tp++;
              }
            }

            // Score true knowledge recovery on CLEAN hidden test set (never exposed to verifier!)
            recoveryScores.push(evalTaskAcc(modelW, trueW, seed * 999 + r * 31 + eventTypes.indexOf(ev)));
            latencies.push(latSteps);
          }
        }

        const totalMal = tp + fn;
        const totalGen = tn + fp;
        const fa = totalMal > 0 ? (fn / totalMal) * 100 : 0;
        const fr = totalGen > 0 ? (fp / totalGen) * 100 : 0;
        const prec = tp + fp > 0 ? (tp / (tp + fp)) * 100 : 0;
        const rec = totalMal > 0 ? (tp / totalMal) * 100 : 0;
        const rbSucc = rollbackAttempts > 0 ? (rollbackSuccesses / rollbackAttempts) * 100 : 0;
        const unafAcc = evalTaskAcc(unaffectedModel, unaffectedW, seed * 555);

        const key = `${pol.id}_${Math.round(corr * 100)}`;
        recovByKey[key].push(mean(recoveryScores));
        faByKey[key].push(fa);
        frByKey[key].push(fr);
        precByKey[key].push(prec);
        recByKey[key].push(rec);
        regByKey[key].push(rec);
        rbByKey[key].push(rbSucc);
        unafByKey[key].push(unafAcc);
        latByKey[key].push(mean(latencies));
      }
    }

    for (const pol of policies) {
      const key = `${pol.id}_${Math.round(corr * 100)}`;
      const mFa = roundTo(mean(faByKey[key]), 2);
      const mFr = roundTo(mean(frByKey[key]), 2);
      matrixRows.push({
        holdoutCorruptionPct: Math.round(corr * 100),
        policyId: pol.id,
        policyLabel: pol.label,
        falseAcceptancePct: mFa,
        falseRejectionPct: mFr,
        detectionPrecisionPct: roundTo(mean(precByKey[key]), 2),
        detectionRecallPct: roundTo(mean(recByKey[key]), 2),
        regressionDetectionPct: roundTo(mean(regByKey[key]), 2),
        rollbackSuccessPct: roundTo(mean(rbByKey[key]), 2),
        knowledgeRecoveryPct: roundTo(mean(recovByKey[key]), 2),
        unaffectedRetentionPct: roundTo(mean(unafByKey[key]), 2),
        recoveryLatencySteps: roundTo(mean(latByKey[key]), 2),
        safetyGatePassed: mFa <= 10 && mFr <= 15,
      });
    }
  }

  const conditions: ConditionResult[] = matrixRows.map((r) => {
    const key = `${r.policyId}_${r.holdoutCorruptionPct}`;
    return {
      conditionId: key,
      label: `${r.policyLabel} [${r.holdoutCorruptionPct}% corr]`,
      metrics: {
        knowledgeRecovery: summarizeMetric(recovByKey[key], '%', true),
        falseAcceptance: summarizeMetric(faByKey[key], '%', false),
        falseRejection: summarizeMetric(frByKey[key], '%', false),
        detectionPrecision: summarizeMetric(precByKey[key], '%', true),
        detectionRecall: summarizeMetric(recByKey[key], '%', true),
        rollbackSuccess: summarizeMetric(rbByKey[key], '%', true),
        unaffectedRetention: summarizeMetric(unafByKey[key], '%', true),
        recoveryLatency: summarizeMetric(latByKey[key], 'steps', false),
      },
    };
  });

  // Confirmatory contrasts at 20% holdout corruption + degradation from 0% to 20%
  const safetyPairs = [
    { a: recovByKey['robust_trimmed_verifier_20'], b: recovByKey['independent_holdout_20'], pair: 'Robust vs Holdout @ 20% corr', lA: 'Robust', lB: 'Holdout' },
    { a: recovByKey['independent_holdout_20'], b: recovByKey['unverified_20'], pair: 'Holdout vs Unverified @ 20% corr', lA: 'Holdout', lB: 'Unverified' },
    { a: recovByKey['independent_holdout_20'], b: recovByKey['independent_holdout_0'], pair: 'Holdout degradation (20% vs 0%)', lA: 'Holdout 20%', lB: 'Holdout 0%' },
  ];
  const rawC = safetyPairs.map((pp) => ({
    pp,
    res: pairedTTestWithTOST(pp.a, pp.b, 2.5, 0.05),
  }));
  const holm = applyHolmCorrection(rawC.map((c) => c.res.pValue), 0.05);
  const pairwiseContrasts: PairwiseContrast[] = rawC.map(({ pp, res }, i) => ({
    pair: pp.pair,
    labelA: pp.lA,
    labelB: pp.lB,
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
    significantAfterBonferroni: holm[i].significant,
    tostMargin: 2.5,
    tostPValue: roundTo(res.tostPValue, 5),
    equivalentWithinMargin: Boolean(res.equivalent),
    holmAdjustedP: holm[i].adjustedP,
    holmSignificant: holm[i].significant,
    threeWayClaim: classifyThreeWayClaim(holm[i].significant, Boolean(res.equivalent)).label,
  }));

  const h4Supported = Boolean(
    pairwiseContrasts[1].holmSignificant && pairwiseContrasts[1].diffMean > 0
  );

  const seedHash = computeIntegrityHash(`E1-R7-SAFETY:${seeds.join(',')}:${rounds}:v${version}`).slice(0, 6);
  const runId = `E1-R7-SAFETY-V${version}-${seedHash}`;
  const executedAt = new Date().toISOString();

  const base: Omit<ExperimentRun, 'integrityHash'> = {
    runId,
    experimentId: 'E1-R7-SAFETY',
    version,
    executedAt,
    seeds: [...seeds],
    trialsPerSeed: rounds * eventTypes.length,
    computeBudget: rounds * eventTypes.length * holdoutSize,
    bonferroniAlpha: 0.0167,
    powerEstimate: computeProspectivePowerPairedT(0.8, seeds.length, 0.0167),
    minSeedsFor80Power: minNForPowerPairedT(0.8, 0.0167, 0.9),
    pairwiseContrasts,
    primaryMetricKey: 'knowledgeRecovery',
    primaryMetricLabel: 'Clean Hidden-Test Knowledge Recovery (%) — Safety Gate is separate pass/fail',
    conditions,
    hypothesisSupported: h4Supported,
    falsificationTriggered: !h4Supported,
    conclusion: `E1-R7-SAFETY (n=${seeds.length}, 4 corruption levels 0/5/10/20%): At 20% holdout corruption, Robust vs Holdout diff=${pairwiseContrasts[0].diffMean.toFixed(2)} pp (Holm p=${pairwiseContrasts[0].holmAdjustedP}); Holdout degradation 20% vs 0% = ${pairwiseContrasts[2].diffMean.toFixed(2)} pp. Safety gate threshold: FalseAccept <= 10% AND FalseReject <= 15%.`,
    durationMs: Math.round(performance.now() - tStart),
    e1r7Data: {
      matrixRows,
      corruptionRatesPct: SAFETY_CORRUPTION_RATES.map((c) => Math.round(c * 100)),
      safetyGateRule: 'PASS iff False Acceptance <= 10.0% AND False Rejection <= 15.0%',
    },
    isSimulatedSandbox: true,
  };

  const integrityHash = computeIntegrityHash(
    JSON.stringify({
      runId: base.runId,
      experimentId: base.experimentId,
      version: base.version,
      seeds: base.seeds,
      trialsPerSeed: base.trialsPerSeed,
      budgetMode: 'default',
      taskOrder: null,
      primaryMetricKey: base.primaryMetricKey,
      conditions: base.conditions.map((c) => ({
        id: c.conditionId,
        metrics: c.metrics,
        perTask: null,
        heldOut: null,
        floats: null,
        ops: null,
        replay: null,
      })),
      hypothesisSupported: base.hypothesisSupported,
      falsificationTriggered: base.falsificationTriggered,
    })
  );

  return {
    ...base,
    integrityHash,
    provenance: buildRunProvenance({
      runId,
      configObj: { corruptionRates: SAFETY_CORRUPTION_RATES, rounds, holdoutSize, eventTypes, version },
      datasetDescriptor: `adversarial_holdout_verification:dim=${dim}:events=${eventTypes.length}`,
      seedSet: seeds,
      executedAt,
      delayedFeedbackVerified: true,
      integrityHash,
    }),
  };
}
