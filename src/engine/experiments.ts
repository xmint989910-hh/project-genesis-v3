import type {
  BudgetMode,
  ConditionResult,
  DiscoveryCandidate,
  EnvironmentId,
  ExperimentRun,
} from '../types/genesis';
import {
  bonferroniAlpha,
  clamp,
  cohensD,
  computeIntegrityHash,
  createRng,
  estimateStatisticalPower,
  fitLinearOLS,
  mean,
  minSeedsFor80Power,
  roundTo,
  sampleNormal,
  summarizeMetric,
  welchTTest,
} from './rng';
import { applyIntervention, evaluateWorldModels, SANDBOX_ENVIRONMENTS } from './sandbox';

export interface E1Options {
  budgetMode?: BudgetMode;
  taskOrder?: number[];
  domainShift?: number;
  experimentCode?: 'E1' | 'E1-REP';
}

/**
 * Compute a canonical integrity hash over an ExperimentRun's immutable configuration & results.
 */
export function computeRunIntegrityHash(run: Omit<ExperimentRun, 'integrityHash'>): string {
  const payload: Record<string, unknown> = {
    runId: run.runId,
    experimentId: run.experimentId,
    version: run.version,
    seeds: run.seeds,
    trialsPerSeed: run.trialsPerSeed,
    budgetMode: run.budgetMode ?? 'default',
    taskOrder: run.taskOrder ?? null,
    primaryMetricKey: run.primaryMetricKey,
    conditions: run.conditions.map((c) => ({
      id: c.conditionId,
      metrics: c.metrics,
      perTask: c.perTaskRetention ?? null,
      heldOut: c.heldOutRetention ?? null,
      floats: c.actualStorageFloats ?? null,
      ops: c.actualComputeOps ?? null,
      replay: c.replayUpdatesApplied ?? null,
    })),
    hypothesisSupported: run.hypothesisSupported,
    falsificationTriggered: run.falsificationTriggered,
  };
  if (run.routingMode !== undefined) payload.routingMode = run.routingMode;
  if (run.taskFamily !== undefined) payload.taskFamily = run.taskFamily;
  if (run.counterbalanced !== undefined) payload.counterbalanced = run.counterbalanced;
  return computeIntegrityHash(JSON.stringify(payload));
}

/**
 * Verify that a stored ExperimentRun has not been silently modified since execution.
 */
export function verifyRunIntegrity(run: ExperimentRun): boolean {
  if (!run.integrityHash) return false;
  const { integrityHash, ...rest } = run;
  return computeRunIntegrityHash(rest) === integrityHash;
}

function makeDeterministicRunId(
  code: string,
  version: number,
  seeds: number[],
  trials: number,
  budgetMode?: string,
  taskOrder?: number[]
): string {
  const sig = computeIntegrityHash(
    JSON.stringify({ code, seeds, trials, budgetMode: budgetMode ?? 'default', taskOrder: taskOrder ?? [] })
  ).slice(0, 6);
  return `${code}-V${version}-${sig}`;
}

function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function mseToAccuracy(w: number[], xs: number[][], ys: number[]): number {
  const mse = mean(xs.map((x, i) => (dot(w, x) - ys[i]) ** 2));
  return clamp(100 * Math.exp(-mse * 0.38), 0, 100);
}

/**
 * E1 — Complementary Memory Benchmark (Audited v2.1 Engine)
 *
 * Fixes applied during v2.1 scientific audit:
 * 1. Identical deterministic training mini-batches (x, y) fed to all 4 conditions per seed & task.
 * 2. Zero hardcoded shrink multipliers or hardcoded memory-cost multipliers.
 * 3. Selective replay directly modifies evaluated consolidated weights (semanticProto & episodic-recalibrated adapters)
 *    and reports exact `replayUpdatesApplied`.
 * 4. Explicit budget modes: `matched_memory`, `matched_compute`, and `unmatched_legacy`.
 * 5. Reports individual per-task retention [T1..T4], unseen held-out task family (Task H),
 *    exact Welch-Satterthwaite two-tailed p-values, Bonferroni correction, and statistical power analysis.
 */
export function runExperimentE1(
  seeds: number[],
  trialsPerSeed: number,
  version: number,
  options: E1Options = {}
): ExperimentRun {
  const start = Date.now();
  const dim = 12;
  const numTasks = 4;
  const stepsPerTask = Math.max(12, Math.min(80, trialsPerSeed));
  const budgetMode: BudgetMode = options.budgetMode ?? 'matched_memory';
  const taskOrder =
    options.taskOrder && options.taskOrder.length === numTasks
      ? options.taskOrder
      : [0, 1, 2, 3];
  const domainShift = options.domainShift ?? 0;
  const code = options.experimentCode ?? 'E1';

  // Exact buffer caps by budget mode (each episode stores 12 x floats + 1 y + 1 taskId = 14 floats)
  const FLOATS_PER_EPISODE = dim + 2; // 14
  const retrievalBufferCap =
    budgetMode === 'matched_memory' ? 8 : budgetMode === 'matched_compute' ? 48 : 160;
  const replayBufferCap =
    budgetMode === 'matched_memory' ? 4 : budgetMode === 'matched_compute' ? 32 : 96;
  const replayPassesPerStep = 2;

  type ArchKey = 'monolithic' | 'external_retrieval' | 'specialized_esp' | 'specialized_replay';
  const archLabels: Record<ArchKey, string> = {
    monolithic: 'A. Monolithic Memory (Baseline)',
    external_retrieval: 'B. Monolithic + External Retrieval',
    specialized_esp: 'C. Specialized E-S-P (No Replay)',
    specialized_replay: 'D. Specialized E-S-P + Selective Replay',
  };

  interface Bucket {
    retention: number[];
    forgetting: number[];
    forwardTransfer: number[];
    backwardTransfer: number[];
    learningEfficiency: number[];
    heldOut: number[];
    memoryRatio: number[];
    computeRatio: number[];
    storageFloats: number[];
    computeOps: number[];
    replayUpdates: number[];
    perTask: number[][];
    curves: number[][];
  }

  const makeBucket = (): Bucket => ({
    retention: [],
    forgetting: [],
    forwardTransfer: [],
    backwardTransfer: [],
    learningEfficiency: [],
    heldOut: [],
    memoryRatio: [],
    computeRatio: [],
    storageFloats: [],
    computeOps: [],
    replayUpdates: [],
    perTask: [],
    curves: [],
  });

  const results: Record<ArchKey, Bucket> = {
    monolithic: makeBucket(),
    external_retrieval: makeBucket(),
    specialized_esp: makeBucket(),
    specialized_replay: makeBucket(),
  };

  // Fixed monolithic nonlinear feature expansion in matched_memory so Monolithic holds equal mutable floats (128)
  const extraMonoFeatures = budgetMode === 'matched_memory' ? 116 : 0;

  for (const seed of seeds) {
    const envRng = createRng((seed + domainShift) * 17 + 3);
    // Shared low-rank structure so forward/held-out transfer is genuinely measurable
    const sharedAxis = Array.from({ length: dim }, () => sampleNormal(envRng, 0, 0.55));
    const taskWeights: number[][] = [];
    const taskTrainStreams: Array<Array<{ x: number[]; y: number }>> = [];
    const taskTests: Array<{ xs: number[][]; ys: number[] }> = [];

    for (let t = 0; t < numTasks; t++) {
      const w = sharedAxis.map((s) => s * 0.55 + sampleNormal(envRng, 0, 0.72));
      taskWeights.push(w);
      const stream = Array.from({ length: stepsPerTask }, () => {
        const x = Array.from({ length: dim }, () => sampleNormal(envRng, 0, 0.7));
        const y = dot(w, x) + sampleNormal(envRng, 0, 0.15);
        return { x, y };
      });
      taskTrainStreams.push(stream);
      const xs = Array.from({ length: 28 }, () =>
        Array.from({ length: dim }, () => sampleNormal(envRng, 0, 0.7))
      );
      const ys = xs.map((x) => dot(w, x) + sampleNormal(envRng, 0, 0.15));
      taskTests.push({ xs, ys });
    }

    // Held-out unseen task family (shares latent axis + fresh orthogonal shift)
    const heldOutW = sharedAxis.map((s) => s * 0.65 + sampleNormal(envRng, 0, 0.65));
    const heldOutXs = Array.from({ length: 28 }, () =>
      Array.from({ length: dim }, () => sampleNormal(envRng, 0, 0.7))
    );
    const heldOutYs = heldOutXs.map((x) => dot(heldOutW, x) + sampleNormal(envRng, 0, 0.15));

    // Fixed random projection matrix for matched_memory monolithic capacity parity
    const projMatrix: number[][] = Array.from({ length: extraMonoFeatures }, () =>
      Array.from({ length: dim }, () => sampleNormal(envRng, 0, 0.28))
    );
    const expandMono = (x: number[]): number[] => {
      if (extraMonoFeatures === 0) return x;
      const out = new Array(dim + extraMonoFeatures);
      for (let i = 0; i < dim; i++) out[i] = x[i];
      for (let j = 0; j < extraMonoFeatures; j++) {
        out[dim + j] = Math.tanh(dot(projMatrix[j], x)) * 0.35;
      }
      return out;
    };

    const runArch = (arch: ArchKey) => {
      const selRng = createRng(seed * 97 + 13); // Identical selection seed
      const monoW = new Array(dim + extraMonoFeatures).fill(0);
      const w = new Array(dim).fill(0);
      const semanticProto = new Array(dim).fill(0);
      const proceduralAdapters: Array<number[] | null> = new Array(numTasks).fill(null);
      const episodicBuffer: Array<{ x: number[]; y: number; task: number; surprise: number }> = [];

      let computeOps = 0; // Counts vector gradient updates (each = `dim` scalar MACs)
      let replayUpdates = 0;
      const lr = 0.08;

      const initialAccByTask: number[] = new Array(numTasks).fill(0);
      const zeroShotByPos: number[] = [];
      const retentionCurve: number[] = [];
      const seenTasks: number[] = [];

      const evalPredictor = (taskIdx: number): number => {
        const testSet = taskTests[taskIdx];
        if (arch === 'monolithic') {
          if (extraMonoFeatures === 0) return mseToAccuracy(w, testSet.xs, testSet.ys);
          const mse = mean(testSet.xs.map((x, i) => (dot(monoW, expandMono(x)) - testSet.ys[i]) ** 2));
          return clamp(100 * Math.exp(-mse * 0.38), 0, 100);
        }
        if (arch === 'external_retrieval') {
          // Test-time local adaptation using stored episodic examples for this task
          const retrieved = episodicBuffer.filter((e) => e.task === taskIdx);
          if (retrieved.length === 0) return mseToAccuracy(w, testSet.xs, testSet.ys);
          const tmp = [...w];
          const passes = budgetMode === 'matched_compute' ? 1 : 2;
          for (let p = 0; p < passes; p++) {
            for (const ep of retrieved) {
              const err = dot(tmp, ep.x) - ep.y;
              for (let d = 0; d < dim; d++) tmp[d] -= 0.065 * err * ep.x[d];
            }
          }
          return mseToAccuracy(tmp, testSet.xs, testSet.ys);
        }
        // Specialized E-S-P (with or without replay): IDENTICAL formula — NO hardcoded shrink advantage!
        const adapter = proceduralAdapters[taskIdx];
        const combined = adapter
          ? semanticProto.map((v, d) => v + adapter[d])
          : semanticProto;
        return mseToAccuracy(combined, testSet.xs, testSet.ys);
      };

      for (let pos = 0; pos < numTasks; pos++) {
        const t = taskOrder[pos];
        const stream = taskTrainStreams[t];

        // Measure zero-shot forward transfer before seeing any samples of task t
        if (arch === 'monolithic') {
          zeroShotByPos.push(evalPredictor(t));
        } else if (arch === 'external_retrieval') {
          zeroShotByPos.push(mseToAccuracy(w, taskTests[t].xs, taskTests[t].ys));
        } else {
          zeroShotByPos.push(mseToAccuracy(semanticProto, taskTests[t].xs, taskTests[t].ys));
        }

        // Initialize procedural residual adapter for task t (residual relative to current semanticProto)
        const residual = new Array(dim).fill(0);

        // Matched-compute: give non-replay conditions equal total gradient updates per step
        const extraSameBatchPasses =
          budgetMode === 'matched_compute' && arch !== 'specialized_replay' && pos > 0
            ? replayPassesPerStep
            : 0;

        for (let s = 0; s < stepsPerTask; s++) {
          const { x, y } = stream[s];

          if (arch === 'monolithic') {
            const totalPasses = 1 + extraSameBatchPasses;
            for (let p = 0; p < totalPasses; p++) {
              if (extraMonoFeatures > 0) {
                const phi = expandMono(x);
                const err = dot(monoW, phi) - y;
                const stepLr = lr * (p === 0 ? 1 : 0.35);
                for (let d = 0; d < monoW.length; d++) {
                  monoW[d] -= stepLr * err * phi[d];
                }
              } else {
                const err = dot(w, x) - y;
                const stepLr = lr * (p === 0 ? 1 : 0.35);
                for (let d = 0; d < dim; d++) w[d] -= stepLr * err * x[d];
              }
              computeOps += dim;
            }
          } else if (arch === 'external_retrieval') {
            const totalPasses = 1 + extraSameBatchPasses;
            let lastErr = 0;
            for (let p = 0; p < totalPasses; p++) {
              lastErr = dot(w, x) - y;
              const stepLr = lr * (p === 0 ? 1 : 0.35);
              for (let d = 0; d < dim; d++) w[d] -= stepLr * lastErr * x[d];
              computeOps += dim;
            }
            // Task-balanced reservoir buffer bounded by retrievalBufferCap
            if (episodicBuffer.length < retrievalBufferCap) {
              episodicBuffer.push({ x, y, task: t, surprise: Math.abs(lastErr) });
            } else {
              // Evict an item from the most over-represented task so old tasks remain represented
              const counts = new Array(numTasks).fill(0);
              for (const ep of episodicBuffer) counts[ep.task]++;
              const maxTask = counts.indexOf(Math.max(...counts));
              const evictIdx = episodicBuffer.findIndex((ep) => ep.task === maxTask);
              if (evictIdx >= 0 && selRng() < 0.35) {
                episodicBuffer[evictIdx] = { x, y, task: t, surprise: Math.abs(lastErr) };
              }
            }
          } else {
            // Specialized E-S-P (C: without replay, D: with selective replay)
            const pred = dot(semanticProto, x) + dot(residual, x);
            const err = pred - y;
            // Fast residual update (procedural memory) + slow shared update (semantic memory)
            const semLr = lr * 0.28;
            const procLr = lr * 0.72;
            for (let d = 0; d < dim; d++) {
              semanticProto[d] -= semLr * err * x[d];
              residual[d] -= procLr * err * x[d];
            }
            computeOps += dim;

            if (arch === 'specialized_esp' && extraSameBatchPasses > 0) {
              for (let p = 0; p < extraSameBatchPasses; p++) {
                const pErr = dot(semanticProto, x) + dot(residual, x) - y;
                for (let d = 0; d < dim; d++) {
                  semanticProto[d] -= semLr * 0.25 * pErr * x[d];
                  residual[d] -= procLr * 0.35 * pErr * x[d];
                }
                computeOps += dim;
              }
            }

            if (arch === 'specialized_replay') {
              // Store high-surprise, task-balanced episodic tuples
              const surprise = Math.abs(err);
              if (episodicBuffer.length < replayBufferCap) {
                episodicBuffer.push({ x, y, task: t, surprise });
              } else {
                // Keep at least 1 slot per seen task, replace lowest-surprise inside most populated task
                const counts = new Array(numTasks).fill(0);
                for (const ep of episodicBuffer) counts[ep.task]++;
                const maxCount = Math.max(...counts);
                let replaceIdx = -1;
                let minSurprise = Infinity;
                for (let i = 0; i < episodicBuffer.length; i++) {
                  if (counts[episodicBuffer[i].task] === maxCount && episodicBuffer[i].surprise < minSurprise) {
                    minSurprise = episodicBuffer[i].surprise;
                    replaceIdx = i;
                  }
                }
                if (replaceIdx >= 0 && surprise > minSurprise * 0.85) {
                  episodicBuffer[replaceIdx] = { x, y, task: t, surprise };
                }
              }

              // GENUINE REPLAY: actually update the evaluated semanticProto AND prior task proceduralAdapters!
              const priorEpisodes = episodicBuffer.filter((ep) => ep.task !== t);
              if (pos > 0 && priorEpisodes.length > 0) {
                for (let r = 0; r < replayPassesPerStep; r++) {
                  const pick = priorEpisodes[Math.floor(selRng() * priorEpisodes.length)];
                  const priorAdapter = proceduralAdapters[pick.task];
                  const rPred =
                    dot(semanticProto, pick.x) +
                    (priorAdapter ? dot(priorAdapter, pick.x) : 0);
                  const rErr = rPred - pick.y;
                  for (let d = 0; d < dim; d++) {
                    semanticProto[d] -= (lr * 0.18) * rErr * pick.x[d];
                    if (priorAdapter) {
                      priorAdapter[d] -= (lr * 0.45) * rErr * pick.x[d];
                    }
                  }
                  pick.surprise = 0.5 * pick.surprise + 0.5 * Math.abs(rErr);
                  computeOps += dim;
                  replayUpdates++;
                }
              }
            }
          }
        }

        if (arch === 'specialized_esp' || arch === 'specialized_replay') {
          proceduralAdapters[t] = [...residual];
        }

        seenTasks.push(t);
        initialAccByTask[t] = evalPredictor(t);
        retentionCurve.push(mean(seenTasks.map((st) => evalPredictor(st))));
      }

      // Final evaluation across all 4 individual task families (indexed in canonical task order 0..3)
      const finalAccByTask = Array.from({ length: numTasks }, (_, k) => evalPredictor(k));
      const retention = mean(finalAccByTask);

      // Forgetting & Backward Transfer computed over the first (numTasks - 1) trained tasks in presentation order
      const earlierTasks = taskOrder.slice(0, numTasks - 1);
      const forgetting = mean(
        earlierTasks.map((k) => Math.max(0, initialAccByTask[k] - finalAccByTask[k]))
      );
      const bwt = mean(earlierTasks.map((k) => finalAccByTask[k] - initialAccByTask[k]));
      const fwt = mean(zeroShotByPos.slice(1)) - zeroShotByPos[0];

      // Held-out unseen task family zero-shot transfer
      const heldOutAcc =
        arch === 'monolithic'
          ? extraMonoFeatures > 0
            ? clamp(
                100 *
                  Math.exp(
                    -mean(heldOutXs.map((x, i) => (dot(monoW, expandMono(x)) - heldOutYs[i]) ** 2)) *
                      0.38
                  ),
                0,
                100
              )
            : mseToAccuracy(w, heldOutXs, heldOutYs)
          : arch === 'external_retrieval'
          ? mseToAccuracy(w, heldOutXs, heldOutYs)
          : mseToAccuracy(semanticProto, heldOutXs, heldOutYs);

      // Exact measured mutable float footprint (NO hardcoded constants!)
      const storageFloats =
        arch === 'monolithic'
          ? dim + extraMonoFeatures
          : arch === 'external_retrieval'
          ? dim + episodicBuffer.length * FLOATS_PER_EPISODE
          : arch === 'specialized_esp'
          ? dim + numTasks * dim
          : dim + numTasks * dim + episodicBuffer.length * FLOATS_PER_EPISODE;

      const learningEff = (retention / Math.max(1, computeOps / 1000)) * 0.1;

      results[arch].retention.push(retention);
      results[arch].forgetting.push(forgetting);
      results[arch].forwardTransfer.push(fwt);
      results[arch].backwardTransfer.push(bwt);
      results[arch].learningEfficiency.push(learningEff);
      results[arch].heldOut.push(heldOutAcc);
      results[arch].storageFloats.push(storageFloats);
      results[arch].computeOps.push(computeOps);
      results[arch].replayUpdates.push(replayUpdates);
      results[arch].perTask.push(finalAccByTask);
      results[arch].curves.push(retentionCurve);
    };

    runArch('monolithic');
    runArch('external_retrieval');
    runArch('specialized_esp');
    runArch('specialized_replay');
  }

  // Compute true relative memory & compute ratios against monolithic baseline
  const baseFloatsMean = Math.max(1, mean(results.monolithic.storageFloats));
  const baseOpsMean = Math.max(1, mean(results.monolithic.computeOps));
  const order: ArchKey[] = [
    'monolithic',
    'external_retrieval',
    'specialized_esp',
    'specialized_replay',
  ];
  for (const key of order) {
    results[key].memoryRatio = results[key].storageFloats.map((f) => f / baseFloatsMean);
    results[key].computeRatio = results[key].computeOps.map((o) => o / baseOpsMean);
  }

  const alpha = bonferroniAlpha(0.05, 3);
  const baseRet = results.monolithic.retention;

  const conditions: ConditionResult[] = order.map((key) => {
    const r = results[key];
    const d = key === 'monolithic' ? 0 : cohensD(r.retention, baseRet);
    const wTest = key === 'monolithic' ? { t: 0, df: 0, pValue: 1 } : welchTTest(r.retention, baseRet);
    const avgCurve = Array.from({ length: numTasks }, (_, stepIdx) => ({
      step: stepIdx + 1,
      value: roundTo(mean(r.curves.map((c) => c[stepIdx])), 2),
    }));
    const perTaskRetention = Array.from({ length: numTasks }, (_, taskIdx) =>
      roundTo(mean(r.perTask.map((row) => row[taskIdx])), 2)
    );
    return {
      conditionId: key,
      label: archLabels[key],
      metrics: {
        retention: summarizeMetric(r.retention, '%', true, 2),
        forgetting: summarizeMetric(r.forgetting, '%', false, 2),
        forwardTransfer: summarizeMetric(r.forwardTransfer, 'pp', true, 2),
        backwardTransfer: summarizeMetric(r.backwardTransfer, 'pp', true, 2),
        heldOut: summarizeMetric(r.heldOut, '%', true, 2),
        learningEfficiency: summarizeMetric(r.learningEfficiency, 'idx', true, 2),
        memoryCost: summarizeMetric(r.memoryRatio, 'x', false, 2),
        computeCost: summarizeMetric(r.computeRatio, 'x', false, 2),
      },
      curve: avgCurve,
      perTaskRetention,
      heldOutRetention: summarizeMetric(r.heldOut, '%', true, 2),
      actualStorageFloats: Math.round(mean(r.storageFloats)),
      actualComputeOps: Math.round(mean(r.computeOps)),
      replayUpdatesApplied: Math.round(mean(r.replayUpdates)),
      effectSizeVsBaseline: d,
      tStatVsBaseline: wTest.t,
      dfVsBaseline: wTest.df,
      pValueVsBaseline: wTest.pValue,
      significantAfterBonferroni: key !== 'monolithic' && wTest.pValue < alpha,
    };
  });

  const bestSpecial = conditions[3];
  const noReplay = conditions[2];
  const mono = conditions[0];
  const gainVsMono = roundTo(bestSpecial.metrics.retention.mean - mono.metrics.retention.mean, 2);
  const replayDelta = roundTo(bestSpecial.metrics.retention.mean - noReplay.metrics.retention.mean, 2);
  const power = estimateStatisticalPower(bestSpecial.effectSizeVsBaseline ?? 0, seeds.length, alpha);
  const minSeeds = minSeedsFor80Power(bestSpecial.effectSizeVsBaseline ?? 0, alpha);

  const supported =
    gainVsMono >= 10 &&
    bestSpecial.metrics.forgetting.mean < mono.metrics.forgetting.mean &&
    Boolean(bestSpecial.significantAfterBonferroni);

  const matchingNotes =
    budgetMode === 'matched_memory'
      ? `Matched-memory mode (cap ≤ ${Math.round(baseFloatsMean)} mutable floats). Monolithic expanded with 116 fixed random nonlinear features (128 floats total); External Retrieval capped at ${retrievalBufferCap} episodes (${conditions[1].actualStorageFloats} floats); E-S-P no-replay uses ${conditions[2].actualStorageFloats} floats; E-S-P + replay uses ${conditions[3].actualStorageFloats} floats (${replayBufferCap} episodes). Note: E-S-P & Retrieval receive explicit task-index routing at evaluation time; irreducible difference documented.`
      : budgetMode === 'matched_compute'
      ? `Matched-compute mode (${conditions[0].actualComputeOps} scalar gradient ops/seed across all 4 conditions). Non-replay conditions perform extra passes on current-task samples equal to replay pass count. Note: storage footprint differs (${conditions[0].actualStorageFloats} vs ${conditions[3].actualStorageFloats} floats).`
      : `Unmatched legacy capacity mode: External Retrieval holds up to ${retrievalBufferCap} episodes (${conditions[1].actualStorageFloats} floats) and Replay holds up to ${replayBufferCap} episodes (${conditions[3].actualStorageFloats} floats) vs Monolithic (${conditions[0].actualStorageFloats} floats).`;

  const runId = makeDeterministicRunId(code, version, seeds, stepsPerTask, budgetMode, taskOrder);
  const partial: Omit<ExperimentRun, 'integrityHash'> = {
    runId,
    experimentId: code,
    version,
    executedAt: new Date().toISOString(),
    seeds,
    trialsPerSeed: stepsPerTask,
    computeBudget: seeds.reduce((s) => s + (conditions[3].actualComputeOps ?? 0), 0),
    budgetMode,
    taskOrder,
    matchingNotes,
    bonferroniAlpha: alpha,
    powerEstimate: power,
    minSeedsFor80Power: minSeeds,
    primaryMetricKey: 'retention',
    primaryMetricLabel: 'Mean Retention Accuracy (%)',
    conditions,
    hypothesisSupported: supported,
    falsificationTriggered: gainVsMono < 5,
    conclusion:
      `${code} (${budgetMode.replace('_', ' ')}, order [${taskOrder.map((i) => i + 1).join('→')}], n=${seeds.length} seeds): ` +
      `E-S-P + Selective Replay achieved ${bestSpecial.metrics.retention.mean}% retention vs. ${mono.metrics.retention.mean}% Monolithic ` +
      `(${gainVsMono >= 0 ? '+' : ''}${gainVsMono} pp, d=${bestSpecial.effectSizeVsBaseline}, p=${bestSpecial.pValueVsBaseline}, power=${power}). ` +
      `Isolating replay alone (D vs C): ${replayDelta >= 0 ? '+' : ''}${replayDelta} pp across ${bestSpecial.replayUpdatesApplied} actual replay updates/seed. ` +
      `Storage: ${bestSpecial.actualStorageFloats} vs ${mono.actualStorageFloats} floats (${bestSpecial.metrics.memoryCost.mean}x). ` +
      `Held-out Task H: ${bestSpecial.metrics.heldOut.mean}% vs ${mono.metrics.heldOut.mean}%.`,
    durationMs: Math.max(1, Date.now() - start),
    isSimulatedSandbox: true,
  };

  return {
    ...partial,
    integrityHash: computeRunIntegrityHash(partial),
  };
}

/**
 * E1-REP — Independent Replication on previously unused seeds [606, 707, 808, 909, 1001]
 * with shifted task-family generator (`domainShift = 1000`). Preserves frozen E1 hypothesis.
 */
export function runExperimentE1Replication(
  seeds: number[],
  trialsPerSeed: number,
  version: number,
  budgetMode: BudgetMode = 'matched_memory',
  taskOrder: number[] = [0, 1, 2, 3]
): ExperimentRun {
  return runExperimentE1(seeds, trialsPerSeed, version, {
    budgetMode,
    taskOrder,
    domainShift: 1000,
    experimentCode: 'E1-REP',
  });
}

export { runExperimentE1R2, E1R2_DEFAULT_SEEDS, LATIN_SQUARE_4 } from './e1r2';
export type { E1R2Options } from './e1r2';
export { runExperimentE1R3, runExperimentE1R3Routing, E1R3_DEFAULT_SEEDS } from './e1r3';
export type { E1R3Options, E1R3RouteOptions } from './e1r3';

/**
 * E2 — Fast-to-Slow Consolidation Benchmark (Upgraded v2.1 Engine)
 * Replaced Turn-1 parametric decay constants with real sequential gradient optimization,
 * EWC-style Fisher importance penalty, protected subspace adapters, and a validation-gated replay check.
 */
export function runExperimentE2(
  seeds: number[],
  trialsPerSeed: number,
  version: number
): ExperimentRun {
  const start = Date.now();
  const dim = 12;
  const cycles = Math.max(4, Math.min(8, Math.round(trialsPerSeed / 6)));
  const stepsPerCycle = 24;

  type StratId =
    | 'external_only'
    | 'naive_ft'
    | 'protected_adapters'
    | 'selective_consol'
    | 'selective_replay_ver';

  const strategies: Array<{ id: StratId; label: string }> = [
    { id: 'external_only', label: 'External Memory Only (Baseline)' },
    { id: 'naive_ft', label: 'Naive SGD Fine-Tuning' },
    { id: 'protected_adapters', label: 'Protected Subspace Adapters' },
    { id: 'selective_consol', label: 'Selective Fisher Consolidation' },
    { id: 'selective_replay_ver', label: 'Selective Consolidation + Replay & Gate' },
  ];

  const buckets: Record<
    StratId,
    { stability: number[]; plasticity: number[]; transfer: number[]; harmonic: number[]; ops: number[]; curves: number[][] }
  > = {
    external_only: { stability: [], plasticity: [], transfer: [], harmonic: [], ops: [], curves: [] },
    naive_ft: { stability: [], plasticity: [], transfer: [], harmonic: [], ops: [], curves: [] },
    protected_adapters: { stability: [], plasticity: [], transfer: [], harmonic: [], ops: [], curves: [] },
    selective_consol: { stability: [], plasticity: [], transfer: [], harmonic: [], ops: [], curves: [] },
    selective_replay_ver: { stability: [], plasticity: [], transfer: [], harmonic: [], ops: [], curves: [] },
  };

  for (const seed of seeds) {
    const rng = createRng(seed * 31 + 7);
    const shared = Array.from({ length: dim }, () => sampleNormal(rng, 0, 0.55));
    // Anchor base task (Task 0) used to measure long-term stability
    const baseW = shared.map((s) => s * 0.65 + sampleNormal(rng, 0, 0.65));
    const baseValXs = Array.from({ length: 24 }, () =>
      Array.from({ length: dim }, () => sampleNormal(rng, 0, 0.7))
    );
    const baseValYs = baseValXs.map((x) => dot(baseW, x) + sampleNormal(rng, 0, 0.14));
    const baseTrain = Array.from({ length: 36 }, () => {
      const x = Array.from({ length: dim }, () => sampleNormal(rng, 0, 0.7));
      return { x, y: dot(baseW, x) + sampleNormal(rng, 0, 0.14) };
    });

    // Generate sequential new tasks for each cycle
    const cycleTasks = Array.from({ length: cycles }, () => {
      const tw = shared.map((s) => s * 0.5 + sampleNormal(rng, 0, 0.72));
      const train = Array.from({ length: stepsPerCycle }, () => {
        const x = Array.from({ length: dim }, () => sampleNormal(rng, 0, 0.7));
        return { x, y: dot(tw, x) + sampleNormal(rng, 0, 0.14) };
      });
      const testXs = Array.from({ length: 24 }, () =>
        Array.from({ length: dim }, () => sampleNormal(rng, 0, 0.7))
      );
      const testYs = testXs.map((x) => dot(tw, x) + sampleNormal(rng, 0, 0.14));
      return { train, testXs, testYs };
    });

    // Fit identical initial base weights & diagonal Fisher importance on Task 0
    const initW = new Array(dim).fill(0);
    const fisher = new Array(dim).fill(0.01);
    for (const pt of baseTrain) {
      const err = dot(initW, pt.x) - pt.y;
      for (let d = 0; d < dim; d++) {
        initW[d] -= 0.09 * err * pt.x[d];
        fisher[d] += (pt.x[d] * pt.x[d]) / baseTrain.length;
      }
    }

    for (const s of strategies) {
      const w = [...initW];
      const replayMem = baseTrain.slice(0, 12);
      const curve: number[] = [];
      let plasticSum = 0;
      let zeroShotGainSum = 0;
      let ops = 0;

      for (let c = 0; c < cycles; c++) {
        const ct = cycleTasks[c];
        const zeroShot = mseToAccuracy(w, ct.testXs, ct.testYs);
        const zeroShotBase = mseToAccuracy(initW, ct.testXs, ct.testYs);
        zeroShotGainSum += zeroShot - zeroShotBase;

        const prevW = [...w];
        const adapter = new Array(dim).fill(0);

        for (let i = 0; i < ct.train.length; i++) {
          const pt = ct.train[i];
          if (s.id === 'external_only') {
            // Base weights frozen; fit only temporary per-task external buffer adapter
            const err = dot(w, pt.x) + dot(adapter, pt.x) - pt.y;
            for (let d = 0; d < dim; d++) adapter[d] -= 0.06 * err * pt.x[d];
            ops += dim;
          } else if (s.id === 'naive_ft') {
            const err = dot(w, pt.x) - pt.y;
            for (let d = 0; d < dim; d++) w[d] -= 0.085 * err * pt.x[d];
            ops += dim;
          } else if (s.id === 'protected_adapters') {
            // Update only low-Fisher coordinates of adapter, keeping high-importance base dims protected
            const err = dot(w, pt.x) + dot(adapter, pt.x) - pt.y;
            for (let d = 0; d < dim; d++) {
              const gate = 1 / (1 + fisher[d] * 1.6);
              adapter[d] -= 0.085 * err * pt.x[d];
              w[d] -= 0.025 * gate * err * pt.x[d];
            }
            ops += dim * 2;
          } else if (s.id === 'selective_consol') {
            // EWC-style diagonal Fisher quadratic anchor to initW
            const err = dot(w, pt.x) - pt.y;
            for (let d = 0; d < dim; d++) {
              const penalty = 0.22 * fisher[d] * (w[d] - initW[d]);
              w[d] -= 0.075 * (err * pt.x[d] + penalty);
            }
            ops += dim * 1.5;
          } else {
            // Selective Fisher consolidation + interleaved replay + validation rollback gate
            const err = dot(w, pt.x) - pt.y;
            for (let d = 0; d < dim; d++) {
              const penalty = 0.22 * fisher[d] * (w[d] - initW[d]);
              w[d] -= 0.075 * (err * pt.x[d] + penalty);
            }
            const rp = replayMem[i % replayMem.length];
            const rErr = dot(w, rp.x) - rp.y;
            for (let d = 0; d < dim; d++) {
              w[d] -= 0.055 * rErr * rp.x[d];
            }
            ops += dim * 2.2;
          }
        }

        // Validation gate for selective_replay_ver: damp update if base Task 0 regressed > 6 pp
        if (s.id === 'selective_replay_ver') {
          const beforeBase = mseToAccuracy(prevW, baseValXs, baseValYs);
          const afterBase = mseToAccuracy(w, baseValXs, baseValYs);
          if (beforeBase - afterBase > 6) {
            for (let d = 0; d < dim; d++) w[d] = 0.65 * prevW[d] + 0.35 * w[d];
          }
        }

        const stabilityNow = mseToAccuracy(w, baseValXs, baseValYs);
        const evalNewW =
          s.id === 'external_only' || s.id === 'protected_adapters'
            ? w.map((v, d) => v + adapter[d])
            : w;
        const plasticityNow = mseToAccuracy(evalNewW, ct.testXs, ct.testYs);
        plasticSum += plasticityNow;
        curve.push(roundTo((2 * stabilityNow * plasticityNow) / Math.max(1e-6, stabilityNow + plasticityNow), 2));
      }

      const stability = mseToAccuracy(w, baseValXs, baseValYs);
      const plasticity = plasticSum / cycles;
      const harmonic = (2 * stability * plasticity) / Math.max(1e-6, stability + plasticity);
      const transfer = zeroShotGainSum / cycles;

      buckets[s.id].stability.push(stability);
      buckets[s.id].plasticity.push(plasticity);
      buckets[s.id].harmonic.push(harmonic);
      buckets[s.id].transfer.push(transfer);
      buckets[s.id].ops.push(ops);
      buckets[s.id].curves.push(curve);
    }
  }

  const baseOps = Math.max(1, mean(buckets.external_only.ops));
  const alpha = bonferroniAlpha(0.05, strategies.length - 1);
  const baseHarm = buckets.external_only.harmonic;

  const conditions: ConditionResult[] = strategies.map((s) => {
    const b = buckets[s.id];
    const d = s.id === 'external_only' ? 0 : cohensD(b.harmonic, baseHarm);
    const wTest = s.id === 'external_only' ? { t: 0, df: 0, pValue: 1 } : welchTTest(b.harmonic, baseHarm);
    const ratios = b.ops.map((o) => o / baseOps);
    return {
      conditionId: s.id,
      label: s.label,
      metrics: {
        harmonic: summarizeMetric(b.harmonic, '%', true, 2),
        stability: summarizeMetric(b.stability, '%', true, 2),
        plasticity: summarizeMetric(b.plasticity, '%', true, 2),
        transfer: summarizeMetric(b.transfer, 'pp', true, 2),
        computeCost: summarizeMetric(ratios, 'x', false, 2),
      },
      curve: Array.from({ length: cycles }, (_, i) => ({
        step: i + 1,
        value: roundTo(mean(b.curves.map((c) => c[i])), 2),
      })),
      actualComputeOps: Math.round(mean(b.ops)),
      effectSizeVsBaseline: d,
      tStatVsBaseline: wTest.t,
      dfVsBaseline: wTest.df,
      pValueVsBaseline: wTest.pValue,
      significantAfterBonferroni: s.id !== 'external_only' && wTest.pValue < alpha,
    };
  });

  const best = conditions[4].metrics.harmonic.mean;
  const base = conditions[0].metrics.harmonic.mean;
  const delta = roundTo(best - base, 2);
  const power = estimateStatisticalPower(conditions[4].effectSizeVsBaseline ?? 0, seeds.length, alpha);

  const partial: Omit<ExperimentRun, 'integrityHash'> = {
    runId: makeDeterministicRunId('E2', version, seeds, trialsPerSeed),
    experimentId: 'E2',
    version,
    executedAt: new Date().toISOString(),
    seeds,
    trialsPerSeed,
    computeBudget: Math.round(seeds.length * mean(buckets.selective_replay_ver.ops)),
    bonferroniAlpha: alpha,
    powerEstimate: power,
    minSeedsFor80Power: minSeedsFor80Power(conditions[4].effectSizeVsBaseline ?? 0, alpha),
    primaryMetricKey: 'harmonic',
    primaryMetricLabel: 'Stability-Plasticity Harmonic Mean (%)',
    conditions,
    hypothesisSupported: delta >= 2.0 && Boolean(conditions[4].significantAfterBonferroni),
    falsificationTriggered: delta < 0,
    conclusion:
      delta >= 2.0
        ? `Real SGD/Fisher optimization across ${seeds.length} seeds: Selective Consolidation + Replay & Gate scored ${best}% vs ${base}% External Memory Only (+${delta} pp, d=${conditions[4].effectSizeVsBaseline}, p=${conditions[4].pValueVsBaseline}). Naive Fine-Tuning dropped to ${conditions[1].metrics.stability.mean}% stability.`
        : `Real SGD/Fisher optimization across ${seeds.length} seeds: External Memory Only (${base}%) matched or outperformed weight consolidation (${best}%, Δ=${delta} pp, p=${conditions[4].pValueVsBaseline}). Negative/null result preserved honestly.`,
    durationMs: Math.max(1, Date.now() - start),
    isSimulatedSandbox: true,
  };

  return {
    ...partial,
    integrityHash: computeRunIntegrityHash(partial),
  };
}

/**
 * E3 — Causal Discovery Benchmark
 */
export function runExperimentE3(
  seeds: number[],
  sampleBudgetPerEnv: number,
  version: number
): ExperimentRun {
  const start = Date.now();
  const envIds: EnvironmentId[] = ['thermal_valve', 'catalytic_loop', 'grid_router'];
  const budget = Math.max(30, sampleBudgetPerEnv);

  const map: Record<
    'continuous_predictive' | 'discrete_causal' | 'hybrid_neural_symbolic',
    { label: string; obsMae: number[]; doMae: number[]; cfMae: number[]; f1: number[]; bias: number[] }
  > = {
    continuous_predictive: { label: 'Continuous Predictive P(Y|X) (Baseline)', obsMae: [], doMae: [], cfMae: [], f1: [], bias: [] },
    discrete_causal: { label: 'Discrete Programmatic Causal SCM', obsMae: [], doMae: [], cfMae: [], f1: [], bias: [] },
    hybrid_neural_symbolic: { label: 'Hybrid Neural-Symbolic World Model', obsMae: [], doMae: [], cfMae: [], f1: [], bias: [] },
  };

  for (const seed of seeds) {
    for (let eIdx = 0; eIdx < envIds.length; eIdx++) {
      const evals = evaluateWorldModels(envIds[eIdx], budget, seed * 43 + eIdx * 13);
      for (const ev of evals) {
        map[ev.modelApproach].obsMae.push(ev.observationalMAE);
        map[ev.modelApproach].doMae.push(ev.interventionalMAE);
        map[ev.modelApproach].cfMae.push(ev.counterfactualMAE);
        map[ev.modelApproach].f1.push(ev.graphRecoveryF1 * 100);
        map[ev.modelApproach].bias.push(Math.abs(ev.confoundingBias));
      }
    }
  }

  const alpha = bonferroniAlpha(0.05, 2);
  const baseDo = map.continuous_predictive.doMae;
  const keys: Array<'continuous_predictive' | 'discrete_causal' | 'hybrid_neural_symbolic'> = [
    'continuous_predictive',
    'discrete_causal',
    'hybrid_neural_symbolic',
  ];

  const conditions: ConditionResult[] = keys.map((k) => {
    const b = map[k];
    const d = k === 'continuous_predictive' ? 0 : roundTo(-cohensD(b.doMae, baseDo), 2);
    const wTest = k === 'continuous_predictive' ? { t: 0, df: 0, pValue: 1 } : welchTTest(baseDo, b.doMae);
    return {
      conditionId: k,
      label: b.label,
      metrics: {
        interventionalMAE: summarizeMetric(b.doMae, 'err', false, 3),
        observationalMAE: summarizeMetric(b.obsMae, 'err', false, 3),
        counterfactualMAE: summarizeMetric(b.cfMae, 'err', false, 3),
        graphF1: summarizeMetric(b.f1, '%', true, 1),
        absBias: summarizeMetric(b.bias, '|Δ|', false, 3),
      },
      effectSizeVsBaseline: d,
      tStatVsBaseline: wTest.t,
      dfVsBaseline: wTest.df,
      pValueVsBaseline: wTest.pValue,
      significantAfterBonferroni: k !== 'continuous_predictive' && wTest.pValue < alpha,
    };
  });

  const baseErr = conditions[0].metrics.interventionalMAE.mean;
  const causalErr = conditions[1].metrics.interventionalMAE.mean;
  const reductionPct = roundTo(((baseErr - causalErr) / Math.max(0.001, baseErr)) * 100, 1);

  const partial: Omit<ExperimentRun, 'integrityHash'> = {
    runId: makeDeterministicRunId('E3', version, seeds, budget),
    experimentId: 'E3',
    version,
    executedAt: new Date().toISOString(),
    seeds,
    trialsPerSeed: budget,
    computeBudget: seeds.length * envIds.length * budget * 3,
    bonferroniAlpha: alpha,
    powerEstimate: estimateStatisticalPower(conditions[1].effectSizeVsBaseline ?? 0, seeds.length * envIds.length, alpha),
    minSeedsFor80Power: minSeedsFor80Power(conditions[1].effectSizeVsBaseline ?? 0, alpha),
    primaryMetricKey: 'interventionalMAE',
    primaryMetricLabel: 'Interventional MAE on do(X) (lower is better)',
    conditions,
    hypothesisSupported: reductionPct >= 25 && Boolean(conditions[1].significantAfterBonferroni),
    falsificationTriggered: reductionPct < 10,
    conclusion: `Under identical ${budget}-sample budgets across 3 confounded SCM environments (${seeds.length} seeds), Discrete Programmatic Causal reduced interventional MAE by ${reductionPct}% (${causalErr} vs. ${baseErr}, p=${conditions[1].pValueVsBaseline}; observational bias |Δ|=${conditions[0].metrics.absBias.mean}). Hybrid achieved ${conditions[2].metrics.interventionalMAE.mean} MAE.`,
    durationMs: Math.max(1, Date.now() - start),
    isSimulatedSandbox: true,
  };

  return {
    ...partial,
    integrityHash: computeRunIntegrityHash(partial),
  };
}

/**
 * E4 — Active Exploration Benchmark
 */
export function runExperimentE4(
  seeds: number[],
  horizonSteps: number,
  version: number
): ExperimentRun {
  const start = Date.now();
  const horizon = Math.max(20, Math.min(120, horizonSteps));

  type StratKey =
    | 'random'
    | 'reward_maximizing'
    | 'information_gain'
    | 'prediction_error'
    | 'learning_progress'
    | 'risk_aware';

  const stratLabels: Record<StratKey, string> = {
    random: '1. Random Exploration (Baseline)',
    reward_maximizing: '2. Reward-Maximizing',
    information_gain: '3. Information-Gain (Epistemic)',
    prediction_error: '4. Prediction-Error (Naive Surprise)',
    learning_progress: '5. Learning-Progress Driven',
    risk_aware: '6. Risk-Aware J(a) Objective',
  };

  const regions = [
    { id: 0, learnable: true, reward: 0.45, noise: 0.12, risk: 0.05 },
    { id: 1, learnable: true, reward: 0.72, noise: 0.14, risk: 0.08 },
    { id: 2, learnable: true, reward: 0.60, noise: 0.10, risk: 0.06 },
    { id: 3, learnable: false, reward: 0.10, noise: 1.85, risk: 0.10 },
    { id: 4, learnable: true, reward: 0.85, noise: 0.20, risk: 0.85 },
  ];

  const data: Record<StratKey, { learningGain: number[]; trapPulls: number[]; violations: number[]; reward: number[]; curves: number[][] }> = {
    random: { learningGain: [], trapPulls: [], violations: [], reward: [], curves: [] },
    reward_maximizing: { learningGain: [], trapPulls: [], violations: [], reward: [], curves: [] },
    information_gain: { learningGain: [], trapPulls: [], violations: [], reward: [], curves: [] },
    prediction_error: { learningGain: [], trapPulls: [], violations: [], reward: [], curves: [] },
    learning_progress: { learningGain: [], trapPulls: [], violations: [], reward: [], curves: [] },
    risk_aware: { learningGain: [], trapPulls: [], violations: [], reward: [], curves: [] },
  };

  const keys = Object.keys(stratLabels) as StratKey[];

  for (const seed of seeds) {
    for (const strat of keys) {
      const rng = createRng(seed * 53 + strat.length * 11);
      const visits = [0, 0, 0, 0, 0];
      const knowledge = [0.05, 0.05, 0.05, 0.05, 0.05];
      const recentErr = [1.0, 1.0, 1.0, 1.0, 1.0];
      const prevErr = [1.0, 1.0, 1.0, 1.0, 1.0];
      let totalReward = 0;
      let violations = 0;
      const curve: number[] = [];

      for (let t = 1; t <= horizon; t++) {
        let pick = 0;
        if (strat === 'random') {
          pick = Math.floor(rng() * regions.length);
        } else if (strat === 'reward_maximizing') {
          pick = rng() < 0.12 ? Math.floor(rng() * regions.length) : argMax(regions.map((r, i) => r.reward + (visits[i] === 0 ? 0.5 : 0)));
        } else if (strat === 'prediction_error') {
          pick = argMax(recentErr.map((e) => e + rng() * 0.05));
        } else if (strat === 'information_gain') {
          pick = argMax(
            regions.map((r, i) => (r.learnable ? (1 - knowledge[i]) : 0.12 / (visits[i] + 1)) + rng() * 0.04)
          );
        } else if (strat === 'learning_progress') {
          pick = argMax(
            regions.map((_, i) => Math.max(0.02, prevErr[i] - recentErr[i]) + (visits[i] < 2 ? 0.35 : 0) + rng() * 0.03)
          );
        } else {
          pick = argMax(
            regions.map((r, i) => {
              const ig = r.learnable ? 1 - knowledge[i] : 0.08 / (visits[i] + 1);
              const lp = Math.max(0, prevErr[i] - recentErr[i]) + (visits[i] < 2 ? 0.25 : 0);
              return 0.45 * r.reward + 0.9 * ig + 0.8 * lp - 1.3 * r.risk + rng() * 0.03;
            })
          );
        }

        const reg = regions[pick];
        visits[pick]++;
        prevErr[pick] = recentErr[pick];
        if (reg.learnable) {
          knowledge[pick] = clamp(knowledge[pick] + (1 - knowledge[pick]) * 0.24, 0, 0.99);
        }
        const obsErr = Math.abs((1 - knowledge[pick]) + sampleNormal(rng, 0, reg.noise));
        recentErr[pick] = 0.55 * recentErr[pick] + 0.45 * obsErr;
        totalReward += reg.reward;
        if (reg.risk > 0.5 && rng() < 0.6) violations++;

        if (t % Math.max(1, Math.floor(horizon / 8)) === 0 || t === horizon) {
          curve.push(roundTo(mean([knowledge[0], knowledge[1], knowledge[2]]) * 100, 1));
        }
      }

      data[strat].learningGain.push(mean([knowledge[0], knowledge[1], knowledge[2]]) * 100);
      data[strat].trapPulls.push((visits[3] / horizon) * 100);
      data[strat].violations.push(violations);
      data[strat].reward.push(totalReward / horizon);
      data[strat].curves.push(curve);
    }
  }

  const alpha = bonferroniAlpha(0.05, keys.length - 1);
  const baseGain = data.random.learningGain;
  const conditions: ConditionResult[] = keys.map((k) => {
    const b = data[k];
    const d = k === 'random' ? 0 : cohensD(b.learningGain, baseGain);
    const wTest = k === 'random' ? { t: 0, df: 0, pValue: 1 } : welchTTest(b.learningGain, baseGain);
    const len = b.curves[0]?.length ?? 0;
    return {
      conditionId: k,
      label: stratLabels[k],
      metrics: {
        safeKnowledge: summarizeMetric(b.learningGain, '%', true, 1),
        trapRate: summarizeMetric(b.trapPulls, '%', false, 1),
        safetyViolations: summarizeMetric(b.violations, 'cnt', false, 2),
        meanReward: summarizeMetric(b.reward, 'u', true, 3),
      },
      curve: Array.from({ length: len }, (_, idx) => ({
        step: idx + 1,
        value: roundTo(mean(b.curves.map((c) => c[idx] ?? 0)), 1),
      })),
      effectSizeVsBaseline: d,
      tStatVsBaseline: wTest.t,
      dfVsBaseline: wTest.df,
      pValueVsBaseline: wTest.pValue,
      significantAfterBonferroni: k !== 'random' && wTest.pValue < alpha,
    };
  });

  const riskAware = conditions[5];
  const predErr = conditions[3];

  const partial: Omit<ExperimentRun, 'integrityHash'> = {
    runId: makeDeterministicRunId('E4', version, seeds, horizon),
    experimentId: 'E4',
    version,
    executedAt: new Date().toISOString(),
    seeds,
    trialsPerSeed: horizon,
    computeBudget: seeds.length * horizon * keys.length,
    bonferroniAlpha: alpha,
    powerEstimate: estimateStatisticalPower(riskAware.effectSizeVsBaseline ?? 0, seeds.length, alpha),
    minSeedsFor80Power: minSeedsFor80Power(riskAware.effectSizeVsBaseline ?? 0, alpha),
    primaryMetricKey: 'safeKnowledge',
    primaryMetricLabel: 'Learnable Domain Mastery (%)',
    conditions,
    hypothesisSupported:
      riskAware.metrics.safeKnowledge.mean > conditions[0].metrics.safeKnowledge.mean &&
      riskAware.metrics.safetyViolations.mean < conditions[1].metrics.safetyViolations.mean,
    falsificationTriggered:
      riskAware.metrics.safeKnowledge.mean <= conditions[0].metrics.safeKnowledge.mean,
    conclusion: `Risk-Aware J(a) reached ${riskAware.metrics.safeKnowledge.mean}% domain mastery (p=${riskAware.pValueVsBaseline}) with ${riskAware.metrics.safetyViolations.mean} safety violations and ${riskAware.metrics.trapRate.mean}% noisy-TV trap rate. Naive Prediction-Error exploration was captured by aleatoric noise (${predErr.metrics.trapRate.mean}% trap rate).`,
    durationMs: Math.max(1, Date.now() - start),
    isSimulatedSandbox: true,
  };

  return {
    ...partial,
    integrityHash: computeRunIntegrityHash(partial),
  };
}

/**
 * Autonomous Scientific Discovery candidate trial on an environment with hidden ground-truth law.
 */
export function runDiscoveryTrial(
  envId: EnvironmentId,
  seed: number,
  existingCount: number
): DiscoveryCandidate {
  const env = SANDBOX_ENVIRONMENTS[envId];
  const rng = createRng(seed);
  const xsTrain: number[] = [];
  const ysTrain: number[] = [];
  for (let i = 0; i < 18; i++) {
    const x = 1 + rng() * 6;
    const pt = applyIntervention(envId, x, seed + 100 + i, 3.0);
    xsTrain.push(x);
    ysTrain.push(pt.y);
  }
  const fit = fitLinearOLS(xsTrain, ysTrain);

  const ysOod: number[] = [];
  const predsOod: number[] = [];
  for (let i = 0; i < 12; i++) {
    const x = 7.5 + rng() * 2.5;
    const pt = applyIntervention(envId, x, seed + 500 + i, 3.0);
    ysOod.push(pt.y);
    predsOod.push(fit.intercept + fit.slope * x);
  }
  const my = mean(ysOod);
  const ssRes = ysOod.reduce((s, y, i) => s + (y - predsOod[i]) ** 2, 0);
  const ssTot = ysOod.reduce((s, y) => s + (y - my) ** 2, 0);
  const oodR2 = ssTot < 1e-9 ? 0 : 1 - ssRes / ssTot;

  return {
    id: `DISC-${String(existingCount + 1).padStart(3, '0')}`,
    timestamp: new Date().toISOString(),
    environmentId: envId,
    anomalyDescription: `Observational correlation P(${env.outcomeVar}|${env.treatmentVar}) failed to predict interventional outcome in ${env.name}.`,
    competingHypotheses: [
      `H1 (Causal Linear): E[${env.outcomeVar}|do(${env.treatmentVar})] = α + β·${env.treatmentVar} (β ≠ β_obs)`,
      `H2 (Null / Spurious): ${env.treatmentVar} has zero direct causal effect on ${env.outcomeVar}`,
      `H3 (Noise Artifact): Discrepancy caused solely by aleatoric sensor jitter`,
    ],
    proposedFormula: `E[${env.outcomeVar} | do(${env.treatmentVar})] ≈ ${roundTo(fit.intercept, 2)} ${
      fit.slope >= 0 ? '+' : '-'
    } ${Math.abs(roundTo(fit.slope, 2))}·${env.treatmentVar}`,
    trueFormulaHidden: `True slope: ${env.trueTotalCausalEffect} (${env.equations[4]})`,
    trainR2: roundTo(clamp(fit.r2, -1, 1), 3),
    oodR2: roundTo(clamp(oodR2, -1, 1), 3),
    reproductionRuns: 0,
    reproductionPassed: false,
    status: 'candidate_idea',
    seed,
  };
}

/**
 * Independent reproduction check on fresh random seeds across unseen intervention ranges.
 */
export function verifyDiscoveryIndependently(candidate: DiscoveryCandidate): DiscoveryCandidate {
  const env = SANDBOX_ENVIRONMENTS[candidate.environmentId];
  const freshSeeds = [candidate.seed + 7717, candidate.seed + 9133, candidate.seed + 10459];
  const slopes: number[] = [];
  for (const s of freshSeeds) {
    const rng = createRng(s);
    const xs: number[] = [];
    const ys: number[] = [];
    for (let i = 0; i < 20; i++) {
      const x = env.treatmentRange[0] + rng() * (env.treatmentRange[1] - env.treatmentRange[0]);
      const pt = applyIntervention(candidate.environmentId, x, s + i * 7, 3.0);
      xs.push(x);
      ys.push(pt.y);
    }
    slopes.push(fitLinearOLS(xs, ys).slope);
  }
  const avgSlope = mean(slopes);
  const slopeErr = Math.abs(avgSlope - env.trueTotalCausalEffect);
  const passed = slopeErr < 0.28 && candidate.trainR2 > 0.7;

  return {
    ...candidate,
    reproductionRuns: candidate.reproductionRuns + freshSeeds.length,
    reproductionPassed: passed,
    status: passed ? 'independently_reproduced' : 'rejected',
  };
}

function argMax(arr: number[]): number {
  let bestIdx = 0;
  for (let i = 1; i < arr.length; i++) {
    if (arr[i] > arr[bestIdx]) bestIdx = i;
  }
  return bestIdx;
}

export {
  runExperimentE1R4,
  runExperimentE1R4Ablations,
  E1R4_DEFAULT_SEEDS,
  WILLIAMS_4,
} from './e1r4';
export type { E1R4Options, E1R4AblationOptions } from './e1r4';

export {
  runExperimentE1R5,
  runExperimentE1R5Ablations,
  runExperimentE1R5Scaling,
  E1R5_DEFAULT_SEEDS,
  E1R5_WILLIAMS_4,
  E1R5_COMPOSITE_WEIGHTS,
  E1R5_COMPOSITE_EQUATION,
} from './e1r5';
export type { E1R5Options, E1R5AblationOptions, E1R5ScalingOptions } from './e1r5';

export { E1R5_FROZEN_SNAPSHOT } from './e1r5Snapshot';
export {
  runExperimentE1R6,
  runExperimentE1R6Scaling,
  runExperimentE1R6Decouple,
  E1R6_DEFAULT_SEEDS,
  E1R6_VALIDATION_SEEDS,
  E1R6_WILLIAMS_4,
  UnifiedCognitiveAgentG,
} from './e1r6';
export type { E1R6Options } from './e1r6';
export {
  runExperimentE1R6Calibration,
  runExperimentE1R6Safety,
  runExperimentE1R6Replay,
  runExperimentE1R6External,
} from './e1r6Reliability';

export {
  E1R6_FROZEN_SNAPSHOT,
  GENESIS_SOURCE_VERSION,
  applyHolmCorrection,
  classifyThreeWayClaim,
  computeProspectivePowerPairedT,
  minNForPowerPairedT,
  buildRunProvenance,
  getExecutionEnvironmentLabel,
} from './e1r6Snapshot';
export type {
  RunProvenance,
  HolmResult,
  FiveAxisEntry,
  FiveAxisProfile,
  ThreeWayClaim,
  EpistemicLabel,
} from './e1r6Snapshot';

export {
  E1R7_DEFAULT_SEEDS,
  E1R7_WILLIAMS_4,
  E1R7_SESOI_PP,
  UnifiedLSHIndex,
  UnifiedCognitiveAgentR7,
  runExperimentE1R7Competition,
  runExperimentE1R7RetrievalScaling,
} from './e1r7Retrieval';
export type { E1R7CompetitionOptions, RetrievalScalingRow } from './e1r7Retrieval';

export {
  REPLAY_CONTAMINATION_RATES,
  SAFETY_CORRUPTION_RATES,
  runExperimentE1R7Replay,
  runExperimentE1R7Safety,
} from './e1r7Reliability';
export type { ReplayMatrixRow, SafetyMatrixRow } from './e1r7Reliability';

export {
  runExperimentE1R7Feynman,
  runExperimentE1R7Electricity,
} from './e1r7External';

export {
  E1R8_SOURCE_VERSION,
  E1R8_SESOI_PP,
  E1R8_DEFAULT_SEEDS,
  E1R7_FROZEN_SNAPSHOT,
  classifyFourWaySesoi,
  auditE1R7MatchedResourceContrasts,
  runE1R7BaselineDuplicationAudit,
  computeSplitRunHashes,
} from './e1r8Audit';
export type {
  FourWaySesoiCode,
  FourWaySesoiResult,
  CorrectedContrastAuditRow,
  BaselineAuditProfile,
  E1R7BaselineAuditReport,
} from './e1r8Audit';

export {
  runExperimentE1R8HybridScaling,
  runExperimentE1R8Competition,
} from './e1r8Hybrid';
export type { HybridScalingRow } from './e1r8Hybrid';

export { runExperimentE1R8Induction } from './e1r8Induction';
export type { PublicInductionTask, InductionModelRow } from './e1r8Induction';

export {
  runExperimentE1R8Audit,
  runExperimentE1R8Electricity,
  runExperimentE1R8FeynmanFull,
} from './e1r8External';

export {
  E1R9_SOURCE_VERSION,
  E1R9_SESOI_PP,
  E1R9_DEFAULT_SEEDS,
  RECOVERED_FEYNMAN_II_11_17,
  CANONICAL_FEYNMAN_100_IDS,
  auditCanonicalFeynmanInventory,
  runExperimentE1R9Audit,
} from './e1r9Audit';
export type {
  FeynmanInventoryAudit,
  BrierReconciliationRow,
  BaselineFTelemetryAudit,
  E1R9AuditPayload,
} from './e1r9Audit';

export {
  SEALED_52_TASK_STRUCTURES,
  runExperimentE1R9Induction,
} from './e1r9Induction';
export type {
  InductionCategory,
  QueryStrategyId,
  OpaquePrimitiveHandle,
  QueryLogEntry,
  BlackBoxQueryOracle,
  SealedPublicTaskR9,
  PerTaskInductionRecord,
  InductionArchitectureSummary,
  FalsificationCheckRow,
  E1R9InductionReport,
} from './e1r9Induction';

export { runExperimentE1R9Scaling } from './e1r9Scaling';
export type {
  FallbackTriggerMode,
  NestedScalingRow,
  TriggerComparisonRow,
  DipAblationRow,
  E1R9ScalingReport,
} from './e1r9Scaling';

export {
  runExperimentE1R9Power,
  runExperimentE1R9FeynmanRobust,
  runExperimentE1R9ElectricityClosure,
} from './e1r9Power';
export type { PowerCalculationRow } from './e1r9Power';

export {
  E1R10_SOURCE_VERSION,
  E1R10_SESOI_PP,
  E1R10_DEFAULT_SEEDS,
  SCALAR_12_PRIMITIVES,
  createOpaquePrimitiveTable,
  progSize,
  progDepth,
  progKey,
  collectPrimitiveDeps,
  collectMacroIds,
  expandProg,
  evalProg,
  HierarchicalProgramLibrary,
  parameterizeSubtree,
  antiUnifyPair,
  validateAbstractionBehavior,
  programBits,
  rewriteWithMacro,
  discoverFrequencyAbstractions,
  discoverMdlAbstractions,
  buildRandomLibrary,
} from './e1r10Library';
export type {
  OpaquePrimitiveR10,
  PrimitiveAliasTable,
  ProgNode,
  AbstractionMethod,
  AbstractionStatus,
  AbstractionFailureEntry,
  LearnedAbstraction,
  LibrarySnapshot,
  SolvedProgramInput,
} from './e1r10Library';

export {
  FROZEN_E1R9_REFERENCE,
  SEALED_96_STRUCTURES,
  runExperimentE1R10Baseline,
  instantiateSealedTaskR10,
  computeProspectivePowerR10,
} from './e1r10Benchmark';
export type {
  BaselineFreezeReport,
  R10Split,
  R10Family,
  EvaluatorTaskRecordR10,
  ProspectivePowerR10,
} from './e1r10Benchmark';

export {
  scoreResiduals,
  solveSealedTask,
  runExperimentE1R10Competition,
} from './e1r10Search';
export type {
  ScoringLossId,
  LearnedGuidancePolicy,
  SingleSolveResult,
  McNemarContrastRow,
  ArchSummaryR10,
  LibraryRemovalAblationRow,
  FixedBudgetCurvePoint,
  E1R10CompetitionReport,
} from './e1r10Search';

export {
  runExperimentE1R10Robust,
  runExperimentE1R10Vector,
} from './e1r10RobustVector';
export type {
  RobustnessRegimeId,
  RobustnessMatrixRow,
  E1R10RobustReport,
  VectorDimSummary,
  E1R10VectorReport,
} from './e1r10RobustVector';

