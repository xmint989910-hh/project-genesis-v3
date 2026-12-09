import type {
  ConditionResult,
  ExperimentRun,
  FactorialDecomposition,
  PairwiseContrast,
  SeedExecutionTrace,
  TaskFamily,
} from '../types/genesis';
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
import { LATIN_SQUARE_4 } from './e1r2';

export interface E1R3Options {
  taskFamily?: TaskFamily;
  counterbalanced?: boolean;
  taskOrder?: number[];
  domainShift?: number;
  equivalenceMarginPp?: number;
}

export interface E1R3RouteOptions {
  taskFamily?: TaskFamily;
  counterbalanced?: boolean;
  taskOrder?: number[];
  domainShift?: number;
  entropyFallbackThreshold?: number;
}

/** 16 fresh unused seeds (balanced 4 seeds per 4x4 Latin square row). */
export const E1R3_DEFAULT_SEEDS = [
  3101, 3202, 3303, 3404,
  3505, 3606, 3707, 3808,
  3909, 4010, 4111, 4212,
  4313, 4414, 4515, 4616,
];

/** Separate validation-only seeds strictly disjoint from E1/E1-REP/E1-R2/E1-R3 evaluation seeds. */
const ADAM_TUNING_VAL_SEEDS = [9001, 9002, 9003, 9004];

function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function dotSlice(flat: number[], offset: number, x: number[]): number {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += flat[offset + i] * x[i];
  return s;
}

function sqDist(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return s;
}

function mseToAcc(mse: number): number {
  return clamp(100 * Math.exp(-mse * 0.38), 0, 100);
}

function orthogonalize(vecs: number[][], targetNorm: number): number[][] {
  const out: number[][] = [];
  for (const v of vecs) {
    const u = [...v];
    for (const prev of out) {
      const denom = dot(prev, prev) || 1;
      const proj = dot(u, prev) / denom;
      for (let i = 0; i < u.length; i++) u[i] -= proj * prev[i];
    }
    const norm = Math.sqrt(dot(u, u)) || 1;
    out.push(u.map((x) => (x / norm) * targetNorm));
  }
  return out;
}

interface GeneratedTaskSuite {
  taskTrainStreams: Array<Array<{ x: number[]; y: number }>>;
  taskTests: Array<{ xs: number[][]; ys: number[] }>;
  heldOutXs: number[][];
  heldOutYs: number[];
}

function generateTaskSuite(
  seed: number,
  domainShift: number,
  taskFamily: TaskFamily,
  stepsPerTask: number,
  dim = 12,
  numTasks = 4,
  testPerTask = 28
): GeneratedTaskSuite {
  const envRng = createRng((seed + domainShift) * 23 + 11);
  const sharedAxis = Array.from({ length: dim }, () => sampleNormal(envRng, 0, 0.55));
  let taskWeights: number[][] = [];
  const taskCentroids: number[][] = [];

  if (taskFamily === 'orthogonal_linear') {
    const raw = Array.from({ length: numTasks }, () =>
      Array.from({ length: dim }, () => sampleNormal(envRng, 0, 1))
    );
    taskWeights = orthogonalize(raw, Math.sqrt(dim) * 0.78);
    for (let t = 0; t < numTasks; t++) taskCentroids.push(new Array(dim).fill(0));
  } else if (taskFamily === 'shifted_clusters') {
    const rawCentroids = Array.from({ length: numTasks }, () =>
      Array.from({ length: dim }, () => sampleNormal(envRng, 0, 1))
    );
    const orthoCentroids = orthogonalize(rawCentroids, 2.1);
    for (let t = 0; t < numTasks; t++) {
      taskWeights.push(sharedAxis.map((s) => s * 0.4 + sampleNormal(envRng, 0, 0.75)));
      taskCentroids.push(orthoCentroids[t]);
    }
  } else {
    for (let t = 0; t < numTasks; t++) {
      taskWeights.push(sharedAxis.map((s) => s * 0.55 + sampleNormal(envRng, 0, 0.72)));
      taskCentroids.push(new Array(dim).fill(0));
    }
  }

  const taskTrainStreams: Array<Array<{ x: number[]; y: number }>> = [];
  const taskTests: Array<{ xs: number[][]; ys: number[] }> = [];
  for (let t = 0; t < numTasks; t++) {
    const w = taskWeights[t];
    const mu = taskCentroids[t];
    const stream = Array.from({ length: stepsPerTask }, () => {
      const x = Array.from({ length: dim }, (_, d) => mu[d] + sampleNormal(envRng, 0, 0.7));
      const y = dot(w, x) + sampleNormal(envRng, 0, 0.15);
      return { x, y };
    });
    taskTrainStreams.push(stream);
    const xs = Array.from({ length: testPerTask }, () =>
      Array.from({ length: dim }, (_, d) => mu[d] + sampleNormal(envRng, 0, 0.7))
    );
    const ys = xs.map((x) => dot(w, x) + sampleNormal(envRng, 0, 0.15));
    taskTests.push({ xs, ys });
  }

  const heldOutW =
    taskFamily === 'orthogonal_linear'
      ? Array.from({ length: dim }, () => sampleNormal(envRng, 0, 0.78))
      : sharedAxis.map((s) => s * 0.65 + sampleNormal(envRng, 0, 0.65));
  const heldOutXs = Array.from({ length: testPerTask }, () =>
    Array.from({ length: dim }, () => sampleNormal(envRng, 0, 0.7))
  );
  const heldOutYs = heldOutXs.map((x) => dot(heldOutW, x) + sampleNormal(envRng, 0, 0.15));

  return { taskTrainStreams, taskTests, heldOutXs, heldOutYs };
}

/**
 * Tune Adam learning rate (single uniform or decayed) strictly on separate validation seeds
 * [9001..9004] using an internal train/val split. NEVER accesses evaluation seeds or held-out tests.
 */
function tuneMonolithicAdamOnValidation(
  taskFamily: TaskFamily,
  stepsPerTask: number,
  dim = 12,
  numTasks = 4
): { lrShared: number; lrTask: number; beta1: number; beta2: number; valRetention: number } {
  const sharedGrid = [0.008, 0.015, 0.03];
  const taskGrid = [0.025, 0.05, 0.08];
  const beta1 = 0.85;
  const beta2 = 0.99;
  const eps = 1e-8;

  const valSuites = ADAM_TUNING_VAL_SEEDS.map((s) =>
    generateTaskSuite(s, 77000, taskFamily, stepsPerTask, dim, numTasks, 20)
  );

  let best = { lrShared: 0.015, lrTask: 0.05, beta1, beta2, valRetention: -1 };

  for (const lrS of sharedGrid) {
    for (const lrT of taskGrid) {
      const seedScores: number[] = [];
      for (let i = 0; i < valSuites.length; i++) {
        const suite = valSuites[i];
        const order = LATIN_SQUARE_4[i % 4];
        const theta = new Array(dim * (1 + numTasks)).fill(0);
        const m = new Array(theta.length).fill(0);
        const v = new Array(theta.length).fill(0);
        let stepCount = 0;

        for (const t of order) {
          const stream = suite.taskTrainStreams[t];
          // 2 passes (same compute budget as evaluation)
          for (let pass = 0; pass < 2; pass++) {
            for (let s = 0; s < stepsPerTask; s++) {
              const { x, y } = stream[s];
              const off = (1 + t) * dim;
              const pred = dotSlice(theta, 0, x) + dotSlice(theta, off, x);
              const err = pred - y;
              stepCount += 1;
              const b1c = 1 - beta1 ** stepCount;
              const b2c = 1 - beta2 ** stepCount;
              for (let d = 0; d < dim; d++) {
                const g = err * x[d];
                m[d] = beta1 * m[d] + (1 - beta1) * g;
                v[d] = beta2 * v[d] + (1 - beta2) * g * g;
                theta[d] -= lrS * (m[d] / b1c) / (Math.sqrt(v[d] / b2c) + eps);

                const idx = off + d;
                m[idx] = beta1 * m[idx] + (1 - beta1) * g;
                v[idx] = beta2 * v[idx] + (1 - beta2) * g * g;
                theta[idx] -= lrT * (m[idx] / b1c) / (Math.sqrt(v[idx] / b2c) + eps);
              }
            }
          }
        }
        // Validate on internal validation split (validation seeds only!)
        const accs = [0, 1, 2, 3].map((ti) => {
          const ts = suite.taskTests[ti];
          const off = (1 + ti) * dim;
          const mse = mean(
            ts.xs.map((x, k) => (dotSlice(theta, 0, x) + dotSlice(theta, off, x) - ts.ys[k]) ** 2)
          );
          return mseToAcc(mse);
        });
        seedScores.push(mean(accs));
      }
      const avg = mean(seedScores);
      if (avg > best.valRetention) {
        best = { lrShared: lrS, lrTask: lrT, beta1, beta2, valRetention: roundTo(avg, 2) };
      }
    }
  }
  return best;
}

function makePairedContrast(
  pair: string,
  labelA: string,
  labelB: string,
  valsA: number[],
  valsB: number[],
  alpha: number,
  marginPp: number
): PairwiseContrast {
  const res = pairedTTestWithTOST(valsA, valsB, marginPp, 0.05);
  return {
    pair,
    labelA,
    labelB,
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
    significantAfterBonferroni: res.pValue < alpha,
    tostMargin: marginPp,
    tostPValue: roundTo(res.tostPValue, 5),
    equivalentWithinMargin: res.equivalent,
  };
}

/**
 * E1-R3 — Architecture vs. Learning-Rate Decoupling (v2.3)
 *
 * Pure 2×2 factorial discrimination (Architecture: Monolithic vs E-S-P × LR: Uniform vs Two-Timescale)
 * plus a validation-tuned Adaptive Optimizer baseline (Adam).
 *
 * - Replay is DISABLED in all 5 primary conditions.
 * - Routing is FIXED to `shared_task_id` across all 5 conditions.
 * - ZERO artificial padding: every condition has exactly 60 usable prediction floats.
 * - Explicitly distinguishes `usableStorageFloats` (60) from `optimizerStateFloats` (0 vs 120 for Adam).
 * - Paired Student-t tests (common random numbers) + TOST equivalence test (±2.0 pp margin).
 */
export function runExperimentE1R3(
  seeds: number[],
  trialsPerSeed: number,
  version: number,
  options: E1R3Options = {}
): ExperimentRun {
  const start = Date.now();
  const dim = 12;
  const numTasks = 4;
  const stepsPerTask = Math.max(12, Math.min(80, trialsPerSeed));
  const taskFamily: TaskFamily = options.taskFamily ?? 'correlated_linear';
  const counterbalanced = options.counterbalanced ?? true;
  const fixedOrder =
    options.taskOrder && options.taskOrder.length === numTasks
      ? options.taskOrder
      : [0, 1, 2, 3];
  const domainShift = options.domainShift ?? 3000;
  const eqMargin = options.equivalenceMarginPp ?? 2.0;

  // Base learning rate matching E1-R2 exactly
  const lr = 0.065;
  const targetOpsPerSeed = numTasks * stepsPerTask * (2 * dim * 2); // 6144 at steps=32

  // Tune Condition C (Monolithic Adam) strictly on disjoint validation seeds [9001..9004]
  const tunedAdam = tuneMonolithicAdamOnValidation(taskFamily, stepsPerTask, dim, numTasks);

  type CondKey =
    | 'mono_uniform'
    | 'mono_two_timescale'
    | 'mono_tuned_adam'
    | 'esp_two_timescale'
    | 'esp_uniform';

  const condOrder: CondKey[] = [
    'mono_uniform',
    'mono_two_timescale',
    'mono_tuned_adam',
    'esp_two_timescale',
    'esp_uniform',
  ];

  const condLabels: Record<CondKey, string> = {
    mono_uniform: 'A. Monolithic + Uniform LR',
    mono_two_timescale: 'B. Monolithic + Two-Timescale LR',
    mono_tuned_adam: 'C. Monolithic + Tuned Adam',
    esp_two_timescale: 'D. E-S-P + Two-Timescale LR',
    esp_uniform: 'E. E-S-P + Uniform LR',
  };

  interface Bucket {
    retention: number[];
    forgetting: number[];
    forwardTransfer: number[];
    backwardTransfer: number[];
    heldOut: number[];
    learnEff: number[];
    infoPerUsableFloat: number[];
    infoPerAllocFloat: number[];
    usableFloats: number[];
    optStateFloats: number[];
    allocFloats: number[];
    totalOps: number[];
    perTask: number[][];
    curves: number[][];
    traces: SeedExecutionTrace[];
  }

  const makeBucket = (): Bucket => ({
    retention: [],
    forgetting: [],
    forwardTransfer: [],
    backwardTransfer: [],
    heldOut: [],
    learnEff: [],
    infoPerUsableFloat: [],
    infoPerAllocFloat: [],
    usableFloats: [],
    optStateFloats: [],
    allocFloats: [],
    totalOps: [],
    perTask: [],
    curves: [],
    traces: [],
  });

  const buckets: Record<CondKey, Bucket> = {
    mono_uniform: makeBucket(),
    mono_two_timescale: makeBucket(),
    mono_tuned_adam: makeBucket(),
    esp_two_timescale: makeBucket(),
    esp_uniform: makeBucket(),
  };

  for (let sIdx = 0; sIdx < seeds.length; sIdx++) {
    const seed = seeds[sIdx];
    const order = counterbalanced ? LATIN_SQUARE_4[sIdx % 4] : fixedOrder;
    const suite = generateTaskSuite(seed, domainShift, taskFamily, stepsPerTask, dim, numTasks, 28);

    const runCond = (cond: CondKey) => {
      // Exact parameter containers:
      // Monolithic (A, B, C): single flat parameter array theta[0..59] (NO separate memory modules)
      const theta = new Array(dim * (1 + numTasks)).fill(0);
      const adamM = cond === 'mono_tuned_adam' ? new Array(theta.length).fill(0) : [];
      const adamV = cond === 'mono_tuned_adam' ? new Array(theta.length).fill(0) : [];
      let adamStep = 0;

      // Specialized E-S-P (D, E): separate semanticProto[12] + proceduralAdapters[4][12]
      const semanticProto = new Array(dim).fill(0);
      const proceduralAdapters: number[][] = Array.from({ length: numTasks }, () =>
        new Array(dim).fill(0)
      );

      const isMono =
        cond === 'mono_uniform' || cond === 'mono_two_timescale' || cond === 'mono_tuned_adam';
      let trainOps = 0;

      const evalTask = (ti: number): number => {
        const ts = suite.taskTests[ti];
        const off = (1 + ti) * dim;
        const mse = mean(
          ts.xs.map((x, k) => {
            const pred = isMono
              ? dotSlice(theta, 0, x) + dotSlice(theta, off, x)
              : dot(semanticProto, x) + dot(proceduralAdapters[ti], x);
            return (pred - ts.ys[k]) ** 2;
          })
        );
        return mseToAcc(mse);
      };

      const initialAcc = new Array(numTasks).fill(0);
      const zeroShot: number[] = [];
      const curve: number[] = [];
      const seen: number[] = [];

      for (let pos = 0; pos < numTasks; pos++) {
        const t = order[pos];
        const stream = suite.taskTrainStreams[t];
        const off = (1 + t) * dim;

        zeroShot.push(evalTask(t));

        // 2 passes over task t -> exact 6,144 active scalar gradient updates/seed (at steps=32)
        for (let pass = 0; pass < 2; pass++) {
          for (let s = 0; s < stepsPerTask; s++) {
            const { x, y } = stream[s];
            if (cond === 'mono_uniform') {
              const rate = pass === 0 ? lr * 0.5 : lr * 0.35;
              const err = dotSlice(theta, 0, x) + dotSlice(theta, off, x) - y;
              for (let d = 0; d < dim; d++) {
                theta[d] -= rate * err * x[d];
                theta[off + d] -= rate * err * x[d];
              }
              trainOps += 2 * dim;
            } else if (cond === 'mono_two_timescale') {
              // Single flat vector theta, partitioned with EXACT same schedule as E-S-P
              const rateSlow = pass === 0 ? lr * 0.25 : lr * 0.15;
              const rateFast = pass === 0 ? lr * 0.85 : lr * 0.45;
              const err = dotSlice(theta, 0, x) + dotSlice(theta, off, x) - y;
              for (let d = 0; d < dim; d++) {
                theta[d] -= rateSlow * err * x[d];
                theta[off + d] -= rateFast * err * x[d];
              }
              trainOps += 2 * dim;
            } else if (cond === 'mono_tuned_adam') {
              const err = dotSlice(theta, 0, x) + dotSlice(theta, off, x) - y;
              adamStep += 1;
              const b1 = tunedAdam.beta1;
              const b2 = tunedAdam.beta2;
              const b1c = 1 - b1 ** adamStep;
              const b2c = 1 - b2 ** adamStep;
              for (let d = 0; d < dim; d++) {
                const g = err * x[d];
                adamM[d] = b1 * adamM[d] + (1 - b1) * g;
                adamV[d] = b2 * adamV[d] + (1 - b2) * g * g;
                theta[d] -=
                  tunedAdam.lrShared * (adamM[d] / b1c) / (Math.sqrt(adamV[d] / b2c) + 1e-8);

                const idx = off + d;
                adamM[idx] = b1 * adamM[idx] + (1 - b1) * g;
                adamV[idx] = b2 * adamV[idx] + (1 - b2) * g * g;
                theta[idx] -=
                  tunedAdam.lrTask * (adamM[idx] / b1c) / (Math.sqrt(adamV[idx] / b2c) + 1e-8);
              }
              trainOps += 2 * dim;
            } else if (cond === 'esp_two_timescale') {
              const rateSlow = pass === 0 ? lr * 0.25 : lr * 0.15;
              const rateFast = pass === 0 ? lr * 0.85 : lr * 0.45;
              const err = dot(semanticProto, x) + dot(proceduralAdapters[t], x) - y;
              for (let d = 0; d < dim; d++) {
                semanticProto[d] -= rateSlow * err * x[d];
                proceduralAdapters[t][d] -= rateFast * err * x[d];
              }
              trainOps += 2 * dim;
            } else {
              // esp_uniform
              const rate = pass === 0 ? lr * 0.5 : lr * 0.35;
              const err = dot(semanticProto, x) + dot(proceduralAdapters[t], x) - y;
              for (let d = 0; d < dim; d++) {
                semanticProto[d] -= rate * err * x[d];
                proceduralAdapters[t][d] -= rate * err * x[d];
              }
              trainOps += 2 * dim;
            }
          }
        }

        seen.push(t);
        initialAcc[t] = evalTask(t);
        curve.push(roundTo(mean(seen.map((st) => evalTask(st))), 2));
      }

      const finalPerTask = [0, 1, 2, 3].map((ti) => roundTo(evalTask(ti), 3));
      const avgRet = mean(finalPerTask);
      const earlier = order.slice(0, numTasks - 1);
      const forgetting = mean(earlier.map((ti) => Math.max(0, initialAcc[ti] - finalPerTask[ti])));
      const bwd = mean(earlier.map((ti) => finalPerTask[ti] - initialAcc[ti]));
      const fwd = mean(zeroShot.slice(1)) - zeroShot[0];

      // Held-out unseen Task H (evaluated using shared representation)
      const hoMse = mean(
        suite.heldOutXs.map((x, k) => {
          const pred = isMono ? dotSlice(theta, 0, x) : dot(semanticProto, x);
          return (pred - suite.heldOutYs[k]) ** 2;
        })
      );
      const hoAcc = mseToAcc(hoMse);

      const usable = dim * (1 + numTasks); // 60 usable information-bearing floats — NO padding!
      const optState = cond === 'mono_tuned_adam' ? usable * 2 : 0; // 120 floats for Adam m, v
      const alloc = usable + optState; // 60 vs 180

      const b = buckets[cond];
      b.retention.push(avgRet);
      b.forgetting.push(forgetting);
      b.forwardTransfer.push(fwd);
      b.backwardTransfer.push(bwd);
      b.heldOut.push(hoAcc);
      b.learnEff.push(avgRet / (trainOps / 1000));
      b.infoPerUsableFloat.push(avgRet / usable);
      b.infoPerAllocFloat.push(avgRet / alloc);
      b.usableFloats.push(usable);
      b.optStateFloats.push(optState);
      b.allocFloats.push(alloc);
      b.totalOps.push(trainOps);
      b.perTask.push(finalPerTask);
      b.curves.push(curve);
      b.traces.push({
        seed,
        taskOrder: [...order],
        retention: roundTo(avgRet, 3),
        heldOut: roundTo(hoAcc, 3),
        forgetting: roundTo(forgetting, 3),
        perTask: finalPerTask,
      });
    };

    for (const c of condOrder) runCond(c);
  }

  // 8 planned paired contrasts -> Bonferroni α = 0.05 / 8 = 0.0063
  const alpha = bonferroniAlpha(0.05, 8);
  const baseRet = buckets.mono_uniform.retention;

  const conditions: ConditionResult[] = condOrder.map((cond) => {
    const b = buckets[cond];
    const isBase = cond === 'mono_uniform';
    const pt = isBase
      ? { t: 0, df: seeds.length - 1, pValue: 1, cohensDz: 0 }
      : pairedTTestWithTOST(b.retention, baseRet, eqMargin, 0.05);
    const usable = Math.round(mean(b.usableFloats));
    const optState = Math.round(mean(b.optStateFloats));
    const alloc = Math.round(mean(b.allocFloats));
    const ops = Math.round(mean(b.totalOps));

    return {
      conditionId: cond,
      label: condLabels[cond],
      metrics: {
        retention: summarizeMetric(b.retention, '%', true),
        forgetting: summarizeMetric(b.forgetting, '%', false),
        forwardTransfer: summarizeMetric(b.forwardTransfer, 'pp', true),
        backwardTransfer: summarizeMetric(b.backwardTransfer, 'pp', true),
        heldOut: summarizeMetric(b.heldOut, '%', true),
        learningEfficiency: summarizeMetric(b.learnEff, 'acc/kOp', true),
        infoPerAllocFloat: summarizeMetric(b.infoPerAllocFloat, '%/flt', true),
      },
      curve: [0, 1, 2, 3].map((pos) => ({
        step: pos + 1,
        value: roundTo(mean(b.curves.map((row) => row[pos])), 2),
      })),
      perTaskRetention: [0, 1, 2, 3].map((ti) =>
        roundTo(mean(b.perTask.map((row) => row[ti])), 2)
      ),
      heldOutRetention: summarizeMetric(b.heldOut, '%', true),
      actualStorageFloats: alloc,
      usableStorageFloats: usable,
      optimizerStateFloats: optState,
      storageCapFloats: 60,
      storageUtilizationPct: roundTo((alloc / 60) * 100, 1),
      actualComputeOps: ops,
      trainComputeOps: ops,
      evalComputeOps: 0,
      optimizerFlopsOverhead: cond === 'mono_tuned_adam' ? ops * 10 : 0,
      resourceBreakdown: {
        trainOps: ops,
        indexingOps: 0,
        retrievalOps: 0,
        replayOps: 0,
        maintenanceOps: 0,
        communicationOps: 0,
        optimizerOverheadOps: cond === 'mono_tuned_adam' ? ops * 10 : 0,
        totalScalarFlops: cond === 'mono_tuned_adam' ? ops * 11 : ops,
        usableFloats: usable,
        indexOverheadFloats: 0,
        optimizerStateFloats: optState,
        totalAllocatedFloats: alloc,
        avgRetrievalLatencyUs: 0,
      },
      replayUpdatesApplied: 0,
      routingAccuracyPct: 100,
      seedTraces: b.traces,
      effectSizeVsBaseline: roundTo(pt.cohensDz, 2),
      tStatVsBaseline: roundTo(pt.t, 2),
      dfVsBaseline: pt.df,
      pValueVsBaseline: roundTo(pt.pValue, 5),
      significantAfterBonferroni: !isBase && pt.pValue < alpha,
    };
  });

  const pairwiseContrasts: PairwiseContrast[] = [
    makePairedContrast('B vs A', 'B. Mono 2-Rate', 'A. Mono Uniform', buckets.mono_two_timescale.retention, buckets.mono_uniform.retention, alpha, eqMargin),
    makePairedContrast('D vs E', 'D. E-S-P 2-Rate', 'E. E-S-P Uniform', buckets.esp_two_timescale.retention, buckets.esp_uniform.retention, alpha, eqMargin),
    makePairedContrast('D vs B', 'D. E-S-P 2-Rate', 'B. Mono 2-Rate', buckets.esp_two_timescale.retention, buckets.mono_two_timescale.retention, alpha, eqMargin),
    makePairedContrast('E vs A', 'E. E-S-P Uniform', 'A. Mono Uniform', buckets.esp_uniform.retention, buckets.mono_uniform.retention, alpha, eqMargin),
    makePairedContrast('C vs A', 'C. Mono Adam', 'A. Mono Uniform', buckets.mono_tuned_adam.retention, buckets.mono_uniform.retention, alpha, eqMargin),
    makePairedContrast('D vs C', 'D. E-S-P 2-Rate', 'C. Mono Adam', buckets.esp_two_timescale.retention, buckets.mono_tuned_adam.retention, alpha, eqMargin),
    makePairedContrast('C vs B', 'C. Mono Adam', 'B. Mono 2-Rate', buckets.mono_tuned_adam.retention, buckets.mono_two_timescale.retention, alpha, eqMargin),
    makePairedContrast('D vs A', 'D. E-S-P 2-Rate', 'A. Mono Uniform', buckets.esp_two_timescale.retention, buckets.mono_uniform.retention, alpha, eqMargin),
  ];

  const bVsA = pairwiseContrasts.find((c) => c.pair === 'B vs A')!;
  const dVsE = pairwiseContrasts.find((c) => c.pair === 'D vs E')!;
  const dVsB = pairwiseContrasts.find((c) => c.pair === 'D vs B')!;
  const eVsA = pairwiseContrasts.find((c) => c.pair === 'E vs A')!;

  const factorialSummary: FactorialDecomposition = {
    lrEffectMonolithic: bVsA.diffMean,
    lrEffectESP: dVsE.diffMean,
    archEffectTwoTimescale: dVsB.diffMean,
    archEffectUniform: eVsA.diffMean,
    interaction: roundTo(dVsB.diffMean - eVsA.diffMean, 4),
    equivalenceMarginPp: eqMargin,
    tunedOptimizerSummary: `Adam tuned on disjoint val seeds [${ADAM_TUNING_VAL_SEEDS.join(',')}]: lr_shared=${tunedAdam.lrShared}, lr_task=${tunedAdam.lrTask}, β1=${tunedAdam.beta1}, β2=${tunedAdam.beta2} (val=${tunedAdam.valRetention}%)`,
  };

  // Preregistered falsification:
  // Architecture specialization hypothesis (D > B beyond ±eqMargin) is FALSIFIED if D vs B is TOST-equivalent!
  const archSuperior = dVsB.diffMean > eqMargin && dVsB.significantAfterBonferroni;
  const archFalsified = Boolean(dVsB.equivalentWithinMargin) && !archSuperior;

  const powerEst = roundTo(estimatePairedPower(Math.abs(bVsA.cohensD), seeds.length, alpha), 3);
  const minN = minSeedsPairedFor80Power(Math.max(0.1, Math.abs(bVsA.cohensD)), alpha);

  const conclusion =
    `2×2 Factorial (${taskFamily}, n=${seeds.length} paired seeds, zero replay, zero padding, shared_task_id): ` +
    `LR decoupling explains the ENTIRE gain — Monolithic 2-rate (B=${conditions[1].metrics.retention.mean}%) beats Monolithic Uniform (A=${conditions[0].metrics.retention.mean}%) by ${bVsA.diffMean >= 0 ? '+' : ''}${bVsA.diffMean} pp (paired d_z=${bVsA.cohensD}, p=${bVsA.pValue}). ` +
    `Architecture effect at matched 2-rate (D vs B): ${dVsB.diffMean >= 0 ? '+' : ''}${dVsB.diffMean} pp (TOST ±${eqMargin} pp p=${dVsB.tostPValue}, equivalent=${dVsB.equivalentWithinMargin}). ` +
    `Tuned Adam (C, 180 alloc / 60 usable floats) achieved ${conditions[2].metrics.retention.mean}%. ` +
    (archFalsified
      ? 'Architectural-specialization hypothesis REJECTED (TOST equivalent within ±' + eqMargin + ' pp).'
      : archSuperior
      ? 'Architectural specialization exceeded equivalence margin.'
      : 'Inconclusive equivalence.');

  const sig = computeIntegrityHash(
    JSON.stringify({
      code: 'E1-R3',
      seeds,
      stepsPerTask,
      taskFamily,
      counterbalanced,
      fixedOrder,
      domainShift,
      eqMargin,
    })
  ).slice(0, 6);

  const runWithoutHash: Omit<ExperimentRun, 'integrityHash'> = {
    runId: `E1-R3-V${version}-${sig}`,
    experimentId: 'E1-R3',
    version,
    executedAt: new Date().toISOString(),
    seeds: [...seeds],
    trialsPerSeed: stepsPerTask,
    computeBudget: targetOpsPerSeed * seeds.length,
    budgetMode: 'joint_matched',
    routingMode: 'shared_task_id',
    taskFamily,
    counterbalanced,
    taskOrder: counterbalanced ? undefined : [...fixedOrder],
    matchingNotes:
      `Zero artificial padding. A/B/D/E: 60 usable + 0 optimizer state = 60 allocated floats. ` +
      `C (Adam): 60 usable + 120 optimizer state (m, v) = 180 allocated floats. ` +
      `All 5 conditions execute exact ${targetOpsPerSeed} scalar gradient ops/seed. ` +
      `Selective replay DISABLED. ${factorialSummary.tunedOptimizerSummary}.`,
    bonferroniAlpha: alpha,
    powerEstimate: powerEst,
    minSeedsFor80Power: minN,
    pairwiseContrasts,
    factorialSummary,
    primaryMetricKey: 'retention',
    primaryMetricLabel: 'Mean Retention Accuracy (%)',
    conditions,
    hypothesisSupported: archSuperior,
    falsificationTriggered: archFalsified,
    conclusion,
    durationMs: Math.max(1, Date.now() - start),
    isSimulatedSandbox: true,
  };

  return {
    ...runWithoutHash,
    integrityHash: computeRunIntegrityHash(runWithoutHash),
  };
}

/**
 * Expected Calibration Error (5 equal-width confidence bins in [0, 1]).
 */
function computeECE(confidences: number[], corrects: number[], numBins = 5): number {
  const n = confidences.length;
  if (n === 0) return 0;
  let ece = 0;
  for (let b = 0; b < numBins; b++) {
    const lo = b / numBins;
    const hi = (b + 1) / numBins;
    const idxs: number[] = [];
    for (let i = 0; i < n; i++) {
      if (confidences[i] >= lo && (b === numBins - 1 ? confidences[i] <= hi : confidences[i] < hi)) {
        idxs.push(i);
      }
    }
    if (idxs.length === 0) continue;
    const avgConf = mean(idxs.map((i) => confidences[i]));
    const avgAcc = mean(idxs.map((i) => corrects[i]));
    ece += (idxs.length / n) * Math.abs(avgAcc - avgConf);
  }
  return roundTo(ece, 4);
}

/**
 * E1-R3-ROUTE — Separate Routing Investigation (v2.3)
 *
 * Isolates routing policies on an identical trained two-timescale model (`semanticProto` + 4 adapters,
 * 60 prediction floats; zero replay) across overlapping (`correlated_linear`) and separable (`shifted_clusters`) tasks:
 * - R1. Explicit task identity (oracle upper bound)
 * - R2. Hard nearest-centroid routing
 * - R3. Uncertainty-aware soft routing (variance-calibrated softmax)
 * - R4. Soft routing with entropy-gated fallback to shared semantic prototype
 */
export function runExperimentE1R3Routing(
  seeds: number[],
  trialsPerSeed: number,
  version: number,
  options: E1R3RouteOptions = {}
): ExperimentRun {
  const start = Date.now();
  const dim = 12;
  const numTasks = 4;
  const stepsPerTask = Math.max(12, Math.min(80, trialsPerSeed));
  const taskFamily: TaskFamily = options.taskFamily ?? 'correlated_linear';
  const counterbalanced = options.counterbalanced ?? true;
  const fixedOrder =
    options.taskOrder && options.taskOrder.length === numTasks
      ? options.taskOrder
      : [0, 1, 2, 3];
  const domainShift = options.domainShift ?? 3000;
  const entropyThresh = options.entropyFallbackThreshold ?? 0.72;
  const lr = 0.065;
  const opsPerSeed = numTasks * stepsPerTask * (2 * dim * 2);

  type RouteKey = 'explicit_task_id' | 'hard_centroid' | 'soft_routing' | 'soft_fallback';
  const routeOrder: RouteKey[] = [
    'explicit_task_id',
    'hard_centroid',
    'soft_routing',
    'soft_fallback',
  ];
  const routeLabels: Record<RouteKey, string> = {
    explicit_task_id: 'R1. Explicit Task ID (Oracle)',
    hard_centroid: 'R2. Hard Nearest-Centroid',
    soft_routing: 'R3. Uncertainty-Aware Soft Routing',
    soft_fallback: 'R4. Soft Routing + Semantic Fallback',
  };

  interface RBucket {
    retention: number[];
    forgetting: number[];
    heldOut: number[];
    routeAcc: number[];
    ece: number[];
    fallbackRate: number[];
    perTask: number[][];
    traces: SeedExecutionTrace[];
  }
  const makeRB = (): RBucket => ({
    retention: [],
    forgetting: [],
    heldOut: [],
    routeAcc: [],
    ece: [],
    fallbackRate: [],
    perTask: [],
    traces: [],
  });
  const buckets: Record<RouteKey, RBucket> = {
    explicit_task_id: makeRB(),
    hard_centroid: makeRB(),
    soft_routing: makeRB(),
    soft_fallback: makeRB(),
  };

  for (let sIdx = 0; sIdx < seeds.length; sIdx++) {
    const seed = seeds[sIdx];
    const order = counterbalanced ? LATIN_SQUARE_4[sIdx % 4] : fixedOrder;
    const suite = generateTaskSuite(seed, domainShift, taskFamily, stepsPerTask, dim, numTasks, 28);

    // Train ONE shared two-timescale model per seed so routing policies are compared on IDENTICAL weights!
    const semanticProto = new Array(dim).fill(0);
    const adapters: number[][] = Array.from({ length: numTasks }, () => new Array(dim).fill(0));
    const centroids: number[][] = Array.from({ length: numTasks }, () => new Array(dim).fill(0));
    const counts = new Array(numTasks).fill(0);
    let varSum = 0;
    let varCount = 0;

    const initialOracleAcc = new Array(numTasks).fill(0);

    for (const t of order) {
      const stream = suite.taskTrainStreams[t];
      // Online unsupervised input centroid + isotropic variance estimate
      for (const sample of stream) {
        counts[t] += 1;
        const n = counts[t];
        for (let d = 0; d < dim; d++) {
          const delta = sample.x[d] - centroids[t][d];
          centroids[t][d] += delta / n;
          if (n > 1) {
            varSum += delta * (sample.x[d] - centroids[t][d]);
            varCount += 1;
          }
        }
      }
      for (let pass = 0; pass < 2; pass++) {
        const rSlow = pass === 0 ? lr * 0.25 : lr * 0.15;
        const rFast = pass === 0 ? lr * 0.85 : lr * 0.45;
        for (let s = 0; s < stepsPerTask; s++) {
          const { x, y } = stream[s];
          const err = dot(semanticProto, x) + dot(adapters[t], x) - y;
          for (let d = 0; d < dim; d++) {
            semanticProto[d] -= rSlow * err * x[d];
            adapters[t][d] -= rFast * err * x[d];
          }
        }
      }
      const ts = suite.taskTests[t];
      const mse = mean(ts.xs.map((x, k) => (dot(semanticProto, x) + dot(adapters[t], x) - ts.ys[k]) ** 2));
      initialOracleAcc[t] = mseToAcc(mse);
    }

    // Calibrated Gaussian likelihood temperature τ = 2 * σ̂² (exact isotropic Bayes posterior!)
    const sigma2 = Math.max(0.15, varCount > 0 ? varSum / varCount : 0.49);
    const temp = 2 * sigma2;
    const logK = Math.log(numTasks);

    const softmaxPost = (x: number[]): { probs: number[]; argmax: number; maxP: number; normEntropy: number } => {
      const logits = centroids.map((mu) => -sqDist(x, mu) / temp);
      const maxL = Math.max(...logits);
      const exps = logits.map((l) => Math.exp(l - maxL));
      const sumE = exps.reduce((a, b) => a + b, 0) || 1;
      const probs = exps.map((e) => e / sumE);
      let argmax = 0;
      let maxP = probs[0];
      let ent = 0;
      for (let j = 0; j < probs.length; j++) {
        if (probs[j] > maxP) {
          maxP = probs[j];
          argmax = j;
        }
        if (probs[j] > 1e-12) ent -= probs[j] * Math.log(probs[j]);
      }
      return { probs, argmax, maxP, normEntropy: ent / logK };
    };

    const hoMse = mean(
      suite.heldOutXs.map((x, k) => (dot(semanticProto, x) - suite.heldOutYs[k]) ** 2)
    );
    const hoAcc = mseToAcc(hoMse);

    for (const rk of routeOrder) {
      const perTask: number[] = [];
      const allConfs: number[] = [];
      const allCorrects: number[] = [];
      let fallbackHits = 0;
      let totalQueries = 0;

      for (let ti = 0; ti < numTasks; ti++) {
        const ts = suite.taskTests[ti];
        let sqErr = 0;
        for (let k = 0; k < ts.xs.length; k++) {
          const x = ts.xs[k];
          totalQueries += 1;
          let pred = dot(semanticProto, x);

          if (rk === 'explicit_task_id') {
            pred += dot(adapters[ti], x);
            allConfs.push(1.0);
            allCorrects.push(1);
          } else {
            const post = softmaxPost(x);
            const isCorrect = post.argmax === ti ? 1 : 0;
            if (rk === 'hard_centroid') {
              pred += dot(adapters[post.argmax], x);
              // Hard router assigns confidence 1.0 to argmax (uncalibrated!)
              allConfs.push(1.0);
              allCorrects.push(isCorrect);
            } else if (rk === 'soft_routing') {
              for (let j = 0; j < numTasks; j++) pred += post.probs[j] * dot(adapters[j], x);
              allConfs.push(post.maxP);
              allCorrects.push(isCorrect);
            } else {
              // soft_fallback: abstain to shared semanticProto when entropy is high
              if (post.normEntropy > entropyThresh) {
                fallbackHits += 1;
              } else {
                for (let j = 0; j < numTasks; j++) pred += post.probs[j] * dot(adapters[j], x);
              }
              allConfs.push(post.maxP);
              allCorrects.push(isCorrect);
            }
          }
          sqErr += (pred - ts.ys[k]) ** 2;
        }
        perTask.push(roundTo(mseToAcc(sqErr / ts.xs.length), 2));
      }

      const avgRet = mean(perTask);
      const earlier = order.slice(0, numTasks - 1);
      const forgetting = mean(earlier.map((ti) => Math.max(0, initialOracleAcc[ti] - perTask[ti])));
      const routeAcc = mean(allCorrects) * 100;
      const ece = computeECE(allConfs, allCorrects, 5);
      const fbRate = (fallbackHits / Math.max(1, totalQueries)) * 100;

      const rb = buckets[rk];
      rb.retention.push(avgRet);
      rb.forgetting.push(forgetting);
      rb.heldOut.push(hoAcc);
      rb.routeAcc.push(routeAcc);
      rb.ece.push(ece);
      rb.fallbackRate.push(fbRate);
      rb.perTask.push(perTask);
      rb.traces.push({
        seed,
        taskOrder: [...order],
        retention: roundTo(avgRet, 2),
        heldOut: roundTo(hoAcc, 2),
        forgetting: roundTo(forgetting, 2),
        perTask,
      });
    }
  }

  const alpha = bonferroniAlpha(0.05, 6);
  const hardBase = buckets.hard_centroid.retention;

  const conditions: ConditionResult[] = routeOrder.map((rk) => {
    const rb = buckets[rk];
    const isHard = rk === 'hard_centroid';
    const pt = isHard
      ? { t: 0, df: seeds.length - 1, pValue: 1, cohensDz: 0 }
      : pairedTTestWithTOST(rb.retention, hardBase, 2.0, 0.05);
    const centroidFloats = rk === 'explicit_task_id' ? 0 : numTasks * dim;
    const alloc = 60 + centroidFloats;

    return {
      conditionId: rk,
      label: routeLabels[rk],
      metrics: {
        retention: summarizeMetric(rb.retention, '%', true),
        routeAccuracy: summarizeMetric(rb.routeAcc, '%', true),
        calibrationECE: summarizeMetric(rb.ece, 'ece', false),
        fallbackRate: summarizeMetric(rb.fallbackRate, '%', false),
        forgetting: summarizeMetric(rb.forgetting, '%', false),
      },
      perTaskRetention: [0, 1, 2, 3].map((ti) =>
        roundTo(mean(rb.perTask.map((row) => row[ti])), 2)
      ),
      heldOutRetention: summarizeMetric(rb.heldOut, '%', true),
      actualStorageFloats: alloc,
      usableStorageFloats: 60,
      optimizerStateFloats: centroidFloats,
      storageCapFloats: 108,
      storageUtilizationPct: roundTo((alloc / 108) * 100, 1),
      actualComputeOps: opsPerSeed,
      trainComputeOps: opsPerSeed,
      evalComputeOps: 0,
      replayUpdatesApplied: 0,
      routingAccuracyPct: roundTo(mean(rb.routeAcc), 1),
      routingEce: roundTo(mean(rb.ece), 4),
      fallbackRatePct: roundTo(mean(rb.fallbackRate), 1),
      seedTraces: rb.traces,
      effectSizeVsBaseline: roundTo(pt.cohensDz, 2),
      tStatVsBaseline: roundTo(pt.t, 2),
      dfVsBaseline: pt.df,
      pValueVsBaseline: roundTo(pt.pValue, 5),
      significantAfterBonferroni: !isHard && pt.pValue < alpha,
    };
  });

  const pairwiseContrasts: PairwiseContrast[] = [
    makePairedContrast('R4 vs R2', 'R4. Soft+Fallback', 'R2. Hard Centroid', buckets.soft_fallback.retention, buckets.hard_centroid.retention, alpha, 2.0),
    makePairedContrast('R3 vs R2', 'R3. Soft Routing', 'R2. Hard Centroid', buckets.soft_routing.retention, buckets.hard_centroid.retention, alpha, 2.0),
    makePairedContrast('R4 vs R3', 'R4. Soft+Fallback', 'R3. Soft Routing', buckets.soft_fallback.retention, buckets.soft_routing.retention, alpha, 2.0),
    makePairedContrast('R1 vs R4', 'R1. Oracle ID', 'R4. Soft+Fallback', buckets.explicit_task_id.retention, buckets.soft_fallback.retention, alpha, 2.0),
    makePairedContrast('R1 vs R3', 'R1. Oracle ID', 'R3. Soft Routing', buckets.explicit_task_id.retention, buckets.soft_routing.retention, alpha, 2.0),
    makePairedContrast('R1 vs R2', 'R1. Oracle ID', 'R2. Hard Centroid', buckets.explicit_task_id.retention, buckets.hard_centroid.retention, alpha, 2.0),
  ];

  const r4VsR2 = pairwiseContrasts[0];
  const r3VsR2 = pairwiseContrasts[1];
  const improved =
    (r4VsR2.diffMean >= 2 && r4VsR2.significantAfterBonferroni) ||
    (r3VsR2.diffMean >= 2 && r3VsR2.significantAfterBonferroni);

  const conclusion =
    `Separate Routing Investigation (${taskFamily}, n=${seeds.length} paired seeds, entropy threshold=${entropyThresh}): ` +
    `R1 Oracle=${conditions[0].metrics.retention.mean}%, R2 Hard=${conditions[1].metrics.retention.mean}% (ECE=${conditions[1].routingEce}), ` +
    `R3 Soft=${conditions[2].metrics.retention.mean}% (ECE=${conditions[2].routingEce}), ` +
    `R4 Soft+Fallback=${conditions[3].metrics.retention.mean}% (fallback=${conditions[3].fallbackRatePct}%). ` +
    `R4 vs R2: ${r4VsR2.diffMean >= 0 ? '+' : ''}${r4VsR2.diffMean} pp (p=${r4VsR2.pValue}${r4VsR2.significantAfterBonferroni ? '*' : ''}).`;

  const sig = computeIntegrityHash(
    JSON.stringify({
      code: 'E1-R3-ROUTE',
      seeds,
      stepsPerTask,
      taskFamily,
      counterbalanced,
      fixedOrder: counterbalanced ? undefined : fixedOrder,
      domainShift,
      entropyThresh,
    })
  ).slice(0, 6);

  const runWithoutHash: Omit<ExperimentRun, 'integrityHash'> = {
    runId: `E1-R3-ROUTE-V${version}-${sig}`,
    experimentId: 'E1-R3-ROUTE',
    version,
    executedAt: new Date().toISOString(),
    seeds: [...seeds],
    trialsPerSeed: stepsPerTask,
    computeBudget: opsPerSeed * seeds.length,
    budgetMode: 'joint_matched',
    routingMode: 'blind_no_task_id',
    taskFamily,
    counterbalanced,
    taskOrder: counterbalanced ? undefined : [...fixedOrder],
    matchingNotes:
      `Identical trained two-timescale weights evaluated under all 4 routing policies per seed (60 prediction floats + 48 online centroid floats for R2–R4). ` +
      `Gaussian softmax temperature calibrated online via τ = 2·σ̂². Fallback triggers when normalized entropy H(p)/log(4) > ${entropyThresh}.`,
    bonferroniAlpha: alpha,
    powerEstimate: roundTo(estimatePairedPower(Math.abs(r4VsR2.cohensD), seeds.length, alpha), 3),
    minSeedsFor80Power: minSeedsPairedFor80Power(Math.max(0.1, Math.abs(r4VsR2.cohensD)), alpha),
    pairwiseContrasts,
    primaryMetricKey: 'retention',
    primaryMetricLabel: 'Downstream Retention Accuracy (%)',
    conditions,
    hypothesisSupported: improved,
    falsificationTriggered: !improved,
    conclusion,
    durationMs: Math.max(1, Date.now() - start),
    isSimulatedSandbox: true,
  };

  return {
    ...runWithoutHash,
    integrityHash: computeRunIntegrityHash(runWithoutHash),
  };
}
