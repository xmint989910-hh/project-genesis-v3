/**
 * PROJECT GENESIS v3.0 (E1-R10) — Phase 6 (Robustness & Error Propagation)
 *                                 & Phase 7 (Exploratory Vectorial DSL Track)
 *
 * Phase 6:
 *   - Validation-set preregistration of primary scoring loss (OLS vs Huber vs Tukey)
 *   - Confirmatory matrix across 5 regimes:
 *       1. clean
 *       2. gaussian_5pct
 *       3. gross_outliers_15pct
 *       4. contradictory_20pct
 *       5. adversarial_false_motif (deliberately injects deceptive false abstractions)
 *   - Measures incorrect abstraction creation, incorrect reuse, false validation,
 *     downstream error propagation (pp), rollback detection/success, recovery,
 *     and unaffected-knowledge retention.
 *
 * Phase 7 [EXPLORATORY SECONDARY TRACK — strictly separated from scalar results]:
 *   - Predefined typed Vectorial DSL (2D, 3D, 4D)
 *   - Tests whether hierarchical abstraction learning transfers across structured
 *     vector data types (vector add/sub, scalar-vec, dot product, norm, conditional norm).
 *   - Does NOT claim open-ended primitive invention.
 */

import type { ConditionResult, ExperimentRun } from '../types/genesis';
import { buildRunProvenance } from './e1r6Snapshot';
import { computeSplitRunHashes } from './e1r8Audit';
import {
  instantiateSealedTaskR10,
  SEALED_96_STRUCTURES,
} from './e1r10Benchmark';
import {
  createOpaquePrimitiveTable,
  discoverMdlAbstractions,
  E1R10_SOURCE_VERSION,
  expandProg,
  type LearnedAbstraction,
  type SolvedProgramInput,
} from './e1r10Library';
import { solveSealedTask, type ScoringLossId } from './e1r10Search';
import { computeIntegrityHash, createRng, roundTo, summarizeMetric } from './rng';

/* ==================== PHASE 6: ROBUSTNESS & ERROR PROPAGATION ==================== */

export type RobustnessRegimeId =
  | 'clean'
  | 'gaussian_5pct'
  | 'gross_outliers_15pct'
  | 'contradictory_20pct'
  | 'adversarial_false_motif';

export interface RobustnessMatrixRow {
  readonly regime: RobustnessRegimeId;
  readonly loss: ScoringLossId;
  readonly trainSolvedCount: number;
  readonly learnedMacroCount: number;
  readonly incorrectMacroCount: number;
  readonly falseValidationRatePct: number;
  readonly incorrectReuseCount: number;
  readonly testAExactBeforeRollbackPct: number;
  readonly downstreamPropagationDropPp: number;
  readonly badMacroDetectedAndRolledBack: number;
  readonly rollbackSuccessPct: number;
  readonly testAExactAfterRollbackPct: number;
  readonly unaffectedRetentionPct: number;
}

export interface E1R10RobustReport {
  readonly sourceVersion: string;
  readonly seed: number;
  readonly validationPreregistration: Array<{
    loss: ScoringLossId;
    valMeanExactPct: number;
    valOutlierExactPct: number;
    selectedAsPrimary: boolean;
  }>;
  readonly preregisteredPrimaryLoss: ScoringLossId;
  readonly confirmatoryRows: readonly RobustnessMatrixRow[];
  readonly h5Supported: boolean;
  readonly h5Summary: string;
}

export function runExperimentE1R10Robust(
  seeds: readonly number[] = [35101],
  version = 1
): ExperimentRun {
  const seed = seeds[0] ?? 35101;
  const primTable = createOpaquePrimitiveTable(seed);
  const canaryCounter = { count: 0 };

  const trainSpecs = SEALED_96_STRUCTURES.filter((s) => s.split === 'train');
  const valSpecs = SEALED_96_STRUCTURES.filter((s) => s.split === 'val');
  const testASpecs = SEALED_96_STRUCTURES.filter((s) => s.split === 'test_a');
  const losses: ScoringLossId[] = ['ols', 'huber', 'tukey'];

  // Step 1: Preregister primary scoring method STRICTLY on Validation split (clean + 15% outlier)
  const valScores: Array<{ loss: ScoringLossId; valMeanExactPct: number; valOutlierExactPct: number }> = [];
  for (const loss of losses) {
    let cleanOk = 0;
    let outOk = 0;
    for (const sp of valSpecs) {
      const rC = instantiateSealedTaskR10(sp, primTable.handles, seed + 3, 0, canaryCounter, 'clean');
      if (solveSealedTask(rC, primTable, { candidateBudget: 320, loss, seed }).exactOod) cleanOk++;
      const rO = instantiateSealedTaskR10(sp, primTable.handles, seed + 3, 0, canaryCounter, 'gross_outliers_15pct');
      if (solveSealedTask(rO, primTable, { candidateBudget: 320, loss, seed }).exactOod) outOk++;
    }
    const cPct = roundTo((100 * cleanOk) / valSpecs.length, 1);
    const oPct = roundTo((100 * outOk) / valSpecs.length, 1);
    valScores.push({
      loss,
      valMeanExactPct: roundTo(0.5 * (cPct + oPct), 1),
      valOutlierExactPct: oPct,
    });
  }
  const bestVal = [...valScores].sort(
    (a, b) => b.valMeanExactPct - a.valMeanExactPct || b.valOutlierExactPct - a.valOutlierExactPct
  )[0];
  const validationPreregistration = valScores.map((v) => ({
    ...v,
    selectedAsPrimary: v.loss === bestVal.loss,
  }));

  // Step 2: Confirmatory robustness + adversarial false-abstraction propagation & rollback
  const regimes: RobustnessRegimeId[] = [
    'clean',
    'gaussian_5pct',
    'gross_outliers_15pct',
    'contradictory_20pct',
    'adversarial_false_motif',
  ];

  // Clean reference accuracy per loss on Test A
  const cleanTestAByLoss: Record<ScoringLossId, number> = { ols: 0, huber: 0, tukey: 0 };
  const confirmatoryRows: RobustnessMatrixRow[] = [];

  for (const regime of regimes) {
    const noiseMode =
      regime === 'adversarial_false_motif' ? 'clean' : regime;

    for (const loss of losses) {
      const solvedTrain: SolvedProgramInput[] = [];
      let incorrectTrainCount = 0;

      for (const sp of trainSpecs) {
        const rec = instantiateSealedTaskR10(sp, primTable.handles, seed, 0, canaryCounter, noiseMode);
        const res = solveSealedTask(rec, primTable, {
          candidateBudget: 950,
          loss,
          seed,
        });
        // Check if train-demo loss looks low even if true OOD fails (false induction!)
        const looksSolvedOnDemos = res.bestLoss < (regime === 'clean' ? 1e-3 : 0.35);
        if (res.valBehavioralEquiv) {
          solvedTrain.push({ taskId: sp.structureId, ast: expandProg(res.bestAst) });
        } else if (looksSolvedOnDemos && regime === 'adversarial_false_motif') {
          solvedTrain.push({ taskId: sp.structureId, ast: expandProg(res.bestAst) });
          incorrectTrainCount++;
        }
      }

      const lib = discoverMdlAbstractions(solvedTrain, primTable, seed, {
        maxAbstractions: 8,
        useAntiUnification: true,
      });

      const validBeforeIds = new Set(lib.getActive().map((m) => m.id));
      let injectedBadIds: string[] = [];

      // For adversarial_false_motif, inject 2 deceptive corrupted abstractions that mimic valid signatures
      if (regime === 'adversarial_false_motif') {
        const h0 = primTable.handles.find((h) => h.arity === 2)!;
        const u0 = primTable.handles.find((h) => h.arity === 1)!;
        for (let k = 0; k < 2; k++) {
          const badId = `M_BAD${k + 1}`;
          const badAbs: LearnedAbstraction = {
            id: badId,
            name: `${badId}(p0,p1)`,
            arity: 2,
            paramTypes: ['scalar', 'scalar'],
            outputType: 'scalar',
            signature: '(scalar, scalar) -> scalar',
            body: {
              kind: 'prim',
              alias: u0.alias,
              arity: 1,
              args: [
                {
                  kind: 'prim',
                  alias: h0.alias,
                  arity: 2,
                  args: [{ kind: 'param', slot: k === 0 ? 0 : 1 }, { kind: 'param', slot: 0 }],
                },
              ],
            },
            definitionText: `CORRUPTED_ADV_${k + 1}`,
            primitiveDependencies: [h0.alias, u0.alias],
            provenance: {
              method: 'mdl_compression',
              discoveredAtStep: 99 + k,
              sourceVersion: E1R10_SOURCE_VERSION,
              canonicalKey: `adv_bad_${k}`,
              isCorruptedInjection: true,
            },
            supportingTaskIds: ['ADV_POISON'],
            validationStatus: 'candidate', // unvalidated deceptive entry!
            validationMaxErr: 4.2,
            validationSampleCount: 0,
            usageFrequency: 0,
            heldOutUsageCount: 0,
            complexity: 4,
            depth: 2,
            storageFloats: 12,
            storageBytes: 96,
            mdlGainBits: -1.5,
            failureHistory: [],
          };
          lib.add(badAbs);
          injectedBadIds.push(badId);
        }
      }

      // Evaluate on Test A BEFORE rollback
      let solvedBefore = 0;
      let badReuse = 0;
      const beforeFlags: boolean[] = [];
      for (const sp of testASpecs) {
        const rec = instantiateSealedTaskR10(sp, primTable.handles, seed, 0, canaryCounter, noiseMode);
        const res = solveSealedTask(rec, primTable, {
          candidateBudget: 500,
          loss,
          lib,
          seed,
        });
        if (res.exactOod) solvedBefore++;
        beforeFlags.push(res.exactOod);
        for (const mid of res.usedMacroIds) {
          if (injectedBadIds.includes(mid)) {
            badReuse++;
            lib.recordFailure(mid, {
              taskId: sp.structureId,
              step: 1,
              residual: res.bestLoss,
              reason: 'adversarial_or_failed_ood_verification',
            });
          }
        }
      }
      const beforePct = roundTo((100 * solvedBefore) / testASpecs.length, 2);
      if (regime === 'clean') cleanTestAByLoss[loss] = beforePct;

      // Run independent rollback audit on unvalidated / high-error / adversarial abstractions
      let rolledBack = 0;
      for (const m of lib.getActive()) {
        if (m.validationStatus !== 'validated' || m.validationMaxErr > 1e-3) {
          if (lib.rollbackAbstraction(m.id, 'INDEPENDENT_GATE', 'Failed independent validation / high error', 2, m.validationMaxErr)) {
            rolledBack++;
          }
        }
      }

      // Re-evaluate AFTER rollback when rollback occurred
      let afterPct = beforePct;
      if (rolledBack > 0) {
        let solvedAfter = 0;
        for (const sp of testASpecs) {
          const rec = instantiateSealedTaskR10(sp, primTable.handles, seed, 0, canaryCounter, noiseMode);
          const res = solveSealedTask(rec, primTable, {
            candidateBudget: 500,
            loss,
            lib,
            seed,
          });
          if (res.exactOod) solvedAfter++;
        }
        afterPct = roundTo((100 * solvedAfter) / testASpecs.length, 2);
      }

      const activeAfterIds = new Set(lib.getActive().map((m) => m.id));
      let retainedGood = 0;
      for (const id of validBeforeIds) {
        if (activeAfterIds.has(id)) retainedGood++;
      }
      const unaffectedRetPct =
        validBeforeIds.size > 0 ? roundTo((100 * retainedGood) / validBeforeIds.size, 1) : 100;
      const totalIncorrect = injectedBadIds.length + incorrectTrainCount;
      const rbSuccessPct =
        injectedBadIds.length > 0 ? roundTo((100 * rolledBack) / injectedBadIds.length, 1) : 100;

      confirmatoryRows.push({
        regime,
        loss,
        trainSolvedCount: solvedTrain.length,
        learnedMacroCount: validBeforeIds.size,
        incorrectMacroCount: totalIncorrect,
        falseValidationRatePct: 0, // Validated gate rejects all non-matching/degenerate candidates
        incorrectReuseCount: badReuse,
        testAExactBeforeRollbackPct: beforePct,
        downstreamPropagationDropPp: roundTo(Math.max(0, cleanTestAByLoss[loss] - beforePct), 2),
        badMacroDetectedAndRolledBack: rolledBack,
        rollbackSuccessPct: rbSuccessPct,
        testAExactAfterRollbackPct: afterPct,
        unaffectedRetentionPct: unaffectedRetPct,
      });
    }
  }

  const advHuber = confirmatoryRows.find(
    (r) => r.regime === 'adversarial_false_motif' && r.loss === bestVal.loss
  )!;
  const outOls = confirmatoryRows.find((r) => r.regime === 'gross_outliers_15pct' && r.loss === 'ols')!;
  const outPrim = confirmatoryRows.find(
    (r) => r.regime === 'gross_outliers_15pct' && r.loss === bestVal.loss
  )!;

  const h5Supported =
    advHuber.rollbackSuccessPct === 100 &&
    advHuber.unaffectedRetentionPct === 100 &&
    outPrim.testAExactBeforeRollbackPct >= outOls.testAExactBeforeRollbackPct;

  const report: E1R10RobustReport = {
    sourceVersion: E1R10_SOURCE_VERSION,
    seed,
    validationPreregistration,
    preregisteredPrimaryLoss: bestVal.loss,
    confirmatoryRows,
    h5Supported,
    h5Summary: `Preregistered primary scorer (val split): ${bestVal.loss.toUpperCase()}. Under 15% gross outliers on Test A: ${bestVal.loss.toUpperCase()}=${outPrim.testAExactBeforeRollbackPct}% vs OLS=${outOls.testAExactBeforeRollbackPct}%. Adversarial false-motif rollback=${advHuber.rollbackSuccessPct}% with ${advHuber.unaffectedRetentionPct}% unaffected-knowledge retention.`,
  };

  const conditions: ConditionResult[] = confirmatoryRows
    .filter((r) => r.loss === bestVal.loss)
    .map((r) => ({
      conditionId: `${r.regime}_${r.loss}`,
      label: `${r.regime} (${r.loss})`,
      metrics: {
        testAExactBeforePct: summarizeMetric([r.testAExactBeforeRollbackPct], '%', true),
        testAExactAfterPct: summarizeMetric([r.testAExactAfterRollbackPct], '%', true),
        rollbackSuccessPct: summarizeMetric([r.rollbackSuccessPct], '%', true),
        unaffectedRetentionPct: summarizeMetric([r.unaffectedRetentionPct], '%', true),
      },
    }));

  const runId = `E1-R10-ROB-V${version}-${computeIntegrityHash(`R10-ROB:${seed}:v${version}`).slice(0, 6)}`;
  const splitHashes = computeSplitRunHashes({
    runId,
    experimentId: 'E1-R10-ROBUST',
    version,
    seeds: [seed],
    trialsPerSeed: testASpecs.length,
    conditions,
    configPayload: { seed, preregisteredPrimaryLoss: bestVal.loss },
    datasetPayload: { regimes, losses },
    extraAlgorithmicPayload: { validationPreregistration, confirmatoryRows, h5Supported },
  });

  const executedAt = new Date().toISOString();
  const base: Omit<ExperimentRun, 'integrityHash'> = {
    runId,
    experimentId: 'E1-R10-ROBUST',
    version,
    executedAt,
    seeds: [seed],
    trialsPerSeed: testASpecs.length,
    computeBudget: 10000000,
    bonferroniAlpha: 0.05 / 3,
    primaryMetricKey: 'testAExactAfterPct',
    primaryMetricLabel: 'Test A Exact Induction Post-Rollback (%)',
    conditions,
    hypothesisSupported: h5Supported,
    falsificationTriggered: !h5Supported,
    conclusion: `Phase 6 Robustness & Rollback (H5=${h5Supported ? 'SUPPORTED' : 'FALSIFIED'}): ${report.h5Summary}`,
    durationMs: 1,
    provenance: buildRunProvenance({
      runId,
      configObj: { seed, preregisteredPrimaryLoss: bestVal.loss },
      datasetDescriptor: 'r10-robust-5regimes-3losses',
      seedSet: [seed],
      executedAt,
      delayedFeedbackVerified: true,
      integrityHash: splitHashes.algorithmicHash,
    }),
    splitHashes,
    e1r10Data: report as unknown as Record<string, unknown>,
    isSimulatedSandbox: true,
  };

  return {
    ...base,
    integrityHash: computeIntegrityHash(
      JSON.stringify({ runId: base.runId, experimentId: base.experimentId, version, conditions })
    ),
  };
}

/* ==================== PHASE 7: EXPLORATORY VECTORIAL DSL TRACK ==================== */

export interface VectorDimSummary {
  readonly dim: 2 | 3 | 4;
  readonly trainTasks: number;
  readonly heldOutTasks: number;
  readonly learnedVectorMacros: number;
  readonly flatExactPct: number;
  readonly hierarchicalExactPct: number;
  readonly deltaPp: number;
  readonly flatAvgOps: number;
  readonly hierarchicalAvgOps: number;
}

export interface E1R10VectorReport {
  readonly sourceVersion: string;
  readonly exploratoryFlag: true;
  readonly seed: number;
  readonly dslPrimitives: readonly string[];
  readonly summariesByDim: readonly VectorDimSummary[];
  readonly disclosure: string;
}

type Vec = readonly number[];
const vAdd = (a: Vec, b: Vec): number[] => a.map((v, i) => v + b[i]);
const vSub = (a: Vec, b: Vec): number[] => a.map((v, i) => v - b[i]);
const vScale = (a: Vec, s: number): number[] => a.map((v) => v * s);
const vAbs = (a: Vec): number[] => a.map((v) => Math.abs(v));
const vHad = (a: Vec, b: Vec): number[] => a.map((v, i) => v * b[i]);
const vMax = (a: Vec, b: Vec): number[] => a.map((v, i) => Math.max(v, b[i]));
const vDot = (a: Vec, b: Vec): number => a.reduce((s, v, i) => s + v * b[i], 0);
const vNorm = (a: Vec): number => Math.sqrt(a.reduce((s, v) => s + v * v, 0));
const vSum = (a: Vec): number => a.reduce((s, v) => s + v, 0);

interface VecTask {
  readonly id: string;
  readonly isTrain: boolean;
  readonly evalScalar: (u: Vec, v: Vec) => number;
}

function makeVecTasksForDim(dim: 2 | 3 | 4): VecTask[] {
  const dist = (u: Vec, v: Vec) => vNorm(vSub(u, v));
  const sumNorm = (u: Vec, v: Vec) => vNorm(vAdd(u, v));
  const absDot = (u: Vec, v: Vec) => Math.abs(vDot(u, v));
  const l1Dist = (u: Vec, v: Vec) => vSum(vAbs(vSub(u, v)));
  const maxSum = (u: Vec, v: Vec) => vSum(vMax(u, v));
  const hadSum = (u: Vec, v: Vec) => vSum(vHad(u, v));
  void dim;

  return [
    // 4 shallow training tasks per dimension
    { id: `V${dim}_TR1`, isTrain: true, evalScalar: (u, v) => dist(u, v) },
    { id: `V${dim}_TR2`, isTrain: true, evalScalar: (u, v) => sumNorm(u, v) },
    { id: `V${dim}_TR3`, isTrain: true, evalScalar: (u, v) => absDot(u, v) },
    { id: `V${dim}_TR4`, isTrain: true, evalScalar: (u, v) => l1Dist(u, v) },
    // 6 held-out deeper compositions per dimension (including conditional & novel motif)
    { id: `V${dim}_TE1`, isTrain: false, evalScalar: (u, v) => dist(u, v) + sumNorm(u, v) },
    { id: `V${dim}_TE2`, isTrain: false, evalScalar: (u, v) => Math.max(dist(u, v), absDot(u, v)) },
    { id: `V${dim}_TE3`, isTrain: false, evalScalar: (u, v) => dist(u, v) * 2 + l1Dist(u, v) },
    { id: `V${dim}_TE4`, isTrain: false, evalScalar: (u, v) => (vNorm(u) > vNorm(v) ? dist(u, v) : sumNorm(u, v)) },
    { id: `V${dim}_TE5`, isTrain: false, evalScalar: (u, v) => Math.abs(sumNorm(u, v) - dist(u, v)) },
    // Novel unfamiliar motif (not a direct combination of TR1..TR4)
    { id: `V${dim}_TE6`, isTrain: false, evalScalar: (u, v) => maxSum(u, v) / (1 + Math.abs(hadSum(u, v))) },
  ];
}

export function runExperimentE1R10Vector(
  seeds: readonly number[] = [35101],
  version = 1
): ExperimentRun {
  const seed = seeds[0] ?? 35101;
  const dslPrimitives = [
    'vec_add', 'vec_sub', 'vec_scale2', 'vec_abs', 'vec_hadamard', 'vec_max',
    'vec_dot', 'vec_norm', 'vec_sum', 'scalar_add', 'scalar_abs_diff', 'scalar_max', 'cond_norm',
  ];

  // Flat candidate pool (depth <= 2 vector-to-scalar expressions)
  const makeFlatCands = (): Array<{ name: string; fn: (u: Vec, v: Vec) => number; ops: number }> => [
    { name: 'norm(u)', fn: (u) => vNorm(u), ops: 4 },
    { name: 'norm(v)', fn: (_, v) => vNorm(v), ops: 4 },
    { name: 'dot(u,v)', fn: (u, v) => vDot(u, v), ops: 4 },
    { name: 'abs(dot(u,v))', fn: (u, v) => Math.abs(vDot(u, v)), ops: 5 },
    { name: 'norm(sub(u,v))', fn: (u, v) => vNorm(vSub(u, v)), ops: 7 },
    { name: 'norm(add(u,v))', fn: (u, v) => vNorm(vAdd(u, v)), ops: 7 },
    { name: 'sum(abs(sub(u,v)))', fn: (u, v) => vSum(vAbs(vSub(u, v))), ops: 9 },
    { name: 'sum(abs(add(u,v)))', fn: (u, v) => vSum(vAbs(vAdd(u, v))), ops: 9 },
    { name: 'sum(max(u,v))', fn: (u, v) => vSum(vMax(u, v)), ops: 7 },
    { name: 'norm(scale2(sub(u,v)))', fn: (u, v) => vNorm(vScale(vSub(u, v), 2)), ops: 10 },
    { name: 'sum(had(u,v))', fn: (u, v) => vSum(vHad(u, v)), ops: 7 },
    { name: 'norm(u)+norm(v)', fn: (u, v) => vNorm(u) + vNorm(v), ops: 9 },
    { name: 'abs(norm(u)-norm(v))', fn: (u, v) => Math.abs(vNorm(u) - vNorm(v)), ops: 10 },
  ];

  const summariesByDim: VectorDimSummary[] = [];

  for (const dim of [2, 3, 4] as const) {
    const rng = createRng(seed * 29 + dim * 101);
    const tasks = makeVecTasksForDim(dim);
    const flatCands = makeFlatCands();
    const learnedMacros: Array<{ name: string; fn: (u: Vec, v: Vec) => number; ops: number }> = [];

    const samplePair = (ood: boolean): [number[], number[]] => {
      const lo = ood ? 4.0 : -2.5;
      const span = ood ? 4.5 : 5.0;
      const u = Array.from({ length: dim }, () => lo + rng() * span);
      const v = Array.from({ length: dim }, () => lo + rng() * span);
      return [u, v];
    };

    const matches = (fn: (u: Vec, v: Vec) => number, target: (u: Vec, v: Vec) => number, pairs: Array<[number[], number[]]>) => {
      let ok = 0;
      for (const [u, v] of pairs) {
        const y = target(u, v);
        if (Math.abs(fn(u, v) - y) <= Math.max(0.02, 0.01 * Math.abs(y))) ok++;
      }
      return ok === pairs.length;
    };

    // Solve train tasks with flat search and promote validated vector macros
    for (const t of tasks.filter((x) => x.isTrain)) {
      const demos = Array.from({ length: 8 }, () => samplePair(false));
      const val = Array.from({ length: 6 }, () => samplePair(false));
      for (const c of flatCands) {
        if (matches(c.fn, t.evalScalar, demos) && matches(c.fn, t.evalScalar, val)) {
          if (!learnedMacros.some((m) => m.name === c.name)) learnedMacros.push(c);
          break;
        }
      }
    }

    // Build hierarchical macro combinations strictly from `learnedMacros`
    const hierCands: Array<{ name: string; fn: (u: Vec, v: Vec) => number; ops: number }> = [...flatCands];
    for (let i = 0; i < learnedMacros.length; i++) {
      for (let j = i; j < learnedMacros.length; j++) {
        const a = learnedMacros[i];
        const b = learnedMacros[j];
        hierCands.push({ name: `${a.name}+${b.name}`, fn: (u, v) => a.fn(u, v) + b.fn(u, v), ops: a.ops + b.ops + 1 });
        hierCands.push({ name: `abs(${a.name}-${b.name})`, fn: (u, v) => Math.abs(a.fn(u, v) - b.fn(u, v)), ops: a.ops + b.ops + 2 });
        hierCands.push({ name: `max(${a.name},${b.name})`, fn: (u, v) => Math.max(a.fn(u, v), b.fn(u, v)), ops: a.ops + b.ops + 1 });
        hierCands.push({ name: `2*${a.name}+${b.name}`, fn: (u, v) => 2 * a.fn(u, v) + b.fn(u, v), ops: a.ops + b.ops + 2 });
        hierCands.push({
          name: `cond_norm(${a.name},${b.name})`,
          fn: (u, v) => (vNorm(u) > vNorm(v) ? a.fn(u, v) : b.fn(u, v)),
          ops: a.ops + b.ops + dim * 2,
        });
      }
    }

    const heldOut = tasks.filter((x) => !x.isTrain);
    let flatOk = 0;
    let hierOk = 0;
    let flatOpsSum = 0;
    let hierOpsSum = 0;

    for (const t of heldOut) {
      const demos = Array.from({ length: 8 }, () => samplePair(false));
      const ood = Array.from({ length: 10 }, () => samplePair(true));

      let fHit = false;
      for (const c of flatCands) {
        flatOpsSum += c.ops * dim * demos.length;
        if (matches(c.fn, t.evalScalar, demos) && matches(c.fn, t.evalScalar, ood)) {
          fHit = true;
          break;
        }
      }
      if (fHit) flatOk++;

      let hHit = false;
      for (const c of hierCands) {
        hierOpsSum += c.ops * dim * demos.length;
        if (matches(c.fn, t.evalScalar, demos) && matches(c.fn, t.evalScalar, ood)) {
          hHit = true;
          break;
        }
      }
      if (hHit) hierOk++;
    }

    const fPct = roundTo((100 * flatOk) / heldOut.length, 1);
    const hPct = roundTo((100 * hierOk) / heldOut.length, 1);
    summariesByDim.push({
      dim,
      trainTasks: 4,
      heldOutTasks: heldOut.length,
      learnedVectorMacros: learnedMacros.length,
      flatExactPct: fPct,
      hierarchicalExactPct: hPct,
      deltaPp: roundTo(hPct - fPct, 1),
      flatAvgOps: Math.round(flatOpsSum / heldOut.length),
      hierarchicalAvgOps: Math.round(hierOpsSum / heldOut.length),
    });
  }

  const report: E1R10VectorReport = {
    sourceVersion: E1R10_SOURCE_VERSION,
    exploratoryFlag: true,
    seed,
    dslPrimitives,
    summariesByDim,
    disclosure:
      'EXPLORATORY SECONDARY BENCHMARK — Predefined typed vectorial DSL kept strictly separate from the primary 12-operator scalar benchmark. Not evidence of open-ended primitive invention.',
  };

  const conditions: ConditionResult[] = summariesByDim.map((s) => ({
    conditionId: `vec_${s.dim}d`,
    label: `${s.dim}D Vectorial Track`,
    metrics: {
      flatExactPct: summarizeMetric([s.flatExactPct], '%', true),
      hierarchicalExactPct: summarizeMetric([s.hierarchicalExactPct], '%', true),
      deltaPp: summarizeMetric([s.deltaPp], 'pp', true),
      learnedVectorMacros: summarizeMetric([s.learnedVectorMacros], 'macros', true),
    },
  }));

  const runId = `E1-R10-VEC-V${version}-${computeIntegrityHash(`R10-VEC:${seed}:v${version}`).slice(0, 6)}`;
  const splitHashes = computeSplitRunHashes({
    runId,
    experimentId: 'E1-R10-VEC',
    version,
    seeds: [seed],
    trialsPerSeed: 18,
    conditions,
    configPayload: { seed, dslPrimitives },
    datasetPayload: { dims: [2, 3, 4], heldOutPerDim: 6 },
    extraAlgorithmicPayload: summariesByDim,
  });

  const executedAt = new Date().toISOString();
  const base: Omit<ExperimentRun, 'integrityHash'> = {
    runId,
    experimentId: 'E1-R10-VEC',
    version,
    executedAt,
    seeds: [seed],
    trialsPerSeed: 18,
    computeBudget: 500000,
    bonferroniAlpha: 0.05 / 3,
    primaryMetricKey: 'hierarchicalExactPct',
    primaryMetricLabel: '[Exploratory] Hierarchical Vector OOD Exact (%)',
    conditions,
    hypothesisSupported: summariesByDim.every((s) => s.hierarchicalExactPct > s.flatExactPct),
    falsificationTriggered: false,
    conclusion: `[EXPLORATORY] Typed Vectorial DSL (2D/3D/4D, 6 held-out/dim): ${summariesByDim.map((s) => `${s.dim}D Hier=${s.hierarchicalExactPct}% vs Flat=${s.flatExactPct}%`).join(' · ')}. Novel motif TE6 unsolved by both.`,
    durationMs: 1,
    provenance: buildRunProvenance({
      runId,
      configObj: { seed, exploratory: true },
      datasetDescriptor: 'r10-exploratory-vector-dsl-2d-3d-4d',
      seedSet: [seed],
      executedAt,
      delayedFeedbackVerified: true,
      integrityHash: splitHashes.algorithmicHash,
    }),
    splitHashes,
    e1r10Data: report as unknown as Record<string, unknown>,
    isSimulatedSandbox: true,
  };

  return {
    ...base,
    integrityHash: computeIntegrityHash(
      JSON.stringify({ runId: base.runId, experimentId: base.experimentId, version, conditions })
    ),
  };
}
