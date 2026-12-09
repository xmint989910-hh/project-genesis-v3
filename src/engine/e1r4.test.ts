import test from 'node:test';
import assert from 'node:assert/strict';
import { createInitialGenesisState } from '../data/initialState';
import {
  E1R2_DEFAULT_SEEDS,
  E1R3_DEFAULT_SEEDS,
  E1R4_DEFAULT_SEEDS,
  WILLIAMS_4,
  runExperimentE1,
  runExperimentE1R2,
  runExperimentE1R3,
  runExperimentE1R3Routing,
  runExperimentE1R4,
  runExperimentE1R4Ablations,
  runExperimentE1Replication,
  verifyRunIntegrity,
} from './experiments';
import { experimentToRawJson } from './export';
import { pairedTTestWithTOST } from './rng';

test('v2.4 preserves ALL historical hashes (E1, E1-REP, E1-R2, E1-R3 primary) untouched', () => {
  const e1 = runExperimentE1([101, 202, 303, 404, 505], 32, 1, { budgetMode: 'matched_memory' });
  const rep = runExperimentE1Replication([606, 707, 808, 909, 1001], 32, 1, 'matched_memory');
  const r2 = runExperimentE1R2(E1R2_DEFAULT_SEEDS, 32, 1, {
    routingMode: 'shared_task_id',
    budgetMode: 'joint_matched',
    taskFamily: 'correlated_linear',
    counterbalanced: true,
  });
  const r3 = runExperimentE1R3(E1R3_DEFAULT_SEEDS, 32, 1, {
    taskFamily: 'correlated_linear',
    counterbalanced: true,
    domainShift: 3000,
  });

  assert.equal(e1.runId, 'E1-V1-E1A0D0');
  assert.equal(e1.integrityHash, 'A703F3131DA24788');
  assert.equal(verifyRunIntegrity(e1), true);

  assert.equal(rep.runId, 'E1-REP-V1-6B1AA2');
  assert.equal(rep.integrityHash, 'FEBF14DB4784355C');
  assert.equal(verifyRunIntegrity(rep), true);

  assert.equal(r2.runId, 'E1-R2-V1-99527C');
  assert.equal(r2.integrityHash, '16D1EBF797973780');
  assert.equal(verifyRunIntegrity(r2), true);

  assert.equal(r3.runId, 'E1-R3-V1-C4DB83');
  assert.equal(r3.integrityHash, 'D47289286A02C037');
  assert.equal(verifyRunIntegrity(r3), true);

  // Verify exact Adam FLOPs overhead audit without breaking E1-R3 hash
  const adam = r3.conditions.find((c) => c.conditionId === 'mono_tuned_adam')!;
  const twoRate = r3.conditions.find((c) => c.conditionId === 'mono_two_timescale')!;
  assert.equal(adam.optimizerFlopsOverhead, 61440);
  assert.equal(adam.resourceBreakdown?.totalScalarFlops, 67584);
  assert.equal(twoRate.optimizerFlopsOverhead, 0);
  assert.equal(twoRate.resourceBreakdown?.totalScalarFlops, 6144);
});

test('E1-R3-ROUTE runId now distinguishes domainShift and fixedOrder', () => {
  const s3000 = runExperimentE1R3Routing(E1R3_DEFAULT_SEEDS.slice(0, 4), 32, 1, {
    taskFamily: 'correlated_linear',
    domainShift: 3000,
    counterbalanced: true,
  });
  const s2000 = runExperimentE1R3Routing(E1R3_DEFAULT_SEEDS.slice(0, 4), 32, 1, {
    taskFamily: 'correlated_linear',
    domainShift: 2000,
    counterbalanced: true,
  });
  assert.notEqual(s3000.runId, s2000.runId);

  const fA = runExperimentE1R3Routing(E1R3_DEFAULT_SEEDS.slice(0, 4), 32, 1, {
    taskFamily: 'correlated_linear',
    domainShift: 3000,
    counterbalanced: false,
    taskOrder: [0, 1, 2, 3],
  });
  const fB = runExperimentE1R3Routing(E1R3_DEFAULT_SEEDS.slice(0, 4), 32, 1, {
    taskFamily: 'correlated_linear',
    domainShift: 3000,
    counterbalanced: false,
    taskOrder: [3, 2, 1, 0],
  });
  assert.notEqual(fA.runId, fB.runId);
});

test('Zero-variance TOST handles constant non-zero differences correctly', () => {
  // Constant 0 diff -> equivalent within ±2.0
  const z0 = pairedTTestWithTOST([80, 81, 82, 83], [80, 81, 82, 83], 2.0, 0.05);
  assert.equal(z0.equivalent, true);
  assert.equal(z0.tostPValue, 0);

  // Constant +1.0 diff -> strictly inside ±2.0 -> equivalent
  const zIn = pairedTTestWithTOST([81, 82, 83, 84], [80, 81, 82, 83], 2.0, 0.05);
  assert.equal(zIn.equivalent, true);
  assert.equal(zIn.diffMean, 1.0);

  // Constant +5.0 diff -> outside ±2.0 -> NOT equivalent
  const zOut = pairedTTestWithTOST([85, 86, 87, 88], [80, 81, 82, 83], 2.0, 0.05);
  assert.equal(zOut.equivalent, false);
  assert.equal(zOut.tostPValue, 1);
});

test('WILLIAMS_4 is a true first-order carryover-balanced 4x4 Williams design', () => {
  assert.equal(WILLIAMS_4.length, 4);
  // Every task appears exactly once in each column position
  for (let pos = 0; pos < 4; pos++) {
    const col = new Set(WILLIAMS_4.map((r) => r[pos]));
    assert.equal(col.size, 4, `Position ${pos} missing a task`);
  }
  // Every ordered transition i -> j (i != j) appears exactly once (12 transitions total)
  const transitions = new Set<string>();
  for (const row of WILLIAMS_4) {
    for (let p = 0; p < 3; p++) {
      transitions.add(`${row[p]}->${row[p + 1]}`);
    }
  }
  assert.equal(transitions.size, 12, `Expected 12 unique adjacent transitions, got ${transitions.size}`);
});

test('E1-R4 registers 10 runnable specs, uses disjoint seeds, audits resources, and is non-isomorphic', () => {
  const init = createInitialGenesisState();
  const runnable = init.experiments.filter((e) => e.executable);
  assert.ok(runnable.length >= 10);

  const prior = new Set([
    101, 202, 303, 404, 505,
    606, 707, 808, 909, 1001,
    ...E1R2_DEFAULT_SEEDS,
    ...E1R3_DEFAULT_SEEDS,
    9001, 9002, 9003, 9004,
  ]);
  for (const s of E1R4_DEFAULT_SEEDS) {
    assert.equal(prior.has(s), false, `Seed ${s} overlaps prior seed set`);
  }

  const run = runExperimentE1R4(E1R4_DEFAULT_SEEDS.slice(0, 8), 24, 1, {
    family: 'shared_relational',
    optimizerMode: 'two_timescale',
    counterbalanced: true,
  });
  assert.equal(run.conditions.length, 5);
  assert.equal(run.routingMode, 'blind_no_task_id');
  assert.equal(run.pairwiseContrasts?.length, 7);
  assert.equal(run.unpairedContrasts?.length, 3);
  assert.equal(run.competingHypotheses?.length, 3);
  assert.equal(verifyRunIntegrity(run), true);

  // Every condition has complete resource breakdown & finite metrics
  for (const c of run.conditions) {
    assert.ok(c.resourceBreakdown, `${c.conditionId} missing resourceBreakdown`);
    assert.ok((c.resourceBreakdown?.totalScalarFlops ?? 0) > 0);
    for (const [k, m] of Object.entries(c.metrics)) {
      assert.equal(Number.isFinite(m.mean), true, `${c.conditionId}.${k} is not finite`);
    }
  }

  // Non-isomorphism sanity: B beats A on delayed episodic recall; D beats B on skill composition
  const condA = run.conditions[0];
  const condB = run.conditions[1];
  const condD = run.conditions[3];
  assert.ok(
    condB.metrics.episodicRecall.mean > condA.metrics.episodicRecall.mean + 20,
    `Expected B exact recall > A + 20pp (B=${condB.metrics.episodicRecall.mean}, A=${condA.metrics.episodicRecall.mean})`
  );
  assert.ok(
    condD.metrics.skillComposition.mean > condB.metrics.skillComposition.mean + 15,
    `Expected D composition > B + 15pp (D=${condD.metrics.skillComposition.mean}, B=${condB.metrics.skillComposition.mean})`
  );

  // Determinism & durable raw JSON export
  const repeat = runExperimentE1R4(E1R4_DEFAULT_SEEDS.slice(0, 8), 24, 1, {
    family: 'shared_relational',
    optimizerMode: 'two_timescale',
    counterbalanced: true,
  });
  assert.equal(run.runId, repeat.runId);
  assert.equal(run.integrityHash, repeat.integrityHash);

  const spec = { ...init.experiments.find((e) => e.id === 'E1-R4')!, runs: [run] };
  const rawJson = experimentToRawJson(spec);
  const parsed = JSON.parse(rawJson);
  assert.equal(parsed.schemaVersion, 'genesis-raw-experiment-export-v1');
  assert.equal(parsed.runs[0].integrityHash, run.integrityHash);
  assert.equal(parsed.runs[0].conditions[0].seedTraces.length, 8);

  // Tamper detection
  const tampered = structuredClone(run);
  tampered.conditions[3].metrics.composite.mean += 0.05;
  assert.equal(verifyRunIntegrity(tampered), false);
});

test('E1-R4-ABL executes all 8 required ablations paired against Full E-S-P + Replay', () => {
  const abl = runExperimentE1R4Ablations(E1R4_DEFAULT_SEEDS.slice(0, 8), 24, 1, {
    family: 'shared_relational',
    optimizerMode: 'two_timescale',
  });
  assert.equal(abl.conditions.length, 9); // Ref + 8 ablations
  assert.equal(abl.pairwiseContrasts?.length, 8);
  assert.equal(abl.bonferroniAlpha, 0.0063);
  assert.equal(verifyRunIntegrity(abl), true);

  // Removing procedural memory must drop proceduralSuccess sharply
  const refProc = abl.conditions[0].metrics.proceduralSuccess.mean;
  const noProc = abl.conditions.find((c) => c.conditionId === 'no_procedural')!.metrics.proceduralSuccess.mean;
  assert.ok(refProc > noProc + 15, `Expected -procedural drop > 15pp (ref=${refProc}, abl=${noProc})`);

  // Removing content-based retrieval must drop episodicRecall sharply
  const refEp = abl.conditions[0].metrics.episodicRecall.mean;
  const noRetr = abl.conditions.find((c) => c.conditionId === 'no_content_retrieval')!.metrics.episodicRecall.mean;
  assert.ok(refEp > noRetr + 20, `Expected -content_retrieval drop > 20pp (ref=${refEp}, abl=${noRetr})`);
});
