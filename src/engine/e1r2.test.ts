import test from 'node:test';
import assert from 'node:assert/strict';
import { createInitialGenesisState } from '../data/initialState';
import {
  E1R2_DEFAULT_SEEDS,
  LATIN_SQUARE_4,
  runExperimentE1,
  runExperimentE1R2,
  runExperimentE1Replication,
  verifyRunIntegrity,
} from './experiments';

test('E1-R2 preserves frozen E1 and E1-REP historical runIds and hashes untouched', () => {
  const e1 = runExperimentE1([101, 202, 303, 404, 505], 32, 1, { budgetMode: 'matched_memory' });
  const rep = runExperimentE1Replication([606, 707, 808, 909, 1001], 32, 1, 'matched_memory');
  assert.equal(e1.runId, 'E1-V1-E1A0D0');
  assert.equal(e1.integrityHash, 'A703F3131DA24788');
  assert.equal(verifyRunIntegrity(e1), true);
  assert.equal(rep.runId, 'E1-REP-V1-6B1AA2');
  assert.equal(rep.integrityHash, 'FEBF14DB4784355C');
  assert.equal(verifyRunIntegrity(rep), true);

  const init = createInitialGenesisState();
  const specE1 = init.experiments.find((e) => e.id === 'E1');
  const specR2 = init.experiments.find((e) => e.id === 'E1-R2');
  assert.equal(specE1?.frozen, true);
  assert.equal(specR2?.executable, true);
  assert.deepEqual(specR2?.defaultSeeds, E1R2_DEFAULT_SEEDS);
});

test('E1-R2 Experiment A (Routing fairness — shared_task_id): all 4 conditions receive 100% task routing', () => {
  const run = runExperimentE1R2(E1R2_DEFAULT_SEEDS.slice(0, 4), 32, 1, {
    routingMode: 'shared_task_id',
    budgetMode: 'joint_matched',
    taskFamily: 'correlated_linear',
  });
  for (const c of run.conditions) {
    assert.equal(c.routingAccuracyPct, 100, `${c.conditionId} should have 100% shared routing`);
  }
  // When Monolithic A receives the same task-ID indicator, it should avoid ~27-35% blind collapse
  assert.ok(
    run.conditions[0].metrics.retention.mean > 55,
    `Task-conditioned Monolithic A should retain >55%, got ${run.conditions[0].metrics.retention.mean}%`
  );
});

test('E1-R2 Experiment A (Routing fairness — blind_no_task_id): no oracle task IDs on centered tasks', () => {
  const centered = runExperimentE1R2(E1R2_DEFAULT_SEEDS.slice(0, 8), 32, 1, {
    routingMode: 'blind_no_task_id',
    budgetMode: 'joint_matched',
    taskFamily: 'correlated_linear',
  });
  // On zero-mean overlapping tasks, blind centroid routing cannot achieve oracle 100% accuracy (must be near chance ~25-45%)
  const espRoute = centered.conditions[2].routingAccuracyPct ?? 0;
  assert.ok(
    espRoute < 55,
    `Blind routing on centered tasks must not leak task IDs (got ${espRoute}%)`
  );

  // On shifted_clusters (distinct input centroids), blind centroid routing should infer tasks well above chance!
  const shifted = runExperimentE1R2(E1R2_DEFAULT_SEEDS.slice(0, 8), 32, 1, {
    routingMode: 'blind_no_task_id',
    budgetMode: 'joint_matched',
    taskFamily: 'shifted_clusters',
  });
  const shiftedRoute = shifted.conditions[2].routingAccuracyPct ?? 0;
  assert.ok(
    shiftedRoute > 70,
    `Blind centroid routing on shifted clusters should exceed 70%, got ${shiftedRoute}%`
  );
});

test('E1-R2 Experiment B & C (joint_matched): exact memory footprint AND exact compute parity across A/B/C/D', () => {
  for (const routingMode of ['shared_task_id', 'blind_no_task_id'] as const) {
    const run = runExperimentE1R2(E1R2_DEFAULT_SEEDS.slice(0, 4), 32, 1, {
      routingMode,
      budgetMode: 'joint_matched',
      taskFamily: 'correlated_linear',
    });
    const floats = run.conditions.map((c) => c.actualStorageFloats);
    const caps = run.conditions.map((c) => c.storageCapFloats);
    assert.equal(
      new Set(floats).size,
      1,
      `[${routingMode}] joint_matched must have exact equal floats, got ${JSON.stringify(floats)}`
    );
    assert.deepEqual(floats, caps, `[${routingMode}] utilization must be 100%`);

    // A, C, D must have IDENTICAL exact total scalar compute ops (6144 at trials=32)
    const opsA = run.conditions[0].actualComputeOps;
    const opsC = run.conditions[2].actualComputeOps;
    const opsD = run.conditions[3].actualComputeOps;
    assert.equal(opsA, 6144);
    assert.equal(opsC, 6144);
    assert.equal(opsD, 6144);
    // B must never exceed target compute budget (including eval-time adaptation ops!)
    const opsB = run.conditions[1].actualComputeOps ?? Infinity;
    assert.ok(opsB <= 6144, `[${routingMode}] Retrieval B ops (${opsB}) exceeded budget 6144`);
    // D must genuinely apply replay updates inside that same compute budget
    assert.ok((run.conditions[3].replayUpdatesApplied ?? 0) > 0);
    assert.equal(run.conditions[2].replayUpdatesApplied, 0);
  }
});

test('E1-R2 Experiment C (matched_memory): enforces shared capacity limit & tracks utilization %', () => {
  const run = runExperimentE1R2(E1R2_DEFAULT_SEEDS.slice(0, 4), 32, 1, {
    routingMode: 'shared_task_id',
    budgetMode: 'matched_memory',
    taskFamily: 'correlated_linear',
  });
  for (const c of run.conditions) {
    assert.ok(
      (c.actualStorageFloats ?? Infinity) <= (c.storageCapFloats ?? 0),
      `${c.conditionId} exceeded capacity cap`
    );
    assert.ok(
      (c.storageUtilizationPct ?? 0) > 0 && (c.storageUtilizationPct ?? 0) <= 100
    );
  }
});

test('E1-R2 Experiment D & E: Latin square counterbalancing, 6 pairwise contrasts, per-seed traces, determinism & integrity', () => {
  const a = runExperimentE1R2(E1R2_DEFAULT_SEEDS, 32, 1, {
    routingMode: 'shared_task_id',
    budgetMode: 'joint_matched',
    taskFamily: 'orthogonal_linear',
    counterbalanced: true,
  });
  const b = runExperimentE1R2(E1R2_DEFAULT_SEEDS, 32, 1, {
    routingMode: 'shared_task_id',
    budgetMode: 'joint_matched',
    taskFamily: 'orthogonal_linear',
    counterbalanced: true,
  });
  assert.equal(a.runId, b.runId);
  assert.equal(a.integrityHash, b.integrityHash);
  assert.equal(verifyRunIntegrity(a), true);
  assert.equal(a.pairwiseContrasts?.length, 6);
  assert.equal(a.bonferroniAlpha, 0.0083);

  // Verify exact 4x4 Latin square balance (3 seeds per order across n=12)
  const traces = a.conditions[0].seedTraces ?? [];
  assert.equal(traces.length, 12);
  for (let i = 0; i < 4; i++) {
    const count = traces.filter(
      (t) => JSON.stringify(t.taskOrder) === JSON.stringify(LATIN_SQUARE_4[i])
    ).length;
    assert.equal(count, 3, `Expected 3 seeds for Latin square row ${i}, got ${count}`);
  }

  // Tamper detection
  const tampered = structuredClone(a);
  tampered.conditions[2].metrics.retention.mean += 0.05;
  assert.equal(verifyRunIntegrity(tampered), false);
});
