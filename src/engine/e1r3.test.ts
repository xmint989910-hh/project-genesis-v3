import test from 'node:test';
import assert from 'node:assert/strict';
import { createInitialGenesisState } from '../data/initialState';
import {
  E1R2_DEFAULT_SEEDS,
  E1R3_DEFAULT_SEEDS,
  LATIN_SQUARE_4,
  runExperimentE1,
  runExperimentE1R2,
  runExperimentE1R3,
  runExperimentE1R3Routing,
  runExperimentE1Replication,
  verifyRunIntegrity,
} from './experiments';
import { pairedTTestWithTOST } from './rng';

test('E1-R3 preserves frozen E1, E1-REP, and E1-R2 historical runIds and hashes untouched', () => {
  const e1 = runExperimentE1([101, 202, 303, 404, 505], 32, 1, { budgetMode: 'matched_memory' });
  const rep = runExperimentE1Replication([606, 707, 808, 909, 1001], 32, 1, 'matched_memory');
  const r2 = runExperimentE1R2(E1R2_DEFAULT_SEEDS, 32, 1, {
    routingMode: 'shared_task_id',
    budgetMode: 'joint_matched',
    taskFamily: 'correlated_linear',
    counterbalanced: true,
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

  const init = createInitialGenesisState();
  const runnable = init.experiments.filter((e) => e.executable);
  assert.ok(runnable.length >= 8, `Expected at least 8 runnable experiments, got ${runnable.length}`);
  assert.equal(init.experiments.find((e) => e.id === 'E1-R3')?.executable, true);
  assert.equal(init.experiments.find((e) => e.id === 'E1-R3-ROUTE')?.executable, true);
});

test('pairedTTestWithTOST handles exact zero difference, small equivalent diffs, and large non-equivalent diffs', () => {
  // Exact zero difference (algebraic equivalence)
  const same = [70.1, 75.4, 80.2, 68.9, 77.0, 82.3];
  const zero = pairedTTestWithTOST(same, same, 2.0, 0.05);
  assert.equal(zero.diffMean, 0);
  assert.equal(zero.sdDiff, 0);
  assert.equal(zero.tostPValue, 0);
  assert.equal(zero.equivalent, true);

  // Small noisy difference clearly inside ±2.0 pp
  const aSmall = [70.2, 75.1, 80.5, 68.7, 77.3, 82.0, 74.1, 79.4, 71.8, 76.2, 78.5, 73.0];
  const bSmall = [70.0, 75.0, 80.0, 69.0, 77.0, 82.0, 74.0, 79.0, 72.0, 76.0, 78.0, 73.0];
  const eq = pairedTTestWithTOST(aSmall, bSmall, 2.0, 0.05);
  assert.equal(eq.equivalent, true);
  assert.ok(eq.tostPValue < 0.05);

  // Large difference clearly outside ±2.0 pp
  const aBig = bSmall.map((v) => v + 12.0);
  const neq = pairedTTestWithTOST(aBig, bSmall, 2.0, 0.05);
  assert.equal(neq.equivalent, false);
  assert.ok(neq.pValue < 0.001);
});

test('E1-R3 enforces zero padding, explicit optimizer-state accounting, zero replay, and exact compute parity', () => {
  const run = runExperimentE1R3(E1R3_DEFAULT_SEEDS, 32, 1, {
    taskFamily: 'correlated_linear',
    counterbalanced: true,
    domainShift: 3000,
    equivalenceMarginPp: 2.0,
  });

  assert.equal(run.conditions.length, 5);
  assert.equal(run.routingMode, 'shared_task_id');
  assert.equal(run.budgetMode, 'joint_matched');
  assert.equal(run.bonferroniAlpha, 0.0063);
  assert.equal(run.pairwiseContrasts?.length, 8);

  for (const c of run.conditions) {
    assert.equal(c.usableStorageFloats, 60, `${c.conditionId} usableStorageFloats must be 60`);
    assert.equal(c.actualComputeOps, 6144, `${c.conditionId} actualComputeOps must be 6144`);
    assert.equal(c.replayUpdatesApplied, 0, `${c.conditionId} must have zero replay updates`);
    assert.equal(c.routingAccuracyPct, 100, `${c.conditionId} must have 100% shared routing`);

    if (c.conditionId === 'mono_tuned_adam') {
      assert.equal(c.optimizerStateFloats, 120);
      assert.equal(c.actualStorageFloats, 180);
      assert.equal(c.storageUtilizationPct, 300);
    } else {
      assert.equal(c.optimizerStateFloats, 0);
      assert.equal(c.actualStorageFloats, 60);
      assert.equal(c.storageUtilizationPct, 100);
    }
  }

  // Exact 4x4 Latin square balance (4 seeds per row across n=16)
  const traces = run.conditions[0].seedTraces ?? [];
  assert.equal(traces.length, 16);
  for (let i = 0; i < 4; i++) {
    const count = traces.filter(
      (t) => JSON.stringify(t.taskOrder) === JSON.stringify(LATIN_SQUARE_4[i])
    ).length;
    assert.equal(count, 4, `Expected 4 seeds for Latin square row ${i}, got ${count}`);
  }

  // Ensure E1R3_DEFAULT_SEEDS are strictly disjoint from validation seeds [9001..9004] & prior seeds
  const priorAndVal = new Set([
    101, 202, 303, 404, 505,
    606, 707, 808, 909, 1001,
    ...E1R2_DEFAULT_SEEDS,
    9001, 9002, 9003, 9004,
  ]);
  for (const s of E1R3_DEFAULT_SEEDS) {
    assert.equal(priorAndVal.has(s), false, `Seed ${s} overlaps prior/validation seed set`);
  }
});

test('E1-R3 isolates learning-rate decoupling from architecture (2x2 factorial & TOST equivalence)', () => {
  const run = runExperimentE1R3(E1R3_DEFAULT_SEEDS, 32, 1, {
    taskFamily: 'correlated_linear',
    counterbalanced: true,
    domainShift: 3000,
    equivalenceMarginPp: 2.0,
  });

  const fs = run.factorialSummary;
  assert.ok(fs, 'factorialSummary must be populated');
  assert.equal(fs.archEffectTwoTimescale, 0);
  assert.equal(fs.archEffectUniform, 0);
  assert.equal(fs.interaction, 0);
  assert.ok(fs.lrEffectMonolithic > 10, `Expected LR effect > 10 pp, got ${fs.lrEffectMonolithic}`);
  assert.equal(fs.lrEffectMonolithic, fs.lrEffectESP);

  const dVsB = run.pairwiseContrasts?.find((c) => c.pair === 'D vs B');
  const bVsA = run.pairwiseContrasts?.find((c) => c.pair === 'B vs A');
  assert.ok(dVsB && bVsA);
  assert.equal(dVsB.diffMean, 0);
  assert.equal(dVsB.equivalentWithinMargin, true);
  assert.equal(dVsB.tostPValue, 0);
  assert.equal(bVsA.significantAfterBonferroni, true);

  assert.equal(run.falsificationTriggered, true);
  assert.equal(run.hypothesisSupported, false);
});

test('E1-R3 is deterministic across repeated runs and detects tampering', () => {
  const a = runExperimentE1R3(E1R3_DEFAULT_SEEDS.slice(0, 8), 32, 1, {
    taskFamily: 'orthogonal_linear',
    domainShift: 3000,
  });
  const b = runExperimentE1R3(E1R3_DEFAULT_SEEDS.slice(0, 8), 32, 1, {
    taskFamily: 'orthogonal_linear',
    domainShift: 3000,
  });
  assert.equal(a.runId, b.runId);
  assert.equal(a.integrityHash, b.integrityHash);
  assert.equal(verifyRunIntegrity(a), true);

  const tampered = structuredClone(a);
  tampered.conditions[1].metrics.retention.mean += 0.01;
  assert.equal(verifyRunIntegrity(tampered), false);
});

test('E1-R3-ROUTE evaluates R1-R4 on identical weights across overlapping and separable task families', () => {
  const overlap = runExperimentE1R3Routing(E1R3_DEFAULT_SEEDS, 32, 1, {
    taskFamily: 'correlated_linear',
    counterbalanced: true,
    domainShift: 3000,
  });
  assert.equal(overlap.conditions.length, 4);
  assert.equal(overlap.pairwiseContrasts?.length, 6);
  assert.equal(overlap.bonferroniAlpha, 0.0083);
  assert.equal(verifyRunIntegrity(overlap), true);

  const r2Ov = overlap.conditions[1];
  const r4Ov = overlap.conditions[3];
  // Identical held-out accuracy across all 4 routing policies (shared semanticProto)
  const hoMeans = new Set(overlap.conditions.map((c) => c.heldOutRetention?.mean));
  assert.equal(hoMeans.size, 1);
  // Overlapping inputs -> high fallback rate, better calibration than hard routing
  assert.ok((r4Ov.fallbackRatePct ?? 0) > 50, `Expected high fallback on overlapping tasks, got ${r4Ov.fallbackRatePct}%`);
  assert.ok((r4Ov.routingEce ?? 1) < (r2Ov.routingEce ?? 0), `Expected R4 ECE < R2 ECE`);
  assert.ok(r4Ov.metrics.retention.mean >= r2Ov.metrics.retention.mean, `Expected R4 retention >= R2 retention`);

  const sep = runExperimentE1R3Routing(E1R3_DEFAULT_SEEDS, 32, 1, {
    taskFamily: 'shifted_clusters',
    counterbalanced: true,
    domainShift: 3000,
  });
  assert.equal(verifyRunIntegrity(sep), true);
  const r2Sep = sep.conditions[1];
  const r4Sep = sep.conditions[3];
  assert.ok((r2Sep.routingAccuracyPct ?? 0) > 80, `Expected >80% routing acc on shifted_clusters, got ${r2Sep.routingAccuracyPct}%`);
  assert.ok((r4Sep.fallbackRatePct ?? 100) < 20, `Expected low fallback on shifted_clusters, got ${r4Sep.fallbackRatePct}%`);
});
