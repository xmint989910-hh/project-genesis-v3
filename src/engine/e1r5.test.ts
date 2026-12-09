import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createInitialGenesisState } from '../data/initialState';
import {
  E1R2_DEFAULT_SEEDS,
  E1R3_DEFAULT_SEEDS,
  E1R4_DEFAULT_SEEDS,
  E1R5_COMPOSITE_WEIGHTS,
  E1R5_DEFAULT_SEEDS,
  E1R5_WILLIAMS_4,
  runExperimentE1,
  runExperimentE1R2,
  runExperimentE1R3,
  runExperimentE1R4,
  runExperimentE1R4Ablations,
  runExperimentE1R5,
  runExperimentE1R5Ablations,
  runExperimentE1R5Scaling,
  runExperimentE1Replication,
  verifyRunIntegrity,
} from './experiments';
import { createSealedE1R5Benchmark } from './e1r5Grammar';

test('v2.5 preserves ALL 6 historical run IDs & integrity hashes untouched', () => {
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
  const r4 = runExperimentE1R4(E1R4_DEFAULT_SEEDS, 24, 1, {
    family: 'shared_relational',
    optimizerMode: 'two_timescale',
    counterbalanced: true,
  });
  const r4Abl = runExperimentE1R4Ablations(E1R4_DEFAULT_SEEDS, 24, 1, {
    family: 'shared_relational',
    optimizerMode: 'two_timescale',
  });

  assert.equal(e1.runId, 'E1-V1-E1A0D0');
  assert.equal(e1.integrityHash, 'A703F3131DA24788');
  assert.equal(rep.runId, 'E1-REP-V1-6B1AA2');
  assert.equal(rep.integrityHash, 'FEBF14DB4784355C');
  assert.equal(r2.runId, 'E1-R2-V1-99527C');
  assert.equal(r2.integrityHash, '16D1EBF797973780');
  assert.equal(r3.runId, 'E1-R3-V1-C4DB83');
  assert.equal(r3.integrityHash, 'D47289286A02C037');
  assert.equal(r4.runId, 'E1-R4-V1-68F3A3');
  assert.equal(r4.integrityHash, '9FB30ED9002E3961');
  assert.equal(r4Abl.runId, 'E1-R4-ABL-V1-B4197B');
  assert.equal(r4Abl.integrityHash, '6A57118212FB8EFF');
});

test('E1-R5 modules have zero imports from e1r4 and enforce strict observation privacy', () => {
  const engineDir = path.resolve(process.cwd(), 'src/engine');
  for (const file of ['e1r5Grammar.ts', 'e1r5.ts']) {
    const src = fs.readFileSync(path.join(engineDir, file), 'utf8');
    assert.equal(
      /from\s+['"]\.\/e1r4['"]/.test(src),
      false,
      `${file} must NOT import from e1r4.ts`
    );
  }

  const bench = createSealedE1R5Benchmark(7101, 6000, 'algebraic_shifted', 16);
  const forbidden = ['sourceReliability', 'trueY', 'isMisleading', 'taskId'];
  for (const stream of bench.domainStreams) {
    for (const obs of [...stream.observations, ...stream.phase2Observations]) {
      const rec = obs as unknown as Record<string, unknown>;
      for (const key of forbidden) {
        assert.equal(key in rec, false, `Observation leaked forbidden field: ${key}`);
      }
    }
  }
});

test('E1-R5 weights sum to 1.00, seeds are disjoint, Williams 4x4 balanced, and 13 runnable specs exist', () => {
  const wSum = Object.values(E1R5_COMPOSITE_WEIGHTS).reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(wSum - 1.0) < 1e-12, `Expected weights sum 1.0, got ${wSum}`);

  const init = createInitialGenesisState();
  const runnable = init.experiments.filter((e) => e.executable);
  assert.ok(runnable.length >= 13, `Expected at least 13 runnable specs, got ${runnable.length}`);

  const prior = new Set([
    101, 202, 303, 404, 505,
    606, 707, 808, 909, 1001,
    ...E1R2_DEFAULT_SEEDS,
    ...E1R3_DEFAULT_SEEDS,
    ...E1R4_DEFAULT_SEEDS,
    9001, 9002, 9003, 9004,
  ]);
  for (const s of E1R5_DEFAULT_SEEDS) {
    assert.equal(prior.has(s), false, `Seed ${s} overlaps prior seed set`);
  }

  const transitions = new Set<string>();
  for (const row of E1R5_WILLIAMS_4) {
    for (let p = 0; p < 3; p++) transitions.add(`${row[p]}->${row[p + 1]}`);
  }
  assert.equal(transitions.size, 12);
});

test('runExperimentE1R5 returns 6 conditions, 21 metrics, 9 contrasts, depth 2-5 table, and deterministic hash', () => {
  const seeds = E1R5_DEFAULT_SEEDS.slice(0, 4);
  const run = runExperimentE1R5(seeds, 20, 1, {
    family: 'algebraic_shifted',
    budgetTier: 'medium',
    counterbalanced: true,
  });

  assert.equal(run.conditions.length, 6);
  assert.equal(run.pairwiseContrasts?.length, 9);
  assert.equal(run.bonferroniAlpha, 0.0056);
  assert.equal(run.depthBreakdown?.length, 6);
  assert.equal(run.competingHypotheses?.length, 3);
  assert.equal(run.routingMode, 'blind_no_task_id');
  assert.equal(verifyRunIntegrity(run), true);

  for (const c of run.conditions) {
    assert.equal(Object.keys(c.metrics).length, 21, `${c.conditionId} expected 21 metric keys (composite + 20)`);
    for (const [mk, mv] of Object.entries(c.metrics)) {
      assert.equal(Number.isFinite(mv.mean), true, `${c.conditionId}.${mk} is not finite`);
    }
  }

  // Bayesian reliability calibration without numeric labels: C and D must beat A and B
  const relA = run.conditions[0].metrics.sourceReliabilityCal.mean;
  const relB = run.conditions[1].metrics.sourceReliabilityCal.mean;
  const relC = run.conditions[2].metrics.sourceReliabilityCal.mean;
  const relD = run.conditions[3].metrics.sourceReliabilityCal.mean;
  assert.ok(relC > relA && relD > relB, `Expected C/D reliability cal > A/B (A=${relA}, B=${relB}, C=${relC}, D=${relD})`);

  // Determinism & tamper detection
  const repeat = runExperimentE1R5(seeds, 20, 1, {
    family: 'algebraic_shifted',
    budgetTier: 'medium',
    counterbalanced: true,
  });
  assert.equal(run.runId, repeat.runId);
  assert.equal(run.integrityHash, repeat.integrityHash);

  const tampered = structuredClone(run);
  tampered.conditions[3].metrics.composite.mean += 0.1;
  assert.equal(verifyRunIntegrity(tampered), false);
});

test('runExperimentE1R5Ablations returns Ref + 11 ablations with Bonferroni alpha=0.0045', () => {
  const abl = runExperimentE1R5Ablations(E1R5_DEFAULT_SEEDS.slice(0, 4), 20, 1, {
    family: 'algebraic_shifted',
    budgetTier: 'medium',
  });
  assert.equal(abl.conditions.length, 12);
  assert.equal(abl.pairwiseContrasts?.length, 11);
  assert.equal(abl.bonferroniAlpha, 0.0045);
  assert.equal(verifyRunIntegrity(abl), true);
});

test('runExperimentE1R5Scaling returns 18 unpadded configs with valid memory & compute Pareto frontiers', () => {
  const sc = runExperimentE1R5Scaling(E1R5_DEFAULT_SEEDS.slice(0, 4), 16, 1, {
    family: 'algebraic_shifted',
  });
  assert.equal(sc.paretoPoints?.length, 18);
  assert.ok((sc.paretoPoints?.filter((p) => p.paretoMemory).length ?? 0) >= 1);
  assert.ok((sc.paretoPoints?.filter((p) => p.paretoCompute).length ?? 0) >= 1);
  assert.equal(verifyRunIntegrity(sc), true);
});
