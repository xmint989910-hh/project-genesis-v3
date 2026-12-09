import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createInitialGenesisState } from '../data/initialState';
import {
  E1R2_DEFAULT_SEEDS,
  E1R3_DEFAULT_SEEDS,
  E1R4_DEFAULT_SEEDS,
  E1R5_DEFAULT_SEEDS,
  E1R5_FROZEN_SNAPSHOT,
  E1R6_DEFAULT_SEEDS,
  E1R6_VALIDATION_SEEDS,
  E1R6_WILLIAMS_4,
  runExperimentE1,
  runExperimentE1Replication,
  runExperimentE1R2,
  runExperimentE1R3,
  runExperimentE1R4,
  runExperimentE1R4Ablations,
  runExperimentE1R5,
  runExperimentE1R5Ablations,
  runExperimentE1R5Scaling,
  runExperimentE1R6,
  runExperimentE1R6Scaling,
  runExperimentE1R6Decouple,
  runExperimentE1R6Calibration,
  runExperimentE1R6Safety,
  runExperimentE1R6Replay,
  runExperimentE1R6External,
  verifyRunIntegrity,
} from './experiments';

test('v2.6 preserves ALL 9 historical run IDs & integrity hashes untouched', () => {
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
  const r5 = runExperimentE1R5(E1R5_DEFAULT_SEEDS, 24, 1, {
    family: 'algebraic_shifted',
    budgetTier: 'medium',
    counterbalanced: true,
  });
  const r5Abl = runExperimentE1R5Ablations(E1R5_DEFAULT_SEEDS, 24, 1, {
    family: 'algebraic_shifted',
    budgetTier: 'medium',
  });
  const r5Scale = runExperimentE1R5Scaling(E1R5_DEFAULT_SEEDS, 24, 1, {
    family: 'algebraic_shifted',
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
  assert.equal(r5.runId, 'E1-R5-V1-16CBE7');
  assert.equal(r5.integrityHash, 'D3A26E8AA1B56B1B');
  assert.equal(r5Abl.runId, 'E1-R5-ABL-V1-0817AE');
  assert.equal(r5Abl.integrityHash, '5CE3D5C529E564B9');
  assert.equal(r5Scale.runId, 'E1-R5-SCALE-V1-198FF6');
  assert.equal(r5Scale.integrityHash, '3DA32886F1385B31');

  assert.ok(Object.isFrozen(E1R5_FROZEN_SNAPSHOT));
  assert.equal(E1R5_FROZEN_SNAPSHOT.frozenRuns.primary_algebraic_shifted.integrityHash, r5.integrityHash);
  assert.equal(E1R5_FROZEN_SNAPSHOT.frozenRuns.ablations_algebraic_shifted.integrityHash, r5Abl.integrityHash);
  assert.equal(E1R5_FROZEN_SNAPSHOT.frozenRuns.scaling_algebraic_shifted.integrityHash, r5Scale.integrityHash);
});

test('external_benchmark/evaluator.ts has ZERO imports from src/engine/*', () => {
  const extPath = path.resolve(process.cwd(), 'external_benchmark/evaluator.ts');
  const src = fs.readFileSync(extPath, 'utf8');
  assert.equal(/\bimport\s+[\s\S]*?from\s+['"][^'"]*(?:src\/engine|e1r4|e1r5|e1r6|sandbox|experiments)['"]/.test(src), false);
  assert.equal(/\brequire\s*\(/.test(src), false);
});

test('20 runnable specs exist, E1-R5* are frozen, and E1-R6 seeds are strictly disjoint', () => {
  const init = createInitialGenesisState();
  const runnable = init.experiments.filter((e) => e.executable);
  assert.ok(runnable.length >= 20, `Expected at least 20 runnable specs, got ${runnable.length}`);

  for (const id of ['E1-R5', 'E1-R5-ABL', 'E1-R5-SCALE']) {
    const spec = init.experiments.find((e) => e.id === id);
    assert.ok(spec, `Missing spec ${id}`);
    assert.equal(spec.frozen, true, `Expected ${id} to be frozen`);
  }

  for (const id of ['E1-R6', 'E1-R6-SCALE', 'E1-R6-DECOUPLE', 'E1-R6-CAL', 'E1-R6-SAFETY', 'E1-R6-REPLAY', 'E1-R6-EXT']) {
    const spec = init.experiments.find((e) => e.id === id);
    assert.ok(spec && spec.executable, `Missing executable spec ${id}`);
  }

  const prior = new Set([
    101, 202, 303, 404, 505,
    606, 707, 808, 909, 1001,
    ...E1R2_DEFAULT_SEEDS,
    ...E1R3_DEFAULT_SEEDS,
    ...E1R4_DEFAULT_SEEDS,
    ...E1R5_DEFAULT_SEEDS,
    9001, 9002, 9003, 9004,
  ]);
  const valSet = new Set(E1R6_VALIDATION_SEEDS);
  assert.equal(E1R6_DEFAULT_SEEDS.length, 12);
  assert.equal(E1R6_VALIDATION_SEEDS.length, 4);

  for (const s of E1R6_DEFAULT_SEEDS) {
    assert.equal(prior.has(s), false, `E1-R6 test seed ${s} overlaps prior seed`);
    assert.equal(valSet.has(s), false, `E1-R6 test seed ${s} overlaps validation seed`);
  }
  for (const s of E1R6_VALIDATION_SEEDS) {
    assert.equal(prior.has(s), false, `E1-R6 validation seed ${s} overlaps prior seed`);
  }

  const transitions = new Set<string>();
  for (const row of E1R6_WILLIAMS_4) {
    for (let p = 0; p < 3; p++) transitions.add(`${row[p]}->${row[p + 1]}`);
  }
  assert.equal(transitions.size, 12);
});

test('runExperimentE1R6 runs A, F, G, D with determinism, tamper detection, and 6 contrasts', () => {
  const seeds = E1R6_DEFAULT_SEEDS.slice(0, 4);
  const run = runExperimentE1R6(seeds, 20, 1, {
    family: 'algebraic_shifted',
    budgetTier: 'medium',
    counterbalanced: true,
  });

  assert.equal(run.conditions.length, 4);
  assert.ok(run.conditions.some((c) => c.conditionId.includes('G') || c.label.includes('Unified')));
  assert.equal(run.pairwiseContrasts?.length, 6);
  assert.equal(verifyRunIntegrity(run), true);
  assert.ok((run.depthBreakdown?.length ?? 0) >= 4);
  assert.ok((run.competingHypotheses?.length ?? 0) >= 2);

  for (const c of run.conditions) {
    for (const [k, v] of Object.entries(c.metrics)) {
      assert.equal(Number.isFinite(v.mean), true, `${c.conditionId}.${k} not finite`);
    }
  }

  const repeat = runExperimentE1R6(seeds, 20, 1, {
    family: 'algebraic_shifted',
    budgetTier: 'medium',
    counterbalanced: true,
  });
  assert.equal(run.runId, repeat.runId);
  assert.equal(run.integrityHash, repeat.integrityHash);

  const tampered = structuredClone(run);
  tampered.conditions[0].metrics.composite.mean += 0.25;
  assert.equal(verifyRunIntegrity(tampered), false);
});

test('runExperimentE1R6Scaling returns 12 unpadded Pareto points across 4 architectures x 3 tiers', () => {
  const sc = runExperimentE1R6Scaling(E1R6_DEFAULT_SEEDS.slice(0, 4), 16, 1, {
    family: 'algebraic_shifted',
  });
  assert.equal(sc.paretoPoints?.length, 12);
  assert.ok((sc.paretoPoints?.filter((p) => p.paretoMemory).length ?? 0) >= 1);
  assert.ok((sc.paretoPoints?.filter((p) => p.paretoCompute).length ?? 0) >= 1);
  assert.equal(verifyRunIntegrity(sc), true);
});

test('runExperimentE1R6Decouple cleanly separates episodic/retrieval/archive (M3) and provenance x reliability (M4)', () => {
  const dec = runExperimentE1R6Decouple(E1R6_DEFAULT_SEEDS.slice(0, 4), 20, 1);
  assert.equal(dec.conditions.length, 9);
  assert.equal(verifyRunIntegrity(dec), true);

  const byId = new Map(dec.conditions.map((c) => [c.conditionId, c]));
  const epNoRetr = byId.get('m3_ep_no_retr');
  const extArch = byId.get('m3_ext_archive_only');
  const p1r0 = byId.get('m4_p1_r0');
  const p0r1 = byId.get('m4_p0_r1');

  assert.ok(epNoRetr && extArch, 'Missing M3 decoupled conditions');
  assert.ok(p1r0 && p0r1, 'Missing M4 decoupled conditions');

  const epScore = epNoRetr.metrics.composite?.mean ?? Object.values(epNoRetr.metrics)[0].mean;
  const extScore = extArch.metrics.composite?.mean ?? Object.values(extArch.metrics)[0].mean;
  assert.notEqual(epScore, extScore, 'M3 episodic-no-retrieval and external-archive-only must differ');

  const p1r0Score = p1r0.metrics.composite?.mean ?? Object.values(p1r0.metrics)[0].mean;
  const p0r1Score = p0r1.metrics.composite?.mean ?? Object.values(p0r1.metrics)[0].mean;
  assert.notEqual(p1r0Score, p0r1Score, 'M4 provenance-only and reliability-only must differ under mid-stream flip');
});

test('runExperimentE1R6Calibration, Safety, Replay (equal gradientOps), and External all execute deterministically', () => {
  const seeds = E1R6_DEFAULT_SEEDS.slice(0, 4);

  const cal = runExperimentE1R6Calibration(seeds, 20, 1);
  assert.equal(cal.conditions.length, 5);
  assert.equal(verifyRunIntegrity(cal), true);

  const saf = runExperimentE1R6Safety(seeds, 20, 1);
  assert.equal(saf.conditions.length, 3);
  assert.equal(verifyRunIntegrity(saf), true);

  const rep = runExperimentE1R6Replay(seeds, 20, 1);
  assert.equal(rep.conditions.length, 3);
  assert.equal(verifyRunIntegrity(rep), true);
  const ops = rep.conditions.map((c) => c.metrics.gradientOps.mean);
  assert.equal(ops[0], ops[1], `Replay gradientOps must be matched (${ops.join(', ')})`);
  assert.equal(ops[1], ops[2], `Replay gradientOps must be matched (${ops.join(', ')})`);

  const ext = runExperimentE1R6External(seeds, 20, 1);
  assert.equal(ext.conditions.length, 3);
  assert.equal(verifyRunIntegrity(ext), true);
});
