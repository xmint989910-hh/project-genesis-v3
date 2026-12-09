import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createInitialGenesisState } from '../data/initialState';
import {
  E1R9_DEFAULT_SEEDS,
  RECOVERED_FEYNMAN_II_11_17,
  SEALED_52_TASK_STRUCTURES,
  auditCanonicalFeynmanInventory,
  runExperimentE1R9Audit,
  runExperimentE1R9Induction,
  runExperimentE1R9Scaling,
  runExperimentE1R9Power,
  runExperimentE1R9FeynmanRobust,
  runExperimentE1R9ElectricityClosure,
  type E1R9AuditPayload,
  type E1R9InductionReport,
  type E1R9ScalingReport,
  type PowerCalculationRow,
} from './experiments';
import {
  verifyCausalAffineCancellation,
  type ElectricityClosureR9Report,
} from '../../external_benchmark/electricityClosureR9';
import {
  UNAVAILABLE_EXTERNAL_SR_BASELINES,
  type FeynmanRobustR9Report,
} from '../../external_benchmark/feynmanRobustR9';
import type { FeynmanManifest } from '../../external_benchmark/feynmanFullR8';

const ROOT = process.cwd();

test('E1-R9 external evaluators have ZERO src/engine/* imports and ZERO eval/new Function', () => {
  for (const rel of [
    'external_benchmark/electricityClosureR9.ts',
    'external_benchmark/feynmanRobustR9.ts',
  ]) {
    const src = fs.readFileSync(path.join(ROOT, rel), 'utf8');
    const srcNoComments = src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '');
    assert.equal(
      /\bimport\s+[\s\S]*?from\s+['"][^'"]*(?:src\/engine|e1r4|e1r5|e1r6|e1r7|e1r8|e1r9|sandbox|experiments)['"]/.test(
        srcNoComments
      ),
      false,
      `${rel} must not import from src/engine/*`
    );
    assert.equal(/(^|[^.\w$])eval\s*\(/.test(srcNoComments), false, `${rel} must not call eval()`);
    assert.equal(/\bnew\s+Function\s*\(/.test(srcNoComments), false, `${rel} must not call new Function()`);
  }
});

test('38 runnable specs exist and 60 E1-R9 seeds are strictly disjoint from E1..E1-R8 seeds', () => {
  const init = createInitialGenesisState();
  const runnable = init.experiments.filter((e) => e.executable);
  assert.ok(runnable.length >= 38, `Expected at least 38 runnable specs, got ${runnable.length}`);

  for (const id of [
    'E1-R9-AUDIT',
    'E1-R9-INDUCT',
    'E1-R9-FEYNMAN',
    'E1-R9-SCALE',
    'E1-R9-ELEC',
    'E1-R9-POWER',
  ]) {
    const spec = init.experiments.find((e) => e.id === id);
    assert.ok(spec && spec.executable, `Missing executable spec ${id}`);
  }

  assert.equal(E1R9_DEFAULT_SEEDS.length, 60);
  const r9Set = new Set(E1R9_DEFAULT_SEEDS);
  assert.equal(r9Set.size, 60, 'E1-R9 seeds must be unique');

  for (const exp of init.experiments) {
    if (exp.id.startsWith('E1-R9')) continue;
    for (const s of exp.defaultSeeds) {
      assert.equal(r9Set.has(s), false, `E1-R9 seed collision with ${exp.id}: seed ${s}`);
    }
  }
});

test('Phase 0.1/0.2: Exact Murphy decomposition < 1e-8 on real electricity.arff & affine cancellation proof', () => {
  const proof = verifyCausalAffineCancellation();
  assert.ok(proof.maxAbsErrorExactFloat < 1e-12, `Exact affine err too high: ${proof.maxAbsErrorExactFloat}`);
  assert.ok(proof.maxAbsError6DecRounded < 2e-5, `6-dec rounded affine err too high: ${proof.maxAbsError6DecRounded}`);

  const arff = fs.readFileSync(path.join(ROOT, 'public/external_datasets/electricity.arff'), 'utf8');
  const run = runExperimentE1R9ElectricityClosure(arff, 1, {
    regime: 'causal_no_vic_imputation',
    maxRows: 4000,
    blockCount: 10,
  });
  const rep = (run.e1r9Data as { report: ElectricityClosureR9Report }).report;
  assert.equal(rep.models.length, 9);
  assert.equal(rep.strictlyOnlineCausal, true);
  assert.ok(rep.maxBinnedMurphyError < 1e-8, `Binned Murphy err: ${rep.maxBinnedMurphyError}`);
  assert.ok(rep.maxRawExactMurphyError < 1e-8, `Raw SCJ Murphy err: ${rep.maxRawExactMurphyError}`);

  const vicPrice = rep.featureAudits.find((f) => f.feature === 'vicprice');
  assert.ok(vicPrice && vicPrice.hasGlobalMeanImputation, 'Must detect Weka global-mean imputation on vicprice');
});

test('Phase 0.3/0.4: Canonical 100-eq Feynman map identifies feynman_II_11_17 & Audit verifies baseline F', () => {
  const manifest = JSON.parse(
    fs.readFileSync(path.join(ROOT, 'public/external_datasets/pmlb_feynman_manifest.json'), 'utf8')
  ) as FeynmanManifest;
  const inv = auditCanonicalFeynmanInventory(manifest);
  assert.equal(inv.canonicalCount, 100);
  assert.equal(inv.pmlbPresentCount, 99);
  assert.deepEqual(inv.omittedIds, ['feynman_II_11_17']);
  assert.equal(inv.operatorsInFrozenGrammar, true);
  assert.equal(RECOVERED_FEYNMAN_II_11_17.id, 'feynman_II_11_17');

  const auditRun = runExperimentE1R9Audit({ manifest, seed: 25101 }, 1);
  const payload = auditRun.e1r9Data as unknown as E1R9AuditPayload;
  assert.ok(payload.brierRows.every((r) => r.passesTolerance1e8));
  assert.equal(payload.baselineFTelemetry.architectureFFixed.distinctInitChecksum, true);
  assert.equal(payload.baselineFTelemetry.architectureFFixed.distinctPostChecksum, true);
});

test('Phase 1: Blind Induction has 52 distinct structures, 8 held-out, zero canary breaches & deterministic hash', () => {
  assert.equal(SEALED_52_TASK_STRUCTURES.length, 52);
  const ids = new Set(SEALED_52_TASK_STRUCTURES.map((s) => s.structureId));
  assert.equal(ids.size, 52, 'All 52 structureIds must be distinct');

  const r1 = runExperimentE1R9Induction([25101], 1, { candidateBudget: 160, maxQueryBudget: 4 });
  const r2 = runExperimentE1R9Induction([25101], 1, { candidateBudget: 160, maxQueryBudget: 4 });
  assert.equal(r1.splitHashes?.algorithmicHash, r2.splitHashes?.algorithmicHash, 'Must be deterministic');

  const rep = r1.e1r9Data as unknown as E1R9InductionReport;
  assert.equal(rep.taskStructureCount, 52);
  assert.equal(rep.heldoutTransferCount, 8);
  assert.equal(rep.canaryTriggeredCount, 0, 'Canary guard must never be triggered');
  assert.equal(rep.architectureSummaries.length, 6);
  assert.ok(rep.perTaskSample.every((t) => t.queriesUsed <= 4), 'Query budget strictly enforced');
});

test('Phase 2: Noise-Robust Feynman SR returns 6 strategies, recovered II.11.17 & 2 unavailable external baselines', () => {
  const manifest = JSON.parse(
    fs.readFileSync(path.join(ROOT, 'public/external_datasets/pmlb_feynman_manifest.json'), 'utf8')
  ) as FeynmanManifest;
  const run = runExperimentE1R9FeynmanRobust(manifest, 1, {
    maxEquations: 6,
    noiseConditions: ['clean', 'outlier_15pct'],
  });
  const rep = (run.e1r9Data as { report: FeynmanRobustR9Report }).report;
  assert.equal(rep.evaluatedPmlbCount, 6);
  assert.equal(rep.matrixRows.length, 6);
  assert.equal(rep.recoveredII1117Included, true);
  assert.ok(rep.recoveredII1117Results.length >= 12);
  assert.equal(UNAVAILABLE_EXTERNAL_SR_BASELINES.length, 2);
  assert.ok(rep.unavailableBaselines.every((b) => b.status === 'unavailable'));
});

test('Phase 3: Strictly nested D+ scaling verifies prefix hashes, Recall@10=null for D, HNSW-Lite & lifecycle ops', () => {
  const run = runExperimentE1R9Scaling([25101], 1, {
    sizes: [128, 1000],
    budgetMode: 'native',
    queryCount: 16,
  });
  const rep = run.e1r9Data as unknown as E1R9ScalingReport;
  assert.equal(rep.allPrefixesStrictlyNested, true);
  assert.ok(rep.nestedPrefixHashes.every((h) => h.matchesBase128));
  assert.ok(rep.rows.some((r) => r.architecture === 'HNSW-Lite'));

  const dRows = rep.rows.filter((r) => r.architecture === 'D (Centroid)');
  assert.ok(dRows.length === 2);
  for (const r of dRows) {
    assert.equal(r.recallAt10Pct, null, 'D Recall@10 must strictly be null (never 0)');
  }
  for (const r of rep.rows) {
    assert.equal(
      r.totalLifecycleOps,
      r.buildOps + r.updateOps + r.queryOps * rep.queryCount,
      `Lifecycle accounting mismatch for ${r.architecture} @ N=${r.sizeN}`
    );
  }
  assert.ok(rep.triggerComparison.length >= 4);
  assert.ok(rep.dipAblations.length >= 4);
});

test('Phase 5: Prospective power analysis shows n=30 is underpowered (<80%) for SESOI ±2.50 pp under Holm α/6', () => {
  const run = runExperimentE1R9Power(1);
  const rows = (run.e1r9Data as { rows: PowerCalculationRow[] }).rows;
  const holmRows = rows.filter((r) => r.alpha < 0.02);
  assert.equal(holmRows.length, 6);
  assert.ok(holmRows.every((r) => r.powerAtN30Pct < 80 && !r.adequatelyPoweredAtN30));
  assert.ok(holmRows.every((r) => r.nFor80Power > 30 && r.nFor90Power > r.nFor80Power));
});
