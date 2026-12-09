import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

import { createInitialGenesisState } from '../data/initialState';
import {
  E1R8_DEFAULT_SEEDS,
  auditE1R7MatchedResourceContrasts,
  computeSplitRunHashes,
  runE1R7BaselineDuplicationAudit,
  runExperimentE1R8Audit,
  runExperimentE1R8Competition,
  runExperimentE1R8Electricity,
  runExperimentE1R8FeynmanFull,
  runExperimentE1R8HybridScaling,
  runExperimentE1R8Induction,
} from './experiments';
import type { HybridScalingRow } from './e1r8Hybrid';
import {
  createPublicFeynmanR8Tasks,
  parseMathFormula,
  evalExprNode,
  type FeynmanManifest,
  type FeynmanR8Report,
} from '../../external_benchmark/feynmanFullR8';
import type { ElectricityR8Report } from '../../external_benchmark/electricityStreamR8';
import { summarizeMetric } from './rng';

const ROOT = process.cwd();

test('External R8 evaluators have ZERO src/engine imports and ZERO eval/new Function calls', () => {
  for (const rel of [
    'external_benchmark/electricityStreamR8.ts',
    'external_benchmark/feynmanFullR8.ts',
  ]) {
    const src = fs.readFileSync(path.join(ROOT, rel), 'utf8');
    const srcNoComments = src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/.*$/gm, '');
    assert.equal(
      /\bimport\s+[\s\S]*?from\s+['"][^'"]*(?:src\/engine|e1r4|e1r5|e1r6|e1r7|e1r8|sandbox|experiments)['"]/.test(srcNoComments),
      false,
      `${rel} must not import from src/engine/*`
    );
    assert.equal(/(^|[^.\w$])eval\s*\(/.test(srcNoComments), false, `${rel} must not call eval()`);
    assert.equal(/\bnew\s+Function\s*\(/.test(srcNoComments), false, `${rel} must not call new Function()`);
  }
});

test('At least 32 runnable specs exist and 30 E1-R8 seeds are strictly disjoint from all E1..E1-R7 seeds', () => {
  const init = createInitialGenesisState();
  const runnable = init.experiments.filter((e) => e.executable);
  assert.ok(runnable.length >= 32, `Expected >= 32 runnable specs, got ${runnable.length}`);

  for (const id of [
    'E1-R8-AUDIT',
    'E1-R8',
    'E1-R8-HYBRID',
    'E1-R8-ELEC',
    'E1-R8-FEYNMAN',
    'E1-R8-INDUCT',
  ]) {
    const spec = init.experiments.find((e) => e.id === id);
    assert.ok(spec && spec.executable, `Missing executable spec ${id}`);
  }

  const priorSeeds = new Set<number>();
  for (const exp of init.experiments) {
    if (!exp.id.startsWith('E1-R8')) {
      for (const s of exp.defaultSeeds) priorSeeds.add(s);
    }
  }
  assert.equal(E1R8_DEFAULT_SEEDS.length, 30);
  assert.equal(new Set(E1R8_DEFAULT_SEEDS).size, 30);
  for (const s of E1R8_DEFAULT_SEEDS) {
    assert.equal(priorSeeds.has(s), false, `E1-R8 seed ${s} overlaps prior experiment seed`);
  }
});

test('Phase 0.1 audit confirms E1-R7 A/F identical init, post-train checksums and 8/8 primary predictions', () => {
  const report = runE1R7BaselineDuplicationAudit(12101);
  assert.equal(report.identicalInitChecksum, true);
  assert.equal(report.identicalPostTrainChecksum, true);
  assert.equal(report.identicalPrimaryPredictionsCount, report.totalSampleQueries);
  assert.equal(report.totalSampleQueries, 8);
  const run = runExperimentE1R8Audit(12101, 1);
  assert.ok(run.splitHashes?.algorithmicHash);
  assert.ok(run.integrityHash);
});

test('Phase 0.2 4-way SESOI audit reclassifies G+ vs G and D vs G+ as different_overlaps_sesoi', () => {
  const rows = auditE1R7MatchedResourceContrasts();
  const findPair = (prefix: string) => rows.find((r) => r.pair.startsWith(prefix));

  const gpVsG = findPair('G+ vs G');
  const dVsGp = findPair('D vs G+');
  const gpVsA = findPair('G+ vs A');
  const dVsF = findPair('D vs F');
  const dVsG = findPair('D vs G (');

  assert.ok(gpVsG && dVsGp && gpVsA && dVsF && dVsG);
  assert.equal(gpVsG.correctedCode, 'different_overlaps_sesoi');
  assert.equal(gpVsG.exceedsSesoi, false);
  assert.equal(dVsGp.correctedCode, 'different_overlaps_sesoi');
  assert.equal(dVsGp.exceedsSesoi, false);
  assert.equal(gpVsA.correctedCode, 'exceeds_sesoi');
  assert.equal(gpVsA.exceedsSesoi, true);
  assert.equal(dVsF.correctedCode, 'exceeds_sesoi');
  assert.equal(dVsF.exceedsSesoi, true);
  assert.equal(dVsG.correctedCode, 'equivalent_within_sesoi');
});

test('Phase 0.3 splitHashes.algorithmicHash is 100% invariant to wall-clock runtime mutations', () => {
  const makeConds = (wallMs: number, latUs: number) => [
    {
      conditionId: 'c1',
      label: 'C1',
      metrics: {
        accuracyPct: summarizeMetric([81.25], '%', true),
        wallTimeMs: summarizeMetric([wallMs], 'ms', false),
        wallLatencyUs: summarizeMetric([latUs], 'us', false),
      },
    },
  ];
  const h1 = computeSplitRunHashes({
    runId: 'R1',
    experimentId: 'E1-R8',
    version: 1,
    seeds: [18101],
    trialsPerSeed: 24,
    conditions: makeConds(12.4, 34.1),
    configPayload: { mode: 'native' },
    datasetPayload: { rows: 100 },
    extraRuntimePayload: { hostLatencyMs: 12.4 },
  });
  const h2 = computeSplitRunHashes({
    runId: 'R1',
    experimentId: 'E1-R8',
    version: 1,
    seeds: [18101],
    trialsPerSeed: 24,
    conditions: makeConds(987.6, 4210.9),
    configPayload: { mode: 'native' },
    datasetPayload: { rows: 100 },
    extraRuntimePayload: { hostLatencyMs: 987.6 },
  });
  assert.equal(h1.algorithmicHash, h2.algorithmicHash);
  assert.notEqual(h1.runtimeProfileHash, h2.runtimeProfileHash);
});

test('Phase 1 Electricity evaluator confirms 100% exact leak on real ARFF, 9 models, and Murphy identity', () => {
  const rawArff = fs.readFileSync(path.join(ROOT, 'public/external_datasets/electricity.arff'), 'utf8');
  const run = runExperimentE1R8Electricity(rawArff, 1, { maxRows: 2500, blockCount: 10 });
  const report = (run.e1r8Data as { report: ElectricityR8Report }).report;

  assert.equal(report.models.length, 9);
  assert.equal(report.exactLeakCheck.samePeriodPriceGtMa48MatchPct, 100);
  for (const m of report.models) {
    const recon = m.murphy.reliability - m.murphy.resolution + m.murphy.uncertainty;
    assert.ok(
      Math.abs(recon - m.brierScore) < 0.015,
      `Murphy decomposition mismatch for ${m.modelId}: ${recon} vs ${m.brierScore}`
    );
  }
});

test('Phase 2 Feynman evaluator parses all 99/99 official equations with zero formula leakage in public tasks', () => {
  const manifest = JSON.parse(
    fs.readFileSync(path.join(ROOT, 'public/external_datasets/pmlb_feynman_manifest.json'), 'utf8')
  ) as FeynmanManifest;
  assert.equal(manifest.equations.length, 99);

  for (const eq of manifest.equations) {
    const ast = parseMathFormula(eq.formula);
    const env: Record<string, number> = {};
    eq.vars.forEach((v, idx) => {
      const frac = 0.23 + ((idx * 0.137) % 0.58);
      env[v.name] = v.min + (v.max - v.min) * frac;
    });
    const y = evalExprNode(ast, env);
    assert.ok(Number.isFinite(y), `Equation ${eq.id} evaluated non-finite at interior point: ${y}`);
  }

  const miniManifest: FeynmanManifest = { ...manifest, equations: manifest.equations.slice(0, 4) };
  const { publicTasks } = createPublicFeynmanR8Tasks(miniManifest, 18101, 0);
  for (const t of publicTasks) {
    assert.equal('formula' in (t as unknown as Record<string, unknown>), false);
  }

  const run = runExperimentE1R8FeynmanFull(manifest, 1, {
    maxEquations: 6,
    noiseLevels: ['clean_0pct'],
  });
  const report = (run.e1r8Data as { report: FeynmanR8Report }).report;
  assert.equal(report.summariesByNoise.clean_0pct.length, 8);
});

test('Phase 3 Hybrid D+ keeps D recallAt10Pct === null and E1-R8 competition proves fixed F distinct from A', () => {
  const scale = runExperimentE1R8HybridScaling([18101], 12, 1, {
    sizes: [128, 1000],
    regime: 'batch',
    budgetMode: 'native',
  });
  const rows = (scale.e1r8Data as { scalingRows: HybridScalingRow[] }).scalingRows;
  const dRows = rows.filter((r) => r.architecture === 'D (Centroid)');
  const dpRows = rows.filter((r) => r.architecture === 'D+ (Hybrid)');
  assert.equal(dRows.length, 2);
  for (const r of dRows) {
    assert.equal(r.recallAt10Pct, null, 'D recallAt10Pct must strictly be null, never 0');
  }
  assert.ok(dpRows.some((r) => (r.fallbackTriggerRatePct ?? 0) > 0), 'D+ should trigger bounded fallback');

  const comp = runExperimentE1R8Competition(E1R8_DEFAULT_SEEDS.slice(0, 4), 16, 1, {
    family: 'algebraic_shifted',
    budgetTier: 'medium',
    comparisonMode: 'native',
  });
  const data = comp.e1r8Data as {
    fDistinctFromA: boolean;
    baselineVerification: Record<string, { initHash: string; postHash: string }>;
  };
  assert.equal(comp.conditions.length, 6);
  assert.notEqual(data.baselineVerification.A.initHash, data.baselineVerification.F.initHash);
  assert.equal(data.fDistinctFromA, true);
});

test('Phase 4 Blind Compositional Induction is visibly flagged EXPLORATORY outside primary profile', () => {
  const run = runExperimentE1R8Induction(E1R8_DEFAULT_SEEDS.slice(0, 3), 10, 1);
  const data = run.e1r8Data as {
    exploratoryOnly: boolean;
    outsidePrimaryProfile: boolean;
    rows: unknown[];
  };
  assert.equal(data.exploratoryOnly, true);
  assert.equal(data.outsidePrimaryProfile, true);
  assert.equal(data.rows.length, 6);
});
