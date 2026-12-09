import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { createInitialGenesisState } from '../data/initialState';
import {
  E1R2_DEFAULT_SEEDS,
  E1R3_DEFAULT_SEEDS,
  E1R4_DEFAULT_SEEDS,
  E1R5_DEFAULT_SEEDS,
  E1R6_DEFAULT_SEEDS,
  E1R6_VALIDATION_SEEDS,
  E1R6_FROZEN_SNAPSHOT,
  E1R7_DEFAULT_SEEDS,
  UnifiedLSHIndex,
  applyHolmCorrection,
  classifyThreeWayClaim,
  computeProspectivePowerPairedT,
  minNForPowerPairedT,
  runExperimentE1R6,
  runExperimentE1R6Scaling,
  runExperimentE1R6Decouple,
  runExperimentE1R6Calibration,
  runExperimentE1R6Safety,
  runExperimentE1R6Replay,
  runExperimentE1R6External,
  runExperimentE1R7Competition,
  runExperimentE1R7RetrievalScaling,
  runExperimentE1R7Replay,
  runExperimentE1R7Safety,
  runExperimentE1R7Feynman,
  runExperimentE1R7Electricity,
  verifyRunIntegrity,
} from './experiments';
import {
  createPublicFeynmanTasks,
  parseCustomSymbolicCsv,
} from '../../external_benchmark/srbenchFeynman';
import {
  ELECTRICITY_PROVENANCE,
  parseElectricityArff,
} from '../../external_benchmark/electricityStream';

function collectTsFiles(dir: string): string[] {
  const out: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...collectTsFiles(full));
    } else if (entry.isFile() && /\.(ts|tsx)$/.test(entry.name) && !entry.name.endsWith('.test.ts')) {
      out.push(full);
    }
  }
  return out;
}

test('Phase 0 audit: ZERO fb.outcomeY occurrences remain across src/ and external_benchmark/', () => {
  const files = [
    ...collectTsFiles(path.resolve(process.cwd(), 'src')),
    ...collectTsFiles(path.resolve(process.cwd(), 'external_benchmark')),
  ];
  const docOnlyAuditFiles = new Set([
    'src/engine/e1r6Snapshot.ts',
    'src/components/E1R7Dashboard.tsx',
  ]);
  const offenders: string[] = [];
  for (const f of files) {
    const rel = path.relative(process.cwd(), f);
    if (docOnlyAuditFiles.has(rel)) continue;
    const text = fs.readFileSync(f, 'utf8');
    if (/\bfb\.outcomeY\b/.test(text) || /\.\s*outcomeY\b/.test(text)) {
      offenders.push(rel);
    }
  }
  assert.deepEqual(offenders, [], `Found stale outcomeY references in: ${offenders.join(', ')}`);
  assert.ok(Object.isFrozen(E1R6_FROZEN_SNAPSHOT));
});

test('Phase 0 audit: ALL frozen E1-R6 post-fix integrity hashes remain untouched', () => {
  const r6Alg = runExperimentE1R6(E1R6_DEFAULT_SEEDS, 24, 1, {
    family: 'algebraic_shifted',
    budgetTier: 'medium',
    counterbalanced: true,
  });
  const r6Scale = runExperimentE1R6Scaling(E1R6_DEFAULT_SEEDS, 24, 1, {
    family: 'algebraic_shifted',
  });
  const r6Dec = runExperimentE1R6Decouple(E1R6_DEFAULT_SEEDS, 24, 1);
  const r6Cal = runExperimentE1R6Calibration(E1R6_DEFAULT_SEEDS, 24, 1);
  const r6Saf = runExperimentE1R6Safety(E1R6_DEFAULT_SEEDS, 24, 1);
  const r6Rep = runExperimentE1R6Replay(E1R6_DEFAULT_SEEDS, 24, 1);
  const r6Ext = runExperimentE1R6External(E1R6_DEFAULT_SEEDS, 24, 1);

  assert.equal(r6Alg.integrityHash, '4AD65986373A9033');
  assert.equal(r6Scale.integrityHash, 'CD07FFA049FDB3A1');
  assert.equal(r6Dec.integrityHash, 'AE756133CAE3C5D1');
  assert.equal(r6Cal.integrityHash, 'D1FFEE53FE8A7EB2');
  assert.equal(r6Saf.integrityHash, '200E4B66C9A3F2E4');
  assert.equal(r6Rep.integrityHash, '1102F649C4A04093');
  assert.equal(r6Ext.integrityHash, '900B46E89558CC7D');
});

test('Standalone external benchmarks have ZERO imports from src/engine/*', () => {
  for (const rel of [
    'external_benchmark/srbenchFeynman.ts',
    'external_benchmark/electricityStream.ts',
  ]) {
    const src = fs.readFileSync(path.resolve(process.cwd(), rel), 'utf8');
    assert.equal(
      /\bimport\s+[\s\S]*?from\s+['"][^'"]*(?:src\/engine|e1r4|e1r5|e1r6|e1r7|sandbox|experiments)['"]/.test(src),
      false,
      `${rel} must not import from src/engine/*`
    );
    assert.equal(/\brequire\s*\(/.test(src), false, `${rel} must not call require()`);
  }
});

test('26 runnable specs exist and 30 E1-R7 seeds are strictly disjoint from all prior seeds', () => {
  const init = createInitialGenesisState();
  const runnable = init.experiments.filter((e) => e.executable);
  assert.ok(runnable.length >= 26, `Expected at least 26 runnable specs, got ${runnable.length}`);

  for (const id of [
    'E1-R7',
    'E1-R7-SCALE',
    'E1-R7-REPLAY',
    'E1-R7-SAFETY',
    'E1-R7-FEYNMAN',
    'E1-R7-ELEC',
  ]) {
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
    ...E1R6_DEFAULT_SEEDS,
    ...E1R6_VALIDATION_SEEDS,
  ]);
  assert.equal(E1R7_DEFAULT_SEEDS.length, 30);
  const unique = new Set(E1R7_DEFAULT_SEEDS);
  assert.equal(unique.size, 30, 'E1R7_DEFAULT_SEEDS must be unique');
  for (const s of E1R7_DEFAULT_SEEDS) {
    assert.equal(prior.has(s), false, `E1-R7 seed ${s} overlaps a prior experiment seed`);
  }
});

test('Statistical helpers: Holm-Bonferroni, 3-way SESOI classification, and prospective power', () => {
  const holm = applyHolmCorrection([0.004, 0.02, 0.04, 0.25], 0.05);
  assert.equal(holm.length, 4);
  assert.equal(holm[0].significant, true);
  assert.ok(Math.abs(holm[0].adjustedP - 0.016) < 1e-9);
  assert.equal(holm[1].significant, false);
  assert.ok(Math.abs(holm[1].adjustedP - 0.06) < 1e-9);
  assert.equal(holm[2].significant, false);
  assert.ok(holm[2].adjustedP >= holm[1].adjustedP, 'Holm adjusted p must be step-down monotonic');
  assert.equal(holm[3].significant, false);

  assert.equal(classifyThreeWayClaim(true, true).code, 'different_yet_practically_equivalent');
  assert.equal(classifyThreeWayClaim(true, false).code, 'statistically_different_beyond_sesoi');
  assert.equal(classifyThreeWayClaim(false, true).code, 'practically_equivalent_no_sig_diff');
  assert.equal(classifyThreeWayClaim(false, false).code, 'insufficient_evidence');

  const pwr30 = computeProspectivePowerPairedT(0.65, 30, 0.05);
  assert.ok(pwr30 >= 0.9, `Expected power >= 0.90 for dz=0.65, n=30, got ${pwr30}`);
  const minN = minNForPowerPairedT(0.65, 0.05, 0.9);
  assert.ok(minN >= 24 && minN <= 30, `Expected minN in [24, 30], got ${minN}`);
});

test('UnifiedLSHIndex supports deterministic insert, remove, queryCandidates, and positive memory accounting', () => {
  const idxA = new UnifiedLSHIndex(8, 6, 5, 12101, 256);
  const idxB = new UnifiedLSHIndex(8, 6, 5, 12101, 256);
  const vecs = [
    [1, 0, 0, 0, 0, 0, 0, 0],
    [0.98, 0.15, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 0],
    [-1, 0, 0, 0, 0, 0, 0, 0],
  ];
  for (let i = 0; i < vecs.length; i++) {
    idxA.insert(i, vecs[i]);
    idxB.insert(i, vecs[i]);
  }
  assert.ok(idxA.indexOverheadFloats() > 0);
  const qA = idxA.queryCandidates([0.99, 0.05, 0, 0, 0, 0, 0, 0], 1, 10);
  const qB = idxB.queryCandidates([0.99, 0.05, 0, 0, 0, 0, 0, 0], 1, 10);
  assert.deepEqual(qA.candidates, qB.candidates);
  assert.ok(qA.candidates.includes(0), 'Exact near-neighbor should be retrieved by LSH');

  idxA.remove(0);
  const qAfter = idxA.queryCandidates([0.99, 0.05, 0, 0, 0, 0, 0, 0], 1, 10);
  assert.equal(qAfter.candidates.includes(0), false, 'Removed slot must not be returned');
});

test('Public Feynman tasks strip hidden ground-truth formula & evaluator (zero leakage)', () => {
  const tasks = createPublicFeynmanTasks(12101, 20, 20);
  assert.equal(tasks.length, 12);
  for (const t of tasks) {
    const raw = t as unknown as Record<string, unknown>;
    assert.equal('trueFormula' in raw, false, `Task ${t.id} leaked trueFormula`);
    assert.equal('evalFn' in raw, false, `Task ${t.id} leaked evalFn`);
    assert.equal(t.trainX.length, 20);
    assert.equal(t.testX.length, 20);
  }
});

test('Real external datasets: custom CSV importer, Electricity ARFF integrity (45,312 rows & exact MD5), no synthetic fallback', () => {
  const csv = [
    'x1,x2,y',
    ...Array.from({ length: 24 }, (_, i) => `${i + 1},${(i % 5) + 1},${2 * (i + 1) + 3 * ((i % 5) + 1)}`),
  ].join('\n');
  const parsedCsv = parseCustomSymbolicCsv(csv, 'linear_test.csv');
  assert.equal(parsedCsv.rowCount, 24);
  assert.ok(parsedCsv.linearRidgeTestR2 > 0.99);

  assert.throws(() => parseElectricityArff(''), /empty|short|rows/i);
  assert.throws(() => parseElectricityArff('@relation test\n@data\n0,1,0.1,0.1,0.1,0.1,0.1,0.1,UP\n'), /rows/i);

  const arffPath = path.resolve(process.cwd(), 'public/external_datasets/electricity.arff');
  const rawBuf = fs.readFileSync(arffPath);
  const md5 = crypto.createHash('md5').update(rawBuf).digest('hex');
  assert.equal(md5, ELECTRICITY_PROVENANCE.officialMd5, 'electricity.arff MD5 mismatch');

  const parsed = parseElectricityArff(rawBuf.toString('utf8'));
  assert.equal(parsed.rows.length, 45312, 'Expected exact 45,312 OpenML #151 rows');
});

test('E1-R7 competition runs Native & Matched-Resource with 5-axis profiles, provenance, and deterministic algorithmic metrics', () => {
  const seeds = E1R7_DEFAULT_SEEDS.slice(0, 4);
  const nat1 = runExperimentE1R7Competition(seeds, 16, 1, {
    family: 'algebraic_shifted',
    budgetTier: 'medium',
    comparisonMode: 'native',
    counterbalanced: true,
  });
  const nat2 = runExperimentE1R7Competition(seeds, 16, 1, {
    family: 'algebraic_shifted',
    budgetTier: 'medium',
    comparisonMode: 'native',
    counterbalanced: true,
  });
  const matched = runExperimentE1R7Competition(seeds, 16, 1, {
    family: 'algebraic_shifted',
    budgetTier: 'medium',
    comparisonMode: 'matched_resource',
    counterbalanced: true,
  });

  assert.equal(nat1.conditions.length, 5);
  assert.equal(matched.conditions.length, 5);
  assert.equal(nat1.fiveAxisProfiles?.length, 5);
  assert.equal(nat1.provenance?.delayedFeedbackVerified, true);
  assert.equal(verifyRunIntegrity(nat1), true);
  assert.equal(verifyRunIntegrity(matched), true);

  for (let i = 0; i < nat1.conditions.length; i++) {
    const c1 = nat1.conditions[i];
    const c2 = nat2.conditions[i];
    assert.equal(c1.conditionId, c2.conditionId);
    for (const k of [
      'macro5',
      'episodicAxis',
      'semanticAxis',
      'proceduralAxis',
      'causalAxis',
      'reliabilityAxis',
      'retrievalOps',
      'totalFlops',
      'totalFloats',
      'indexFloats',
    ]) {
      assert.equal(c1.metrics[k].mean, c2.metrics[k].mean, `${c1.conditionId}.${k} not deterministic`);
    }
  }
});

test('E1-R7 Retrieval Scaling, Replay (matched gradientOps), Safety (16 matrix rows), Feynman (12 eqs), and Electricity (2,000 real rows)', () => {
  const seeds = E1R7_DEFAULT_SEEDS.slice(0, 4);

  const scale = runExperimentE1R7RetrievalScaling(seeds, 12, 1, [128, 1000]);
  assert.equal(verifyRunIntegrity(scale), true);
  assert.ok(scale.conditions.length >= 2);

  const replay = runExperimentE1R7Replay(seeds, 16, 1);
  assert.equal(verifyRunIntegrity(replay), true);
  assert.equal(replay.conditions.length, 16);
  const gradOps = replay.conditions.map((c) => c.metrics.gradientOps.mean);
  assert.equal(new Set(gradOps).size, 1, `All 16 replay cells must have exact equal gradientOps: ${gradOps.join(', ')}`);

  const safety = runExperimentE1R7Safety(seeds, 16, 1);
  assert.equal(verifyRunIntegrity(safety), true);
  assert.equal(safety.conditions.length, 16);
  const safetyRows = (safety.e1r7Data as { matrixRows?: unknown[] } | undefined)?.matrixRows ?? [];
  assert.equal(safetyRows.length, 16, `Expected 16 safety matrix rows (4x4), got ${safetyRows.length}`);

  const feyn = runExperimentE1R7Feynman(seeds, 12, 1);
  assert.equal(verifyRunIntegrity(feyn), true);
  assert.equal(feyn.conditions.length, 6);

  const rawArff = fs.readFileSync(path.resolve(process.cwd(), 'public/external_datasets/electricity.arff'), 'utf8');
  const elec = runExperimentE1R7Electricity(rawArff, 1, { maxRows: 2000, blockCount: 10 });
  assert.equal(verifyRunIntegrity(elec), true);
  assert.equal(elec.conditions.length, 6);
});
