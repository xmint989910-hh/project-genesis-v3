import test from 'node:test';
import assert from 'node:assert/strict';
import { createInitialGenesisState } from '../data/initialState';
import {
  E1R2_DEFAULT_SEEDS,
  E1R3_DEFAULT_SEEDS,
  E1R7_DEFAULT_SEEDS,
  E1R8_DEFAULT_SEEDS,
  E1R9_DEFAULT_SEEDS,
  E1R10_DEFAULT_SEEDS,
  FROZEN_E1R9_REFERENCE,
  HierarchicalProgramLibrary,
  SCALAR_12_PRIMITIVES,
  SEALED_96_STRUCTURES,
  createOpaquePrimitiveTable,
  discoverMdlAbstractions,
  instantiateSealedTaskR10,
  runExperimentE1R10Baseline,
  runExperimentE1R10Competition,
  runExperimentE1R10Robust,
  runExperimentE1R10Vector,
  validateAbstractionBehavior,
  type BaselineFreezeReport,
  type E1R10CompetitionReport,
  type E1R10RobustReport,
  type E1R10VectorReport,
  type ProgNode,
} from './experiments';

test('42 runnable specs exist and 40 E1-R10 seeds are strictly disjoint from prior seeds', () => {
  const init = createInitialGenesisState();
  const runnable = init.experiments.filter((e) => e.executable);
  assert.equal(runnable.length, 42, `Expected 42 runnable specs, got ${runnable.length}`);

  for (const id of ['E1-R10-BASE', 'E1-R10-COMP', 'E1-R10-ROBUST', 'E1-R10-VEC']) {
    const spec = init.experiments.find((e) => e.id === id);
    assert.ok(spec && spec.executable, `Missing executable spec ${id}`);
  }

  assert.equal(E1R10_DEFAULT_SEEDS.length, 40);
  const prior = new Set<number>([
    101, 202, 303, 404, 505, 606, 707, 808, 909, 1001,
    ...E1R2_DEFAULT_SEEDS,
    ...E1R3_DEFAULT_SEEDS,
    ...E1R7_DEFAULT_SEEDS,
    ...E1R8_DEFAULT_SEEDS,
    ...E1R9_DEFAULT_SEEDS,
  ]);
  for (const s of E1R10_DEFAULT_SEEDS) {
    assert.equal(prior.has(s), false, `E1-R10 seed ${s} collides with a prior milestone seed`);
  }
});

test('SEALED_96_STRUCTURES has 96 unique IDs with exact split counts (28/12/24/16/16)', () => {
  assert.equal(SEALED_96_STRUCTURES.length, 96);
  const ids = new Set(SEALED_96_STRUCTURES.map((s) => s.structureId));
  assert.equal(ids.size, 96, 'Duplicate structureId detected in SEALED_96_STRUCTURES');

  const counts: Record<string, number> = {};
  for (const s of SEALED_96_STRUCTURES) {
    counts[s.split] = (counts[s.split] ?? 0) + 1;
  }
  assert.equal(counts.train, 28);
  assert.equal(counts.val, 12);
  assert.equal(counts.test_a, 24);
  assert.equal(counts.test_b, 16);
  assert.equal(counts.test_c, 16);
});

test('Opaque primitive alias mapping is deterministic per seed, shuffled across seeds, and preserves 12-op semantics', () => {
  assert.equal(SCALAR_12_PRIMITIVES.length, 12);
  const t1 = createOpaquePrimitiveTable(35101);
  const t1Repeat = createOpaquePrimitiveTable(35101);
  const t2 = createOpaquePrimitiveTable(35214);

  assert.equal(t1.libraryHash, t1Repeat.libraryHash);
  assert.equal(t1.handles.length, 12);
  assert.notEqual(
    t1.handles.map((h) => `${h.alias}:${h.arity}`).join(','),
    t2.handles.map((h) => `${h.alias}:${h.arity}`).join(','),
    'Aliases should permute across distinct seeds'
  );

  // Aliases must be opaque (no descriptive semantic names leaked)
  for (const h of t1.handles) {
    assert.match(h.alias, /^op_[12]x_[0-9A-F]{4}$/, `Alias ${h.alias} is not opaque`);
    assert.equal('name' in h, false);
  }
});

test('Black-box sealing hides target ASTs and triggers canary on accidental inspection', () => {
  const primTable = createOpaquePrimitiveTable(35101);
  const canaryCounter = { count: 0 };
  const rec = instantiateSealedTaskR10(SEALED_96_STRUCTURES[0], primTable.handles, 35101, 2, canaryCounter);
  const pub = rec.publicTask as unknown as Record<string, unknown>;

  assert.equal(Object.isFrozen(rec.publicTask), true);
  assert.equal('evalFn' in pub, false);
  assert.equal('hiddenTag' in pub, false);
  assert.equal(canaryCounter.count, 0);

  // Accessing the hidden non-enumerable canary must increment the breach counter
  const leaked = pub['__hidden_canary_ast__'];
  assert.ok(leaked !== undefined);
  assert.equal(canaryCounter.count, 1);
});

test('Behavioral validation gate rejects degenerate, identity, unused-param, single-wrapper, and duplicate macros', () => {
  const primTable = createOpaquePrimitiveTable(35101);
  const existing = new Set<string>();

  // Locate unary/binary handles purely by probing behavior
  const findUnary = (probe: (fn: (a: number) => number) => boolean) =>
    primTable.handles.find((h) => h.arity === 1 && probe((a) => h.apply(a, 0)))!;
  const findBinary = (probe: (fn: (a: number, b: number) => number) => boolean) =>
    primTable.handles.find((h) => h.arity === 2 && probe((a, b) => h.apply(a, b)))!;

  const sub = findBinary((f) => Math.abs(f(5, 2) - 3) < 1e-9 && Math.abs(f(2, 5) + 3) < 1e-9);
  const add = findBinary((f) => Math.abs(f(5, 2) - 7) < 1e-9 && Math.abs(f(-1, 4) - 3) < 1e-9);
  const sq = findUnary((f) => Math.abs(f(3) - 9) < 1e-9 && Math.abs(f(-2) - 4) < 1e-9);
  const neg = findUnary((f) => Math.abs(f(3) + 3) < 1e-9 && Math.abs(f(-4) - 4) < 1e-9);

  // 1. Constant: sub(p0, p0) === 0
  const constNode: ProgNode = {
    kind: 'prim',
    alias: sub.alias,
    arity: 2,
    args: [{ kind: 'param', slot: 0 }, { kind: 'param', slot: 0 }],
  };
  assert.equal(validateAbstractionBehavior(constNode, 1, primTable, 1, existing).valid, false);

  // 2. Identity: neg(neg(p0)) === p0
  const idNode: ProgNode = {
    kind: 'prim',
    alias: neg.alias,
    arity: 1,
    args: [{ kind: 'prim', alias: neg.alias, arity: 1, args: [{ kind: 'param', slot: 0 }] }],
  };
  assert.equal(validateAbstractionBehavior(idNode, 1, primTable, 1, existing).valid, false);

  // 3. Unused parameter (arity 2): sq(sq(p0)) ignores p1
  const unusedNode: ProgNode = {
    kind: 'prim',
    alias: sq.alias,
    arity: 1,
    args: [{ kind: 'prim', alias: sq.alias, arity: 1, args: [{ kind: 'param', slot: 0 }] }],
  };
  assert.equal(validateAbstractionBehavior(unusedNode, 2, primTable, 1, existing).reason, 'unused_parameter');

  // 4. Single-primitive wrapper: sq(p0)
  const singleNode: ProgNode = {
    kind: 'prim',
    alias: sq.alias,
    arity: 1,
    args: [{ kind: 'param', slot: 0 }],
  };
  assert.equal(validateAbstractionBehavior(singleNode, 1, primTable, 1, existing).reason, 'single_primitive_wrapper');

  // 5. Valid genuine composition + semantic duplicate rejection: sq(add(p0, p1)) vs sq(add(p1, p0))
  const validNode: ProgNode = {
    kind: 'prim',
    alias: sq.alias,
    arity: 1,
    args: [{ kind: 'prim', alias: add.alias, arity: 2, args: [{ kind: 'param', slot: 0 }, { kind: 'param', slot: 1 }] }],
  };
  const v1 = validateAbstractionBehavior(validNode, 2, primTable, 1, existing);
  assert.equal(v1.valid, true);
  existing.add(v1.behaviorHash);

  const dupNode: ProgNode = {
    kind: 'prim',
    alias: sq.alias,
    arity: 1,
    args: [{ kind: 'prim', alias: add.alias, arity: 2, args: [{ kind: 'param', slot: 1 }, { kind: 'param', slot: 0 }] }],
  };
  assert.equal(validateAbstractionBehavior(dupNode, 2, primTable, 1, existing).reason, 'semantic_duplicate');
});

test('Library serialization/reload round-trip and rollback preserve unaffected macros', () => {
  const primTable = createOpaquePrimitiveTable(35101);
  const add = primTable.handles.find((h) => h.arity === 2 && Math.abs(h.apply(3, 4) - 7) < 1e-9)!;
  const sub = primTable.handles.find((h) => h.arity === 2 && Math.abs(h.apply(5, 2) - 3) < 1e-9 && Math.abs(h.apply(2, 5) + 3) < 1e-9)!;
  const sq = primTable.handles.find((h) => h.arity === 1 && Math.abs(h.apply(3) - 9) < 1e-9)!;

  const pA: ProgNode = {
    kind: 'prim',
    alias: sq.alias,
    arity: 1,
    args: [{ kind: 'prim', alias: add.alias, arity: 2, args: [{ kind: 'var', idx: 0 }, { kind: 'var', idx: 1 }] }],
  };
  const pB: ProgNode = {
    kind: 'prim',
    alias: sq.alias,
    arity: 1,
    args: [{ kind: 'prim', alias: sub.alias, arity: 2, args: [{ kind: 'var', idx: 0 }, { kind: 'var', idx: 1 }] }],
  };

  const lib = discoverMdlAbstractions(
    [
      { taskId: 'T1', ast: pA },
      { taskId: 'T2', ast: pA },
      { taskId: 'T3', ast: pB },
      { taskId: 'T4', ast: pB },
    ],
    primTable,
    35101,
    { maxAbstractions: 6, useAntiUnification: true }
  );

  assert.ok(lib.getActive().length >= 2, `Expected >=2 learned macros, got ${lib.getActive().length}`);
  const snap = lib.serialize();
  const reloaded = HierarchicalProgramLibrary.deserialize(snap);
  assert.equal(reloaded.contentHash(), lib.contentHash());
  assert.equal(reloaded.getActive().length, lib.getActive().length);

  // Rollback first macro and verify second remains active
  const beforeIds = reloaded.getActive().map((m) => m.id);
  const target = beforeIds[0];
  reloaded.rollbackAbstraction(target, 'UNIT_TEST', 'unit test rollback');
  assert.equal(reloaded.rollbackCount, 1);
  assert.equal(reloaded.getById(target)?.validationStatus, 'rolled_back');
  assert.equal(reloaded.getActive().length, beforeIds.length - 1);
  assert.ok(reloaded.getActive().some((m) => m.id === beforeIds[1]));
});

test('Phase 0 baseline freeze reproduces exact frozen E1-R9 algorithmic hashes', () => {
  const run = runExperimentE1R10Baseline(1);
  const rep = run.e1r10Data as unknown as BaselineFreezeReport;
  assert.equal(rep.inductionAlgoHash, FROZEN_E1R9_REFERENCE.inductionAlgoHash);
  assert.equal(rep.scalingAlgoHash, FROZEN_E1R9_REFERENCE.scalingNativeAlgoHash);
  assert.equal(rep.inductionHashMatched, true);
  assert.equal(rep.scalingHashMatched, true);
  assert.equal(rep.scalingAllNested, true);
  assert.equal(rep.allBaselineChecksPassed, true);
});

test('E1-R10 competition is deterministic, canary-clean, and satisfies exact lifecycle op accounting', () => {
  const r1 = runExperimentE1R10Competition([35101], 1, {
    budgetMode: 'native',
    candidateBudget: 400,
    scoringLoss: 'huber',
    includeFixedBudgetCurve: false,
  });
  const r2 = runExperimentE1R10Competition([35101], 1, {
    budgetMode: 'native',
    candidateBudget: 400,
    scoringLoss: 'huber',
    includeFixedBudgetCurve: false,
  });
  assert.equal(r1.splitHashes?.algorithmicHash, r2.splitHashes?.algorithmicHash);

  const rep = r1.e1r10Data as unknown as E1R10CompetitionReport;
  assert.equal(rep.canaryBreachCount, 0);
  assert.equal(rep.primaryArchitectures.length, 7);
  assert.equal(rep.negativeControls.length, 5);

  for (const a of [...rep.primaryArchitectures, ...rep.negativeControls]) {
    assert.equal(
      a.totalLifecycleOps,
      a.discoveryOps + a.validationOps + a.guidanceTrainOps + a.totalSearchOps + a.totalLookupOps,
      `Lifecycle ops mismatch on ${a.archId}`
    );
  }
});

test('Phase 6 robustness detects & rolls back adversarial false motifs with 100% unaffected retention', () => {
  const run = runExperimentE1R10Robust([35101], 1);
  const rep = run.e1r10Data as unknown as E1R10RobustReport;
  assert.equal(rep.confirmatoryRows.length, 15);
  assert.equal(rep.validationPreregistration.filter((v) => v.selectedAsPrimary).length, 1);

  const advRows = rep.confirmatoryRows.filter((r) => r.regime === 'adversarial_false_motif');
  assert.equal(advRows.length, 3);
  for (const row of advRows) {
    assert.equal(row.rollbackSuccessPct, 100, `Expected 100% rollback on adversarial ${row.loss}`);
    assert.equal(row.unaffectedRetentionPct, 100, `Expected 100% retention on adversarial ${row.loss}`);
  }
});

test('Phase 7 exploratory vectorial DSL track is explicitly flagged exploratory across 2D/3D/4D', () => {
  const run = runExperimentE1R10Vector([35101], 1);
  const rep = run.e1r10Data as unknown as E1R10VectorReport;
  assert.equal(rep.exploratoryFlag, true);
  assert.deepEqual(
    rep.summariesByDim.map((s) => s.dim),
    [2, 3, 4]
  );
});
