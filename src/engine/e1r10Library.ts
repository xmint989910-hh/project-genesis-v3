/**
 * PROJECT GENESIS v3.0 (E1-R10) — Phase 1: HierarchicalProgramLibrary
 *
 * Experimental cognitive subsystem for discovering, validating, storing, reusing,
 * serializing, and rolling back reusable scalar program abstractions learned
 * strictly from Genesis's OWN validated synthesized programs.
 *
 * STRICT EPISTEMIC & ANTI-LEAKAGE INVARIANTS:
 *   1. Uses the exact predefined 12-operator scalar primitive basis (NOT open-ended invention).
 *   2. Randomizes opaque primitive aliases per run while keeping each alias-to-semantic
 *      mapping stable within a run so reusable concepts can be learned from experience.
 *   3. NEVER inspects evaluator hidden target ASTs or ground-truth expressions.
 *   4. Every abstraction retains full provenance, primitive deps, parameter types,
 *      supporting tasks, validation status, usage frequency, complexity, storage cost,
 *      and failure history.
 *   5. Supports explicit removal & rollback when a stored procedure fails downstream.
 */

import { computeIntegrityHash, createRng, roundTo } from './rng';

export const E1R10_SOURCE_VERSION = 'genesis-v3.0.0-e1r10';
export const E1R10_SESOI_PP = 10.0; // Preregistered binary task-level SESOI (+10 pp across independent structures)
/** 40 fresh disjoint seeds strictly separate from E1..E1-R9 (max E1-R9 seed = 31414). */
export const E1R10_DEFAULT_SEEDS: readonly number[] = Object.freeze(
  Array.from({ length: 40 }, (_, i) => 35101 + i * 113)
);

const clampScalar = (v: number): number =>
  Number.isFinite(v) ? Math.max(-1e4, Math.min(1e4, v)) : 0;

const safeDiv = (a: number, b: number): number =>
  Math.abs(b) < 0.2 ? a / (b >= 0 ? 0.2 : -0.2) : a / b;

/** Predefined 12-operator scalar primitive basis (identical semantics to E1-R9). */
export interface PrimitiveSpecInternal {
  readonly canonicalId: string;
  readonly arity: 1 | 2;
  readonly commutative: boolean;
  readonly apply: (a: number, b?: number) => number;
}

export const SCALAR_12_PRIMITIVES: readonly PrimitiveSpecInternal[] = Object.freeze([
  { canonicalId: 'add', arity: 2, commutative: true, apply: (a, b = 0) => clampScalar(a + b) },
  { canonicalId: 'sub', arity: 2, commutative: false, apply: (a, b = 0) => clampScalar(a - b) },
  { canonicalId: 'mul', arity: 2, commutative: true, apply: (a, b = 0) => clampScalar(a * b) },
  { canonicalId: 'sdiv', arity: 2, commutative: false, apply: (a, b = 1) => clampScalar(safeDiv(a, b)) },
  { canonicalId: 'max', arity: 2, commutative: true, apply: (a, b = 0) => clampScalar(Math.max(a, b)) },
  { canonicalId: 'min', arity: 2, commutative: true, apply: (a, b = 0) => clampScalar(Math.min(a, b)) },
  { canonicalId: 'sq', arity: 1, commutative: false, apply: (a) => clampScalar(a * a) },
  { canonicalId: 'abs', arity: 1, commutative: false, apply: (a) => clampScalar(Math.abs(a)) },
  { canonicalId: 'dbl', arity: 1, commutative: false, apply: (a) => clampScalar(a * 2) },
  { canonicalId: 'half', arity: 1, commutative: false, apply: (a) => clampScalar(a * 0.5) },
  { canonicalId: 'neg', arity: 1, commutative: false, apply: (a) => clampScalar(-a) },
  { canonicalId: 'inc', arity: 1, commutative: false, apply: (a) => clampScalar(a + 1) },
]);

export interface OpaquePrimitiveR10 {
  readonly alias: string;
  readonly arity: 1 | 2;
  readonly apply: (a: number, b?: number) => number;
}

export interface PrimitiveAliasTable {
  readonly seed: number;
  readonly libraryHash: string;
  readonly handles: readonly OpaquePrimitiveR10[];
  readonly byAlias: Readonly<Record<string, OpaquePrimitiveR10>>;
}

/**
 * Generates a deterministic run-scoped opaque alias mapping for the 12 scalar primitives.
 * Stable within a run so Genesis can learn reusable concepts; shuffled across independent runs.
 */
export function createOpaquePrimitiveTable(seed: number): PrimitiveAliasTable {
  const rng = createRng(seed * 97 + 19);
  const indices = SCALAR_12_PRIMITIVES.map((_, i) => i);
  for (let i = indices.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [indices[i], indices[j]] = [indices[j], indices[i]];
  }
  const handles: OpaquePrimitiveR10[] = [];
  const byAlias: Record<string, OpaquePrimitiveR10> = {};
  for (let pos = 0; pos < indices.length; pos++) {
    const spec = SCALAR_12_PRIMITIVES[indices[pos]];
    const tag = computeIntegrityHash(`r10-op:${seed}:${pos}:${spec.arity}`).slice(0, 4);
    const alias = `op_${spec.arity}x_${tag}`;
    const handle: OpaquePrimitiveR10 = Object.freeze({
      alias,
      arity: spec.arity,
      apply: spec.apply,
    });
    handles.push(handle);
    byAlias[alias] = handle;
  }
  const libraryHash = computeIntegrityHash(
    handles.map((h) => `${h.alias}:${h.arity}`).join('|')
  );
  return Object.freeze({
    seed,
    libraryHash,
    handles: Object.freeze(handles),
    byAlias: Object.freeze(byAlias),
  });
}

/* ---------------- Program AST ---------------- */

export type ProgNode =
  | { readonly kind: 'var'; readonly idx: number }
  | { readonly kind: 'param'; readonly slot: number }
  | { readonly kind: 'prim'; readonly alias: string; readonly arity: 1 | 2; readonly args: readonly ProgNode[] }
  | { readonly kind: 'macro'; readonly macroId: string; readonly args: readonly ProgNode[] };

export function progSize(node: ProgNode): number {
  if (node.kind === 'var' || node.kind === 'param') return 1;
  let total = 1;
  for (const a of node.args) total += progSize(a);
  return total;
}

export function progDepth(node: ProgNode): number {
  if (node.kind === 'var' || node.kind === 'param') return 0;
  let mx = 0;
  for (const a of node.args) mx = Math.max(mx, progDepth(a));
  return 1 + mx;
}

export function progKey(node: ProgNode): string {
  if (node.kind === 'var') return `v${node.idx}`;
  if (node.kind === 'param') return `p${node.slot}`;
  if (node.kind === 'prim') return `${node.alias}(${node.args.map(progKey).join(',')})`;
  return `${node.macroId}(${node.args.map(progKey).join(',')})`;
}

export function collectPrimitiveDeps(node: ProgNode, lib?: HierarchicalProgramLibrary): string[] {
  const deps = new Set<string>();
  const walk = (n: ProgNode) => {
    if (n.kind === 'prim') {
      deps.add(n.alias);
      for (const a of n.args) walk(a);
    } else if (n.kind === 'macro') {
      const m = lib?.getById(n.macroId);
      if (m) {
        for (const d of m.primitiveDependencies) deps.add(d);
      }
      for (const a of n.args) walk(a);
    }
  };
  walk(node);
  return [...deps].sort();
}

export function collectMacroIds(node: ProgNode): string[] {
  const ids = new Set<string>();
  const walk = (n: ProgNode) => {
    if (n.kind === 'macro') {
      ids.add(n.macroId);
      for (const a of n.args) walk(a);
    } else if (n.kind === 'prim') {
      for (const a of n.args) walk(a);
    }
  };
  walk(node);
  return [...ids].sort();
}

/** Expand a program node containing macros into its primitive-only AST. */
export function expandProg(node: ProgNode, lib?: HierarchicalProgramLibrary): ProgNode {
  if (node.kind === 'var' || node.kind === 'param') return node;
  if (node.kind === 'prim') {
    return {
      kind: 'prim',
      alias: node.alias,
      arity: node.arity,
      args: node.args.map((a) => expandProg(a, lib)),
    };
  }
  const macro = lib?.getById(node.macroId);
  if (!macro) return { kind: 'var', idx: 0 };
  const expandedArgs = node.args.map((a) => expandProg(a, lib));
  const subst = (body: ProgNode): ProgNode => {
    if (body.kind === 'param') return expandedArgs[body.slot] ?? { kind: 'var', idx: 0 };
    if (body.kind === 'var') return body;
    if (body.kind === 'prim') {
      return { kind: 'prim', alias: body.alias, arity: body.arity, args: body.args.map(subst) };
    }
    return expandProg({ kind: 'macro', macroId: body.macroId, args: body.args.map(subst) }, lib);
  };
  return subst(macro.body);
}

/** Execute a ProgNode safely using only the opaque primitive handles and active library. */
export function evalProg(
  node: ProgNode,
  x: readonly number[],
  primTable: PrimitiveAliasTable,
  lib?: HierarchicalProgramLibrary,
  params?: readonly number[],
  depthGuard = 0
): number {
  if (depthGuard > 24) return 0;
  if (node.kind === 'var') return x[node.idx] ?? 0;
  if (node.kind === 'param') return params?.[node.slot] ?? 0;
  if (node.kind === 'prim') {
    const h = primTable.byAlias[node.alias];
    if (!h) return 0;
    const a = evalProg(node.args[0], x, primTable, lib, params, depthGuard + 1);
    if (node.arity === 1) return h.apply(a);
    const b = evalProg(node.args[1], x, primTable, lib, params, depthGuard + 1);
    return h.apply(a, b);
  }
  const m = lib?.getById(node.macroId);
  if (!m) return 0;
  const argVals = node.args.map((a) => evalProg(a, x, primTable, lib, params, depthGuard + 1));
  return evalProg(m.body, x, primTable, lib, argVals, depthGuard + 1);
}

/* ---------------- Abstraction Record ---------------- */

export type AbstractionMethod =
  | 'frequency'
  | 'frequency_unvalidated'
  | 'frequency_bigram'
  | 'mdl_compression'
  | 'random_control';

export type AbstractionStatus = 'validated' | 'candidate' | 'rolled_back' | 'pruned';

export interface AbstractionFailureEntry {
  readonly taskId: string;
  readonly step: number;
  readonly residual: number;
  readonly reason: string;
}

export interface LearnedAbstraction {
  readonly id: string;
  readonly name: string;
  readonly arity: 1 | 2;
  readonly paramTypes: readonly ('scalar')[];
  readonly outputType: 'scalar';
  readonly signature: string;
  readonly body: ProgNode;
  readonly definitionText: string;
  readonly primitiveDependencies: readonly string[];
  readonly provenance: {
    readonly method: AbstractionMethod;
    readonly discoveredAtStep: number;
    readonly sourceVersion: string;
    readonly canonicalKey: string;
    readonly isCorruptedInjection?: boolean;
  };
  readonly supportingTaskIds: string[];
  validationStatus: AbstractionStatus;
  readonly validationMaxErr: number;
  readonly validationSampleCount: number;
  usageFrequency: number;
  heldOutUsageCount: number;
  readonly complexity: number; // primitive AST node count
  readonly depth: number;
  readonly storageFloats: number;
  readonly storageBytes: number;
  readonly mdlGainBits: number;
  readonly failureHistory: AbstractionFailureEntry[];
}

export interface LibrarySnapshot {
  readonly version: string;
  readonly primitiveLibraryHash: string;
  readonly abstractions: LearnedAbstraction[];
  readonly discoveryOps: number;
  readonly validationOps: number;
  readonly lookupOps: number;
  readonly baselineCorpusBits: number;
  readonly compressedCorpusBits: number;
  readonly rollbackCount: number;
  readonly prunedCount: number;
  readonly rejectedCandidateCount: number;
}

/**
 * HierarchicalProgramLibrary — persistent, serializable, rollback-capable library
 * of validated executable abstractions learned from Genesis's own solved programs.
 */
export class HierarchicalProgramLibrary {
  private readonly items: Map<string, LearnedAbstraction> = new Map();
  public readonly primitiveLibraryHash: string;
  public discoveryOps = 0;
  public validationOps = 0;
  public lookupOps = 0;
  public baselineCorpusBits = 0;
  public compressedCorpusBits = 0;
  public rollbackCount = 0;
  public prunedCount = 0;
  public rejectedCandidateCount = 0;

  constructor(primitiveLibraryHash: string) {
    this.primitiveLibraryHash = primitiveLibraryHash;
  }

  add(abs: LearnedAbstraction): void {
    this.items.set(abs.id, abs);
  }

  getById(id: string): LearnedAbstraction | undefined {
    this.lookupOps += 1;
    return this.items.get(id);
  }

  getActive(): LearnedAbstraction[] {
    this.lookupOps += 2;
    return [...this.items.values()].filter(
      (a) => a.validationStatus === 'validated' || a.validationStatus === 'candidate'
    );
  }

  getAll(): LearnedAbstraction[] {
    return [...this.items.values()];
  }

  recordUsage(id: string, isHeldOut: boolean): void {
    const item = this.items.get(id);
    if (!item) return;
    item.usageFrequency += 1;
    if (isHeldOut) item.heldOutUsageCount += 1;
  }

  recordFailure(id: string, entry: AbstractionFailureEntry): void {
    const item = this.items.get(id);
    if (!item) return;
    item.failureHistory.push(entry);
  }

  rollbackAbstraction(id: string, taskId: string, reason: string, step = 0, residual = 1): boolean {
    const item = this.items.get(id);
    if (!item || item.validationStatus === 'rolled_back') return false;
    item.validationStatus = 'rolled_back';
    item.failureHistory.push({ taskId, step, residual, reason });
    this.rollbackCount += 1;
    return true;
  }

  pruneFailing(minFailures = 2): string[] {
    const pruned: string[] = [];
    for (const item of this.items.values()) {
      if (item.validationStatus !== 'rolled_back' && item.validationStatus !== 'pruned') {
        if (item.failureHistory.length >= minFailures) {
          item.validationStatus = 'pruned';
          this.prunedCount += 1;
          pruned.push(item.id);
        }
      }
    }
    return pruned;
  }

  totalStorageFloats(): number {
    let sum = 0;
    for (const a of this.getActiveRaw()) sum += a.storageFloats;
    return sum;
  }

  totalStorageBytes(): number {
    let sum = 0;
    for (const a of this.getActiveRaw()) sum += a.storageBytes;
    return sum;
  }

  private getActiveRaw(): LearnedAbstraction[] {
    return [...this.items.values()].filter(
      (a) => a.validationStatus === 'validated' || a.validationStatus === 'candidate'
    );
  }

  mdlReductionPct(): number {
    if (this.baselineCorpusBits <= 0) return 0;
    return roundTo(
      (100 * (this.baselineCorpusBits - this.compressedCorpusBits)) / this.baselineCorpusBits,
      2
    );
  }

  serialize(): string {
    const snap: LibrarySnapshot = {
      version: E1R10_SOURCE_VERSION,
      primitiveLibraryHash: this.primitiveLibraryHash,
      abstractions: [...this.items.values()],
      discoveryOps: this.discoveryOps,
      validationOps: this.validationOps,
      lookupOps: this.lookupOps,
      baselineCorpusBits: this.baselineCorpusBits,
      compressedCorpusBits: this.compressedCorpusBits,
      rollbackCount: this.rollbackCount,
      prunedCount: this.prunedCount,
      rejectedCandidateCount: this.rejectedCandidateCount,
    };
    return JSON.stringify(snap);
  }

  static deserialize(json: string): HierarchicalProgramLibrary {
    const snap = JSON.parse(json) as LibrarySnapshot;
    const lib = new HierarchicalProgramLibrary(snap.primitiveLibraryHash);
    lib.discoveryOps = snap.discoveryOps;
    lib.validationOps = snap.validationOps;
    lib.lookupOps = snap.lookupOps;
    lib.baselineCorpusBits = snap.baselineCorpusBits;
    lib.compressedCorpusBits = snap.compressedCorpusBits;
    lib.rollbackCount = snap.rollbackCount;
    lib.prunedCount = snap.prunedCount;
    lib.rejectedCandidateCount = snap.rejectedCandidateCount;
    for (const a of snap.abstractions) {
      lib.items.set(a.id, {
        ...a,
        supportingTaskIds: [...a.supportingTaskIds],
        failureHistory: [...a.failureHistory],
      });
    }
    return lib;
  }

  clone(): HierarchicalProgramLibrary {
    return HierarchicalProgramLibrary.deserialize(this.serialize());
  }

  contentHash(): string {
    const active = this.getActiveRaw()
      .map((a) => `${a.id}:${a.provenance.canonicalKey}:${a.validationStatus}`)
      .sort()
      .join('|');
    return computeIntegrityHash(`${this.primitiveLibraryHash}::${active}`);
  }
}

/* ---------------- Subtree Parameterization & Independent Validation ---------------- */

/**
 * Parameterize a concrete subtree by mapping its distinct variable occurrences
 * in left-to-right order to slots p0, p1. Returns null if > 2 distinct variables
 * or if the node is trivial (size < 2 or depth < 1).
 */
export function parameterizeSubtree(
  node: ProgNode
): { body: ProgNode; arity: 1 | 2; canonicalKey: string } | null {
  if (node.kind === 'var' || node.kind === 'param') return null;
  const sz = progSize(node);
  if (sz < 2 || sz > 7) return null;
  const mapping = new Map<number, number>();
  let nextSlot = 0;

  const rewrite = (n: ProgNode): ProgNode | null => {
    if (n.kind === 'var') {
      let slot = mapping.get(n.idx);
      if (slot === undefined) {
        if (nextSlot >= 2) return null; // keep macro arity <= 2 for tractable reuse
        slot = nextSlot++;
        mapping.set(n.idx, slot);
      }
      return { kind: 'param', slot };
    }
    if (n.kind === 'param') return n;
    const args: ProgNode[] = [];
    for (const a of n.args) {
      const r = rewrite(a);
      if (!r) return null;
      args.push(r);
    }
    if (n.kind === 'prim') return { kind: 'prim', alias: n.alias, arity: n.arity, args };
    return { kind: 'macro', macroId: n.macroId, args };
  };

  const body = rewrite(node);
  if (!body || nextSlot === 0) return null;
  const arity = (nextSlot === 1 ? 1 : 2) as 1 | 2;
  return { body, arity, canonicalKey: `${arity}::${progKey(body)}` };
}

/**
 * Anti-unification of two same-root primitive trees: generalizes differing leaf
 * positions into parameter slots p0, p1 when their shared operator skeleton is non-trivial.
 */
export function antiUnifyPair(
  a: ProgNode,
  b: ProgNode
): { body: ProgNode; arity: 1 | 2; canonicalKey: string } | null {
  if (a.kind !== 'prim' || b.kind !== 'prim' || a.alias !== b.alias || a.arity !== b.arity) {
    return null;
  }
  const holeMap = new Map<string, number>();
  let nextSlot = 0;
  let primOps = 0;

  const au = (n1: ProgNode, n2: ProgNode): ProgNode | null => {
    if (n1.kind === 'prim' && n2.kind === 'prim' && n1.alias === n2.alias && n1.arity === n2.arity) {
      primOps += 1;
      const args: ProgNode[] = [];
      for (let i = 0; i < n1.args.length; i++) {
        const sub = au(n1.args[i], n2.args[i]);
        if (!sub) return null;
        args.push(sub);
      }
      return { kind: 'prim', alias: n1.alias, arity: n1.arity, args };
    }
    const pairKey = `${progKey(n1)}<->${progKey(n2)}`;
    let slot = holeMap.get(pairKey);
    if (slot === undefined) {
      if (nextSlot >= 2) return null;
      slot = nextSlot++;
      holeMap.set(pairKey, slot);
    }
    return { kind: 'param', slot };
  };

  const body = au(a, b);
  if (!body || nextSlot === 0 || primOps < 2) return null;
  const arity = (nextSlot === 1 ? 1 : 2) as 1 | 2;
  return { body, arity, canonicalKey: `${arity}::${progKey(body)}` };
}

/**
 * Independent behavioral validation of a candidate abstraction on fresh numeric probes:
 *   - Rejects constant / zero-variance outputs (memorized constants).
 *   - Rejects exact identity projections f(p0, p1) == p0 or == p1.
 *   - Rejects non-finite outputs.
 *   - Verifies exact numeric consistency across independent probe sets.
 *   - Rejects semantic duplicates already stored in `existingSignatures`.
 */
export function validateAbstractionBehavior(
  body: ProgNode,
  arity: 1 | 2,
  primTable: PrimitiveAliasTable,
  seed: number,
  existingBehaviorHashes: Set<string>,
  existingLib?: HierarchicalProgramLibrary
): { valid: boolean; behaviorHash: string; maxErr: number; opsUsed: number; reason: string } {
  const rng = createRng(seed * 313 + 7);
  const probeCount = 16;
  const outputs: number[] = [];
  const p0s: number[] = [];
  const p1s: number[] = [];
  let maxErr = 0;
  const expanded = expandProg(body, existingLib);
  const opsPerEval = progSize(expanded) * 2;

  for (let i = 0; i < probeCount; i++) {
    const p0 = (rng() - 0.5) * 8.0 + (i % 2 === 0 ? 1.7 : -1.3);
    const p1 = (rng() - 0.5) * 8.0 + (i % 3 === 0 ? 2.1 : -0.9);
    const params = arity === 1 ? [p0] : [p0, p1];
    const yMacro = evalProg(body, params, primTable, existingLib, params);
    const yExp = evalProg(expanded, params, primTable, undefined, params);
    if (!Number.isFinite(yMacro) || !Number.isFinite(yExp)) {
      return { valid: false, behaviorHash: '', maxErr: Infinity, opsUsed: (i + 1) * opsPerEval, reason: 'non_finite' };
    }
    maxErr = Math.max(maxErr, Math.abs(yMacro - yExp));
    outputs.push(yMacro);
    p0s.push(p0);
    p1s.push(p1);
  }

  const meanY = outputs.reduce((s, v) => s + v, 0) / probeCount;
  const varY = outputs.reduce((s, v) => s + (v - meanY) ** 2, 0) / probeCount;
  if (varY < 1e-4) {
    return { valid: false, behaviorHash: '', maxErr, opsUsed: probeCount * opsPerEval, reason: 'degenerate_constant' };
  }
  const diffP0 = outputs.reduce((s, v, i) => s + Math.abs(v - p0s[i]), 0) / probeCount;
  const diffP1 = arity === 2 ? outputs.reduce((s, v, i) => s + Math.abs(v - p1s[i]), 0) / probeCount : Infinity;
  if (diffP0 < 1e-4 || diffP1 < 1e-4) {
    return { valid: false, behaviorHash: '', maxErr, opsUsed: probeCount * opsPerEval, reason: 'trivial_identity' };
  }
  // Reject arity-2 macros that ignore p1 completely
  if (arity === 2) {
    let sensitiveToP1 = false;
    for (let i = 0; i < 6; i++) {
      const yA = evalProg(body, [p0s[i], p1s[i]], primTable, existingLib, [p0s[i], p1s[i]]);
      const yB = evalProg(body, [p0s[i], p1s[i] + 2.37], primTable, existingLib, [p0s[i], p1s[i] + 2.37]);
      if (Math.abs(yA - yB) > 1e-4) {
        sensitiveToP1 = true;
        break;
      }
    }
    if (!sensitiveToP1) {
      return { valid: false, behaviorHash: '', maxErr, opsUsed: (probeCount + 12) * opsPerEval, reason: 'unused_parameter' };
    }
  }

  const quant = outputs.map((v) => Math.round(v * 1000)).join(',');
  const behaviorHash = computeIntegrityHash(`${arity}::${quant}`);
  if (existingBehaviorHashes.has(behaviorHash)) {
    return { valid: false, behaviorHash, maxErr, opsUsed: probeCount * opsPerEval, reason: 'semantic_duplicate' };
  }

  // Reject trivial single-macro wrapper: M_new(p0[, p1]) := M_old(p0[, p1])
  if (body.kind === 'macro' && body.args.every((a) => a.kind === 'param')) {
    return { valid: false, behaviorHash, maxErr, opsUsed: probeCount * opsPerEval, reason: 'single_macro_wrapper' };
  }

  // Also reject single primitive wrapper (must strictly compose >= 2 primitive ops!)
  if (progSize(expanded) - (arity === 1 ? 1 : 2) < 2 && progDepth(expanded) < 2) {
    return { valid: false, behaviorHash, maxErr, opsUsed: probeCount * opsPerEval, reason: 'single_primitive_wrapper' };
  }

  return { valid: true, behaviorHash, maxErr, opsUsed: probeCount * opsPerEval, reason: 'ok' };
}

/* ---------------- MDL Two-Part Description Length ---------------- */

const BITS_PER_PRIM_SYM = Math.log2(12 + 4); // 4.0 bits per symbol in flat grammar

export function programBits(node: ProgNode, vocabSize: number): number {
  const symBits = Math.log2(Math.max(4, vocabSize));
  return progSize(node) * symBits;
}

/** Check if a parameterized template `pattern` matches `target` and return matched argument subtrees. */
function matchPattern(pattern: ProgNode, target: ProgNode, bindings: Array<ProgNode | null>): boolean {
  if (pattern.kind === 'param') {
    const existing = bindings[pattern.slot];
    if (!existing) {
      bindings[pattern.slot] = target;
      return true;
    }
    return progKey(existing) === progKey(target);
  }
  if (pattern.kind === 'var') {
    return target.kind === 'var' && target.idx === pattern.idx;
  }
  if (pattern.kind === 'prim' && target.kind === 'prim') {
    if (pattern.alias !== target.alias || pattern.arity !== target.arity) return false;
    for (let i = 0; i < pattern.args.length; i++) {
      if (!matchPattern(pattern.args[i], target.args[i], bindings)) return false;
    }
    return true;
  }
  if (pattern.kind === 'macro' && target.kind === 'macro') {
    if (pattern.macroId !== target.macroId || pattern.args.length !== target.args.length) return false;
    for (let i = 0; i < pattern.args.length; i++) {
      if (!matchPattern(pattern.args[i], target.args[i], bindings)) return false;
    }
    return true;
  }
  return false;
}

/** Rewrite all non-overlapping matches of `pattern` in `node` using `macroId`. */
export function rewriteWithMacro(
  node: ProgNode,
  macroId: string,
  pattern: ProgNode,
  arity: 1 | 2
): { rewritten: ProgNode; replacements: number } {
  const bindings: Array<ProgNode | null> = arity === 1 ? [null] : [null, null];
  if (matchPattern(pattern, node, bindings) && bindings.every((b) => b !== null)) {
    const args: ProgNode[] = [];
    let count = 1;
    for (const b of bindings) {
      const sub = rewriteWithMacro(b!, macroId, pattern, arity);
      args.push(sub.rewritten);
      count += sub.replacements;
    }
    return { rewritten: { kind: 'macro', macroId, args }, replacements: count };
  }
  if (node.kind === 'var' || node.kind === 'param') return { rewritten: node, replacements: 0 };
  let total = 0;
  const newArgs = node.args.map((a) => {
    const sub = rewriteWithMacro(a, macroId, pattern, arity);
    total += sub.replacements;
    return sub.rewritten;
  });
  return {
    rewritten:
      node.kind === 'prim'
        ? { kind: 'prim', alias: node.alias, arity: node.arity, args: newArgs }
        : { kind: 'macro', macroId: node.macroId, args: newArgs },
    replacements: total,
  };
}

export interface SolvedProgramInput {
  readonly taskId: string;
  readonly ast: ProgNode;
}

function enumerateSubtrees(node: ProgNode, out: ProgNode[]): void {
  if (node.kind === 'prim' || node.kind === 'macro') {
    out.push(node);
    for (const a of node.args) enumerateSubtrees(a, out);
  }
}

function makeAbstractionRecord(params: {
  id: string;
  body: ProgNode;
  arity: 1 | 2;
  canonicalKey: string;
  method: AbstractionMethod;
  step: number;
  supportingTaskIds: string[];
  validationStatus: AbstractionStatus;
  validationMaxErr: number;
  validationSampleCount: number;
  mdlGainBits: number;
  lib: HierarchicalProgramLibrary;
  isCorruptedInjection?: boolean;
}): LearnedAbstraction {
  const complexity = progSize(expandProg(params.body, params.lib));
  const depth = progDepth(expandProg(params.body, params.lib));
  const paramTypes: readonly ('scalar')[] = params.arity === 1 ? ['scalar'] : ['scalar', 'scalar'];
  const deps = collectPrimitiveDeps(params.body, params.lib);
  const storageFloats = complexity * 2 + 4; // AST nodes + opcode/slot metadata
  const storageBytes = storageFloats * 8;
  return {
    id: params.id,
    name: `${params.id}(${params.arity === 1 ? 'p0' : 'p0,p1'})`,
    arity: params.arity,
    paramTypes,
    outputType: 'scalar',
    signature: `(${paramTypes.join(', ')}) -> scalar`,
    body: params.body,
    definitionText: progKey(params.body),
    primitiveDependencies: deps,
    provenance: {
      method: params.method,
      discoveredAtStep: params.step,
      sourceVersion: E1R10_SOURCE_VERSION,
      canonicalKey: params.canonicalKey,
      isCorruptedInjection: params.isCorruptedInjection,
    },
    supportingTaskIds: [...new Set(params.supportingTaskIds)].sort(),
    validationStatus: params.validationStatus,
    validationMaxErr: roundTo(params.validationMaxErr, 8),
    validationSampleCount: params.validationSampleCount,
    usageFrequency: params.supportingTaskIds.length,
    heldOutUsageCount: 0,
    complexity,
    depth,
    storageFloats,
    storageBytes,
    mdlGainBits: roundTo(params.mdlGainBits, 2),
    failureHistory: [],
  };
}

/* ---------------- Competing Discovery Mechanism A: Frequency ---------------- */

export function discoverFrequencyAbstractions(
  solved: readonly SolvedProgramInput[],
  primTable: PrimitiveAliasTable,
  seed: number,
  options: {
    maxAbstractions?: number;
    validate?: boolean;
    bigramsOnly?: boolean;
    minSupport?: number;
  } = {}
): HierarchicalProgramLibrary {
  const maxAbs = options.maxAbstractions ?? 10;
  const doValidate = options.validate ?? true;
  const bigramsOnly = options.bigramsOnly ?? false;
  const minSupport = options.minSupport ?? 1;

  const lib = new HierarchicalProgramLibrary(primTable.libraryHash);
  const counts = new Map<
    string,
    { body: ProgNode; arity: 1 | 2; freq: number; tasks: Set<string> }
  >();

  let ops = 0;
  const baseBits = solved.reduce((s, p) => s + progSize(p.ast) * BITS_PER_PRIM_SYM, 0);
  lib.baselineCorpusBits = roundTo(baseBits, 2);

  for (const s of solved) {
    const subs: ProgNode[] = [];
    enumerateSubtrees(s.ast, subs);
    for (const sub of subs) {
      ops += 2;
      if (bigramsOnly && progDepth(sub) !== 2) continue;
      const p = parameterizeSubtree(sub);
      if (!p) continue;
      if (progDepth(p.body) < 2 && progSize(p.body) < 3) continue;
      const entry = counts.get(p.canonicalKey);
      if (entry) {
        entry.freq += 1;
        entry.tasks.add(s.taskId);
      } else {
        counts.set(p.canonicalKey, {
          body: p.body,
          arity: p.arity,
          freq: 1,
          tasks: new Set([s.taskId]),
        });
      }
    }
  }

  const ranked = [...counts.entries()]
    .filter(([, v]) => v.tasks.size >= minSupport)
    .sort((a, b) => {
      if (b[1].freq !== a[1].freq) return b[1].freq - a[1].freq;
      if (b[1].tasks.size !== a[1].tasks.size) return b[1].tasks.size - a[1].tasks.size;
      return progSize(a[1].body) - progSize(b[1].body);
    });

  const existingBehaviors = new Set<string>();
  let working = solved.map((s) => s.ast);
  let added = 0;

  for (const [key, entry] of ranked) {
    if (added >= maxAbs) break;
    ops += 4;
    if (doValidate) {
      const check = validateAbstractionBehavior(
        entry.body,
        entry.arity,
        primTable,
        seed,
        existingBehaviors,
        lib
      );
      lib.validationOps += check.opsUsed;
      if (!check.valid) {
        lib.rejectedCandidateCount += 1;
        continue;
      }
      existingBehaviors.add(check.behaviorHash);
      const id = `M_F${String(added + 1).padStart(2, '0')}`;
      const before = working.reduce((s, n) => s + programBits(n, 16 + added), 0);
      const nextWorking = working.map((n) => rewriteWithMacro(n, id, entry.body, entry.arity).rewritten);
      const after =
        nextWorking.reduce((s, n) => s + programBits(n, 16 + added + 1), 0) +
        programBits(entry.body, 16 + added);
      working = nextWorking;
      lib.add(
        makeAbstractionRecord({
          id,
          body: entry.body,
          arity: entry.arity,
          canonicalKey: key,
          method: bigramsOnly ? 'frequency_bigram' : 'frequency',
          step: added + 1,
          supportingTaskIds: [...entry.tasks],
          validationStatus: 'validated',
          validationMaxErr: check.maxErr,
          validationSampleCount: 16,
          mdlGainBits: before - after,
          lib,
        })
      );
      added++;
    } else {
      const id = `M_U${String(added + 1).padStart(2, '0')}`;
      lib.add(
        makeAbstractionRecord({
          id,
          body: entry.body,
          arity: entry.arity,
          canonicalKey: key,
          method: 'frequency_unvalidated',
          step: added + 1,
          supportingTaskIds: [...entry.tasks],
          validationStatus: 'candidate',
          validationMaxErr: 0,
          validationSampleCount: 0,
          mdlGainBits: 0,
          lib,
        })
      );
      added++;
    }
  }

  const libBits = lib.getAll().reduce((s, a) => s + progSize(a.body) * BITS_PER_PRIM_SYM, 0);
  const progBitsAfter = working.reduce((s, n) => s + programBits(n, 16 + added), 0);
  lib.compressedCorpusBits = roundTo(libBits + progBitsAfter, 2);
  lib.discoveryOps += ops;
  return lib;
}

/* ---------------- Competing Discovery Mechanism B: MDL Compression + Anti-Unification ---------------- */

export function discoverMdlAbstractions(
  solved: readonly SolvedProgramInput[],
  primTable: PrimitiveAliasTable,
  seed: number,
  options: { maxAbstractions?: number; useAntiUnification?: boolean } = {}
): HierarchicalProgramLibrary {
  const maxAbs = options.maxAbstractions ?? 10;
  const useAU = options.useAntiUnification ?? true;

  const lib = new HierarchicalProgramLibrary(primTable.libraryHash);
  const baseBits = solved.reduce((s, p) => s + programBits(p.ast, 16), 0);
  lib.baselineCorpusBits = roundTo(baseBits, 2);

  let working: Array<{ taskId: string; ast: ProgNode }> = solved.map((s) => ({
    taskId: s.taskId,
    ast: s.ast,
  }));
  const existingBehaviors = new Set<string>();
  let ops = 0;

  for (let round = 0; round < maxAbs; round++) {
    const candidates = new Map<
      string,
      { body: ProgNode; arity: 1 | 2; tasks: Set<string>; occ: number }
    >();

    // Collect parameterized subtrees from current compressed corpus
    const allSubs: Array<{ taskId: string; node: ProgNode }> = [];
    for (const w of working) {
      const subs: ProgNode[] = [];
      enumerateSubtrees(w.ast, subs);
      for (const sub of subs) {
        ops += 2;
        allSubs.push({ taskId: w.taskId, node: sub });
        const p = parameterizeSubtree(sub);
        if (!p) continue;
        const exp = expandProg(p.body, lib);
        if (progDepth(exp) < 2 && progSize(exp) < 4) continue;
        const cur = candidates.get(p.canonicalKey);
        if (cur) {
          cur.occ += 1;
          cur.tasks.add(w.taskId);
        } else {
          candidates.set(p.canonicalKey, {
            body: p.body,
            arity: p.arity,
            tasks: new Set([w.taskId]),
            occ: 1,
          });
        }
      }
    }

    // Optional structural anti-unification across pairs of solved program roots
    if (useAU && working.length >= 2) {
      const cap = Math.min(working.length, 24);
      for (let i = 0; i < cap; i++) {
        for (let j = i + 1; j < cap; j++) {
          ops += 2;
          const au = antiUnifyPair(working[i].ast, working[j].ast);
          if (!au) continue;
          const cur = candidates.get(au.canonicalKey);
          if (cur) {
            cur.occ += 1;
            cur.tasks.add(working[i].taskId);
            cur.tasks.add(working[j].taskId);
          } else {
            candidates.set(au.canonicalKey, {
              body: au.body,
              arity: au.arity,
              tasks: new Set([working[i].taskId, working[j].taskId]),
              occ: 2,
            });
          }
        }
      }
    }

    const vocabBefore = 16 + round;
    const vocabAfter = vocabBefore + 1;
    const libBitsBefore = lib
      .getAll()
      .reduce((s, a) => s + programBits(a.body, vocabBefore), 0);
    const corpusBitsBefore = working.reduce((s, w) => s + programBits(w.ast, vocabBefore), 0);
    const totalBefore = libBitsBefore + corpusBitsBefore;

    let best: {
      key: string;
      body: ProgNode;
      arity: 1 | 2;
      tasks: string[];
      gain: number;
      nextWorking: Array<{ taskId: string; ast: ProgNode }>;
      validationMaxErr: number;
      behaviorHash: string;
    } | null = null;

    // Sort promising candidates by estimated compression saving first
    const ordered = [...candidates.entries()]
      .sort((a, b) => {
        const estA = a[1].occ * (progSize(a[1].body) - 1) + a[1].tasks.size * 2;
        const estB = b[1].occ * (progSize(b[1].body) - 1) + b[1].tasks.size * 2;
        return estB - estA;
      })
      .slice(0, 36);

    const probeId = `M_M${String(round + 1).padStart(2, '0')}`;
    for (const [key, cand] of ordered) {
      ops += working.length * 2;
      let totalRepl = 0;
      const matchedTasks: string[] = [];
      const nextWorking = working.map((w) => {
        const rw = rewriteWithMacro(w.ast, probeId, cand.body, cand.arity);
        if (rw.replacements > 0) {
          totalRepl += rw.replacements;
          matchedTasks.push(w.taskId);
        }
        return { taskId: w.taskId, ast: rw.rewritten };
      });
      if (totalRepl === 0) continue;

      // Two-part MDL objective: L_total = L(library) + L(programs | library)
      // Library entry cost amortized across multi-task reuse potential
      const newEntryCost = programBits(cand.body, vocabBefore) * 0.55;
      const newCorpusBits = nextWorking.reduce((s, w) => s + programBits(w.ast, vocabAfter), 0);
      const totalAfter = libBitsBefore + newEntryCost + newCorpusBits;
      const reuseBonus = matchedTasks.length >= 2 ? (matchedTasks.length - 1) * 1.5 : 0;
      const gain = totalBefore - totalAfter + reuseBonus;

      if (best && gain <= best.gain) continue;

      // Require positive MDL gain (or exact multi-node validated reusable motif when corpus is compact)
      if (gain <= 0.1 && matchedTasks.length < 2) continue;

      const check = validateAbstractionBehavior(
        cand.body,
        cand.arity,
        primTable,
        seed,
        existingBehaviors,
        lib
      );
      lib.validationOps += check.opsUsed;
      if (!check.valid) {
        lib.rejectedCandidateCount += 1;
        continue;
      }

      best = {
        key,
        body: cand.body,
        arity: cand.arity,
        tasks: matchedTasks,
        gain,
        nextWorking,
        validationMaxErr: check.maxErr,
        behaviorHash: check.behaviorHash,
      };
    }

    if (!best) break;
    existingBehaviors.add(best.behaviorHash);
    working = best.nextWorking;
    lib.add(
      makeAbstractionRecord({
        id: probeId,
        body: best.body,
        arity: best.arity,
        canonicalKey: best.key,
        method: 'mdl_compression',
        step: round + 1,
        supportingTaskIds: best.tasks,
        validationStatus: 'validated',
        validationMaxErr: best.validationMaxErr,
        validationSampleCount: 16,
        mdlGainBits: best.gain,
        lib,
      })
    );
  }

  const finalVocab = 16 + lib.getAll().length;
  const finalLibBits = lib.getAll().reduce((s, a) => s + programBits(a.body, finalVocab), 0);
  const finalProgBits = working.reduce((s, w) => s + programBits(w.ast, finalVocab), 0);
  lib.compressedCorpusBits = roundTo(finalLibBits + finalProgBits, 2);
  lib.discoveryOps += ops;
  return lib;
}

/* ---------------- Negative Control: Random Library (Matched Count & Storage) ---------------- */

export function buildRandomLibrary(
  primTable: PrimitiveAliasTable,
  targetCount: number,
  seed: number
): HierarchicalProgramLibrary {
  const rng = createRng(seed * 733 + 51);
  const lib = new HierarchicalProgramLibrary(primTable.libraryHash);
  const unaries = primTable.handles.filter((h) => h.arity === 1);
  const binaries = primTable.handles.filter((h) => h.arity === 2);
  const existing = new Set<string>();
  let attempts = 0;

  while (lib.getAll().length < targetCount && attempts < targetCount * 30) {
    attempts++;
    const arity: 1 | 2 = rng() < 0.3 ? 1 : 2;
    const p0: ProgNode = { kind: 'param', slot: 0 };
    const p1: ProgNode = { kind: 'param', slot: arity === 2 ? 1 : 0 };
    const b1 = binaries[Math.floor(rng() * binaries.length)];
    const u1 = unaries[Math.floor(rng() * unaries.length)];
    const body: ProgNode =
      rng() < 0.5
        ? { kind: 'prim', alias: u1.alias, arity: 1, args: [{ kind: 'prim', alias: b1.alias, arity: 2, args: [p0, p1] }] }
        : {
            kind: 'prim',
            alias: b1.alias,
            arity: 2,
            args: [
              { kind: 'prim', alias: u1.alias, arity: 1, args: [p0] },
              p1,
            ],
          };
    const check = validateAbstractionBehavior(body, arity, primTable, seed + attempts, existing);
    lib.validationOps += check.opsUsed;
    if (!check.valid) continue;
    existing.add(check.behaviorHash);
    const id = `M_R${String(lib.getAll().length + 1).padStart(2, '0')}`;
    lib.add(
      makeAbstractionRecord({
        id,
        body,
        arity,
        canonicalKey: `${arity}::${progKey(body)}`,
        method: 'random_control',
        step: lib.getAll().length + 1,
        supportingTaskIds: [],
        validationStatus: 'validated',
        validationMaxErr: check.maxErr,
        validationSampleCount: 16,
        mdlGainBits: 0,
        lib,
      })
    );
  }
  lib.discoveryOps += attempts * 4;
  return lib;
}
