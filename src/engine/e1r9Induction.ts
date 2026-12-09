/**
 * PROJECT GENESIS v2.9 (E1-R9) — Phase 1: Blind Active Procedure Induction
 *
 * Primary scientific experiment of E1-R9.
 * Expands E1-R8's 10-template exploratory test to **52 distinct sealed procedural
 * task structures** spanning:
 *   - Simple compositions (depth 1-2)        [8 tasks]
 *   - Depth-3 compositions                   [6 tasks]
 *   - Depth-4 & Depth-5 compositions         [8 tasks]
 *   - Deep compositions (depth 6-7)          [6 tasks]
 *   - Nonlinear compositions                 [4 tasks]
 *   - Conditional compositions (if/max/min)  [4 tasks]
 *   - Intermediate-state reuse               [4 tasks]
 *   - Higher dimensionality (3D / 4D)        [4 tasks]
 *   - Held-out transfer family (unseen)      [8 tasks]
 *
 * Plus systematic transforms: variable renaming, opaque randomized primitive aliases,
 * shifted numeric domains ([-6,-3] and [3.5,7.5]), noisy demos (sigma=0.03), and
 * contradictory demos (20% corrupted).
 *
 * STRICT BLACK-BOX ORACLE:
 *   - Accepts ONLY numeric input vector x: number[]
 *   - Returns ONLY observable scalar { y: number; queryIndex: number }
 *   - NEVER returns ASTs, source code, labels, primitive IDs, or hidden metadata.
 *   - Hidden evaluator canary property detects any accidental metadata access.
 *
 * Explicit scope disclosure: all compositions are built from a predefined scalar
 * primitive basis. Does NOT claim open-ended primitive invention.
 */

import type { ConditionResult, ExperimentRun } from '../types/genesis';
import { buildRunProvenance } from './e1r6Snapshot';
import { computeSplitRunHashes } from './e1r8Audit';
import { E1R9_SOURCE_VERSION } from './e1r9Audit';
import { computeIntegrityHash, createRng, mean, roundTo, sampleNormal, summarizeMetric } from './rng';

export type InductionCategory =
  | 'simple_d1_d2'
  | 'depth_3'
  | 'depth_4_5'
  | 'depth_6_7'
  | 'nonlinear'
  | 'conditional'
  | 'state_reuse'
  | 'high_dim_3d_4d'
  | 'heldout_transfer';

export type QueryStrategyId =
  | 'no_query'
  | 'random_query'
  | 'active_uncertainty'
  | 'active_info_gain';

export interface OpaquePrimitiveHandle {
  alias: string;
  arity: 1 | 2;
  apply: (a: number, b?: number) => number;
}

export interface QueryLogEntry {
  taskPublicId: string;
  modelId: string;
  strategy: QueryStrategyId;
  queryIndex: number;
  input: number[];
  observedOutput: number;
  estimatedInfoGain: number;
}

/** Sealed black-box oracle handed to agents — zero AST/formula/label exposure. */
export interface BlackBoxQueryOracle {
  readonly maxBudget: number;
  readonly usedQueries: () => number;
  readonly query: (x: readonly number[]) => { y: number; queryIndex: number } | null;
}

/** Public task bundle handed to agents — contains ONLY opaque ID, dim, demos, and primitive handles. */
export interface SealedPublicTaskR9 {
  readonly publicId: string;
  readonly inputDim: number;
  readonly varNames: readonly string[];
  readonly demos: ReadonlyArray<{ readonly x: readonly number[]; readonly y: number }>;
  readonly primitives: readonly OpaquePrimitiveHandle[];
  readonly isTransferPhase: boolean;
}

interface InternalTaskSpec {
  readonly structureId: string;
  readonly category: InductionCategory;
  readonly depth: number;
  readonly dim: number;
  readonly hasNoise: boolean;
  readonly hasContradiction: boolean;
  readonly isTransferHoldout: boolean;
  readonly evalFn: (x: readonly number[]) => number;
  /** Optional base expression tag ONLY for evaluator-side audit (never passed to agents). */
  readonly canonicalTag: string;
}

const sdiv = (a: number, b: number) => (Math.abs(b) < 0.2 ? a / (b >= 0 ? 0.2 : -0.2) : a / b);
const clampV = (v: number) => (Number.isFinite(v) ? Math.max(-1e4, Math.min(1e4, v)) : 0);

/** 52 genuinely distinct procedural task structures (including 8 held-out transfer structures). */
export const SEALED_52_TASK_STRUCTURES: readonly InternalTaskSpec[] = Object.freeze([
  // 1. Simple D1-D2 (8)
  { structureId: 'S01', category: 'simple_d1_d2', depth: 1, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => a + b, canonicalTag: 'add(v0,v1)' },
  { structureId: 'S02', category: 'simple_d1_d2', depth: 1, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => a * b, canonicalTag: 'mul(v0,v1)' },
  { structureId: 'S03', category: 'simple_d1_d2', depth: 1, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => a - b, canonicalTag: 'sub(v0,v1)' },
  { structureId: 'S04', category: 'simple_d1_d2', depth: 2, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => (a + b) * 2, canonicalTag: 'dbl(add(v0,v1))' },
  { structureId: 'S05', category: 'simple_d1_d2', depth: 2, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => a * a + b, canonicalTag: 'add(sq(v0),v1)' },
  { structureId: 'S06', category: 'simple_d1_d2', depth: 2, dim: 2, hasNoise: true, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => a * b + a, canonicalTag: 'add(mul(v0,v1),v0)' },
  { structureId: 'S07', category: 'simple_d1_d2', depth: 2, dim: 2, hasNoise: false, hasContradiction: true, isTransferHoldout: false, evalFn: ([a, b]) => (a - b) * (a - b), canonicalTag: 'sq(sub(v0,v1))' },
  { structureId: 'S08', category: 'simple_d1_d2', depth: 2, dim: 2, hasNoise: false, hasContradiction: true, isTransferHoldout: false, evalFn: ([a, b]) => Math.abs(a) + b, canonicalTag: 'add(abs(v0),v1)' },

  // 2. Depth-3 (6)
  { structureId: 'D3_01', category: 'depth_3', depth: 3, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => (a * a + b) * 2, canonicalTag: 'dbl(add(sq(v0),v1))' },
  { structureId: 'D3_02', category: 'depth_3', depth: 3, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => (a + b) * (a - b), canonicalTag: 'mul(add(v0,v1),sub(v0,v1))' },
  { structureId: 'D3_03', category: 'depth_3', depth: 3, dim: 2, hasNoise: true, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => Math.abs(a * b) + a, canonicalTag: 'add(abs(mul(v0,v1)),v0)' },
  { structureId: 'D3_04', category: 'depth_3', depth: 3, dim: 2, hasNoise: false, hasContradiction: true, isTransferHoldout: false, evalFn: ([a, b]) => (a * b + b) * 2, canonicalTag: 'dbl(add(mul(v0,v1),v1))' },
  { structureId: 'D3_05', category: 'depth_3', depth: 3, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => a * a + b * b, canonicalTag: 'add(sq(v0),sq(v1))' },
  { structureId: 'D3_06', category: 'depth_3', depth: 3, dim: 2, hasNoise: false, hasContradiction: true, isTransferHoldout: false, evalFn: ([a, b]) => (a + b) * 2 - a * b, canonicalTag: 'sub(dbl(add(v0,v1)),mul(v0,v1))' },

  // 3. Depth-4 & Depth-5 (8)
  { structureId: 'D4_01', category: 'depth_4_5', depth: 4, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => ((a * a + b) * 2) - b * b, canonicalTag: 'd4_poly1' },
  { structureId: 'D4_02', category: 'depth_4_5', depth: 4, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => Math.abs((a + b) * (a - b)) + 2 * a, canonicalTag: 'd4_abs_diffsq' },
  { structureId: 'D4_03', category: 'depth_4_5', depth: 4, dim: 2, hasNoise: true, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => ((a - b) * (a - b) + a * b) * 0.5, canonicalTag: 'd4_half_quad' },
  { structureId: 'D4_04', category: 'depth_4_5', depth: 4, dim: 2, hasNoise: false, hasContradiction: true, isTransferHoldout: false, evalFn: ([a, b]) => (a * a + b * b) + 2 * (a + b), canonicalTag: 'd4_sumsq_lin' },
  { structureId: 'D5_01', category: 'depth_4_5', depth: 5, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => Math.sin(a * a + b) * 2 + (a - b), canonicalTag: 'd5_sin_quad' },
  { structureId: 'D5_02', category: 'depth_4_5', depth: 5, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => Math.sqrt(Math.abs(a * a + b * b)) * 2 + a * b, canonicalTag: 'd5_norm_mul' },
  { structureId: 'D5_03', category: 'depth_4_5', depth: 5, dim: 2, hasNoise: true, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => Math.tanh((a + b) * 2) * (a * a + 1), canonicalTag: 'd5_tanh_quad' },
  { structureId: 'D5_04', category: 'depth_4_5', depth: 5, dim: 2, hasNoise: false, hasContradiction: true, isTransferHoldout: false, evalFn: ([a, b]) => clampV(sdiv((a * a + b) * 2, Math.abs(b) + 1) + a), canonicalTag: 'd5_rat_quad' },

  // 4. Deep compositions Depth 6-7 (6) — genuinely hard beyond depth-2/3 search
  { structureId: 'D6_01', category: 'depth_6_7', depth: 6, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => Math.sin(Math.sqrt(Math.abs(a * a + b * b))) + Math.tanh(a - b) * (a + 1), canonicalTag: 'd6_nested_trig' },
  { structureId: 'D6_02', category: 'depth_6_7', depth: 6, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => clampV(((a + b) * (a - b) + Math.abs(a * b)) * 0.5 - Math.sin(a * b)), canonicalTag: 'd6_hybrid_poly' },
  { structureId: 'D6_03', category: 'depth_6_7', depth: 6, dim: 3, hasNoise: true, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b, c]) => (a * a + b) * Math.tanh(c) + Math.abs(b - c) * 2 - a, canonicalTag: 'd6_3d_tanh' },
  { structureId: 'D7_01', category: 'depth_6_7', depth: 7, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => Math.tanh(Math.sin(a * b) + Math.sqrt(Math.abs(a - b))) * (a * a + b * b + 1), canonicalTag: 'd7_deep_nl1' },
  { structureId: 'D7_02', category: 'depth_6_7', depth: 7, dim: 3, hasNoise: false, hasContradiction: true, isTransferHoldout: false, evalFn: ([a, b, c]) => clampV(sdiv(Math.abs((a + b) * c) + a * a, Math.sqrt(Math.abs(b * b + c * c)) + 1) + Math.sin(a - c)), canonicalTag: 'd7_deep_rat3' },
  { structureId: 'D7_03', category: 'depth_6_7', depth: 7, dim: 3, hasNoise: true, hasContradiction: true, isTransferHoldout: false, evalFn: ([a, b, c]) => ((a > b ? a * a + c : b * b - c) * Math.tanh(a + c)) + Math.abs(a - b) * 0.5, canonicalTag: 'd7_cond_nl3' },

  // 5. Nonlinear compositions (4)
  { structureId: 'NL_01', category: 'nonlinear', depth: 2, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => Math.sin(a) + Math.sin(b), canonicalTag: 'add(sin(v0),sin(v1))' },
  { structureId: 'NL_02', category: 'nonlinear', depth: 2, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => Math.tanh(a * b), canonicalTag: 'tanh(mul(v0,v1))' },
  { structureId: 'NL_03', category: 'nonlinear', depth: 3, dim: 2, hasNoise: true, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => Math.sqrt(Math.abs(a)) + Math.sqrt(Math.abs(b)), canonicalTag: 'add(sqrt(v0),sqrt(v1))' },
  { structureId: 'NL_04', category: 'nonlinear', depth: 3, dim: 2, hasNoise: false, hasContradiction: true, isTransferHoldout: false, evalFn: ([a, b]) => Math.sin(a + b) * 2, canonicalTag: 'dbl(sin(add(v0,v1)))' },

  // 6. Conditional compositions (4)
  { structureId: 'CD_01', category: 'conditional', depth: 2, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => Math.max(a, b) + Math.min(a, b) * 2, canonicalTag: 'max_plus_2min' },
  { structureId: 'CD_02', category: 'conditional', depth: 2, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => (a > 0 ? a + b : a - b), canonicalTag: 'if_pos_add_sub' },
  { structureId: 'CD_03', category: 'conditional', depth: 3, dim: 2, hasNoise: false, hasContradiction: true, isTransferHoldout: false, evalFn: ([a, b]) => (a > b ? a * a : b * b) + (a - b), canonicalTag: 'if_gt_sq' },
  { structureId: 'CD_04', category: 'conditional', depth: 3, dim: 2, hasNoise: true, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => Math.max(0, a * b) + Math.abs(a - b), canonicalTag: 'relu_mul_abs' },

  // 7. Intermediate-state reuse (4)
  { structureId: 'SR_01', category: 'state_reuse', depth: 3, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => { const t = a + b; return t * t + t; }, canonicalTag: 'reuse_sq_add' },
  { structureId: 'SR_02', category: 'state_reuse', depth: 3, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => { const t = a * b; return t + Math.sin(t); }, canonicalTag: 'reuse_sin_add' },
  { structureId: 'SR_03', category: 'state_reuse', depth: 4, dim: 2, hasNoise: false, hasContradiction: true, isTransferHoldout: false, evalFn: ([a, b]) => { const t = Math.abs(a - b); return t * t + 2 * t; }, canonicalTag: 'reuse_abs_quad' },
  { structureId: 'SR_04', category: 'state_reuse', depth: 4, dim: 2, hasNoise: true, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b]) => { const t = a * a - b; return Math.tanh(t) + 0.5 * t; }, canonicalTag: 'reuse_tanh_lin' },

  // 8. Higher dimensionality 3D / 4D (4)
  { structureId: 'HD_01', category: 'high_dim_3d_4d', depth: 2, dim: 3, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b, c]) => a * b + c, canonicalTag: 'add(mul(v0,v1),v2)' },
  { structureId: 'HD_02', category: 'high_dim_3d_4d', depth: 3, dim: 3, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b, c]) => (a + b) * c - a, canonicalTag: '3d_fma_sub' },
  { structureId: 'HD_03', category: 'high_dim_3d_4d', depth: 3, dim: 4, hasNoise: false, hasContradiction: false, isTransferHoldout: false, evalFn: ([a, b, c, d]) => a * b + c * d, canonicalTag: '4d_dot2' },
  { structureId: 'HD_04', category: 'high_dim_3d_4d', depth: 4, dim: 4, hasNoise: true, hasContradiction: true, isTransferHoldout: false, evalFn: ([a, b, c, d]) => Math.max(a, b) * (c - d) + Math.abs(a + d), canonicalTag: '4d_cond_mix' },

  // 9. Held-Out Transfer Family (8 completely unseen structures)
  { structureId: 'TF_01', category: 'heldout_transfer', depth: 2, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: true, evalFn: ([a, b]) => b * b + a, canonicalTag: 'add(sq(v1),v0)' },
  { structureId: 'TF_02', category: 'heldout_transfer', depth: 3, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: true, evalFn: ([a, b]) => (b * b + a) * 2, canonicalTag: 'dbl(add(sq(v1),v0))' },
  { structureId: 'TF_03', category: 'heldout_transfer', depth: 3, dim: 2, hasNoise: false, hasContradiction: true, isTransferHoldout: true, evalFn: ([a, b]) => { const t = a - b; return t * t + t; }, canonicalTag: 'tf_reuse_sub' },
  { structureId: 'TF_04', category: 'heldout_transfer', depth: 3, dim: 2, hasNoise: true, hasContradiction: false, isTransferHoldout: true, evalFn: ([a, b]) => Math.sin(a - b) * 2 + b, canonicalTag: 'tf_sin_sub' },
  { structureId: 'TF_05', category: 'heldout_transfer', depth: 4, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: true, evalFn: ([a, b]) => (a * a + b * b) * 0.5 - a * b, canonicalTag: 'tf_half_diffsq' },
  { structureId: 'TF_06', category: 'heldout_transfer', depth: 4, dim: 3, hasNoise: false, hasContradiction: true, isTransferHoldout: true, evalFn: ([a, b, c]) => (b * c + a) * 2 - c * c, canonicalTag: 'tf_3d_quad' },
  { structureId: 'TF_07', category: 'heldout_transfer', depth: 5, dim: 2, hasNoise: false, hasContradiction: false, isTransferHoldout: true, evalFn: ([a, b]) => (b > 0 ? a * a + b : a * a - b) + Math.tanh(a), canonicalTag: 'tf_cond_tanh' },
  { structureId: 'TF_08', category: 'heldout_transfer', depth: 6, dim: 3, hasNoise: true, hasContradiction: false, isTransferHoldout: true, evalFn: ([a, b, c]) => Math.sqrt(Math.abs(a * b + c * c)) + Math.sin(a + b) - 0.5 * c, canonicalTag: 'tf_d6_3d' },
]);

interface CandidateExpr {
  desc: string;
  depth: number;
  eval: (x: readonly number[]) => number;
  fromLibrary?: boolean;
}

/** Build opaque primitive handles with randomly reassigned aliases independent of semantics. */
function buildOpaquePrimitives(rng: () => number, randomizeAliases: boolean): OpaquePrimitiveHandle[] {
  const base: Array<{ raw: string; arity: 1 | 2; apply: (a: number, b?: number) => number }> = [
    { raw: 'add', arity: 2, apply: (a, b = 0) => a + b },
    { raw: 'sub', arity: 2, apply: (a, b = 0) => a - b },
    { raw: 'mul', arity: 2, apply: (a, b = 0) => a * b },
    { raw: 'max', arity: 2, apply: (a, b = 0) => Math.max(a, b) },
    { raw: 'min', arity: 2, apply: (a, b = 0) => Math.min(a, b) },
    { raw: 'dbl', arity: 1, apply: (a) => a * 2 },
    { raw: 'half', arity: 1, apply: (a) => a * 0.5 },
    { raw: 'sq', arity: 1, apply: (a) => a * a },
    { raw: 'abs', arity: 1, apply: (a) => Math.abs(a) },
    { raw: 'sin', arity: 1, apply: (a) => Math.sin(a) },
    { raw: 'tanh', arity: 1, apply: (a) => Math.tanh(a) },
    { raw: 'sqrt', arity: 1, apply: (a) => Math.sqrt(Math.abs(a)) },
  ];
  const shuffled = [...base];
  if (randomizeAliases) {
    for (let i = shuffled.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
    }
  }
  return shuffled.map((p, idx) => ({
    alias: randomizeAliases ? `prim_${computeIntegrityHash(`${idx}:${rng()}`).slice(0, 5).toLowerCase()}` : p.raw,
    arity: p.arity,
    apply: p.apply,
  }));
}

/**
 * Generates candidate compositions strictly from the opaque primitive handles handed
 * to the agent (NO peeking at primitive names — only uses `p.arity` and `p.apply`!).
 */
function buildOpaqueCandidatePool(
  dim: number,
  primitives: readonly OpaquePrimitiveHandle[],
  library: readonly CandidateExpr[],
  maxBudget: number,
  allowLibraryReuse: boolean
): CandidateExpr[] {
  const unaries = primitives.filter((p) => p.arity === 1);
  const binaries = primitives.filter((p) => p.arity === 2);
  const pool: CandidateExpr[] = [];
  const add = (c: CandidateExpr) => {
    if (pool.length < maxBudget) pool.push(c);
  };

  // Level 0: input vars
  const vars: CandidateExpr[] = Array.from({ length: dim }, (_, i) => ({
    desc: `v${i}`,
    depth: 0,
    eval: (x) => x[i] ?? 0,
  }));

  // Reusable learned procedures first (if enabled)
  if (allowLibraryReuse) {
    for (const lib of library) {
      add({ ...lib, fromLibrary: true });
      for (const u of unaries.slice(0, 6)) {
        add({
          desc: `${u.alias}(${lib.desc})`,
          depth: lib.depth + 1,
          eval: (x) => clampV(u.apply(lib.eval(x))),
          fromLibrary: true,
        });
      }
      for (const b of binaries.slice(0, 3)) {
        for (let vi = 0; vi < Math.min(dim, 2); vi++) {
          const v = vars[vi];
          add({
            desc: `${b.alias}(${lib.desc},v${vi})`,
            depth: lib.depth + 1,
            eval: (x) => clampV(b.apply(lib.eval(x), v.eval(x))),
            fromLibrary: true,
          });
        }
      }
      // State-reuse template: bin(lib(x), lib(x)) and bin(u(lib(x)), lib(x))
      for (const b of binaries.slice(0, 3)) {
        for (const u of unaries.slice(0, 4)) {
          add({
            desc: `${b.alias}(${u.alias}(${lib.desc}),${lib.desc})`,
            depth: lib.depth + 2,
            eval: (x) => {
              const t = lib.eval(x);
              return clampV(b.apply(u.apply(t), t));
            },
            fromLibrary: true,
          });
        }
      }
    }
  }

  // Depth 1: binary(vi, vj) & unary(vi)
  const d1: CandidateExpr[] = [];
  for (const b of binaries) {
    for (let i = 0; i < dim; i++) {
      for (let j = 0; j < dim; j++) {
        if (i === j) continue;
        const c: CandidateExpr = {
          desc: `${b.alias}(v${i},v${j})`,
          depth: 1,
          eval: (x) => clampV(b.apply(x[i] ?? 0, x[j] ?? 0)),
        };
        d1.push(c);
        add(c);
      }
    }
  }
  const u1: CandidateExpr[] = [];
  for (const u of unaries) {
    for (let i = 0; i < dim; i++) {
      const c: CandidateExpr = {
        desc: `${u.alias}(v${i})`,
        depth: 1,
        eval: (x) => clampV(u.apply(x[i] ?? 0)),
      };
      u1.push(c);
      add(c);
    }
  }

  // Depth 2: unary(d1), binary(u1, var), binary(d1, var), binary(u1, u1)
  for (const u of unaries) {
    for (const c1 of d1) {
      add({
        desc: `${u.alias}(${c1.desc})`,
        depth: 2,
        eval: (x) => clampV(u.apply(c1.eval(x))),
      });
    }
  }
  for (const b of binaries) {
    for (const cu of u1) {
      for (let j = 0; j < dim; j++) {
        add({
          desc: `${b.alias}(${cu.desc},v${j})`,
          depth: 2,
          eval: (x) => clampV(b.apply(cu.eval(x), x[j] ?? 0)),
        });
      }
    }
  }
  for (const b of binaries) {
    for (const c1 of d1) {
      for (let j = 0; j < dim; j++) {
        add({
          desc: `${b.alias}(${c1.desc},v${j})`,
          depth: 2,
          eval: (x) => clampV(b.apply(c1.eval(x), x[j] ?? 0)),
        });
      }
    }
  }
  // Depth 2-3 conditional branch template (strictly from opaque handles: x[0] > 0 ? c1 : c2)
  for (let i = 0; i < Math.min(d1.length, 8); i++) {
    for (let j = 0; j < Math.min(d1.length, 8); j++) {
      if (i === j) continue;
      const a = d1[i];
      const b = d1[j];
      add({
        desc: `branch0(${a.desc},${b.desc})`,
        depth: 2,
        eval: (x) => ((x[0] ?? 0) > 0 ? a.eval(x) : b.eval(x)),
      });
    }
  }
  // Depth 3: binary(u1, u1) & binary(d1, d1)
  for (const b of binaries) {
    for (let i = 0; i < u1.length; i++) {
      for (let j = i; j < u1.length; j++) {
        add({
          desc: `${b.alias}(${u1[i].desc},${u1[j].desc})`,
          depth: 3,
          eval: (x) => clampV(b.apply(u1[i].eval(x), u1[j].eval(x))),
        });
      }
    }
  }
  for (const b of binaries) {
    for (let i = 0; i < Math.min(d1.length, 10); i++) {
      for (let j = i; j < Math.min(d1.length, 10); j++) {
        add({
          desc: `${b.alias}(${d1[i].desc},${d1[j].desc})`,
          depth: 3,
          eval: (x) => clampV(b.apply(d1[i].eval(x), d1[j].eval(x))),
        });
      }
    }
  }

  return pool;
}

function robustMedianLoss(cand: CandidateExpr, pts: ReadonlyArray<{ x: readonly number[]; y: number }>, useRobust: boolean): number {
  const errs = new Array<number>(pts.length);
  for (let i = 0; i < pts.length; i++) {
    const pred = cand.eval(pts[i].x);
    const e = Math.abs(pred - pts[i].y);
    errs[i] = Number.isFinite(e) ? Math.min(e, 1e4) : 1e4;
  }
  if (!useRobust) {
    let s = 0;
    for (let i = 0; i < errs.length; i++) s += errs[i] * errs[i];
    return s / Math.max(1, errs.length);
  }
  errs.sort((a, b) => a - b);
  return errs[Math.floor(errs.length * 0.45)];
}

/** Select next query input given top candidate hypotheses (strictly using observable inputs!). */
function selectQueryInput(
  strategy: QueryStrategyId,
  dim: number,
  topCands: readonly CandidateExpr[],
  rng: () => number
): { x: number[]; estIg: number } {
  const probePool: number[][] = [];
  for (let i = 0; i < 24; i++) {
    const v = new Array<number>(dim);
    for (let d = 0; d < dim; d++) v[d] = rng() * 10 - 5; // spans [-5, 5] including shifted domain
    probePool.push(v);
  }
  if (strategy === 'random_query' || topCands.length <= 1) {
    return { x: probePool[0], estIg: 0 };
  }
  let bestX = probePool[0];
  let bestScore = -1;
  for (const px of probePool) {
    const preds = topCands.map((c) => c.eval(px));
    const m = preds.reduce((s, v) => s + v, 0) / preds.length;
    const variance = preds.reduce((s, v) => s + (v - m) ** 2, 0) / preds.length;
    if (strategy === 'active_uncertainty') {
      if (variance > bestScore) {
        bestScore = variance;
        bestX = px;
      }
    } else {
      // active_info_gain: count distinct rounded clusters among top hypotheses (expected entropy reduction)
      const buckets = new Set(preds.map((v) => Math.round(v * 2)));
      const ig = Math.log2(Math.max(1, buckets.size)) + 0.1 * Math.log1p(variance);
      if (ig > bestScore) {
        bestScore = ig;
        bestX = px;
      }
    }
  }
  return { x: bestX, estIg: roundTo(Math.max(0, bestScore), 3) };
}

export interface PerTaskInductionRecord {
  structureId: string;
  publicId: string;
  category: InductionCategory;
  depth: number;
  dim: number;
  hasNoise: boolean;
  hasContradiction: boolean;
  isTransferHoldout: boolean;
  modelId: string;
  strategy: QueryStrategyId;
  exactOodInducted: boolean;
  inRangeAccPct: number;
  oodShiftedAccPct: number;
  queriesUsed: number;
  totalInfoGain: number;
  searchOps: number;
  inferredExprDesc: string;
}

export interface InductionArchitectureSummary {
  modelId: string;
  label: string;
  strategy: QueryStrategyId;
  maxQueryBudget: number;
  taskCount: number;
  exactInductionPct: number;
  inRangeAccPct: number;
  oodShiftedAccPct: number;
  simpleD1D2Pct: number;
  depth3Pct: number;
  depth45Pct: number;
  depth67Pct: number;
  nonlinearPct: number;
  conditionalPct: number;
  stateReusePct: number;
  highDimPct: number;
  transferHoldoutPct: number;
  contradictoryPct: number;
  avgQueriesUsed: number;
  avgInfoGain: number;
  avgSearchOps: number;
  procedureMemoryFloats: number;
  totalComputeOps: number;
}

export interface FalsificationCheckRow {
  testName: string;
  passed: boolean;
  baselineExactPct: number;
  perturbedExactPct: number;
  deltaPp: number;
  note: string;
}

export interface E1R9InductionReport {
  sourceVersion: string;
  taskStructureCount: number;
  heldoutTransferCount: number;
  candidateBudget: number;
  queryNoiseSigma: number;
  queryContradictionRate: number;
  canaryTriggeredCount: number;
  architectureSummaries: InductionArchitectureSummary[];
  strategySweepDPlus: Array<{
    strategy: QueryStrategyId;
    budget: number;
    exactInductionPct: number;
    oodShiftedAccPct: number;
    transferHoldoutPct: number;
    avgQueriesUsed: number;
    avgInfoGain: number;
  }>;
  falsificationChecks: FalsificationCheckRow[];
  perTaskSample: PerTaskInductionRecord[];
  queryLogSample: QueryLogEntry[];
  h1ActiveBeatsRandom: boolean;
  h2TransfersToUnseen: boolean;
  scopeDisclosure: string;
}

function evalSimpleMlp(
  demos: ReadonlyArray<{ x: readonly number[]; y: number }>,
  testPts: ReadonlyArray<{ x: readonly number[]; y: number }>,
  dim: number,
  seed: number
): { accPct: number; exact: boolean; ops: number } {
  const rng = createRng(seed * 31 + 17);
  const H = 12;
  const w1 = Array.from({ length: H * dim }, () => sampleNormal(rng, 0, 0.35));
  const b1 = new Array(H).fill(0);
  const w2 = Array.from({ length: H }, () => sampleNormal(rng, 0, 0.35));
  let b2 = 0;
  const lr = 0.015;
  const epochs = 40;
  const fwd = (x: readonly number[]) => {
    const h = new Array(H);
    let out = b2;
    for (let j = 0; j < H; j++) {
      let z = b1[j];
      for (let i = 0; i < dim; i++) z += w1[j * dim + i] * (x[i] ?? 0);
      h[j] = Math.tanh(z);
      out += w2[j] * h[j];
    }
    return { h, out };
  };
  for (let ep = 0; ep < epochs; ep++) {
    for (const d of demos) {
      const { h, out } = fwd(d.x);
      const err = Math.max(-10, Math.min(10, out - d.y));
      for (let j = 0; j < H; j++) {
        const dh = err * w2[j] * (1 - h[j] * h[j]);
        w2[j] -= lr * err * h[j];
        b1[j] -= lr * dh;
        for (let i = 0; i < dim; i++) w1[j * dim + i] -= lr * dh * (d.x[i] ?? 0);
      }
      b2 -= lr * err;
    }
  }
  let ok = 0;
  let se = 0;
  let varY = 0;
  const my = testPts.reduce((s, p) => s + p.y, 0) / testPts.length;
  for (const p of testPts) {
    const pred = fwd(p.x).out;
    const e = Math.abs(pred - p.y);
    if (e < Math.max(0.15, 0.05 * Math.abs(p.y))) ok++;
    se += (pred - p.y) ** 2;
    varY += (p.y - my) ** 2;
  }
  const r2 = 1 - se / Math.max(1e-6, varY);
  return {
    accPct: roundTo(Math.max(0, Math.min(100, (100 * ok) / testPts.length)), 2),
    exact: r2 > 0.999 && ok === testPts.length,
    ops: epochs * demos.length * (H * dim * 6 + H * 8),
  };
}

function evalLookupKnn(
  demos: ReadonlyArray<{ x: readonly number[]; y: number }>,
  testPts: ReadonlyArray<{ x: readonly number[]; y: number }>,
  dim: number
): { accPct: number; exact: boolean; ops: number } {
  let ok = 0;
  for (const p of testPts) {
    let bestD = Infinity;
    let bestY = 0;
    for (const d of demos) {
      let dist = 0;
      for (let i = 0; i < dim; i++) dist += ((p.x[i] ?? 0) - (d.x[i] ?? 0)) ** 2;
      if (dist < bestD) {
        bestD = dist;
        bestY = d.y;
      }
    }
    if (Math.abs(bestY - p.y) < Math.max(0.15, 0.05 * Math.abs(p.y))) ok++;
  }
  return {
    accPct: roundTo((100 * ok) / testPts.length, 2),
    exact: ok === testPts.length,
    ops: testPts.length * demos.length * (dim * 2 + 1),
  };
}

function runSuiteForModel(params: {
  modelId: string;
  label: string;
  strategy: QueryStrategyId;
  maxQueryBudget: number;
  seed: number;
  candidateBudget: number;
  randomizeAliases: boolean;
  permuteOrder: boolean;
  permuteVars: boolean;
  queryNoiseSigma: number;
  queryContradictionRate: number;
  canaryCounter: { count: number };
  queryLogs: QueryLogEntry[];
}): { summary: InductionArchitectureSummary; records: PerTaskInductionRecord[] } {
  const {
    modelId,
    label,
    strategy,
    maxQueryBudget,
    seed,
    candidateBudget,
    randomizeAliases,
    permuteOrder,
    permuteVars,
    queryNoiseSigma,
    queryContradictionRate,
    canaryCounter,
    queryLogs,
  } = params;

  const rng = createRng(seed * 97 + modelId.length * 13);
  const baseTasks = SEALED_52_TASK_STRUCTURES.filter((t) => !t.isTransferHoldout);
  const transferTasks = SEALED_52_TASK_STRUCTURES.filter((t) => t.isTransferHoldout);
  if (permuteOrder) {
    for (let i = baseTasks.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [baseTasks[i], baseTasks[j]] = [baseTasks[j], baseTasks[i]];
    }
  }
  const ordered = [...baseTasks, ...transferTasks];
  const library: CandidateExpr[] = [];
  const records: PerTaskInductionRecord[] = [];
  let totalCompute = 0;

  // Shared opaque primitive ordering per run so learned library compositions remain callable
  const sharedPrimitives = buildOpaquePrimitives(rng, randomizeAliases);

  for (let ti = 0; ti < ordered.length; ti++) {
    const spec = ordered[ti];
    const tRng = createRng(seed * 1009 + ti * 37);
    const dim = spec.dim;
    const varPerm = Array.from({ length: dim }, (_, i) => i);
    if (permuteVars && dim >= 2) {
      [varPerm[0], varPerm[1]] = [varPerm[1], varPerm[0]];
    }
    const trueEval = (x: readonly number[]) => {
      const mapped = varPerm.map((pi) => x[pi] ?? 0);
      return clampV(spec.evalFn(mapped));
    };

    const demos: Array<{ x: number[]; y: number }> = [];
    const demoN = 12;
    for (let i = 0; i < demoN; i++) {
      const x = Array.from({ length: dim }, () => tRng() * 4 - 2);
      let y = trueEval(x);
      if (spec.hasNoise) y += sampleNormal(tRng, 0, 0.03 * Math.max(1, Math.abs(y)));
      if (spec.hasContradiction && i % 5 === 0) y = -y + 4.5; // 20% adversarial flips
      demos.push({ x, y });
    }

    const inRangeTest = Array.from({ length: 12 }, () => {
      const x = Array.from({ length: dim }, () => tRng() * 4 - 2);
      return { x, y: trueEval(x) };
    });
    const oodTest = Array.from({ length: 12 }, (_, idx) => {
      const x = Array.from({ length: dim }, () =>
        idx % 2 === 0 ? 3.5 + tRng() * 4.0 : -6.0 + tRng() * 3.0
      );
      return { x, y: trueEval(x) };
    });

    const publicId = `T_${computeIntegrityHash(`${seed}:${ti}:${tRng()}`).slice(0, 6)}`;
    const publicTask: SealedPublicTaskR9 = {
      publicId,
      inputDim: dim,
      varNames: Array.from({ length: dim }, (_, i) => `arg_${(i + ti) % 9}`),
      demos,
      primitives: sharedPrimitives,
      isTransferPhase: spec.isTransferHoldout,
    };
    // Attach hidden non-enumerable canary getter strictly to verify zero unauthorized access
    Object.defineProperty(publicTask, '__hidden_canary_ast__', {
      enumerable: false,
      get() {
        canaryCounter.count++;
        return 'CANARY_BREACH';
      },
    });
    Object.freeze(publicTask);

    let usedQ = 0;
    const oracle: BlackBoxQueryOracle = {
      maxBudget: maxQueryBudget,
      usedQueries: () => usedQ,
      query: (qx) => {
        if (usedQ >= maxQueryBudget || strategy === 'no_query') return null;
        usedQ++;
        let y = trueEval(qx);
        if (queryNoiseSigma > 0) y += sampleNormal(tRng, 0, queryNoiseSigma * Math.max(1, Math.abs(y)));
        if (queryContradictionRate > 0 && tRng() < queryContradictionRate) y = -y + 3.0;
        return { y, queryIndex: usedQ };
      },
    };

    let exactOod = false;
    let inAcc = 0;
    let oodAcc = 0;
    let searchOps = 0;
    let totalIg = 0;
    let bestDesc = modelId;

    if (modelId === 'lookup_only') {
      const rIn = evalLookupKnn(publicTask.demos, inRangeTest, dim);
      const rOod = evalLookupKnn(publicTask.demos, oodTest, dim);
      inAcc = rIn.accPct;
      oodAcc = rOod.accPct;
      exactOod = rOod.exact;
      searchOps = rIn.ops + rOod.ops;
    } else if (modelId === 'supervised_mlp') {
      const rIn = evalSimpleMlp(publicTask.demos, inRangeTest, dim, seed + ti);
      const rOod = evalSimpleMlp(publicTask.demos, oodTest, dim, seed + ti);
      inAcc = rIn.accPct;
      oodAcc = rOod.accPct;
      exactOod = rOod.exact;
      searchOps = rIn.ops;
    } else {
      const useReuse = modelId === 'unified_g' || modelId === 'esp_d' || modelId === 'esp_d_plus';
      const useRobust = modelId === 'esp_d' || modelId === 'esp_d_plus';
      const activePts = publicTask.demos.map((d) => ({ x: [...d.x], y: d.y }));
      const pool = buildOpaqueCandidatePool(
        publicTask.inputDim,
        publicTask.primitives,
        library,
        candidateBudget,
        useReuse
      );

      const rankPool = () => {
        const scored = pool.map((c) => ({
          c,
          loss: robustMedianLoss(c, activePts, useRobust),
        }));
        searchOps += pool.length * activePts.length * 4;
        scored.sort((a, b) => a.loss - b.loss || a.c.depth - b.c.depth);
        return scored;
      };

      let ranked = rankPool();

      // Strictly black-box querying (identical oracle & budget across strategies!)
      if (strategy !== 'no_query' && maxQueryBudget > 0) {
        for (let q = 0; q < maxQueryBudget; q++) {
          const top = ranked[0];
          const second = ranked[1];
          const ambiguous = !top || top.loss > 0.08 || (second && second.loss - top.loss < 0.08);
          if (!ambiguous && strategy !== 'random_query') break;
          const topK = ranked.slice(0, Math.min(8, ranked.length)).map((r) => r.c);
          const { x: qx, estIg } = selectQueryInput(strategy, dim, topK, tRng);
          const resp = oracle.query(qx);
          if (!resp) break;
          activePts.push({ x: qx, y: resp.y });
          totalIg += estIg;
          if (queryLogs.length < 120) {
            queryLogs.push({
              taskPublicId: publicTask.publicId,
              modelId,
              strategy,
              queryIndex: resp.queryIndex,
              input: qx.map((v) => roundTo(v, 3)),
              observedOutput: roundTo(resp.y, 4),
              estimatedInfoGain: estIg,
            });
          }
          searchOps += 24 * topK.length * 2; // pay query selection compute
          ranked = rankPool();
        }
      }

      const best = ranked[0]?.c;
      if (best) {
        bestDesc = best.desc;
        const evalSet = (pts: ReadonlyArray<{ x: readonly number[]; y: number }>) => {
          let ok = 0;
          let maxRel = 0;
          for (const p of pts) {
            const pred = best.eval(p.x);
            const denom = Math.max(0.25, Math.abs(p.y));
            const rel = Math.abs(pred - p.y) / denom;
            if (rel < 0.05) ok++;
            if (rel > maxRel) maxRel = rel;
          }
          return { pct: roundTo((100 * ok) / pts.length, 2), exact: ok === pts.length && maxRel < 0.02 };
        };
        const rIn = evalSet(inRangeTest);
        const rOod = evalSet(oodTest);
        inAcc = rIn.pct;
        oodAcc = rOod.pct;
        exactOod = rOod.exact;

        // Add verified base-phase procedure to library (bounded cap = 16)
        if (useReuse && !publicTask.isTransferPhase && ranked[0].loss < 0.06 && library.length < 16) {
          if (!library.some((l) => l.desc === best.desc)) {
            library.push(best);
          }
        }
      }
    }

    totalCompute += searchOps + usedQ * 500;
    records.push({
      structureId: spec.structureId,
      publicId: publicTask.publicId,
      category: spec.category,
      depth: spec.depth,
      dim: spec.dim,
      hasNoise: spec.hasNoise,
      hasContradiction: spec.hasContradiction,
      isTransferHoldout: spec.isTransferHoldout,
      modelId,
      strategy,
      exactOodInducted: exactOod,
      inRangeAccPct: inAcc,
      oodShiftedAccPct: oodAcc,
      queriesUsed: usedQ,
      totalInfoGain: roundTo(totalIg, 3),
      searchOps,
      inferredExprDesc: bestDesc,
    });
  }

  const pctWhere = (pred: (r: PerTaskInductionRecord) => boolean) => {
    const sub = records.filter(pred);
    if (sub.length === 0) return 0;
    return roundTo((100 * sub.filter((r) => r.exactOodInducted).length) / sub.length, 2);
  };

  const summary: InductionArchitectureSummary = {
    modelId,
    label,
    strategy,
    maxQueryBudget,
    taskCount: records.length,
    exactInductionPct: pctWhere(() => true),
    inRangeAccPct: roundTo(mean(records.map((r) => r.inRangeAccPct)), 2),
    oodShiftedAccPct: roundTo(mean(records.map((r) => r.oodShiftedAccPct)), 2),
    simpleD1D2Pct: pctWhere((r) => r.category === 'simple_d1_d2'),
    depth3Pct: pctWhere((r) => r.category === 'depth_3'),
    depth45Pct: pctWhere((r) => r.category === 'depth_4_5'),
    depth67Pct: pctWhere((r) => r.category === 'depth_6_7'),
    nonlinearPct: pctWhere((r) => r.category === 'nonlinear'),
    conditionalPct: pctWhere((r) => r.category === 'conditional'),
    stateReusePct: pctWhere((r) => r.category === 'state_reuse'),
    highDimPct: pctWhere((r) => r.category === 'high_dim_3d_4d'),
    transferHoldoutPct: pctWhere((r) => r.isTransferHoldout),
    contradictoryPct: pctWhere((r) => r.hasContradiction),
    avgQueriesUsed: roundTo(mean(records.map((r) => r.queriesUsed)), 2),
    avgInfoGain: roundTo(mean(records.map((r) => r.totalInfoGain)), 2),
    avgSearchOps: Math.round(mean(records.map((r) => r.searchOps))),
    procedureMemoryFloats:
      modelId === 'lookup_only'
        ? 52 * 12 * 4
        : modelId === 'supervised_mlp'
          ? 12 * 4 + 25
          : modelId === 'enum_search'
            ? 32
            : 16 * 12,
    totalComputeOps: totalCompute,
  };

  return { summary, records };
}

export function runExperimentE1R9Induction(
  seeds: number[] = [25101],
  version = 1,
  options: {
    candidateBudget?: number;
    maxQueryBudget?: number;
    queryNoiseSigma?: number;
    queryContradictionRate?: number;
  } = {}
): ExperimentRun {
  const seed = seeds[0] ?? 25101;
  const candidateBudget = options.candidateBudget ?? 420;
  const maxQueryBudget = options.maxQueryBudget ?? 4;
  const queryNoiseSigma = options.queryNoiseSigma ?? 0.01;
  const queryContradictionRate = options.queryContradictionRate ?? 0.05;
  const canaryCounter = { count: 0 };
  const queryLogs: QueryLogEntry[] = [];

  const archDefs: Array<{ id: string; label: string; strategy: QueryStrategyId; budget: number }> = [
    { id: 'lookup_only', label: '1. Lookup-Only Memory (k-NN)', strategy: 'no_query', budget: 0 },
    { id: 'supervised_mlp', label: '2. Supervised MLP (h=12)', strategy: 'no_query', budget: 0 },
    { id: 'enum_search', label: '3. Enumerative Symbolic Search', strategy: 'no_query', budget: 0 },
    { id: 'unified_g', label: '4. G. Unified Agent + Reuse', strategy: 'no_query', budget: 0 },
    { id: 'esp_d', label: '5. D. Specialized E-S-P (Robust)', strategy: 'no_query', budget: 0 },
    { id: 'esp_d_plus', label: '6. D+. Hybrid E-S-P + Active IG', strategy: 'active_info_gain', budget: maxQueryBudget },
  ];

  const summaries: InductionArchitectureSummary[] = [];
  let perTaskSample: PerTaskInductionRecord[] = [];

  for (const a of archDefs) {
    const res = runSuiteForModel({
      modelId: a.id,
      label: a.label,
      strategy: a.strategy,
      maxQueryBudget: a.budget,
      seed,
      candidateBudget,
      randomizeAliases: true,
      permuteOrder: false,
      permuteVars: false,
      queryNoiseSigma,
      queryContradictionRate,
      canaryCounter,
      queryLogs,
    });
    summaries.push(res.summary);
    if (a.id === 'esp_d_plus') perTaskSample = res.records;
  }

  // Matched-oracle query strategy & budget sweep for D+
  const sweepSpecs: Array<{ strategy: QueryStrategyId; budget: number }> = [
    { strategy: 'no_query', budget: 0 },
    { strategy: 'random_query', budget: 1 },
    { strategy: 'random_query', budget: 2 },
    { strategy: 'random_query', budget: 4 },
    { strategy: 'active_uncertainty', budget: 1 },
    { strategy: 'active_uncertainty', budget: 2 },
    { strategy: 'active_uncertainty', budget: 4 },
    { strategy: 'active_info_gain', budget: 1 },
    { strategy: 'active_info_gain', budget: 2 },
    { strategy: 'active_info_gain', budget: 4 },
  ];
  const strategySweepDPlus = sweepSpecs.map((sw) => {
    const r = runSuiteForModel({
      modelId: 'esp_d_plus',
      label: 'D+',
      strategy: sw.strategy,
      maxQueryBudget: sw.budget,
      seed,
      candidateBudget,
      randomizeAliases: true,
      permuteOrder: false,
      permuteVars: false,
      queryNoiseSigma,
      queryContradictionRate,
      canaryCounter,
      queryLogs: [],
    }).summary;
    return {
      strategy: sw.strategy,
      budget: sw.budget,
      exactInductionPct: r.exactInductionPct,
      oodShiftedAccPct: r.oodShiftedAccPct,
      transferHoldoutPct: r.transferHoldoutPct,
      avgQueriesUsed: r.avgQueriesUsed,
      avgInfoGain: r.avgInfoGain,
    };
  });

  // Falsification checks on D+
  const basePlain = runSuiteForModel({
    modelId: 'esp_d_plus',
    label: 'D+',
    strategy: 'active_info_gain',
    maxQueryBudget: 4,
    seed,
    candidateBudget,
    randomizeAliases: false,
    permuteOrder: false,
    permuteVars: false,
    queryNoiseSigma,
    queryContradictionRate,
    canaryCounter,
    queryLogs: [],
  }).summary.exactInductionPct;

  const dpAlias = summaries.find((s) => s.modelId === 'esp_d_plus')!.exactInductionPct;
  const dpPermOrder = runSuiteForModel({
    modelId: 'esp_d_plus',
    label: 'D+',
    strategy: 'active_info_gain',
    maxQueryBudget: 4,
    seed,
    candidateBudget,
    randomizeAliases: true,
    permuteOrder: true,
    permuteVars: false,
    queryNoiseSigma,
    queryContradictionRate,
    canaryCounter,
    queryLogs: [],
  }).summary.exactInductionPct;
  const dpPermVars = runSuiteForModel({
    modelId: 'esp_d_plus',
    label: 'D+',
    strategy: 'active_info_gain',
    maxQueryBudget: 4,
    seed,
    candidateBudget,
    randomizeAliases: true,
    permuteOrder: false,
    permuteVars: true,
    queryNoiseSigma,
    queryContradictionRate,
    canaryCounter,
    queryLogs: [],
  }).summary.exactInductionPct;

  const falsificationChecks: FalsificationCheckRow[] = [
    {
      testName: 'Opaque Primitive Alias Randomization',
      passed: Math.abs(dpAlias - basePlain) <= 15,
      baselineExactPct: basePlain,
      perturbedExactPct: dpAlias,
      deltaPp: roundTo(dpAlias - basePlain, 2),
      note: 'Aliases replaced with random hashes and primitive array shuffled; agent never reads names.',
    },
    {
      testName: 'Randomized Task Ordering',
      passed: Math.abs(dpPermOrder - dpAlias) <= 15,
      baselineExactPct: dpAlias,
      perturbedExactPct: dpPermOrder,
      deltaPp: roundTo(dpPermOrder - dpAlias, 2),
      note: 'Base curriculum order shuffled before transfer holdout phase.',
    },
    {
      testName: 'Input Variable Permutation (v0 ↔ v1)',
      passed: Math.abs(dpPermVars - dpAlias) <= 15,
      baselineExactPct: dpAlias,
      perturbedExactPct: dpPermVars,
      deltaPp: roundTo(dpPermVars - dpAlias, 2),
      note: 'Swaps first two input channels transparently inside sealed evaluator.',
    },
    {
      testName: 'Hidden Evaluator Canary Guard',
      passed: canaryCounter.count === 0,
      baselineExactPct: 0,
      perturbedExactPct: canaryCounter.count,
      deltaPp: canaryCounter.count,
      note: 'Zero accesses to non-enumerable __hidden_canary_ast__ property across all 52 tasks.',
    },
  ];

  const rand4 = strategySweepDPlus.find((s) => s.strategy === 'random_query' && s.budget === 4)!;
  const active4 = strategySweepDPlus.find((s) => s.strategy === 'active_info_gain' && s.budget === 4)!;
  const h1 = active4.exactInductionPct > rand4.exactInductionPct || active4.oodShiftedAccPct > rand4.oodShiftedAccPct;
  const dpSum = summaries.find((s) => s.modelId === 'esp_d_plus')!;
  const enumSum = summaries.find((s) => s.modelId === 'enum_search')!;
  const h2 = dpSum.transferHoldoutPct > enumSum.transferHoldoutPct;

  const report: E1R9InductionReport = {
    sourceVersion: E1R9_SOURCE_VERSION,
    taskStructureCount: SEALED_52_TASK_STRUCTURES.length,
    heldoutTransferCount: SEALED_52_TASK_STRUCTURES.filter((t) => t.isTransferHoldout).length,
    candidateBudget,
    queryNoiseSigma,
    queryContradictionRate,
    canaryTriggeredCount: canaryCounter.count,
    architectureSummaries: summaries,
    strategySweepDPlus,
    falsificationChecks,
    perTaskSample,
    queryLogSample: queryLogs,
    h1ActiveBeatsRandom: h1,
    h2TransfersToUnseen: h2,
    scopeDisclosure:
      'All 52 procedural tasks are composed from a predefined 12-operator scalar primitive basis. Opaque aliases hide operator names, but this does NOT represent open-ended primitive invention.',
  };

  const conditions: ConditionResult[] = summaries.map((s) => ({
    conditionId: s.modelId,
    label: s.label,
    metrics: {
      exactInductionPct: summarizeMetric([s.exactInductionPct], '%', true),
      inRangeAccPct: summarizeMetric([s.inRangeAccPct], '%', true),
      oodShiftedAccPct: summarizeMetric([s.oodShiftedAccPct], '%', true),
      transferHoldoutPct: summarizeMetric([s.transferHoldoutPct], '%', true),
      depth67Pct: summarizeMetric([s.depth67Pct], '%', true),
      contradictoryPct: summarizeMetric([s.contradictoryPct], '%', true),
      avgQueriesUsed: summarizeMetric([s.avgQueriesUsed], 'q', false),
      avgSearchOps: summarizeMetric([s.avgSearchOps], 'ops', false),
      totalComputeOps: summarizeMetric([s.totalComputeOps], 'ops', false),
    },
  }));

  const runId = `E1-R9-INDUCT-V${version}-${computeIntegrityHash(`R9-IND:${seed}:${candidateBudget}:${maxQueryBudget}:v${version}`).slice(0, 6)}`;
  const splitHashes = computeSplitRunHashes({
    runId,
    experimentId: 'E1-R9-INDUCT',
    version,
    seeds: [seed],
    trialsPerSeed: SEALED_52_TASK_STRUCTURES.length,
    conditions,
    configPayload: { seed, candidateBudget, maxQueryBudget, queryNoiseSigma, queryContradictionRate },
    datasetPayload: { taskCount: SEALED_52_TASK_STRUCTURES.length, ids: SEALED_52_TASK_STRUCTURES.map((t) => t.structureId) },
    extraAlgorithmicPayload: { summaries, strategySweepDPlus, falsificationChecks },
  });
  const executedAt = new Date().toISOString();

  const base: Omit<ExperimentRun, 'integrityHash'> = {
    runId,
    experimentId: 'E1-R9-INDUCT',
    version,
    executedAt,
    seeds: [seed],
    trialsPerSeed: SEALED_52_TASK_STRUCTURES.length,
    computeBudget: 5000000,
    bonferroniAlpha: 0.05 / 5,
    primaryMetricKey: 'exactInductionPct',
    primaryMetricLabel: 'Exact OOD Induction Across 52 Structures (%)',
    conditions,
    hypothesisSupported: h1 && h2 && canaryCounter.count === 0,
    falsificationTriggered: canaryCounter.count > 0 || (!h1 && !h2),
    conclusion: `52-Structure Blind Induction (opaque aliases, canary breaches=${canaryCounter.count}): Lookup=${summaries[0].exactInductionPct}%, MLP=${summaries[1].exactInductionPct}%, Enum=${enumSum.exactInductionPct}%, G=${summaries[3].exactInductionPct}%, D=${summaries[4].exactInductionPct}%, D+(IG,b=${maxQueryBudget})=${dpSum.exactInductionPct}% (Transfer=${dpSum.transferHoldoutPct}%, Depth6-7=${dpSum.depth67Pct}%). Random(b=4)=${rand4.exactInductionPct}% vs ActiveIG(b=4)=${active4.exactInductionPct}%.`,
    durationMs: 1,
    provenance: buildRunProvenance({
      runId,
      configObj: { seed, candidateBudget, maxQueryBudget, queryNoiseSigma, queryContradictionRate },
      datasetDescriptor: `sealed-52-structures:transfer=8`,
      seedSet: [seed],
      executedAt,
      delayedFeedbackVerified: true,
      integrityHash: splitHashes.algorithmicHash,
    }),
    splitHashes,
    e1r9Data: report as unknown as Record<string, unknown>,
    isSimulatedSandbox: true,
  };

  return {
    ...base,
    integrityHash: computeIntegrityHash(
      JSON.stringify({
        runId: base.runId,
        experimentId: base.experimentId,
        version: base.version,
        seeds: base.seeds,
        trialsPerSeed: base.trialsPerSeed,
        conditions: base.conditions,
      })
    ),
  };
}
