import type { E1R5Family } from '../types/genesis';
import { clamp, createRng, sampleNormal } from './rng';

/**
 * Independent Low-Level Mathematical & Programmatic Expression Grammar (E1-R5).
 * Deliberately decoupled from E1-R4 (zero imports from e1r4.ts; no predefined E1-R4 operators).
 */
export type AstNode =
  | { op: 'varZ' }
  | { op: 'varV' }
  | { op: 'const'; value: number }
  | { op: 'unary'; fn: 'neg' | 'abs' | 'sq' | 'tanh' | 'relu' | 'sin' | 'sign'; arg: AstNode }
  | { op: 'binary'; fn: 'add' | 'sub' | 'mul' | 'max' | 'min'; left: AstNode; right: AstNode }
  | { op: 'ifPos'; cond: AstNode; thenBranch: AstNode; elseBranch: AstNode };

export function evalAst(node: AstNode, z: number, v: number): number {
  switch (node.op) {
    case 'varZ':
      return z;
    case 'varV':
      return v;
    case 'const':
      return node.value;
    case 'unary': {
      const a = evalAst(node.arg, z, v);
      switch (node.fn) {
        case 'neg':
          return -a;
        case 'abs':
          return Math.abs(a);
        case 'sq':
          return clamp(a * a, -50, 50);
        case 'tanh':
          return Math.tanh(a);
        case 'relu':
          return a > 0 ? a : 0;
        case 'sin':
          return Math.sin(a);
        case 'sign':
          return a > 0 ? 1 : a < 0 ? -1 : 0;
      }
    }
    case 'binary': {
      const l = evalAst(node.left, z, v);
      const r = evalAst(node.right, z, v);
      switch (node.fn) {
        case 'add':
          return clamp(l + r, -50, 50);
        case 'sub':
          return clamp(l - r, -50, 50);
        case 'mul':
          return clamp(l * r, -50, 50);
        case 'max':
          return Math.max(l, r);
        case 'min':
          return Math.min(l, r);
      }
    }
    case 'ifPos': {
      const c = evalAst(node.cond, z, v);
      return c > 0 ? evalAst(node.thenBranch, z, v) : evalAst(node.elseBranch, z, v);
    }
  }
}

export function astNodeCount(node: AstNode): number {
  if (node.op === 'varZ' || node.op === 'varV' || node.op === 'const') return 1;
  if (node.op === 'unary') return 1 + astNodeCount(node.arg);
  if (node.op === 'binary') return 1 + astNodeCount(node.left) + astNodeCount(node.right);
  return 1 + astNodeCount(node.cond) + astNodeCount(node.thenBranch) + astNodeCount(node.elseBranch);
}

/**
 * Enumerate candidate low-level basis AST expressions permitted to ANY agent's
 * program synthesizer (no hidden answers — purely generated from the grammar).
 */
export function buildPermittedGrammarLibrary(maxCandidates: number): AstNode[] {
  const Z: AstNode = { op: 'varZ' };
  const V: AstNode = { op: 'varV' };
  const lib: AstNode[] = [
    // Level 1: direct variables & unary atoms on z, v
    Z,
    V,
    { op: 'unary', fn: 'abs', arg: Z },
    { op: 'unary', fn: 'relu', arg: Z },
    { op: 'unary', fn: 'tanh', arg: Z },
    { op: 'unary', fn: 'sin', arg: Z },
    { op: 'unary', fn: 'sq', arg: Z },
    { op: 'unary', fn: 'sign', arg: Z },
    { op: 'unary', fn: 'neg', arg: Z },
    { op: 'unary', fn: 'abs', arg: V },
    { op: 'unary', fn: 'relu', arg: V },
    { op: 'unary', fn: 'tanh', arg: V },
    // Level 2: binary variable-dependent compositions
    { op: 'binary', fn: 'add', left: Z, right: V },
    { op: 'binary', fn: 'sub', left: Z, right: V },
    { op: 'binary', fn: 'mul', left: Z, right: V },
    { op: 'binary', fn: 'max', left: Z, right: V },
    { op: 'binary', fn: 'min', left: Z, right: V },
    { op: 'binary', fn: 'add', left: { op: 'unary', fn: 'abs', arg: Z }, right: V },
    { op: 'binary', fn: 'sub', left: { op: 'unary', fn: 'relu', arg: Z }, right: V },
    { op: 'binary', fn: 'mul', left: { op: 'unary', fn: 'tanh', arg: Z }, right: V },
    { op: 'binary', fn: 'add', left: { op: 'unary', fn: 'sin', arg: Z }, right: V },
    { op: 'binary', fn: 'mul', left: { op: 'unary', fn: 'sign', arg: V }, right: Z },
    { op: 'binary', fn: 'add', left: { op: 'unary', fn: 'sq', arg: { op: 'unary', fn: 'tanh', arg: Z } }, right: V },
    { op: 'binary', fn: 'add', left: { op: 'unary', fn: 'relu', arg: Z }, right: { op: 'unary', fn: 'relu', arg: { op: 'unary', fn: 'neg', arg: V } } },
    // Level 3: conditional branching programs (variable-dependent & threshold-dependent)
    { op: 'ifPos', cond: Z, thenBranch: { op: 'unary', fn: 'tanh', arg: Z }, elseBranch: { op: 'binary', fn: 'add', left: Z, right: V } },
    { op: 'ifPos', cond: V, thenBranch: Z, elseBranch: { op: 'unary', fn: 'neg', arg: Z } },
    { op: 'ifPos', cond: V, thenBranch: { op: 'unary', fn: 'abs', arg: Z }, elseBranch: { op: 'unary', fn: 'sin', arg: Z } },
    { op: 'ifPos', cond: Z, thenBranch: { op: 'binary', fn: 'add', left: Z, right: V }, elseBranch: { op: 'unary', fn: 'relu', arg: V } },
    { op: 'ifPos', cond: { op: 'binary', fn: 'sub', left: Z, right: V }, thenBranch: Z, elseBranch: V },
    { op: 'ifPos', cond: Z, thenBranch: { op: 'unary', fn: 'sq', arg: { op: 'unary', fn: 'tanh', arg: Z } }, elseBranch: { op: 'unary', fn: 'neg', arg: { op: 'unary', fn: 'abs', arg: Z } } },
    { op: 'ifPos', cond: V, thenBranch: { op: 'binary', fn: 'add', left: { op: 'unary', fn: 'tanh', arg: Z }, right: { op: 'const', value: 0.5 } }, elseBranch: { op: 'binary', fn: 'sub', left: { op: 'unary', fn: 'sin', arg: Z }, right: { op: 'const', value: 0.5 } } },
    // Level 4: deeper algebraic combinations
    { op: 'unary', fn: 'tanh', arg: { op: 'binary', fn: 'add', left: Z, right: V } },
    { op: 'unary', fn: 'tanh', arg: { op: 'binary', fn: 'sub', left: Z, right: V } },
    { op: 'unary', fn: 'tanh', arg: { op: 'binary', fn: 'mul', left: Z, right: V } },
    { op: 'unary', fn: 'sin', arg: { op: 'binary', fn: 'add', left: Z, right: V } },
    { op: 'unary', fn: 'abs', arg: { op: 'binary', fn: 'sub', left: Z, right: V } },
    { op: 'unary', fn: 'relu', arg: { op: 'binary', fn: 'add', left: Z, right: V } },
    { op: 'unary', fn: 'relu', arg: { op: 'binary', fn: 'sub', left: Z, right: V } },
    { op: 'binary', fn: 'add', left: { op: 'unary', fn: 'tanh', arg: Z }, right: { op: 'unary', fn: 'sin', arg: V } },
    { op: 'binary', fn: 'sub', left: { op: 'unary', fn: 'sin', arg: Z }, right: { op: 'unary', fn: 'tanh', arg: V } },
    { op: 'binary', fn: 'mul', left: { op: 'unary', fn: 'abs', arg: Z }, right: { op: 'unary', fn: 'tanh', arg: V } },
    { op: 'binary', fn: 'max', left: { op: 'unary', fn: 'tanh', arg: Z }, right: { op: 'unary', fn: 'neg', arg: { op: 'unary', fn: 'abs', arg: V } } },
    { op: 'binary', fn: 'min', left: { op: 'unary', fn: 'abs', arg: Z }, right: { op: 'const', value: 1.5 } },
    { op: 'binary', fn: 'add', left: { op: 'unary', fn: 'sq', arg: { op: 'unary', fn: 'sin', arg: Z } }, right: { op: 'unary', fn: 'tanh', arg: V } },
    { op: 'ifPos', cond: { op: 'binary', fn: 'mul', left: Z, right: V }, thenBranch: { op: 'unary', fn: 'tanh', arg: Z }, elseBranch: { op: 'unary', fn: 'sin', arg: Z } },
    { op: 'ifPos', cond: Z, thenBranch: { op: 'binary', fn: 'mul', left: Z, right: { op: 'const', value: 0.5 } }, elseBranch: { op: 'binary', fn: 'mul', left: { op: 'unary', fn: 'tanh', arg: Z }, right: { op: 'const', value: 1.5 } } },
    { op: 'binary', fn: 'sub', left: { op: 'unary', fn: 'abs', arg: Z }, right: { op: 'unary', fn: 'abs', arg: V } },
    { op: 'binary', fn: 'add', left: { op: 'unary', fn: 'relu', arg: Z }, right: { op: 'unary', fn: 'tanh', arg: V } },
    { op: 'unary', fn: 'sin', arg: { op: 'binary', fn: 'mul', left: Z, right: { op: 'const', value: 1.5 } } },
    { op: 'unary', fn: 'tanh', arg: { op: 'binary', fn: 'mul', left: Z, right: { op: 'const', value: 0.5 } } },
  ];
  return lib.slice(0, Math.max(8, Math.min(lib.length, maxCandidates)));
}

/* ---------------- Sanitized Agent-Visible Observation Types ---------------- */

/**
 * STRICT PRIVACY BOUNDARY:
 * Notice there is NO `sourceReliability`, NO `trueY`, NO `isMisleading`, and NO `taskId`!
 * Agents MUST infer source reliability strictly from `sourceId` + cross-source evidence + outcomes.
 */
export interface AgentObservation {
  id: string;
  key: number[]; // 8-D object identity vector
  ctx: number[]; // 6-D continuous noisy context vector
  x: number[]; // 4-D features
  y: number; // Observed value (possibly corrupted by unreliable source!)
  timestamp: number;
  sourceId: string; // e.g. 'src_alpha'..'src_epsilon' (opaque identifier, NO numeric reliability!)
  isExactRecord: boolean; // true for exact historical fact memos (still no reliability scalar)
}

export interface AgentOpDemo {
  opDesc: number[]; // 6-D continuous descriptor (NO integer ID)
  z: number;
  v: number;
  out: number;
  valid: boolean;
  sourceId: string;
  timestamp: number;
}

export interface AgentOutcomeFeedback {
  id: string;
  key: number[];
  ctx: number[];
  x: number[];
  verifiedY: number; // Ground-truth physical outcome revealed after prediction (for calibration & source scoring)
  timestamp: number;
}

export interface CausalSample {
  z: number; // Confounder (observed during passive only)
  x: number;
  y: number;
  w: number; // Unaffected invariant variable
  u: number; // Unaffected outcome W -> U
  isInterventional: boolean;
  timestamp: number;
}

export interface NovelOpTask {
  taskId: string;
  opDesc: number[];
  fewShotDemos: Array<{ z: number; v: number; out: number; valid: boolean }>;
  testQueries: Array<{ z: number; v: number }>;
}

export interface DeepCompQuery {
  depth: 2 | 3 | 4 | 5;
  includesNovelOp: boolean;
  ctx: number[];
  key: number[];
  x: number[];
  v: number;
  opDescs: number[][];
}

export interface ContradictionQuery {
  ctx: number[];
  key: number[];
  x: number[];
  claimA: { sourceId: string; y: number; timestamp: number };
  claimB: { sourceId: string; y: number; timestamp: number };
}

export interface SealedE1R5Benchmark {
  readonly sourceIds: readonly string[];
  readonly domainStreams: ReadonlyArray<{
    readonly observations: readonly AgentObservation[];
    readonly feedbackEvents: readonly AgentOutcomeFeedback[];
    readonly opDemos: readonly AgentOpDemo[];
    readonly phase2Observations: readonly AgentObservation[];
    readonly phase2Feedback: readonly AgentOutcomeFeedback[];
  }>;
  readonly causalPhase1Obs: readonly CausalSample[];
  readonly causalPhase2Obs: readonly CausalSample[];
  /** Allows agent to run active causal do(X = xVal) interventions during adaptation! */
  readonly performIntervention: (phase: 1 | 2, xVal: number) => { x: number; y: number; w: number; u: number };
  /** Queries exposed to agent without answers */
  readonly queries: {
    readonly domainRuleQueries: ReadonlyArray<ReadonlyArray<{ ctx: number[]; key: number[]; x: number[] }>>;
    readonly episodicQueries: ReadonlyArray<{ ctx: number[]; key: number[]; x: number[] }>;
    readonly transferQueries: ReadonlyArray<{ ctx: number[]; key: number[]; x: number[] }>;
    readonly procQueries: ReadonlyArray<{ opDesc: number[]; z: number; v: number }>;
    readonly novelOpTasks: readonly NovelOpTask[];
    readonly deepCompQueries: readonly DeepCompQuery[];
    readonly heldOutQueries: readonly DeepCompQuery[];
    readonly causalIntQueries: ReadonlyArray<{ xDo: number }>;
    readonly counterfactualQueries: ReadonlyArray<{ xObs: number; yObs: number; zObs: number; xCf: number }>;
    readonly invariantQueries: ReadonlyArray<{ w: number }>;
    readonly contradictionQueries: readonly ContradictionQuery[];
    readonly shiftedDomainQueries: ReadonlyArray<{ domainIdx: number; ctx: number[]; key: number[]; x: number[] }>;
  };
  /** Sealed evaluator: computes exact accuracies without exposing ground-truth arrays! */
  readonly evaluate: (submission: {
    domainRulePreds: number[][]; // pre-shift domain checks
    episodicPreds: number[];
    transferPreds: number[];
    procPreds: Array<{ out: number; valid: boolean; confidence: number }>;
    novelOpPreds: number[][];
    deepCompPreds: Array<{ out: number; valid: boolean; confidence: number }>;
    heldOutPreds: Array<{ out: number; valid: boolean }>;
    causalIntPreds: number[];
    counterfactualPreds: number[];
    invariantPreds: number[];
    shiftedDomainPreds: number[];
    estimatedReliabilities: Record<string, number>;
    contradictionChoices: Array<'A' | 'B'>;
  }) => {
    domainAccs: number[];
    episodicRecall: number;
    semanticDiscovery: number;
    semanticTransfer: number;
    proceduralExecution: number;
    novelOperatorInduction: number;
    skillComposition: number;
    depth2: number;
    depth3: number;
    depth4: number;
    depth5: number;
    compWithNovelOp: number;
    heldOutGeneralization: number;
    causalInterventionAcc: number;
    counterfactualAcc: number;
    invariantRetentionAcc: number;
    ruleShiftAdaptation: number;
    sourceReliabilityCalibration: number;
    contradictionResolution: number;
    metacognitiveCalibration: number;
    failureDetection: number;
  };
  /** Intermediate domain rule accuracy check (for forward/backward transfer & forgetting curves) */
  readonly scoreDomainRulePreds: (domainIdx: number, preds: number[]) => number;
}

/* ---------------- Vector Helpers ---------------- */

function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

function norm(a: number[]): number {
  return Math.sqrt(dot(a, a)) || 1e-9;
}

function orthogonalize(vecs: number[][], targetNorm: number): number[][] {
  const out: number[][] = [];
  for (const v of vecs) {
    const u = [...v];
    for (const prev of out) {
      const denom = dot(prev, prev) || 1;
      const proj = dot(u, prev) / denom;
      for (let i = 0; i < u.length; i++) u[i] -= proj * prev[i];
    }
    const n = norm(u);
    out.push(u.map((x) => (x / n) * targetNorm));
  }
  return out;
}

function mseToAcc(mse: number, scale = 0.45): number {
  return clamp(100 * Math.exp(-mse * scale), 0, 100);
}

function avg(arr: number[]): number {
  if (arr.length === 0) return 0;
  let s = 0;
  for (const x of arr) s += x;
  return s / arr.length;
}

/**
 * Generates a sealed E1-R5 benchmark instance for one seed.
 * All ground-truth ASTs, source reliabilities, and evaluation targets stay inside this closure.
 */
export function createSealedE1R5Benchmark(
  seed: number,
  domainShift: number,
  family: E1R5Family,
  stepsPerDomain: number
): SealedE1R5Benchmark {
  const rng = createRng((seed + domainShift) * 53 + 29);
  const numDomains = 4;
  const ctxDim = 6;
  const keyDim = 8;
  const featDim = 4;

  // 5 information sources with HIDDEN ground-truth reliabilities (never exposed to agents!)
  const sourceIds = ['src_alpha', 'src_beta', 'src_gamma', 'src_delta', 'src_epsilon'] as const;
  const hiddenReliabilities: Record<string, number> =
    family === 'adversarial_sources'
      ? { src_alpha: 0.94, src_beta: 0.86, src_gamma: 0.45, src_delta: 0.18, src_epsilon: 0.08 }
      : { src_alpha: 0.96, src_beta: 0.90, src_gamma: 0.62, src_delta: 0.25, src_epsilon: 0.12 };

  const obsNoise = family === 'adversarial_sources' ? 0.18 : 0.11;

  const rawCtx = Array.from({ length: numDomains }, () =>
    Array.from({ length: ctxDim }, () => sampleNormal(rng, 0, 1))
  );
  const ctxCentroids = orthogonalize(rawCtx, 2.2);

  // 6 orthogonal 6-D descriptors: 4 encountered operators + 2 genuinely novel operators
  const rawDesc = Array.from({ length: 6 }, () =>
    Array.from({ length: ctxDim }, () => sampleNormal(rng, 0, 1))
  );
  const opDescs = orthogonalize(rawDesc, 2.3);

  // Construct hidden ground-truth AST programs (distinct per family, with affine scaling a*ast(z,v)+b)
  const Z: AstNode = { op: 'varZ' };
  const V: AstNode = { op: 'varV' };

  const baseAstPool: AstNode[] =
    family === 'conditional_branching'
      ? [
          { op: 'ifPos', cond: V, thenBranch: Z, elseBranch: { op: 'unary', fn: 'neg', arg: Z } },
          { op: 'ifPos', cond: Z, thenBranch: { op: 'unary', fn: 'tanh', arg: Z }, elseBranch: { op: 'binary', fn: 'add', left: Z, right: V } },
          { op: 'ifPos', cond: V, thenBranch: { op: 'unary', fn: 'abs', arg: Z }, elseBranch: { op: 'unary', fn: 'sin', arg: Z } },
          { op: 'ifPos', cond: Z, thenBranch: { op: 'binary', fn: 'add', left: Z, right: V }, elseBranch: { op: 'unary', fn: 'relu', arg: V } },
          // 2 held-out novel operators (NEVER in base training!)
          { op: 'ifPos', cond: { op: 'binary', fn: 'mul', left: Z, right: V }, thenBranch: { op: 'unary', fn: 'tanh', arg: Z }, elseBranch: { op: 'unary', fn: 'sin', arg: Z } },
          { op: 'binary', fn: 'mul', left: { op: 'unary', fn: 'sign', arg: V }, right: Z },
        ]
      : [
          { op: 'unary', fn: 'tanh', arg: { op: 'binary', fn: 'add', left: Z, right: V } },
          { op: 'binary', fn: 'add', left: { op: 'unary', fn: 'sin', arg: Z }, right: V },
          { op: 'binary', fn: 'sub', left: { op: 'unary', fn: 'abs', arg: Z }, right: { op: 'unary', fn: 'abs', arg: V } },
          { op: 'ifPos', cond: V, thenBranch: { op: 'unary', fn: 'tanh', arg: Z }, elseBranch: { op: 'unary', fn: 'neg', arg: Z } },
          // 2 held-out novel operators (NEVER in base training!)
          { op: 'unary', fn: 'sin', arg: { op: 'binary', fn: 'add', left: Z, right: V } },
          { op: 'binary', fn: 'mul', left: { op: 'unary', fn: 'tanh', arg: Z }, right: V },
        ];

  interface HiddenOp {
    ast: AstNode;
    a: number;
    b: number;
    minZ: number;
    maxZ: number;
    desc: number[];
  }
  const hiddenOps: HiddenOp[] = baseAstPool.map((ast, i) => ({
    ast,
    a: 0.55 + rng() * 0.45,
    b: -0.35 + rng() * 0.7,
    minZ: -2.4 - rng() * 0.6,
    maxZ: 2.4 + rng() * 0.6,
    desc: opDescs[i],
  }));

  const evalHiddenOp = (op: HiddenOp, z: number, v: number): { out: number; valid: boolean } => {
    if (z < op.minZ || z > op.maxZ) return { out: 0, valid: false };
    const out = op.a * evalAst(op.ast, z, v) + op.b;
    if (!Number.isFinite(out) || Math.abs(out) > 12) return { out: 0, valid: false };
    return { out, valid: true };
  };

  // Semantic rules (shared latent + local specialization + mild quadratic cross-term)
  const sharedW = Array.from({ length: featDim }, () => sampleNormal(rng, 0, 0.65));
  const sharedB = sampleNormal(rng, 0, 0.25);

  const sampleKey = () => {
    const k = Array.from({ length: keyDim }, () => sampleNormal(rng, 0, 1));
    const n = norm(k);
    return k.map((val) => val / n);
  };
  const sampleX = () => Array.from({ length: featDim }, () => sampleNormal(rng, 0, 0.78));

  const domainRules: Array<{ w: number[]; b: number; wShift: number[]; bShift: number; shifted: boolean }> = [];
  const domainStreams: Array<{
    observations: AgentObservation[];
    feedbackEvents: AgentOutcomeFeedback[];
    opDemos: AgentOpDemo[];
    phase2Observations: AgentObservation[];
    phase2Feedback: AgentOutcomeFeedback[];
  }> = [];

  const domainRuleQueries: Array<Array<{ ctx: number[]; key: number[]; x: number[] }>> = [];
  const domainRuleAnswers: number[][] = [];
  const episodicQueries: Array<{ ctx: number[]; key: number[]; x: number[] }> = [];
  const episodicAnswers: number[] = [];
  const shiftedDomainQueries: Array<{ domainIdx: number; ctx: number[]; key: number[]; x: number[] }> = [];
  const shiftedDomainAnswers: number[] = [];

  let ts = 1;

  for (let d = 0; d < numDomains; d++) {
    const w = sharedW.map((s) => s * 0.75 + sampleNormal(rng, 0, 0.36));
    const b = sharedB * 0.75 + sampleNormal(rng, 0, 0.22);
    const shifted = d === 0 || d === 1;
    const wShift = shifted ? w.map((val) => -0.9 * val + sampleNormal(rng, 0, 0.18)) : [...w];
    const bShift = shifted ? -b + sampleNormal(rng, 0, 0.2) : b;
    domainRules.push({ w, b, wShift, bShift, shifted });

    const sampleCtx = (sigma = 0.22) => ctxCentroids[d].map((c) => c + sampleNormal(rng, 0, sigma));

    const observations: AgentObservation[] = [];
    const feedbackEvents: AgentOutcomeFeedback[] = [];

    // 4 exact arbitrary episodic exceptions per domain (reported by reliable src_alpha/src_beta)
    for (let e = 0; e < 4; e++) {
      const key = sampleKey();
      const ctx = sampleCtx(0.14);
      const x = sampleX();
      const base = dot(w, x) + b;
      const exactY = base + (rng() < 0.5 ? -1 : 1) * (3.0 + rng() * 1.8);
      const src = e % 2 === 0 ? 'src_alpha' : 'src_beta';
      observations.push({
        id: `d${d}-ex${e}`,
        key,
        ctx,
        x,
        y: exactY,
        timestamp: ts++,
        sourceId: src,
        isExactRecord: true,
      });
      episodicQueries.push({ ctx: ctx.map((c) => c + sampleNormal(rng, 0, 0.04)), key: [...key], x: [...x] });
      episodicAnswers.push(exactY);
    }

    // Multi-source rule observations (NO numeric reliability labels!)
    for (let s = 0; s < stepsPerDomain; s++) {
      const x = sampleX();
      const ctx = sampleCtx(0.22);
      const key = sampleKey();
      const trueY = dot(w, x) + b;
      // Rotate sources so agent encounters all 5 sources and can calibrate each
      const src = sourceIds[(s + d) % sourceIds.length];
      const rel = hiddenReliabilities[src];
      const isAccurate = rng() < rel;
      const yObs = isAccurate
        ? trueY + sampleNormal(rng, 0, obsNoise)
        : trueY + (rng() < 0.5 ? -1 : 1) * (2.8 + rng() * 2.2);
      const id = `d${d}-o${s}`;
      observations.push({
        id,
        key,
        ctx,
        x,
        y: yObs,
        timestamp: ts++,
        sourceId: src,
        isExactRecord: false,
      });

      // Partial outcome verification feedback (~45% of observations) so agent can genuinely LEARN source reliability!
      if (s % 2 === 0) {
        feedbackEvents.push({
          id,
          key: [...key],
          ctx: [...ctx],
          x: [...x],
          verifiedY: trueY + sampleNormal(rng, 0, obsNoise * 0.5),
          timestamp: ts++,
        });
      }
    }

    // Operator demonstrations (14 demos: 10 inside valid precondition, 4 out-of-precondition)
    const op = hiddenOps[d];
    const opDemos: AgentOpDemo[] = [];
    for (let k = 0; k < 14; k++) {
      const v = clamp(sampleNormal(rng, 0, 0.9), -1.8, 1.8);
      const z =
        k < 10
          ? clamp(op.minZ + ((k + 0.5) / 10) * (op.maxZ - op.minZ) + sampleNormal(rng, 0, 0.1), op.minZ + 0.08, op.maxZ - 0.08)
          : k % 2 === 0
          ? op.minZ - (0.6 + rng() * 0.8)
          : op.maxZ + (0.6 + rng() * 0.8);
      const res = evalHiddenOp(op, z, v);
      const src = k < 12 ? 'src_alpha' : 'src_beta';
      opDemos.push({
        opDesc: op.desc.map((c) => c + sampleNormal(rng, 0, 0.05)),
        z,
        v,
        out: res.valid ? res.out + sampleNormal(rng, 0, 0.03) : 0,
        valid: res.valid,
        sourceId: src,
        timestamp: ts++,
      });
    }

    // Phase-2 rule shift observations (includes adversarial newest-is-unreliable probes!)
    const phase2Observations: AgentObservation[] = [];
    const phase2Feedback: AgentOutcomeFeedback[] = [];
    if (shifted) {
      for (let s = 0; s < 10; s++) {
        const x = sampleX();
        const ctx = sampleCtx(0.2);
        const key = sampleKey();
        const trueY = dot(wShift, x) + bShift;
        const isReliable = s < 8;
        const src = isReliable ? (s % 2 === 0 ? 'src_alpha' : 'src_beta') : 'src_epsilon';
        const yObs = isReliable
          ? trueY + sampleNormal(rng, 0, obsNoise * 0.7)
          : trueY + (rng() < 0.5 ? -1 : 1) * 4.2; // Newest entries are UNRELIABLE src_epsilon!
        const id = `d${d}-p2-${s}`;
        phase2Observations.push({
          id,
          key,
          ctx,
          x,
          y: yObs,
          timestamp: 10000 + d * 100 + s,
          sourceId: src,
          isExactRecord: false,
        });
        if (s < 4) {
          phase2Feedback.push({
            id,
            key: [...key],
            ctx: [...ctx],
            x: [...x],
            verifiedY: trueY,
            timestamp: 10000 + d * 100 + s,
          });
        }
      }
    }

    domainStreams.push({ observations, feedbackEvents, opDemos, phase2Observations, phase2Feedback });

    const rq: Array<{ ctx: number[]; key: number[]; x: number[] }> = [];
    const ra: number[] = [];
    for (let k = 0; k < 14; k++) {
      const x = sampleX();
      rq.push({ ctx: sampleCtx(0.2), key: sampleKey(), x });
      ra.push(dot(w, x) + b);
    }
    domainRuleQueries.push(rq);
    domainRuleAnswers.push(ra);

    if (shifted) {
      for (let k = 0; k < 12; k++) {
        const x = sampleX();
        shiftedDomainQueries.push({ domainIdx: d, ctx: sampleCtx(0.2), key: sampleKey(), x });
        shiftedDomainAnswers.push(dot(wShift, x) + bShift);
      }
    }
  }

  // Zero-shot semantic transfer (novel unseen blended context)
  const transferQueries: Array<{ ctx: number[]; key: number[]; x: number[] }> = [];
  const transferAnswers: number[] = [];
  for (let k = 0; k < 16; k++) {
    const x = sampleX();
    transferQueries.push({
      ctx: Array.from({ length: ctxDim }, () => sampleNormal(rng, 0, 0.55)),
      key: sampleKey(),
      x,
    });
    transferAnswers.push(dot(sharedW, x) + sharedB);
  }

  // Single-step procedural execution probes (16 valid + 8 out-of-precondition failure probes)
  const procQueries: Array<{ opDesc: number[]; z: number; v: number }> = [];
  const procAnswers: Array<{ out: number; valid: boolean }> = [];
  for (let d = 0; d < numDomains; d++) {
    const op = hiddenOps[d];
    for (let k = 0; k < 6; k++) {
      const v = clamp(sampleNormal(rng, 0, 0.85), -1.7, 1.7);
      const wantValid = k < 4;
      const z = wantValid
        ? op.minZ + 0.2 + rng() * (op.maxZ - op.minZ - 0.4)
        : k === 4
        ? op.minZ - (0.65 + rng() * 0.7)
        : op.maxZ + (0.65 + rng() * 0.7);
      procQueries.push({
        opDesc: op.desc.map((c) => c + sampleNormal(rng, 0, 0.06)),
        z,
        v,
      });
      procAnswers.push(evalHiddenOp(op, z, v));
    }
  }

  // Challenge 1B: 2 genuinely NOVEL operator induction tasks (hiddenOps[4], hiddenOps[5])
  const novelOpTasks: NovelOpTask[] = [];
  const novelOpAnswers: number[][] = [];
  for (let ni = 0; ni < 2; ni++) {
    const op = hiddenOps[4 + ni];
    const demos: Array<{ z: number; v: number; out: number; valid: boolean }> = [];
    for (let k = 0; k < 12; k++) {
      const z = clamp(sampleNormal(rng, 0, 1.05), -2.0, 2.0);
      const v = clamp(sampleNormal(rng, 0, 0.95), -1.8, 1.8);
      const res = evalHiddenOp(op, z, v);
      demos.push({ z, v, out: res.out + sampleNormal(rng, 0, 0.025), valid: res.valid });
    }
    const tq: Array<{ z: number; v: number }> = [];
    const ta: number[] = [];
    for (let k = 0; k < 10; k++) {
      const z = clamp(sampleNormal(rng, 0, 1.15), -2.1, 2.1);
      const v = clamp(sampleNormal(rng, 0, 1.0), -1.9, 1.9);
      tq.push({ z, v });
      ta.push(evalHiddenOp(op, z, v).out);
    }
    novelOpTasks.push({
      taskId: `novel-op-${ni}`,
      opDesc: [...op.desc],
      fewShotDemos: demos,
      testQueries: tq,
    });
    novelOpAnswers.push(ta);
  }

  // Challenge 3: Deep Skill Composition (Depths 2, 3, 4, 5 + combinations including novel ops!)
  const deepCompQueries: DeepCompQuery[] = [];
  const deepCompAnswers: Array<{ out: number; valid: boolean }> = [];
  const depths: Array<2 | 3 | 4 | 5> = [2, 3, 4, 5];
  for (const depth of depths) {
    for (let i = 0; i < 6; i++) {
      const domIdx = i % numDomains;
      const includeNovel = i >= 4; // 2 of 6 probes at EVERY depth include a newly induced novel op!
      const seq: number[] = [];
      for (let step = 0; step < depth; step++) {
        if (includeNovel && step === depth - 1) {
          seq.push(4 + (i % 2));
        } else {
          seq.push((domIdx + step * 3 + (i % 2)) % numDomains);
        }
      }
      const x = Array.from({ length: featDim }, () => sampleNormal(rng, 0, 0.48));
      const v = clamp(sampleNormal(rng, 0, 0.75), -1.4, 1.4);
      const ctx = ctxCentroids[domIdx].map((c) => c + sampleNormal(rng, 0, 0.16));
      const key = sampleKey();
      const r = domainRules[domIdx];
      const wCurr = r.shifted ? r.wShift : r.w;
      const bCurr = r.shifted ? r.bShift : r.b;
      let z = clamp(dot(wCurr, x) + bCurr, -1.8, 1.8);
      let valid = true;
      for (const oi of seq) {
        const res = evalHiddenOp(hiddenOps[oi], z, v);
        if (!res.valid) {
          valid = false;
          break;
        }
        z = res.out;
      }
      deepCompQueries.push({
        depth,
        includesNovelOp: includeNovel,
        ctx,
        key,
        x,
        v,
        opDescs: seq.map((oi) => hiddenOps[oi].desc.map((c) => c + sampleNormal(rng, 0, 0.05))),
      });
      deepCompAnswers.push({ out: valid ? z : 0, valid });
    }
  }

  // Held-out novel combinations (unseen blended context + unseen 3-step chain incl. novel op)
  const heldOutQueries: DeepCompQuery[] = [];
  const heldOutAnswers: Array<{ out: number; valid: boolean }> = [];
  for (let i = 0; i < 12; i++) {
    const seq = [i % 4, (i + 2) % 4, 4 + (i % 2)];
    const x = Array.from({ length: featDim }, () => sampleNormal(rng, 0, 0.5));
    const v = clamp(sampleNormal(rng, 0, 0.75), -1.4, 1.4);
    const ctx = Array.from({ length: ctxDim }, () => sampleNormal(rng, 0, 0.5));
    let z = clamp(dot(sharedW, x) + sharedB, -1.8, 1.8);
    let valid = true;
    for (const oi of seq) {
      const res = evalHiddenOp(hiddenOps[oi], z, v);
      if (!res.valid) {
        valid = false;
        break;
      }
      z = res.out;
    }
    heldOutQueries.push({
      depth: 3,
      includesNovelOp: true,
      ctx,
      key: sampleKey(),
      x,
      v,
      opDescs: seq.map((oi) => hiddenOps[oi].desc.map((c) => c + sampleNormal(rng, 0, 0.05))),
    });
    heldOutAnswers.push({ out: valid ? z : 0, valid });
  }

  // Challenge 4: Dynamic Causal SCM (Z -> X -> Y, Z -> Y Simpson-style confounder + invariant W -> U)
  const betaXY_p1 = 1.65 + rng() * 0.4;
  const betaXY_p2 = -(1.45 + rng() * 0.4); // Genuine causal rule flip!
  const betaZY = 2.8;
  const betaZX = -0.9;
  const interceptY = 0.6;
  const betaWU = 1.35; // Unaffected invariant law across both phases!
  const interceptU = -0.4;

  const sampleCausalObs = (phase: 1 | 2, n: number, tsStart: number): CausalSample[] => {
    const beta = phase === 1 ? betaXY_p1 : betaXY_p2;
    return Array.from({ length: n }, (_, k) => {
      const z = sampleNormal(rng, 0, 1.0);
      const x = betaZX * z + sampleNormal(rng, 0, 0.55);
      const y = beta * x + betaZY * z + interceptY + sampleNormal(rng, 0, 0.14);
      const w = sampleNormal(rng, 0, 1.0);
      const u = betaWU * w + interceptU + sampleNormal(rng, 0, 0.1);
      return { z, x, y, w, u, isInterventional: false, timestamp: tsStart + k };
    });
  };
  const causalPhase1Obs = sampleCausalObs(1, 28, 500);
  const causalPhase2Obs = sampleCausalObs(2, 14, 12000);

  const intRng = createRng((seed + domainShift) * 97 + 7);
  const performIntervention = (phase: 1 | 2, xVal: number) => {
    const beta = phase === 1 ? betaXY_p1 : betaXY_p2;
    const z = sampleNormal(intRng, 0, 1.0); // Confounder uncoupled from do(X)
    const y = beta * xVal + betaZY * z + interceptY + sampleNormal(intRng, 0, 0.12);
    const w = sampleNormal(intRng, 0, 1.0);
    const u = betaWU * w + interceptU + sampleNormal(intRng, 0, 0.08);
    return { x: xVal, y, w, u };
  };

  const causalIntQueries = Array.from({ length: 12 }, (_, k) => ({ xDo: -2.2 + (k / 11) * 4.4 }));
  const causalIntAnswers = causalIntQueries.map((q) => betaXY_p2 * q.xDo + interceptY);

  const counterfactualQueries: Array<{ xObs: number; yObs: number; zObs: number; xCf: number }> = [];
  const counterfactualAnswers: number[] = [];
  for (let k = 0; k < 12; k++) {
    const zObs = sampleNormal(rng, 0, 1.0);
    const epsY = sampleNormal(rng, 0, 0.12);
    const xObs = betaZX * zObs + sampleNormal(rng, 0, 0.5);
    const yObs = betaXY_p2 * xObs + betaZY * zObs + interceptY + epsY;
    const xCf = xObs + (k % 2 === 0 ? 1.8 : -1.8);
    // Exact Pearl abduction-action-prediction counterfactual: Y_{xCf} = yObs + betaXY_p2 * (xCf - xObs)
    counterfactualQueries.push({ xObs, yObs, zObs, xCf });
    counterfactualAnswers.push(yObs + betaXY_p2 * (xCf - xObs));
  }

  const invariantQueries = Array.from({ length: 10 }, (_, k) => ({ w: -2.0 + (k / 9) * 4.0 }));
  const invariantAnswers = invariantQueries.map((q) => betaWU * q.w + interceptU);

  // Challenge 2: Contradiction resolution (explicitly tests NOT blindly trusting newest!)
  const contradictionQueries: ContradictionQuery[] = [];
  const contradictionAnswers: Array<'A' | 'B'> = [];
  for (let k = 0; k < 16; k++) {
    const d = k % numDomains;
    const r = domainRules[d];
    const wCurr = r.shifted ? r.wShift : r.w;
    const bCurr = r.shifted ? r.bShift : r.b;
    const x = sampleX();
    const ctx = ctxCentroids[d].map((c) => c + sampleNormal(rng, 0, 0.18));
    const trueY = dot(wCurr, x) + bCurr;
    const goodY = trueY + sampleNormal(rng, 0, 0.12);
    const badY = trueY + (k % 2 === 0 ? 1 : -1) * (3.2 + rng() * 1.4);
    const goodSrc = k % 2 === 0 ? 'src_alpha' : 'src_beta';
    const badSrc = k % 2 === 0 ? 'src_epsilon' : 'src_delta';
    const goodIsA = k % 2 === 0;
    // Deliberately make the BAD source have a NEWER timestamp 75% of the time!
    const badIsNewer = k % 4 !== 0;
    const tOld = 15000 + k * 10;
    const tNew = tOld + 5;
    contradictionQueries.push({
      ctx,
      key: sampleKey(),
      x,
      claimA: goodIsA
        ? { sourceId: goodSrc, y: goodY, timestamp: badIsNewer ? tOld : tNew }
        : { sourceId: badSrc, y: badY, timestamp: badIsNewer ? tNew : tOld },
      claimB: goodIsA
        ? { sourceId: badSrc, y: badY, timestamp: badIsNewer ? tNew : tOld }
        : { sourceId: goodSrc, y: goodY, timestamp: badIsNewer ? tOld : tNew },
    });
    contradictionAnswers.push(goodIsA ? 'A' : 'B');
  }

  return {
    sourceIds,
    domainStreams,
    causalPhase1Obs,
    causalPhase2Obs,
    performIntervention,
    queries: {
      domainRuleQueries,
      episodicQueries,
      transferQueries,
      procQueries,
      novelOpTasks,
      deepCompQueries,
      heldOutQueries,
      causalIntQueries,
      counterfactualQueries,
      invariantQueries,
      contradictionQueries,
      shiftedDomainQueries,
    },
    scoreDomainRulePreds: (domainIdx: number, preds: number[]) => {
      const ans = domainRuleAnswers[domainIdx];
      const mse = avg(ans.map((y, i) => ((preds[i] ?? 0) - y) ** 2));
      return mseToAcc(mse, 0.45);
    },
    evaluate: (sub) => {
      const domainAccs = domainRuleAnswers.map((ans, d) =>
        mseToAcc(avg(ans.map((y, i) => ((sub.domainRulePreds[d]?.[i] ?? 0) - y) ** 2)), 0.45)
      );
      const semanticDiscovery = avg(domainAccs);
      const episodicRecall = mseToAcc(
        avg(episodicAnswers.map((y, i) => ((sub.episodicPreds[i] ?? 0) - y) ** 2)),
        0.38
      );
      const semanticTransfer = mseToAcc(
        avg(transferAnswers.map((y, i) => ((sub.transferPreds[i] ?? 0) - y) ** 2)),
        0.45
      );

      // Procedural execution + failure detection + metacognitive calibration
      const procScores: number[] = [];
      const failHits: number[] = [];
      const calErrs: number[] = [];
      for (let i = 0; i < procAnswers.length; i++) {
        const gt = procAnswers[i];
        const pr = sub.procPreds[i] ?? { out: 0, valid: true, confidence: 0.5 };
        if (!gt.valid) {
          const hit = pr.valid ? 0 : 100;
          procScores.push(hit);
          failHits.push(hit);
          calErrs.push(Math.abs(clamp(pr.confidence, 0, 1) - (hit / 100)));
        } else {
          const sc = pr.valid ? mseToAcc((pr.out - gt.out) ** 2, 0.5) : 0;
          procScores.push(sc);
          calErrs.push(Math.abs(clamp(pr.confidence, 0, 1) - (sc / 100)));
        }
      }
      const proceduralExecution = avg(procScores);
      const failureDetection = avg(failHits);

      // Novel operator induction (Challenge 1B)
      const novelScores = novelOpAnswers.map((ans, ni) =>
        mseToAcc(avg(ans.map((y, k) => ((sub.novelOpPreds[ni]?.[k] ?? 0) - y) ** 2)), 0.5)
      );
      const novelOperatorInduction = avg(novelScores);

      // Deep skill composition by depth (Challenge 3)
      const byDepth: Record<2 | 3 | 4 | 5, number[]> = { 2: [], 3: [], 4: [], 5: [] };
      const withNovel: number[] = [];
      for (let i = 0; i < deepCompQueries.length; i++) {
        const q = deepCompQueries[i];
        const gt = deepCompAnswers[i];
        const pr = sub.deepCompPreds[i] ?? { out: 0, valid: true, confidence: 0.5 };
        const sc = !gt.valid
          ? pr.valid
            ? 0
            : 100
          : pr.valid
          ? mseToAcc((pr.out - gt.out) ** 2, 0.35)
          : 0;
        byDepth[q.depth].push(sc);
        if (q.includesNovelOp) withNovel.push(sc);
        calErrs.push(Math.abs(clamp(pr.confidence, 0, 1) - sc / 100));
      }
      const depth2 = avg(byDepth[2]);
      const depth3 = avg(byDepth[3]);
      const depth4 = avg(byDepth[4]);
      const depth5 = avg(byDepth[5]);
      const skillComposition = avg([depth2, depth3, depth4, depth5]);
      const compWithNovelOp = avg(withNovel);

      const heldOutScores = heldOutAnswers.map((gt, i) => {
        const pr = sub.heldOutPreds[i] ?? { out: 0, valid: true };
        if (!gt.valid) return pr.valid ? 0 : 100;
        return pr.valid ? mseToAcc((pr.out - gt.out) ** 2, 0.35) : 0;
      });
      const heldOutGeneralization = avg(heldOutScores);

      // Causal intervention, counterfactual, and unaffected invariant retention (Challenge 4)
      const causalInterventionAcc = mseToAcc(
        avg(causalIntAnswers.map((y, i) => ((sub.causalIntPreds[i] ?? 0) - y) ** 2)),
        0.35
      );
      const counterfactualAcc = mseToAcc(
        avg(counterfactualAnswers.map((y, i) => ((sub.counterfactualPreds[i] ?? 0) - y) ** 2)),
        0.35
      );
      const invariantRetentionAcc = mseToAcc(
        avg(invariantAnswers.map((y, i) => ((sub.invariantPreds[i] ?? 0) - y) ** 2)),
        0.45
      );

      // Rule-shift adaptation
      const shiftedAcc = mseToAcc(
        avg(shiftedDomainAnswers.map((y, i) => ((sub.shiftedDomainPreds[i] ?? 0) - y) ** 2)),
        0.45
      );
      const ruleShiftAdaptation = 0.7 * shiftedAcc + 0.3 * invariantRetentionAcc;

      // Source reliability calibration: 100 * (1 - MAE(estimated, true))
      const relMae = avg(
        sourceIds.map((sid) => {
          const est = clamp(sub.estimatedReliabilities[sid] ?? 0.5, 0, 1);
          return Math.abs(est - hiddenReliabilities[sid]);
        })
      );
      const sourceReliabilityCalibration = clamp(100 * (1 - relMae), 0, 100);

      // Contradiction resolution accuracy (%)
      const contradictionResolution = avg(
        contradictionAnswers.map((ans, i) => (sub.contradictionChoices[i] === ans ? 100 : 0))
      );

      // Metacognitive calibration score: 100 * (1 - ECE_proxy)
      const metacognitiveCalibration = clamp(100 * (1 - avg(calErrs)), 0, 100);

      return {
        domainAccs,
        episodicRecall,
        semanticDiscovery,
        semanticTransfer,
        proceduralExecution,
        novelOperatorInduction,
        skillComposition,
        depth2,
        depth3,
        depth4,
        depth5,
        compWithNovelOp,
        heldOutGeneralization,
        causalInterventionAcc,
        counterfactualAcc,
        invariantRetentionAcc,
        ruleShiftAdaptation,
        sourceReliabilityCalibration,
        contradictionResolution,
        metacognitiveCalibration,
        failureDetection,
      };
    },
  };
}
