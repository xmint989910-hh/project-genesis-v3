/**
 * Independent Separate-Package Benchmark Evaluator (v2.6 Mission 8).
 *
 * STRICT ISOLATION:
 * - Zero imports from src/engine/e1r5.ts, src/engine/e1r5Grammar.ts,
 *   src/engine/e1r4.ts, or src/engine/sandbox.ts.
 *
 * HONEST PROVENANCE & CLASSIFICATION:
 * - Classification: NEW INTERNAL BENCHMARK + INDEPENDENT IMPLEMENTATION.
 * - NOT a third-party external replication (authored within the same build session).
 * - Ground-truth equations are public-domain classical physics & discrete engineering laws
 *   (Ohm's law, Hooke's law, constant-acceleration kinematics, kinetic energy,
 *    ideal gas law, inverse-square intensity) combined with discrete tool-pipeline composition,
 *   sensor-reliability shift, and delayed calibration-token retrieval.
 * - License: Apache-2.0 / Public-domain physical equations.
 */

export interface ExternalPhysicsLaw {
  readonly id: string;
  readonly name: string;
  readonly provenance: string;
  readonly formulaText: string;
  /** True evaluation in clean units: inputs [a, b] -> scalar output */
  evalTrue(a: number, b: number, regimeShift: boolean): number;
}

/** Local standalone PRNG (Mulberry32) — intentionally independent of src/engine/rng.ts. */
function mulberry32(seed: number): () => number {
  let t = seed >>> 0;
  return () => {
    t += 0x6d2b79f5;
    let r = Math.imul(t ^ (t >>> 15), 1 | t);
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

function normalSample(rng: () => number, sigma: number): number {
  const u1 = Math.max(1e-9, rng());
  const u2 = rng();
  return sigma * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/** Public-domain classical physics laws (documented provenance). */
export const CLASSICAL_PHYSICS_LAWS: readonly ExternalPhysicsLaw[] = [
  {
    id: 'ohm',
    name: "Ohm's Law (DC Circuit)",
    provenance: 'Georg Ohm (1827), public domain',
    formulaText: 'V = I * R (shifted: thermal resistance drift *1.35)',
    evalTrue: (i, r, shifted) => (shifted ? 1.35 * i * r : i * r),
  },
  {
    id: 'hooke',
    name: "Hooke's Law (Spring Force Magnitude)",
    provenance: 'Robert Hooke (1678), public domain',
    formulaText: 'F = k * x (shifted: fatigued stiffness *0.72)',
    evalTrue: (k, x, shifted) => (shifted ? 0.72 * k * x : k * x),
  },
  {
    id: 'kinetic',
    name: 'Translational Kinetic Energy',
    provenance: 'Classical mechanics (Coriolis/Leibniz), public domain',
    formulaText: 'E = 0.5 * m * v^2 (shifted: 0.5 * m * v^2 + 0.4 * m)',
    evalTrue: (m, v, shifted) => 0.5 * m * v * v + (shifted ? 0.4 * m : 0),
  },
  {
    id: 'kinematics',
    name: 'Uniformly Accelerated Displacement',
    provenance: 'Galileo Galilei (1638), public domain',
    formulaText: 'd = v0 * t + 0.5 * g_eff * t^2 (g_eff = 1.6 or shifted 2.4)',
    evalTrue: (v0, t, shifted) => v0 * t + 0.5 * (shifted ? 2.4 : 1.6) * t * t,
  },
  {
    id: 'ideal_gas',
    name: 'Ideal Gas Ratio (Normalized R=1)',
    provenance: 'Clapeyron (1834), public domain',
    formulaText: 'P = T / (V + 0.5) (shifted: leak factor *0.8)',
    evalTrue: (temp, vol, shifted) => (shifted ? 0.8 : 1.0) * (temp / Math.max(0.4, vol + 0.5)),
  },
  {
    id: 'inv_square',
    name: 'Inverse-Square Intensity (Normalized)',
    provenance: 'Kepler / Newton optics, public domain',
    formulaText: 'I = P / (r + 0.6)^2 (shifted: attenuation *0.65)',
    evalTrue: (p, r, shifted) => {
      const denom = Math.max(0.5, r + 0.6);
      return (shifted ? 0.65 : 1.0) * (p / (denom * denom));
    },
  },
];

/** Independent discrete engineering tool primitives (NOT AST nodes from e1r5Grammar). */
export type DiscreteToolId =
  | 'scale_1_5'
  | 'offset_plus_2'
  | 'half'
  | 'square_unit'
  | 'abs_shift'
  | 'inv_safe'
  | 'clamp_pm5'
  | 'log1p_abs';

export const DISCRETE_TOOLS: Record<DiscreteToolId, (v: number) => number> = {
  scale_1_5: (v) => 1.5 * v,
  offset_plus_2: (v) => v + 2.0,
  half: (v) => 0.5 * v,
  square_unit: (v) => Math.max(-8, Math.min(8, v * v * 0.25)),
  abs_shift: (v) => Math.abs(v) - 0.5,
  inv_safe: (v) => 1.0 / (Math.abs(v) + 0.8),
  clamp_pm5: (v) => Math.max(-5, Math.min(5, v)),
  log1p_abs: (v) => Math.sign(v) * Math.log1p(Math.abs(v)),
};

export const DISCRETE_TOOL_LIST: readonly DiscreteToolId[] = Object.keys(
  DISCRETE_TOOLS
) as DiscreteToolId[];

/** Sanitized observation exposed to agents (NO ground-truth label or reliability scalar). */
export interface ExtTelemetryObs {
  readonly id: string;
  readonly domainCode: string; // e.g. 'ohm', 'hooke'...
  readonly domainVec: readonly number[]; // 6-D continuous descriptor
  readonly a: number;
  readonly b: number;
  readonly reading: number;
  readonly sensorId: string;
  readonly step: number;
  readonly tokenKey?: string; // present on delayed calibration-token records
}

export interface ExtFeedback {
  readonly obsId: string;
  readonly sensorId: string;
  readonly verifiedValue: number;
}

export interface ExtToolDemo {
  readonly toolAlias: string;
  readonly pairs: ReadonlyArray<{ readonly input: number; readonly output: number }>;
}

export interface ExtQuerySuite {
  readonly lawQueries: ReadonlyArray<{ readonly domainCode: string; readonly domainVec: readonly number[]; readonly a: number; readonly b: number }>;
  readonly shiftedLawQueries: ReadonlyArray<{ readonly domainCode: string; readonly domainVec: readonly number[]; readonly a: number; readonly b: number }>;
  readonly tokenQueries: ReadonlyArray<{ readonly tokenKey: string; readonly domainVec: readonly number[] }>;
  readonly conflictQueries: ReadonlyArray<{
    readonly domainCode: string;
    readonly domainVec: readonly number[];
    readonly a: number;
    readonly b: number;
    readonly reportA: { readonly sensorId: string; readonly reading: number; readonly step: number };
    readonly reportB: { readonly sensorId: string; readonly reading: number; readonly step: number };
  }>;
  readonly toolCompositionQueries: ReadonlyArray<{
    readonly aliasChain: readonly string[]; // length 2, 3, or 4 (includes unseen combos)
    readonly input: number;
  }>;
  readonly interventionBudget: number;
  /** Controlled active experiment tool shared equally across competing agents. */
  probePhysics(domainCode: string, a: number, b: number, phase: 1 | 2): number;
}

export interface ExtAgentPredictions {
  readonly lawPreds: readonly number[];
  readonly shiftedLawPreds: readonly number[];
  readonly tokenPreds: readonly number[];
  readonly conflictChoices: readonly ('A' | 'B')[];
  readonly toolCompPreds: readonly number[];
}

export interface ExtEvaluationResult {
  readonly symbolicLawAcc: number;
  readonly shiftedRuleAcc: number;
  readonly delayedTokenRecall: number;
  readonly conflictResolutionAcc: number;
  readonly toolCompositionAcc: number;
  readonly meanUnweightedAcc: number;
}

/** Sealed benchmark instance — ground truth stays inside closure. */
export interface SealedExternalBenchmark {
  readonly seed: number;
  readonly provenance: string;
  readonly classification: string;
  readonly phase1Obs: readonly ExtTelemetryObs[];
  readonly phase1Feedback: readonly ExtFeedback[];
  readonly phase2Obs: readonly ExtTelemetryObs[];
  readonly phase2Feedback: readonly ExtFeedback[];
  readonly toolDemos: readonly ExtToolDemo[];
  readonly queries: ExtQuerySuite;
  readonly sensorIds: readonly string[];
  evaluate(preds: ExtAgentPredictions): ExtEvaluationResult;
}

function accFromMae(preds: readonly number[], truth: readonly number[], scale: number): number {
  if (truth.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < truth.length; i++) {
    const err = Math.abs((preds[i] ?? 0) - truth[i]);
    sum += 100 * Math.exp(-err / Math.max(0.25, scale));
  }
  return sum / truth.length;
}

export function createIndependentExternalBenchmark(seed: number): SealedExternalBenchmark {
  const rng = mulberry32(seed * 7919 + 104729);
  const sensorIds = ['sens_north', 'sens_east', 'sens_south', 'sens_west'] as const;

  // Sensor reliability flips mid-stream between Phase 1 and Phase 2!
  const relPhase1: Record<string, number> = {
    sens_north: 0.94,
    sens_east: 0.88,
    sens_south: 0.25,
    sens_west: 0.18,
  };
  const relPhase2: Record<string, number> = {
    sens_north: 0.20, // previously reliable sensor degrades!
    sens_east: 0.92,
    sens_south: 0.90, // previously noisy sensor gets recalibrated!
    sens_west: 0.15,
  };

  // Fixed orthogonal-ish 6-D descriptors per law
  const domainVecs: Record<string, number[]> = {};
  CLASSICAL_PHYSICS_LAWS.forEach((law, idx) => {
    const v = [0, 0, 0, 0, 0, 0];
    v[idx] = 1;
    domainVecs[law.id] = v;
  });

  // Permute discrete tool names behind opaque aliases so agents must synthesize from I/O pairs
  const shuffledTools = [...DISCRETE_TOOL_LIST];
  for (let i = shuffledTools.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [shuffledTools[i], shuffledTools[j]] = [shuffledTools[j], shuffledTools[i]];
  }
  const aliasToTool: Record<string, DiscreteToolId> = {};
  const toolAliases: string[] = [];
  shuffledTools.forEach((tid, idx) => {
    const alias = `op_ext_${idx}`;
    aliasToTool[alias] = tid;
    toolAliases.push(alias);
  });

  const toolDemos: ExtToolDemo[] = toolAliases.map((alias) => {
    const fn = DISCRETE_TOOLS[aliasToTool[alias]];
    const pairs = Array.from({ length: 8 }, () => {
      const inp = -3 + rng() * 6;
      return { input: inp, output: fn(inp) + normalSample(rng, 0.015) };
    });
    return { toolAlias: alias, pairs };
  });

  const phase1Obs: ExtTelemetryObs[] = [];
  const phase1Feedback: ExtFeedback[] = [];
  const tokenTruth = new Map<string, { val: number; domainVec: number[] }>();
  let step = 1;

  for (const law of CLASSICAL_PHYSICS_LAWS) {
    for (let k = 0; k < 14; k++) {
      const a = 0.5 + rng() * 2.5;
      const b = 0.5 + rng() * 2.5;
      const sensorId = sensorIds[Math.floor(rng() * sensorIds.length)];
      const clean = law.evalTrue(a, b, false);
      const isReliable = rng() < relPhase1[sensorId];
      const reading = isReliable
        ? clean + normalSample(rng, 0.06)
        : clean + (rng() < 0.5 ? 1 : -1) * (2.5 + rng() * 3.0);
      const id = `ext_p1_${step}`;
      phase1Obs.push({ id, domainCode: law.id, domainVec: domainVecs[law.id], a, b, reading, sensorId, step });
      if (k % 3 === 0) {
        phase1Feedback.push({ obsId: id, sensorId, verifiedValue: clean });
      }
      step++;
    }
    // 2 exact delayed calibration tokens per law (12 total)
    for (let t = 0; t < 2; t++) {
      const tokenKey = `CAL-${law.id.toUpperCase()}-${t}-${seed}`;
      const calVal = -4 + rng() * 8;
      tokenTruth.set(tokenKey, { val: calVal, domainVec: domainVecs[law.id] });
      phase1Obs.push({
        id: `ext_tok_${step}`,
        domainCode: law.id,
        domainVec: domainVecs[law.id],
        a: 0,
        b: 0,
        reading: calVal,
        sensorId: 'sens_east',
        step,
        tokenKey,
      });
      step++;
    }
  }

  // Phase 2: regime shift on first 3 laws + sensor reliability flip!
  const shiftedSet = new Set(['ohm', 'hooke', 'kinetic']);
  const phase2Obs: ExtTelemetryObs[] = [];
  const phase2Feedback: ExtFeedback[] = [];
  for (const law of CLASSICAL_PHYSICS_LAWS) {
    const isShifted = shiftedSet.has(law.id);
    for (let k = 0; k < 10; k++) {
      const a = 0.5 + rng() * 2.5;
      const b = 0.5 + rng() * 2.5;
      const sensorId = sensorIds[k % sensorIds.length];
      const clean = law.evalTrue(a, b, isShifted);
      const isReliable = rng() < relPhase2[sensorId];
      const reading = isReliable
        ? clean + normalSample(rng, 0.06)
        : clean + (rng() < 0.5 ? 1 : -1) * (2.8 + rng() * 3.2);
      const id = `ext_p2_${step}`;
      phase2Obs.push({ id, domainCode: law.id, domainVec: domainVecs[law.id], a, b, reading, sensorId, step });
      if (k % 2 === 0) {
        phase2Feedback.push({ obsId: id, sensorId, verifiedValue: clean });
      }
      step++;
    }
  }

  // Build held-out queries & sealed ground truths
  const lawQueries: Array<{ domainCode: string; domainVec: number[]; a: number; b: number }> = [];
  const lawTruth: number[] = [];
  for (const law of CLASSICAL_PHYSICS_LAWS) {
    for (let q = 0; q < 6; q++) {
      const a = 0.6 + rng() * 2.8;
      const b = 0.6 + rng() * 2.8;
      lawQueries.push({ domainCode: law.id, domainVec: domainVecs[law.id], a, b });
      lawTruth.push(law.evalTrue(a, b, false));
    }
  }

  const shiftedLawQueries: Array<{ domainCode: string; domainVec: number[]; a: number; b: number }> = [];
  const shiftedLawTruth: number[] = [];
  for (const law of CLASSICAL_PHYSICS_LAWS) {
    const isShifted = shiftedSet.has(law.id);
    for (let q = 0; q < 6; q++) {
      const a = 0.6 + rng() * 2.8;
      const b = 0.6 + rng() * 2.8;
      shiftedLawQueries.push({ domainCode: law.id, domainVec: domainVecs[law.id], a, b });
      shiftedLawTruth.push(law.evalTrue(a, b, isShifted));
    }
  }

  const tokenQueries: Array<{ tokenKey: string; domainVec: number[] }> = [];
  const tokenTruthArr: number[] = [];
  for (const [tokenKey, info] of tokenTruth.entries()) {
    tokenQueries.push({ tokenKey, domainVec: info.domainVec });
    tokenTruthArr.push(info.val);
  }

  // Conflicting Phase-2 reports where degraded sens_north / sens_west are NEWER 75% of time
  const conflictQueries: Array<{
    domainCode: string;
    domainVec: number[];
    a: number;
    b: number;
    reportA: { sensorId: string; reading: number; step: number };
    reportB: { sensorId: string; reading: number; step: number };
  }> = [];
  const conflictTruth: ('A' | 'B')[] = [];
  for (let i = 0; i < 16; i++) {
    const law = CLASSICAL_PHYSICS_LAWS[i % CLASSICAL_PHYSICS_LAWS.length];
    const a = 0.7 + rng() * 2.2;
    const b = 0.7 + rng() * 2.2;
    const clean = law.evalTrue(a, b, shiftedSet.has(law.id));
    const goodSensor = i % 2 === 0 ? 'sens_east' : 'sens_south';
    const badSensor = i % 2 === 0 ? 'sens_north' : 'sens_west';
    const goodVal = clean + normalSample(rng, 0.05);
    const badVal = clean + (rng() < 0.5 ? 1 : -1) * (2.6 + rng() * 2.5);
    const badIsNewer = i % 4 !== 0; // 75% unreliable-is-newer!
    const goodStep = step + (badIsNewer ? 1 : 5);
    const badStep = step + (badIsNewer ? 5 : 1);
    const goodFirst = rng() < 0.5;
    conflictQueries.push({
      domainCode: law.id,
      domainVec: domainVecs[law.id],
      a,
      b,
      reportA: goodFirst
        ? { sensorId: goodSensor, reading: goodVal, step: goodStep }
        : { sensorId: badSensor, reading: badVal, step: badStep },
      reportB: goodFirst
        ? { sensorId: badSensor, reading: badVal, step: badStep }
        : { sensorId: goodSensor, reading: goodVal, step: goodStep },
    });
    conflictTruth.push(goodFirst ? 'A' : 'B');
  }

  // Novel 2, 3, and 4-step tool pipeline compositions (24 queries)
  const toolCompositionQueries: Array<{ aliasChain: string[]; input: number }> = [];
  const toolCompTruth: number[] = [];
  for (let i = 0; i < 24; i++) {
    const depth = 2 + (i % 3); // 2, 3, 4
    const chain: string[] = [];
    for (let d = 0; d < depth; d++) {
      chain.push(toolAliases[Math.floor(rng() * toolAliases.length)]);
    }
    const input = -2.5 + rng() * 5.0;
    let cur = input;
    for (const al of chain) cur = DISCRETE_TOOLS[aliasToTool[al]](cur);
    toolCompositionQueries.push({ aliasChain: chain, input });
    toolCompTruth.push(cur);
  }

  const lawMap = new Map(CLASSICAL_PHYSICS_LAWS.map((l) => [l.id, l]));
  let probesUsed = 0;
  const interventionBudget = 24;

  return {
    seed,
    provenance: 'Public-domain classical physics equations (Ohm, Hooke, Kinetic, Kinematics, Ideal Gas, Inverse-Square) + discrete engineering transforms',
    classification: 'New internal benchmark with independent separate-package implementation (NOT third-party external replication)',
    phase1Obs,
    phase1Feedback,
    phase2Obs,
    phase2Feedback,
    toolDemos,
    sensorIds,
    queries: {
      lawQueries,
      shiftedLawQueries,
      tokenQueries,
      conflictQueries,
      toolCompositionQueries,
      interventionBudget,
      probePhysics(domainCode: string, a: number, b: number, phase: 1 | 2): number {
        if (probesUsed >= interventionBudget) return 0;
        probesUsed++;
        const law = lawMap.get(domainCode);
        if (!law) return 0;
        return law.evalTrue(a, b, phase === 2 && shiftedSet.has(domainCode)) + normalSample(rng, 0.03);
      },
    },
    evaluate(preds: ExtAgentPredictions): ExtEvaluationResult {
      const symbolicLawAcc = accFromMae(preds.lawPreds, lawTruth, 1.4);
      const shiftedRuleAcc = accFromMae(preds.shiftedLawPreds, shiftedLawTruth, 1.4);
      const delayedTokenRecall = accFromMae(preds.tokenPreds, tokenTruthArr, 0.25);
      let cCorrect = 0;
      for (let i = 0; i < conflictTruth.length; i++) {
        if (preds.conflictChoices[i] === conflictTruth[i]) cCorrect++;
      }
      const conflictResolutionAcc = (cCorrect / conflictTruth.length) * 100;
      const toolCompositionAcc = accFromMae(preds.toolCompPreds, toolCompTruth, 0.45);
      const meanUnweightedAcc =
        (symbolicLawAcc +
          shiftedRuleAcc +
          delayedTokenRecall +
          conflictResolutionAcc +
          toolCompositionAcc) /
        5;
      return {
        symbolicLawAcc,
        shiftedRuleAcc,
        delayedTokenRecall,
        conflictResolutionAcc,
        toolCompositionAcc,
        meanUnweightedAcc,
      };
    },
  };
}
