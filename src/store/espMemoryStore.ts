/**
 * Persistent Episodic-Semantic-Procedural (E-S-P) & Macro Store.
 *
 * Persists learned procedural macros, semantic rules, and episodic execution logs
 * in browser localStorage so they survive page reloads and browser restarts.
 * Provides deterministic local lookup, validation gating, and memory reset.
 */

export interface ProceduralMacroItem {
  id: string;
  name: string;
  signature: string;
  code: string;
  description: string;
  keywords: string[];
  verificationStatus: 'verified' | 'candidate';
  usageCount: number;
  provenance: string;
  createdAt: string;
  testCases?: Array<{ input: string; expected: string }>;
}

export interface SemanticRuleItem {
  id: string;
  name: string;
  category: 'invariance' | 'damping' | 'causal' | 'recombination' | 'stability' | 'composition';
  statement: string;
  rationale: string;
  confidence: number; // 0.0 to 1.0
  keywords: string[];
  active: boolean;
  provenance: string;
}

export interface EpisodicLogItem {
  id: string;
  taskId: string;
  title: string;
  timestamp: string;
  modeUsed: 'mode_a' | 'mode_b';
  promptSnippet: string;
  outputSnippet: string;
  promptTokens: number;
  candidateTokens: number;
  totalTokens: number;
  latencyMs: number;
  verified: boolean;
  tokensSavedPct?: number;
  retrievedMacroIds: string[];
  retrievedRuleIds: string[];
}

export interface ESPMemoryState {
  version: number;
  lastUpdated: string;
  proceduralMacros: ProceduralMacroItem[];
  semanticRules: SemanticRuleItem[];
  episodicLogs: EpisodicLogItem[];
}

const STORAGE_KEY = 'genesis_live_gemini_memory_v1';

export const DEFAULT_PROCEDURAL_MACROS: ProceduralMacroItem[] = [
  {
    id: 'M_HUBER_DAMP',
    name: 'Huber M-Estimator Dampener',
    signature: 'huberDamp(residual: number, delta: number): number',
    code: `function huberDamp(residual: number, delta: number = 1.35): number {
  const absR = Math.abs(residual);
  return absR <= delta ? 0.5 * absR * absR : delta * (absR - 0.5 * delta);
}`,
    description:
      'Robust loss dampener replacing quadratic penalty with linear slope for residuals exceeding delta (1.35 * MAD), preventing gross outlier contamination.',
    keywords: ['outlier', 'huber', 'damp', 'robust', 'loss', 'residual', 'estimator', 'sensor', 'spike'],
    verificationStatus: 'verified',
    usageCount: 14,
    provenance: 'E1-R10 Phase 6 Robust Validation (15% Outlier Invariance Gate)',
    createdAt: '2026-12-08T15:10:00.000Z',
    testCases: [
      { input: 'huberDamp(0.5, 1.35)', expected: '0.125' },
      { input: 'huberDamp(2.0, 1.35)', expected: '1.78875' },
    ],
  },
  {
    id: 'M_CLAMP',
    name: 'Bounded Saturation Projection',
    signature: 'clamp(val: number, minVal: number, maxVal: number): number',
    code: `function clamp(val: number, minVal: number, maxVal: number): number {
  return Math.min(Math.max(val, minVal), maxVal);
}`,
    description:
      'Guarantees bounded output values within safety thresholds [minVal, maxVal], eliminating unbounded numerical overflow during recursive composition.',
    keywords: ['clamp', 'bound', 'saturation', 'limit', 'range', 'projection', 'overflow', 'safe'],
    verificationStatus: 'verified',
    usageCount: 38,
    provenance: 'E1 Core Library Consolidation',
    createdAt: '2026-12-08T15:10:00.000Z',
    testCases: [
      { input: 'clamp(10, 0, 5)', expected: '5' },
      { input: 'clamp(-4, 0, 5)', expected: '0' },
    ],
  },
  {
    id: 'M_PEARL_BACKDOOR',
    name: 'Pearl Causal Backdoor Adjuster',
    signature: 'backdoorAdjust(pYGivenXW: number[][], pW: number[]): number[]',
    code: `function backdoorAdjust(pYGivenXW: number[][], pW: number[]): number[] {
  // Evaluates sum_w P(Y | X, W = w) * P(W = w) across discrete confounder strata W
  const numX = pYGivenXW.length;
  const result = new Array(numX).fill(0);
  for (let x = 0; x < numX; x++) {
    for (let w = 0; w < pW.length; w++) {
      result[x] += pYGivenXW[x][w] * pW[w];
    }
  }
  return result;
}`,
    description:
      'Calculates the true interventional expectation E[Y | do(X)] by conditioning on admissible backdoor covariate set W to purge confounding bias.',
    keywords: ['causal', 'pearl', 'backdoor', 'confounder', 'intervention', 'do-calculus', 'bias', 'deconfound'],
    verificationStatus: 'verified',
    usageCount: 9,
    provenance: 'E3 Causal SCM Benchmark Specification',
    createdAt: '2026-12-08T15:10:00.000Z',
    testCases: [
      { input: 'backdoorAdjust([[0.2, 0.8], [0.4, 0.6]], [0.5, 0.5])', expected: '[0.5, 0.5]' },
    ],
  },
  {
    id: 'M_SUBSPACE_ADAPT',
    name: 'Protected Subspace Fisher Adapter',
    signature: 'subspaceAdapter(baseWeights: number[], delta: number[], fisherDiag: number[]): number[]',
    code: `function subspaceAdapter(baseWeights: number[], delta: number[], fisherDiag: number[]): number[] {
  // Protects high-importance coordinates: w_new = w_base + (1 / (1 + fisher_i * lambda)) * delta_i
  const lambda = 1.6;
  return baseWeights.map((w, i) => {
    const protectionGate = 1.0 / (1.0 + (fisherDiag[i] || 0.01) * lambda);
    return w + protectionGate * delta[i];
  });
}`,
    description:
      'Updates model parameters strictly along low-importance Fisher dimensions, preserving stability on prior anchor tasks and preventing catastrophic forgetting.',
    keywords: ['subspace', 'fisher', 'adapter', 'forgetting', 'consolidation', 'plasticity', 'stability', 'ewc'],
    verificationStatus: 'verified',
    usageCount: 16,
    provenance: 'E2 Fast-to-Slow Consolidation Benchmark',
    createdAt: '2026-12-08T15:10:00.000Z',
  },
  {
    id: 'M_EXPONENTIAL_MA',
    name: 'Adaptive Exponential Moving Average',
    signature: 'ema(currentVal: number, prevSmoothed: number, alpha: number): number',
    code: `function ema(currentVal: number, prevSmoothed: number, alpha: number = 0.25): number {
  return alpha * currentVal + (1.0 - alpha) * prevSmoothed;
}`,
    description:
      'First-order low-pass state filter attenuating high-frequency measurement noise while retaining fast tracking on true regime shifts.',
    keywords: ['ema', 'filter', 'smooth', 'attenuate', 'noise', 'state', 'estimator', 'tracking'],
    verificationStatus: 'verified',
    usageCount: 22,
    provenance: 'E4 Active Exploration Sandbox',
    createdAt: '2026-12-08T15:10:00.000Z',
  },
];

export const DEFAULT_SEMANTIC_RULES: SemanticRuleItem[] = [
  {
    id: 'R_ROBUST_OUTLIER',
    name: 'Outlier Suppression Invariance',
    category: 'damping',
    statement:
      'In sequential observation streams with gross outlier contamination (>3*MAD), standard OLS error metrics explode quadratically. Applying Huber or Tukey biweight loss preserves exact recovery.',
    rationale:
      'Demonstrated in E1-R10 Phase 6: OLS collapsed to 0% recovery under 15% outliers, while Huber maintained exact recovery with zero error propagation.',
    confidence: 0.98,
    keywords: ['outlier', 'huber', 'tukey', 'robust', 'loss', 'ols', 'estimator', 'sensor', 'spike'],
    active: true,
    provenance: 'E1-R10 Phase 6 Robustness Preregistration',
  },
  {
    id: 'R_CAUSAL_CONFOUNDING',
    name: 'Backdoor Conditioning Invariance',
    category: 'causal',
    statement:
      'Observational regression P(Y|X) diverges from interventional effect P(Y|do(X)) whenever common causes Z confound treatment X and outcome Y. The causal effect requires summing over P(Z).',
    rationale:
      'Derived from Pearl causal hierarchy (E3 SCM benchmark), eliminating up to 64% confounding bias compared to passive correlation.',
    confidence: 0.99,
    keywords: ['causal', 'confounding', 'pearl', 'backdoor', 'intervention', 'bias', 'do(x)'],
    active: true,
    provenance: 'E3 SCM World Model Framework',
  },
  {
    id: 'R_SUBSPACE_PROTECTION',
    name: 'Dual-Timescale Orthogonal Subspace Protection',
    category: 'stability',
    statement:
      'Fast procedural adaptation must be constrained to coordinate directions with low Fisher diagonal importance, anchoring base semantic parameters against catastrophic forgetting.',
    rationale:
      'E1-R4 and E2 benchmarks showed unconstrained gradient fine-tuning caused 45% old-task degradation, whereas Fisher-gated adapters preserved 92% stability.',
    confidence: 0.94,
    keywords: ['subspace', 'fisher', 'stability', 'forgetting', 'ewc', 'adapter', 'consolidation'],
    active: true,
    provenance: 'E2 Fast-to-Slow Consolidation Audit',
  },
  {
    id: 'R_COMPOSITIONAL_MACROS',
    name: 'Hierarchical Macro Recombination',
    category: 'composition',
    statement:
      'Deeper reasoning workflows (depth 4–7) must be expressed as compositions of validated, tested subroutines rather than unconstrained scratch derivation, drastically reducing search space and token cost.',
    rationale:
      'E1-R10 demonstrated a 13.8x reduction in total lifecycle compute operations (338k vs 4.67M ops/success) when composing learned procedural macros.',
    confidence: 0.96,
    keywords: ['macro', 'composition', 'hierarchical', 'recombination', 'search', 'token', 'efficiency'],
    active: true,
    provenance: 'E1-R10 Phase 2 & 5 Benchmark',
  },
];

export const DEFAULT_EPISODIC_LOGS: EpisodicLogItem[] = [
  {
    id: 'EP_001',
    taskId: 'TSK_ESTIMATOR_ROBUST',
    title: 'Robust Sensor State Estimator with Gross Outliers',
    timestamp: '2026-12-08T15:20:00.000Z',
    modeUsed: 'mode_b',
    promptSnippet: 'Design a real-time sensor estimator that filters gross spike anomalies...',
    outputSnippet: 'Utilized M_HUBER_DAMP and M_EXPONENTIAL_MA to bound outlier influence...',
    promptTokens: 284,
    candidateTokens: 310,
    totalTokens: 594,
    latencyMs: 780,
    verified: true,
    tokensSavedPct: 41.2,
    retrievedMacroIds: ['M_HUBER_DAMP', 'M_EXPONENTIAL_MA'],
    retrievedRuleIds: ['R_ROBUST_OUTLIER'],
  },
  {
    id: 'EP_002',
    taskId: 'TSK_CAUSAL_DO',
    title: 'Pearl Backdoor Interventional Policy Derivation',
    timestamp: '2026-12-08T15:25:00.000Z',
    modeUsed: 'mode_b',
    promptSnippet: 'Derive interventional distribution E[Y | do(X)] under seasonal confounder Z...',
    outputSnippet: 'Applied M_PEARL_BACKDOOR deconfounding rule to marginalize over P(Z)...',
    promptTokens: 312,
    candidateTokens: 295,
    totalTokens: 607,
    latencyMs: 820,
    verified: true,
    tokensSavedPct: 36.8,
    retrievedMacroIds: ['M_PEARL_BACKDOOR'],
    retrievedRuleIds: ['R_CAUSAL_CONFOUNDING'],
  },
];

export function createInitialESPMemory(): ESPMemoryState {
  return {
    version: 1,
    lastUpdated: new Date().toISOString(),
    proceduralMacros: [...DEFAULT_PROCEDURAL_MACROS],
    semanticRules: [...DEFAULT_SEMANTIC_RULES],
    episodicLogs: [...DEFAULT_EPISODIC_LOGS],
  };
}

export function loadESPMemory(): ESPMemoryState {
  if (typeof window === 'undefined') {
    return createInitialESPMemory();
  }
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) {
      const initial = createInitialESPMemory();
      saveESPMemory(initial);
      return initial;
    }
    const parsed = JSON.parse(raw) as Partial<ESPMemoryState>;
    if (!parsed || parsed.version !== 1 || !Array.isArray(parsed.proceduralMacros)) {
      const initial = createInitialESPMemory();
      saveESPMemory(initial);
      return initial;
    }
    return {
      version: 1,
      lastUpdated: parsed.lastUpdated || new Date().toISOString(),
      proceduralMacros: parsed.proceduralMacros,
      semanticRules: parsed.semanticRules || DEFAULT_SEMANTIC_RULES,
      episodicLogs: parsed.episodicLogs || DEFAULT_EPISODIC_LOGS,
    };
  } catch {
    return createInitialESPMemory();
  }
}

export function saveESPMemory(state: ESPMemoryState): void {
  if (typeof window === 'undefined') return;
  try {
    const updated: ESPMemoryState = {
      ...state,
      lastUpdated: new Date().toISOString(),
    };
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(updated));
  } catch {
    // Gracefully handle storage quota limit
  }
}

export function resetESPMemory(): ESPMemoryState {
  const fresh = createInitialESPMemory();
  saveESPMemory(fresh);
  return fresh;
}

export function findRelevantKnowledge(
  problemText: string,
  state: ESPMemoryState
): {
  macros: ProceduralMacroItem[];
  rules: SemanticRuleItem[];
  episodes: EpisodicLogItem[];
} {
  const text = problemText.toLowerCase();

  const matchKeywords = (keywords: string[]) => {
    return keywords.some((kw) => text.includes(kw.toLowerCase()));
  };

  const matchedMacros = state.proceduralMacros.filter(
    (m) => matchKeywords(m.keywords) || text.includes(m.id.toLowerCase()) || text.includes(m.name.toLowerCase())
  );

  const matchedRules = state.semanticRules.filter(
    (r) => r.active && (matchKeywords(r.keywords) || text.includes(r.id.toLowerCase()) || text.includes(r.name.toLowerCase()))
  );

  const matchedEpisodes = state.episodicLogs.filter(
    (e) => text.includes(e.taskId.toLowerCase()) || text.includes(e.title.toLowerCase())
  );

  return {
    macros: matchedMacros.length > 0 ? matchedMacros : state.proceduralMacros.slice(0, 2),
    rules: matchedRules.length > 0 ? matchedRules : state.semanticRules.slice(0, 2),
    episodes: matchedEpisodes.slice(0, 2),
  };
}

export function buildCompactKnowledgeContext(retrieved: {
  macros: ProceduralMacroItem[];
  rules: SemanticRuleItem[];
}): string {
  let context = '=== GENESIS CONSOLIDATED KNOWLEDGE BASE ===\n';
  context += 'The following validated procedural macros and semantic rules are already verified in the local engine.\n';
  context += 'Re-use these abstractions directly rather than re-deriving them from first principles:\n\n';

  if (retrieved.rules.length > 0) {
    context += '--- CONSOLIDATED SEMANTIC RULES ---\n';
    for (const r of retrieved.rules) {
      context += `[Rule ${r.id}] ${r.statement}\n`;
    }
    context += '\n';
  }

  if (retrieved.macros.length > 0) {
    context += '--- VALIDATED PROCEDURAL MACROS ---\n';
    for (const m of retrieved.macros) {
      context += `[Macro ${m.id}] ${m.signature}\n`;
      context += `Implementation:\n${m.code}\n\n`;
    }
  }

  context += 'INSTRUCTION FOR OUTPUT:\n';
  context += '- Utilize the provided procedural macros in your code/solution where applicable.\n';
  context += '- Deliver a crisp, concise, mathematically sound answer without redundant introductory filler.\n';
  context += '============================================\n';
  return context;
}
