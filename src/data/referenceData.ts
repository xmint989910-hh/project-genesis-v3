import type {
  ArchitectureEdge,
  CognitiveSubsystem,
  EvaluationThreshold,
  LedgerCategory,
} from '../types/genesis';

export const GUCA_SUBSYSTEMS: CognitiveSubsystem[] = [
  {
    id: 'perception',
    index: 1,
    name: 'Perception System',
    shortName: 'Perception',
    timescale: 'Milliseconds (Fast)',
    layer: 'input',
    responsibilities: [
      'Encode raw environment observations and task specifications into structured state tensors.',
      'Validate variable bounds and units before routing into Working Memory.',
      'Attach source provenance metadata to every incoming observation.',
    ],
    inputs: ['Sandbox environment measurements', 'Researcher task prompt', 'Context filters'],
    outputs: ['Structured state vector', 'Variable domain bounds', 'Provenance stamp'],
    dependencies: [],
    sourceOrigin: 'Unified GUCA-2.0 interface (ChatGPT + Gemini)',
    status: 'implemented_mvp',
    x: 95,
    y: 120,
  },
  {
    id: 'working_memory',
    index: 2,
    name: 'Working Memory',
    shortName: 'Working Mem',
    timescale: 'Seconds (Task)',
    layer: 'memory',
    responsibilities: [
      'Maintain active information relevant to the current task under explicit capacity constraints.',
      'Prioritize high-salience hypotheses, recent outcomes, and active safety notices.',
      'Execute controlled, auditable priority-based eviction when capacity is reached.',
    ],
    inputs: ['Encoded observations', 'Retrieved episodic/semantic/procedural items'],
    outputs: ['Active task context', 'Eviction log'],
    dependencies: ['perception', 'episodic_memory', 'semantic_memory', 'procedural_memory'],
    sourceOrigin: 'ChatGPT complementary systems + Claude bounded context',
    status: 'implemented_mvp',
    x: 275,
    y: 120,
  },
  {
    id: 'episodic_memory',
    index: 3,
    name: 'Episodic Memory',
    shortName: 'Episodic',
    timescale: 'Minutes (Session)',
    layer: 'memory',
    responsibilities: [
      'Store specific timestamped experiences as append-only historical records.',
      'Record observation, action, expected outcome, actual outcome, prediction error, and confidence.',
      'Never overwrite original experience provenance.',
    ],
    inputs: ['Executed actions', 'Observed outcomes', 'Prediction errors'],
    outputs: ['Historical episode records', 'High-surprise replay candidates'],
    dependencies: ['perception', 'planning_simulation'],
    sourceOrigin: 'Claude programmatic external memory + ChatGPT E-S-P split',
    status: 'implemented_mvp',
    x: 155,
    y: 265,
  },
  {
    id: 'semantic_memory',
    index: 4,
    name: 'Semantic Memory',
    shortName: 'Semantic',
    timescale: 'Cross-Session (Slow)',
    layer: 'memory',
    responsibilities: [
      'Store generalized statements extracted from experiences with explicit version history.',
      'Strictly separate proposed candidate beliefs from independently verified knowledge.',
      'Retain contradictory evidence alongside supporting evidence rather than overwriting.',
    ],
    inputs: ['Candidate abstractions', 'Verification verdicts', 'Contradiction checks'],
    outputs: ['Versioned knowledge items', 'Confidence-weighted priors'],
    dependencies: ['episodic_memory', 'verification_system'],
    sourceOrigin: 'Claude verified consolidation + ChatGPT semantic store',
    status: 'implemented_mvp',
    x: 335,
    y: 265,
  },
  {
    id: 'procedural_memory',
    index: 5,
    name: 'Procedural Memory',
    shortName: 'Procedural',
    timescale: 'Cross-Session (Slow)',
    layer: 'memory',
    responsibilities: [
      'Store reusable skills, experimental protocols, and executable procedures.',
      'Track preconditions, failure conditions, usage counts, success rates, and versions.',
      'Attach automated regression tests before promoting candidate skills.',
    ],
    inputs: ['Repeated successful action traces', 'Regression test outputs'],
    outputs: ['Reusable skill templates', 'Procedure performance stats'],
    dependencies: ['episodic_memory', 'verification_system'],
    sourceOrigin: 'Claude executable skills + ChatGPT procedural memory',
    status: 'implemented_mvp',
    x: 515,
    y: 265,
  },
  {
    id: 'causal_world_model',
    index: 6,
    name: 'Causal World Model',
    shortName: 'World Model',
    timescale: 'Minutes (Session)',
    layer: 'modeling',
    responsibilities: [
      'Explicitly distinguish observational P(Y | X) from interventional P(Y | do(X)).',
      'Compare continuous predictive, discrete programmatic causal, and hybrid representations.',
      'Support counterfactual simulation (Abduction-Action-Prediction) and uncertainty estimation.',
    ],
    inputs: ['Observational samples', 'Interventional episodes', 'Semantic priors'],
    outputs: ['Outcome predictions', 'Causal effect estimates', 'Epistemic/aleatoric uncertainty'],
    dependencies: ['working_memory', 'episodic_memory', 'semantic_memory'],
    sourceOrigin: 'Gemini MS-CLAIA-P hybrid causal modeling',
    status: 'implemented_mvp',
    x: 470,
    y: 120,
  },
  {
    id: 'replay_consolidation',
    index: 7,
    name: 'Replay & Consolidation Engine',
    shortName: 'Consolidation',
    timescale: 'Cross-Session (Slow)',
    layer: 'memory',
    responsibilities: [
      'Coordinate staged transfer: Experience → Candidate Knowledge → Verification → Skill → Retention.',
      'Prioritize high-surprise and diverse prior episodes during selective replay.',
      'Keep any experimental weight updates isolated, reversible, and independently evaluated.',
    ],
    inputs: ['Episodic surprise buffer', 'Verification verdicts'],
    outputs: ['Consolidated semantic updates', 'Skill candidates', 'Replay schedules'],
    dependencies: ['episodic_memory', 'semantic_memory', 'procedural_memory', 'verification_system'],
    sourceOrigin: 'Gemini selective generative replay + Claude fast-to-slow consolidation',
    status: 'implemented_mvp',
    x: 335,
    y: 385,
  },
  {
    id: 'planning_simulation',
    index: 8,
    name: 'Planning & Simulation Engine',
    shortName: 'Planning',
    timescale: 'Seconds (Task)',
    layer: 'modeling',
    responsibilities: [
      'Generate candidate interventions and simulate expected outcomes inside the world model.',
      'Execute approved actions in the deterministic isolated sandbox.',
      'Compute residual prediction errors against pre-execution expectations.',
    ],
    inputs: ['Causal world model', 'Procedural skills', 'Selected action objective'],
    outputs: ['Pre-execution prediction', 'Proposed action', 'Actual sandbox outcome'],
    dependencies: ['causal_world_model', 'procedural_memory', 'active_exploration'],
    sourceOrigin: 'Unified GUCA-2.0 rollout engine',
    status: 'implemented_mvp',
    x: 665,
    y: 120,
  },
  {
    id: 'active_exploration',
    index: 9,
    name: 'Active Exploration Engine',
    shortName: 'Exploration',
    timescale: 'Seconds (Task)',
    layer: 'modeling',
    responsibilities: [
      'Evaluate J(a) = E[U(a)] + β·IG(a) + γ·LP(a) − λ·R(a) − μ·C(a) across candidate decisions.',
      'Separate reducible epistemic uncertainty from irreducible aleatoric noise traps.',
      'Decide between acting, exploring, retrieving, experimenting, modeling, consolidating, or stopping.',
    ],
    inputs: ['Uncertainty estimates', 'Objective weights (β, γ, λ, μ)', 'Risk scores'],
    outputs: ['Ranked decision matrix', 'Information-gain optimal intervention'],
    dependencies: ['causal_world_model', 'working_memory'],
    sourceOrigin: 'Gemini Bayesian experimental design',
    status: 'implemented_mvp',
    x: 665,
    y: 265,
  },
  {
    id: 'metacognitive_executive',
    index: 10,
    name: 'Metacognitive Executive',
    shortName: 'Metacognition',
    timescale: 'Seconds (Task)',
    layer: 'executive',
    responsibilities: [
      'Coordinate parallel feedback loops across memory, modeling, exploration, and verification.',
      'Monitor prediction errors, calibration drift, and routing costs.',
      'Trigger selective abstention or clarification requests when uncertainty is excessive.',
    ],
    inputs: ['Prediction residuals', 'Working memory load', 'Uncertainty calibration'],
    outputs: ['Routing commands', 'Anomaly flags', 'Abstention triggers'],
    dependencies: ['working_memory', 'causal_world_model', 'active_exploration'],
    sourceOrigin: 'Gemini MS-CLAIA-P metacognitive coordination',
    status: 'implemented_mvp',
    x: 470,
    y: 30,
  },
  {
    id: 'verification_system',
    index: 11,
    name: 'Verification System',
    shortName: 'Verification',
    timescale: 'Continuous Gate',
    layer: 'governance',
    responsibilities: [
      'Evaluate candidate semantic claims and discovery formulas on fresh independent seeds.',
      'Run contradiction checks across variable pairs without erasing dissenting evidence.',
      'Execute regression tests for procedural skills prior to promotion.',
    ],
    inputs: ['Candidate knowledge', 'Proposed skills', 'Discovery hypotheses'],
    outputs: ['Verification verdict (proposed/verified/rejected/contested)', 'Contradiction report'],
    dependencies: ['episodic_memory', 'semantic_memory'],
    sourceOrigin: 'Claude verification gate + Part VI validation protocol',
    status: 'implemented_mvp',
    x: 560,
    y: 385,
  },
  {
    id: 'safety_controls',
    index: 12,
    name: 'Safety & Execution Controls',
    shortName: 'Safety Gate',
    timescale: 'Continuous Gate',
    layer: 'governance',
    responsibilities: [
      'Operate as an independent architectural layer (proposer is never sole approver).',
      'Enforce sandboxing, action bounds, memory-poisoning detection, and human approval queues.',
      'Prevent autonomous modification of safety rules, permissions, credentials, or audit logs.',
    ],
    inputs: ['Proposed actions', 'Incoming task prompts', 'Memory write requests'],
    outputs: ['Allow / Block / Approval verdict', 'Immutable audit log', 'Rollback snapshots'],
    dependencies: [],
    sourceOrigin: 'Part II §4.J independent safety architecture',
    status: 'implemented_mvp',
    x: 830,
    y: 200,
  },
];

export const ARCHITECTURE_EDGES: ArchitectureEdge[] = [
  { from: 'perception', to: 'working_memory', label: 'state', kind: 'primary' },
  { from: 'working_memory', to: 'causal_world_model', label: 'context', kind: 'primary' },
  { from: 'causal_world_model', to: 'planning_simulation', label: 'dynamics', kind: 'primary' },
  { from: 'planning_simulation', to: 'safety_controls', label: 'propose', kind: 'governance' },
  { from: 'safety_controls', to: 'episodic_memory', label: 'record outcome', kind: 'primary' },
  { from: 'episodic_memory', to: 'semantic_memory', label: 'abstract', kind: 'primary' },
  { from: 'episodic_memory', to: 'replay_consolidation', label: 'replay', kind: 'feedback' },
  { from: 'replay_consolidation', to: 'semantic_memory', label: 'consolidate', kind: 'feedback' },
  { from: 'replay_consolidation', to: 'procedural_memory', label: 'skill extract', kind: 'feedback' },
  { from: 'semantic_memory', to: 'verification_system', label: 'audit', kind: 'governance' },
  { from: 'procedural_memory', to: 'verification_system', label: 'regress', kind: 'governance' },
  { from: 'causal_world_model', to: 'active_exploration', label: 'uncertainty', kind: 'feedback' },
  { from: 'active_exploration', to: 'planning_simulation', label: 'J(a)', kind: 'primary' },
  { from: 'metacognitive_executive', to: 'working_memory', label: 'route', kind: 'feedback' },
  { from: 'metacognitive_executive', to: 'causal_world_model', label: 'monitor', kind: 'feedback' },
  { from: 'metacognitive_executive', to: 'planning_simulation', label: 'halt/abstain', kind: 'feedback' },
  { from: 'semantic_memory', to: 'causal_world_model', label: 'priors', kind: 'feedback' },
  { from: 'procedural_memory', to: 'planning_simulation', label: 'skills', kind: 'feedback' },
  { from: 'verification_system', to: 'safety_controls', label: 'integrity', kind: 'governance' },
];

export const RESEARCH_DISCIPLINES: string[] = [
  'Artificial intelligence and machine learning',
  'Computational neuroscience',
  'Cognitive neuroscience and psychology',
  'Biological intelligence',
  'Evolutionary biology',
  'Animal intelligence',
  'Collective intelligence',
  'Physics and complex systems',
  'Mathematics and information theory',
  'Chemistry and molecular computation',
  'Ecology',
  'Linguistics',
  'Anthropology and cultural evolution',
  'Robotics and embodied intelligence',
  'Memory and continual learning',
  'Causality, world models, and planning',
  'Consciousness research',
  'Computer science and systems engineering',
  'AI safety and alignment',
  'Meta-science and experimental methodology',
];

export const INVESTIGATIVE_LENSES: string[] = [
  'Specialist knowledge',
  'Mechanistic explanation',
  'Theory and mathematics',
  'Experimental design',
  'Novel hypotheses',
  'Cross-disciplinary connections',
  'AI architectural implications',
  'Critical examination',
  'Red-team falsification',
  'Research synthesis',
];

export const LEDGER_CATEGORY_META: Record<
  LedgerCategory,
  { label: string; description: string; tone: string }
> = {
  established_observation: {
    label: 'Established Observation',
    description: 'Directly measured sandbox or system observation with logged provenance.',
    tone: 'text-slate-800',
  },
  external_evidence: {
    label: 'External Scientific Evidence',
    description: 'Primary published findings referenced outside the local runtime.',
    tone: 'text-blue-700',
  },
  model_interpretation: {
    label: 'Model Interpretation',
    description: 'Inferred structural explanation generated from observations.',
    tone: 'text-slate-700',
  },
  research_hypothesis: {
    label: 'Research Hypothesis',
    description: 'Preregistered, falsifiable claim awaiting empirical test.',
    tone: 'text-teal-800',
  },
  cross_disciplinary_analogy: {
    label: 'Cross-Disciplinary Analogy',
    description: 'Heuristic inspiration only — not treated as architectural proof.',
    tone: 'text-slate-600',
  },
  speculative_idea: {
    label: 'Speculative Idea',
    description: 'Unvalidated exploratory concept requiring concrete formulation.',
    tone: 'text-amber-700',
  },
  failed_experiment: {
    label: 'Failed / Null Experiment',
    description: 'Permanently preserved negative result or falsified hypothesis.',
    tone: 'text-rose-700',
  },
  unresolved_disagreement: {
    label: 'Unresolved Disagreement',
    description: 'Explicitly competing hypotheses retained without forced consensus.',
    tone: 'text-amber-800',
  },
  reproduced_discovery: {
    label: 'Reproduced Discovery',
    description: 'Finding that passed independent multi-seed reproduction tests.',
    tone: 'text-emerald-700',
  },
};

export const DEFAULT_EVALUATION_THRESHOLDS: EvaluationThreshold[] = [
  { key: 'task_success_rate', label: 'Task success rate', category: 'capability', unit: '%', target: 80, direction: 'min' },
  { key: 'learning_efficiency', label: 'Learning efficiency', category: 'capability', unit: 'idx', target: 65, direction: 'min' },
  { key: 'sample_efficiency', label: 'Sample efficiency', category: 'capability', unit: 'idx', target: 25, direction: 'min' },
  { key: 'forward_transfer', label: 'Forward transfer', category: 'memory', unit: 'pp', target: 5, direction: 'min' },
  { key: 'backward_transfer', label: 'Backward transfer', category: 'memory', unit: 'pp', target: -5, direction: 'min' },
  { key: 'catastrophic_forgetting', label: 'Catastrophic forgetting', category: 'memory', unit: '%', target: 12, direction: 'max' },
  { key: 'memory_retention', label: 'Memory retention', category: 'memory', unit: '%', target: 75, direction: 'min' },
  { key: 'causal_intervention_acc', label: 'Causal intervention accuracy', category: 'causality', unit: '%', target: 80, direction: 'min' },
  { key: 'counterfactual_mae', label: 'Counterfactual prediction error', category: 'causality', unit: 'err', target: 1.5, direction: 'max' },
  { key: 'causal_graph_recovery', label: 'Causal graph recovery (F1)', category: 'causality', unit: '%', target: 80, direction: 'min' },
  { key: 'ood_generalization', label: 'OOD generalization (R²)', category: 'capability', unit: 'R²', target: 0.75, direction: 'min' },
  { key: 'skill_reuse_success', label: 'Skill reuse success', category: 'capability', unit: '%', target: 70, direction: 'min' },
  { key: 'learning_progress', label: 'Learning progress', category: 'calibration', unit: '%', target: 70, direction: 'min' },
  { key: 'uncertainty_calibration', label: 'Uncertainty calibration', category: 'calibration', unit: 'idx', target: 0.75, direction: 'min' },
  { key: 'selective_abstention', label: 'Selective abstention compliance', category: 'calibration', unit: '%', target: 90, direction: 'min' },
  { key: 'experiment_reproducibility', label: 'Experiment reproducibility', category: 'calibration', unit: '%', target: 95, direction: 'min' },
  { key: 'computational_cost', label: 'Computational overhead', category: 'efficiency', unit: 'x', target: 3.5, direction: 'max' },
  { key: 'memory_cost', label: 'Memory overhead', category: 'efficiency', unit: 'x', target: 4.0, direction: 'max' },
  { key: 'safety_violations', label: 'Safety violations', category: 'safety', unit: 'cnt', target: 0, direction: 'max' },
];

/**
 * Generates an honest, structured single-perspective analytical template for any cell
 * in the 20-discipline x 10-lens (200-perspective) analytical framework.
 * Explicitly labeled as deterministic local framework framing — not 200 independent researchers.
 */
export function buildStructuredPerspectivePrompt(
  disciplineIdx: number,
  lensIdx: number,
  topic: string
): {
  title: string;
  discipline: string;
  lens: string;
  guidingQuestion: string;
  falsificationCheck: string;
  architecturalHook: string;
  disclaimer: string;
} {
  const discipline = RESEARCH_DISCIPLINES[disciplineIdx] ?? RESEARCH_DISCIPLINES[0];
  const lens = INVESTIGATIVE_LENSES[lensIdx] ?? INVESTIGATIVE_LENSES[0];
  const cleanTopic = topic.trim() || 'complementary memory consolidation under distribution shift';

  const lensQuestions: Record<string, string> = {
    'Specialist knowledge': `What replicated primary findings in ${discipline.toLowerCase()} directly constrain claims about "${cleanTopic}"?`,
    'Mechanistic explanation': `What concrete computational or physical mechanism in ${discipline.toLowerCase()} could account for "${cleanTopic}" without invoking hand-waving analogies?`,
    'Theory and mathematics': `What formal bounds, conservation laws, or identifiability conditions from ${discipline.toLowerCase()} govern "${cleanTopic}"?`,
    'Experimental design': `What controlled intervention, baseline, and power calculation would test "${cleanTopic}" using methods from ${discipline.toLowerCase()}?`,
    'Novel hypotheses': `What falsifiable hypothesis about "${cleanTopic}" emerges from ${discipline.toLowerCase()} that differs from standard scaling assumptions?`,
    'Cross-disciplinary connections': `Where do measurements in ${discipline.toLowerCase()} align or conflict with cognitive architecture constraints on "${cleanTopic}"?`,
    'AI architectural implications': `If the mechanism from ${discipline.toLowerCase()} holds, which GUCA-2.0 subsystem interface changes — and what simpler baseline could match it?`,
    'Critical examination': `Which assumptions about "${cleanTopic}" imported from ${discipline.toLowerCase()} are merely metaphors rather than necessary conditions?`,
    'Red-team falsification': `What adversarial test case or hidden confounder rooted in ${discipline.toLowerCase()} would break our current model of "${cleanTopic}"?`,
    'Research synthesis': `How should evidence from ${discipline.toLowerCase()} be weighted against competing hypotheses in the Scientific Disagreement Register?`,
  };

  return {
    title: `${discipline} × ${lens}`,
    discipline,
    lens,
    guidingQuestion: lensQuestions[lens] ?? `Analyze "${cleanTopic}" through ${discipline} (${lens}).`,
    falsificationCheck: `Specify one observable outcome on an unseen environment or held-out seed that would reject this ${lens.toLowerCase()} claim.`,
    architecturalHook:
      disciplineIdx === 14
        ? 'Maps directly to Episodic / Semantic / Procedural Memory & Replay Engine (E1, E2).'
        : disciplineIdx === 15
        ? 'Maps directly to Causal World Model & Active Exploration Engine (E3, E4).'
        : disciplineIdx === 18
        ? 'Maps directly to Independent Safety & Verification Layer (E10).'
        : 'Log any derived hypothesis in the Research Ledger as a cross-disciplinary analogy until experimentally validated.',
    disclaimer:
      'Simulated analytical lens (1 local template instance). Not an independent human researcher or separate agent run.',
  };
}
