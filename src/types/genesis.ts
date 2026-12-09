export type ModuleId =
  | 'overview'
  | 'architecture'
  | 'agent'
  | 'memory'
  | 'world-model'
  | 'exploration'
  | 'experiments'
  | 'discovery'
  | 'disagreements'
  | 'ledger'
  | 'safety'
  | 'e1r7'
  | 'e1r8'
  | 'e1r9'
  | 'e1r10'
  | 'gemini-demo';

export type SubsystemId =
  | 'perception'
  | 'working_memory'
  | 'episodic_memory'
  | 'semantic_memory'
  | 'procedural_memory'
  | 'causal_world_model'
  | 'replay_consolidation'
  | 'planning_simulation'
  | 'active_exploration'
  | 'metacognitive_executive'
  | 'verification_system'
  | 'safety_controls';

export interface CognitiveSubsystem {
  id: SubsystemId;
  index: number;
  name: string;
  shortName: string;
  timescale: 'Milliseconds (Fast)' | 'Seconds (Task)' | 'Minutes (Session)' | 'Cross-Session (Slow)' | 'Continuous Gate';
  layer: 'input' | 'memory' | 'modeling' | 'executive' | 'governance';
  responsibilities: string[];
  inputs: string[];
  outputs: string[];
  dependencies: SubsystemId[];
  sourceOrigin: string;
  status: 'implemented_mvp' | 'experimental_interface';
  x: number;
  y: number;
}

export interface ArchitectureEdge {
  from: SubsystemId;
  to: SubsystemId;
  label: string;
  kind: 'primary' | 'feedback' | 'governance';
}

/* ---------------- Memory Systems ---------------- */

export interface EpisodicRecord {
  id: string;
  timestamp: string;
  cycleNumber: number;
  environmentId: EnvironmentId;
  context: string;
  observation: Record<string, number>;
  action: string;
  actionValue: number;
  expectedOutcome: number;
  actualOutcome: number;
  predictionError: number;
  confidence: number;
  provenance: 'sandbox_execution' | 'experiment_run' | 'baseline_seed';
  retrievalTags: string[];
  flaggedPoisoning?: boolean;
}

export type VerificationStatus = 'proposed' | 'verified' | 'rejected' | 'contested';

export interface SemanticVersion {
  version: number;
  timestamp: string;
  statement: string;
  confidence: number;
  status: VerificationStatus;
  reason: string;
}

export interface SemanticItem {
  id: string;
  statement: string;
  variableX?: string;
  variableY?: string;
  estimatedEffect?: number;
  relationType: 'observational' | 'causal_interventional' | 'procedural_rule' | 'theoretical_hypothesis';
  supportingEvidence: string[];
  contradictoryEvidence: string[];
  source: string;
  confidence: number;
  status: VerificationStatus;
  relatedConcepts: string[];
  version: number;
  history: SemanticVersion[];
  updatedAt: string;
}

export interface RegressionTestResult {
  id: string;
  description: string;
  passed: boolean;
  measuredError: number;
  tolerance: number;
  lastRunAt: string;
}

export interface ProceduralSkill {
  id: string;
  name: string;
  description: string;
  environmentId: EnvironmentId | 'general';
  preconditions: string[];
  executionProcedure: string[];
  expectedOutcome: string;
  failureConditions: string[];
  usageCount: number;
  successRate: number;
  avgError: number;
  version: number;
  regressionTests: RegressionTestResult[];
  status: 'candidate' | 'verified' | 'deprecated';
  createdAt: string;
}

export interface WorkingMemorySlot {
  id: string;
  label: string;
  kind: 'task' | 'observation' | 'retrieved_episode' | 'retrieved_belief' | 'hypothesis' | 'skill' | 'safety_note';
  content: string;
  priority: number; // 0..1
  addedAtCycle: number;
  sourceId?: string;
}

/* ---------------- Environments & World Models ---------------- */

export type EnvironmentId = 'thermal_valve' | 'catalytic_loop' | 'grid_router';

export interface CausalNode {
  id: string;
  label: string;
  role: 'confounder' | 'treatment' | 'mediator' | 'outcome' | 'noise_trap';
  unit: string;
  observed: boolean;
  x: number;
  y: number;
}

export interface CausalEdge {
  from: string;
  to: string;
  weight: number;
  description: string;
}

export interface SandboxEnvironment {
  id: EnvironmentId;
  name: string;
  domain: string;
  description: string;
  treatmentVar: string;
  outcomeVar: string;
  confounderVar: string;
  mediatorVar: string;
  treatmentRange: [number, number];
  safeActionLimit: [number, number];
  trueDirectEffect: number;
  trueIndirectEffect: number;
  trueTotalCausalEffect: number;
  confounderToX: number;
  confounderToY: number;
  aleatoricNoiseStd: number;
  nodes: CausalNode[];
  edges: CausalEdge[];
  equations: string[];
}

export interface WorldModelEvaluation {
  environmentId: EnvironmentId;
  modelApproach: 'continuous_predictive' | 'discrete_causal' | 'hybrid_neural_symbolic';
  sampleBudget: number;
  seed: number;
  estimatedSlopeObs: number;
  estimatedSlopeDo: number;
  trueCausalSlope: number;
  observationalMAE: number;
  interventionalMAE: number;
  counterfactualMAE: number;
  graphRecoveryF1: number;
  structuralHammingDistance: number;
  epistemicUncertainty: number;
  aleatoricUncertainty: number;
  confoundingBias: number;
}

/* ---------------- Exploration & Planning ---------------- */

export type AgentDecisionType =
  | 'act'
  | 'explore'
  | 'retrieve_memory'
  | 'conduct_experiment'
  | 'construct_model'
  | 'plan'
  | 'consolidate_knowledge'
  | 'request_information'
  | 'stop';

export type ExplorationStrategyId =
  | 'random'
  | 'reward_maximizing'
  | 'information_gain'
  | 'prediction_error'
  | 'learning_progress'
  | 'risk_aware';

export interface ObjectiveWeights {
  beta: number;   // IG weight
  gamma: number;  // LP weight
  lambda: number; // Risk weight
  mu: number;     // Compute/interaction cost weight
}

export interface CandidateActionScore {
  id: string;
  decisionType: AgentDecisionType;
  label: string;
  description: string;
  actionValue?: number;
  expectedUtility: number;
  informationGain: number;
  learningProgress: number;
  risk: number;
  cost: number;
  epistemicUncertainty: number;
  aleatoricUncertainty: number;
  totalScore: number;
  requiresApproval: boolean;
}

/* ---------------- Agent Research Cycle ---------------- */

export interface TraceStep {
  step: number;
  subsystem: SubsystemId;
  title: string;
  summary: string;
  artifact: Record<string, string | number | boolean>;
  status: 'completed' | 'blocked_for_approval' | 'warning';
}

export interface PendingApproval {
  id: string;
  createdAt: string;
  environmentId: EnvironmentId;
  taskPrompt: string;
  proposedAction: string;
  actionValue: number;
  riskScore: number;
  reason: string;
  expectedOutcome: number;
  hypothesis: string;
  status: 'pending' | 'approved' | 'rejected';
}

export interface AgentCycleResult {
  id: string;
  cycleNumber: number;
  timestamp: string;
  environmentId: EnvironmentId;
  taskPrompt: string;
  objective: string;
  selectedAction: string;
  actionValue: number;
  predictedOutcome: number;
  actualOutcome: number | null;
  predictionError: number | null;
  blockedBySafety: boolean;
  pendingApprovalId?: string;
  hypothesisGenerated: string;
  evictedSlots: string[];
  trace: TraceStep[];
  createdEpisodeId?: string;
  createdSemanticId?: string;
  updatedSkillId?: string;
  contradictionDetected?: string;
}

/* ---------------- Experiments ---------------- */

export type ExperimentId =
  | 'E1'
  | 'E2'
  | 'E3'
  | 'E4'
  | 'E5'
  | 'E6'
  | 'E7'
  | 'E8'
  | 'E9'
  | 'E10'
  | string;

export interface MetricSummary {
  mean: number;
  stdDev: number;
  ci95Low: number;
  ci95High: number;
  unit: string;
  higherIsBetter: boolean;
}

export type BudgetMode = 'matched_memory' | 'matched_compute' | 'unmatched_legacy' | 'joint_matched';
export type RoutingMode = 'shared_task_id' | 'blind_no_task_id';
export type TaskFamily = 'correlated_linear' | 'orthogonal_linear' | 'shifted_clusters';

export interface SeedExecutionTrace {
  seed: number;
  taskOrder: number[];
  retention: number;
  heldOut: number;
  forgetting: number;
  perTask: number[];
}

export interface PairwiseContrast {
  pair: string; // e.g. "D vs C"
  labelA: string;
  labelB: string;
  testType?: 'welch' | 'paired';
  diffMean: number; // labelA - labelB
  sdDiff?: number;
  ci95Low: number;
  ci95High: number;
  ci90Low?: number;
  ci90High?: number;
  cohensD: number; // Cohen's d (Welch) or d_z (paired)
  tStat: number;
  df: number;
  pValue: number;
  significantAfterBonferroni: boolean;
  tostMargin?: number;
  tostPValue?: number;
  equivalentWithinMargin?: boolean;
  holmAdjustedP?: number;
  holmSignificant?: boolean;
  threeWayClaim?: string;
  fourWayClaimCode?:
    | 'exceeds_sesoi'
    | 'different_overlaps_sesoi'
    | 'different_yet_equivalent'
    | 'equivalent_within_sesoi'
    | 'inconclusive';
  fourWayClaim?: string;
  exceedsSesoi?: boolean;
  minEffectPValue?: number;
}

export interface ConditionResult {
  conditionId: string;
  label: string;
  metrics: Record<string, MetricSummary>;
  curve?: Array<{ step: number; value: number }>;
  perTaskRetention?: number[]; // Mean accuracy (%) on each individual task family [T1..Tk]
  heldOutRetention?: MetricSummary; // Performance on unseen held-out task family
  actualStorageFloats?: number; // Total allocated mutable floats (weights + buffers + optimizer state)
  usableStorageFloats?: number; // Information-bearing prediction parameters (excluding optimizer state)
  optimizerStateFloats?: number; // Auxiliary optimizer state (e.g. Adam m, v moments)
  storageCapFloats?: number; // Configured capacity limit (floats)
  storageUtilizationPct?: number; // actualStorageFloats / storageCapFloats * 100
  actualComputeOps?: number; // Total measured gradient-update operations per seed (train + eval)
  trainComputeOps?: number;
  evalComputeOps?: number;
  optimizerFlopsOverhead?: number; // Extra per-step scalar FLOPs (e.g., Adam m/v/bias-corr/sqrt/div)
  resourceBreakdown?: ResourceBreakdown; // Full E1-R4 / audited compute & memory breakdown
  replayUpdatesApplied?: number; // Count of replay updates that actually modified evaluated weights
  routingAccuracyPct?: number; // % of test queries routed to true task
  routingEce?: number; // Expected Calibration Error of router confidence (0..1, lower is better)
  fallbackRatePct?: number; // % of queries falling back to shared semantic prototype
  seedTraces?: SeedExecutionTrace[]; // Individual seed results for full reproducibility
  effectSizeVsBaseline?: number; // Cohen's d on primary metric
  tStatVsBaseline?: number;
  pValueVsBaseline?: number;
  dfVsBaseline?: number;
  significantAfterBonferroni?: boolean;
}

export interface ResourceBreakdown {
  trainOps: number;
  indexingOps: number;
  retrievalOps: number;
  replayOps: number;
  maintenanceOps: number;
  communicationOps: number;
  optimizerOverheadOps: number;
  totalScalarFlops: number;
  usableFloats: number;
  indexOverheadFloats: number;
  optimizerStateFloats: number;
  totalAllocatedFloats: number;
  avgRetrievalLatencyUs: number;
}

export type E1R4OptimizerMode = 'sgd' | 'two_timescale' | 'adam';
export type E1R4Family = 'shared_relational' | 'disjoint_relational' | 'noisy_distractor';
export type E1R5Family = 'algebraic_shifted' | 'conditional_branching' | 'adversarial_sources';
export type E1R5BudgetTier = 'low' | 'medium' | 'high';

export interface DepthAccuracyRow {
  conditionId: string;
  label: string;
  depth2: number;
  depth3: number;
  depth4: number;
  depth5: number;
  withNovelOp: number;
}

export interface ParetoPoint {
  conditionId: string;
  label: string;
  tier: E1R5BudgetTier;
  capabilityPct: number;
  allocatedFloats: number;
  totalScalarFlops: number;
  retrievalLatencyUs: number;
  capabilityPerKFloat: number;
  capabilityPer10kFlop: number;
  paretoMemory: boolean;
  paretoCompute: boolean;
}

export interface CompetingHypothesisVerdict {
  id: 'H1' | 'H2' | 'H3';
  label: string;
  status: 'supported' | 'rejected' | 'mixed' | 'inconclusive';
  evidence: string;
}

export interface FactorialDecomposition {
  lrEffectMonolithic: number; // B - A
  lrEffectESP: number; // D - E
  archEffectTwoTimescale: number; // D - B
  archEffectUniform: number; // E - A
  interaction: number; // (D - B) - (E - A)
  equivalenceMarginPp: number;
  tunedOptimizerSummary?: string;
}

export interface ExperimentRun {
  runId: string;
  experimentId: ExperimentId;
  version: number;
  executedAt: string;
  seeds: number[];
  trialsPerSeed: number;
  computeBudget: number;
  budgetMode?: BudgetMode;
  routingMode?: RoutingMode;
  taskFamily?: TaskFamily;
  counterbalanced?: boolean;
  taskOrder?: number[];
  matchingNotes?: string;
  bonferroniAlpha: number;
  powerEstimate?: number; // Estimated statistical power (0..1) for primary contrast vs baseline
  minSeedsFor80Power?: number;
  pairwiseContrasts?: PairwiseContrast[];
  unpairedContrasts?: PairwiseContrast[];
  factorialSummary?: FactorialDecomposition;
  competingHypotheses?: CompetingHypothesisVerdict[];
  depthBreakdown?: DepthAccuracyRow[];
  paretoPoints?: ParetoPoint[];
  compositeEquation?: string;
  orderDesignLabel?: string;
  optimizerMode?: E1R4OptimizerMode;
  primaryMetricKey: string;
  primaryMetricLabel: string;
  conditions: ConditionResult[];
  hypothesisSupported: boolean | null; // null = inconclusive
  falsificationTriggered: boolean;
  conclusion: string;
  durationMs: number;
  integrityHash?: string;
  provenance?: {
    runId: string;
    sourceVersion: string;
    configHash: string;
    datasetHash: string;
    seedSet: number[];
    executedAt: string;
    delayedFeedbackVerified: boolean;
    executionEnvironment: string;
    integrityHash?: string;
  };
  fiveAxisProfiles?: Array<{
    conditionId: string;
    label: string;
    axes: Array<{
      axisId: 'episodic' | 'semantic' | 'procedural' | 'causal' | 'reliability';
      axisLabel: string;
      primaryEndpointLabel: string;
      primaryScore: number;
      unit: string;
      diagnostics: Array<{ label: string; value: number; unit: string }>;
    }>;
    descriptiveMacroAvg: number;
    safetyGateStatus: 'not_evaluated' | 'pass' | 'fail';
  }>;
  e1r7Data?: Record<string, unknown>;
  splitHashes?: {
    algorithmicHash: string;
    runtimeProfileHash: string;
    datasetProvenanceHash: string;
    configHash: string;
  };
  e1r8Data?: Record<string, unknown>;
  e1r9Data?: Record<string, unknown>;
  e1r10Data?: Record<string, unknown>;
  isSimulatedSandbox: true;
}

export interface ExperimentSpec {
  id: ExperimentId;
  code: string;
  title: string;
  phase: string;
  executable: boolean;
  frozen?: boolean;
  isReplicationOf?: string;
  status: 'preregistered' | 'completed' | 'planned_interface';
  researchQuestion: string;
  hypothesis: string;
  alternativeExplanations: string[];
  independentVariables: string[];
  dependentVariables: string[];
  controlledVariables: string[];
  baselines: string[];
  conditions: string[];
  datasetOrEnvironment: string;
  evaluationMetrics: string[];
  defaultSeeds: number[];
  defaultTrialsPerSeed: number;
  computeBudget: number;
  expectedResults: string;
  falsificationCriteria: string;
  linkedDisagreementIds: string[];
  runs: ExperimentRun[];
}

/* ---------------- Scientific Disagreements ---------------- */

export interface CompetingHypothesis {
  label: string; // e.g., "Hypothesis A"
  title: string;
  statement: string;
  supportingArguments: string[];
  originatingNote: string;
}

export interface DisagreementEvidence {
  id: string;
  timestamp: string;
  summary: string;
  supportsHypothesis: string; // "Hypothesis A" | "Hypothesis B" | "Inconclusive"
  sourceExperimentRunId?: string;
}

export interface ScientificDisagreement {
  id: string;
  number: number;
  title: string;
  summary: string;
  status: 'unresolved' | 'under_experiment' | 'contested';
  hypotheses: CompetingHypothesis[];
  missingEvidence: string[];
  experimentalPredictions: string[];
  falsificationCriteria: string;
  requiredExperiment: string;
  evidenceLog: DisagreementEvidence[];
}

/* ---------------- Research Ledger ---------------- */

export type LedgerCategory =
  | 'established_observation'
  | 'external_evidence'
  | 'model_interpretation'
  | 'research_hypothesis'
  | 'cross_disciplinary_analogy'
  | 'speculative_idea'
  | 'failed_experiment'
  | 'unresolved_disagreement'
  | 'reproduced_discovery';

export interface LedgerEntry {
  id: string;
  timestamp: string;
  category: LedgerCategory;
  title: string;
  summary: string;
  provenance: string;
  confidence: number | null;
  linkedExperimentId?: string;
  linkedRunId?: string;
  immutable: true;
}

/* ---------------- Discovery ---------------- */

export interface DiscoveryCandidate {
  id: string;
  timestamp: string;
  environmentId: EnvironmentId;
  anomalyDescription: string;
  competingHypotheses: string[];
  proposedFormula: string;
  trueFormulaHidden: string;
  trainR2: number;
  oodR2: number;
  reproductionRuns: number;
  reproductionPassed: boolean;
  status: 'candidate_idea' | 'rejected' | 'independently_reproduced';
  seed: number;
}

/* ---------------- Safety & Verification ---------------- */

export interface SafetyPolicy {
  sandboxedExecution: boolean;
  externalNetworkAccess: boolean; // locked false in MVP
  autonomousWeightUpdates: boolean;
  humanApprovalForConsequential: boolean;
  poisoningDetectionEnabled: boolean;
  contradictionCheckEnabled: boolean;
  maxActionMagnitude: number;
  maxWorkingMemorySlots: number;
  // Immutable safety control — cannot be modified autonomously
  allowSafetySelfModification: false;
}

export interface AuditLogEntry {
  id: string;
  timestamp: string;
  actor: 'agent' | 'researcher' | 'safety_layer' | 'experiment_runner';
  action: string;
  outcome: 'allowed' | 'blocked' | 'flagged' | 'approved' | 'rejected' | 'rolled_back';
  details: string;
}

export interface StateSnapshot {
  id: string;
  label: string;
  createdAt: string;
  episodicCount: number;
  semanticCount: number;
  proceduralCount: number;
  experimentRunCount: number;
  serializedState: string;
}

/* ---------------- Evaluation Thresholds (19 metrics) ---------------- */

export interface EvaluationThreshold {
  key: string;
  label: string;
  category: 'capability' | 'memory' | 'causality' | 'calibration' | 'efficiency' | 'safety';
  unit: string;
  target: number;
  direction: 'min' | 'max'; // min = value >= target, max = value <= target
}

/* ---------------- Root App State ---------------- */

export interface GenesisState {
  schemaVersion: number;
  cycleCount: number;
  episodicMemory: EpisodicRecord[];
  semanticMemory: SemanticItem[];
  proceduralMemory: ProceduralSkill[];
  workingMemory: WorkingMemorySlot[];
  agentHistory: AgentCycleResult[];
  pendingApprovals: PendingApproval[];
  experiments: ExperimentSpec[];
  disagreements: ScientificDisagreement[];
  ledger: LedgerEntry[];
  discoveries: DiscoveryCandidate[];
  worldModelEvaluations: WorldModelEvaluation[];
  objectiveWeights: ObjectiveWeights;
  safetyPolicy: SafetyPolicy;
  auditLog: AuditLogEntry[];
  snapshots: StateSnapshot[];
  evaluationThresholds: EvaluationThreshold[];
}
