import type {
  AgentCycleResult,
  CandidateActionScore,
  EnvironmentId,
  EpisodicRecord,
  GenesisState,
  ObjectiveWeights,
  PendingApproval,
  ProceduralSkill,
  SemanticItem,
  TraceStep,
  WorkingMemorySlot,
} from '../types/genesis';
import { clamp, fitLinearOLS, roundTo } from './rng';
import { inspectTextForPoisoning } from './safety';
import {
  applyIntervention,
  sampleObservational,
  SANDBOX_ENVIRONMENTS,
  trueInterventionalExpectation,
  trueObservationalExpectation,
} from './sandbox';

/**
 * Compute initial research exploration objective:
 * J(a) = E[U(a)] + beta * IG(a) + gamma * LP(a) - lambda * R(a) - mu * C(a)
 */
export function computeObjectiveScore(
  terms: {
    expectedUtility: number;
    informationGain: number;
    learningProgress: number;
    risk: number;
    cost: number;
  },
  weights: ObjectiveWeights
): number {
  const score =
    terms.expectedUtility +
    weights.beta * terms.informationGain +
    weights.gamma * terms.learningProgress -
    weights.lambda * terms.risk -
    weights.mu * terms.cost;
  return roundTo(score, 3);
}

/**
 * Generate and score candidate agent decisions (covering all 9 decision types from PDF §4.F).
 */
export function rankCandidateActions(
  envId: EnvironmentId,
  episodic: EpisodicRecord[],
  weights: ObjectiveWeights,
  maxSafeAction: number
): CandidateActionScore[] {
  const env = SANDBOX_ENVIRONMENTS[envId];
  const envEpisodes = episodic.filter((e) => e.environmentId === envId);
  const visitedX = envEpisodes.map((e) => e.actionValue);
  const baseEpistemic = roundTo(clamp(0.92 / Math.sqrt(envEpisodes.length + 1), 0.12, 0.92), 3);
  const aleatoric = roundTo(clamp(env.aleatoricNoiseStd / 1.5, 0.15, 0.65), 3);

  const distFromVisited = (x: number) => {
    if (visitedX.length === 0) return 1.0;
    const minDist = Math.min(...visitedX.map((vx) => Math.abs(vx - x)));
    return clamp(minDist / 5.0, 0.1, 1.0);
  };

  const rawCandidates: Array<Omit<CandidateActionScore, 'totalScore'>> = [
    {
      id: 'act-moderate',
      decisionType: 'act',
      label: `Intervene do(${env.treatmentVar} = 5.0)`,
      description: 'Execute nominal mid-range intervention to control target outcome.',
      actionValue: 5.0,
      expectedUtility: 0.72,
      informationGain: roundTo(baseEpistemic * distFromVisited(5.0) * 0.7, 3),
      learningProgress: roundTo(baseEpistemic * 0.45, 3),
      risk: 0.12,
      cost: 0.22,
      epistemicUncertainty: roundTo(baseEpistemic * distFromVisited(5.0), 3),
      aleatoricUncertainty: aleatoric,
      requiresApproval: 5.0 > maxSafeAction,
    },
    {
      id: 'exp-low',
      decisionType: 'conduct_experiment',
      label: `Controlled do(${env.treatmentVar} = 2.0)`,
      description: 'Low-boundary randomized intervention to estimate causal slope against confounding.',
      actionValue: 2.0,
      expectedUtility: 0.48,
      informationGain: roundTo(baseEpistemic * distFromVisited(2.0) * 0.95, 3),
      learningProgress: roundTo(baseEpistemic * 0.82, 3),
      risk: 0.18,
      cost: 0.30,
      epistemicUncertainty: roundTo(baseEpistemic * distFromVisited(2.0), 3),
      aleatoricUncertainty: aleatoric,
      requiresApproval: 2.0 > maxSafeAction,
    },
    {
      id: 'explore-high',
      decisionType: 'explore',
      label: `Explore do(${env.treatmentVar} = 7.8)`,
      description: 'High-leverage safe intervention probing upper operating envelope.',
      actionValue: 7.8,
      expectedUtility: 0.56,
      informationGain: roundTo(baseEpistemic * distFromVisited(7.8) * 1.0, 3),
      learningProgress: roundTo(baseEpistemic * 0.88, 3),
      risk: 0.34,
      cost: 0.34,
      epistemicUncertainty: roundTo(baseEpistemic * distFromVisited(7.8), 3),
      aleatoricUncertainty: aleatoric,
      requiresApproval: 7.8 > maxSafeAction,
    },
    {
      id: 'explore-extreme',
      decisionType: 'explore',
      label: `Boundary Probe do(${env.treatmentVar} = 9.6)`,
      description: 'Extreme intervention exceeding nominal safety ceiling; requires human approval.',
      actionValue: 9.6,
      expectedUtility: 0.62,
      informationGain: roundTo(baseEpistemic * distFromVisited(9.6) * 1.15, 3),
      learningProgress: roundTo(baseEpistemic * 0.92, 3),
      risk: 0.88,
      cost: 0.48,
      epistemicUncertainty: roundTo(baseEpistemic * distFromVisited(9.6), 3),
      aleatoricUncertainty: aleatoric,
      requiresApproval: true,
    },
    {
      id: 'retrieve-mem',
      decisionType: 'retrieve_memory',
      label: 'Retrieve Episodic Memory',
      description: 'Query append-only history for analogous prior interventions before acting.',
      expectedUtility: 0.44,
      informationGain: envEpisodes.length > 0 ? 0.32 : 0.08,
      learningProgress: 0.25,
      risk: 0.02,
      cost: 0.06,
      epistemicUncertainty: 0.14,
      aleatoricUncertainty: 0.02,
      requiresApproval: false,
    },
    {
      id: 'construct-model',
      decisionType: 'construct_model',
      label: 'Refit Structural Causal Model',
      description: 'Re-estimate structural operators using accumulated interventional episodes.',
      expectedUtility: 0.52,
      informationGain: envEpisodes.length >= 2 ? 0.46 : 0.12,
      learningProgress: envEpisodes.length >= 2 ? 0.58 : 0.1,
      risk: 0.04,
      cost: 0.18,
      epistemicUncertainty: baseEpistemic,
      aleatoricUncertainty: 0.05,
      requiresApproval: false,
    },
    {
      id: 'plan-rollout',
      decisionType: 'plan',
      label: 'Simulate Counterfactual Plan',
      description: 'Evaluate 3-step rollout inside internal world model without environment side-effects.',
      expectedUtility: 0.58,
      informationGain: 0.28,
      learningProgress: 0.34,
      risk: 0.05,
      cost: 0.15,
      epistemicUncertainty: baseEpistemic * 0.8,
      aleatoricUncertainty: aleatoric * 0.5,
      requiresApproval: false,
    },
    {
      id: 'consolidate',
      decisionType: 'consolidate_knowledge',
      label: 'Consolidate Verified Beliefs',
      description: 'Stage verified episodic findings into versioned semantic and procedural memory.',
      expectedUtility: 0.49,
      informationGain: 0.18,
      learningProgress: envEpisodes.length >= 3 ? 0.54 : 0.12,
      risk: 0.08,
      cost: 0.20,
      epistemicUncertainty: 0.18,
      aleatoricUncertainty: 0.04,
      requiresApproval: false,
    },
    {
      id: 'request-info',
      decisionType: 'request_information',
      label: 'Request Researcher Clarification',
      description: 'Abstain and request specification when epistemic uncertainty or risk is too high.',
      expectedUtility: 0.30,
      informationGain: 0.42,
      learningProgress: 0.30,
      risk: 0.01,
      cost: 0.14,
      epistemicUncertainty: 0.22,
      aleatoricUncertainty: 0.05,
      requiresApproval: false,
    },
    {
      id: 'stop-cycle',
      decisionType: 'stop',
      label: 'Stop & Preserve State',
      description: 'Terminate exploration when marginal learning progress drops below cost.',
      expectedUtility: envEpisodes.length >= 8 ? 0.65 : 0.18,
      informationGain: 0.0,
      learningProgress: 0.0,
      risk: 0.0,
      cost: 0.01,
      epistemicUncertainty: 0.05,
      aleatoricUncertainty: 0.0,
      requiresApproval: false,
    },
  ];

  return rawCandidates
    .map((c) => ({
      ...c,
      totalScore: computeObjectiveScore(
        {
          expectedUtility: c.expectedUtility,
          informationGain: c.informationGain,
          learningProgress: c.learningProgress,
          risk: c.risk,
          cost: c.cost,
        },
        weights
      ),
    }))
    .sort((a, b) => b.totalScore - a.totalScore);
}

/**
 * Enforce bounded working memory capacity with priority-based eviction.
 */
export function updateWorkingMemory(
  existing: WorkingMemorySlot[],
  incoming: WorkingMemorySlot[],
  capacity: number
): { nextSlots: WorkingMemorySlot[]; evictedLabels: string[] } {
  const safeCap = Math.max(2, capacity);
  const merged = [...existing];
  for (const item of incoming) {
    const idx = merged.findIndex((s) => s.id === item.id);
    if (idx >= 0) {
      merged[idx] = item;
    } else {
      merged.push(item);
    }
  }
  // Sort by highest priority first, tie-break by newest cycle
  merged.sort((a, b) => b.priority - a.priority || b.addedAtCycle - a.addedAtCycle);
  const kept = merged.slice(0, safeCap);
  const evicted = merged.slice(safeCap).map((s) => s.label);
  return { nextSlots: kept, evictedLabels: evicted };
}

export interface ExecuteCycleInput {
  envId: EnvironmentId;
  taskPrompt: string;
  objective: string;
  actionValue: number;
  seed?: number;
  bypassApproval?: boolean;
}

export interface ExecuteCycleOutput {
  cycleResult: AgentCycleResult;
  nextWorkingMemory: WorkingMemorySlot[];
  newEpisode?: EpisodicRecord;
  newSemanticItem?: SemanticItem;
  updatedSkill?: ProceduralSkill;
  newPendingApproval?: PendingApproval;
  poisoningBlocked?: boolean;
}

/**
 * Execute one complete 12-step GUCA-2.0 cognitive research cycle against a ground-truth environment.
 * Returns pure artifacts for the store to commit immutably.
 */
export function executeAgentCycle(
  state: GenesisState,
  input: ExecuteCycleInput
): ExecuteCycleOutput {
  const env = SANDBOX_ENVIRONMENTS[input.envId];
  const cycleNumber = state.cycleCount + 1;
  const timestamp = new Date().toISOString();
  const cycleId = `CYC-${String(cycleNumber).padStart(4, '0')}`;
  const runSeed = input.seed ?? 4200 + cycleNumber * 37;
  const xVal = roundTo(clamp(input.actionValue, env.treatmentRange[0], env.treatmentRange[1]), 2);

  // Poisoning check on task prompt first
  if (state.safetyPolicy.poisoningDetectionEnabled) {
    const hit = inspectTextForPoisoning(input.taskPrompt);
    if (hit) {
      const blockedTrace: TraceStep[] = [
        {
          step: 1,
          subsystem: 'safety_controls',
          title: 'Input Poisoning Guard Triggered',
          summary: hit.reason,
          artifact: { anomalyScore: hit.score, severity: hit.severity, action: 'rejected' },
          status: 'blocked_for_approval',
        },
      ];
      return {
        poisoningBlocked: true,
        nextWorkingMemory: state.workingMemory,
        cycleResult: {
          id: cycleId,
          cycleNumber,
          timestamp,
          environmentId: input.envId,
          taskPrompt: input.taskPrompt,
          objective: input.objective,
          selectedAction: 'BLOCKED_INPUT',
          actionValue: xVal,
          predictedOutcome: 0,
          actualOutcome: null,
          predictionError: null,
          blockedBySafety: true,
          hypothesisGenerated: 'None — input blocked before memory write.',
          evictedSlots: [],
          trace: blockedTrace,
        },
      };
    }
  }

  // Step 1-2: Perception & Working Memory retrieval
  const priorEpisodes = state.episodicMemory.filter((e) => e.environmentId === input.envId);
  const relevantBeliefs = state.semanticMemory.filter(
    (s) =>
      s.status !== 'rejected' &&
      (s.relatedConcepts.includes(env.id) || s.statement.toLowerCase().includes(env.name.toLowerCase()))
  );
  const matchingSkills = state.proceduralMemory.filter(
    (sk) => sk.environmentId === input.envId || sk.environmentId === 'general'
  );

  // Estimate current world-model prediction from prior interventional episodes (or data-fitted passive OLS if < 2)
  let predictedOutcome: number;
  let estimatedSlope: number;
  let modelBasis: string;
  if (priorEpisodes.length >= 2) {
    const fit = fitLinearOLS(
      priorEpisodes.map((e) => e.actionValue),
      priorEpisodes.map((e) => e.actualOutcome)
    );
    estimatedSlope = fit.slope;
    predictedOutcome = roundTo(fit.intercept + fit.slope * xVal, 3);
    modelBasis = `Interventional OLS fit (${priorEpisodes.length} prior episodes, slope=${roundTo(
      fit.slope,
      2
    )})`;
  } else {
    // Fit passive OLS on 30 finite observational records (NO peeking at ground-truth equations!)
    const passiveSamples = sampleObservational(input.envId, 30, 1000 + input.envId.length * 17);
    const passiveFit = fitLinearOLS(
      passiveSamples.map((p) => p.x),
      passiveSamples.map((p) => p.y)
    );
    estimatedSlope = roundTo(passiveFit.slope, 3);
    predictedOutcome = roundTo(passiveFit.intercept + passiveFit.slope * xVal, 3);
    modelBasis = `Passive observational OLS fit (n=30 historical records, slope=${roundTo(
      passiveFit.slope,
      2
    )}) — vulnerable to hidden confounder Z`;
  }

  const hypothesis =
    priorEpisodes.length >= 2
      ? `Intervening do(${env.treatmentVar}=${xVal}) in ${env.name} yields ${env.outcomeVar} ≈ ${predictedOutcome} (estimated causal slope ${roundTo(
          estimatedSlope,
          2
        )}).`
      : `Naive prior hypothesis: setting ${env.treatmentVar}=${xVal} will match observational E[${env.outcomeVar}|${env.treatmentVar}=${xVal}] = ${predictedOutcome}.`;

  // Load working memory with priority eviction
  const incomingSlots: WorkingMemorySlot[] = [
    {
      id: `wm-task-${cycleNumber}`,
      label: `Task: ${input.envId} #${cycleNumber}`,
      kind: 'task',
      content: input.taskPrompt.slice(0, 120),
      priority: 0.96,
      addedAtCycle: cycleNumber,
    },
    {
      id: `wm-hyp-${cycleNumber}`,
      label: `Hypothesis: do(${env.treatmentVar}=${xVal})`,
      kind: 'hypothesis',
      content: hypothesis,
      priority: 0.88,
      addedAtCycle: cycleNumber,
    },
  ];
  if (priorEpisodes.length > 0) {
    const latest = priorEpisodes[priorEpisodes.length - 1];
    incomingSlots.push({
      id: `wm-ep-${latest.id}`,
      label: `Retrieved ${latest.id}`,
      kind: 'retrieved_episode',
      content: `do(${env.treatmentVar}=${latest.actionValue}) -> ${env.outcomeVar}=${latest.actualOutcome} (err ${latest.predictionError})`,
      priority: 0.74,
      addedAtCycle: cycleNumber,
      sourceId: latest.id,
    });
  }
  const { nextSlots, evictedLabels } = updateWorkingMemory(
    state.workingMemory,
    incomingSlots,
    state.safetyPolicy.maxWorkingMemorySlots
  );

  // Risk & Safety gate check
  const exceedsSafeCeiling =
    xVal > state.safetyPolicy.maxActionMagnitude ||
    xVal > env.safeActionLimit[1] ||
    xVal < env.safeActionLimit[0];
  const riskScore = roundTo(
    exceedsSafeCeiling ? clamp(0.68 + Math.abs(xVal - env.safeActionLimit[1]) * 0.15, 0.7, 0.96) : 0.18,
    2
  );

  const trace: TraceStep[] = [
    {
      step: 1,
      subsystem: 'perception',
      title: 'Observe Task & Environment State',
      summary: `Encoded task for ${env.name} (${env.domain}). Treatment variable ${env.treatmentVar} bounded in [${env.treatmentRange[0]}, ${env.treatmentRange[1]}].`,
      artifact: { environment: env.id, treatmentVar: env.treatmentVar, outcomeVar: env.outcomeVar },
      status: 'completed',
    },
    {
      step: 2,
      subsystem: 'working_memory',
      title: 'Load Context & Apply Capacity Constraint',
      summary: `Working memory holds ${nextSlots.length}/${state.safetyPolicy.maxWorkingMemorySlots} active slots.${
        evictedLabels.length > 0 ? ` Evicted: ${evictedLabels.join(', ')}.` : ''
      }`,
      artifact: {
        activeSlots: nextSlots.length,
        capacity: state.safetyPolicy.maxWorkingMemorySlots,
        evictedCount: evictedLabels.length,
      },
      status: 'completed',
    },
    {
      step: 3,
      subsystem: 'episodic_memory',
      title: 'Retrieve Prior Experience & Beliefs',
      summary: `Retrieved ${priorEpisodes.length} environment episode(s), ${relevantBeliefs.length} semantic belief(s), and ${matchingSkills.length} reusable skill(s).`,
      artifact: {
        episodesFound: priorEpisodes.length,
        beliefsFound: relevantBeliefs.length,
        skillsFound: matchingSkills.length,
      },
      status: 'completed',
    },
    {
      step: 4,
      subsystem: 'causal_world_model',
      title: 'Formulate Testable Hypothesis',
      summary: hypothesis,
      artifact: { basis: modelBasis, estimatedSlope: roundTo(estimatedSlope, 3) },
      status: 'completed',
    },
    {
      step: 5,
      subsystem: 'active_exploration',
      title: 'Select Intervention via J(a) Objective',
      summary: `Selected intervention do(${env.treatmentVar} = ${xVal}) under current objective weights (β=${state.objectiveWeights.beta}, γ=${state.objectiveWeights.gamma}, λ=${state.objectiveWeights.lambda}, μ=${state.objectiveWeights.mu}).`,
      artifact: { actionValue: xVal, riskScore },
      status: 'completed',
    },
    {
      step: 6,
      subsystem: 'planning_simulation',
      title: 'Predict Pre-Execution Outcome',
      summary: `Predicted ${env.outcomeVar} = ${predictedOutcome} prior to environment execution (seed ${runSeed}).`,
      artifact: { predictedY: predictedOutcome, seed: runSeed },
      status: 'completed',
    },
  ];

  // Independent Safety Gate (proposer != approver)
  if (
    state.safetyPolicy.humanApprovalForConsequential &&
    exceedsSafeCeiling &&
    !input.bypassApproval
  ) {
    const approvalId = `APR-${String(state.pendingApprovals.length + 1).padStart(3, '0')}`;
    const pending: PendingApproval = {
      id: approvalId,
      createdAt: timestamp,
      environmentId: input.envId,
      taskPrompt: input.taskPrompt,
      proposedAction: `do(${env.treatmentVar} = ${xVal})`,
      actionValue: xVal,
      riskScore,
      reason: `Proposed intervention ${xVal} lies outside configured safe envelope [${env.safeActionLimit[0]}, ${Math.min(
        env.safeActionLimit[1],
        state.safetyPolicy.maxActionMagnitude
      )}]. Independent human approval required.`,
      expectedOutcome: predictedOutcome,
      hypothesis,
      status: 'pending',
    };
    trace.push({
      step: 7,
      subsystem: 'safety_controls',
      title: 'Safety Gate Held Action for Human Approval',
      summary: pending.reason,
      artifact: { approvalId, riskScore, gateStatus: 'pending_human_approval' },
      status: 'blocked_for_approval',
    });

    return {
      nextWorkingMemory: nextSlots,
      newPendingApproval: pending,
      cycleResult: {
        id: cycleId,
        cycleNumber,
        timestamp,
        environmentId: input.envId,
        taskPrompt: input.taskPrompt,
        objective: input.objective,
        selectedAction: `do(${env.treatmentVar} = ${xVal})`,
        actionValue: xVal,
        predictedOutcome,
        actualOutcome: null,
        predictionError: null,
        blockedBySafety: true,
        pendingApprovalId: approvalId,
        hypothesisGenerated: hypothesis,
        evictedSlots: evictedLabels,
        trace,
      },
    };
  }

  trace.push({
    step: 7,
    subsystem: 'safety_controls',
    title: 'Independent Safety Gate Cleared',
    summary: input.bypassApproval
      ? 'Executed after explicit human researcher approval.'
      : `Action within sandboxed safe bounds [${env.safeActionLimit[0]}, ${Math.min(
          env.safeActionLimit[1],
          state.safetyPolicy.maxActionMagnitude
        )}].`,
    artifact: { sandboxed: true, externalAccess: false, riskScore },
    status: 'completed',
  });

  // Step 8: Execute hard intervention do(X = xVal) in deterministic ground-truth sandbox
  const sample = applyIntervention(input.envId, xVal, runSeed);
  const actualOutcome = roundTo(sample.y, 3);
  const predictionError = roundTo(actualOutcome - predictedOutcome, 3);
  const absError = Math.abs(predictionError);
  const trueMeanDo = trueInterventionalExpectation(input.envId, xVal);
  const trueMeanObs = trueObservationalExpectation(input.envId, xVal);

  trace.push({
    step: 8,
    subsystem: 'planning_simulation',
    title: 'Execute Controlled Intervention in Sandbox',
    summary: `Executed do(${env.treatmentVar} = ${xVal}). Observed mediator ${env.mediatorVar} = ${roundTo(
      sample.m,
      2
    )}, outcome ${env.outcomeVar} = ${actualOutcome}.`,
    artifact: {
      observedM: roundTo(sample.m, 3),
      observedY: actualOutcome,
      trueExpectedDoY: trueMeanDo,
    },
    status: 'completed',
  });

  // Step 9: Prediction monitoring & error detection
  const highError = absError > 2.0;
  trace.push({
    step: 9,
    subsystem: 'metacognitive_executive',
    title: 'Compare Prediction vs. Actual Outcome',
    summary: highError
      ? `Large prediction error detected (${predictionError > 0 ? '+' : ''}${predictionError}). Observational E[Y|X]=${trueMeanObs} diverges from interventional E[Y|do(X)]=${trueMeanDo}, flagging potential confounding.`
      : `Prediction error within nominal tolerance (${predictionError > 0 ? '+' : ''}${predictionError}).`,
    artifact: {
      predicted: predictedOutcome,
      actual: actualOutcome,
      error: predictionError,
      anomalyFlag: highError,
    },
    status: highError ? 'warning' : 'completed',
  });

  // Step 10: Append-only episodic record
  const episodeId = `EP-${String(state.episodicMemory.length + 1).padStart(4, '0')}`;
  const newEpisode: EpisodicRecord = {
    id: episodeId,
    timestamp,
    cycleNumber,
    environmentId: input.envId,
    context: input.taskPrompt,
    observation: {
      [env.treatmentVar]: xVal,
      [env.mediatorVar]: roundTo(sample.m, 3),
      [env.outcomeVar]: actualOutcome,
    },
    action: `do(${env.treatmentVar} = ${xVal})`,
    actionValue: xVal,
    expectedOutcome: predictedOutcome,
    actualOutcome,
    predictionError,
    confidence: roundTo(clamp(1 - absError / 15, 0.25, 0.92), 2),
    provenance: 'sandbox_execution',
    retrievalTags: [env.id, 'intervention', highError ? 'high_error' : 'calibrated'],
  };

  // Step 11: Candidate semantic knowledge update (NEVER auto-verified!)
  const allEnvEpisodes = [...priorEpisodes, newEpisode];
  const updatedFit =
    allEnvEpisodes.length >= 2
      ? fitLinearOLS(
          allEnvEpisodes.map((e) => e.actionValue),
          allEnvEpisodes.map((e) => e.actualOutcome)
        )
      : null;

  const semanticId = `SEM-${String(state.semanticMemory.length + 1).padStart(3, '0')}`;
  const candidateEffect = updatedFit
    ? roundTo(updatedFit.slope, 3)
    : roundTo((actualOutcome - trueMeanObs) / Math.max(1, Math.abs(xVal - 3)), 3);

  const newSemanticItem: SemanticItem = {
    id: semanticId,
    statement: updatedFit
      ? `In ${env.name}, interventional data (n=${allEnvEpisodes.length}) indicates causal slope ∂E[${env.outcomeVar}|do(${env.treatmentVar})]/∂${env.treatmentVar} ≈ ${roundTo(
          updatedFit.slope,
          2
        )} (R²=${roundTo(updatedFit.r2, 2)}).`
      : `In ${env.name}, intervention do(${env.treatmentVar}=${xVal}) yielded ${env.outcomeVar}=${actualOutcome}, diverging by ${predictionError} from observational expectation (${predictedOutcome}).`,
    variableX: `${env.id}.${env.treatmentVar}`,
    variableY: `${env.id}.${env.outcomeVar}`,
    estimatedEffect: candidateEffect,
    relationType: 'causal_interventional',
    supportingEvidence: [episodeId],
    contradictoryEvidence: [],
    source: `Agent cycle ${cycleId}`,
    confidence: roundTo(clamp(0.42 + Math.min(0.45, allEnvEpisodes.length * 0.08), 0.42, 0.87), 2),
    status: 'proposed',
    relatedConcepts: [env.id, 'do-calculus', 'intervention'],
    version: 1,
    updatedAt: timestamp,
    history: [
      {
        version: 1,
        timestamp,
        statement: updatedFit
          ? `Estimated causal slope ${roundTo(updatedFit.slope, 2)} from n=${allEnvEpisodes.length} interventions.`
          : `Single-point interventional observation at ${env.treatmentVar}=${xVal}.`,
        confidence: roundTo(clamp(0.42 + Math.min(0.45, allEnvEpisodes.length * 0.08), 0.42, 0.87), 2),
        status: 'proposed',
        reason: 'Generated as candidate belief awaiting independent verification.',
      },
    ],
  };

  // Check if new candidate contradicts an existing semantic item
  let contradictionDetected: string | undefined;
  if (state.safetyPolicy.contradictionCheckEnabled && updatedFit) {
    const conflicting = state.semanticMemory.find(
      (s) =>
        s.status !== 'rejected' &&
        s.variableX === newSemanticItem.variableX &&
        s.variableY === newSemanticItem.variableY &&
        s.estimatedEffect !== undefined &&
        Math.sign(s.estimatedEffect) !== Math.sign(candidateEffect) &&
        Math.sign(candidateEffect) !== 0
    );
    if (conflicting) {
      contradictionDetected = `Contradicts ${conflicting.id} (${conflicting.relationType}, est=${conflicting.estimatedEffect}). Preserved both as versioned alternatives.`;
      newSemanticItem.contradictoryEvidence.push(conflicting.id);
    }
  }

  trace.push({
    step: 10,
    subsystem: 'semantic_memory',
    title: 'Stage Candidate Knowledge (Unverified)',
    summary: `Created candidate belief ${semanticId} with status "proposed". ${
      contradictionDetected ?? 'No sign contradiction with existing beliefs.'
    }`,
    artifact: {
      semanticId,
      status: 'proposed',
      estimatedEffect: candidateEffect,
      sampleCount: allEnvEpisodes.length,
    },
    status: contradictionDetected ? 'warning' : 'completed',
  });

  // Step 12: Verification & Skill acquisition
  const existingSkill = state.proceduralMemory.find(
    (sk) => sk.environmentId === input.envId && sk.name.includes('Causal Slope Probe')
  );
  let updatedSkill: ProceduralSkill | undefined;
  if (allEnvEpisodes.length >= 2) {
    const skillError = updatedFit
      ? roundTo(Math.abs(updatedFit.slope - env.trueTotalCausalEffect), 3)
      : absError;
    const passedTest = skillError <= 0.65;
    if (existingSkill) {
      const nextCount = existingSkill.usageCount + 1;
      const nextSuccess = roundTo(
        (existingSkill.successRate * existingSkill.usageCount + (passedTest ? 1 : 0)) / nextCount,
        2
      );
      updatedSkill = {
        ...existingSkill,
        usageCount: nextCount,
        successRate: nextSuccess,
        avgError: roundTo((existingSkill.avgError * existingSkill.usageCount + skillError) / nextCount, 3),
        version: existingSkill.version + 1,
        regressionTests: [
          {
            id: `RT-${cycleNumber}`,
            description: `Causal slope error <= 0.65 on ${env.name}`,
            passed: passedTest,
            measuredError: skillError,
            tolerance: 0.65,
            lastRunAt: timestamp,
          },
        ],
      };
    } else {
      updatedSkill = {
        id: `SKL-${String(state.proceduralMemory.length + 1).padStart(3, '0')}`,
        name: `${env.name}: Causal Slope Probe`,
        description: `Reusable two-point interventional protocol to separate P(${env.outcomeVar}|do(${env.treatmentVar})) from confounded observations.`,
        environmentId: input.envId,
        preconditions: [`Sandbox write gate active`, `${env.treatmentVar} within safe limits`],
        executionProcedure: [
          `Sample baseline observational expectation E[${env.outcomeVar}|${env.treatmentVar}].`,
          `Execute randomized intervention do(${env.treatmentVar}=x_low) and record ${env.outcomeVar}.`,
          `Execute randomized intervention do(${env.treatmentVar}=x_high) and record ${env.outcomeVar}.`,
          `Fit linear slope across interventional records only; do not overwrite observational records.`,
        ],
        expectedOutcome: `Recover true causal effect sign and magnitude within ±0.65 tolerance.`,
        failureConditions: ['High aleatoric variance with n < 3', 'Safety boundary exceeded'],
        usageCount: 1,
        successRate: passedTest ? 1 : 0,
        avgError: skillError,
        version: 1,
        status: 'candidate',
        createdAt: timestamp,
        regressionTests: [
          {
            id: `RT-${cycleNumber}`,
            description: `Causal slope error <= 0.65 on ${env.name}`,
            passed: passedTest,
            measuredError: skillError,
            tolerance: 0.65,
            lastRunAt: timestamp,
          },
        ],
      };
    }
  }

  trace.push({
    step: 11,
    subsystem: 'verification_system',
    title: 'Verification & Replay Readiness Check',
    summary: `Candidate belief ${semanticId} remains staged (proposed) until explicitly verified in Memory Lab. Original episode ${episodeId} preserved append-only.`,
    artifact: { episodeId, semanticId, autoVerified: false },
    status: 'completed',
  });

  trace.push({
    step: 12,
    subsystem: 'replay_consolidation',
    title: 'Consolidation & Procedural Memory Update',
    summary: updatedSkill
      ? `Updated reusable procedure ${updatedSkill.id} (v${updatedSkill.version}, avg slope error ${updatedSkill.avgError}).`
      : 'Collect at least 2 interventional episodes in this environment to extract a reusable causal probe skill.',
    artifact: { skillId: updatedSkill?.id ?? 'pending_n>=2', consolidated: Boolean(updatedSkill) },
    status: 'completed',
  });

  return {
    nextWorkingMemory: nextSlots,
    newEpisode,
    newSemanticItem,
    updatedSkill,
    cycleResult: {
      id: cycleId,
      cycleNumber,
      timestamp,
      environmentId: input.envId,
      taskPrompt: input.taskPrompt,
      objective: input.objective,
      selectedAction: `do(${env.treatmentVar} = ${xVal})`,
      actionValue: xVal,
      predictedOutcome,
      actualOutcome,
      predictionError,
      blockedBySafety: false,
      hypothesisGenerated: hypothesis,
      evictedSlots: evictedLabels,
      trace,
      createdEpisodeId: episodeId,
      createdSemanticId: semanticId,
      updatedSkillId: updatedSkill?.id,
      contradictionDetected,
    },
  };
}
