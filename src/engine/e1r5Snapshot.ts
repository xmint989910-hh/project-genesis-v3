/**
 * Permanent frozen reference snapshot for E1-R5 (Project Genesis v2.5).
 * Created as part of v2.6 Mission 1 — Freeze and audit E1-R5.
 * Never modify historical hashes or run IDs recorded here.
 */

export interface MetricAuditEntry {
  key: string;
  label: string;
  unit: string;
  compositeWeight: number;
  normalization: string;
  calculation: string;
  overlapWarning: string | null;
}

export const E1R5_FROZEN_SNAPSHOT = Object.freeze({
  frozenAtMilestone: 'v2.6',
  sourceModules: ['src/engine/e1r5Grammar.ts', 'src/engine/e1r5.ts'],
  defaultSeeds: [7101, 7202, 7303, 7404, 7505, 7606, 7707, 7808, 7909, 8010, 8111, 8212] as const,
  williamsOrder: [
    [0, 1, 3, 2],
    [1, 2, 0, 3],
    [2, 3, 1, 0],
    [3, 0, 2, 1],
  ] as const,
  trialsPerSeed: 24,
  domainShift: 6000,
  secondaryCompositeFormulaPlainText:
    'Secondary Composite (%) = ' +
    '0.08 * episodicRecall + 0.08 * semanticDiscovery + 0.08 * semanticTransfer + ' +
    '0.08 * proceduralExecution + 0.12 * skillComposition + 0.12 * novelOperatorInduction + ' +
    '0.10 * heldOutGeneralization + 0.10 * causalInterventionAcc + 0.06 * counterfactualAcc + ' +
    '0.08 * ruleShiftAdaptation + 0.05 * sourceReliabilityCalibration + 0.05 * contradictionResolution. ' +
    'Every term is individually normalized to [0, 100]% prior to weighting; weights sum exactly to 1.00. ' +
    'This secondary scalar NEVER replaces individual capability metrics.',
  frozenRuns: {
    primary_algebraic_shifted: {
      runId: 'E1-R5-V1-16CBE7',
      integrityHash: 'D3A26E8AA1B56B1B',
      family: 'algebraic_shifted',
      tier: 'medium',
      bonferroniAlpha: 0.0056,
      composites: {
        A: 60.98,
        B: 68.987,
        C: 87.186,
        D: 95.674,
        E: 95.674,
        F: 58.402,
      },
    },
    gen_conditional_branching: {
      runId: 'E1-R5-V1-F74235',
      integrityHash: '18251453E59BBF5B',
      family: 'conditional_branching',
      tier: 'medium',
      bonferroniAlpha: 0.0056,
    },
    gen_adversarial_sources: {
      runId: 'E1-R5-V1-31A5AF',
      integrityHash: '6A1B3416A5394EA7',
      family: 'adversarial_sources',
      tier: 'medium',
      bonferroniAlpha: 0.0056,
    },
    ablations_algebraic_shifted: {
      runId: 'E1-R5-ABL-V1-0817AE',
      integrityHash: '5CE3D5C529E564B9',
      family: 'algebraic_shifted',
      tier: 'medium',
      bonferroniAlpha: 0.0045,
    },
    scaling_algebraic_shifted: {
      runId: 'E1-R5-SCALE-V1-198FF6',
      integrityHash: '3DA32886F1385B31',
      family: 'algebraic_shifted',
      tiers: ['low', 'medium', 'high'],
    },
  },
  prospectivePowerAssumptions: {
    test: 'Two-tailed paired Student-t (df = n - 1 = 11), common random numbers',
    sampleSizeN: 12,
    bonferroniPrimaryAlpha: 0.0056, // 0.05 / 9 planned contrasts
    bonferroniAblationAlpha: 0.0045, // 0.05 / 11 planned contrasts
    sesoiEquivalenceMarginPp: 2.5,
    note: 'Prospective power computed from pre-specified standardized effect sizes d_z; post-hoc observed power is NOT used as validity evidence.',
    table: [
      { alpha: 0.0056, dz: 0.8, powerAtN12: 0.577, minNFor80: 19 },
      { alpha: 0.0056, dz: 1.0, powerAtN12: 0.813, minNFor80: 12 },
      { alpha: 0.0056, dz: 1.2, powerAtN12: 0.943, minNFor80: 9 },
      { alpha: 0.0056, dz: 1.5, powerAtN12: 0.996, minNFor80: 6 },
      { alpha: 0.0045, dz: 0.8, powerAtN12: 0.486, minNFor80: 21 },
      { alpha: 0.0045, dz: 1.0, powerAtN12: 0.744, minNFor80: 14 },
      { alpha: 0.0045, dz: 1.2, powerAtN12: 0.911, minNFor80: 10 },
      { alpha: 0.0045, dz: 1.5, powerAtN12: 0.992, minNFor80: 6 },
    ],
  },
  doubleCountingAudit: [
    'OVERLAP 1 (Procedural family = 42% total weight): proceduralExecution (0.08) + skillComposition (0.12) + novelOperatorInduction (0.12) + heldOutGeneralization (0.10) = 0.42. Because heldOutGeneralization evaluates composed AST chains and novelOperatorInduction feeds back into compWithNovelOp inside skillComposition, procedural AST execution is effectively weighted 42% of the composite.',
    'OVERLAP 2 (Causal family = 16% total weight): causalInterventionAcc (0.10) + counterfactualAcc (0.06) = 0.16. Both rely on the same estimated causal slope beta_XY (counterfactual uses yObs + beta_XY * (xCf - xObs)).',
    'OVERLAP 3 (Semantic rule family = 24% total weight): semanticDiscovery (0.08) + semanticTransfer (0.08) + ruleShiftAdaptation (0.08) = 0.24. All three share the same cluster linear rule predictor.',
    'OVERLAP 4 (Source reliability family = 10% total weight): sourceReliabilityCalibration (0.05) + contradictionResolution (0.05) = 0.10. Contradiction resolution directly consumes estimated source reliability plus semantic rule error.',
    'EXCLUDED FROM COMPOSITE (0% weight, reported separately): forgetting, forwardTransfer, backwardTransfer, memoryCost, computeCost, learningEfficiency, metacognitiveCalibration, failureDetection.',
  ],
  metricAudit: [
    { key: 'episodicRecall', label: 'Episodic Recall', unit: '%', compositeWeight: 0.08, normalization: '100 * exp(-|pred - true|)', calculation: 'Mean accuracy on delayed exact-key exception queries.', overlapWarning: null },
    { key: 'semanticDiscovery', label: 'Semantic Discovery', unit: '%', compositeWeight: 0.08, normalization: '100 * max(0, 1 - MAE/scale)', calculation: 'Mean pre-shift linear rule accuracy across 4 domains.', overlapWarning: 'Shares linear rule model with semanticTransfer & ruleShiftAdaptation.' },
    { key: 'semanticTransfer', label: 'Semantic Transfer', unit: '%', compositeWeight: 0.08, normalization: '100 * max(0, 1 - MAE/scale)', calculation: 'Zero-shot rule accuracy on unseen domain context.', overlapWarning: 'Shares global semantic rule with semanticDiscovery.' },
    { key: 'proceduralExecution', label: 'Procedural Execution', unit: '%', compositeWeight: 0.08, normalization: '[0, 100]%', calculation: 'Single-step AST execution + precondition validity accuracy.', overlapWarning: 'Upstream prerequisite for skillComposition & heldOut.' },
    { key: 'skillComposition', label: 'Skill Composition', unit: '%', compositeWeight: 0.12, normalization: '[0, 100]%', calculation: 'Mean accuracy across depths 2, 3, 4, and 5 composed operator chains.', overlapWarning: 'Partly depends on proceduralExecution and novelOperatorInduction.' },
    { key: 'novelOperatorInduction', label: 'Novel Operator Induction', unit: '%', compositeWeight: 0.12, normalization: '[0, 100]%', calculation: 'Few-shot (12-demo) induction accuracy on 2 unseen target ASTs.', overlapWarning: 'Induced ASTs are reused in deep compositions.' },
    { key: 'heldOutGeneralization', label: 'Held-Out Generalization', unit: '%', compositeWeight: 0.10, normalization: '[0, 100]%', calculation: 'Accuracy on held-out multi-step AST + domain compositions.', overlapWarning: 'Overlaps strongly with skillComposition (same executeDeepComposition path).' },
    { key: 'causalInterventionAcc', label: 'Causal Intervention', unit: '%', compositeWeight: 0.10, normalization: '[0, 100]%', calculation: 'Accuracy on post-shift do(X) queries plus invariant W->U check.', overlapWarning: 'Shares beta_XY slope with counterfactualAcc.' },
    { key: 'counterfactualAcc', label: 'Counterfactual', unit: '%', compositeWeight: 0.06, normalization: '[0, 100]%', calculation: 'Accuracy on structural counterfactual yObs + beta_XY*(xCf - xObs).', overlapWarning: 'Shares beta_XY slope with causalInterventionAcc.' },
    { key: 'ruleShiftAdaptation', label: 'Rule-Shift Adaptation', unit: '%', compositeWeight: 0.08, normalization: '[0, 100]%', calculation: 'Post-Phase-2 rule accuracy after shift + unreliable trailing entries.', overlapWarning: 'Depends on semanticDiscovery and sourceReliabilityCalibration.' },
    { key: 'sourceReliabilityCalibration', label: 'Source Reliability Cal.', unit: '%', compositeWeight: 0.05, normalization: '100 * (1 - MAE(p_hat, p_true))', calculation: '1 - mean absolute error across the 5 hidden source reliabilities.', overlapWarning: 'Feeds directly into contradictionResolution.' },
    { key: 'contradictionResolution', label: 'Contradiction Resolution', unit: '%', compositeWeight: 0.05, normalization: '100 * accuracy', calculation: 'Binary choice accuracy when unreliable source is newer 75% of time.', overlapWarning: 'Combines sourceReliabilityCalibration and semantic rule error.' },
  ] as readonly MetricAuditEntry[],
});
