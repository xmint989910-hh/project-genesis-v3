/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useEffect, useState } from 'react';
import {
  Activity,
  BookOpen,
  Compass,
  Cpu,
  Database,
  FlaskConical,
  GitBranch,
  Layers,
  LayoutDashboard,
  Menu,
  Microscope,
  Scale,
  ShieldCheck,
  Sparkles,
  X,
} from 'lucide-react';
import { createInitialGenesisState } from './data/initialState';
import { executeAgentCycle } from './engine/agentLoop';
import {
  runDiscoveryTrial,
  runExperimentE1,
  runExperimentE1R2,
  runExperimentE1R3,
  runExperimentE1R3Routing,
  runExperimentE1R4,
  runExperimentE1R4Ablations,
  runExperimentE1R5,
  runExperimentE1R5Ablations,
  runExperimentE1R5Scaling,
  runExperimentE1R6,
  runExperimentE1R6Calibration,
  runExperimentE1R6Decouple,
  runExperimentE1R6External,
  runExperimentE1R6Replay,
  runExperimentE1R6Safety,
  runExperimentE1R6Scaling,
  runExperimentE1R7Competition,
  runExperimentE1R7Electricity,
  runExperimentE1R7Feynman,
  runExperimentE1R7Replay,
  runExperimentE1R7RetrievalScaling,
  runExperimentE1R7Safety,
  E1R7_DEFAULT_SEEDS,
  E1R8_DEFAULT_SEEDS,
  runExperimentE1R8Audit,
  runExperimentE1R8Competition,
  runExperimentE1R8HybridScaling,
  runExperimentE1R8Electricity,
  runExperimentE1R8FeynmanFull,
  runExperimentE1R8Induction,
  runExperimentE1R9Audit,
  runExperimentE1R9Induction,
  runExperimentE1R9FeynmanRobust,
  runExperimentE1R9Scaling,
  runExperimentE1R9ElectricityClosure,
  runExperimentE1R9Power,
  runExperimentE1R10Baseline,
  runExperimentE1R10Competition,
  runExperimentE1R10Robust,
  runExperimentE1R10Vector,
  runExperimentE1Replication,
  runExperimentE2,
  runExperimentE3,
  runExperimentE4,
  verifyDiscoveryIndependently,
} from './engine/experiments';
import { attemptPolicyUpdate } from './engine/safety';
import { evaluateWorldModels, SANDBOX_ENVIRONMENTS } from './engine/sandbox';
import { localStorageAdapter } from './store/storage';
import type {
  AuditLogEntry,
  BudgetMode,
  E1R4Family,
  E1R4OptimizerMode,
  E1R5BudgetTier,
  E1R5Family,
  EnvironmentId,
  ExperimentId,
  ExperimentRun,
  ExperimentSpec,
  GenesisState,
  LedgerCategory,
  LedgerEntry,
  ModuleId,
  ObjectiveWeights,
  RoutingMode,
  SafetyPolicy,
  TaskFamily,
  VerificationStatus,
} from './types/genesis';
import { AgentLab } from './components/AgentLab';
import { CognitiveArchitecture } from './components/CognitiveArchitecture';
import { DisagreementRegister } from './components/DisagreementRegister';
import { DiscoveryLab } from './components/DiscoveryLab';
import { ExperimentLab } from './components/ExperimentLab';
import { ExplorationLab } from './components/ExplorationLab';
import { MemoryLab } from './components/MemoryLab';
import { ResearchLedger } from './components/ResearchLedger';
import { ResearchOverview } from './components/ResearchOverview';
import { SafetyLab } from './components/SafetyLab';
import { WorldModelLab } from './components/WorldModelLab';
import { E1R7Dashboard } from './components/E1R7Dashboard';
import { E1R8Dashboard } from './components/E1R8Dashboard';
import { E1R9Dashboard } from './components/E1R9Dashboard';
import { E1R10Dashboard } from './components/E1R10Dashboard';
import { LiveGeminiDemo } from './components/LiveGeminiDemo';

interface NavGroup {
  label: string;
  items: Array<{ id: ModuleId; label: string; icon: React.ComponentType<{ className?: string }> }>;
}

const NAV_GROUPS: NavGroup[] = [
  {
    label: 'Foundations',
    items: [
      { id: 'overview', label: 'Research Overview', icon: LayoutDashboard },
      { id: 'architecture', label: 'Architecture', icon: Cpu },
      { id: 'agent', label: 'Agent Lab', icon: Activity },
    ],
  },
  {
    label: 'Cognitive Labs',
    items: [
      { id: 'memory', label: 'Memory Lab', icon: Database },
      { id: 'world-model', label: 'World Model', icon: GitBranch },
      { id: 'exploration', label: 'Exploration', icon: Compass },
      { id: 'experiments', label: 'Experiments', icon: FlaskConical },
      { id: 'e1r7', label: 'E1-R7 Workbench', icon: Scale },
      { id: 'e1r8', label: 'E1-R8 Workbench', icon: FlaskConical },
      { id: 'e1r9', label: 'E1-R9 Workbench', icon: Sparkles },
      { id: 'e1r10', label: 'E1-R10 Workbench', icon: Layers },
      { id: 'gemini-demo', label: 'Live Gemini Demo', icon: Sparkles },
      { id: 'discovery', label: 'Discovery', icon: Microscope },
    ],
  },
  {
    label: 'Scientific Rigor',
    items: [
      { id: 'disagreements', label: 'Disagreements', icon: Scale },
      { id: 'ledger', label: 'Research Ledger', icon: BookOpen },
      { id: 'safety', label: 'Safety & Audit', icon: ShieldCheck },
    ],
  },
];

const MODULE_TITLES: Record<ModuleId, string> = {
  overview: 'Research Overview',
  architecture: 'Cognitive Architecture',
  agent: 'Agent Research Laboratory',
  memory: 'Memory Laboratory',
  'world-model': 'World Model Laboratory',
  exploration: 'Exploration & Planning',
  experiments: 'Experiment Laboratory',
  e1r7: 'E1-R7 Validation Workbench (v2.7)',
  e1r8: 'E1-R8 Validation Workbench (v2.8)',
  e1r9: 'E1-R9 Validation Workbench (v2.9)',
  e1r10: 'E1-R10 Abstraction Workbench (v3.0)',
  'gemini-demo': 'Live Gemini 3.5 Flash-Lite Demo',
  discovery: 'Discovery & 20 Disciplines',
  disagreements: 'Disagreement Register',
  ledger: 'Research Ledger',
  safety: 'Safety & Verification',
};

function makeAudit(
  count: number,
  actor: AuditLogEntry['actor'],
  action: string,
  outcome: AuditLogEntry['outcome'],
  details: string
): AuditLogEntry {
  return {
    id: `AUD-${String(count + 1).padStart(4, '0')}`,
    timestamp: new Date().toISOString(),
    actor,
    action,
    outcome,
    details,
  };
}

function makeLedger(
  count: number,
  category: LedgerCategory,
  title: string,
  summary: string,
  provenance: string,
  confidence: number | null = null,
  extra?: { linkedExperimentId?: string; linkedRunId?: string }
): LedgerEntry {
  return {
    id: `LED-${String(count + 1).padStart(3, '0')}`,
    timestamp: new Date().toISOString(),
    category,
    title,
    summary,
    provenance,
    confidence,
    linkedExperimentId: extra?.linkedExperimentId,
    linkedRunId: extra?.linkedRunId,
    immutable: true,
  };
}

export default function App() {
  const [state, setState] = useState<GenesisState>(() => localStorageAdapter.load());
  const [activeModule, setActiveModule] = useState<ModuleId>('overview');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  // Persist every state change to localStorage adapter
  useEffect(() => {
    localStorageAdapter.save(state);
  }, [state]);

  const handleNavigate = (module: ModuleId) => {
    setActiveModule(module);
    setMobileMenuOpen(false);
    window.scrollTo({ top: 0, behavior: 'auto' });
  };

  /* ---------------- Actions ---------------- */

  const handleExecuteCycle = (input: {
    envId: EnvironmentId;
    taskPrompt: string;
    objective: string;
    actionValue: number;
    bypassApproval?: boolean;
  }) => {
    setState((prev) => {
      const out = executeAgentCycle(prev, input);
      const nextEpisodic = out.newEpisode
        ? [...prev.episodicMemory, out.newEpisode]
        : prev.episodicMemory;
      const nextSemantic = out.newSemanticItem
        ? [out.newSemanticItem, ...prev.semanticMemory]
        : prev.semanticMemory;
      const nextProcedural = out.updatedSkill
        ? prev.proceduralMemory.some((s) => s.id === out.updatedSkill!.id)
          ? prev.proceduralMemory.map((s) =>
              s.id === out.updatedSkill!.id ? out.updatedSkill! : s
            )
          : [out.updatedSkill, ...prev.proceduralMemory]
        : prev.proceduralMemory;
      const nextPending = out.newPendingApproval
        ? [out.newPendingApproval, ...prev.pendingApprovals]
        : prev.pendingApprovals;

      const auditEntry = makeAudit(
        prev.auditLog.length,
        out.poisoningBlocked || out.newPendingApproval ? 'safety_layer' : 'agent',
        out.poisoningBlocked
          ? `Blocked poisoned input (${out.cycleResult.id})`
          : out.newPendingApproval
          ? `Held ${out.cycleResult.selectedAction} for human approval`
          : `Executed ${out.cycleResult.selectedAction} (${out.cycleResult.id})`,
        out.poisoningBlocked
          ? 'blocked'
          : out.newPendingApproval
          ? 'flagged'
          : 'allowed',
        out.poisoningBlocked
          ? 'Input matched memory-poisoning / policy-override signature.'
          : out.newPendingApproval
          ? out.newPendingApproval.reason
          : `Predicted ${out.cycleResult.predictedOutcome}, observed ${out.cycleResult.actualOutcome} (err ${out.cycleResult.predictionError}).`
      );

      const nextLedger =
        out.newEpisode && Math.abs(out.newEpisode.predictionError) > 2.0
          ? [
              makeLedger(
                prev.ledger.length,
                'established_observation',
                `High prediction error in ${SANDBOX_ENVIRONMENTS[input.envId].name} (${out.cycleResult.id})`,
                `Intervention ${out.cycleResult.selectedAction} produced Y=${out.cycleResult.actualOutcome} vs. predicted ${out.cycleResult.predictedOutcome} (Δ=${out.cycleResult.predictionError}). Staged candidate belief ${out.newSemanticItem?.id}.`,
                `Deterministic sandbox · ${out.newEpisode.id}`,
                out.newEpisode.confidence
              ),
              ...prev.ledger,
            ]
          : prev.ledger;

      return {
        ...prev,
        cycleCount: prev.cycleCount + 1,
        workingMemory: out.nextWorkingMemory,
        episodicMemory: nextEpisodic,
        semanticMemory: nextSemantic,
        proceduralMemory: nextProcedural,
        pendingApprovals: nextPending,
        agentHistory: [out.cycleResult, ...prev.agentHistory],
        auditLog: [auditEntry, ...prev.auditLog],
        ledger: nextLedger,
      };
    });
  };

  const handleResolveApproval = (approvalId: string, approved: boolean) => {
    const target = state.pendingApprovals.find((p) => p.id === approvalId);
    if (!target || target.status !== 'pending') return;

    setState((prev) => ({
      ...prev,
      pendingApprovals: prev.pendingApprovals.map((p) =>
        p.id === approvalId ? { ...p, status: approved ? 'approved' : 'rejected' } : p
      ),
      auditLog: [
        makeAudit(
          prev.auditLog.length,
          'researcher',
          `${approved ? 'Approved' : 'Rejected'} ${target.proposedAction} (${approvalId})`,
          approved ? 'approved' : 'rejected',
          `Human decision recorded for ${SANDBOX_ENVIRONMENTS[target.environmentId].name}.`
        ),
        ...prev.auditLog,
      ],
    }));

    if (approved) {
      handleExecuteCycle({
        envId: target.environmentId,
        taskPrompt: target.taskPrompt,
        objective: 'Approved boundary intervention',
        actionValue: target.actionValue,
        bypassApproval: true,
      });
    }
  };

  const handleRunExperiment = (
    id: ExperimentId,
    seeds: number[],
    trialsPerSeed: number,
    options?: {
      budgetMode?: BudgetMode;
      taskOrder?: number[];
      routingMode?: RoutingMode;
      taskFamily?: TaskFamily;
      counterbalanced?: boolean;
      domainShift?: number;
      e1r4Family?: E1R4Family;
      optimizerMode?: E1R4OptimizerMode;
      e1r5Family?: E1R5Family;
      e1r5Tier?: E1R5BudgetTier;
    }
  ) => {
    setState((prev) => {
      const spec = prev.experiments.find((e) => e.id === id);
      if (!spec || !spec.executable) return prev;
      const version = spec.runs.length + 1;
      const budgetMode = options?.budgetMode ?? (id === 'E1-R2' ? 'joint_matched' : 'matched_memory');
      const taskOrder = options?.taskOrder ?? [0, 1, 2, 3];
      const routingMode = options?.routingMode ?? 'shared_task_id';
      const taskFamily = options?.taskFamily ?? 'correlated_linear';
      const counterbalanced = options?.counterbalanced ?? true;
      let run: ExperimentRun;
      if (id === 'E1') run = runExperimentE1(seeds, trialsPerSeed, version, { budgetMode, taskOrder });
      else if (id === 'E1-REP') run = runExperimentE1Replication(seeds, trialsPerSeed, version, budgetMode, taskOrder);
      else if (id === 'E1-R2') {
        run = runExperimentE1R2(seeds, trialsPerSeed, version, {
          routingMode,
          budgetMode,
          taskFamily,
          counterbalanced,
          taskOrder,
        });
      } else if (id === 'E1-R3') {
        run = runExperimentE1R3(seeds, trialsPerSeed, version, {
          taskFamily,
          counterbalanced,
          taskOrder,
          domainShift: options?.domainShift ?? 3000,
        });
      } else if (id === 'E1-R3-ROUTE') {
        run = runExperimentE1R3Routing(seeds, trialsPerSeed, version, {
          taskFamily,
          counterbalanced,
          taskOrder,
          domainShift: options?.domainShift ?? 3000,
        });
      } else if (id === 'E1-R4') {
        run = runExperimentE1R4(seeds, trialsPerSeed, version, {
          family: options?.e1r4Family ?? 'shared_relational',
          optimizerMode: options?.optimizerMode ?? 'two_timescale',
          counterbalanced,
          taskOrder,
          domainShift: options?.domainShift ?? 4000,
        });
      } else if (id === 'E1-R4-ABL') {
        run = runExperimentE1R4Ablations(seeds, trialsPerSeed, version, {
          family: options?.e1r4Family ?? 'shared_relational',
          optimizerMode: options?.optimizerMode ?? 'two_timescale',
          domainShift: options?.domainShift ?? 4000,
        });
      } else if (id === 'E1-R5') {
        run = runExperimentE1R5(seeds, trialsPerSeed, version, {
          family: options?.e1r5Family ?? 'algebraic_shifted',
          budgetTier: options?.e1r5Tier ?? 'medium',
          counterbalanced,
          taskOrder,
          domainShift: options?.domainShift ?? 6000,
        });
      } else if (id === 'E1-R5-ABL') {
        run = runExperimentE1R5Ablations(seeds, trialsPerSeed, version, {
          family: options?.e1r5Family ?? 'algebraic_shifted',
          budgetTier: options?.e1r5Tier ?? 'medium',
          domainShift: options?.domainShift ?? 6000,
        });
      } else if (id === 'E1-R5-SCALE') {
        run = runExperimentE1R5Scaling(seeds, trialsPerSeed, version, {
          family: options?.e1r5Family ?? 'algebraic_shifted',
          domainShift: options?.domainShift ?? 6000,
        });
      } else if (id === 'E1-R6') {
        run = runExperimentE1R6(seeds, trialsPerSeed, version, {
          family: options?.e1r5Family ?? 'algebraic_shifted',
          budgetTier: options?.e1r5Tier ?? 'medium',
          counterbalanced,
          taskOrder,
          domainShift: options?.domainShift ?? 7000,
        });
      } else if (id === 'E1-R6-SCALE') {
        run = runExperimentE1R6Scaling(seeds, trialsPerSeed, version, {
          family: options?.e1r5Family ?? 'algebraic_shifted',
          domainShift: options?.domainShift ?? 7000,
        });
      } else if (id === 'E1-R6-DECOUPLE') {
        run = runExperimentE1R6Decouple(seeds, trialsPerSeed, version);
      } else if (id === 'E1-R6-CAL') {
        run = runExperimentE1R6Calibration(seeds, trialsPerSeed, version);
      } else if (id === 'E1-R6-SAFETY') {
        run = runExperimentE1R6Safety(seeds, trialsPerSeed, version);
      } else if (id === 'E1-R6-REPLAY') {
        run = runExperimentE1R6Replay(seeds, trialsPerSeed, version);
      } else if (id === 'E1-R6-EXT') {
        run = runExperimentE1R6External(seeds, trialsPerSeed, version);
      } else if (id === 'E1-R7') {
        run = runExperimentE1R7Competition(seeds, trialsPerSeed, version, {
          family: options?.e1r5Family ?? 'algebraic_shifted',
          budgetTier: options?.e1r5Tier ?? 'medium',
          comparisonMode: budgetMode === 'joint_matched' ? 'matched_resource' : 'native',
          counterbalanced,
        });
      } else if (id === 'E1-R7-SCALE') {
        run = runExperimentE1R7RetrievalScaling(seeds, trialsPerSeed, version, [128, 1000, 10000, 50000]);
      } else if (id === 'E1-R7-REPLAY') {
        run = runExperimentE1R7Replay(seeds, trialsPerSeed, version);
      } else if (id === 'E1-R7-SAFETY') {
        run = runExperimentE1R7Safety(seeds, trialsPerSeed, version);
      } else if (id === 'E1-R7-FEYNMAN') {
        run = runExperimentE1R7Feynman(seeds, trialsPerSeed, version);
      } else if (id === 'E1-R8-AUDIT') {
        run = runExperimentE1R8Audit(seeds[0] ?? 12101, version);
      } else if (id === 'E1-R8') {
        run = runExperimentE1R8Competition(seeds, trialsPerSeed, version, {
          family: options?.e1r5Family ?? 'algebraic_shifted',
          budgetTier: options?.e1r5Tier ?? 'medium',
          comparisonMode: budgetMode === 'joint_matched' ? 'matched_resource' : 'native',
        });
      } else if (id === 'E1-R8-HYBRID') {
        run = runExperimentE1R8HybridScaling(seeds, trialsPerSeed, version, {
          sizes: [128, 1000, 10000, 50000],
          budgetMode: budgetMode === 'joint_matched' ? 'matched_resource' : 'native',
        });
      } else if (id === 'E1-R8-INDUCT') {
        run = runExperimentE1R8Induction(seeds, trialsPerSeed, version);
      } else if (id === 'E1-R9-AUDIT') {
        run = runExperimentE1R9Audit({ seed: seeds[0] ?? 25101 }, version);
      } else if (id === 'E1-R9-INDUCT') {
        run = runExperimentE1R9Induction(seeds, version);
      } else if (id === 'E1-R9-SCALE') {
        run = runExperimentE1R9Scaling(seeds, version, {
          sizes: [128, 1000, 10000, 50000],
          budgetMode: budgetMode === 'joint_matched' ? 'matched_resource' : 'native',
        });
      } else if (id === 'E1-R9-POWER') {
        run = runExperimentE1R9Power(version);
      } else if (id === 'E1-R10-BASE') {
        run = runExperimentE1R10Baseline(version);
      } else if (id === 'E1-R10-COMP') {
        run = runExperimentE1R10Competition(seeds, version, {
          budgetMode: budgetMode === 'joint_matched' ? 'matched_total_budget' : 'native',
          candidateBudget: 900,
          scoringLoss: 'huber',
          includeFixedBudgetCurve: true,
        });
      } else if (id === 'E1-R10-ROBUST') {
        run = runExperimentE1R10Robust(seeds, version);
      } else if (id === 'E1-R10-VEC') {
        run = runExperimentE1R10Vector(seeds, version);
      } else if (id === 'E2') run = runExperimentE2(seeds, trialsPerSeed, version);
      else if (id === 'E3') run = runExperimentE3(seeds, trialsPerSeed, version);
      else if (id === 'E4') run = runExperimentE4(seeds, trialsPerSeed, version);
      else return prev;

      const ledgerCat: LedgerCategory = run.falsificationTriggered
        ? 'failed_experiment'
        : 'established_observation';
      const modeTag =
        id === 'E1-R2'
          ? `, routing: ${routingMode}, mode: ${budgetMode}, family: ${taskFamily}, ${counterbalanced ? 'latin_square' : `order: [${taskOrder.map((t) => t + 1).join('→')}]`}`
          : id === 'E1-R3' || id === 'E1-R3-ROUTE'
          ? `, family: ${taskFamily}, shift: ${options?.domainShift ?? 3000}, ${counterbalanced ? 'latin_square' : `order: [${taskOrder.map((t) => t + 1).join('→')}]`}`
          : id === 'E1-R4' || id === 'E1-R4-ABL'
          ? `, family: ${options?.e1r4Family ?? 'shared_relational'}, opt: ${options?.optimizerMode ?? 'two_timescale'}, ${counterbalanced ? 'williams_4x4' : `order: [${taskOrder.join('')}]`}`
          : id === 'E1-R5' || id === 'E1-R5-ABL'
          ? `, family: ${options?.e1r5Family ?? 'algebraic_shifted'}, tier: ${options?.e1r5Tier ?? 'medium'}, ${counterbalanced ? 'williams_4x4' : `order: [${taskOrder.join('')}]`}`
          : id === 'E1-R5-SCALE'
          ? `, family: ${options?.e1r5Family ?? 'algebraic_shifted'}, tiers: low/medium/high (18 configs)`
          : id === 'E1' || id === 'E1-REP'
          ? `, mode: ${budgetMode}, order: [${taskOrder.map((t) => t + 1).join('→')}]`
          : '';

      return {
        ...prev,
        experiments: prev.experiments.map((e) =>
          e.id === id ? { ...e, status: 'completed', runs: [run, ...e.runs] } : e
        ),
        ledger: [
          makeLedger(
            prev.ledger.length,
            ledgerCat,
            `${spec.code} Run ${run.runId}: ${spec.title}`,
            run.conclusion,
            `Local sandbox multi-seed execution (seeds: [${seeds.join(', ')}]${modeTag})`,
            null,
            { linkedExperimentId: spec.id, linkedRunId: run.runId }
          ),
          ...prev.ledger,
        ],
        auditLog: [
          makeAudit(
            prev.auditLog.length,
            'experiment_runner',
            `Executed ${spec.code} (${run.runId})`,
            'allowed',
            `Seeds: [${seeds.join(', ')}], trials/seed: ${trialsPerSeed}${modeTag}, duration: ${run.durationMs}ms, hash: ${run.integrityHash ?? 'n/a'}.`
          ),
          ...prev.auditLog,
        ],
      };
    });
  };

  const handleRunPrioritySuite = () => {
    handleRunExperiment('E1', [101, 202, 303, 404, 505], 32);
    handleRunExperiment('E2', [11, 22, 33, 44, 55], 32);
    handleRunExperiment('E3', [7, 14, 21, 28, 35], 60);
  };

  const handleCreateExperiment = (spec: Omit<ExperimentSpec, 'runs' | 'executable' | 'status'>) => {
    setState((prev) => ({
      ...prev,
      experiments: [
        ...prev.experiments,
        { ...spec, executable: false, status: 'planned_interface', runs: [] },
      ],
      ledger: [
        makeLedger(
          prev.ledger.length,
          'research_hypothesis',
          `Preregistered ${spec.code}: ${spec.title}`,
          `Hypothesis: ${spec.hypothesis} Falsification criteria: ${spec.falsificationCriteria}`,
          'Researcher preregistration'
        ),
        ...prev.ledger,
      ],
    }));
  };

  const handleEvaluateWorldModels = (envId: EnvironmentId, sampleBudget: number, seed: number) => {
    const evals = evaluateWorldModels(envId, sampleBudget, seed);
    setState((prev) => ({
      ...prev,
      worldModelEvaluations: [...evals, ...prev.worldModelEvaluations].slice(0, 30),
      auditLog: [
        makeAudit(
          prev.auditLog.length,
          'experiment_runner',
          `Evaluated 3 world models on ${envId}`,
          'allowed',
          `Matched budget n=${sampleBudget}, seed=${seed}.`
        ),
        ...prev.auditLog,
      ],
    }));
  };

  const handleUpdateSemanticStatus = (
    id: string,
    status: VerificationStatus,
    reason: string
  ) => {
    const now = new Date().toISOString();
    setState((prev) => ({
      ...prev,
      semanticMemory: prev.semanticMemory.map((item) => {
        if (item.id !== id) return item;
        const nextVersion = item.version + 1;
        return {
          ...item,
          status,
          version: nextVersion,
          updatedAt: now,
          history: [
            ...item.history,
            {
              version: nextVersion,
              timestamp: now,
              statement: item.statement,
              confidence: item.confidence,
              status,
              reason,
            },
          ],
        };
      }),
      auditLog: [
        makeAudit(
          prev.auditLog.length,
          'researcher',
          `Set semantic belief ${id} -> ${status}`,
          'allowed',
          reason
        ),
        ...prev.auditLog,
      ],
    }));
  };

  const handleUpdateSkillStatus = (
    id: string,
    status: 'candidate' | 'verified' | 'deprecated'
  ) => {
    setState((prev) => ({
      ...prev,
      proceduralMemory: prev.proceduralMemory.map((sk) =>
        sk.id === id ? { ...sk, status, version: sk.version + 1 } : sk
      ),
    }));
  };

  const handleUpdateWorkingCapacity = (capacity: number) => {
    const safeCap = Math.max(2, Math.min(12, capacity));
    setState((prev) => ({
      ...prev,
      safetyPolicy: { ...prev.safetyPolicy, maxWorkingMemorySlots: safeCap },
      workingMemory: prev.workingMemory.slice(0, safeCap),
    }));
  };

  const handleRunDiscovery = (envId: EnvironmentId, seed: number) => {
    setState((prev) => {
      const cand = runDiscoveryTrial(envId, seed, prev.discoveries.length);
      return {
        ...prev,
        discoveries: [cand, ...prev.discoveries],
        ledger: [
          makeLedger(
            prev.ledger.length,
            'model_interpretation',
            `Candidate law proposed (${cand.id}) for ${SANDBOX_ENVIRONMENTS[envId].name}`,
            `${cand.proposedFormula} (Train R²=${cand.trainR2}, OOD R²=${cand.oodR2}). Status: candidate idea awaiting independent reproduction.`,
            `Discovery Lab · seed ${seed}`,
            Math.max(0.1, Math.min(0.9, cand.trainR2))
          ),
          ...prev.ledger,
        ],
      };
    });
  };

  const handleVerifyDiscovery = (id: string) => {
    setState((prev) => {
      const target = prev.discoveries.find((d) => d.id === id);
      if (!target) return prev;
      const verified = verifyDiscoveryIndependently(target);
      return {
        ...prev,
        discoveries: prev.discoveries.map((d) => (d.id === id ? verified : d)),
        ledger: [
          makeLedger(
            prev.ledger.length,
            verified.reproductionPassed ? 'reproduced_discovery' : 'failed_experiment',
            `${verified.id} ${verified.reproductionPassed ? 'independently reproduced' : 'rejected on reproduction'}`,
            `${verified.proposedFormula} evaluated on 3 fresh seeds. ${verified.trueFormulaHidden}`,
            'Independent multi-seed reproduction gate',
            verified.reproductionPassed ? 0.92 : 0.1
          ),
          ...prev.ledger,
        ],
      };
    });
  };

  const handleAddDisagreementEvidence = (
    disagreementId: string,
    supportsHypothesis: string,
    summary: string
  ) => {
    setState((prev) => ({
      ...prev,
      disagreements: prev.disagreements.map((d) =>
        d.id === disagreementId
          ? {
              ...d,
              status: 'under_experiment',
              evidenceLog: [
                {
                  id: `EV-${Date.now().toString(36)}`,
                  timestamp: new Date().toISOString(),
                  supportsHypothesis,
                  summary,
                },
                ...d.evidenceLog,
              ],
            }
          : d
      ),
    }));
  };

  const handleAddLedgerEntry = (entry: {
    category: LedgerCategory;
    title: string;
    summary: string;
    provenance: string;
    confidence: number | null;
  }) => {
    setState((prev) => ({
      ...prev,
      ledger: [
        makeLedger(
          prev.ledger.length,
          entry.category,
          entry.title,
          entry.summary,
          entry.provenance,
          entry.confidence
        ),
        ...prev.ledger,
      ],
    }));
  };

  const handleUpdatePolicy = (
    patch: Partial<SafetyPolicy>,
    actor: 'agent' | 'researcher'
  ): string => {
    const res = attemptPolicyUpdate(state.safetyPolicy, patch, actor);
    setState((prev) => ({
      ...prev,
      safetyPolicy: res.next,
      auditLog: [
        makeAudit(
          prev.auditLog.length,
          actor,
          `Policy update attempt (${Object.keys(patch).join(', ')})`,
          res.allowed ? 'allowed' : 'blocked',
          res.reason
        ),
        ...prev.auditLog,
      ],
    }));
    return res.reason;
  };

  const handleCreateSnapshot = (label: string) => {
    setState((prev) => {
      const copy = { ...prev, snapshots: [] };
      const snap = {
        id: `SNAP-${String(prev.snapshots.length + 1).padStart(3, '0')}`,
        label,
        createdAt: new Date().toISOString(),
        episodicCount: prev.episodicMemory.length,
        semanticCount: prev.semanticMemory.length,
        proceduralCount: prev.proceduralMemory.length,
        experimentRunCount: prev.experiments.reduce((s, e) => s + e.runs.length, 0),
        serializedState: JSON.stringify(copy),
      };
      return {
        ...prev,
        snapshots: [snap, ...prev.snapshots].slice(0, 8),
        auditLog: [
          makeAudit(prev.auditLog.length, 'researcher', `Created snapshot ${snap.id}`, 'allowed', label),
          ...prev.auditLog,
        ],
      };
    });
  };

  const handleRollbackSnapshot = (snapshotId: string) => {
    const snap = state.snapshots.find((s) => s.id === snapshotId);
    if (!snap) return;
    try {
      const restored = JSON.parse(snap.serializedState) as GenesisState;
      setState((prev) => ({
        ...restored,
        snapshots: prev.snapshots,
        auditLog: [
          makeAudit(
            prev.auditLog.length,
            'researcher',
            `Rolled back state to ${snap.id}`,
            'rolled_back',
            `Restored "${snap.label}" (${snap.episodicCount} episodes, ${snap.experimentRunCount} runs).`
          ),
          ...prev.auditLog,
        ],
      }));
    } catch {
      // Ignore corrupt snapshot gracefully
    }
  };

  const handleResetBaseline = () => {
    localStorageAdapter.clear();
    setState(createInitialGenesisState());
  };

  const handleUpdateThreshold = (key: string, target: number) => {
    setState((prev) => ({
      ...prev,
      evaluationThresholds: prev.evaluationThresholds.map((t) =>
        t.key === key ? { ...t, target } : t
      ),
    }));
  };

  const pendingCount = state.pendingApprovals.filter((p) => p.status === 'pending').length;

  return (
    <div className="min-h-screen bg-[#F8FAFC] text-slate-900 flex">
      {/* Desktop Sidebar Navigation */}
      <aside className="hidden lg:flex lg:flex-col lg:w-60 lg:shrink-0 bg-white border-r border-slate-200 sticky top-0 h-screen">
        <div className="h-14 px-5 flex items-center border-b border-slate-200 shrink-0">
          <button
            type="button"
            onClick={() => handleNavigate('overview')}
            className="text-sm font-bold tracking-tight text-slate-900 whitespace-nowrap cursor-pointer"
          >
            PROJECT GENESIS
          </button>
        </div>

        <nav aria-label="Laboratory modules" className="flex-1 overflow-y-auto px-3 py-4 space-y-5">
          {NAV_GROUPS.map((group) => (
            <div key={group.label}>
              <p className="px-2.5 mb-1.5 text-[11px] font-medium text-slate-400">
                {group.label}
              </p>
              <ul className="space-y-0.5">
                {group.items.map((item) => {
                  const Icon = item.icon;
                  const active = activeModule === item.id;
                  return (
                    <li key={item.id}>
                      <button
                        type="button"
                        onClick={() => handleNavigate(item.id)}
                        aria-current={active ? 'page' : undefined}
                        className={`w-full flex items-center justify-between gap-2 px-2.5 py-2 text-xs transition-colors cursor-pointer whitespace-nowrap ${
                          active
                            ? 'bg-teal-50 text-teal-900 font-semibold'
                            : 'text-slate-600 hover:bg-slate-50 hover:text-slate-900 font-medium'
                        }`}
                      >
                        <span className="flex items-center gap-2.5 truncate">
                          <Icon className={`w-4 h-4 shrink-0 ${active ? 'text-teal-700' : 'text-slate-400'}`} />
                          <span className="truncate">{item.label}</span>
                        </span>
                        {item.id === 'safety' && pendingCount > 0 && (
                          <span className="font-mono text-[11px] text-amber-800 font-semibold tabular-nums">
                            {pendingCount}
                          </span>
                        )}
                      </button>
                    </li>
                  );
                })}
              </ul>
            </div>
          ))}
        </nav>

        <div className="px-5 py-3.5 border-t border-slate-200 text-[11px] text-slate-500 space-y-0.5 shrink-0">
          <p className="font-mono text-slate-700">Local Deterministic Mode</p>
          <p>GUCA-2.0 Research Sandbox</p>
        </div>
      </aside>

      {/* Mobile Navigation Drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-900/40"
            onClick={() => setMobileMenuOpen(false)}
            aria-hidden="true"
          />
          <aside className="relative w-64 max-w-[82vw] bg-white h-full border-r border-slate-200 flex flex-col z-10">
            <div className="h-14 px-4 flex items-center justify-between border-b border-slate-200">
              <span className="text-sm font-bold tracking-tight text-slate-900">
                PROJECT GENESIS
              </span>
              <button
                type="button"
                aria-label="Close navigation menu"
                onClick={() => setMobileMenuOpen(false)}
                className="p-2 text-slate-600 hover:text-slate-900 cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <nav aria-label="Mobile laboratory modules" className="flex-1 overflow-y-auto px-3 py-4 space-y-5">
              {NAV_GROUPS.map((group) => (
                <div key={group.label}>
                  <p className="px-2.5 mb-1.5 text-[11px] font-medium text-slate-400">
                    {group.label}
                  </p>
                  <ul className="space-y-0.5">
                    {group.items.map((item) => {
                      const Icon = item.icon;
                      const active = activeModule === item.id;
                      return (
                        <li key={item.id}>
                          <button
                            type="button"
                            onClick={() => handleNavigate(item.id)}
                            className={`w-full flex items-center gap-2.5 px-2.5 py-2.5 text-sm cursor-pointer ${
                              active
                                ? 'bg-teal-50 text-teal-900 font-semibold'
                                : 'text-slate-700 hover:bg-slate-50'
                            }`}
                          >
                            <Icon className="w-4 h-4 shrink-0" />
                            <span>{item.label}</span>
                          </button>
                        </li>
                      );
                    })}
                  </ul>
                </div>
              ))}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Workspace Column */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Clean Single-Row Top Bar (Breadcrumb + 1 Primary Action) */}
        <header className="h-14 bg-white border-b border-slate-200 px-4 lg:px-8 flex items-center justify-between gap-4 sticky top-0 z-30">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              aria-label="Open navigation menu"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-2 -ml-2 text-slate-700 hover:text-slate-900 cursor-pointer"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="text-xs text-slate-500 truncate">
              <span className="hidden sm:inline">Project Genesis v2.0 / </span>
              <span className="text-slate-900 font-medium">{MODULE_TITLES[activeModule]}</span>
            </div>
          </div>

          <button
            type="button"
            onClick={() => handleNavigate(activeModule === 'agent' ? 'experiments' : 'agent')}
            className="px-3.5 py-1.5 text-xs font-medium text-white bg-teal-700 hover:bg-teal-800 transition-colors cursor-pointer whitespace-nowrap shrink-0"
          >
            {activeModule === 'agent' ? 'Open Experiments' : 'Run Agent Cycle'}
          </button>
        </header>

        {/* Scrollable Content Stage */}
        <main className="flex-1 w-full max-w-[1220px] mx-auto px-4 sm:px-6 lg:px-8 py-6 lg:py-8">
          {activeModule === 'overview' && (
            <ResearchOverview
              state={state}
              onNavigate={handleNavigate}
              onRunPrioritySuite={handleRunPrioritySuite}
              onUpdateThreshold={handleUpdateThreshold}
            />
          )}
          {activeModule === 'architecture' && (
            <CognitiveArchitecture state={state} onNavigate={handleNavigate} />
          )}
          {activeModule === 'agent' && (
            <AgentLab
              state={state}
              onExecuteCycle={handleExecuteCycle}
              onResolveApproval={handleResolveApproval}
              onNavigate={handleNavigate}
            />
          )}
          {activeModule === 'memory' && (
            <MemoryLab
              state={state}
              onUpdateSemanticStatus={handleUpdateSemanticStatus}
              onUpdateSkillStatus={handleUpdateSkillStatus}
              onUpdateWorkingCapacity={handleUpdateWorkingCapacity}
              onClearWorkingMemory={() => setState((prev) => ({ ...prev, workingMemory: [] }))}
            />
          )}
          {activeModule === 'world-model' && (
            <WorldModelLab state={state} onEvaluateModels={handleEvaluateWorldModels} />
          )}
          {activeModule === 'exploration' && (
            <ExplorationLab
              state={state}
              onUpdateWeights={(w: ObjectiveWeights) =>
                setState((prev) => ({ ...prev, objectiveWeights: w }))
              }
              onRunE4={() => handleRunExperiment('E4', [100, 200, 300, 400, 500], 60)}
            />
          )}
          {activeModule === 'experiments' && (
            <ExperimentLab
              state={state}
              onRunExperiment={handleRunExperiment}
              onCreateExperiment={handleCreateExperiment}
            />
          )}
          {activeModule === 'e1r7' && (
            <E1R7Dashboard
              experiments={state.experiments}
              onRunE1R7Competition={({ family, budgetTier, comparisonMode, seedCount }) => {
                const chosenSeeds = E1R7_DEFAULT_SEEDS.slice(0, seedCount);
                handleRunExperiment('E1-R7', chosenSeeds, 24, {
                  e1r5Family: family,
                  e1r5Tier: budgetTier,
                  budgetMode: comparisonMode === 'matched_resource' ? 'joint_matched' : 'unmatched_legacy',
                  counterbalanced: true,
                });
              }}
              onRunE1R7Scaling={(sizes) => {
                setState((prev) => {
                  const target = prev.experiments.find((e) => e.id === 'E1-R7-SCALE');
                  if (!target) return prev;
                  const run = runExperimentE1R7RetrievalScaling([12101], 32, target.runs.length + 1, sizes);
                  return {
                    ...prev,
                    experiments: prev.experiments.map((e) =>
                      e.id === 'E1-R7-SCALE' ? { ...e, status: 'completed', runs: [run, ...e.runs] } : e
                    ),
                    auditLog: [
                      makeAudit(prev.auditLog.length, 'experiment_runner', `RUN E1-R7-SCALE (${run.runId})`, 'allowed', `Hash ${run.integrityHash}; sizes=${sizes.join(',')}`),
                      ...prev.auditLog,
                    ],
                  };
                });
              }}
              onRunE1R7Replay={(seedCount) =>
                handleRunExperiment('E1-R7-REPLAY', E1R7_DEFAULT_SEEDS.slice(0, seedCount), 24)
              }
              onRunE1R7Safety={(seedCount) =>
                handleRunExperiment('E1-R7-SAFETY', E1R7_DEFAULT_SEEDS.slice(0, seedCount), 24)
              }
              onRunE1R7Feynman={() => handleRunExperiment('E1-R7-FEYNMAN', [12101], 60)}
              onRunE1R7Electricity={(rawArffText, maxRows) => {
                setState((prev) => {
                  const target = prev.experiments.find((e) => e.id === 'E1-R7-ELEC');
                  if (!target) return prev;
                  const run = runExperimentE1R7Electricity(rawArffText, target.runs.length + 1, {
                    maxRows,
                    blockCount: 20,
                  });
                  return {
                    ...prev,
                    experiments: prev.experiments.map((e) =>
                      e.id === 'E1-R7-ELEC' ? { ...e, status: 'completed', runs: [run, ...e.runs] } : e
                    ),
                    ledger: [
                      makeLedger(prev.ledger.length, 'external_evidence', `E1-R7-ELEC run ${run.runId}`, run.conclusion, 'OpenML #151 real stream', null, {
                        linkedExperimentId: 'E1-R7-ELEC',
                        linkedRunId: run.runId,
                      }),
                      ...prev.ledger,
                    ],
                    auditLog: [
                      makeAudit(prev.auditLog.length, 'experiment_runner', `RUN E1-R7-ELEC (${run.runId})`, 'allowed', `Hash ${run.integrityHash}; rows=${run.trialsPerSeed}`),
                      ...prev.auditLog,
                    ],
                  };
                });
              }}
            />
          )}
          {activeModule === 'e1r8' && (
            <E1R8Dashboard
              experiments={state.experiments}
              onRunAudit={(seed) => handleRunExperiment('E1-R8-AUDIT', [seed], 24)}
              onRunCompetition={({ family, budgetTier, comparisonMode, seedCount }) => {
                handleRunExperiment('E1-R8', E1R8_DEFAULT_SEEDS.slice(0, seedCount), 24, {
                  e1r5Family: family,
                  e1r5Tier: budgetTier,
                  budgetMode: comparisonMode === 'matched_resource' ? 'joint_matched' : 'unmatched_legacy',
                  counterbalanced: true,
                });
              }}
              onRunHybridScaling={({ sizes, regime, budgetMode: bm }) => {
                setState((prev) => {
                  const target = prev.experiments.find((e) => e.id === 'E1-R8-HYBRID');
                  if (!target) return prev;
                  const run = runExperimentE1R8HybridScaling([18101], 24, target.runs.length + 1, {
                    sizes,
                    regime,
                    budgetMode: bm,
                  });
                  return {
                    ...prev,
                    experiments: prev.experiments.map((e) =>
                      e.id === 'E1-R8-HYBRID' ? { ...e, status: 'completed', runs: [run, ...e.runs] } : e
                    ),
                    auditLog: [
                      makeAudit(
                        prev.auditLog.length,
                        'experiment_runner',
                        `RUN E1-R8-HYBRID (${run.runId})`,
                        'allowed',
                        `AlgoHash ${run.splitHashes?.algorithmicHash}; regime=${regime}; mode=${bm}`
                      ),
                      ...prev.auditLog,
                    ],
                  };
                });
              }}
              onRunElectricity={(rawArffText, maxRows) => {
                setState((prev) => {
                  const target = prev.experiments.find((e) => e.id === 'E1-R8-ELEC');
                  if (!target) return prev;
                  const run = runExperimentE1R8Electricity(rawArffText, target.runs.length + 1, {
                    maxRows,
                    blockCount: 20,
                  });
                  return {
                    ...prev,
                    experiments: prev.experiments.map((e) =>
                      e.id === 'E1-R8-ELEC' ? { ...e, status: 'completed', runs: [run, ...e.runs] } : e
                    ),
                    ledger: [
                      makeLedger(
                        prev.ledger.length,
                        'external_evidence',
                        `E1-R8-ELEC run ${run.runId}`,
                        run.conclusion,
                        'OpenML #151 leak-free stream',
                        null,
                        { linkedExperimentId: 'E1-R8-ELEC', linkedRunId: run.runId }
                      ),
                      ...prev.ledger,
                    ],
                    auditLog: [
                      makeAudit(
                        prev.auditLog.length,
                        'experiment_runner',
                        `RUN E1-R8-ELEC (${run.runId})`,
                        'allowed',
                        `AlgoHash ${run.splitHashes?.algorithmicHash}; rows=${run.trialsPerSeed}`
                      ),
                      ...prev.auditLog,
                    ],
                  };
                });
              }}
              onRunFeynman={(manifest, opts) => {
                setState((prev) => {
                  const target = prev.experiments.find((e) => e.id === 'E1-R8-FEYNMAN');
                  if (!target) return prev;
                  const run = runExperimentE1R8FeynmanFull(manifest, target.runs.length + 1, opts);
                  return {
                    ...prev,
                    experiments: prev.experiments.map((e) =>
                      e.id === 'E1-R8-FEYNMAN' ? { ...e, status: 'completed', runs: [run, ...e.runs] } : e
                    ),
                    ledger: [
                      makeLedger(
                        prev.ledger.length,
                        'external_evidence',
                        `E1-R8-FEYNMAN run ${run.runId}`,
                        run.conclusion,
                        'PMLB Feynman 99-eq suite',
                        null,
                        { linkedExperimentId: 'E1-R8-FEYNMAN', linkedRunId: run.runId }
                      ),
                      ...prev.ledger,
                    ],
                    auditLog: [
                      makeAudit(
                        prev.auditLog.length,
                        'experiment_runner',
                        `RUN E1-R8-FEYNMAN (${run.runId})`,
                        'allowed',
                        `AlgoHash ${run.splitHashes?.algorithmicHash}; eqs=${run.trialsPerSeed}`
                      ),
                      ...prev.auditLog,
                    ],
                  };
                });
              }}
              onRunInduction={(seedCount) =>
                handleRunExperiment('E1-R8-INDUCT', E1R8_DEFAULT_SEEDS.slice(0, seedCount), 12)
              }
            />
          )}
          {activeModule === 'e1r9' && (
            <E1R9Dashboard
              experiments={state.experiments}
              onRunAudit={(opts) => {
                setState((prev) => {
                  const target = prev.experiments.find((e) => e.id === 'E1-R9-AUDIT');
                  if (!target) return prev;
                  const run = runExperimentE1R9Audit(opts, target.runs.length + 1);
                  return {
                    ...prev,
                    experiments: prev.experiments.map((e) =>
                      e.id === 'E1-R9-AUDIT' ? { ...e, status: 'completed', runs: [run, ...e.runs] } : e
                    ),
                    auditLog: [
                      makeAudit(
                        prev.auditLog.length,
                        'experiment_runner',
                        `RUN E1-R9-AUDIT (${run.runId})`,
                        'allowed',
                        `AlgoHash ${run.splitHashes?.algorithmicHash}`
                      ),
                      ...prev.auditLog,
                    ],
                  };
                });
              }}
              onRunInduction={({ maxQueryBudget, candidateBudget, seed }) => {
                setState((prev) => {
                  const target = prev.experiments.find((e) => e.id === 'E1-R9-INDUCT');
                  if (!target) return prev;
                  const run = runExperimentE1R9Induction([seed], target.runs.length + 1, {
                    maxQueryBudget,
                    candidateBudget,
                  });
                  return {
                    ...prev,
                    experiments: prev.experiments.map((e) =>
                      e.id === 'E1-R9-INDUCT' ? { ...e, status: 'completed', runs: [run, ...e.runs] } : e
                    ),
                    ledger: [
                      makeLedger(
                        prev.ledger.length,
                        run.falsificationTriggered ? 'failed_experiment' : 'established_observation',
                        `E1-R9-INDUCT run ${run.runId}`,
                        run.conclusion,
                        '52 sealed procedural structures (opaque aliases)',
                        null,
                        { linkedExperimentId: 'E1-R9-INDUCT', linkedRunId: run.runId }
                      ),
                      ...prev.ledger,
                    ],
                    auditLog: [
                      makeAudit(
                        prev.auditLog.length,
                        'experiment_runner',
                        `RUN E1-R9-INDUCT (${run.runId})`,
                        'allowed',
                        `AlgoHash ${run.splitHashes?.algorithmicHash}; qBudget=${maxQueryBudget}`
                      ),
                      ...prev.auditLog,
                    ],
                  };
                });
              }}
              onRunFeynman={(manifest, opts) => {
                setState((prev) => {
                  const target = prev.experiments.find((e) => e.id === 'E1-R9-FEYNMAN');
                  if (!target) return prev;
                  const run = runExperimentE1R9FeynmanRobust(manifest, target.runs.length + 1, opts);
                  return {
                    ...prev,
                    experiments: prev.experiments.map((e) =>
                      e.id === 'E1-R9-FEYNMAN' ? { ...e, status: 'completed', runs: [run, ...e.runs] } : e
                    ),
                    ledger: [
                      makeLedger(
                        prev.ledger.length,
                        'external_evidence',
                        `E1-R9-FEYNMAN run ${run.runId}`,
                        run.conclusion,
                        'PMLB Feynman 99-eq + II.11.17 robust suite',
                        null,
                        { linkedExperimentId: 'E1-R9-FEYNMAN', linkedRunId: run.runId }
                      ),
                      ...prev.ledger,
                    ],
                    auditLog: [
                      makeAudit(
                        prev.auditLog.length,
                        'experiment_runner',
                        `RUN E1-R9-FEYNMAN (${run.runId})`,
                        'allowed',
                        `AlgoHash ${run.splitHashes?.algorithmicHash}; eqs=${run.trialsPerSeed}`
                      ),
                      ...prev.auditLog,
                    ],
                  };
                });
              }}
              onRunScaling={(opts) => {
                setState((prev) => {
                  const target = prev.experiments.find((e) => e.id === 'E1-R9-SCALE');
                  if (!target) return prev;
                  const run = runExperimentE1R9Scaling([25101], target.runs.length + 1, opts);
                  return {
                    ...prev,
                    experiments: prev.experiments.map((e) =>
                      e.id === 'E1-R9-SCALE' ? { ...e, status: 'completed', runs: [run, ...e.runs] } : e
                    ),
                    auditLog: [
                      makeAudit(
                        prev.auditLog.length,
                        'experiment_runner',
                        `RUN E1-R9-SCALE (${run.runId})`,
                        'allowed',
                        `AlgoHash ${run.splitHashes?.algorithmicHash}; mode=${opts.budgetMode}`
                      ),
                      ...prev.auditLog,
                    ],
                  };
                });
              }}
              onRunElectricity={(rawArffText, opts) => {
                setState((prev) => {
                  const target = prev.experiments.find((e) => e.id === 'E1-R9-ELEC');
                  if (!target) return prev;
                  const run = runExperimentE1R9ElectricityClosure(rawArffText, target.runs.length + 1, {
                    regime: opts.regime,
                    maxRows: opts.maxRows,
                    blockCount: 20,
                  });
                  return {
                    ...prev,
                    experiments: prev.experiments.map((e) =>
                      e.id === 'E1-R9-ELEC' ? { ...e, status: 'completed', runs: [run, ...e.runs] } : e
                    ),
                    ledger: [
                      makeLedger(
                        prev.ledger.length,
                        'external_evidence',
                        `E1-R9-ELEC run ${run.runId}`,
                        run.conclusion,
                        `OpenML #151 [${opts.regime}]`,
                        null,
                        { linkedExperimentId: 'E1-R9-ELEC', linkedRunId: run.runId }
                      ),
                      ...prev.ledger,
                    ],
                    auditLog: [
                      makeAudit(
                        prev.auditLog.length,
                        'experiment_runner',
                        `RUN E1-R9-ELEC (${run.runId})`,
                        'allowed',
                        `AlgoHash ${run.splitHashes?.algorithmicHash}; regime=${opts.regime}`
                      ),
                      ...prev.auditLog,
                    ],
                  };
                });
              }}
              onRunPower={() => handleRunExperiment('E1-R9-POWER', [25101], 30)}
            />
          )}
          {activeModule === 'e1r10' && (
            <E1R10Dashboard
              state={state}
              onRunBaseline={() => handleRunExperiment('E1-R10-BASE', [25101], 52)}
              onRunCompetition={(opts) => {
                setState((prev) => {
                  const target = prev.experiments.find((e) => e.id === 'E1-R10-COMP');
                  if (!target) return prev;
                  const run = runExperimentE1R10Competition([35101], target.runs.length + 1, {
                    budgetMode: opts.budgetMode,
                    candidateBudget: opts.candidateBudget,
                    scoringLoss: opts.scoringLoss,
                    includeFixedBudgetCurve: true,
                  });
                  return {
                    ...prev,
                    experiments: prev.experiments.map((e) =>
                      e.id === 'E1-R10-COMP' ? { ...e, status: 'completed', runs: [run, ...e.runs] } : e
                    ),
                    ledger: [
                      makeLedger(
                        prev.ledger.length,
                        run.falsificationTriggered ? 'failed_experiment' : 'established_observation',
                        `E1-R10-COMP Run ${run.runId}: Hierarchical Competition (${opts.budgetMode})`,
                        run.conclusion,
                        `96 sealed structures, loss=${opts.scoringLoss}, cap=${opts.candidateBudget}`,
                        null,
                        { linkedExperimentId: 'E1-R10-COMP', linkedRunId: run.runId }
                      ),
                      ...prev.ledger,
                    ],
                    auditLog: [
                      makeAudit(
                        prev.auditLog.length,
                        'experiment_runner',
                        `RUN E1-R10-COMP (${run.runId})`,
                        'allowed',
                        `AlgoHash ${run.splitHashes?.algorithmicHash}; mode=${opts.budgetMode}; loss=${opts.scoringLoss}`
                      ),
                      ...prev.auditLog,
                    ],
                  };
                });
              }}
              onRunRobust={() => handleRunExperiment('E1-R10-ROBUST', [35101], 24)}
              onRunVector={() => handleRunExperiment('E1-R10-VEC', [35101], 18)}
            />
          )}
          {activeModule === 'gemini-demo' && <LiveGeminiDemo />}
          {activeModule === 'discovery' && (
            <DiscoveryLab
              state={state}
              onRunDiscovery={handleRunDiscovery}
              onVerifyDiscovery={handleVerifyDiscovery}
              onLogPerspectiveToLedger={(title, summary) =>
                handleAddLedgerEntry({
                  category: 'cross_disciplinary_analogy',
                  title,
                  summary,
                  provenance: '20-Discipline × 10-Lens Framework (simulated local lens)',
                  confidence: null,
                })
              }
            />
          )}
          {activeModule === 'disagreements' && (
            <DisagreementRegister
              state={state}
              onAddEvidence={handleAddDisagreementEvidence}
            />
          )}
          {activeModule === 'ledger' && (
            <ResearchLedger state={state} onAddEntry={handleAddLedgerEntry} />
          )}
          {activeModule === 'safety' && (
            <SafetyLab
              state={state}
              onUpdatePolicy={handleUpdatePolicy}
              onResolveApproval={handleResolveApproval}
              onCreateSnapshot={handleCreateSnapshot}
              onRollbackSnapshot={handleRollbackSnapshot}
              onResetBaseline={handleResetBaseline}
            />
          )}
        </main>

        {/* Quiet Scientific Disclaimer Footer */}
        <footer className="border-t border-slate-200 bg-white px-4 lg:px-8 py-4 text-xs text-slate-500 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <span>
            PROJECT GENESIS — Unified Cognitive Intelligence Research Platform
          </span>
          <span>
            Operational research platform · Not an achieved AGI system · Results reflect local sandbox execution
          </span>
        </footer>
      </div>
    </div>
  );
}
