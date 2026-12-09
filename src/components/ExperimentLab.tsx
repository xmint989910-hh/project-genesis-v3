import React, { useState } from 'react';
import { Download, Play, Plus } from 'lucide-react';
import { verifyRunIntegrity } from '../engine/experiments';
import { downloadTextFile, experimentToMarkdown, experimentToRawJson } from '../engine/export';
import type {
  BudgetMode,
  E1R4Family,
  E1R4OptimizerMode,
  E1R5BudgetTier,
  E1R5Family,
  ExperimentId,
  ExperimentSpec,
  GenesisState,
  RoutingMode,
  TaskFamily,
} from '../types/genesis';
import { ConfidenceBarChart, MultiLineChart } from './charts/LabCharts';

interface ExperimentLabProps {
  state: GenesisState;
  onRunExperiment: (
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
  ) => void;
  onCreateExperiment: (spec: Omit<ExperimentSpec, 'runs' | 'executable' | 'status'>) => void;
}

const CURVE_COLORS = ['#64748B', '#D97706', '#1D4ED8', '#0F766E', '#7C3AED', '#DC2626'];

export const ExperimentLab: React.FC<ExperimentLabProps> = ({
  state,
  onRunExperiment,
  onCreateExperiment,
}) => {
  const [selectedId, setSelectedId] = useState<string>('E1');
  const [seedInput, setSeedInput] = useState<string>('101, 202, 303, 404, 505');
  const [trialsInput, setTrialsInput] = useState<number>(32);
  const [budgetMode, setBudgetMode] = useState<BudgetMode>('matched_memory');
  const [r2BudgetMode, setR2BudgetMode] = useState<BudgetMode>('joint_matched');
  const [routingMode, setRoutingMode] = useState<RoutingMode>('shared_task_id');
  const [taskFamily, setTaskFamily] = useState<TaskFamily>('correlated_linear');
  const [r2OrderKey, setR2OrderKey] = useState<'latin' | 'forward' | 'reversed'>('latin');
  const [r3Shift, setR3Shift] = useState<number>(3000);
  const [e1r4Family, setE1r4Family] = useState<E1R4Family>('shared_relational');
  const [e1r4Optimizer, setE1r4Optimizer] = useState<E1R4OptimizerMode>('two_timescale');
  const [e1r4OrderKey, setE1r4OrderKey] = useState<'williams' | 'fixed'>('williams');
  const [e1r5Family, setE1r5Family] = useState<E1R5Family>('algebraic_shifted');
  const [e1r5Tier, setE1r5Tier] = useState<E1R5BudgetTier>('medium');
  const [e1r5OrderKey, setE1r5OrderKey] = useState<'williams' | 'fixed'>('williams');
  const [taskOrderKey, setTaskOrderKey] = useState<'forward' | 'reversed'>('forward');
  const [selectedRunIdx, setSelectedRunIdx] = useState<number>(0);
  const [showSeedTraces, setShowSeedTraces] = useState<boolean>(false);
  const [seedError, setSeedError] = useState<string | null>(null);
  const [showNewForm, setShowNewForm] = useState<boolean>(false);

  // New preregistered experiment form fields
  const [newCode, setNewCode] = useState('E11');
  const [newTitle, setNewTitle] = useState('');
  const [newQuestion, setNewQuestion] = useState('');
  const [newHypothesis, setNewHypothesis] = useState('');
  const [newFalsification, setNewFalsification] = useState('');
  const [formError, setFormError] = useState<string | null>(null);

  const selected = state.experiments.find((e) => e.id === selectedId) ?? state.experiments[0];
  const activeRun = selected.runs[selectedRunIdx] ?? selected.runs[0] ?? null;

  const handleSelectExperiment = (exp: ExperimentSpec) => {
    setSelectedId(exp.id);
    setSeedInput(exp.defaultSeeds.join(', '));
    setTrialsInput(exp.defaultTrialsPerSeed);
    setSelectedRunIdx(0);
    setSeedError(null);
  };

  const handleRun = () => {
    const parsed = seedInput
      .split(',')
      .map((s) => Number(s.trim()))
      .filter((n) => Number.isInteger(n) && n >= 0);
    if (parsed.length < 2) {
      setSeedError('Provide at least 2 integer random seeds (comma-separated) for valid confidence intervals.');
      return;
    }
    setSeedError(null);
    const trials = Math.max(12, Math.min(200, trialsInput));
    if (selected.id === 'E1-R2') {
      const taskOrder = r2OrderKey === 'reversed' ? [3, 2, 1, 0] : [0, 1, 2, 3];
      onRunExperiment(selected.id, parsed, trials, {
        budgetMode: r2BudgetMode,
        routingMode,
        taskFamily,
        counterbalanced: r2OrderKey === 'latin',
        taskOrder,
      });
    } else if (selected.id === 'E1-R3' || selected.id === 'E1-R3-ROUTE') {
      const taskOrder = r2OrderKey === 'reversed' ? [3, 2, 1, 0] : [0, 1, 2, 3];
      onRunExperiment(selected.id, parsed, trials, {
        taskFamily,
        counterbalanced: r2OrderKey === 'latin',
        taskOrder,
        domainShift: r3Shift,
      });
    } else if (selected.id === 'E1-R4' || selected.id === 'E1-R4-ABL') {
      onRunExperiment(selected.id, parsed, trials, {
        e1r4Family,
        optimizerMode: e1r4Optimizer,
        counterbalanced: selected.id === 'E1-R4-ABL' ? true : e1r4OrderKey === 'williams',
        taskOrder: [0, 1, 3, 2],
        domainShift: 4000,
      });
    } else if (selected.id === 'E1-R5' || selected.id === 'E1-R5-ABL' || selected.id === 'E1-R5-SCALE' || selected.id === 'E1-R6' || selected.id === 'E1-R6-SCALE') {
      onRunExperiment(selected.id, parsed, trials, {
        e1r5Family,
        e1r5Tier,
        counterbalanced: selected.id === 'E1-R5' || selected.id === 'E1-R6' ? e1r5OrderKey === 'williams' : true,
        taskOrder: [0, 1, 3, 2],
        domainShift: selected.id.startsWith('E1-R6') ? 7000 : 6000,
      });
    } else if (selected.id === 'E1' || selected.id === 'E1-REP') {
      const taskOrder = taskOrderKey === 'reversed' ? [3, 2, 1, 0] : [0, 1, 2, 3];
      onRunExperiment(selected.id, parsed, trials, { budgetMode, taskOrder });
    } else {
      onRunExperiment(selected.id, parsed, trials);
    }
    setSelectedRunIdx(0);
  };

  const handleCreateSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!newTitle.trim() || !newQuestion.trim() || !newHypothesis.trim() || !newFalsification.trim()) {
      setFormError('Complete title, research question, hypothesis, and falsification criteria to preregister.');
      return;
    }
    const id = newCode.trim().toUpperCase() || `E${state.experiments.length + 1}`;
    onCreateExperiment({
      id,
      code: id,
      title: newTitle.trim(),
      phase: 'Custom Preregistration',
      researchQuestion: newQuestion.trim(),
      hypothesis: newHypothesis.trim(),
      alternativeExplanations: ['Requires explicit baseline ablation before claim promotion.'],
      independentVariables: ['Architecture / mechanism condition', 'Random seed'],
      dependentVariables: ['Primary evaluation metric'],
      controlledVariables: ['Compute budget', 'Held-out evaluation environment'],
      baselines: ['Matched-compute baseline'],
      conditions: ['Baseline', 'Proposed condition'],
      datasetOrEnvironment: 'User-defined sandbox protocol (planned interface)',
      evaluationMetrics: ['Primary metric', 'Effect size (Cohen d)'],
      defaultSeeds: [1, 2, 3, 4, 5],
      defaultTrialsPerSeed: 30,
      computeBudget: 0,
      expectedResults: 'Preregistered — awaiting implementation and execution.',
      falsificationCriteria: newFalsification.trim(),
      linkedDisagreementIds: [],
    });
    setNewTitle('');
    setNewQuestion('');
    setNewHypothesis('');
    setNewFalsification('');
    setNewCode(`E${state.experiments.length + 2}`);
    setFormError(null);
    setShowNewForm(false);
    setSelectedId(id);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold text-slate-900">Experiment Laboratory</h1>
          <p className="text-sm text-slate-600 mt-1">
            Preregistered multi-seed experiments with matched budgets, 95% confidence intervals, Cohen&apos;s d effect sizes, and Bonferroni correction. E1–E4 execute live; E5–E10 are staged experimental interfaces.
          </p>
        </div>
        <button
          type="button"
          onClick={() => setShowNewForm((v) => !v)}
          className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-800 bg-white border border-slate-300 hover:bg-slate-50 cursor-pointer whitespace-nowrap self-start"
        >
          <Plus className="w-3.5 h-3.5" />
          {showNewForm ? 'Cancel Preregistration' : 'Preregister Experiment'}
        </button>
      </div>

      {showNewForm && (
        <form onSubmit={handleCreateSubmit} className="bg-white border border-slate-200 p-6 space-y-4">
          <h2 className="text-sm font-semibold text-slate-900">Preregister New Experiment Protocol</h2>
          <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
            <div>
              <label htmlFor="exp-code" className="block text-xs font-medium text-slate-700 mb-1">Code</label>
              <input
                id="exp-code"
                type="text"
                value={newCode}
                onChange={(e) => setNewCode(e.target.value)}
                className="w-full px-3 py-1.5 text-xs font-mono border border-slate-300"
              />
            </div>
            <div className="md:col-span-3">
              <label htmlFor="exp-title" className="block text-xs font-medium text-slate-700 mb-1">Title</label>
              <input
                id="exp-title"
                type="text"
                value={newTitle}
                onChange={(e) => setNewTitle(e.target.value)}
                placeholder="e.g., Selective Replay Under Abrupt Concept Drift"
                className="w-full px-3 py-1.5 text-xs border border-slate-300"
              />
            </div>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div>
              <label htmlFor="exp-rq" className="block text-xs font-medium text-slate-700 mb-1">Research Question</label>
              <textarea
                id="exp-rq"
                rows={2}
                value={newQuestion}
                onChange={(e) => setNewQuestion(e.target.value)}
                className="w-full px-3 py-1.5 text-xs border border-slate-300"
              />
            </div>
            <div>
              <label htmlFor="exp-hyp" className="block text-xs font-medium text-slate-700 mb-1">Preregistered Hypothesis</label>
              <textarea
                id="exp-hyp"
                rows={2}
                value={newHypothesis}
                onChange={(e) => setNewHypothesis(e.target.value)}
                className="w-full px-3 py-1.5 text-xs border border-slate-300"
              />
            </div>
            <div>
              <label htmlFor="exp-fals" className="block text-xs font-medium text-slate-700 mb-1">Falsification Criteria</label>
              <textarea
                id="exp-fals"
                rows={2}
                value={newFalsification}
                onChange={(e) => setNewFalsification(e.target.value)}
                className="w-full px-3 py-1.5 text-xs border border-slate-300"
              />
            </div>
          </div>
          {formError && <p className="text-xs text-rose-700" role="alert">{formError}</p>}
          <button
            type="submit"
            className="px-4 py-2 text-xs font-medium text-white bg-teal-700 hover:bg-teal-800 cursor-pointer"
          >
            Save Preregistration
          </button>
        </form>
      )}

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Experiment Directory List */}
        <aside className="xl:col-span-4 bg-white border border-slate-200 divide-y divide-slate-100">
          <div className="px-4 py-3 bg-slate-50 border-b border-slate-200 text-xs font-semibold text-slate-700">
            Experimental Program (E1–E10)
          </div>
          {state.experiments.map((exp) => {
            const isSelected = exp.id === selected.id;
            return (
              <button
                key={exp.id}
                type="button"
                onClick={() => handleSelectExperiment(exp)}
                className={`w-full text-left px-4 py-3 transition-colors cursor-pointer ${
                  isSelected ? 'bg-teal-50/70 text-slate-900' : 'hover:bg-slate-50 text-slate-700'
                }`}
              >
                <div className="flex items-baseline justify-between gap-2">
                  <span className="text-xs font-semibold text-slate-900">
                    <span className="font-mono text-teal-800 mr-1.5">{exp.code}</span>
                    {exp.title}
                  </span>
                  <span className="text-[11px] font-mono text-slate-500 tabular-nums shrink-0">
                    {exp.runs.length > 0
                      ? `${exp.runs.length} run${exp.runs.length === 1 ? '' : 's'}`
                      : exp.executable
                      ? 'ready'
                      : 'planned'}
                  </span>
                </div>
                <p className="text-[11px] text-slate-500 mt-0.5">{exp.phase}</p>
              </button>
            );
          })}
        </aside>

        {/* Active Experiment Detail & Results */}
        <div className="xl:col-span-8 space-y-6">
          <section className="bg-white border border-slate-200 p-6 space-y-5">
            <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-4">
              <div>
                <p className="text-xs font-mono text-slate-500">
                  {selected.code} · {selected.phase} ·{' '}
                  {selected.executable ? 'Live local sandbox engine' : 'Planned experimental interface'}
                  {selected.frozen ? ' · Frozen preregistration' : ''}
                  {selected.isReplicationOf ? ` · Replication of ${selected.isReplicationOf}` : ''}
                </p>
                <h2 className="text-xl font-semibold text-slate-900 mt-1">{selected.title}</h2>
              </div>
              <div className="flex items-center gap-2 self-start">
                <button
                  type="button"
                  onClick={() =>
                    downloadTextFile(
                      `genesis-${selected.code.toLowerCase()}-raw.json`,
                      experimentToRawJson(selected),
                      'application/json'
                    )
                  }
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 cursor-pointer whitespace-nowrap"
                >
                  <Download className="w-3.5 h-3.5" />
                  Export JSON
                </button>
                <button
                  type="button"
                  onClick={() =>
                    downloadTextFile(
                      `genesis-${selected.code.toLowerCase()}-report.md`,
                      experimentToMarkdown(selected),
                      'text/markdown'
                    )
                  }
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 cursor-pointer whitespace-nowrap"
                >
                  <Download className="w-3.5 h-3.5" />
                  Export Markdown
                </button>
              </div>
            </div>

            <dl className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs border-t border-slate-100 pt-4">
              <div>
                <dt className="font-semibold text-slate-800">Research Question</dt>
                <dd className="text-slate-600 mt-1 leading-relaxed">{selected.researchQuestion}</dd>
              </div>
              <div>
                <dt className="font-semibold text-slate-800">Preregistered Hypothesis</dt>
                <dd className="text-slate-600 mt-1 leading-relaxed">{selected.hypothesis}</dd>
              </div>
              <div>
                <dt className="font-semibold text-slate-800">Falsification Criteria</dt>
                <dd className="text-slate-600 mt-1 leading-relaxed">{selected.falsificationCriteria}</dd>
              </div>
              <div>
                <dt className="font-semibold text-slate-800">Alternative Explanations</dt>
                <dd className="text-slate-600 mt-1 leading-relaxed">
                  {selected.alternativeExplanations.join(' ')}
                </dd>
              </div>
              <div>
                <dt className="font-semibold text-slate-800">Independent &amp; Controlled Variables</dt>
                <dd className="text-slate-600 mt-1">
                  IV: {selected.independentVariables.join(', ')} · CV: {selected.controlledVariables.join(', ')}
                </dd>
              </div>
              <div>
                <dt className="font-semibold text-slate-800">Environment &amp; Baselines</dt>
                <dd className="text-slate-600 mt-1">
                  {selected.datasetOrEnvironment} · Baseline: {selected.baselines.join(', ')}
                </dd>
              </div>
            </dl>

            {/* Execution Configurator */}
            {selected.executable ? (
              <div className="border-t border-slate-200 pt-4 space-y-3">
                <div className="flex flex-col md:flex-row md:items-end gap-3">
                  <div className="flex-1">
                    <label htmlFor="exp-seeds" className="block text-xs font-medium text-slate-700 mb-1">
                      Random Seeds (comma-separated integers)
                    </label>
                    <input
                      id="exp-seeds"
                      type="text"
                      value={seedInput}
                      onChange={(e) => setSeedInput(e.target.value)}
                      className="w-full px-3 py-2 text-xs font-mono border border-slate-300 bg-white"
                    />
                  </div>
                  <div className="w-36">
                    <label htmlFor="exp-trials" className="block text-xs font-medium text-slate-700 mb-1">
                      {selected.id === 'E3' ? 'Samples / Env' : 'Steps / Seed'}
                    </label>
                    <input
                      id="exp-trials"
                      type="number"
                      min={12}
                      max={200}
                      value={trialsInput}
                      onChange={(e) => setTrialsInput(Number(e.target.value) || 30)}
                      className="w-full px-3 py-2 text-xs font-mono tabular-nums border border-slate-300 bg-white"
                    />
                  </div>
                  <button
                    type="button"
                    onClick={handleRun}
                    className="inline-flex items-center justify-center gap-2 px-4 py-2 text-xs font-medium text-white bg-teal-700 hover:bg-teal-800 transition-colors cursor-pointer whitespace-nowrap"
                  >
                    <Play className="w-3.5 h-3.5" />
                    Run {selected.code} Benchmark
                  </button>
                </div>
                {(selected.id === 'E1' || selected.id === 'E1-REP') && (
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
                    <div>
                      <label htmlFor="exp-budget-mode" className="block text-xs font-medium text-slate-700 mb-1">
                        Budget Matching Mode
                      </label>
                      <select
                        id="exp-budget-mode"
                        value={budgetMode}
                        onChange={(e) => setBudgetMode(e.target.value as BudgetMode)}
                        className="w-full px-3 py-1.5 text-xs font-mono border border-slate-300 bg-white"
                      >
                        <option value="matched_memory">matched_memory (≤ 128 floats)</option>
                        <option value="matched_compute">matched_compute (equal gradient ops)</option>
                        <option value="unmatched_legacy">unmatched_legacy (unconstrained)</option>
                      </select>
                    </div>
                    <div>
                      <label htmlFor="exp-task-order" className="block text-xs font-medium text-slate-700 mb-1">
                        Task Sequence Order
                      </label>
                      <select
                        id="exp-task-order"
                        value={taskOrderKey}
                        onChange={(e) => setTaskOrderKey(e.target.value as 'forward' | 'reversed')}
                        className="w-full px-3 py-1.5 text-xs font-mono border border-slate-300 bg-white"
                      >
                        <option value="forward">Forward (T1 → T2 → T3 → T4)</option>
                        <option value="reversed">Reversed (T4 → T3 → T2 → T1)</option>
                      </select>
                    </div>
                  </div>
                )}
                {selected.id === 'E1-R2' && (
                  <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 pt-1">
                    <div>
                      <label htmlFor="r2-routing" className="block text-xs font-medium text-slate-700 mb-1">
                        Routing Control (Exp A)
                      </label>
                      <select
                        id="r2-routing"
                        value={routingMode}
                        onChange={(e) => setRoutingMode(e.target.value as RoutingMode)}
                        className="w-full px-2.5 py-1.5 text-xs font-mono border border-slate-300 bg-white"
                      >
                        <option value="shared_task_id">shared_task_id (all 4 get ID)</option>
                        <option value="blind_no_task_id">blind_no_task_id (none get ID)</option>
                      </select>
                    </div>
                    <div>
                      <label htmlFor="r2-budget" className="block text-xs font-medium text-slate-700 mb-1">
                        Budget Parity (Exp B &amp; C)
                      </label>
                      <select
                        id="r2-budget"
                        value={r2BudgetMode}
                        onChange={(e) => setR2BudgetMode(e.target.value as BudgetMode)}
                        className="w-full px-2.5 py-1.5 text-xs font-mono border border-slate-300 bg-white"
                      >
                        <option value="joint_matched">joint_matched (exact mem + ops)</option>
                        <option value="matched_compute">matched_compute (equal ops)</option>
                        <option value="matched_memory">matched_memory (cap ≤ 116/160)</option>
                      </select>
                    </div>
                    <div>
                      <label htmlFor="r2-family" className="block text-xs font-medium text-slate-700 mb-1">
                        Task Family (Exp D)
                      </label>
                      <select
                        id="r2-family"
                        value={taskFamily}
                        onChange={(e) => setTaskFamily(e.target.value as TaskFamily)}
                        className="w-full px-2.5 py-1.5 text-xs font-mono border border-slate-300 bg-white"
                      >
                        <option value="correlated_linear">correlated_linear</option>
                        <option value="orthogonal_linear">orthogonal_linear</option>
                        <option value="shifted_clusters">shifted_clusters</option>
                      </select>
                    </div>
                    <div>
                      <label htmlFor="r2-order" className="block text-xs font-medium text-slate-700 mb-1">
                        Task Sequence (Exp D)
                      </label>
                      <select
                        id="r2-order"
                        value={r2OrderKey}
                        onChange={(e) => setR2OrderKey(e.target.value as 'latin' | 'forward' | 'reversed')}
                        className="w-full px-2.5 py-1.5 text-xs font-mono border border-slate-300 bg-white"
                      >
                        <option value="latin">4×4 Latin Square (balanced)</option>
                        <option value="forward">Forward (T1→T2→T3→T4)</option>
                        <option value="reversed">Reversed (T4→T3→T2→T1)</option>
                      </select>
                    </div>
                  </div>
                )}
                {(selected.id === 'E1-R3' || selected.id === 'E1-R3-ROUTE') && (
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-1">
                    <div>
                      <label htmlFor="r3-family" className="block text-xs font-medium text-slate-700 mb-1">
                        Task Family
                      </label>
                      <select
                        id="r3-family"
                        value={taskFamily}
                        onChange={(e) => setTaskFamily(e.target.value as TaskFamily)}
                        className="w-full px-2.5 py-1.5 text-xs font-mono border border-slate-300 bg-white"
                      >
                        <option value="correlated_linear">correlated_linear (overlapping)</option>
                        <option value="shifted_clusters">shifted_clusters (separable)</option>
                        <option value="orthogonal_linear">orthogonal_linear</option>
                      </select>
                    </div>
                    <div>
                      <label htmlFor="r3-order" className="block text-xs font-medium text-slate-700 mb-1">
                        Task Sequence
                      </label>
                      <select
                        id="r3-order"
                        value={r2OrderKey}
                        onChange={(e) => setR2OrderKey(e.target.value as 'latin' | 'forward' | 'reversed')}
                        className="w-full px-2.5 py-1.5 text-xs font-mono border border-slate-300 bg-white"
                      >
                        <option value="latin">4×4 Latin Square (balanced)</option>
                        <option value="forward">Forward (T1→T2→T3→T4)</option>
                        <option value="reversed">Reversed (T4→T3→T2→T1)</option>
                      </select>
                    </div>
                    <div>
                      <label htmlFor="r3-shift" className="block text-xs font-medium text-slate-700 mb-1">
                        Task Instance Set
                      </label>
                      <select
                        id="r3-shift"
                        value={r3Shift}
                        onChange={(e) => setR3Shift(Number(e.target.value))}
                        className="w-full px-2.5 py-1.5 text-xs font-mono border border-slate-300 bg-white"
                      >
                        <option value={3000}>Fresh v2.3 instances (+3000)</option>
                        <option value={2000}>E1-R2 comparison shift (+2000)</option>
                      </select>
                    </div>
                  </div>
                )}
                {(selected.id === 'E1-R4' || selected.id === 'E1-R4-ABL') && (
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-1">
                    <div>
                      <label htmlFor="r4-family" className="block text-xs font-medium text-slate-700 mb-1">
                        Environment Family
                      </label>
                      <select
                        id="r4-family"
                        value={e1r4Family}
                        onChange={(e) => setE1r4Family(e.target.value as E1R4Family)}
                        className="w-full px-2.5 py-1.5 text-xs font-mono border border-slate-300 bg-white"
                      >
                        <option value="shared_relational">shared_relational</option>
                        <option value="disjoint_relational">disjoint_relational</option>
                        <option value="noisy_distractor">noisy_distractor</option>
                      </select>
                    </div>
                    <div>
                      <label htmlFor="r4-opt" className="block text-xs font-medium text-slate-700 mb-1">
                        Optimizer (H2 Control)
                      </label>
                      <select
                        id="r4-opt"
                        value={e1r4Optimizer}
                        onChange={(e) => setE1r4Optimizer(e.target.value as E1R4OptimizerMode)}
                        className="w-full px-2.5 py-1.5 text-xs font-mono border border-slate-300 bg-white"
                      >
                        <option value="two_timescale">two_timescale</option>
                        <option value="sgd">uniform_sgd</option>
                        <option value="adam">adam (adaptive)</option>
                      </select>
                    </div>
                    {selected.id === 'E1-R4' && (
                      <div>
                        <label htmlFor="r4-order" className="block text-xs font-medium text-slate-700 mb-1">
                          Counterbalancing
                        </label>
                        <select
                          id="r4-order"
                          value={e1r4OrderKey}
                          onChange={(e) => setE1r4OrderKey(e.target.value as 'williams' | 'fixed')}
                          className="w-full px-2.5 py-1.5 text-xs font-mono border border-slate-300 bg-white"
                        >
                          <option value="williams">Williams 4×4 (0132, 1203, 2310, 3021)</option>
                          <option value="fixed">Fixed [0132]</option>
                        </select>
                      </div>
                    )}
                  </div>
                )}
                {(selected.id === 'E1-R5' || selected.id === 'E1-R5-ABL' || selected.id === 'E1-R5-SCALE' || selected.id === 'E1-R6' || selected.id === 'E1-R6-SCALE') && (
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 pt-1">
                    <div>
                      <label htmlFor="r5-family" className="block text-xs font-medium text-slate-700 mb-1">
                        Environment Family
                      </label>
                      <select
                        id="r5-family"
                        value={e1r5Family}
                        onChange={(e) => setE1r5Family(e.target.value as E1R5Family)}
                        className="w-full px-2.5 py-1.5 text-xs font-mono border border-slate-300 bg-white"
                      >
                        <option value="algebraic_shifted">algebraic_shifted</option>
                        <option value="conditional_branching">conditional_branching</option>
                        <option value="adversarial_sources">adversarial_sources</option>
                      </select>
                    </div>
                    {selected.id !== 'E1-R5-SCALE' && selected.id !== 'E1-R6-SCALE' && (
                      <div>
                        <label htmlFor="r5-tier" className="block text-xs font-medium text-slate-700 mb-1">
                          Resource Tier (No Padding)
                        </label>
                        <select
                          id="r5-tier"
                          value={e1r5Tier}
                          onChange={(e) => setE1r5Tier(e.target.value as E1R5BudgetTier)}
                          className="w-full px-2.5 py-1.5 text-xs font-mono border border-slate-300 bg-white"
                        >
                          <option value="low">low</option>
                          <option value="medium">medium</option>
                          <option value="high">high</option>
                        </select>
                      </div>
                    )}
                    {(selected.id === 'E1-R5' || selected.id === 'E1-R6') && (
                      <div>
                        <label htmlFor="r5-order" className="block text-xs font-medium text-slate-700 mb-1">
                          Counterbalancing
                        </label>
                        <select
                          id="r5-order"
                          value={e1r5OrderKey}
                          onChange={(e) => setE1r5OrderKey(e.target.value as 'williams' | 'fixed')}
                          className="w-full px-2.5 py-1.5 text-xs font-mono border border-slate-300 bg-white"
                        >
                          <option value="williams">Williams 4×4 (0132, 1203, 2310, 3021)</option>
                          <option value="fixed">Fixed [0132]</option>
                        </select>
                      </div>
                    )}
                  </div>
                )}
                {seedError && <p className="text-xs text-rose-700" role="alert">{seedError}</p>}
              </div>
            ) : (
              <div className="border-t border-slate-200 pt-4 text-xs text-slate-600 bg-slate-50 p-4 border">
                <strong className="text-slate-900">Honest interface status: </strong>
                {selected.expectedResults}
              </div>
            )}
          </section>

          {/* Empirical Run Results */}
          {activeRun && (
            <section className="bg-white border border-slate-200 p-6 space-y-6">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-100 pb-4">
                <div>
                  <p className="text-xs font-mono text-teal-800">
                    Simulated Deterministic Sandbox · {activeRun.runId} · v{activeRun.version} · {activeRun.durationMs}ms
                  </p>
                  <h3 className="text-base font-semibold text-slate-900 mt-0.5">
                    Empirical Results ({activeRun.seeds.length} seeds · Bonferroni α = {activeRun.bonferroniAlpha})
                  </h3>
                </div>
                {selected.runs.length > 1 && (
                  <select
                    aria-label="Select historical experiment run"
                    value={selectedRunIdx}
                    onChange={(e) => setSelectedRunIdx(Number(e.target.value))}
                    className="px-2.5 py-1.5 text-xs font-mono border border-slate-300 bg-white"
                  >
                    {selected.runs.map((r, idx) => (
                      <option key={r.runId} value={idx}>
                        {r.runId} (v{r.version}, n={r.seeds.length} seeds)
                      </option>
                    ))}
                  </select>
                )}
              </div>

              <div className="bg-slate-50 border border-slate-200 p-4 text-xs text-slate-800 leading-relaxed space-y-1.5">
                <p className="font-mono font-semibold text-slate-900">
                  Verdict:{' '}
                  {activeRun.falsificationTriggered ? (
                    <span className="text-rose-700">Falsification threshold triggered (negative result preserved)</span>
                  ) : activeRun.hypothesisSupported ? (
                    <span className="text-emerald-700">Hypothesis supported in local sandbox</span>
                  ) : (
                    <span className="text-amber-700">Inconclusive — further evidence needed</span>
                  )}
                </p>
                <p>{activeRun.conclusion}</p>
                {activeRun.matchingNotes && (
                  <p className="text-[11px] text-slate-600 pt-1 border-t border-slate-200">
                    <span className="font-semibold text-slate-800">Matching &amp; confounds: </span>
                    {activeRun.matchingNotes}
                  </p>
                )}
                {activeRun.compositeEquation && (
                  <p className="text-[11px] font-mono text-slate-600 pt-1 border-t border-slate-200">
                    {activeRun.compositeEquation}
                  </p>
                )}
                <div className="flex flex-wrap gap-x-5 gap-y-1 pt-1 border-t border-slate-200 font-mono text-[11px] text-slate-600 tabular-nums">
                  {activeRun.routingMode && <span>Routing: {activeRun.routingMode}</span>}
                  {activeRun.budgetMode && <span>Mode: {activeRun.budgetMode}</span>}
                  {activeRun.taskFamily && <span>Family: {activeRun.taskFamily}</span>}
                  {activeRun.counterbalanced ? (
                    <span>Order: {activeRun.orderDesignLabel ?? '4×4 Latin Square'}</span>
                  ) : activeRun.taskOrder ? (
                    <span>Order: {activeRun.taskOrder.map((t) => `T${t + 1}`).join('→')}</span>
                  ) : null}
                  {activeRun.powerEstimate !== undefined && (
                    <span>
                      Est. power: {(activeRun.powerEstimate * 100).toFixed(1)}%
                      {activeRun.minSeedsFor80Power ? ` (n≥${activeRun.minSeedsFor80Power}/group for 80%)` : ''}
                    </span>
                  )}
                  {activeRun.integrityHash && (
                    <span>
                      Integrity:{' '}
                      <span
                        className={
                          verifyRunIntegrity(activeRun) ? 'text-emerald-700 font-semibold' : 'text-rose-700 font-semibold'
                        }
                      >
                        {verifyRunIntegrity(activeRun) ? 'VERIFIED' : 'TAMPERED'}
                      </span>{' '}
                      ({activeRun.integrityHash})
                    </span>
                  )}
                </div>
              </div>

              <ConfidenceBarChart
                title={activeRun.primaryMetricLabel}
                subtitle={`Seeds: [${activeRun.seeds.join(', ')}] · Total compute ops: ${activeRun.computeBudget}`}
                lowerIsBetter={!activeRun.conditions[0].metrics[activeRun.primaryMetricKey].higherIsBetter}
                data={activeRun.conditions.map((c, idx) => {
                  const m = c.metrics[activeRun.primaryMetricKey];
                  return {
                    label: c.label,
                    shortLabel: c.label.length > 28 ? `${c.label.slice(0, 27)}…` : c.label,
                    mean: m.mean,
                    ciLow: m.ci95Low,
                    ciHigh: m.ci95High,
                    unit: m.unit,
                    highlight: idx === activeRun.conditions.length - 1 || (selected.id === 'E3' && c.conditionId === 'discrete_causal'),
                  };
                })}
              />

              {activeRun.conditions.some((c) => c.curve && c.curve.length >= 2) && (
                <MultiLineChart
                  title="Sequential Trajectory Across Tasks / Checkpoints"
                  xLabel="Task / Checkpoint"
                  yLabel={activeRun.conditions[0].metrics[activeRun.primaryMetricKey].unit}
                  series={activeRun.conditions.map((c, idx) => ({
                    id: c.conditionId,
                    label: c.label.length > 26 ? `${c.label.slice(0, 25)}…` : c.label,
                    color: CURVE_COLORS[idx % CURVE_COLORS.length],
                    dashed: idx === 0,
                    points: c.curve ?? [],
                  }))}
                />
              )}

              {/* Full Statistical Table */}
              <div className="overflow-x-auto border-t border-slate-100 pt-4">
                <table className="w-full text-left text-xs border-collapse">
                  <thead>
                    <tr className="border-b border-slate-200 bg-slate-50 text-slate-500">
                      <th className="py-2 px-3">Condition</th>
                      {Object.keys(activeRun.conditions[0].metrics).map((k) => (
                        <th key={k} className="py-2 px-3 text-right capitalize">
                          {k.replace(/([A-Z])/g, ' $1')}
                        </th>
                      ))}
                      <th className="py-2 px-3 text-right">Cohen&apos;s d</th>
                      <th className="py-2 px-3 text-right">Welch t</th>
                      <th className="py-2 px-3 text-right">p-value</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                    {activeRun.conditions.map((c) => (
                      <tr key={c.conditionId} className="hover:bg-slate-50/70">
                        <td className="py-2.5 px-3 font-sans font-medium text-slate-900">{c.label}</td>
                        {Object.entries(c.metrics).map(([mk, mv]) => (
                          <td key={mk} className="py-2.5 px-3 text-right text-slate-700 whitespace-nowrap">
                            {mv.mean} <span className="text-slate-400 text-[10px]">±{mv.stdDev}</span>
                          </td>
                        ))}
                        <td className="py-2.5 px-3 text-right text-slate-800">
                          {c.effectSizeVsBaseline ?? 0}
                        </td>
                        <td className="py-2.5 px-3 text-right text-slate-700">
                          {c.tStatVsBaseline ?? 0}
                          {c.significantAfterBonferroni ? '*' : ''}
                        </td>
                        <td className="py-2.5 px-3 text-right text-slate-700 whitespace-nowrap">
                          {c.pValueVsBaseline !== undefined
                            ? c.pValueVsBaseline < 0.0001
                              ? '<0.0001'
                              : c.pValueVsBaseline.toFixed(4)
                            : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="text-[11px] text-slate-500 mt-2">
                  * Exact two-tailed{' '}
                  {activeRun.pairwiseContrasts?.[0]?.testType === 'paired'
                    ? 'Paired Student-t'
                    : 'Welch-Satterthwaite'}{' '}
                  p &lt; Bonferroni-adjusted α ({activeRun.bonferroniAlpha}). Statistical significance does not automatically imply practical importance or real-world scaling generalization.
                </p>
              </div>

              {/* Per-Task & Resource Audit Breakdown (when present, e.g. E1 / E1-REP) */}
              {activeRun.conditions.some((c) => c.perTaskRetention || c.actualStorageFloats !== undefined) && (
                <div className="overflow-x-auto border-t border-slate-100 pt-4">
                  <p className="text-xs font-semibold text-slate-800 mb-2">
                    Per-Task Retention &amp; Measured Resource Audit
                  </p>
                  <table className="w-full text-left text-xs border-collapse">
                    <thead>
                      <tr className="border-b border-slate-200 bg-slate-50 text-slate-500">
                        <th className="py-2 px-3">Condition</th>
                        <th className="py-2 px-3 text-right">T1 (%)</th>
                        <th className="py-2 px-3 text-right">T2 (%)</th>
                        <th className="py-2 px-3 text-right">T3 (%)</th>
                        <th className="py-2 px-3 text-right">T4 (%)</th>
                        <th className="py-2 px-3 text-right">Held-Out (%)</th>
                        <th className="py-2 px-3 text-right">Storage (floats)</th>
                        <th className="py-2 px-3 text-right">Compute (ops)</th>
                        <th className="py-2 px-3 text-right">Replay updates</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                      {activeRun.conditions.map((c) => (
                        <tr key={`${c.conditionId}-res`} className="hover:bg-slate-50/70">
                          <td className="py-2 px-3 font-sans font-medium text-slate-900">{c.label}</td>
                          {[0, 1, 2, 3].map((ti) => (
                            <td key={ti} className="py-2 px-3 text-right text-slate-700">
                              {c.perTaskRetention?.[ti] !== undefined ? c.perTaskRetention[ti].toFixed(1) : '—'}
                            </td>
                          ))}
                          <td className="py-2 px-3 text-right text-slate-700">
                            {c.heldOutRetention ? `${c.heldOutRetention.mean} ±${c.heldOutRetention.stdDev}` : '—'}
                          </td>
                          <td className="py-2 px-3 text-right text-slate-800 whitespace-nowrap">
                            {c.actualStorageFloats ?? '—'}
                            {c.storageUtilizationPct !== undefined && (
                              <span className="text-slate-400 text-[10px]"> ({c.storageUtilizationPct}%)</span>
                            )}
                          </td>
                          <td className="py-2 px-3 text-right text-slate-800 whitespace-nowrap">
                            {c.actualComputeOps ?? '—'}
                            {c.evalComputeOps ? (
                              <span className="text-slate-400 text-[10px]"> ({c.trainComputeOps}+{c.evalComputeOps})</span>
                            ) : null}
                          </td>
                          <td className="py-2 px-3 text-right text-slate-700">
                            {c.replayUpdatesApplied ?? 0}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {/* 2×2 Factorial Decomposition (E1-R3) */}
              {activeRun.factorialSummary && (
                <div className="border-t border-slate-100 pt-4">
                  <p className="text-xs font-semibold text-slate-800 mb-2">
                    2×2 Factorial Decomposition (Architecture × Learning-Rate Decoupling)
                  </p>
                  <div className="grid grid-cols-2 sm:grid-cols-5 border border-slate-200 divide-x divide-y sm:divide-y-0 divide-slate-200 text-xs font-mono tabular-nums bg-slate-50/50">
                    <div className="p-2.5">
                      <p className="font-sans text-[11px] text-slate-500">LR Effect (Mono B−A)</p>
                      <p className="font-semibold text-slate-900 mt-0.5">
                        {activeRun.factorialSummary.lrEffectMonolithic >= 0 ? '+' : ''}
                        {activeRun.factorialSummary.lrEffectMonolithic} pp
                      </p>
                    </div>
                    <div className="p-2.5">
                      <p className="font-sans text-[11px] text-slate-500">LR Effect (E-S-P D−E)</p>
                      <p className="font-semibold text-slate-900 mt-0.5">
                        {activeRun.factorialSummary.lrEffectESP >= 0 ? '+' : ''}
                        {activeRun.factorialSummary.lrEffectESP} pp
                      </p>
                    </div>
                    <div className="p-2.5">
                      <p className="font-sans text-[11px] text-slate-500">Arch (2-Rate D−B)</p>
                      <p className="font-semibold text-teal-800 mt-0.5">
                        {activeRun.factorialSummary.archEffectTwoTimescale >= 0 ? '+' : ''}
                        {activeRun.factorialSummary.archEffectTwoTimescale} pp
                      </p>
                    </div>
                    <div className="p-2.5">
                      <p className="font-sans text-[11px] text-slate-500">Arch (Uniform E−A)</p>
                      <p className="font-semibold text-teal-800 mt-0.5">
                        {activeRun.factorialSummary.archEffectUniform >= 0 ? '+' : ''}
                        {activeRun.factorialSummary.archEffectUniform} pp
                      </p>
                    </div>
                    <div className="p-2.5">
                      <p className="font-sans text-[11px] text-slate-500">Interaction</p>
                      <p className="font-semibold text-slate-900 mt-0.5">
                        {activeRun.factorialSummary.interaction} pp
                      </p>
                    </div>
                  </div>
                </div>
              )}

              {/* Competing Explanations Verdict (H1 / H2 / H3 for E1-R4) */}
              {activeRun.competingHypotheses && activeRun.competingHypotheses.length > 0 && (
                <div className="border-t border-slate-100 pt-4">
                  <p className="text-xs font-semibold text-slate-800 mb-2">
                    Competing Explanations Audit ({activeRun.orderDesignLabel ?? 'Williams 4×4'})
                  </p>
                  <div className="grid grid-cols-1 md:grid-cols-3 border border-slate-200 divide-y md:divide-y-0 md:divide-x divide-slate-200 text-xs bg-slate-50/40">
                    {activeRun.competingHypotheses.map((h) => (
                      <div key={h.id} className="p-3 space-y-1">
                        <div className="flex items-center justify-between gap-2">
                          <span className="font-mono font-semibold text-slate-900">{h.id}</span>
                          <span
                            className={`font-mono text-[11px] uppercase font-semibold ${
                              h.status === 'supported'
                                ? 'text-teal-800'
                                : h.status === 'rejected'
                                ? 'text-rose-700'
                                : 'text-amber-700'
                            }`}
                          >
                            {h.status}
                          </span>
                        </div>
                        <p className="font-medium text-slate-800 leading-snug">{h.label}</p>
                        <p className="text-[11px] text-slate-600 leading-relaxed">{h.evidence}</p>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Deep Composition by Depth (2→5) Breakdown (E1-R5) */}
              {activeRun.depthBreakdown && activeRun.depthBreakdown.length > 0 && (
                <div className="overflow-x-auto border-t border-slate-100 pt-4">
                  <p className="text-xs font-semibold text-slate-800 mb-2">
                    Deep Skill Composition Accuracy by Depth (2 → 5) &amp; Newly Induced Operators (%)
                  </p>
                  <table className="w-full text-left text-xs border-collapse">
                    <thead>
                      <tr className="border-b border-slate-200 bg-slate-50 text-slate-500">
                        <th className="py-2 px-3">Condition</th>
                        <th className="py-2 px-3 text-right">Depth 2</th>
                        <th className="py-2 px-3 text-right">Depth 3</th>
                        <th className="py-2 px-3 text-right">Depth 4</th>
                        <th className="py-2 px-3 text-right">Depth 5</th>
                        <th className="py-2 px-3 text-right">With Novel Op</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                      {activeRun.depthBreakdown.map((row) => (
                        <tr key={row.conditionId} className="hover:bg-slate-50/70">
                          <td className="py-2 px-3 font-sans font-medium text-slate-900">{row.label}</td>
                          <td className="py-2 px-3 text-right text-slate-700">{row.depth2.toFixed(2)}</td>
                          <td className="py-2 px-3 text-right text-slate-700">{row.depth3.toFixed(2)}</td>
                          <td className="py-2 px-3 text-right text-slate-700">{row.depth4.toFixed(2)}</td>
                          <td className="py-2 px-3 text-right text-slate-700">{row.depth5.toFixed(2)}</td>
                          <td className="py-2 px-3 text-right font-semibold text-teal-800">{row.withNovelOp.toFixed(2)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {/* Resource-Performance Pareto Frontier Table (E1-R5-SCALE) */}
              {activeRun.paretoPoints && activeRun.paretoPoints.length > 0 && (
                <div className="overflow-x-auto border-t border-slate-100 pt-4">
                  <p className="text-xs font-semibold text-slate-800 mb-2">
                    Resource-Performance Scaling &amp; Pareto Frontier ({activeRun.paretoPoints.length} configs · zero artificial padding)
                  </p>
                  <table className="w-full text-left text-xs border-collapse">
                    <thead>
                      <tr className="border-b border-slate-200 bg-slate-50 text-slate-500">
                        <th className="py-2 px-3">Tier</th>
                        <th className="py-2 px-3">Condition</th>
                        <th className="py-2 px-3 text-right">Composite (%)</th>
                        <th className="py-2 px-3 text-right">Allocated Floats</th>
                        <th className="py-2 px-3 text-right">Total FLOPs</th>
                        <th className="py-2 px-3 text-right">Memory Pareto</th>
                        <th className="py-2 px-3 text-right">Compute Pareto</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                      {activeRun.paretoPoints.map((pt) => (
                        <tr key={`${pt.tier}-${pt.conditionId}`} className="hover:bg-slate-50/70">
                          <td className="py-2 px-3 uppercase text-slate-500">{pt.tier}</td>
                          <td className="py-2 px-3 font-sans font-medium text-slate-900">{pt.label}</td>
                          <td className="py-2 px-3 text-right font-semibold text-slate-900">{pt.capabilityPct.toFixed(2)}</td>
                          <td className="py-2 px-3 text-right text-slate-700">{pt.allocatedFloats}</td>
                          <td className="py-2 px-3 text-right text-slate-700">{pt.totalScalarFlops}</td>
                          <td className="py-2 px-3 text-right">
                            {pt.paretoMemory ? <span className="text-teal-800 font-semibold">FRONTIER</span> : <span className="text-slate-400">—</span>}
                          </td>
                          <td className="py-2 px-3 text-right">
                            {pt.paretoCompute ? <span className="text-teal-800 font-semibold">FRONTIER</span> : <span className="text-slate-400">—</span>}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {/* Full Scalar FLOPs & Memory Overhead Breakdown (E1-R3 Adam audit & E1-R4) */}
              {activeRun.conditions.some((c) => c.resourceBreakdown) && (
                <div className="overflow-x-auto border-t border-slate-100 pt-4">
                  <p className="text-xs font-semibold text-slate-800 mb-2">
                    Audited Compute &amp; Storage Breakdown (per seed)
                  </p>
                  <table className="w-full text-left text-[11px] border-collapse">
                    <thead>
                      <tr className="border-b border-slate-200 bg-slate-50 text-slate-500">
                        <th className="py-1.5 px-2">Condition</th>
                        <th className="py-1.5 px-2 text-right">Train</th>
                        <th className="py-1.5 px-2 text-right">Index</th>
                        <th className="py-1.5 px-2 text-right">Retr.</th>
                        <th className="py-1.5 px-2 text-right">Replay</th>
                        <th className="py-1.5 px-2 text-right">Maint.</th>
                        <th className="py-1.5 px-2 text-right">Opt. Ovhd</th>
                        <th className="py-1.5 px-2 text-right">Total FLOPs</th>
                        <th className="py-1.5 px-2 text-right">Usable / Idx / Opt (flt)</th>
                        <th className="py-1.5 px-2 text-right">Lat. (µs)</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                      {activeRun.conditions.map((c) => {
                        const rb = c.resourceBreakdown;
                        if (!rb) return null;
                        return (
                          <tr key={`${c.conditionId}-rb`} className="hover:bg-slate-50/70">
                            <td className="py-1.5 px-2 font-sans font-medium text-slate-800 whitespace-nowrap">{c.label}</td>
                            <td className="py-1.5 px-2 text-right text-slate-700">{rb.trainOps}</td>
                            <td className="py-1.5 px-2 text-right text-slate-700">{rb.indexingOps}</td>
                            <td className="py-1.5 px-2 text-right text-slate-700">{rb.retrievalOps}</td>
                            <td className="py-1.5 px-2 text-right text-slate-700">{rb.replayOps}</td>
                            <td className="py-1.5 px-2 text-right text-slate-700">{rb.maintenanceOps}</td>
                            <td className="py-1.5 px-2 text-right text-amber-800">{rb.optimizerOverheadOps}</td>
                            <td className="py-1.5 px-2 text-right font-semibold text-slate-900">{rb.totalScalarFlops}</td>
                            <td className="py-1.5 px-2 text-right text-slate-700">
                              {rb.usableFloats} / {rb.indexOverheadFloats} / {rb.optimizerStateFloats}
                            </td>
                            <td className="py-1.5 px-2 text-right text-slate-700">{rb.avgRetrievalLatencyUs}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}

              {/* Pairwise Contrasts (Welch or Paired + TOST Equivalence) */}
              {activeRun.pairwiseContrasts && activeRun.pairwiseContrasts.length > 0 && (
                <div className="overflow-x-auto border-t border-slate-100 pt-4">
                  <p className="text-xs font-semibold text-slate-800 mb-2">
                    Pairwise Contrasts (
                    {activeRun.pairwiseContrasts[0].testType === 'paired' ? 'Paired Student-t' : 'Welch-Satterthwaite'}
                    {' · '}Bonferroni α = {activeRun.bonferroniAlpha}
                    {activeRun.pairwiseContrasts[0].tostMargin
                      ? ` · TOST ±${activeRun.pairwiseContrasts[0].tostMargin} pp`
                      : ''}
                    )
                  </p>
                  <table className="w-full text-left text-xs border-collapse">
                    <thead>
                      <tr className="border-b border-slate-200 bg-slate-50 text-slate-500">
                        <th className="py-2 px-3">Contrast</th>
                        <th className="py-2 px-3 text-right">Δ Mean (pp)</th>
                        <th className="py-2 px-3 text-right">95% CI</th>
                        <th className="py-2 px-3 text-right">
                          {activeRun.pairwiseContrasts[0].testType === 'paired' ? 'dz' : "Cohen's d"}
                        </th>
                        <th className="py-2 px-3 text-right">t (df)</th>
                        <th className="py-2 px-3 text-right">p-value</th>
                        <th className="py-2 px-3 text-right">Sig.</th>
                        {activeRun.pairwiseContrasts[0].tostMargin !== undefined && (
                          <th className="py-2 px-3 text-right">TOST Equiv.</th>
                        )}
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                      {activeRun.pairwiseContrasts.map((pc) => (
                        <tr key={pc.pair} className="hover:bg-slate-50/70">
                          <td className="py-2 px-3 font-sans font-medium text-slate-900">{pc.pair}</td>
                          <td className="py-2 px-3 text-right text-slate-800">
                            {pc.diffMean >= 0 ? `+${pc.diffMean}` : pc.diffMean}
                          </td>
                          <td className="py-2 px-3 text-right text-slate-600 whitespace-nowrap">
                            [{pc.ci95Low}, {pc.ci95High}]
                          </td>
                          <td className="py-2 px-3 text-right text-slate-800">{pc.cohensD}</td>
                          <td className="py-2 px-3 text-right text-slate-700">
                            {pc.tStat} ({pc.df})
                          </td>
                          <td className="py-2 px-3 text-right text-slate-700">
                            {pc.pValue < 0.0001 ? '<0.0001' : pc.pValue.toFixed(4)}
                          </td>
                          <td className="py-2 px-3 text-right">
                            {pc.significantAfterBonferroni ? (
                              <span className="text-emerald-700 font-semibold">yes*</span>
                            ) : (
                              <span className="text-slate-400">no</span>
                            )}
                          </td>
                          {activeRun.pairwiseContrasts?.[0].tostMargin !== undefined && (
                            <td className="py-2 px-3 text-right whitespace-nowrap">
                              {pc.equivalentWithinMargin ? (
                                <span className="text-teal-800 font-semibold">
                                  EQUIV (p={pc.tostPValue})
                                </span>
                              ) : (
                                <span className="text-slate-400">no</span>
                              )}
                            </td>
                          )}
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}

              {/* Individual Seed Traces (collapsible for compact view) */}
              {activeRun.conditions[0]?.seedTraces && activeRun.conditions[0].seedTraces.length > 0 && (
                <div className="border-t border-slate-100 pt-4">
                  <button
                    type="button"
                    onClick={() => setShowSeedTraces((v) => !v)}
                    className="text-xs font-medium text-teal-700 hover:text-teal-900 underline underline-offset-2 cursor-pointer"
                  >
                    {showSeedTraces
                      ? 'Hide individual seed traces'
                      : `Show individual seed results (${activeRun.conditions[0].seedTraces.length} seeds)`}
                  </button>
                  {showSeedTraces && (
                    <div className="overflow-x-auto mt-2">
                      <table className="w-full text-left text-xs border-collapse font-mono tabular-nums">
                        <thead>
                          <tr className="border-b border-slate-200 bg-slate-50 text-slate-500 font-sans">
                            <th className="py-1.5 px-2.5">Seed</th>
                            <th className="py-1.5 px-2.5">Task Order</th>
                            {activeRun.conditions.map((cond) => (
                              <th key={cond.conditionId} className="py-1.5 px-2.5 text-right whitespace-nowrap">
                                {cond.label.split(' ')[0]} (%)
                              </th>
                            ))}
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {activeRun.conditions[0].seedTraces.map((tr, i) => (
                            <tr key={tr.seed} className="hover:bg-slate-50/70">
                              <td className="py-1.5 px-2.5 text-slate-800">{tr.seed}</td>
                              <td className="py-1.5 px-2.5 text-slate-500">
                                {tr.taskOrder.map((t) => `T${t + 1}`).join('→')}
                              </td>
                              {activeRun.conditions.map((cond) => (
                                <td key={cond.conditionId} className="py-1.5 px-2.5 text-right">
                                  {(cond.seedTraces?.[i]?.retention ?? 0).toFixed(2)}
                                </td>
                              ))}
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              )}
            </section>
          )}
        </div>
      </div>
    </div>
  );
};
