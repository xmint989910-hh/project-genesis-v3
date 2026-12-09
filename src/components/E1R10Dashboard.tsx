import React, { useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  Layers,
  Play,
  RotateCcw,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react';
import type { ExperimentRun, GenesisState } from '../types/genesis';
import {
  HierarchicalProgramLibrary,
  type BaselineFreezeReport,
  type E1R10CompetitionReport,
  type E1R10RobustReport,
  type E1R10VectorReport,
  type LearnedAbstraction,
  type ScoringLossId,
} from '../engine/experiments';
import { LiveGeminiDemo } from './LiveGeminiDemo';

interface E1R10DashboardProps {
  state: GenesisState;
  onRunBaseline: () => void;
  onRunCompetition: (opts: {
    budgetMode: 'native' | 'matched_total_budget';
    candidateBudget: number;
    scoringLoss: ScoringLossId;
  }) => void;
  onRunRobust: () => void;
  onRunVector: () => void;
}

type TabId =
  | 'baseline'
  | 'competition'
  | 'library'
  | 'controls'
  | 'profiler'
  | 'robust'
  | 'vector'
  | 'gemini';

const TABS: ReadonlyArray<{ id: TabId; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: 'baseline', label: 'Baseline Freeze', icon: ShieldCheck },
  { id: 'competition', label: 'Competition & Splits', icon: Layers },
  { id: 'library', label: 'Program Library', icon: Database },
  { id: 'controls', label: 'Controls & Ablation', icon: SlidersHorizontal },
  { id: 'profiler', label: 'Search Profiler', icon: Activity },
  { id: 'robust', label: 'Robustness & Rollback', icon: AlertTriangle },
  { id: 'vector', label: 'Vectorial DSL [Exp]', icon: Sparkles },
  { id: 'gemini', label: 'Live Gemini Demo', icon: Sparkles },
];

function latestRun(state: GenesisState, id: string): ExperimentRun | undefined {
  return state.experiments.find((e) => e.id === id)?.runs[0];
}

function fmtNum(v: number | null | undefined, digits = 1): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return v.toLocaleString(undefined, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

function fmtInt(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return Math.round(v).toLocaleString();
}

function StatusTag({ ok, yes = 'PASS', no = 'FAIL' }: { ok: boolean; yes?: string; no?: string }) {
  return (
    <span
      className={`inline-flex items-center gap-1 px-2 py-0.5 text-[11px] font-medium border ${
        ok
          ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
          : 'bg-rose-50 text-rose-800 border-rose-200'
      }`}
    >
      {ok ? <CheckCircle2 className="w-3 h-3" /> : <AlertTriangle className="w-3 h-3" />}
      {ok ? yes : no}
    </span>
  );
}

export const E1R10Dashboard: React.FC<E1R10DashboardProps> = ({
  state,
  onRunBaseline,
  onRunCompetition,
  onRunRobust,
  onRunVector,
}) => {
  const [activeTab, setActiveTab] = useState<TabId>('competition');
  const [budgetMode, setBudgetMode] = useState<'native' | 'matched_total_budget'>('native');
  const [candidateBudget, setCandidateBudget] = useState<number>(900);
  const [scoringLoss, setScoringLoss] = useState<ScoringLossId>('huber');
  const [libView, setLibView] = useState<'mdl' | 'freq'>('mdl');
  const [rolledBackIds, setRolledBackIds] = useState<Record<string, boolean>>({});
  const [roundTripStatus, setRoundTripStatus] = useState<string | null>(null);

  const baseRun = latestRun(state, 'E1-R10-BASE');
  const compRun = latestRun(state, 'E1-R10-COMP');
  const robustRun = latestRun(state, 'E1-R10-ROBUST');
  const vecRun = latestRun(state, 'E1-R10-VEC');

  const baseRep = baseRun?.e1r10Data as unknown as BaselineFreezeReport | undefined;
  const compRep = compRun?.e1r10Data as unknown as E1R10CompetitionReport | undefined;
  const robustRep = robustRun?.e1r10Data as unknown as E1R10RobustReport | undefined;
  const vecRep = vecRun?.e1r10Data as unknown as E1R10VectorReport | undefined;

  // Interactive library rollback & serialization round-trip demonstration (isolated on cloned snapshot)
  const inspectedLibState = useMemo(() => {
    if (!compRep?.mdlLibrarySnapshotJson) return null;
    try {
      const lib = HierarchicalProgramLibrary.deserialize(compRep.mdlLibrarySnapshotJson);
      for (const [id, isRolled] of Object.entries(rolledBackIds)) {
        if (isRolled) {
          lib.rollbackAbstraction(id, 'WORKBENCH_UI', 'Interactive workbench rollback inspection');
        }
      }
      return {
        activeCount: lib.getActive().length,
        totalCount: lib.getAll().length,
        rollbackCount: lib.rollbackCount,
        storageFloats: lib.totalStorageFloats(),
        storageBytes: lib.totalStorageBytes(),
        mdlReductionPct: lib.mdlReductionPct(),
        contentHash: lib.contentHash(),
        snapshotJson: lib.serialize(),
        items: lib.getAll(),
      };
    } catch {
      return null;
    }
  }, [compRep?.mdlLibrarySnapshotJson, rolledBackIds]);

  const handleVerifyRoundTrip = () => {
    if (!inspectedLibState) return;
    const reloaded = HierarchicalProgramLibrary.deserialize(inspectedLibState.snapshotJson);
    const sameHash = reloaded.contentHash() === inspectedLibState.contentHash;
    const sameActive = reloaded.getActive().length === inspectedLibState.activeCount;
    setRoundTripStatus(
      sameHash && sameActive
        ? `VERIFIED — reload hash ${reloaded.contentHash()} matches (${reloaded.getActive().length}/${reloaded.getAll().length} active)`
        : `MISMATCH — expected ${inspectedLibState.contentHash}, got ${reloaded.contentHash()}`
    );
  };

  const activeAbstractions: readonly LearnedAbstraction[] =
    libView === 'mdl'
      ? inspectedLibState?.items ?? compRep?.mdlAbstractions ?? []
      : compRep?.freqAbstractions ?? [];

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="bg-white border border-slate-200 p-5">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div>
            <div className="flex items-center gap-2 text-xs font-mono uppercase tracking-wider text-slate-500">
              <span>PROJECT GENESIS v3.0 · E1-R10</span>
              <span>·</span>
              <span>96 SEALED STRUCTURES</span>
              <span>·</span>
              <span>12-OP PREDEFINED BASIS</span>
            </div>
            <h2 className="text-xl font-semibold text-slate-900 mt-1">
              Hierarchical Abstraction Learning &amp; Compositional Program Generalization
            </h2>
            <p className="text-sm text-slate-600 mt-1 max-w-3xl">
              Tests whether Genesis can discover validated reusable abstractions from its own solved programs,
              manage them inside a persistent rollback-capable <code className="text-xs bg-slate-100 px-1 py-0.5">HierarchicalProgramLibrary</code>,
              and solve deeper unseen compositions (depth 4–7) more efficiently than flat search.
              All <code className="text-xs bg-slate-100 px-1 py-0.5">Test A</code>,{' '}
              <code className="text-xs bg-slate-100 px-1 py-0.5">Test B</code>, and{' '}
              <code className="text-xs bg-slate-100 px-1 py-0.5">Test C</code> splits are reported strictly separately.
            </p>
          </div>
          <div className="flex flex-wrap gap-2 shrink-0">
            <button
              onClick={onRunBaseline}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-800 border border-slate-300 cursor-pointer"
            >
              <ShieldCheck className="w-3.5 h-3.5" />
              Run Phase 0 Freeze
            </button>
            <button
              onClick={() =>
                onRunCompetition({ budgetMode, candidateBudget, scoringLoss })
              }
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium bg-slate-900 hover:bg-slate-800 text-white cursor-pointer"
            >
              <Play className="w-3.5 h-3.5" />
              Run E1-R10 Competition
            </button>
          </div>
        </div>

        {/* Scope guard notice */}
        <div className="mt-4 pt-3 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
          <span>
            Historical <strong className="text-slate-700">E1–E1-R9</strong> experiments &amp; integrity hashes are frozen and unmodified.
            No hidden target ASTs are exposed to any learner (opaque per-run aliases + canary guard).
          </span>
          <span className="font-mono text-[11px] text-slate-600">
            No open-ended primitive invention / AGI claim
          </span>
        </div>
      </div>

      {/* Tab Navigation */}
      <div className="border-b border-slate-200 flex overflow-x-auto bg-white">
        {TABS.map((t) => {
          const Icon = t.icon;
          const active = activeTab === t.id;
          return (
            <button
              key={t.id}
              onClick={() => setActiveTab(t.id)}
              className={`inline-flex items-center gap-1.5 px-4 py-3 text-xs font-medium whitespace-nowrap border-b-2 transition-colors cursor-pointer ${
                active
                  ? 'border-slate-900 text-slate-900 bg-slate-50'
                  : 'border-transparent text-slate-600 hover:text-slate-900 hover:bg-slate-50'
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              {t.label}
            </button>
          );
        })}
      </div>

      {/* TAB 1: BASELINE FREEZE */}
      {activeTab === 'baseline' && (
        <div className="space-y-4">
          <div className="bg-white border border-slate-200 p-5 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Phase 0 — Frozen E1-R9 Baseline Verification (E1-R10-BASE)
              </h3>
              <p className="text-xs text-slate-600 mt-0.5">
                Reproduces <code className="font-mono">E1-R9-INDUCT</code> (algoHash <code className="font-mono">BA70139A3944090D</code>) and{' '}
                <code className="font-mono">E1-R9-SCALE</code> at N=50,000 (algoHash <code className="font-mono">D559AA51E424F794</code>) plus fallback trigger comparison.
              </p>
            </div>
            <button
              onClick={onRunBaseline}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium bg-slate-900 hover:bg-slate-800 text-white cursor-pointer shrink-0"
            >
              <Play className="w-3.5 h-3.5" />
              Verify Baseline Freeze
            </button>
          </div>

          {!baseRep ? (
            <div className="bg-white border border-slate-200 p-8 text-center text-sm text-slate-500">
              No Phase 0 freeze run recorded yet. Click <strong>Verify Baseline Freeze</strong> to confirm exact E1-R9 hash reproduction.
            </div>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              <div className="bg-white border border-slate-200 p-5 space-y-3">
                <div className="flex items-center justify-between">
                  <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-700">
                    E1-R9 Induction Baseline (52 Structures)
                  </h4>
                  <StatusTag ok={baseRep.inductionHashMatched} yes="HASH MATCH" no="MISMATCH" />
                </div>
                <dl className="grid grid-cols-2 gap-2 text-xs">
                  <div className="p-2 bg-slate-50 border border-slate-100">
                    <dt className="text-slate-500">Run ID</dt>
                    <dd className="font-mono text-slate-900 mt-0.5">{baseRep.inductionRunId}</dd>
                  </div>
                  <div className="p-2 bg-slate-50 border border-slate-100">
                    <dt className="text-slate-500">Algo Hash</dt>
                    <dd className="font-mono text-slate-900 mt-0.5">{baseRep.inductionAlgoHash}</dd>
                  </div>
                  <div className="p-2 bg-slate-50 border border-slate-100">
                    <dt className="text-slate-500">D+ Overall Exact</dt>
                    <dd className="font-mono font-semibold text-slate-900 mt-0.5">{fmtNum(baseRep.inductionDPlusExactPct, 2)}%</dd>
                  </div>
                  <div className="p-2 bg-slate-50 border border-slate-100">
                    <dt className="text-slate-500">Transfer Holdout</dt>
                    <dd className="font-mono font-semibold text-slate-900 mt-0.5">{fmtNum(baseRep.inductionDepthBreakdown.transferHoldoutPct, 2)}%</dd>
                  </div>
                  <div className="p-2 bg-slate-50 border border-slate-100">
                    <dt className="text-slate-500">Depth 4–5 Exact</dt>
                    <dd className="font-mono text-rose-700 font-semibold mt-0.5">{fmtNum(baseRep.inductionDepthBreakdown.depth45Pct, 2)}%</dd>
                  </div>
                  <div className="p-2 bg-slate-50 border border-slate-100">
                    <dt className="text-slate-500">Depth 6–7 Exact</dt>
                    <dd className="font-mono text-rose-700 font-semibold mt-0.5">{fmtNum(baseRep.inductionDepthBreakdown.depth67Pct, 2)}%</dd>
                  </div>
                </dl>
              </div>

              <div className="bg-white border border-slate-200 p-5 space-y-3">
                <div className="flex items-center justify-between">
                  <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-700">
                    E1-R9 Scaling Baseline (N = 50,000 Nested)
                  </h4>
                  <StatusTag ok={baseRep.scalingHashMatched && baseRep.scalingAllNested} yes="HASH + NESTED" no="CHECK" />
                </div>
                <dl className="grid grid-cols-2 gap-2 text-xs">
                  <div className="p-2 bg-slate-50 border border-slate-100">
                    <dt className="text-slate-500">Run ID</dt>
                    <dd className="font-mono text-slate-900 mt-0.5">{baseRep.scalingRunId}</dd>
                  </div>
                  <div className="p-2 bg-slate-50 border border-slate-100">
                    <dt className="text-slate-500">Algo Hash</dt>
                    <dd className="font-mono text-slate-900 mt-0.5">{baseRep.scalingAlgoHash}</dd>
                  </div>
                  <div className="p-2 bg-slate-50 border border-slate-100">
                    <dt className="text-slate-500">D+ / D / G Acc @50k</dt>
                    <dd className="font-mono font-semibold text-slate-900 mt-0.5">
                      {fmtNum(baseRep.scalingDPlus50kAccPct, 2)}% / {fmtNum(baseRep.scalingD50kAccPct, 2)}% / {fmtNum(baseRep.scalingG50kAccPct, 2)}%
                    </dd>
                  </div>
                  <div className="p-2 bg-slate-50 border border-slate-100">
                    <dt className="text-slate-500">Fallback (Best-Match)</dt>
                    <dd className="font-mono text-slate-900 mt-0.5">
                      {fmtNum(baseRep.fallbackBestMatch50k.accPct, 1)}% ({fmtNum(baseRep.fallbackBestMatch50k.fbRatePct, 1)}% fb)
                    </dd>
                  </div>
                  <div className="p-2 bg-slate-50 border border-slate-100">
                    <dt className="text-slate-500">Fallback (Explicit Fail)</dt>
                    <dd className="font-mono text-slate-900 mt-0.5">
                      {fmtNum(baseRep.fallbackExplicitFailure50k.accPct, 1)}% ({fmtNum(baseRep.fallbackExplicitFailure50k.fbRatePct, 1)}% fb)
                    </dd>
                  </div>
                  <div className="p-2 bg-slate-50 border border-slate-100">
                    <dt className="text-slate-500">Task Gen / Prim Hash</dt>
                    <dd className="font-mono text-[11px] text-slate-700 mt-0.5 truncate">
                      {baseRep.taskGeneratorHash.slice(0, 8)} / {baseRep.primitiveLibraryHash.slice(0, 8)}
                    </dd>
                  </div>
                </dl>
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB 2: COMPETITION & SPLITS */}
      {activeTab === 'competition' && (
        <div className="space-y-4">
          {/* Controls Bar */}
          <div className="bg-white border border-slate-200 p-4 flex flex-wrap items-end justify-between gap-4">
            <div className="flex flex-wrap items-end gap-4">
              <div>
                <label className="block text-[11px] font-medium uppercase tracking-wider text-slate-500 mb-1">
                  Budget Mode
                </label>
                <select
                  value={budgetMode}
                  onChange={(e) => setBudgetMode(e.target.value as 'native' | 'matched_total_budget')}
                  className="text-xs border border-slate-300 bg-white px-2.5 py-1.5 text-slate-900"
                >
                  <option value="native">Native (equal per-task cap)</option>
                  <option value="matched_total_budget">Matched Total Budget (deducts discovery + val)</option>
                </select>
              </div>
              <div>
                <label className="block text-[11px] font-medium uppercase tracking-wider text-slate-500 mb-1">
                  Scoring Loss
                </label>
                <select
                  value={scoringLoss}
                  onChange={(e) => setScoringLoss(e.target.value as ScoringLossId)}
                  className="text-xs border border-slate-300 bg-white px-2.5 py-1.5 text-slate-900"
                >
                  <option value="huber">Huber (robust M-estimator)</option>
                  <option value="tukey">Tukey Biweight</option>
                  <option value="ols">OLS (squared residual)</option>
                </select>
              </div>
              <div>
                <label className="block text-[11px] font-medium uppercase tracking-wider text-slate-500 mb-1">
                  Base Candidate Cap
                </label>
                <select
                  value={candidateBudget}
                  onChange={(e) => setCandidateBudget(Number(e.target.value))}
                  className="text-xs border border-slate-300 bg-white px-2.5 py-1.5 text-slate-900"
                >
                  <option value={400}>400 candidates/task</option>
                  <option value={900}>900 candidates/task (confirmatory)</option>
                  <option value={1400}>1,400 candidates/task</option>
                </select>
              </div>
            </div>
            <button
              onClick={() => {
                setRolledBackIds({});
                setRoundTripStatus(null);
                onRunCompetition({ budgetMode, candidateBudget, scoringLoss });
              }}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium bg-slate-900 hover:bg-slate-800 text-white cursor-pointer"
            >
              <Play className="w-3.5 h-3.5" />
              Run 7-Architecture Competition
            </button>
          </div>

          {!compRep ? (
            <div className="bg-white border border-slate-200 p-8 text-center text-sm text-slate-500">
              No <code className="font-mono">E1-R10-COMP</code> run executed yet. Click <strong>Run 7-Architecture Competition</strong> to evaluate all 7 architectures and 5 negative controls across the 96 sealed structures.
            </div>
          ) : (
            <>
              {/* Split Run Metadata + Hypothesis Scorecard */}
              <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
                <div className="bg-white border border-slate-200 p-3">
                  <div className="text-[11px] text-slate-500 uppercase">H1 · D4–7 vs Flat</div>
                  <div className="mt-1">
                    <StatusTag ok={compRep.hypotheses.h1LibraryBeatsFlatD47} yes="SUPPORTED" no="NOT MET" />
                  </div>
                </div>
                <div className="bg-white border border-slate-200 p-3">
                  <div className="text-[11px] text-slate-500 uppercase">H2 · MDL vs Freq</div>
                  <div className="mt-1">
                    <StatusTag ok={compRep.hypotheses.h2MdlBeatsFreq} yes="SUPPORTED" no="NOT MET" />
                  </div>
                </div>
                <div className="bg-white border border-slate-200 p-3">
                  <div className="text-[11px] text-slate-500 uppercase">H3 · vs Controls</div>
                  <div className="mt-1">
                    <StatusTag ok={compRep.hypotheses.h3TransfersBetterThanControls} yes="SUPPORTED" no="NOT MET" />
                  </div>
                </div>
                <div className="bg-white border border-slate-200 p-3">
                  <div className="text-[11px] text-slate-500 uppercase">H4 · Cost/Success</div>
                  <div className="mt-1">
                    <StatusTag ok={compRep.hypotheses.h4LowerTotalCostPerSuccess} yes="SUPPORTED" no="NOT MET" />
                  </div>
                </div>
                <div className="bg-white border border-slate-200 p-3">
                  <div className="text-[11px] text-slate-500 uppercase">Canary Breaches</div>
                  <div className="mt-1 flex items-center justify-between">
                    <span className="font-mono text-sm font-semibold text-slate-900">{compRep.canaryBreachCount}</span>
                    <StatusTag ok={compRep.canaryBreachCount === 0} yes="SEALED" no="BREACH" />
                  </div>
                </div>
              </div>

              <div className="bg-slate-50 border border-slate-200 px-4 py-2.5 text-xs text-slate-700 flex flex-wrap items-center justify-between gap-2">
                <span>
                  Run <strong className="font-mono">{compRun?.runId}</strong> · Mode: <strong className="font-mono">{compRep.budgetMode}</strong> · Loss: <strong className="font-mono">{compRep.scoringLoss}</strong> · Cap: <strong className="font-mono">{compRep.baseCandidateBudget}</strong>
                </span>
                <span className="font-mono text-[11px] text-slate-500">
                  AlgoHash: {compRun?.splitHashes?.algorithmicHash} · RuntimeHash: {compRun?.splitHashes?.runtimeProfileHash}
                </span>
              </div>

              {/* Mandatory Separate Split Table */}
              <div className="bg-white border border-slate-200 overflow-x-auto">
                <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-800">
                    7 Primary Architectures — Mandatory Separate Split Exact OOD Accuracy (Wilson 95% CI)
                  </h3>
                  <span className="text-[11px] font-mono text-slate-500">
                    Train n=28 · Val n=12 · Test A n=24 · Test B n=16 · Test C n=16
                  </span>
                </div>
                <table className="w-full text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <tr>
                      <th className="text-left px-3 py-2 font-semibold">Architecture</th>
                      <th className="text-right px-2 py-2 font-semibold">Cap/Task</th>
                      <th className="text-right px-2 py-2 font-semibold">Train</th>
                      <th className="text-right px-2 py-2 font-semibold">Val</th>
                      <th className="text-right px-2 py-2 font-semibold">Test A (New Comp)</th>
                      <th className="text-right px-2 py-2 font-semibold">Test B (Surface)</th>
                      <th className="text-right px-2 py-2 font-semibold">Test C (Novel Motif)</th>
                      <th className="text-right px-2 py-2 font-semibold">D3</th>
                      <th className="text-right px-2 py-2 font-semibold">D4–5</th>
                      <th className="text-right px-2 py-2 font-semibold">D6–7</th>
                      <th className="text-right px-2 py-2 font-semibold">Macros</th>
                      <th className="text-right px-3 py-2 font-semibold">Total Ops/Succ</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono">
                    {compRep.primaryArchitectures.map((a) => (
                      <tr key={a.archId} className="hover:bg-slate-50">
                        <td className="px-3 py-2 font-sans font-medium text-slate-900">{a.label}</td>
                        <td className="px-2 py-2 text-right text-slate-600">{fmtInt(a.perTaskCandidateBudget)}</td>
                        <td className="px-2 py-2 text-right text-slate-700">{fmtNum(a.trainExactPct, 1)}%</td>
                        <td className="px-2 py-2 text-right text-slate-700">{fmtNum(a.valExactPct, 1)}%</td>
                        <td className="px-2 py-2 text-right">
                          <div className="font-semibold text-slate-900">{fmtNum(a.testAExactPct, 1)}%</div>
                          <div className="text-[10px] text-slate-400">[{a.testACi95[0]}, {a.testACi95[1]}]</div>
                        </td>
                        <td className="px-2 py-2 text-right">
                          <div className="font-semibold text-slate-900">{fmtNum(a.testBExactPct, 1)}%</div>
                          <div className="text-[10px] text-slate-400">[{a.testBCi95[0]}, {a.testBCi95[1]}]</div>
                        </td>
                        <td className="px-2 py-2 text-right">
                          <div className="font-semibold text-amber-800">{fmtNum(a.testCExactPct, 1)}%</div>
                          <div className="text-[10px] text-slate-400">[{a.testCCi95[0]}, {a.testCCi95[1]}]</div>
                        </td>
                        <td className="px-2 py-2 text-right text-slate-700">{fmtNum(a.depth3Pct, 1)}%</td>
                        <td className="px-2 py-2 text-right text-slate-900 font-semibold">{fmtNum(a.depth45Pct, 1)}%</td>
                        <td className="px-2 py-2 text-right text-slate-900 font-semibold">{fmtNum(a.depth67Pct, 1)}%</td>
                        <td className="px-2 py-2 text-right text-slate-700">{a.libraryCount}</td>
                        <td className="px-3 py-2 text-right text-slate-700">{fmtInt(a.totalOpsPerSuccess)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Exact McNemar 2x2 Contrasts */}
              <div className="bg-white border border-slate-200 overflow-x-auto">
                <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-800">
                    Confirmatory Paired Binary Contrasts — Exact McNemar 2×2 Tests (Holm-Bonferroni)
                  </h3>
                  <span className="text-[11px] font-mono text-slate-500">
                    n=56 confirmatory · 80% power @≥18pp: n={compRep.powerAnalysis.n80Unadjusted} (α=0.05), n={compRep.powerAnalysis.n80Holm5} (Holm α/5)
                  </span>
                </div>
                <table className="w-full text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <tr>
                      <th className="text-left px-3 py-2 font-semibold">Contrast</th>
                      <th className="text-left px-2 py-2 font-semibold">Scope</th>
                      <th className="text-right px-2 py-2 font-semibold">n</th>
                      <th className="text-right px-2 py-2 font-semibold">n11</th>
                      <th className="text-right px-2 py-2 font-semibold">n10</th>
                      <th className="text-right px-2 py-2 font-semibold">n01</th>
                      <th className="text-right px-2 py-2 font-semibold">n00</th>
                      <th className="text-right px-2 py-2 font-semibold">Δ (pp)</th>
                      <th className="text-right px-2 py-2 font-semibold">Exact p</th>
                      <th className="text-center px-3 py-2 font-semibold">Holm Sig</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono">
                    {compRep.mcnemarContrasts.map((row) => (
                      <tr key={`${row.pairLabel}-${row.splitScope}`} className="hover:bg-slate-50">
                        <td className="px-3 py-2 font-sans font-medium text-slate-900">{row.pairLabel}</td>
                        <td className="px-2 py-2 font-sans text-slate-600">{row.splitScope}</td>
                        <td className="px-2 py-2 text-right">{row.nTasks}</td>
                        <td className="px-2 py-2 text-right text-slate-500">{row.n11}</td>
                        <td className="px-2 py-2 text-right text-emerald-700 font-semibold">{row.n10}</td>
                        <td className="px-2 py-2 text-right text-rose-700">{row.n01}</td>
                        <td className="px-2 py-2 text-right text-slate-500">{row.n00}</td>
                        <td className="px-2 py-2 text-right font-semibold">
                          {row.deltaPp >= 0 ? '+' : ''}{fmtNum(row.deltaPp, 2)}
                        </td>
                        <td className="px-2 py-2 text-right">{row.pValueExactTwoSided}</td>
                        <td className="px-3 py-2 text-center">
                          <StatusTag ok={row.holmSignificant} yes="SIG" no="NS" />
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {/* Preserved 5-Axis Cognitive Profile */}
              <div className="bg-white border border-slate-200 overflow-x-auto">
                <div className="px-4 py-3 border-b border-slate-200">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-800">
                    Preserved 5-Axis Cognitive Profile (No Cherry-Picked Composite)
                  </h3>
                </div>
                <table className="w-full text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <tr>
                      <th className="text-left px-3 py-2 font-semibold">Architecture</th>
                      <th className="text-right px-3 py-2 font-semibold">Episodic Recall</th>
                      <th className="text-right px-3 py-2 font-semibold">Semantic Compression</th>
                      <th className="text-right px-3 py-2 font-semibold">Procedural Recomb.</th>
                      <th className="text-right px-3 py-2 font-semibold">Causal / Domain Inv.</th>
                      <th className="text-right px-3 py-2 font-semibold">Reliability / Val.</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono">
                    {compRep.primaryArchitectures.map((a) => (
                      <tr key={a.archId} className="hover:bg-slate-50">
                        <td className="px-3 py-2 font-sans font-medium text-slate-900">{a.label}</td>
                        <td className="px-3 py-2 text-right">{fmtNum(a.fiveAxisProfile.episodicRecallPct, 1)}%</td>
                        <td className="px-3 py-2 text-right">{fmtNum(a.fiveAxisProfile.semanticCompressionPct, 1)}%</td>
                        <td className="px-3 py-2 text-right">{fmtNum(a.fiveAxisProfile.proceduralRecombPct, 1)}%</td>
                        <td className="px-3 py-2 text-right">{fmtNum(a.fiveAxisProfile.causalDomainInvPct, 1)}%</td>
                        <td className="px-3 py-2 text-right">{fmtNum(a.fiveAxisProfile.reliabilityValidationPct, 1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      )}

      {/* TAB 3: PROGRAM LIBRARY INSPECTOR */}
      {activeTab === 'library' && (
        <div className="space-y-4">
          {!compRep ? (
            <div className="bg-white border border-slate-200 p-8 text-center text-sm text-slate-500">
              Run <strong>E1-R10 Competition</strong> first to inspect the discovered MDL and Frequency program libraries.
            </div>
          ) : (
            <>
              <div className="bg-white border border-slate-200 p-4 flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <button
                    onClick={() => setLibView('mdl')}
                    className={`px-3 py-1.5 text-xs font-medium border cursor-pointer ${
                      libView === 'mdl'
                        ? 'bg-slate-900 text-white border-slate-900'
                        : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
                    }`}
                  >
                    MDL + Anti-Unification ({compRep.mdlAbstractions.length})
                  </button>
                  <button
                    onClick={() => setLibView('freq')}
                    className={`px-3 py-1.5 text-xs font-medium border cursor-pointer ${
                      libView === 'freq'
                        ? 'bg-slate-900 text-white border-slate-900'
                        : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
                    }`}
                  >
                    Frequency Baseline ({compRep.freqAbstractions.length})
                  </button>
                </div>
                {libView === 'mdl' && inspectedLibState && (
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      onClick={handleVerifyRoundTrip}
                      className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium border border-slate-300 bg-slate-50 hover:bg-slate-100 text-slate-800 cursor-pointer"
                    >
                      <Database className="w-3.5 h-3.5" />
                      Verify Serialize/Reload
                    </button>
                    {Object.values(rolledBackIds).some(Boolean) && (
                      <button
                        onClick={() => {
                          setRolledBackIds({});
                          setRoundTripStatus(null);
                        }}
                        className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium border border-slate-300 bg-white hover:bg-slate-50 text-slate-700 cursor-pointer"
                      >
                        <RotateCcw className="w-3.5 h-3.5" />
                        Reset Rollbacks
                      </button>
                    )}
                  </div>
                )}
              </div>

              {libView === 'mdl' && inspectedLibState && (
                <div className="grid grid-cols-2 lg:grid-cols-5 gap-3">
                  <div className="bg-white border border-slate-200 p-3">
                    <div className="text-[11px] text-slate-500 uppercase">Active / Total</div>
                    <div className="font-mono text-base font-semibold text-slate-900 mt-0.5">
                      {inspectedLibState.activeCount} / {inspectedLibState.totalCount}
                    </div>
                  </div>
                  <div className="bg-white border border-slate-200 p-3">
                    <div className="text-[11px] text-slate-500 uppercase">Rolled Back</div>
                    <div className="font-mono text-base font-semibold text-slate-900 mt-0.5">
                      {inspectedLibState.rollbackCount}
                    </div>
                  </div>
                  <div className="bg-white border border-slate-200 p-3">
                    <div className="text-[11px] text-slate-500 uppercase">MDL Compression</div>
                    <div className="font-mono text-base font-semibold text-emerald-700 mt-0.5">
                      {fmtNum(inspectedLibState.mdlReductionPct, 1)}%
                    </div>
                  </div>
                  <div className="bg-white border border-slate-200 p-3">
                    <div className="text-[11px] text-slate-500 uppercase">Storage Footprint</div>
                    <div className="font-mono text-sm font-semibold text-slate-900 mt-0.5">
                      {fmtInt(inspectedLibState.storageFloats)} fl / {fmtInt(inspectedLibState.storageBytes)} B
                    </div>
                  </div>
                  <div className="bg-white border border-slate-200 p-3">
                    <div className="text-[11px] text-slate-500 uppercase">Content Hash</div>
                    <div className="font-mono text-xs font-semibold text-slate-900 mt-1 truncate">
                      {inspectedLibState.contentHash}
                    </div>
                  </div>
                </div>
              )}

              {roundTripStatus && (
                <div className="bg-emerald-50 border border-emerald-200 text-emerald-900 px-4 py-2 text-xs font-mono">
                  {roundTripStatus}
                </div>
              )}

              <div className="bg-white border border-slate-200 overflow-x-auto">
                <table className="w-full text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <tr>
                      <th className="text-left px-3 py-2 font-semibold">ID</th>
                      <th className="text-left px-2 py-2 font-semibold">Signature &amp; Opaque Definition</th>
                      <th className="text-left px-2 py-2 font-semibold">Method</th>
                      <th className="text-right px-2 py-2 font-semibold">Nodes / Depth</th>
                      <th className="text-right px-2 py-2 font-semibold">MDL Gain (bits)</th>
                      <th className="text-right px-2 py-2 font-semibold">Support Tasks</th>
                      <th className="text-right px-2 py-2 font-semibold">Held-Out Reuse</th>
                      <th className="text-center px-2 py-2 font-semibold">Status</th>
                      {libView === 'mdl' && (
                        <th className="text-center px-3 py-2 font-semibold">Action</th>
                      )}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono">
                    {activeAbstractions.map((m) => {
                      const isActive = m.validationStatus === 'validated';
                      return (
                        <tr key={m.id} className={!isActive ? 'bg-rose-50/40 text-slate-400' : 'hover:bg-slate-50'}>
                          <td className="px-3 py-2 font-semibold text-slate-900">{m.id}</td>
                          <td className="px-2 py-2">
                            <div className="text-slate-900">{m.definitionText}</div>
                            <div className="text-[10px] text-slate-400">
                              deps: [{m.primitiveDependencies.join(', ')}] · maxErr={m.validationMaxErr.toExponential(1)}
                            </div>
                          </td>
                          <td className="px-2 py-2 text-slate-600">{m.provenance.method}</td>
                          <td className="px-2 py-2 text-right">{m.complexity} / d{m.depth}</td>
                          <td className="px-2 py-2 text-right">{fmtNum(m.mdlGainBits, 1)}</td>
                          <td className="px-2 py-2 text-right">{m.supportingTaskIds.length}</td>
                          <td className="px-2 py-2 text-right">{m.heldOutUsageCount}</td>
                          <td className="px-2 py-2 text-center">
                            <StatusTag ok={isActive} yes="VALIDATED" no={m.validationStatus.toUpperCase()} />
                          </td>
                          {libView === 'mdl' && (
                            <td className="px-3 py-2 text-center">
                              <button
                                onClick={() => {
                                  setRolledBackIds((prev) => ({ ...prev, [m.id]: !prev[m.id] }));
                                  setRoundTripStatus(null);
                                }}
                                className="px-2 py-1 text-[11px] font-sans border border-slate-300 bg-white hover:bg-slate-100 text-slate-800 cursor-pointer"
                              >
                                {rolledBackIds[m.id] ? 'Restore' : 'Rollback'}
                              </button>
                            </td>
                          )}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      )}

      {/* TAB 4: CONTROLS & ABLATION */}
      {activeTab === 'controls' && (
        <div className="space-y-4">
          {!compRep ? (
            <div className="bg-white border border-slate-200 p-8 text-center text-sm text-slate-500">
              Run <strong>E1-R10 Competition</strong> first to view all 5 negative controls and library-removal ablations.
            </div>
          ) : (
            <>
              <div className="bg-white border border-slate-200 overflow-x-auto">
                <div className="px-4 py-3 border-b border-slate-200">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-800">
                    5 Preregistered Negative Controls (Separate Test A / B / C Reporting)
                  </h3>
                </div>
                <table className="w-full text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <tr>
                      <th className="text-left px-3 py-2 font-semibold">Negative Control</th>
                      <th className="text-right px-2 py-2 font-semibold">Test A</th>
                      <th className="text-right px-2 py-2 font-semibold">Test B</th>
                      <th className="text-right px-2 py-2 font-semibold">Test C</th>
                      <th className="text-right px-2 py-2 font-semibold">Held-Out (56)</th>
                      <th className="text-right px-2 py-2 font-semibold">D4–7</th>
                      <th className="text-right px-2 py-2 font-semibold">Macros</th>
                      <th className="text-right px-3 py-2 font-semibold">False Abs Rate</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono">
                    {compRep.negativeControls.map((c) => (
                      <tr key={c.archId} className="hover:bg-slate-50">
                        <td className="px-3 py-2 font-sans font-medium text-slate-900">{c.label}</td>
                        <td className="px-2 py-2 text-right">{fmtNum(c.testAExactPct, 1)}%</td>
                        <td className="px-2 py-2 text-right">{fmtNum(c.testBExactPct, 1)}%</td>
                        <td className="px-2 py-2 text-right">{fmtNum(c.testCExactPct, 1)}%</td>
                        <td className="px-2 py-2 text-right font-semibold">{fmtNum(c.heldOut56ExactPct, 1)}%</td>
                        <td className="px-2 py-2 text-right">{fmtNum(c.depth47Pct, 1)}%</td>
                        <td className="px-2 py-2 text-right">{c.libraryCount}</td>
                        <td className="px-3 py-2 text-right text-rose-700">{fmtNum(c.falseAbstractionRatePct, 1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="bg-white border border-slate-200 overflow-x-auto">
                <div className="px-4 py-3 border-b border-slate-200">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-800">
                    Library-Removal Ablation (Evaluating Same Systems With vs. Without Learned Library)
                  </h3>
                </div>
                <table className="w-full text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <tr>
                      <th className="text-left px-3 py-2 font-semibold">System</th>
                      <th className="text-right px-3 py-2 font-semibold">With Library (n=56)</th>
                      <th className="text-right px-3 py-2 font-semibold">Without Library (n=56)</th>
                      <th className="text-right px-3 py-2 font-semibold">Δ Due to Library</th>
                      <th className="text-right px-3 py-2 font-semibold">Tasks Solved Only w/ Lib</th>
                      <th className="text-right px-3 py-2 font-semibold">% of Held-Out via Lib</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono">
                    {compRep.libraryRemovalAblation.map((row) => (
                      <tr key={row.archLabel} className="hover:bg-slate-50">
                        <td className="px-3 py-2 font-sans font-medium text-slate-900">{row.archLabel}</td>
                        <td className="px-3 py-2 text-right font-semibold">{fmtNum(row.withLibraryHeldOutPct, 1)}%</td>
                        <td className="px-3 py-2 text-right">{fmtNum(row.withoutLibraryHeldOutPct, 1)}%</td>
                        <td className="px-3 py-2 text-right text-emerald-700 font-semibold">
                          {row.deltaDueToLibraryPp >= 0 ? '+' : ''}{fmtNum(row.deltaDueToLibraryPp, 2)} pp
                        </td>
                        <td className="px-3 py-2 text-right">{row.tasksSolvedOnlyWithLibrary}</td>
                        <td className="px-3 py-2 text-right">{fmtNum(row.pctOfHeldOutSolvedViaLibrary, 1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      )}

      {/* TAB 5: SEARCH PROFILER */}
      {activeTab === 'profiler' && (
        <div className="space-y-4">
          {!compRep ? (
            <div className="bg-white border border-slate-200 p-8 text-center text-sm text-slate-500">
              Run <strong>E1-R10 Competition</strong> first to inspect Phase 5 lifecycle compute profiling and fixed-budget curves.
            </div>
          ) : (
            <>
              <div className="bg-white border border-slate-200 overflow-x-auto">
                <div className="px-4 py-3 border-b border-slate-200">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-800">
                    Phase 5 — Full Lifecycle Search &amp; Memory Cost Profiler
                  </h3>
                </div>
                <table className="w-full text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <tr>
                      <th className="text-left px-3 py-2 font-semibold">Architecture</th>
                      <th className="text-right px-2 py-2 font-semibold">Avg Exp.</th>
                      <th className="text-right px-2 py-2 font-semibold">Unique</th>
                      <th className="text-right px-2 py-2 font-semibold">Dupes Elim</th>
                      <th className="text-right px-2 py-2 font-semibold">Failed</th>
                      <th className="text-right px-2 py-2 font-semibold">Frontier B</th>
                      <th className="text-right px-2 py-2 font-semibold">Disc. Ops</th>
                      <th className="text-right px-2 py-2 font-semibold">Val. Ops</th>
                      <th className="text-right px-2 py-2 font-semibold">Lookup Ops</th>
                      <th className="text-right px-2 py-2 font-semibold">Total Lifecycle</th>
                      <th className="text-right px-3 py-2 font-semibold">Med / P95 µs</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono">
                    {compRep.primaryArchitectures.map((a) => (
                      <tr key={a.archId} className="hover:bg-slate-50">
                        <td className="px-3 py-2 font-sans font-medium text-slate-900">{a.label}</td>
                        <td className="px-2 py-2 text-right">{fmtNum(a.avgExpanded, 0)}</td>
                        <td className="px-2 py-2 text-right">{fmtNum(a.avgUnique, 0)}</td>
                        <td className="px-2 py-2 text-right">{fmtNum(a.avgDuplicatesElim, 0)}</td>
                        <td className="px-2 py-2 text-right">{fmtNum(a.avgFailedEvals, 0)}</td>
                        <td className="px-2 py-2 text-right">{fmtInt(a.avgFrontierBytes)}</td>
                        <td className="px-2 py-2 text-right">{fmtInt(a.discoveryOps)}</td>
                        <td className="px-2 py-2 text-right">{fmtInt(a.validationOps)}</td>
                        <td className="px-2 py-2 text-right">{fmtInt(a.totalLookupOps)}</td>
                        <td className="px-2 py-2 text-right font-semibold">{fmtInt(a.totalLifecycleOps)}</td>
                        <td className="px-3 py-2 text-right text-slate-600">
                          {fmtInt(a.medianLatencyUs)} / {fmtInt(a.p95LatencyUs)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {compRep.fixedBudgetCurve.length > 0 && (
                <div className="bg-white border border-slate-200 overflow-x-auto">
                  <div className="px-4 py-3 border-b border-slate-200 flex items-center gap-2">
                    <Cpu className="w-3.5 h-3.5 text-slate-600" />
                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-800">
                      Fixed-Budget Scaling Curve (Held-Out n=56 &amp; Depth 4–7 Subset)
                    </h3>
                  </div>
                  <table className="w-full text-xs">
                    <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                      <tr>
                        <th className="text-right px-3 py-2 font-semibold">Candidate Budget</th>
                        <th className="text-right px-3 py-2 font-semibold">Flat Exact (56)</th>
                        <th className="text-right px-3 py-2 font-semibold">MDL Exact (56)</th>
                        <th className="text-right px-3 py-2 font-semibold">MDL+Guided (56)</th>
                        <th className="text-right px-3 py-2 font-semibold">Flat D4–7</th>
                        <th className="text-right px-3 py-2 font-semibold">MDL D4–7</th>
                        <th className="text-right px-3 py-2 font-semibold">MDL+Guided D4–7</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono">
                      {compRep.fixedBudgetCurve.map((pt) => (
                        <tr key={pt.budget} className="hover:bg-slate-50">
                          <td className="px-3 py-2 text-right font-semibold">{fmtInt(pt.budget)}</td>
                          <td className="px-3 py-2 text-right">{fmtNum(pt.flatExactPct, 1)}%</td>
                          <td className="px-3 py-2 text-right">{fmtNum(pt.mdlExactPct, 1)}%</td>
                          <td className="px-3 py-2 text-right font-semibold text-emerald-700">{fmtNum(pt.mdlGuidedExactPct, 1)}%</td>
                          <td className="px-3 py-2 text-right">{fmtNum(pt.flatD47Pct, 1)}%</td>
                          <td className="px-3 py-2 text-right">{fmtNum(pt.mdlD47Pct, 1)}%</td>
                          <td className="px-3 py-2 text-right font-semibold text-emerald-700">{fmtNum(pt.mdlGuidedD47Pct, 1)}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </>
          )}
        </div>
      )}

      {/* TAB 6: ROBUSTNESS & ROLLBACK */}
      {activeTab === 'robust' && (
        <div className="space-y-4">
          <div className="bg-white border border-slate-200 p-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Phase 6 — Robustness, False-Abstraction Propagation &amp; Rollback (E1-R10-ROBUST)
              </h3>
              <p className="text-xs text-slate-600 mt-0.5">
                Preregisters primary scorer strictly on <code className="font-mono">val</code> (n=12), then runs 5 regimes × 3 losses (OLS / Huber / Tukey) including adversarial deceptive motif injection.
              </p>
            </div>
            <button
              onClick={onRunRobust}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium bg-slate-900 hover:bg-slate-800 text-white cursor-pointer shrink-0"
            >
              <Play className="w-3.5 h-3.5" />
              Run Robustness Matrix
            </button>
          </div>

          {!robustRep ? (
            <div className="bg-white border border-slate-200 p-8 text-center text-sm text-slate-500">
              No <code className="font-mono">E1-R10-ROBUST</code> run recorded yet.
            </div>
          ) : (
            <>
              <div className="grid grid-cols-1 lg:grid-cols-4 gap-3">
                {robustRep.validationPreregistration.map((v) => (
                  <div
                    key={v.loss}
                    className={`p-3 border ${
                      v.selectedAsPrimary ? 'bg-emerald-50 border-emerald-300' : 'bg-white border-slate-200'
                    }`}
                  >
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-mono font-semibold uppercase">{v.loss}</span>
                      {v.selectedAsPrimary && (
                        <span className="text-[10px] font-mono text-emerald-800 font-semibold">PRIMARY (VAL)</span>
                      )}
                    </div>
                    <div className="font-mono text-xs text-slate-700 mt-1">
                      Mean: {fmtNum(v.valMeanExactPct, 1)}% · Outlier: {fmtNum(v.valOutlierExactPct, 1)}%
                    </div>
                  </div>
                ))}
                <div className="bg-white border border-slate-200 p-3">
                  <div className="text-[11px] text-slate-500 uppercase">H5 · Robust + Rollback</div>
                  <div className="mt-1">
                    <StatusTag ok={robustRep.h5Supported} yes="SUPPORTED" no="NOT MET" />
                  </div>
                </div>
              </div>

              <div className="bg-white border border-slate-200 overflow-x-auto">
                <table className="w-full text-xs">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <tr>
                      <th className="text-left px-3 py-2 font-semibold">Regime</th>
                      <th className="text-left px-2 py-2 font-semibold">Loss</th>
                      <th className="text-right px-2 py-2 font-semibold">Train Ok</th>
                      <th className="text-right px-2 py-2 font-semibold">Macros (Bad)</th>
                      <th className="text-right px-2 py-2 font-semibold">False Val %</th>
                      <th className="text-right px-2 py-2 font-semibold">Test A Pre</th>
                      <th className="text-right px-2 py-2 font-semibold">Drop (pp)</th>
                      <th className="text-right px-2 py-2 font-semibold">Rolled Back</th>
                      <th className="text-right px-2 py-2 font-semibold">Test A Post</th>
                      <th className="text-right px-3 py-2 font-semibold">Unaffected Ret.</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono">
                    {robustRep.confirmatoryRows.map((r) => (
                      <tr key={`${r.regime}-${r.loss}`} className="hover:bg-slate-50">
                        <td className="px-3 py-2 font-sans font-medium text-slate-900">{r.regime}</td>
                        <td className="px-2 py-2 uppercase text-slate-700">{r.loss}</td>
                        <td className="px-2 py-2 text-right">{r.trainSolvedCount}/28</td>
                        <td className="px-2 py-2 text-right">
                          {r.learnedMacroCount} ({r.incorrectMacroCount})
                        </td>
                        <td className="px-2 py-2 text-right">{fmtNum(r.falseValidationRatePct, 1)}%</td>
                        <td className="px-2 py-2 text-right">{fmtNum(r.testAExactBeforeRollbackPct, 1)}%</td>
                        <td className="px-2 py-2 text-right text-rose-700">{fmtNum(r.downstreamPropagationDropPp, 1)}</td>
                        <td className="px-2 py-2 text-right">
                          {r.badMacroDetectedAndRolledBack} ({fmtNum(r.rollbackSuccessPct, 0)}%)
                        </td>
                        <td className="px-2 py-2 text-right font-semibold text-emerald-700">
                          {fmtNum(r.testAExactAfterRollbackPct, 1)}%
                        </td>
                        <td className="px-3 py-2 text-right">{fmtNum(r.unaffectedRetentionPct, 1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          )}
        </div>
      )}

      {/* TAB 7: VECTORIAL DSL [EXPLORATORY] */}
      {activeTab === 'vector' && (
        <div className="space-y-4">
          <div className="bg-amber-50 border border-amber-200 p-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
            <div>
              <div className="text-[11px] font-mono uppercase tracking-wider text-amber-800 font-semibold">
                [EXPLORATORY SECONDARY TRACK — STRICTLY SEPARATED FROM SCALAR RESULTS]
              </div>
              <h3 className="text-sm font-semibold text-slate-900 mt-0.5">
                Phase 7 — Typed Vectorial DSL (2D, 3D, 4D) (E1-R10-VEC)
              </h3>
              <p className="text-xs text-slate-700 mt-0.5">
                Tests whether hierarchical macro composition transfers to a predefined typed vector DSL. Does NOT claim open-ended primitive invention.
              </p>
            </div>
            <button
              onClick={onRunVector}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium bg-slate-900 hover:bg-slate-800 text-white cursor-pointer shrink-0"
            >
              <Play className="w-3.5 h-3.5" />
              Run Exploratory Track
            </button>
          </div>

          {!vecRep ? (
            <div className="bg-white border border-slate-200 p-8 text-center text-sm text-slate-500">
              No <code className="font-mono">E1-R10-VEC</code> run recorded yet.
            </div>
          ) : (
            <div className="bg-white border border-slate-200 overflow-x-auto">
              <div className="px-4 py-3 border-b border-slate-200 text-xs text-slate-600">
                Predefined DSL primitives ({vecRep.dslPrimitives.length}):{' '}
                <span className="font-mono text-[11px]">{vecRep.dslPrimitives.join(', ')}</span>
              </div>
              <table className="w-full text-xs">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                  <tr>
                    <th className="text-left px-3 py-2 font-semibold">Dimension</th>
                    <th className="text-right px-3 py-2 font-semibold">Train / Held-Out</th>
                    <th className="text-right px-3 py-2 font-semibold">Learned Macros</th>
                    <th className="text-right px-3 py-2 font-semibold">Flat Exact</th>
                    <th className="text-right px-3 py-2 font-semibold">Hierarchical Exact</th>
                    <th className="text-right px-3 py-2 font-semibold">Δ (pp)</th>
                    <th className="text-right px-3 py-2 font-semibold">Flat Avg Ops</th>
                    <th className="text-right px-3 py-2 font-semibold">Hier. Avg Ops</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono">
                  {vecRep.summariesByDim.map((row) => (
                    <tr key={row.dim} className="hover:bg-slate-50">
                      <td className="px-3 py-2 font-semibold text-slate-900">{row.dim}D Vectors</td>
                      <td className="px-3 py-2 text-right">{row.trainTasks} / {row.heldOutTasks}</td>
                      <td className="px-3 py-2 text-right">{row.learnedVectorMacros}</td>
                      <td className="px-3 py-2 text-right">{fmtNum(row.flatExactPct, 1)}%</td>
                      <td className="px-3 py-2 text-right font-semibold text-emerald-700">{fmtNum(row.hierarchicalExactPct, 1)}%</td>
                      <td className="px-3 py-2 text-right font-semibold">
                        {row.deltaPp >= 0 ? '+' : ''}{fmtNum(row.deltaPp, 1)}
                      </td>
                      <td className="px-3 py-2 text-right">{fmtInt(row.flatAvgOps)}</td>
                      <td className="px-3 py-2 text-right">{fmtInt(row.hierarchicalAvgOps)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <div className="px-4 py-2.5 bg-slate-50 border-t border-slate-200 text-[11px] text-slate-600">
                {vecRep.disclosure}
              </div>
            </div>
          )}
        </div>
      )}

      {/* TAB 8: LIVE GEMINI DEMO */}
      {activeTab === 'gemini' && <LiveGeminiDemo />}
    </div>
  );
};
