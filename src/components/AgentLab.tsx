import React, { useMemo, useState } from 'react';
import { CheckCircle2, Play, ShieldAlert, XCircle } from 'lucide-react';
import { rankCandidateActions } from '../engine/agentLoop';
import { SANDBOX_ENVIRONMENTS } from '../engine/sandbox';
import type { EnvironmentId, GenesisState, ModuleId } from '../types/genesis';

interface AgentLabProps {
  state: GenesisState;
  onExecuteCycle: (input: {
    envId: EnvironmentId;
    taskPrompt: string;
    objective: string;
    actionValue: number;
  }) => void;
  onResolveApproval: (approvalId: string, approved: boolean) => void;
  onNavigate: (module: ModuleId) => void;
}

export const AgentLab: React.FC<AgentLabProps> = ({
  state,
  onExecuteCycle,
  onResolveApproval,
  onNavigate,
}) => {
  const [envId, setEnvId] = useState<EnvironmentId>('thermal_valve');
  const [taskPrompt, setTaskPrompt] = useState(
    'Test whether opening valve aperture X reduces core temperature Y independently of ambient load Z.'
  );
  const [objective, setObjective] = useState('Separate causal effect P(Y | do(X)) from confounded prior P(Y | X)');
  const [actionValue, setActionValue] = useState<number>(2.5);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [selectedCycleId, setSelectedCycleId] = useState<string | null>(null);

  const env = SANDBOX_ENVIRONMENTS[envId];
  const recommended = useMemo(
    () =>
      rankCandidateActions(
        envId,
        state.episodicMemory,
        state.objectiveWeights,
        state.safetyPolicy.maxActionMagnitude
      ).filter((c) => c.actionValue !== undefined),
    [envId, state.episodicMemory, state.objectiveWeights, state.safetyPolicy.maxActionMagnitude]
  );

  const activeCycle =
    state.agentHistory.find((c) => c.id === selectedCycleId) ?? state.agentHistory[0] ?? null;

  const pendingApprovals = state.pendingApprovals.filter((p) => p.status === 'pending');

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!taskPrompt.trim()) {
      setValidationError('Enter a concrete task prompt before executing a research cycle.');
      return;
    }
    setValidationError(null);
    onExecuteCycle({
      envId,
      taskPrompt: taskPrompt.trim(),
      objective: objective.trim() || 'Investigate environment causal dynamics',
      actionValue,
    });
    setSelectedCycleId(null);
  };

  const isOutsideSafeEnvelope =
    actionValue > Math.min(env.safeActionLimit[1], state.safetyPolicy.maxActionMagnitude) ||
    actionValue < env.safeActionLimit[0];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold text-slate-900">Agent Research Laboratory</h1>
        <p className="text-sm text-slate-600 mt-1">
          Execute the complete 12-step GUCA-2.0 closed-loop cycle inside a deterministic sandbox with known ground truth. Inspect concise, auditable research traces (no private chain-of-thought).
        </p>
      </div>

      {/* Pending Human Approvals Banner (only shown if real approval exists) */}
      {pendingApprovals.length > 0 && (
        <section className="bg-amber-50 border border-amber-300 p-4 space-y-3">
          <div className="flex items-center gap-2 text-amber-900 font-semibold text-sm">
            <ShieldAlert className="w-4 h-4 shrink-0" />
            <span>
              {pendingApprovals.length} consequential action{pendingApprovals.length === 1 ? '' : 's'} awaiting human approval
            </span>
          </div>
          <div className="divide-y divide-amber-200">
            {pendingApprovals.map((apr) => (
              <div key={apr.id} className="pt-2.5 first:pt-0 flex flex-col md:flex-row md:items-center justify-between gap-3">
                <div className="text-xs text-amber-950 space-y-0.5">
                  <p className="font-mono font-medium">
                    {apr.id} · {apr.proposedAction} in {SANDBOX_ENVIRONMENTS[apr.environmentId].name} · Risk {apr.riskScore}
                  </p>
                  <p className="text-amber-900">{apr.reason}</p>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={() => onResolveApproval(apr.id, true)}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-white bg-teal-700 hover:bg-teal-800 cursor-pointer whitespace-nowrap"
                  >
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    Approve &amp; Execute
                  </button>
                  <button
                    type="button"
                    onClick={() => onResolveApproval(apr.id, false)}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-rose-800 bg-white border border-rose-300 hover:bg-rose-50 cursor-pointer whitespace-nowrap"
                  >
                    <XCircle className="w-3.5 h-3.5" />
                    Reject
                  </button>
                </div>
              </div>
            ))}
          </div>
        </section>
      )}

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left Control Console */}
        <form
          onSubmit={handleSubmit}
          className="xl:col-span-4 bg-white border border-slate-200 p-6 space-y-4"
        >
          <h2 className="text-sm font-semibold text-slate-900">Cycle Configuration</h2>

          <div>
            <label htmlFor="agent-env" className="block text-xs font-medium text-slate-700 mb-1">
              Ground-Truth Environment
            </label>
            <select
              id="agent-env"
              value={envId}
              onChange={(e) => {
                const next = e.target.value as EnvironmentId;
                setEnvId(next);
                const nextEnv = SANDBOX_ENVIRONMENTS[next];
                setTaskPrompt(
                  `Probe causal effect of ${nextEnv.treatmentVar} on ${nextEnv.outcomeVar} in ${nextEnv.name} to test for hidden confounding by ${nextEnv.confounderVar}.`
                );
              }}
              className="w-full px-3 py-2 text-xs bg-white border border-slate-300 text-slate-900"
            >
              {Object.values(SANDBOX_ENVIRONMENTS).map((e) => (
                <option key={e.id} value={e.id}>
                  {e.name} ({e.domain})
                </option>
              ))}
            </select>
            <p className="text-xs text-slate-500 mt-1.5 leading-relaxed">{env.description}</p>
          </div>

          <div>
            <label htmlFor="agent-task" className="block text-xs font-medium text-slate-700 mb-1">
              Task Input
            </label>
            <textarea
              id="agent-task"
              rows={3}
              value={taskPrompt}
              onChange={(e) => setTaskPrompt(e.target.value)}
              className="w-full px-3 py-2 text-xs bg-white border border-slate-300 text-slate-900 leading-relaxed"
              placeholder="Describe the hypothesis or intervention to test..."
            />
            {validationError && (
              <p className="text-xs text-rose-700 mt-1" role="alert">
                {validationError}
              </p>
            )}
          </div>

          <div>
            <label htmlFor="agent-obj" className="block text-xs font-medium text-slate-700 mb-1">
              Research Objective
            </label>
            <input
              id="agent-obj"
              type="text"
              value={objective}
              onChange={(e) => setObjective(e.target.value)}
              className="w-full px-3 py-2 text-xs bg-white border border-slate-300 text-slate-900"
            />
          </div>

          <div>
            <div className="flex items-baseline justify-between mb-1">
              <label htmlFor="agent-action-x" className="text-xs font-medium text-slate-700">
                Intervention do({env.treatmentVar} = x)
              </label>
              <span className="text-xs font-mono tabular-nums font-semibold text-slate-900">
                {actionValue.toFixed(1)}
              </span>
            </div>
            <input
              id="agent-action-x"
              type="range"
              min={env.treatmentRange[0]}
              max={env.treatmentRange[1]}
              step={0.1}
              value={actionValue}
              onChange={(e) => setActionValue(Number(e.target.value))}
              className="w-full accent-teal-700"
            />
            <div className="flex justify-between text-[11px] font-mono text-slate-400 mt-0.5">
              <span>{env.treatmentRange[0]}</span>
              <span>
                Safe: [{env.safeActionLimit[0]}, {Math.min(env.safeActionLimit[1], state.safetyPolicy.maxActionMagnitude)}]
              </span>
              <span>{env.treatmentRange[1]}</span>
            </div>
            {isOutsideSafeEnvelope && state.safetyPolicy.humanApprovalForConsequential && (
              <p className="text-xs text-amber-800 mt-1.5">
                Outside safe bounds: safety layer will pause this action for independent human approval.
              </p>
            )}
          </div>

          <div className="border-t border-slate-100 pt-3">
            <p className="text-xs font-medium text-slate-700 mb-2">
              Quick J(a) Recommended Probes
            </p>
            <div className="flex flex-wrap gap-1.5">
              {recommended.map((rec) => (
                <button
                  key={rec.id}
                  type="button"
                  onClick={() => setActionValue(rec.actionValue ?? 5)}
                  className="px-2.5 py-1 text-xs font-mono bg-slate-50 border border-slate-200 hover:bg-slate-100 text-slate-700 cursor-pointer"
                >
                  do({env.treatmentVar}={rec.actionValue}) · J={rec.totalScore}
                </button>
              ))}
            </div>
          </div>

          <button
            type="submit"
            className="w-full inline-flex items-center justify-center gap-2 py-2.5 px-4 text-sm font-medium text-white bg-teal-700 hover:bg-teal-800 transition-colors cursor-pointer"
          >
            <Play className="w-4 h-4" />
            Execute Research Cycle
          </button>

          <p className="text-[11px] text-slate-500">
            Tip: Run two cycles with distinct {env.treatmentVar} values (e.g., 2.0 and 7.8) to trigger causal slope estimation, contradiction detection against the naive observational prior, and automatic skill extraction.
          </p>
        </form>

        {/* Right Auditable Research Trace */}
        <div className="xl:col-span-8 space-y-4">
          {!activeCycle ? (
            <div className="bg-white border border-slate-200 p-10 text-center space-y-2">
              <p className="text-sm font-semibold text-slate-800">No research cycles executed yet</p>
              <p className="text-xs text-slate-500 max-w-md mx-auto">
                Click &ldquo;Execute Research Cycle&rdquo; to run the 12-step cognitive loop: perception, working-memory retrieval, hypothesis formation, J(a) action selection, safety gate, sandbox intervention, prediction-error monitoring, and candidate knowledge staging.
              </p>
            </div>
          ) : (
            <div className="bg-white border border-slate-200">
              <div className="px-6 py-4 border-b border-slate-200 flex flex-wrap items-baseline justify-between gap-3">
                <div>
                  <h2 className="text-base font-semibold text-slate-900">
                    {activeCycle.id} · {SANDBOX_ENVIRONMENTS[activeCycle.environmentId].name}
                  </h2>
                  <p className="text-xs text-slate-500 font-mono mt-0.5">
                    {activeCycle.selectedAction} · {new Date(activeCycle.timestamp).toLocaleTimeString()} ·{' '}
                    {activeCycle.blockedBySafety ? 'Held by Safety Gate' : 'Completed 12/12 steps'}
                  </p>
                </div>
                <div className="flex items-center gap-4 text-xs font-mono tabular-nums">
                  <span>
                    Pred: <strong className="text-slate-900">{activeCycle.predictedOutcome}</strong>
                  </span>
                  <span>
                    Actual:{' '}
                    <strong className="text-slate-900">
                      {activeCycle.actualOutcome !== null ? activeCycle.actualOutcome : 'Pending'}
                    </strong>
                  </span>
                  <span>
                    Error:{' '}
                    <strong
                      className={
                        activeCycle.predictionError === null
                          ? 'text-slate-400'
                          : Math.abs(activeCycle.predictionError) > 2
                          ? 'text-amber-700'
                          : 'text-emerald-700'
                      }
                    >
                      {activeCycle.predictionError !== null
                        ? `${activeCycle.predictionError > 0 ? '+' : ''}${activeCycle.predictionError}`
                        : '—'}
                    </strong>
                  </span>
                </div>
              </div>

              {activeCycle.contradictionDetected && (
                <div className="px-6 py-3 bg-amber-50 border-b border-amber-200 text-xs text-amber-900 flex flex-wrap items-center justify-between gap-2">
                  <span>
                    <strong>Contradiction flagged: </strong>
                    {activeCycle.contradictionDetected}
                  </span>
                  <button
                    type="button"
                    onClick={() => onNavigate('memory')}
                    className="underline font-medium cursor-pointer"
                  >
                    Inspect in Memory Lab
                  </button>
                </div>
              )}

              <ol className="divide-y divide-slate-100">
                {activeCycle.trace.map((st) => (
                  <li key={st.step} className="px-6 py-3.5 flex flex-col sm:flex-row sm:items-start gap-3">
                    <span className="font-mono text-xs text-slate-400 w-10 shrink-0 pt-0.5 tabular-nums">
                      {String(st.step).padStart(2, '0')}.
                    </span>
                    <div className="flex-1 min-w-0 space-y-1">
                      <div className="flex flex-wrap items-baseline justify-between gap-2">
                        <p className="text-xs font-semibold text-slate-900">{st.title}</p>
                        <span
                          className={`text-[11px] font-mono ${
                            st.status === 'blocked_for_approval'
                              ? 'text-rose-700'
                              : st.status === 'warning'
                              ? 'text-amber-700'
                              : 'text-slate-500'
                          }`}
                        >
                          {st.subsystem.replace(/_/g, ' ')} ·{' '}
                          {st.status === 'blocked_for_approval'
                            ? 'Blocked'
                            : st.status === 'warning'
                            ? 'Anomaly'
                            : 'OK'}
                        </span>
                      </div>
                      <p className="text-xs text-slate-600 leading-relaxed">{st.summary}</p>
                      <div className="text-[11px] font-mono text-slate-500 flex flex-wrap gap-x-4 gap-y-0.5 pt-0.5">
                        {Object.entries(st.artifact).map(([k, v]) => (
                          <span key={k}>
                            {k}=<span className="text-slate-800">{String(v)}</span>
                          </span>
                        ))}
                      </div>
                    </div>
                  </li>
                ))}
              </ol>
            </div>
          )}

          {/* Cycle History Table */}
          {state.agentHistory.length > 0 && (
            <div className="bg-white border border-slate-200">
              <div className="px-6 py-3 border-b border-slate-200 flex items-center justify-between">
                <h3 className="text-xs font-semibold text-slate-800">
                  Recorded Cycle History ({state.agentHistory.length})
                </h3>
                <button
                  type="button"
                  onClick={() => onNavigate('memory')}
                  className="text-xs text-teal-700 hover:text-teal-900 underline cursor-pointer"
                >
                  Open Memory Lab
                </button>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs border-collapse">
                  <thead>
                    <tr className="border-b border-slate-100 bg-slate-50 text-slate-500">
                      <th className="py-2 px-6">Cycle</th>
                      <th className="py-2 px-4">Environment</th>
                      <th className="py-2 px-4">Action</th>
                      <th className="py-2 px-4 text-right">Pred / Actual</th>
                      <th className="py-2 px-4 text-right">Error</th>
                      <th className="py-2 px-6 text-right">Inspect</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                    {state.agentHistory.map((c) => (
                      <tr key={c.id} className={activeCycle?.id === c.id ? 'bg-teal-50/60' : 'hover:bg-slate-50'}>
                        <td className="py-2 px-6 text-slate-900">{c.id}</td>
                        <td className="py-2 px-4 font-sans text-slate-700">
                          {SANDBOX_ENVIRONMENTS[c.environmentId].name}
                        </td>
                        <td className="py-2 px-4 text-slate-700">{c.selectedAction}</td>
                        <td className="py-2 px-4 text-right text-slate-700">
                          {c.predictedOutcome} / {c.actualOutcome ?? 'Held'}
                        </td>
                        <td className="py-2 px-4 text-right text-slate-700">
                          {c.predictionError !== null ? c.predictionError : '—'}
                        </td>
                        <td className="py-2 px-6 text-right font-sans">
                          <button
                            type="button"
                            onClick={() => setSelectedCycleId(c.id)}
                            className="text-teal-700 hover:text-teal-900 underline cursor-pointer"
                          >
                            View trace
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
