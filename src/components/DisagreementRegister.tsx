import React, { useState } from 'react';
import { Plus } from 'lucide-react';
import type { GenesisState } from '../types/genesis';

interface DisagreementRegisterProps {
  state: GenesisState;
  onAddEvidence: (disagreementId: string, supportsHypothesis: string, summary: string) => void;
}

export const DisagreementRegister: React.FC<DisagreementRegisterProps> = ({
  state,
  onAddEvidence,
}) => {
  const [activeId, setActiveId] = useState<string | null>(null);
  const [supports, setSupports] = useState<string>('Inconclusive');
  const [summary, setSummary] = useState<string>('');
  const [err, setErr] = useState<string | null>(null);

  const handleSubmit = (e: React.FormEvent, disagreementId: string) => {
    e.preventDefault();
    if (!summary.trim()) {
      setErr('Describe the empirical observation or citation before logging evidence.');
      return;
    }
    onAddEvidence(disagreementId, supports, summary.trim());
    setSummary('');
    setSupports('Inconclusive');
    setErr(null);
    setActiveId(null);
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-semibold text-slate-900">
          Scientific Disagreement Register
        </h1>
        <p className="text-sm text-slate-600 mt-1">
          Competing hypotheses from the three-document synthesis are preserved explicitly without forcing premature consensus. Agreement across multiple AI models is never treated as scientific proof.
        </p>
      </div>

      <div className="space-y-5">
        {state.disagreements.map((d) => (
          <article key={d.id} className="bg-white border border-slate-200">
            <div className="px-6 py-4 border-b border-slate-200 flex flex-col sm:flex-row sm:items-baseline justify-between gap-2">
              <div>
                <p className="text-xs font-mono text-amber-800">
                  Disagreement {d.number} ({d.id}) · {d.status.replace(/_/g, ' ')} ·{' '}
                  {d.hypotheses.length} competing hypotheses
                </p>
                <h2 className="text-base font-semibold text-slate-900 mt-0.5">{d.title}</h2>
              </div>
              <button
                type="button"
                onClick={() => {
                  setActiveId(activeId === d.id ? null : d.id);
                  setErr(null);
                }}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 cursor-pointer whitespace-nowrap self-start"
              >
                <Plus className="w-3.5 h-3.5" />
                {activeId === d.id ? 'Cancel' : 'Log Evidence Note'}
              </button>
            </div>

            <div className="p-6 space-y-5">
              <p className="text-xs text-slate-600 leading-relaxed">{d.summary}</p>

              {/* Competing hypotheses grid */}
              <div
                className={`grid grid-cols-1 ${
                  d.hypotheses.length === 3 ? 'lg:grid-cols-3' : 'lg:grid-cols-2'
                } gap-4`}
              >
                {d.hypotheses.map((h) => (
                  <div key={h.label} className="bg-slate-50 border border-slate-200 p-4 space-y-2">
                    <p className="text-xs font-mono text-teal-800 font-semibold">
                      {h.label} · {h.title}
                    </p>
                    <p className="text-xs text-slate-900 leading-relaxed">{h.statement}</p>
                    <ul className="text-[11px] text-slate-600 list-disc pl-4 space-y-1">
                      {h.supportingArguments.map((arg) => (
                        <li key={arg}>{arg}</li>
                      ))}
                    </ul>
                    <p className="text-[11px] text-slate-400 pt-1">{h.originatingNote}</p>
                  </div>
                ))}
              </div>

              <div className="grid grid-cols-1 md:grid-cols-3 gap-4 text-xs border-t border-slate-100 pt-4">
                <div>
                  <h3 className="font-semibold text-slate-800 mb-1">Missing Evidence</h3>
                  <ul className="space-y-1 text-slate-600 list-disc pl-4">
                    {d.missingEvidence.map((m) => (
                      <li key={m}>{m}</li>
                    ))}
                  </ul>
                </div>
                <div>
                  <h3 className="font-semibold text-slate-800 mb-1">Required Experiment</h3>
                  <p className="text-slate-600 leading-relaxed">{d.requiredExperiment}</p>
                </div>
                <div>
                  <h3 className="font-semibold text-slate-800 mb-1">Falsification Criteria</h3>
                  <p className="text-slate-600 leading-relaxed">{d.falsificationCriteria}</p>
                </div>
              </div>

              {activeId === d.id && (
                <form
                  onSubmit={(e) => handleSubmit(e, d.id)}
                  className="bg-slate-50 border border-slate-200 p-4 space-y-3"
                >
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                    <div>
                      <label
                        htmlFor={`ev-sup-${d.id}`}
                        className="block text-xs font-medium text-slate-700 mb-1"
                      >
                        Direction of Evidence
                      </label>
                      <select
                        id={`ev-sup-${d.id}`}
                        value={supports}
                        onChange={(e) => setSupports(e.target.value)}
                        className="w-full px-2.5 py-1.5 text-xs bg-white border border-slate-300"
                      >
                        <option value="Inconclusive">Inconclusive / Mixed</option>
                        {d.hypotheses.map((h) => (
                          <option key={h.label} value={h.label}>
                            Supports {h.label}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="md:col-span-2">
                      <label
                        htmlFor={`ev-sum-${d.id}`}
                        className="block text-xs font-medium text-slate-700 mb-1"
                      >
                        Empirical Summary / Experiment Run ID
                      </label>
                      <input
                        id={`ev-sum-${d.id}`}
                        type="text"
                        value={summary}
                        onChange={(e) => setSummary(e.target.value)}
                        placeholder="e.g., Run E1-R1 showed +18 pp retention at 3.1x memory cost..."
                        className="w-full px-2.5 py-1.5 text-xs bg-white border border-slate-300"
                      />
                    </div>
                  </div>
                  {err && <p className="text-xs text-rose-700" role="alert">{err}</p>}
                  <button
                    type="submit"
                    className="px-3.5 py-1.5 text-xs font-medium text-white bg-teal-700 hover:bg-teal-800 cursor-pointer"
                  >
                    Append Evidence Entry
                  </button>
                </form>
              )}

              {d.evidenceLog.length > 0 && (
                <div className="border-t border-slate-100 pt-3 space-y-1.5">
                  <h3 className="text-xs font-semibold text-slate-800">
                    Logged Evidence ({d.evidenceLog.length})
                  </h3>
                  <ul className="space-y-1 text-xs text-slate-700">
                    {d.evidenceLog.map((ev) => (
                      <li key={ev.id} className="leading-relaxed">
                        <span className="font-mono text-slate-500">
                          {new Date(ev.timestamp).toLocaleDateString()} · {ev.supportsHypothesis} ·{' '}
                        </span>
                        {ev.summary}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </article>
        ))}
      </div>

      {/* Explicit Consciousness Position Note (PDF p.13) */}
      <section className="bg-white border border-slate-200 p-5 text-xs text-slate-600 leading-relaxed">
        <strong className="text-slate-900">Scope note on consciousness: </strong>
        Project Genesis does not treat consciousness, subjective experience, or any specific theory of phenomenal consciousness as a prerequisite for AGI. Functional information integration and cognitive coordination are investigated independently.
      </section>
    </div>
  );
};
