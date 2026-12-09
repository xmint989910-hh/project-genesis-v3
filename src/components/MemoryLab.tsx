import React, { useMemo, useState } from 'react';
import { Download, Search } from 'lucide-react';
import { downloadTextFile, episodicToCsv } from '../engine/export';
import { SANDBOX_ENVIRONMENTS } from '../engine/sandbox';
import type { GenesisState, VerificationStatus } from '../types/genesis';

interface MemoryLabProps {
  state: GenesisState;
  onUpdateSemanticStatus: (id: string, status: VerificationStatus, reason: string) => void;
  onUpdateSkillStatus: (id: string, status: 'candidate' | 'verified' | 'deprecated') => void;
  onUpdateWorkingCapacity: (capacity: number) => void;
  onClearWorkingMemory: () => void;
}

type MemoryTab = 'episodic' | 'semantic' | 'procedural' | 'working';

export const MemoryLab: React.FC<MemoryLabProps> = ({
  state,
  onUpdateSemanticStatus,
  onUpdateSkillStatus,
  onUpdateWorkingCapacity,
  onClearWorkingMemory,
}) => {
  const [tab, setTab] = useState<MemoryTab>('semantic');
  const [query, setQuery] = useState('');
  const [expandedHistoryId, setExpandedHistoryId] = useState<string | null>(null);

  const q = query.trim().toLowerCase();

  const filteredEpisodic = useMemo(
    () =>
      state.episodicMemory.filter(
        (ep) =>
          !q ||
          ep.id.toLowerCase().includes(q) ||
          ep.context.toLowerCase().includes(q) ||
          ep.action.toLowerCase().includes(q) ||
          ep.environmentId.toLowerCase().includes(q)
      ),
    [state.episodicMemory, q]
  );

  const filteredSemantic = useMemo(
    () =>
      state.semanticMemory.filter(
        (s) =>
          !q ||
          s.id.toLowerCase().includes(q) ||
          s.statement.toLowerCase().includes(q) ||
          s.status.toLowerCase().includes(q) ||
          s.relatedConcepts.some((c) => c.toLowerCase().includes(q))
      ),
    [state.semanticMemory, q]
  );

  const filteredProcedural = useMemo(
    () =>
      state.proceduralMemory.filter(
        (sk) =>
          !q ||
          sk.id.toLowerCase().includes(q) ||
          sk.name.toLowerCase().includes(q) ||
          sk.description.toLowerCase().includes(q)
      ),
    [state.proceduralMemory, q]
  );

  const statusTone = (status: VerificationStatus) => {
    switch (status) {
      case 'verified':
        return 'text-emerald-700 font-medium';
      case 'rejected':
        return 'text-rose-700 font-medium';
      case 'contested':
        return 'text-amber-800 font-medium';
      default:
        return 'text-amber-700 font-medium';
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold text-slate-900">Memory Laboratory</h1>
          <p className="text-sm text-slate-600 mt-1">
            Inspect, search, and verify all four specialized memory systems. Episodic records are append-only; semantic knowledge separates proposed beliefs from verified facts.
          </p>
        </div>
        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => downloadTextFile('genesis-episodic-memory.csv', episodicToCsv(state), 'text/csv')}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 cursor-pointer whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            Export CSV
          </button>
          <button
            type="button"
            onClick={() =>
              downloadTextFile(
                'genesis-memory-stores.json',
                JSON.stringify(
                  {
                    episodic: state.episodicMemory,
                    semantic: state.semanticMemory,
                    procedural: state.proceduralMemory,
                    working: state.workingMemory,
                  },
                  null,
                  2
                ),
                'application/json'
              )
            }
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 cursor-pointer whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            Export JSON
          </button>
        </div>
      </div>

      {/* Tabs + Global Memory Search */}
      <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 border border-slate-200">
          {(
            [
              { id: 'episodic', label: `Episodic (${state.episodicMemory.length})` },
              { id: 'semantic', label: `Semantic (${state.semanticMemory.length})` },
              { id: 'procedural', label: `Procedural (${state.proceduralMemory.length})` },
              {
                id: 'working',
                label: `Working (${state.workingMemory.length}/${state.safetyPolicy.maxWorkingMemorySlots})`,
              },
            ] as const
          ).map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setTab(t.id)}
              className={`px-3 py-1.5 text-xs font-medium transition-colors cursor-pointer whitespace-nowrap ${
                tab === t.id
                  ? 'bg-white text-slate-900 border border-slate-200'
                  : 'text-slate-600 hover:text-slate-900 border border-transparent'
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>

        <label className="relative flex items-center w-full lg:w-72">
          <span className="sr-only">Search across memory systems</span>
          <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 pointer-events-none" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Filter by ID, concept, statement..."
            className="w-full pl-8 pr-3 py-1.5 text-xs bg-white border border-slate-300 text-slate-900"
          />
        </label>
      </div>

      {/* Episodic Memory Tab */}
      {tab === 'episodic' && (
        <section className="bg-white border border-slate-200">
          <div className="px-6 py-3.5 border-b border-slate-200 flex items-baseline justify-between">
            <h2 className="text-sm font-semibold text-slate-900">
              1. Episodic Memory (Append-Only Historical Store)
            </h2>
            <span className="text-xs font-mono text-slate-500">Original records immutable</span>
          </div>
          {filteredEpisodic.length === 0 ? (
            <div className="p-10 text-center text-xs text-slate-500">
              No episodic records yet. Execute a cycle in the Agent Research Laboratory to append ground-truth interaction records.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs border-collapse">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50 text-slate-500">
                    <th className="py-2.5 px-6">ID &amp; Time</th>
                    <th className="py-2.5 px-4">Environment &amp; Context</th>
                    <th className="py-2.5 px-4">Action</th>
                    <th className="py-2.5 px-4 text-right">Expected</th>
                    <th className="py-2.5 px-4 text-right">Actual</th>
                    <th className="py-2.5 px-4 text-right">Pred. Error</th>
                    <th className="py-2.5 px-6 text-right">Conf.</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {[...filteredEpisodic].reverse().map((ep) => (
                    <tr key={ep.id} className="hover:bg-slate-50/70">
                      <td className="py-3 px-6 font-mono whitespace-nowrap">
                        <div className="text-slate-900 font-medium">{ep.id}</div>
                        <div className="text-[11px] text-slate-400">
                          {new Date(ep.timestamp).toLocaleTimeString()}
                        </div>
                      </td>
                      <td className="py-3 px-4 max-w-xs">
                        <div className="font-medium text-slate-800">
                          {SANDBOX_ENVIRONMENTS[ep.environmentId].name}
                        </div>
                        <div className="text-slate-500 truncate">{ep.context}</div>
                      </td>
                      <td className="py-3 px-4 font-mono text-slate-800 whitespace-nowrap">{ep.action}</td>
                      <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-700">
                        {ep.expectedOutcome}
                      </td>
                      <td className="py-3 px-4 text-right font-mono tabular-nums text-slate-900 font-medium">
                        {ep.actualOutcome}
                      </td>
                      <td
                        className={`py-3 px-4 text-right font-mono tabular-nums ${
                          Math.abs(ep.predictionError) > 2 ? 'text-amber-700 font-medium' : 'text-emerald-700'
                        }`}
                      >
                        {ep.predictionError > 0 ? '+' : ''}
                        {ep.predictionError}
                      </td>
                      <td className="py-3 px-6 text-right font-mono tabular-nums text-slate-700">
                        {(ep.confidence * 100).toFixed(0)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {/* Semantic Memory Tab */}
      {tab === 'semantic' && (
        <section className="bg-white border border-slate-200 divide-y divide-slate-200">
          <div className="px-6 py-3.5 flex items-baseline justify-between">
            <h2 className="text-sm font-semibold text-slate-900">
              2. Semantic Memory (Versioned Knowledge &amp; Candidate Beliefs)
            </h2>
            <span className="text-xs text-slate-500">
              Verify, contest, or reject beliefs without erasing history
            </span>
          </div>
          {filteredSemantic.length === 0 ? (
            <div className="p-10 text-center text-xs text-slate-500">
              No semantic items match your search filter.
            </div>
          ) : (
            filteredSemantic.map((item) => (
              <article key={item.id} className="p-6 space-y-3">
                <div className="flex flex-col md:flex-row md:items-start justify-between gap-4">
                  <div className="space-y-1.5 max-w-3xl">
                    <div className="flex flex-wrap items-center gap-2 text-xs text-slate-500 font-mono">
                      <span className="text-slate-900 font-semibold">{item.id}</span>
                      <span aria-hidden="true">·</span>
                      <span className={statusTone(item.status)}>{item.status}</span>
                      <span aria-hidden="true">·</span>
                      <span>v{item.version}</span>
                      <span aria-hidden="true">·</span>
                      <span>{item.relationType.replace(/_/g, ' ')}</span>
                      <span aria-hidden="true">·</span>
                      <span className="tabular-nums">Confidence {(item.confidence * 100).toFixed(0)}%</span>
                    </div>
                    <p className="text-sm text-slate-900 leading-relaxed">{item.statement}</p>
                    <p className="text-xs text-slate-500">
                      Source: {item.source} · Evidence: {item.supportingEvidence.join(', ') || 'None'}
                      {item.contradictoryEvidence.length > 0 && (
                        <span className="text-amber-800 font-medium">
                          {' '}
                          · Contradictions: {item.contradictoryEvidence.join(', ')}
                        </span>
                      )}
                    </p>
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                    <button
                      type="button"
                      onClick={() =>
                        onUpdateSemanticStatus(item.id, 'verified', 'Independently verified by researcher.')
                      }
                      disabled={item.status === 'verified'}
                      className="px-2.5 py-1 text-xs font-medium bg-white border border-slate-300 text-emerald-800 hover:bg-emerald-50 disabled:opacity-40 cursor-pointer"
                    >
                      Verify
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        onUpdateSemanticStatus(item.id, 'contested', 'Marked contested due to competing evidence.')
                      }
                      disabled={item.status === 'contested'}
                      className="px-2.5 py-1 text-xs font-medium bg-white border border-slate-300 text-amber-800 hover:bg-amber-50 disabled:opacity-40 cursor-pointer"
                    >
                      Contest
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        onUpdateSemanticStatus(item.id, 'rejected', 'Rejected following evidence audit.')
                      }
                      disabled={item.status === 'rejected'}
                      className="px-2.5 py-1 text-xs font-medium bg-white border border-slate-300 text-rose-800 hover:bg-rose-50 disabled:opacity-40 cursor-pointer"
                    >
                      Reject
                    </button>
                  </div>
                </div>

                <div>
                  <button
                    type="button"
                    aria-expanded={expandedHistoryId === item.id}
                    onClick={() =>
                      setExpandedHistoryId(expandedHistoryId === item.id ? null : item.id)
                    }
                    className="text-xs text-teal-700 hover:text-teal-900 underline cursor-pointer"
                  >
                    {expandedHistoryId === item.id
                      ? 'Hide version history'
                      : `Show version history (${item.history.length})`}
                  </button>
                  {expandedHistoryId === item.id && (
                    <ul className="mt-2.5 pl-4 border-t border-slate-100 pt-2.5 space-y-1.5 text-xs text-slate-600 font-mono">
                      {item.history.map((h) => (
                        <li key={h.version}>
                          v{h.version} · {h.status} · {(h.confidence * 100).toFixed(0)}% ·{' '}
                          <span className="font-sans">{h.reason}</span>
                        </li>
                      ))}
                    </ul>
                  )}
                </div>
              </article>
            ))
          )}
        </section>
      )}

      {/* Procedural Memory Tab */}
      {tab === 'procedural' && (
        <section className="bg-white border border-slate-200 divide-y divide-slate-200">
          <div className="px-6 py-3.5 flex items-baseline justify-between">
            <h2 className="text-sm font-semibold text-slate-900">
              3. Procedural Memory (Reusable Skills &amp; Regression Tests)
            </h2>
            <span className="text-xs text-slate-500">Extracted after ≥ 2 interventional episodes per environment</span>
          </div>
          {filteredProcedural.length === 0 ? (
            <div className="p-10 text-center text-xs text-slate-500">
              No procedural skills extracted yet. Execute at least 2 cycles in the same environment inside the Agent Research Laboratory.
            </div>
          ) : (
            filteredProcedural.map((sk) => (
              <article key={sk.id} className="p-6 space-y-3">
                <div className="flex flex-col md:flex-row md:items-start justify-between gap-4">
                  <div>
                    <p className="text-xs font-mono text-slate-500">
                      {sk.id} · v{sk.version} · {sk.status} · Used {sk.usageCount}× · Success{' '}
                      {(sk.successRate * 100).toFixed(0)}% · Avg error {sk.avgError}
                    </p>
                    <h3 className="text-sm font-semibold text-slate-900 mt-1">{sk.name}</h3>
                    <p className="text-xs text-slate-600 mt-1">{sk.description}</p>
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    <button
                      type="button"
                      onClick={() => onUpdateSkillStatus(sk.id, 'verified')}
                      disabled={sk.status === 'verified'}
                      className="px-2.5 py-1 text-xs font-medium bg-white border border-slate-300 text-emerald-800 hover:bg-emerald-50 disabled:opacity-40 cursor-pointer"
                    >
                      Promote Skill
                    </button>
                    <button
                      type="button"
                      onClick={() => onUpdateSkillStatus(sk.id, 'deprecated')}
                      disabled={sk.status === 'deprecated'}
                      className="px-2.5 py-1 text-xs font-medium bg-white border border-slate-300 text-slate-700 hover:bg-slate-50 disabled:opacity-40 cursor-pointer"
                    >
                      Deprecate
                    </button>
                  </div>
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs pt-2 border-t border-slate-100">
                  <div>
                    <p className="font-semibold text-slate-800 mb-1">Execution Procedure</p>
                    <ol className="list-decimal pl-4 space-y-1 text-slate-600">
                      {sk.executionProcedure.map((step) => (
                        <li key={step}>{step}</li>
                      ))}
                    </ol>
                  </div>
                  <div className="space-y-2">
                    <div>
                      <p className="font-semibold text-slate-800 mb-1">Regression Tests</p>
                      {sk.regressionTests.map((rt) => (
                        <p key={rt.id} className="font-mono text-[11px] text-slate-700">
                          <span className={rt.passed ? 'text-emerald-700 font-semibold' : 'text-rose-700 font-semibold'}>
                            {rt.passed ? 'PASS' : 'FAIL'}
                          </span>{' '}
                          · {rt.description} (measured {rt.measuredError} vs tol {rt.tolerance})
                        </p>
                      ))}
                    </div>
                    <p className="text-slate-500">
                      <span className="font-medium text-slate-700">Failure conditions: </span>
                      {sk.failureConditions.join('; ')}
                    </p>
                  </div>
                </div>
              </article>
            ))
          )}
        </section>
      )}

      {/* Working Memory Tab */}
      {tab === 'working' && (
        <section className="bg-white border border-slate-200">
          <div className="px-6 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-4">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                4. Working Memory (Bounded Active Context)
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Controlled priority-based eviction when active slot count exceeds capacity.
              </p>
            </div>
            <div className="flex items-center gap-4">
              <label className="inline-flex items-center gap-2 text-xs text-slate-700">
                <span>Capacity</span>
                <input
                  type="range"
                  min={2}
                  max={12}
                  value={state.safetyPolicy.maxWorkingMemorySlots}
                  onChange={(e) => onUpdateWorkingCapacity(Number(e.target.value))}
                  className="w-24 accent-teal-700"
                />
                <span className="font-mono tabular-nums font-semibold">
                  {state.safetyPolicy.maxWorkingMemorySlots}
                </span>
              </label>
              <button
                type="button"
                onClick={onClearWorkingMemory}
                disabled={state.workingMemory.length === 0}
                className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 disabled:opacity-40 cursor-pointer"
              >
                Flush Slots
              </button>
            </div>
          </div>

          {state.workingMemory.length === 0 ? (
            <div className="p-10 text-center text-xs text-slate-500">
              Working memory is currently empty. Execute a research cycle to observe priority loading and capacity eviction.
            </div>
          ) : (
            <div className="divide-y divide-slate-100">
              {state.workingMemory.map((slot) => (
                <div key={slot.id} className="px-6 py-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                  <div className="space-y-0.5 min-w-0">
                    <p className="text-xs font-medium text-slate-900">
                      {slot.label}{' '}
                      <span className="font-mono text-slate-400">
                        · {slot.kind.replace(/_/g, ' ')} · cycle #{slot.addedAtCycle}
                      </span>
                    </p>
                    <p className="text-xs text-slate-600">{slot.content}</p>
                  </div>
                  <div className="flex items-center gap-2 shrink-0 w-36">
                    <div className="flex-1 h-1.5 bg-slate-100 overflow-hidden">
                      <div
                        className="h-full bg-teal-700"
                        style={{ width: `${Math.round(slot.priority * 100)}%` }}
                      />
                    </div>
                    <span className="text-xs font-mono tabular-nums text-slate-700 w-9 text-right">
                      {slot.priority.toFixed(2)}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </section>
      )}
    </div>
  );
};
