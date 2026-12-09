import React, { useMemo, useState } from 'react';
import { Download, Plus, Search } from 'lucide-react';
import { LEDGER_CATEGORY_META } from '../data/referenceData';
import { downloadTextFile, ledgerToCsv, ledgerToMarkdown } from '../engine/export';
import type { GenesisState, LedgerCategory } from '../types/genesis';

interface ResearchLedgerProps {
  state: GenesisState;
  onAddEntry: (entry: {
    category: LedgerCategory;
    title: string;
    summary: string;
    provenance: string;
    confidence: number | null;
  }) => void;
}

const ALL_CATEGORIES = Object.keys(LEDGER_CATEGORY_META) as LedgerCategory[];

export const ResearchLedger: React.FC<ResearchLedgerProps> = ({ state, onAddEntry }) => {
  const [categoryFilter, setCategoryFilter] = useState<'all' | LedgerCategory>('all');
  const [search, setSearch] = useState('');
  const [showForm, setShowForm] = useState(false);

  const [category, setCategory] = useState<LedgerCategory>('established_observation');
  const [title, setTitle] = useState('');
  const [summary, setSummary] = useState('');
  const [provenance, setProvenance] = useState('Researcher notebook');
  const [confidence, setConfidence] = useState<string>('');
  const [error, setError] = useState<string | null>(null);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return state.ledger.filter((e) => {
      if (categoryFilter !== 'all' && e.category !== categoryFilter) return false;
      if (!q) return true;
      return (
        e.id.toLowerCase().includes(q) ||
        e.title.toLowerCase().includes(q) ||
        e.summary.toLowerCase().includes(q) ||
        e.provenance.toLowerCase().includes(q)
      );
    });
  }, [state.ledger, categoryFilter, search]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!title.trim() || !summary.trim()) {
      setError('Provide both a title and a concise summary to append to the immutable ledger.');
      return;
    }
    const confNum = confidence.trim() === '' ? null : Math.max(0, Math.min(1, Number(confidence)));
    onAddEntry({
      category,
      title: title.trim(),
      summary: summary.trim(),
      provenance: provenance.trim() || 'Researcher entry',
      confidence: confNum !== null && Number.isFinite(confNum) ? confNum : null,
    });
    setTitle('');
    setSummary('');
    setConfidence('');
    setError(null);
    setShowForm(false);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold text-slate-900">Research Ledger</h1>
          <p className="text-sm text-slate-600 mt-1">
            Permanent, append-only scientific record separating established observations, external evidence, hypotheses, analogies, speculative ideas, failed experiments, and reproduced discoveries. Negative results are never erased.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => downloadTextFile('genesis-ledger.json', JSON.stringify(state.ledger, null, 2), 'application/json')}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 cursor-pointer whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            JSON
          </button>
          <button
            type="button"
            onClick={() => downloadTextFile('genesis-ledger.csv', ledgerToCsv(state.ledger), 'text/csv')}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 cursor-pointer whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            CSV
          </button>
          <button
            type="button"
            onClick={() => downloadTextFile('genesis-ledger.md', ledgerToMarkdown(state.ledger), 'text/markdown')}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 cursor-pointer whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            Markdown
          </button>
          <button
            type="button"
            onClick={() => setShowForm((v) => !v)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-teal-700 hover:bg-teal-800 cursor-pointer whitespace-nowrap"
          >
            <Plus className="w-3.5 h-3.5" />
            {showForm ? 'Close' : 'Append Entry'}
          </button>
        </div>
      </div>

      {showForm && (
        <form onSubmit={handleSubmit} className="bg-white border border-slate-200 p-6 space-y-4">
          <h2 className="text-sm font-semibold text-slate-900">
            Append Permanent Research Record
          </h2>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div>
              <label htmlFor="led-cat" className="block text-xs font-medium text-slate-700 mb-1">
                Epistemic Category
              </label>
              <select
                id="led-cat"
                value={category}
                onChange={(e) => setCategory(e.target.value as LedgerCategory)}
                className="w-full px-3 py-2 text-xs border border-slate-300 bg-white"
              >
                {ALL_CATEGORIES.map((c) => (
                  <option key={c} value={c}>
                    {LEDGER_CATEGORY_META[c].label}
                  </option>
                ))}
              </select>
            </div>
            <div>
              <label htmlFor="led-prov" className="block text-xs font-medium text-slate-700 mb-1">
                Provenance / Citation
              </label>
              <input
                id="led-prov"
                type="text"
                value={provenance}
                onChange={(e) => setProvenance(e.target.value)}
                className="w-full px-3 py-2 text-xs border border-slate-300 bg-white"
              />
            </div>
            <div>
              <label htmlFor="led-conf" className="block text-xs font-medium text-slate-700 mb-1">
                Confidence (0–1, optional)
              </label>
              <input
                id="led-conf"
                type="number"
                min={0}
                max={1}
                step={0.05}
                value={confidence}
                onChange={(e) => setConfidence(e.target.value)}
                placeholder="Leave blank if N/A"
                className="w-full px-3 py-2 text-xs font-mono border border-slate-300 bg-white"
              />
            </div>
          </div>
          <div>
            <label htmlFor="led-title" className="block text-xs font-medium text-slate-700 mb-1">
              Title
            </label>
            <input
              id="led-title"
              type="text"
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              className="w-full px-3 py-2 text-xs border border-slate-300 bg-white"
              placeholder="Concise title describing the observation, failure, or decision"
            />
          </div>
          <div>
            <label htmlFor="led-sum" className="block text-xs font-medium text-slate-700 mb-1">
              Summary
            </label>
            <textarea
              id="led-sum"
              rows={3}
              value={summary}
              onChange={(e) => setSummary(e.target.value)}
              className="w-full px-3 py-2 text-xs border border-slate-300 bg-white"
            />
          </div>
          {error && <p className="text-xs text-rose-700" role="alert">{error}</p>}
          <button
            type="submit"
            className="px-4 py-2 text-xs font-medium text-white bg-teal-700 hover:bg-teal-800 cursor-pointer"
          >
            Commit Immutable Entry
          </button>
        </form>
      )}

      {/* Filter & Search Bar */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <label htmlFor="led-filter" className="text-xs text-slate-600 whitespace-nowrap">
            Category:
          </label>
          <select
            id="led-filter"
            value={categoryFilter}
            onChange={(e) => setCategoryFilter(e.target.value as 'all' | LedgerCategory)}
            className="px-3 py-1.5 text-xs bg-white border border-slate-300 text-slate-900"
          >
            <option value="all">All categories ({state.ledger.length})</option>
            {ALL_CATEGORIES.map((c) => (
              <option key={c} value={c}>
                {LEDGER_CATEGORY_META[c].label} (
                {state.ledger.filter((e) => e.category === c).length})
              </option>
            ))}
          </select>
        </div>
        <label className="relative flex items-center w-full md:w-72">
          <span className="sr-only">Search ledger</span>
          <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 pointer-events-none" />
          <input
            type="search"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search ledger entries..."
            className="w-full pl-8 pr-3 py-1.5 text-xs bg-white border border-slate-300 text-slate-900"
          />
        </label>
      </div>

      {/* Entries List */}
      <section className="bg-white border border-slate-200 divide-y divide-slate-200">
        {filtered.length === 0 ? (
          <div className="p-10 text-center text-xs text-slate-500">
            No ledger entries match the current filter.
          </div>
        ) : (
          filtered.map((entry) => {
            const meta = LEDGER_CATEGORY_META[entry.category];
            return (
              <article key={entry.id} className="p-6 space-y-1.5">
                <div className="flex flex-wrap items-center gap-2 text-xs font-mono text-slate-500">
                  <span className="text-slate-900 font-semibold">{entry.id}</span>
                  <span aria-hidden="true">·</span>
                  <span className={`font-sans font-medium ${meta.tone}`}>{meta.label}</span>
                  <span aria-hidden="true">·</span>
                  <span className="tabular-nums">
                    {new Date(entry.timestamp).toLocaleString()}
                  </span>
                  {entry.confidence !== null && (
                    <>
                      <span aria-hidden="true">·</span>
                      <span className="tabular-nums">
                        Conf. {(entry.confidence * 100).toFixed(0)}%
                      </span>
                    </>
                  )}
                  <span aria-hidden="true">·</span>
                  <span>append-only</span>
                </div>
                <h2 className="text-sm font-semibold text-slate-900">{entry.title}</h2>
                <p className="text-xs text-slate-700 leading-relaxed">{entry.summary}</p>
                <p className="text-[11px] text-slate-500">Provenance: {entry.provenance}</p>
              </article>
            );
          })
        )}
      </section>
    </div>
  );
};
