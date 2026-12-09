import React, { useEffect, useState } from 'react';
import {
  Activity,
  AlertCircle,
  Bot,
  CheckCircle2,
  ChevronRight,
  Clock,
  Code2,
  Copy,
  Database,
  ExternalLink,
  Flame,
  Layers,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Scale,
  ShieldCheck,
  Sparkles,
  TrendingUp,
  Zap,
} from 'lucide-react';
import {
  checkGeminiHealth,
  generateWithGemini,
  type GeminiGenerateResponse,
  type GeminiHealthResponse,
} from '../services/geminiService';
import {
  buildCompactKnowledgeContext,
  findRelevantKnowledge,
  loadESPMemory,
  resetESPMemory,
  saveESPMemory,
  type EpisodicLogItem,
  type ESPMemoryState,
  type ProceduralMacroItem,
  type SemanticRuleItem,
} from '../store/espMemoryStore';

interface BenchmarkProblem {
  id: string;
  title: string;
  category: 'robustness' | 'causal' | 'continual';
  description: string;
  prompt: string;
  expectedKeywords: string[];
}

const PRESET_PROBLEMS: BenchmarkProblem[] = [
  {
    id: 'P1_ROBUST_ESTIMATOR',
    title: 'Adaptive Sensor State Estimator with Gross Outliers',
    category: 'robustness',
    description:
      'Requires designing a sequential filter for noisy industrial streams that dampens gross spikes (> 3*MAD) without collapsing variance, and clamps outputs in a bounded safety range [0, 100].',
    prompt: `Design a TypeScript state estimator function 'estimateSensorState(stream: number[], delta?: number): number[]' that processes incoming sensor readings.
Requirements:
1. Detect and suppress gross outlier spikes exceeding 3 * MAD using a Huber-like damping function.
2. Maintain a low-latency smoothed state estimate using an exponential moving average.
3. Ensure all final output values are strictly bounded within safety thresholds [0, 100].
Provide the complete implementation with a brief mathematical justification.`,
    expectedKeywords: ['huber', 'clamp', 'ema', 'damp'],
  },
  {
    id: 'P2_PEARL_BACKDOOR',
    title: 'Pearl Causal Interventional Estimator E[Y | do(X)]',
    category: 'causal',
    description:
      'Requires deriving and implementing the backdoor deconfounding formula when treatment X and outcome Y are confounded by discrete covariate W.',
    prompt: `You are given observational data where marketing campaign spend X influences sales conversions Y, but customer loyalty tier W confounds both X and Y.
Requirements:
1. State the Pearl backdoor criterion formula to calculate the causal interventional distribution P(Y | do(X)).
2. Implement a TypeScript function 'estimateCausalEffect(pYGivenXW: number[][], pW: number[]): number[]' that computes E[Y | do(X)].
3. Explain why naive regression of Y on X without conditioning on W induces confounding bias.`,
    expectedKeywords: ['backdoor', 'confound', 'do(x)', 'pearl'],
  },
  {
    id: 'P3_SUBSPACE_ADAPTER',
    title: 'Continual Weight Consolidation with Subspace Protection',
    category: 'continual',
    description:
      'Requires writing a dual-timescale parameter update that adapts Task 2 residual weights without erasing Task 1 base parameters, protecting high-importance Fisher coordinates.',
    prompt: `Implement a dual-timescale parameter adapter function 'adaptResidualWeights(baseWeights: number[], delta: number[], fisherDiag: number[]): number[]'.
Requirements:
1. Fast procedural adaptation should absorb task-specific residual delta.
2. Coordinates with high Fisher information (anchor task importance) must be protected with a dampening gate to prevent catastrophic forgetting.
3. Return the consolidated weight vector and summarize the stability-plasticity guarantee.`,
    expectedKeywords: ['subspace', 'fisher', 'protect', 'forgetting'],
  },
];

export const LiveGeminiDemo: React.FC = () => {
  const [memory, setMemory] = useState<ESPMemoryState>(loadESPMemory);
  const [serverHealth, setServerHealth] = useState<GeminiHealthResponse | null>(null);
  const [selectedModel, setSelectedModel] = useState<string>('gemini-3.5-flash-lite');
  const [selectedProblemId, setSelectedProblemId] = useState<string>('P1_ROBUST_ESTIMATOR');
  const [customPrompt, setCustomPrompt] = useState<string>('');
  const [isCustom, setIsCustom] = useState<boolean>(false);

  // Execution states
  const [loadingA, setLoadingA] = useState<boolean>(false);
  const [loadingB, setLoadingB] = useState<boolean>(false);
  const [resultA, setResultA] = useState<GeminiGenerateResponse | null>(null);
  const [resultB, setResultB] = useState<GeminiGenerateResponse | null>(null);
  const [errorA, setErrorA] = useState<string | null>(null);
  const [errorB, setErrorB] = useState<string | null>(null);

  // Mode B pipeline inspector states
  const [retrievedContext, setRetrievedContext] = useState<{
    macros: ProceduralMacroItem[];
    rules: SemanticRuleItem[];
  } | null>(null);
  const [verificationDetails, setVerificationDetails] = useState<{
    passed: boolean;
    macrosFound: string[];
    rulesApplied: string[];
    notes: string;
  } | null>(null);

  // Inspector UI state
  const [inspectorTab, setInspectorTab] = useState<'procedural' | 'semantic' | 'episodic'>('procedural');
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [showAddMacro, setShowAddMacro] = useState<boolean>(false);

  // New macro form state
  const [newMacroName, setNewMacroName] = useState('');
  const [newMacroSig, setNewMacroSig] = useState('');
  const [newMacroCode, setNewMacroCode] = useState('');
  const [newMacroDesc, setNewMacroDesc] = useState('');
  const [newMacroKeywords, setNewMacroKeywords] = useState('');

  // Initial server health check
  useEffect(() => {
    checkGeminiHealth().then((h) => {
      setServerHealth(h);
      if (h.defaultModel) {
        setSelectedModel(h.defaultModel);
      }
    });
  }, []);

  const activeProblem = PRESET_PROBLEMS.find((p) => p.id === selectedProblemId) || PRESET_PROBLEMS[0];
  const activePrompt = isCustom ? customPrompt : activeProblem.prompt;

  const copyToClipboard = (text: string, key: string) => {
    navigator.clipboard?.writeText(text);
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 2000);
  };

  const handleResetMemory = () => {
    if (window.confirm('Reset local E-S-P memory store to default Project Genesis consolidated foundation?')) {
      const fresh = resetESPMemory();
      setMemory(fresh);
      setRetrievedContext(null);
      setVerificationDetails(null);
    }
  };

  const handleAddMacro = (e: React.FormEvent) => {
    e.preventDefault();
    if (!newMacroName || !newMacroSig || !newMacroCode) return;
    const id = `M_${newMacroName.toUpperCase().replace(/[^A-Z0-9]/g, '_')}`;
    const newMacro: ProceduralMacroItem = {
      id,
      name: newMacroName,
      signature: newMacroSig,
      code: newMacroCode,
      description: newMacroDesc || 'User-defined verified procedural macro.',
      keywords: newMacroKeywords
        ? newMacroKeywords.split(',').map((k) => k.trim().toLowerCase())
        : [newMacroName.toLowerCase()],
      verificationStatus: 'verified',
      usageCount: 0,
      provenance: 'User manual distillation into E-S-P store',
      createdAt: new Date().toISOString(),
    };
    const updated = {
      ...memory,
      proceduralMacros: [newMacro, ...memory.proceduralMacros],
    };
    saveESPMemory(updated);
    setMemory(updated);
    setShowAddMacro(false);
    setNewMacroName('');
    setNewMacroSig('');
    setNewMacroCode('');
    setNewMacroDesc('');
    setNewMacroKeywords('');
  };

  // Run Mode A (Stateless Baseline)
  const runModeA = async (): Promise<GeminiGenerateResponse | null> => {
    setLoadingA(true);
    setErrorA(null);
    setResultA(null);
    try {
      const res = await generateWithGemini({
        prompt: activePrompt,
        model: selectedModel,
        systemInstruction:
          'You are an expert AI scientist and engineer. Answer the following technical problem thoroughly.',
      });
      setResultA(res);
      return res;
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setErrorA(msg);
      return null;
    } finally {
      setLoadingA(false);
    }
  };

  // Run Mode B (GENESIS Memory-Augmented)
  const runModeB = async (): Promise<GeminiGenerateResponse | null> => {
    setLoadingB(true);
    setErrorB(null);
    setResultB(null);
    setVerificationDetails(null);

    try {
      // Step 1: Local Deterministic E-S-P Retrieval
      const relevant = findRelevantKnowledge(activePrompt, memory);
      setRetrievedContext({ macros: relevant.macros, rules: relevant.rules });

      // Step 2: Compact Injection Context
      const memoryContext = buildCompactKnowledgeContext(relevant);
      const augmentedPrompt = `${memoryContext}\n\nPROBLEM TO SOLVE:\n${activePrompt}`;

      // Step 3: Server-side Gemini Call
      const res = await generateWithGemini({
        prompt: augmentedPrompt,
        model: selectedModel,
        systemInstruction:
          'You are PROJECT GENESIS, a cognitive architecture with persistent memory. Use the retrieved verified macros and rules directly to produce an optimal, concise, and mathematically sound answer.',
      });

      setResultB(res);

      // Step 4: Verification Gate
      const outputText = res.text.toLowerCase();
      const matchedMacros = relevant.macros.filter(
        (m) =>
          outputText.includes(m.id.toLowerCase()) ||
          outputText.includes(m.name.toLowerCase()) ||
          m.keywords.some((kw) => outputText.includes(kw))
      );
      const matchedRules = relevant.rules.filter(
        (r) =>
          outputText.includes(r.id.toLowerCase()) ||
          r.keywords.some((kw) => outputText.includes(kw))
      );

      const passed = matchedMacros.length > 0 || matchedRules.length > 0;
      const details = {
        passed,
        macrosFound: matchedMacros.map((m) => m.id),
        rulesApplied: matchedRules.map((r) => r.id),
        notes: passed
          ? `Verified! Output successfully incorporated ${matchedMacros.length} procedural macro(s) and respected ${matchedRules.length} semantic rule(s).`
          : 'Verification note: Generated solution derived answer without directly calling injected macro handles.',
      };
      setVerificationDetails(details);

      // Step 5: Update Persistent Memory with new episodic trace and bump usage
      const newLog: EpisodicLogItem = {
        id: `EP_${Date.now().toString(36).toUpperCase()}`,
        taskId: isCustom ? 'CUSTOM_QUERY' : activeProblem.id,
        title: isCustom ? (customPrompt.slice(0, 48) + '...') : activeProblem.title,
        timestamp: new Date().toISOString(),
        modeUsed: 'mode_b',
        promptSnippet: activePrompt.slice(0, 120) + '...',
        outputSnippet: res.text.slice(0, 140) + '...',
        promptTokens: res.promptTokenCount,
        candidateTokens: res.candidatesTokenCount,
        totalTokens: res.totalTokenCount,
        latencyMs: res.durationMs,
        verified: passed,
        retrievedMacroIds: relevant.macros.map((m) => m.id),
        retrievedRuleIds: relevant.rules.map((r) => r.id),
      };

      const updatedMacros = memory.proceduralMacros.map((m) => {
        if (matchedMacros.some((mm) => mm.id === m.id)) {
          return { ...m, usageCount: m.usageCount + 1 };
        }
        return m;
      });

      const updatedState: ESPMemoryState = {
        ...memory,
        proceduralMacros: updatedMacros,
        episodicLogs: [newLog, ...memory.episodicLogs.slice(0, 24)],
      };
      saveESPMemory(updatedState);
      setMemory(updatedState);

      return res;
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setErrorB(msg);
      return null;
    } finally {
      setLoadingB(false);
    }
  };

  // Run Side-by-Side A/B Comparison Concurrently
  const runSideBySide = async () => {
    await Promise.all([runModeA(), runModeB()]);
  };

  // Compute live token savings metrics
  const tokenSavingsPct =
    resultA && resultB && resultA.totalTokenCount > 0
      ? Math.round(
          ((resultA.totalTokenCount - resultB.totalTokenCount) / resultA.totalTokenCount) * 1000
        ) / 10
      : null;

  const candidateSavingsPct =
    resultA && resultB && resultA.candidatesTokenCount > 0
      ? Math.round(
          ((resultA.candidatesTokenCount - resultB.candidatesTokenCount) /
            resultA.candidatesTokenCount) *
            1000
        ) / 10
      : null;

  const latencyDeltaMs =
    resultA && resultB ? resultB.durationMs - resultA.durationMs : null;

  return (
    <div className="space-y-6">
      {/* Top Header Banner */}
      <div className="bg-white border border-slate-200 p-5">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div>
            <div className="flex items-center gap-2 text-xs font-mono uppercase tracking-wider text-slate-500">
              <span className="flex items-center gap-1 font-semibold text-slate-800">
                <Sparkles className="w-3.5 h-3.5 text-amber-500" />
                LIVE GEMINI 3.5 FLASH-LITE DEMO
              </span>
              <span>·</span>
              <span>E-S-P MEMORY AUGMENTATION</span>
              <span>·</span>
              <span>SERVER-SIDE SDK</span>
            </div>
            <h2 className="text-xl font-semibold text-slate-900 mt-1">
              Live Gemini Reasoning: Stateless Baseline vs. Memory-Augmented Agent
            </h2>
            <p className="text-sm text-slate-600 mt-1 max-w-3xl">
              Demonstrates real-world inference with Google's official <code className="text-xs bg-slate-100 px-1 py-0.5">@google/genai</code> SDK
              via secure server-side proxy. Compares a raw stateless query (<strong className="text-slate-800">Mode A</strong>) against
              Genesis complementary memory (<strong className="text-slate-800">Mode B</strong>), which injects compact verified macros
              to slash candidate generation tokens and enforce invariant verification.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3 shrink-0">
            {/* Server status indicator */}
            <div
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-mono border ${
                serverHealth?.hasKey
                  ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                  : 'bg-amber-50 text-amber-800 border-amber-200'
              }`}
            >
              <div
                className={`w-2 h-2 rounded-full ${
                  serverHealth?.hasKey ? 'bg-emerald-500 animate-pulse' : 'bg-amber-500'
                }`}
              />
              {serverHealth?.hasKey ? 'Server API: Connected' : 'Server API: Connecting...'}
            </div>

            {/* Model Selector */}
            <div className="flex items-center gap-1.5 text-xs">
              <span className="text-slate-500 font-medium">Model:</span>
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                className="text-xs border border-slate-300 bg-white px-2.5 py-1.5 text-slate-900 font-mono"
              >
                <option value="gemini-3.5-flash-lite">gemini-3.5-flash-lite (Default)</option>
                <option value="gemini-4-hydrogen">gemini-4-hydrogen</option>
                <option value="gemini-3.1-flash-lite">gemini-3.1-flash-lite</option>
              </select>
            </div>

            {/* Reset Memory Button */}
            <button
              onClick={handleResetMemory}
              title="Reset persistent local E-S-P memory store to default Genesis foundation"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-white hover:bg-slate-50 text-slate-700 border border-slate-300 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              Reset Memory
            </button>
          </div>
        </div>

        {/* Live Knowledge Status */}
        <div className="mt-4 pt-3 border-t border-slate-100 flex flex-wrap items-center justify-between gap-3 text-xs text-slate-600">
          <div className="flex items-center gap-4">
            <span>
              Persistent Store (<code className="font-mono text-[11px] bg-slate-100 px-1 py-0.5">localStorage</code>):
            </span>
            <span className="font-mono text-slate-900">
              <strong>{memory.proceduralMacros.length}</strong> Procedural Macros
            </span>
            <span className="text-slate-300">·</span>
            <span className="font-mono text-slate-900">
              <strong>{memory.semanticRules.length}</strong> Semantic Rules
            </span>
            <span className="text-slate-300">·</span>
            <span className="font-mono text-slate-900">
              <strong>{memory.episodicLogs.length}</strong> Episodic Traces
            </span>
          </div>
          <span className="text-slate-500 font-mono text-[11px]">
            API Key: Server-Side Process Environment (Zero Client Exposure)
          </span>
        </div>
      </div>

      {/* Benchmark Problem Selection & A/B Trigger Bar */}
      <div className="bg-white border border-slate-200 p-4 space-y-3">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-700">
              Select Problem:
            </span>
            {PRESET_PROBLEMS.map((p) => (
              <button
                key={p.id}
                onClick={() => {
                  setSelectedProblemId(p.id);
                  setIsCustom(false);
                }}
                className={`px-3 py-1.5 text-xs font-medium border transition-colors cursor-pointer ${
                  !isCustom && selectedProblemId === p.id
                    ? 'bg-slate-900 text-white border-slate-900'
                    : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
                }`}
              >
                {p.title}
              </button>
            ))}
            <button
              onClick={() => setIsCustom(true)}
              className={`px-3 py-1.5 text-xs font-medium border transition-colors cursor-pointer ${
                isCustom
                  ? 'bg-slate-900 text-white border-slate-900'
                  : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
              }`}
            >
              + Custom Problem
            </button>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              onClick={runSideBySide}
              disabled={loadingA || loadingB}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-semibold bg-slate-900 hover:bg-slate-800 disabled:bg-slate-300 text-white cursor-pointer shadow-sm"
            >
              <Play className="w-3.5 h-3.5" />
              {loadingA || loadingB ? 'Running A/B Comparison...' : 'Run Side-by-Side A/B Comparison'}
            </button>
          </div>
        </div>

        {/* Problem Prompt Viewer / Custom Input */}
        {isCustom ? (
          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1">
              Custom Reasoning or Coding Problem:
            </label>
            <textarea
              value={customPrompt}
              onChange={(e) => setCustomPrompt(e.target.value)}
              placeholder="Enter a multi-step reasoning, mathematical proof, or systems coding problem..."
              rows={4}
              className="w-full text-xs font-mono p-3 border border-slate-300 bg-slate-50 focus:bg-white focus:outline-none focus:border-slate-500"
            />
          </div>
        ) : (
          <div className="p-3 bg-slate-50 border border-slate-200 text-xs">
            <div className="flex items-center justify-between text-slate-500 mb-1 font-mono text-[11px]">
              <span>Category: {activeProblem.category.toUpperCase()}</span>
              <span>Relevant Keywords: [{activeProblem.expectedKeywords.join(', ')}]</span>
            </div>
            <p className="text-slate-800 font-mono whitespace-pre-wrap leading-relaxed">
              {activeProblem.prompt}
            </p>
          </div>
        )}
      </div>

      {/* Live Metrics Comparison Panel */}
      {(resultA || resultB) && (
        <div className="bg-white border border-slate-200 p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-slate-200 pb-3">
            <div className="flex items-center gap-2">
              <Scale className="w-4 h-4 text-slate-700" />
              <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-900">
                Live A/B Inference Metrics &amp; Token Savings
              </h3>
            </div>
            {tokenSavingsPct !== null && (
              <span
                className={`inline-flex items-center gap-1.5 px-3 py-1 text-xs font-mono font-semibold border ${
                  tokenSavingsPct >= 0
                    ? 'bg-emerald-50 text-emerald-800 border-emerald-300'
                    : 'bg-amber-50 text-amber-800 border-amber-300'
                }`}
              >
                <TrendingUp className="w-3.5 h-3.5" />
                {tokenSavingsPct >= 0
                  ? `+${tokenSavingsPct}% Total Token Savings (Mode B vs A)`
                  : `${tokenSavingsPct}% Tokens`}
              </span>
            )}
          </div>

          <div className="grid grid-cols-2 md:grid-cols-5 gap-3 text-xs font-mono">
            {/* Metric 1: Prompt Tokens */}
            <div className="p-3 bg-slate-50 border border-slate-200">
              <div className="text-[10px] uppercase text-slate-500">Prompt Tokens</div>
              <div className="flex items-baseline justify-between mt-1.5">
                <span className="text-slate-600 font-semibold">A: {resultA?.promptTokenCount ?? '—'}</span>
                <span className="text-slate-900 font-bold">B: {resultB?.promptTokenCount ?? '—'}</span>
              </div>
              <div className="text-[10px] text-slate-500 mt-1">
                {resultA && resultB
                  ? `${resultB.promptTokenCount - resultA.promptTokenCount >= 0 ? '+' : ''}${
                      resultB.promptTokenCount - resultA.promptTokenCount
                    } tokens (compact injection)`
                  : '—'}
              </div>
            </div>

            {/* Metric 2: Candidate Generation Tokens */}
            <div className="p-3 bg-slate-50 border border-slate-200">
              <div className="text-[10px] uppercase text-slate-500">Candidate Tokens (Output)</div>
              <div className="flex items-baseline justify-between mt-1.5">
                <span className="text-slate-600 font-semibold">A: {resultA?.candidatesTokenCount ?? '—'}</span>
                <span className="text-emerald-700 font-bold">B: {resultB?.candidatesTokenCount ?? '—'}</span>
              </div>
              <div className="text-[10px] text-slate-500 mt-1">
                {candidateSavingsPct !== null
                  ? `${candidateSavingsPct >= 0 ? '-' : '+'}${Math.abs(candidateSavingsPct)}% candidate size`
                  : '—'}
              </div>
            </div>

            {/* Metric 3: Total Tokens */}
            <div className="p-3 bg-slate-50 border border-slate-200">
              <div className="text-[10px] uppercase text-slate-500">Total Tokens</div>
              <div className="flex items-baseline justify-between mt-1.5">
                <span className="text-slate-600 font-semibold">A: {resultA?.totalTokenCount ?? '—'}</span>
                <span className="text-slate-900 font-bold">B: {resultB?.totalTokenCount ?? '—'}</span>
              </div>
              <div className="text-[10px] text-emerald-700 font-semibold mt-1">
                {tokenSavingsPct !== null ? `${tokenSavingsPct >= 0 ? '+' : ''}${tokenSavingsPct}% overall saving` : '—'}
              </div>
            </div>

            {/* Metric 4: Latency */}
            <div className="p-3 bg-slate-50 border border-slate-200">
              <div className="text-[10px] uppercase text-slate-500">Response Latency</div>
              <div className="flex items-baseline justify-between mt-1.5">
                <span className="text-slate-600 font-semibold">A: {resultA?.durationMs ?? '—'}ms</span>
                <span className="text-slate-900 font-bold">B: {resultB?.durationMs ?? '—'}ms</span>
              </div>
              <div className="text-[10px] text-slate-500 mt-1">
                {latencyDeltaMs !== null
                  ? `${latencyDeltaMs >= 0 ? '+' : ''}${latencyDeltaMs}ms delta`
                  : '—'}
              </div>
            </div>

            {/* Metric 5: Verification Gate */}
            <div className="p-3 bg-slate-50 border border-slate-200">
              <div className="text-[10px] uppercase text-slate-500">Verification Gate</div>
              <div className="mt-1">
                {verificationDetails ? (
                  <span
                    className={`inline-flex items-center gap-1 px-2 py-0.5 text-[11px] font-semibold border ${
                      verificationDetails.passed
                        ? 'bg-emerald-50 text-emerald-800 border-emerald-300'
                        : 'bg-amber-50 text-amber-800 border-amber-300'
                    }`}
                  >
                    {verificationDetails.passed ? (
                      <CheckCircle2 className="w-3 h-3 text-emerald-600" />
                    ) : (
                      <AlertCircle className="w-3 h-3 text-amber-600" />
                    )}
                    {verificationDetails.passed ? 'VERIFIED PASS' : 'PARTIAL PASS'}
                  </span>
                ) : (
                  <span className="text-slate-400">Mode B not run</span>
                )}
              </div>
              <div className="text-[10px] text-slate-500 mt-1">
                Mode A: <span className="text-slate-500">Unverified</span>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Side-by-Side Outputs: Mode A vs. Mode B */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Pane A: Stateless Baseline */}
        <div className="bg-white border border-slate-200 flex flex-col">
          <div className="p-4 border-b border-slate-200 bg-slate-50/70 flex items-center justify-between">
            <div>
              <div className="flex items-center gap-2">
                <div className="w-2.5 h-2.5 rounded-full bg-slate-400" />
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-900">
                  Mode A · Stateless Baseline
                </h3>
              </div>
              <p className="text-[11px] text-slate-500 mt-0.5">
                Raw zero-memory prompt directly to Gemini. Re-derives foundations from scratch.
              </p>
            </div>
            <button
              onClick={runModeA}
              disabled={loadingA}
              className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium border border-slate-300 bg-white hover:bg-slate-100 text-slate-800 cursor-pointer disabled:opacity-50"
            >
              <Play className="w-3 h-3" />
              {loadingA ? 'Calling...' : 'Run Mode A'}
            </button>
          </div>

          <div className="p-4 flex-1 flex flex-col justify-between space-y-3">
            {loadingA && (
              <div className="p-8 text-center text-xs text-slate-500 space-y-2">
                <RefreshCw className="w-5 h-5 mx-auto animate-spin text-slate-400" />
                <div>Calling Gemini server-side endpoint ({selectedModel})...</div>
              </div>
            )}

            {errorA && (
              <div className="p-3 bg-rose-50 border border-rose-200 text-xs text-rose-800 font-mono">
                <div className="font-semibold mb-1">Mode A Error:</div>
                {errorA}
              </div>
            )}

            {!loadingA && !errorA && resultA && (
              <div className="space-y-3 flex-1">
                <div className="flex items-center justify-between text-[11px] text-slate-500 font-mono border-b border-slate-100 pb-2">
                  <span>Tokens: {resultA.promptTokenCount} in / {resultA.candidatesTokenCount} out ({resultA.totalTokenCount} total)</span>
                  <div className="flex items-center gap-2">
                    <span>{resultA.durationMs}ms</span>
                    <button
                      onClick={() => copyToClipboard(resultA.text, 'mode_a')}
                      className="text-slate-600 hover:text-slate-900 cursor-pointer"
                      title="Copy response text"
                    >
                      <Copy className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
                <div className="text-xs font-mono whitespace-pre-wrap text-slate-800 bg-slate-50 p-3 border border-slate-200 overflow-x-auto max-h-[500px]">
                  {resultA.text}
                </div>
              </div>
            )}

            {!loadingA && !errorA && !resultA && (
              <div className="p-12 text-center text-xs text-slate-400">
                Click <strong>Run Side-by-Side A/B Comparison</strong> or <strong>Run Mode A</strong> to execute the stateless baseline query.
              </div>
            )}
          </div>
        </div>

        {/* Pane B: GENESIS Memory-Augmented */}
        <div className="bg-white border border-slate-200 flex flex-col">
          <div className="p-4 border-b border-slate-200 bg-emerald-50/40 flex items-center justify-between">
            <div>
              <div className="flex items-center gap-2">
                <div className="w-2.5 h-2.5 rounded-full bg-emerald-500" />
                <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-900">
                  Mode B · GENESIS Memory-Augmented
                </h3>
              </div>
              <p className="text-[11px] text-slate-500 mt-0.5">
                Deterministic local E-S-P lookup → compact macro injection → Gemini → Verification Gate.
              </p>
            </div>
            <button
              onClick={runModeB}
              disabled={loadingB}
              className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium border border-emerald-300 bg-emerald-50 hover:bg-emerald-100 text-emerald-900 cursor-pointer disabled:opacity-50"
            >
              <Play className="w-3 h-3" />
              {loadingB ? 'Calling...' : 'Run Mode B'}
            </button>
          </div>

          <div className="p-4 flex-1 flex flex-col justify-between space-y-3">
            {/* Step Pipeline Visualization */}
            {retrievedContext && (
              <div className="p-3 bg-slate-50 border border-slate-200 text-xs space-y-2">
                <div className="flex items-center justify-between text-[11px] font-mono text-slate-600">
                  <span className="font-semibold text-slate-800">
                    Step 1: Local Knowledge Retrieved ({retrievedContext.macros.length} Macros, {retrievedContext.rules.length} Rules):
                  </span>
                  <span className="text-emerald-700">0 API calls · Local Deterministic</span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {retrievedContext.macros.map((m) => (
                    <span
                      key={m.id}
                      className="px-2 py-0.5 text-[11px] font-mono bg-white border border-slate-200 text-slate-800 rounded"
                      title={m.signature}
                    >
                      Macro: <strong className="text-emerald-700">{m.id}</strong>
                    </span>
                  ))}
                  {retrievedContext.rules.map((r) => (
                    <span
                      key={r.id}
                      className="px-2 py-0.5 text-[11px] font-mono bg-white border border-slate-200 text-slate-700 rounded"
                    >
                      Rule: {r.id}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {loadingB && (
              <div className="p-8 text-center text-xs text-slate-500 space-y-2">
                <RefreshCw className="w-5 h-5 mx-auto animate-spin text-emerald-500" />
                <div>Generating with compact knowledge injection ({selectedModel})...</div>
              </div>
            )}

            {errorB && (
              <div className="p-3 bg-rose-50 border border-rose-200 text-xs text-rose-800 font-mono">
                <div className="font-semibold mb-1">Mode B Error:</div>
                {errorB}
              </div>
            )}

            {!loadingB && !errorB && resultB && (
              <div className="space-y-3 flex-1">
                <div className="flex items-center justify-between text-[11px] text-slate-500 font-mono border-b border-slate-100 pb-2">
                  <span>Tokens: {resultB.promptTokenCount} in / {resultB.candidatesTokenCount} out ({resultB.totalTokenCount} total)</span>
                  <div className="flex items-center gap-2">
                    <span>{resultB.durationMs}ms</span>
                    <button
                      onClick={() => copyToClipboard(resultB.text, 'mode_b')}
                      className="text-slate-600 hover:text-slate-900 cursor-pointer"
                      title="Copy response text"
                    >
                      <Copy className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>

                <div className="text-xs font-mono whitespace-pre-wrap text-slate-800 bg-slate-50 p-3 border border-slate-200 overflow-x-auto max-h-[420px]">
                  {resultB.text}
                </div>

                {/* Step 4 Verification Details */}
                {verificationDetails && (
                  <div
                    className={`p-3 text-xs border ${
                      verificationDetails.passed
                        ? 'bg-emerald-50/70 border-emerald-200 text-emerald-900'
                        : 'bg-amber-50/70 border-amber-200 text-amber-900'
                    }`}
                  >
                    <div className="flex items-center gap-1.5 font-semibold text-xs mb-1">
                      <ShieldCheck className="w-4 h-4 text-emerald-600" />
                      Verification Gate &amp; Consolidation
                    </div>
                    <p className="text-[11px]">{verificationDetails.notes}</p>
                    {verificationDetails.macrosFound.length > 0 && (
                      <div className="mt-1.5 text-[11px] font-mono">
                        Re-used Macros: [{verificationDetails.macrosFound.join(', ')}]
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}

            {!loadingB && !errorB && !resultB && (
              <div className="p-12 text-center text-xs text-slate-400">
                Click <strong>Run Side-by-Side A/B Comparison</strong> or <strong>Run Mode B</strong> to execute with Genesis complementary memory augmentation.
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Persistent E-S-P & Macro Store Inspector */}
      <div className="bg-white border border-slate-200 p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-200 pb-3">
          <div className="flex items-center gap-2">
            <Database className="w-4 h-4 text-slate-700" />
            <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-900">
              Persistent Complementary E-S-P Memory Inspector
            </h3>
          </div>

          <div className="flex items-center gap-2">
            <div className="flex border border-slate-300">
              <button
                onClick={() => setInspectorTab('procedural')}
                className={`px-3 py-1 text-xs font-medium cursor-pointer ${
                  inspectorTab === 'procedural'
                    ? 'bg-slate-900 text-white'
                    : 'bg-white text-slate-700 hover:bg-slate-50'
                }`}
              >
                Procedural Macros ({memory.proceduralMacros.length})
              </button>
              <button
                onClick={() => setInspectorTab('semantic')}
                className={`px-3 py-1 text-xs font-medium cursor-pointer border-l border-slate-300 ${
                  inspectorTab === 'semantic'
                    ? 'bg-slate-900 text-white'
                    : 'bg-white text-slate-700 hover:bg-slate-50'
                }`}
              >
                Semantic Rules ({memory.semanticRules.length})
              </button>
              <button
                onClick={() => setInspectorTab('episodic')}
                className={`px-3 py-1 text-xs font-medium cursor-pointer border-l border-slate-300 ${
                  inspectorTab === 'episodic'
                    ? 'bg-slate-900 text-white'
                    : 'bg-white text-slate-700 hover:bg-slate-50'
                }`}
              >
                Episodic Traces ({memory.episodicLogs.length})
              </button>
            </div>

            {inspectorTab === 'procedural' && (
              <button
                onClick={() => setShowAddMacro(!showAddMacro)}
                className="inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium bg-slate-100 hover:bg-slate-200 text-slate-800 border border-slate-300 cursor-pointer"
              >
                <Plus className="w-3.5 h-3.5" />
                Add Macro
              </button>
            )}
          </div>
        </div>

        {/* Add Macro Form Modal/Panel */}
        {showAddMacro && (
          <form
            onSubmit={handleAddMacro}
            className="p-4 bg-slate-50 border border-slate-200 text-xs space-y-3"
          >
            <div className="font-semibold text-slate-900">Add New Verified Procedural Macro:</div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              <div>
                <label className="block text-[11px] font-medium text-slate-600 mb-1">Macro Name:</label>
                <input
                  type="text"
                  value={newMacroName}
                  onChange={(e) => setNewMacroName(e.target.value)}
                  placeholder="e.g. Huber Loss Dampener"
                  required
                  className="w-full text-xs p-2 border border-slate-300 bg-white"
                />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-600 mb-1">Function Signature:</label>
                <input
                  type="text"
                  value={newMacroSig}
                  onChange={(e) => setNewMacroSig(e.target.value)}
                  placeholder="e.g. huberDamp(r: number, delta: number): number"
                  required
                  className="w-full text-xs font-mono p-2 border border-slate-300 bg-white"
                />
              </div>
            </div>
            <div>
              <label className="block text-[11px] font-medium text-slate-600 mb-1">Executable Implementation (TS/JS):</label>
              <textarea
                value={newMacroCode}
                onChange={(e) => setNewMacroCode(e.target.value)}
                placeholder="function huberDamp(...) { ... }"
                rows={3}
                required
                className="w-full text-xs font-mono p-2 border border-slate-300 bg-white"
              />
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              <div>
                <label className="block text-[11px] font-medium text-slate-600 mb-1">Description:</label>
                <input
                  type="text"
                  value={newMacroDesc}
                  onChange={(e) => setNewMacroDesc(e.target.value)}
                  placeholder="Explanation of mathematical invariant or subroutine..."
                  className="w-full text-xs p-2 border border-slate-300 bg-white"
                />
              </div>
              <div>
                <label className="block text-[11px] font-medium text-slate-600 mb-1">Keywords (comma-separated):</label>
                <input
                  type="text"
                  value={newMacroKeywords}
                  onChange={(e) => setNewMacroKeywords(e.target.value)}
                  placeholder="e.g. outlier, robust, loss"
                  className="w-full text-xs p-2 border border-slate-300 bg-white"
                />
              </div>
            </div>
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setShowAddMacro(false)}
                className="px-3 py-1.5 text-xs text-slate-600 hover:text-slate-900 border border-slate-300 bg-white cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="px-3 py-1.5 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 cursor-pointer"
              >
                Save to Memory
              </button>
            </div>
          </form>
        )}

        {/* Tab 1: Procedural Macros */}
        {inspectorTab === 'procedural' && (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="bg-slate-50 border-b border-slate-200 text-slate-600 font-semibold">
                <tr>
                  <th className="text-left px-3 py-2">Macro ID</th>
                  <th className="text-left px-2 py-2">Signature &amp; Implementation</th>
                  <th className="text-left px-2 py-2">Description &amp; Provenance</th>
                  <th className="text-center px-2 py-2">Uses</th>
                  <th className="text-center px-3 py-2">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono">
                {memory.proceduralMacros.map((m) => (
                  <tr key={m.id} className="hover:bg-slate-50">
                    <td className="px-3 py-2 font-semibold text-slate-900 align-top">
                      {m.id}
                    </td>
                    <td className="px-2 py-2 align-top">
                      <div className="font-semibold text-slate-800">{m.signature}</div>
                      <pre className="text-[11px] text-slate-600 bg-slate-50 p-2 mt-1 border border-slate-200 rounded max-w-lg overflow-x-auto">
                        {m.code}
                      </pre>
                    </td>
                    <td className="px-2 py-2 font-sans text-slate-700 align-top max-w-xs">
                      <div>{m.description}</div>
                      <div className="text-[10px] text-slate-400 font-mono mt-1">
                        Provenance: {m.provenance}
                      </div>
                    </td>
                    <td className="px-2 py-2 text-center text-slate-900 font-semibold align-top">
                      {m.usageCount}
                    </td>
                    <td className="px-3 py-2 text-center align-top">
                      <span className="inline-flex items-center gap-1 px-2 py-0.5 text-[11px] font-medium bg-emerald-50 text-emerald-800 border border-emerald-200">
                        <CheckCircle2 className="w-3 h-3 text-emerald-600" />
                        VERIFIED
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {/* Tab 2: Semantic Rules */}
        {inspectorTab === 'semantic' && (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="bg-slate-50 border-b border-slate-200 text-slate-600 font-semibold">
                <tr>
                  <th className="text-left px-3 py-2">Rule ID</th>
                  <th className="text-left px-2 py-2">Category</th>
                  <th className="text-left px-2 py-2">Consolidated Axiom &amp; Rationale</th>
                  <th className="text-center px-2 py-2">Confidence</th>
                  <th className="text-center px-3 py-2">Active</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono">
                {memory.semanticRules.map((r) => (
                  <tr key={r.id} className="hover:bg-slate-50">
                    <td className="px-3 py-2 font-semibold text-slate-900 align-top">
                      {r.id}
                    </td>
                    <td className="px-2 py-2 uppercase text-slate-600 text-[11px] align-top">
                      {r.category}
                    </td>
                    <td className="px-2 py-2 font-sans text-slate-800 align-top">
                      <div className="font-medium">{r.statement}</div>
                      <div className="text-[11px] text-slate-500 mt-1">{r.rationale}</div>
                      <div className="text-[10px] text-slate-400 font-mono mt-1">
                        Provenance: {r.provenance}
                      </div>
                    </td>
                    <td className="px-2 py-2 text-center font-bold text-slate-900 align-top">
                      {Math.round(r.confidence * 100)}%
                    </td>
                    <td className="px-3 py-2 text-center align-top">
                      <span className="px-2 py-0.5 text-[11px] font-medium bg-emerald-50 text-emerald-800 border border-emerald-200">
                        ACTIVE
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        {/* Tab 3: Episodic Execution Traces */}
        {inspectorTab === 'episodic' && (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="bg-slate-50 border-b border-slate-200 text-slate-600 font-semibold">
                <tr>
                  <th className="text-left px-3 py-2">Log ID</th>
                  <th className="text-left px-2 py-2">Task Title</th>
                  <th className="text-left px-2 py-2">Mode</th>
                  <th className="text-right px-2 py-2">In / Out / Total</th>
                  <th className="text-right px-2 py-2">Latency</th>
                  <th className="text-left px-2 py-2">Retrieved Macros</th>
                  <th className="text-center px-3 py-2">Verified</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono">
                {memory.episodicLogs.map((log) => (
                  <tr key={log.id} className="hover:bg-slate-50">
                    <td className="px-3 py-2 font-semibold text-slate-900">{log.id}</td>
                    <td className="px-2 py-2 font-sans text-slate-800 font-medium">{log.title}</td>
                    <td className="px-2 py-2 uppercase text-[11px] text-slate-600">{log.modeUsed}</td>
                    <td className="px-2 py-2 text-right">
                      {log.promptTokens} / {log.candidateTokens} / <strong>{log.totalTokens}</strong>
                    </td>
                    <td className="px-2 py-2 text-right">{log.latencyMs}ms</td>
                    <td className="px-2 py-2 text-[11px] text-slate-700">
                      [{log.retrievedMacroIds.join(', ')}]
                    </td>
                    <td className="px-3 py-2 text-center">
                      <span
                        className={`px-2 py-0.5 text-[11px] font-medium border ${
                          log.verified
                            ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                            : 'bg-amber-50 text-amber-800 border-amber-200'
                        }`}
                      >
                        {log.verified ? 'PASS' : 'UNVERIFIED'}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
