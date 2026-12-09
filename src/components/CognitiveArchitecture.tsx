import React, { useState } from 'react';
import { ARCHITECTURE_EDGES, GUCA_SUBSYSTEMS } from '../data/referenceData';
import type { GenesisState, ModuleId, SubsystemId } from '../types/genesis';

interface CognitiveArchitectureProps {
  state: GenesisState;
  onNavigate: (module: ModuleId) => void;
}

const CONSOLIDATION_STAGES = [
  'Experience',
  'Candidate Knowledge',
  'Verification',
  'Skill Formation',
  'Consolidation Evaluation',
  'Long-Term Retention',
];

export const CognitiveArchitecture: React.FC<CognitiveArchitectureProps> = ({
  state,
  onNavigate,
}) => {
  const [selectedId, setSelectedId] = useState<SubsystemId>('causal_world_model');
  const [edgeFilter, setEdgeFilter] = useState<'all' | 'primary' | 'feedback' | 'governance'>('all');

  const selected = GUCA_SUBSYSTEMS.find((s) => s.id === selectedId) ?? GUCA_SUBSYSTEMS[0];
  const visibleEdges =
    edgeFilter === 'all'
      ? ARCHITECTURE_EDGES
      : ARCHITECTURE_EDGES.filter((e) => e.kind === edgeFilter);

  const liveMetricFor = (id: SubsystemId): string => {
    switch (id) {
      case 'working_memory':
        return `${state.workingMemory.length} / ${state.safetyPolicy.maxWorkingMemorySlots} active slots`;
      case 'episodic_memory':
        return `${state.episodicMemory.length} append-only records`;
      case 'semantic_memory':
        return `${state.semanticMemory.filter((s) => s.status === 'verified').length} verified · ${
          state.semanticMemory.filter((s) => s.status === 'proposed').length
        } proposed`;
      case 'procedural_memory':
        return `${state.proceduralMemory.length} reusable skills`;
      case 'causal_world_model':
        return `${state.worldModelEvaluations.length} model evaluations`;
      case 'safety_controls':
        return `${state.pendingApprovals.filter((p) => p.status === 'pending').length} pending approval · ${
          state.auditLog.length
        } audit events`;
      case 'planning_simulation':
        return `${state.cycleCount} completed/gated cycles`;
      case 'active_exploration':
        return `β=${state.objectiveWeights.beta}, γ=${state.objectiveWeights.gamma}, λ=${state.objectiveWeights.lambda}`;
      default:
        return 'Active in GUCA-2.0 loop';
    }
  };

  const targetModuleFor = (id: SubsystemId): ModuleId => {
    if (id === 'working_memory' || id === 'episodic_memory' || id === 'semantic_memory' || id === 'procedural_memory' || id === 'replay_consolidation') {
      return 'memory';
    }
    if (id === 'causal_world_model') return 'world-model';
    if (id === 'active_exploration') return 'exploration';
    if (id === 'safety_controls' || id === 'verification_system') return 'safety';
    return 'agent';
  };

  const layerFill = (layer: string, isSelected: boolean) => {
    if (isSelected) return '#0F766E';
    switch (layer) {
      case 'governance':
        return '#F1F5F9';
      case 'executive':
        return '#F0FDFA';
      default:
        return '#FFFFFF';
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold text-slate-900">
            Cognitive Architecture (GUCA-2.0)
          </h1>
          <p className="text-sm text-slate-600 mt-1">
            Interactive schematic of the 12 provisional subsystems integrating complementary memory, hybrid causal modeling, Bayesian experimental design, and independent safety controls.
          </p>
        </div>
        <div className="flex items-center gap-1 p-1 bg-slate-100 border border-slate-200 self-start">
          {(['all', 'primary', 'feedback', 'governance'] as const).map((kind) => (
            <button
              key={kind}
              type="button"
              onClick={() => setEdgeFilter(kind)}
              className={`px-3 py-1 text-xs font-medium capitalize transition-colors cursor-pointer whitespace-nowrap ${
                edgeFilter === kind
                  ? 'bg-white text-slate-900 border border-slate-200'
                  : 'text-slate-600 hover:text-slate-900 border border-transparent'
              }`}
            >
              {kind}
            </button>
          ))}
        </div>
      </div>

      {/* Main Split: Interactive SVG Schematic + Subsystem Inspector */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6 items-start">
        <div className="xl:col-span-2 bg-white border border-slate-200 p-4 overflow-x-auto">
          <div className="flex flex-wrap items-center justify-between gap-2 pb-3 mb-3 border-b border-slate-100 text-xs text-slate-500">
            <span>Select any subsystem node to inspect contracts and dependencies.</span>
            <div className="flex items-center gap-4 font-mono">
              <span>― Primary flow</span>
              <span>╌ Feedback loop</span>
              <span className="text-teal-800">― Governance gate</span>
            </div>
          </div>

          <svg
            viewBox="0 0 940 445"
            className="w-full min-w-[700px] h-auto block"
            role="img"
            aria-label="Interactive GUCA-2.0 12-subsystem cognitive architecture diagram"
          >
            <defs>
              <marker id="arrow-primary" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#475569" />
              </marker>
              <marker id="arrow-feedback" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#94A3B8" />
              </marker>
              <marker id="arrow-gov" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                <path d="M 0 1.5 L 10 5 L 0 8.5 z" fill="#0F766E" />
              </marker>
            </defs>

            {/* Subtle structural layer guides */}
            <rect x="35" y="218" width="560" height="205" fill="#F8FAFC" stroke="#E2E8F0" strokeDasharray="4 4" />
            <text x="46" y="234" className="fill-slate-400 text-[10px] font-mono">
              Complementary Memory &amp; Replay Layer
            </text>
            <rect x="752" y="130" width="156" height="145" fill="#F0FDFA" stroke="#CCFBF1" />
            <text x="762" y="147" className="fill-teal-800 text-[10px] font-mono">
              Independent Gate
            </text>

            {/* Directed edges */}
            {visibleEdges.map((edge) => {
              const fromNode = GUCA_SUBSYSTEMS.find((s) => s.id === edge.from);
              const toNode = GUCA_SUBSYSTEMS.find((s) => s.id === edge.to);
              if (!fromNode || !toNode) return null;
              const isConnected = edge.from === selectedId || edge.to === selectedId;
              const stroke =
                edge.kind === 'governance'
                  ? '#0F766E'
                  : edge.kind === 'feedback'
                  ? '#94A3B8'
                  : '#475569';
              const marker =
                edge.kind === 'governance'
                  ? 'url(#arrow-gov)'
                  : edge.kind === 'feedback'
                  ? 'url(#arrow-feedback)'
                  : 'url(#arrow-primary)';

              // Shorten line end slightly so arrow stops cleanly near box edge
              const dx = toNode.x - fromNode.x;
              const dy = toNode.y - fromNode.y;
              const dist = Math.hypot(dx, dy) || 1;
              const endOffset = 46;
              const x2 = toNode.x - (dx / dist) * endOffset;
              const y2 = toNode.y - (dy / dist) * Math.min(26, endOffset);

              return (
                <line
                  key={`${edge.from}-${edge.to}`}
                  x1={fromNode.x}
                  y1={fromNode.y}
                  x2={x2}
                  y2={y2}
                  stroke={stroke}
                  strokeWidth={isConnected ? 2.1 : 1.1}
                  strokeOpacity={isConnected ? 1 : 0.48}
                  strokeDasharray={edge.kind === 'feedback' ? '4 3' : undefined}
                  markerEnd={marker}
                />
              );
            })}

            {/* 12 Subsystem Nodes */}
            {GUCA_SUBSYSTEMS.map((node) => {
              const isSelected = node.id === selectedId;
              const boxW = 132;
              const boxH = 48;
              return (
                <g
                  key={node.id}
                  transform={`translate(${node.x - boxW / 2}, ${node.y - boxH / 2})`}
                  onClick={() => setSelectedId(node.id)}
                  className="cursor-pointer"
                >
                  <rect
                    width={boxW}
                    height={boxH}
                    rx={2}
                    fill={layerFill(node.layer, isSelected)}
                    stroke={isSelected ? '#0F766E' : '#94A3B8'}
                    strokeWidth={isSelected ? 2 : 1}
                  />
                  <text
                    x={10}
                    y={18}
                    className={`text-[9.5px] font-mono ${isSelected ? 'fill-teal-100' : 'fill-slate-400'}`}
                  >
                    {String(node.index).padStart(2, '0')} · {node.layer}
                  </text>
                  <text
                    x={10}
                    y={35}
                    className={`text-[11.5px] font-semibold ${isSelected ? 'fill-white' : 'fill-slate-900'}`}
                  >
                    {node.shortName}
                  </text>
                </g>
              );
            })}
          </svg>

          {/* Accessible keyboard selector strip for all 12 subsystems */}
          <div className="mt-4 pt-3 border-t border-slate-100 grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-1.5">
            {GUCA_SUBSYSTEMS.map((sub) => (
              <button
                key={sub.id}
                type="button"
                onClick={() => setSelectedId(sub.id)}
                className={`text-left px-2.5 py-1.5 text-xs transition-colors cursor-pointer truncate border ${
                  sub.id === selectedId
                    ? 'bg-teal-700 text-white border-teal-700 font-medium'
                    : 'bg-slate-50 text-slate-700 border-slate-200 hover:bg-slate-100'
                }`}
              >
                {String(sub.index).padStart(2, '0')}. {sub.shortName}
              </button>
            ))}
          </div>
        </div>

        {/* Right Inspector Panel */}
        <aside className="bg-white border border-slate-200 p-6 space-y-5">
          <div>
            <p className="text-xs font-mono text-slate-500">
              Subsystem {String(selected.index).padStart(2, '0')} · {selected.timescale}
            </p>
            <h2 className="text-lg font-semibold text-slate-900 mt-1">{selected.name}</h2>
            <p className="text-xs text-teal-800 font-mono mt-1.5">{liveMetricFor(selected.id)}</p>
          </div>

          <div className="border-t border-slate-100 pt-4 space-y-2">
            <h3 className="text-xs font-semibold text-slate-800">Responsibilities</h3>
            <ul className="space-y-1.5 text-xs text-slate-600 list-disc pl-4">
              {selected.responsibilities.map((r) => (
                <li key={r} className="leading-relaxed">{r}</li>
              ))}
            </ul>
          </div>

          <div className="grid grid-cols-2 gap-4 border-t border-slate-100 pt-4 text-xs">
            <div>
              <h3 className="font-semibold text-slate-800 mb-1.5">Inputs</h3>
              <ul className="space-y-1 text-slate-600">
                {selected.inputs.map((inp) => (
                  <li key={inp}>· {inp}</li>
                ))}
              </ul>
            </div>
            <div>
              <h3 className="font-semibold text-slate-800 mb-1.5">Outputs</h3>
              <ul className="space-y-1 text-slate-600">
                {selected.outputs.map((out) => (
                  <li key={out}>· {out}</li>
                ))}
              </ul>
            </div>
          </div>

          <div className="border-t border-slate-100 pt-4 text-xs space-y-1.5">
            <p className="text-slate-500">
              <span className="font-medium text-slate-700">Dependencies: </span>
              {selected.dependencies.length > 0
                ? selected.dependencies
                    .map((d) => GUCA_SUBSYSTEMS.find((s) => s.id === d)?.shortName ?? d)
                    .join(', ')
                : 'None (root / independent layer)'}
            </p>
            <p className="text-slate-500">
              <span className="font-medium text-slate-700">Proposal origin: </span>
              {selected.sourceOrigin}
            </p>
          </div>

          <button
            type="button"
            onClick={() => onNavigate(targetModuleFor(selected.id))}
            className="w-full py-2 px-4 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 transition-colors cursor-pointer"
          >
            Inspect Live Subsystem Module
          </button>
        </aside>
      </div>

      {/* Staged Consolidation Pipeline */}
      <section className="bg-white border border-slate-200 p-6">
        <div className="flex flex-col md:flex-row md:items-baseline justify-between gap-2 mb-4">
          <h2 className="text-base font-semibold text-slate-900">
            Staged Fast-to-Slow Consolidation Pipeline
          </h2>
          <span className="text-xs text-slate-500">
            Original episodes preserved append-only · Contradictions never blindly overwritten
          </span>
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">
          {CONSOLIDATION_STAGES.map((stage, idx) => (
            <div key={stage} className="bg-slate-50 border border-slate-200 p-3.5">
              <p className="text-xs font-mono text-teal-700">Stage 0{idx + 1}</p>
              <p className="text-xs font-semibold text-slate-900 mt-1">{stage}</p>
            </div>
          ))}
        </div>
        <p className="text-xs text-slate-500 mt-3">
          Note: Neural weight updates remain experimental, isolated, reversible, and independently evaluated. Production foundation models are never automatically fine-tuned.
        </p>
      </section>
    </div>
  );
};
