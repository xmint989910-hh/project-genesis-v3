# PROJECT GENESIS v3.0

**Persistent Cognitive Architectures, Robust Scientific Induction, and Experience-Driven Hierarchical Program Abstraction**

> **Research Status:** Experimental sandbox frozen at **v3.0** (`E1` through `E1-R10`).  
> **Verification:** 91/91 automated unit & integration tests passing via `npm test` · `0` target-AST leakage breaches (`canaryBreachCount = 0`).  
> **Epistemic Standard:** Evidence-calibrated empirical study. This work makes **zero claims of AGI** or open-ended primitive invention.

---

## Overview

**PROJECT GENESIS v3.0** is a deterministic TypeScript cognitive-architecture workbench and empirical research suite investigating how persistent memory, retrieval organization, robust statistical estimation, and experience-driven program abstraction affect multi-step problem solving and computational efficiency.

In addition to the frozen `E1–E1-R10` experimental suite, the workbench includes a **Live Gemini Demo** (`@google/genai` server-side proxy) comparing stateless LLM inference against memory-augmented execution with persistent Episodic–Semantic–Procedural (`E-S-P`) storage.

---

## Core Architecture

1. **Tripartite Persistent Memory (`E-S-P` & Hybrid `D+` Retrieval):** Separates raw interaction traces (*Episodic*), invariant rules (*Semantic*), and validated reusable code/subprograms (*Procedural*), backed by indexed hybrid lookup.
2. **Outlier-Resilient Scientific Induction (`Huber` & `Tukey` Scoring):** Protects symbolic regression and abstraction scoring against gross outlier contamination where standard OLS collapses.
3. **Experience-Driven Hierarchical Program Library:** Extracts recurring subprograms from the agent's own validated solutions, verifies behavioral equivalence on canonical probes, rejects degenerate/duplicate wrappers, and filters invalid/corrupted macros automatically.

---

## Key Empirical Findings (`E1` – `E1-R10`)

### 1. Compositional Generalization Benchmark (`E1-R10`, Held-Out $n = 56$, `seeds[0]`)

| Architecture | Held-Out ($n=56$) | Depth 4–7 ($n=48$) | Test A: Recombination ($n=24$) | Test B: Surface Invariance ($n=16$) | Test C: Novel Motifs ($n=16$) | Matched-Budget Ops / Success |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **A. Flat Enumeration** | 7.14% | 6.25% | 4.2% | 18.8% | 0.0% | 4,671,876 |
| **B. Existing `D+` (No Library)** | 5.36% | 4.17% | 0.0% | 18.8% | 0.0% | 6,229,168 |
| **D. Frequency Library (10 Macros)** | **55.36%** | **47.92%** | **66.7%** | **93.8%** | **0.0%** | **338,778 (13.8× lower)** |
| **E. MDL Library (2 Macros)** | 7.14% | 6.25% | 4.2% | 18.8% | 0.0% | 4,644,730 |

* **Causal Library-Removal Ablation:** Removing the 10 behaviorally validated abstractions from **D. Frequency Library** dropped held-out accuracy from **55.36% (31/56)** back to **7.14% (4/56)**—isolating **27 tasks solved exclusively via library reuse** with zero regressions (task-level exact McNemar $p = 1.49 \times 10^{-8}$ on `seeds[0]`).
* **Validation Gate Impact:** Unvalidated frequency extraction (`NC2`) scored **10.7%**, confirming that behavioral validation before library admission (+44.7 pp) is essential.
* **Outlier Resilience & Metadata Rollback (`E1-R10`):** Under 2/12 (~15%) gross outlier demonstrations (`seeds[0]`), OLS solved training tasks dropped from `14` to `0`, whereas Huber and Tukey loss maintained `14/14` training solutions. The `2/2` rollback check verified deterministic metadata/error-threshold filtering (`validationStatus !== 'validated'` or error $> 10^{-3}$) with zero loss of valid macros.

### 2. Multi-Stage Research Progression (`E1-R1` – `E1-R10`)

| Milestone | Central Question | Verified Outcome |
| :--- | :--- | :--- |
| **E1-R1 – E1-R3** | Does specialized memory beat monolithic models under fair controls? | Routing and learning-rate differences confounded initial gains; equalized optimization matched E-S-P on linear tasks. |
| **E1-R4 – E1-R6** | Is E-S-P specialization superior to unified persistent memory? | Unified and specialized architectures achieved comparable native accuracy; E-S-P retained resource-efficiency advantages. |
| **E1-R7 – E1-R8** | How does retrieval scale and transfer to external benchmarks? | Indexed retrieval cut compute overhead; leakage-free OpenML electricity accuracy did not beat persistence; PMLB Feynman recovery succeeded on clean data. |
| **E1-R9** | Does induction survive blind structural splits and memory scaling? | Blind structural testing exposed depth 4–7 bottlenecks; nested hybrid memory (`D+` up to 50k items) stabilized retrieval scaling. |
| **E1-R10** | Can Genesis learn reusable abstractions and resist outliers? | Frequency-based abstraction solved **47.92%** of depth 4–7 tasks (up from 6.25%) and cut lifecycle ops/success by **13.8×**, Huber/Tukey preserved 14/14 training solutions under outliers, and `Test C` revealed a `0.0%` floor on novel motifs. |

---

## Live Gemini API Integration

The workbench includes a standalone **Live Gemini Demo** powered by the official `@google/genai` SDK (`gemini-3.5-flash-lite`) via `server.ts` with zero client-side API key exposure:
* **Mode A (Stateless Baseline):** Queries Gemini directly without prior memory.
* **Mode B (GENESIS Memory-Augmented):** Executes deterministic local keyword lookup over stored `E-S-P` macros (`0` extra API calls; falls back to the top 2 stored macros if unmatched), injects compact macros into context, checks structural macro incorporation (`VERIFIED PASS`), and persists episodic traces across reloads. *(Designed for local sandbox evaluation; add authentication and rate limiting before exposing `server.ts` publicly.)*

---

## Scientific Boundaries & Limitations

1. **Latent Motif Recovery (`9/10` Exact) vs. Open-Ended Grammar Generalization:** In `E1-R10`, `Test A` held-out tasks are composed from 10 underlying helper primitives (`incSq`, `dblSq`, `sqSum`, `dblSum`, `absDiff`, `sqDiff`, `prodPlus`, `absProd`, `halfSum`, `maxAbs`). Behavioral grid evaluation confirms that 9 of the 10 learned macros recover generator helpers within $\le 10^{-14}$ error (`M_F10` is a composite `dbl(inc(sq(p0)))` with `0` held-out usage, while `maxAbs` was truncated by `maxAbstractions: 10`). Extraction uses `minSupport: 1` (8/10 macros originate from a single supporting task). Thus, `E1-R10` demonstrates **latent motif recovery and compositional recombination** (`Test A: 66.7%`) plus variable/surface invariance (`Test B: 93.8%`), while unfamiliar structural motifs (`Test C`) remain at a `0.0%` floor.
2. **Single-Seed Execution & Clustered Task Dependence:** Confirmatory metrics in `E1-R10` run on a single deterministic seed (`seeds[0]`), and the 56 held-out structures share the 10 generator motifs rather than forming independent i.i.d. draws. The exact McNemar $p$-value ($1.49 \times 10^{-8}$) is therefore conditional on task-level outcomes within that deterministic run rather than a cross-seed cluster-bootstrapped estimate.
3. **Fixed Baseline Search Budget & Capacity Controls:** Flat enumeration was evaluated at a fixed budget (900 candidates, max tree depth 3 against depth 4–7 targets) without plotting crossover curves at $10^4\text{--}10^6$ evaluations. Additionally, the learned library contained 10 validated macros whereas negative controls contained 0–4 macros; capacity-matched 10-macro random/oracle controls remain future work.
4. **Live Demo Verification & Sandbox Scope:** In the `Live Gemini Demo`, `VERIFIED PASS` verifies post-response incorporation of injected macro names/keywords rather than automated unit-test execution, and Mode A vs. Mode B differ in system prompt/context length. All `E1–E1-R10` tasks run inside a local deterministic sandbox over 12 fixed scalar operators (plus exploratory `2D–4D` vectorial ops); exploratory UI labs outside the core engine represent sandbox visualizations rather than autonomous world modeling or AGI.

---

## Running Locally

```bash
# 1. Install dependencies
npm install

# 2. Configure your Gemini API key (never commit .env)
cp .env.example .env
# Add GEMINI_API_KEY=your_api_key_here inside .env

# 3. Start the workbench and server-side Gemini proxy
npm run dev

# 4. Run the automated verification suite (91 tests)
npm test
```

---

## Reproducibility Hashes (`E1-R10` Frozen Manifest)

* **Phase 0 Baseline Freeze (`E1-R10-BASE`):** `E1-R10-BASE-V1-03FC04`
* **Competition Native (`E1-R10-COMP`):** `E1-R10-COMP-V1-995F42`
* **Competition Matched Budget (`E1-R10-COMP`):** `E1-R10-COMP-V1-F7F83D`
* **Robustness & Rollback (`E1-R10-ROBUST`):** `E1-R10-ROB-V1-E17132`
* **Exploratory Vectorial DSL (`E1-R10-VEC`):** `E1-R10-VEC-V1-9B9E22`
