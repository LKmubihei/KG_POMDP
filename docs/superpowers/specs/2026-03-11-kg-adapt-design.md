# KG-ADAPT Design Spec
**Knowledge-Guided Adaptive Determinism And Partially-observable Task Planner**

Date: 2026-03-11
Status: Approved by user

---

## 1. Problem Statement

Real-world embodied task planning faces a fundamental tension:

- **PDDL** assumes fully observable, deterministic worlds — too idealized for real robots
- **POMDP** handles hidden states rigorously — but suffers from state/history explosion
- **Real tasks** require both: long-horizon symbolic structure AND local uncertainty handling

KG-ADAPT resolves this by dynamically routing each planning step to PDDL or POMDP based on a calibrated certainty score, with a Knowledge Graph serving as the unified world model across both planners.

**Core thesis**: Task planning should not be a one-shot sequence generation, but a belief-driven decision process over a continuously updatable structured world model.

---

## 2. Target Environment

- **Simulator**: AI2-THOR / ProcThor (Python)
- **Task type**: Long-horizon household object manipulation (e.g., make_tea, breakfast_prep)
- **Benchmark**: ProcThor-10k scenes (reuse EPoG dataset)

---

## 3. Architecture Overview (3 Layers)

### Layer 1: Compilation

```
Task Goal (NL / PDDL)
      │
      ▼
[KG-Guided Certainty Tagger]
  ├─ Human schema: ontology, predicate set, hard constraints
  ├─ KG Retrieval: task-relevant subgraph, co-occurrence, topology
  ├─ LLM Annotator: vocab alignment, soft rule proposals, hidden var completion
  └─ System Validator: obs consistency / exec success rate / counterfactual check

Output: Annotated Task Graph (each predicate tagged D or U)
```

### Layer 2: Execution

```
Annotated Task Graph
      ├── D-branch → PDDL Executor (unified_planning + fast-downward)
      └── U-branch → POMDP Subproblem (POMDPPlanners)
                        ├── Belief init: KG prior
                        ├── Action space: KG-pruned
                        ├── Transition: KG-constrained
                        └── Solver: POMCP

Unified Executor → AI2-THOR Environment
```

### Layer 3: Feedback

```
Observation
      ▼
[KG Updater]
  ├─ Success → reinforce / add KG relations
  ├─ Failure → Repair: LLM diagnosis + KG revision + belief reset
  └─ Recalibrate → dynamically update D/U labels

Updated KG → feeds back into Layer 1 (next task / replanning)
```

---

## 4. Core Innovation: Certainty Tagger

The primary novel contribution. Each predicate carries a certainty tag:

```python
@dataclass
class PredicateTag:
    name: str
    certainty: float          # [0, 1]; >= θ (default 0.8) → D, else U
    label: Literal["D", "U"]
    source: str               # "human" | "llm" | "system"
    evidence: dict
```

### Three-Layer Calibration Pipeline

**Layer 1 — Human Schema (offline)**
- Explicit allowlist: predicates eligible as deterministic candidates
- Hard blocklist: predicates always treated as U (e.g., `holding`, `visible`)

**Layer 2 — LLM Annotator (online, at task init)**
- Input: task description + KG subgraph + candidate predicate set
- Output format (JSON, validated before use):
  ```json
  {
    "predicate": "on",
    "certainty": 0.85,
    "rationale": "object placement is deterministic in kitchen domain"
  }
  ```
- Fallback: malformed or out-of-range output → certainty defaults to 0.5 (treated as U)
- LLM role is minimal: only fills open-world gaps not covered by schema/KG

**Layer 3 — System Validator (online, continuous)**

Three validation signals:
1. **Observation consistency**: KL divergence between predicted and actual state, transformed to [0,1] via `exp(-kl_div)`
2. **Execution success rate**: historical success rate for actions tied to this predicate, in [0,1]
3. **Counterfactual check**: re-run planner with predicate flipped to U; compute normalized plan cost delta `Δcost / max_cost`; `counterfactual_score = 1 - clip(Δcost / max_cost, 0, 1)` (small delta → high score → safe to label D). Only computed at task init and after relabeling events (not every step) to bound compute cost.

Update formula (α + β + γ = 1, default α=0.3, β=0.5, γ=0.2):
```
obs_score      = exp(-kl_divergence(predicted_state, actual_obs))
certainty_new  = α * certainty_llm
               + β * success_rate
               + γ * obs_score
certainty_new  = clip(certainty_new, 0.0, 1.0)
```
Note: counterfactual check is used as a gate (if Δcost < ε, predicate is eligible for D) rather than a continuous signal, to avoid per-step replanning overhead.

### Dynamic Relabeling Triggers

- D-predicate action fails ≥ 2 consecutive times → lower certainty → may relabel to U
- U-predicate POMDP belief converges to unimodal → raise certainty → may relabel to D (saves compute)

---

## 5. Knowledge Graph: Four Roles

Backend: NetworkX (runtime), optional PostgreSQL for persistence.

### Data Structures

```python
@dataclass
class KGNode:
    id: str
    type: str                    # "object" | "location" | "state"
    attributes: Dict[str, Any]
    certainty: float

@dataclass
class KGEdge:
    src: str
    dst: str
    relation: str                # "on", "in", "near", "blocks"
    weight: float
    source: str                  # "observed" | "inferred_llm" | "inferred_kg"
```

### Role A — Belief Prior

```python
def get_prior(obj: str, task_context: str) -> Dict[str, float]:
    # KG subgraph retrieval → co-occurrence stats → LLM fills unknowns
    # Returns location probability distribution for POMDP particle init
```

### Role B — Action Pruning

```python
def prune(candidate_actions: List[Action], belief: BeliefState) -> List[Action]:
    # Filter semantically invalid actions via KG relations:
    # "incompatible_with", "requires", "forbidden_in"
    # Applied to both PDDL applicable_actions and POMDP action space
```

### Role C — Transition Constraints

```python
def constrain(action: Action, pre_state: BeliefState) -> TransitionDistribution:
    # Inject KG semantic rules into POMDP T(s'|s,a)
    # e.g., place(cup, full_shelf) → weight by shelf capacity attribute
```

### Role D — Post-execution Repair

```python
def repair(failed_action: Action, observation: Observation) -> RepairPlan:
    # 1. Locate failure cause in KG (missing precondition? wrong location?)
    # 2. LLM generates repair action candidates
    # 3. Downweight incorrect KG edge weights
    # 4. Trigger belief reset + replanning
```

### Unified Interface

```python
class KnowledgeGraph:
    prior: KGBeliefPrior
    pruner: KGActionPruner
    transition: KGTransitionModel
    repair: KGRepairEngine

    @classmethod
    def build(cls, task: str, human_schema: HumanSchema) -> "KnowledgeGraph":
        # 1. Load ontology and predicate set from human_schema
        # 2. Retrieve task-relevant subgraph from KG store (NetworkX)
        # 3. Populate initial nodes/edges from scene observation (AI2-THOR)
        # 4. LLM fills missing object locations as inferred edges (weight < 1.0)
        ...

    def update(self, observation: Observation) -> None:
        # Update edge weights and node attributes based on new observation
        # Observed relations → source="observed", weight=1.0
        # Contradicted relations → weight *= 0.5 (soft downweight)
        ...

    def query_subgraph(self, task: str) -> nx.DiGraph: ...
```

---

## 6. Runtime Execution Loop

Key definitions:
- `action_failed`: `obs.success == False` (returned by AI2-THOR env wrapper)
- `subgoal_reached`: all predicates in `step.goal_conditions` evaluate True in current belief
- `goal_reached`: all steps in task_graph are marked done
- `MAX_OUTER_STEPS = 200`, `MAX_INNER_STEPS = 50` (configurable via Hydra)

```
INIT:
  kg = KnowledgeGraph.build(task, human_schema)   # defined in kg/graph.py
  tagger = CertaintyTagger(kg, llm)
  task_graph = TaskGraph.from_annotated(tagger.annotate(goal_pddl))  # planner/task_graph.py

EXECUTE:
  outer_steps = 0
  while not goal_reached and outer_steps < MAX_OUTER_STEPS:
    outer_steps += 1
    step = task_graph.next_step()
    if step is None:
      break  # all steps done

    if step.label == "D":
      pddl_problem = pddl_planner.build_problem(step, kg)  # pddl_planner.py
      plan = OneshotPlanner("fast-downward").solve(pddl_problem)
      if plan is None:                                      # PDDL unsolvable
        step.label = "U"                                    # downgrade to POMDP
        tagger.force_relabel(step, reason="pddl_unsolvable")
        continue
      obs = env.execute(plan.actions[0])
      kg.update(obs)                                        # KG updated AFTER belief
      tagger.recalibrate(step, obs)

    elif step.label == "U":
      pomdp = pomdp_planner.build(step, kg)
      policy = POMCP.solve(pomdp)
      current_belief = pomdp.initial_belief
      inner_steps = 0
      while not step.subgoal_reached(current_belief) and inner_steps < MAX_INNER_STEPS:
        inner_steps += 1
        action = policy.action(current_belief)
        obs = env.execute(action)
        action_failed = not obs.success
        current_belief = belief_update(current_belief, action, obs)  # KG-independent
        kg.update(obs)                                               # KG updated after belief
        if action_failed:
          repair = kg.repair.repair(action, obs)
          current_belief = repair.reset_belief()
          tagger.recalibrate(step, obs)
          if repair.requires_replan:
            policy = POMCP.solve(pomdp_planner.build(step, kg))     # replan with updated KG
      if inner_steps >= MAX_INNER_STEPS:
        # Escalate: mark step failed, attempt global replan or abort
        task_graph.mark_failed(step)
        break

    task_graph.mark_done(step)
    goal_reached = task_graph.is_complete()
```

---

## 7. Project Directory Structure

```
KG_pomdp/
├── src/
│   ├── kg/
│   │   ├── __init__.py
│   │   ├── graph.py              # KGNode, KGEdge, KnowledgeGraph
│   │   ├── belief_prior.py       # KGBeliefPrior
│   │   ├── action_pruner.py      # KGActionPruner
│   │   ├── transition_model.py   # KGTransitionModel
│   │   └── repair_engine.py      # KGRepairEngine
│   ├── tagger/
│   │   ├── __init__.py
│   │   ├── predicate_tag.py      # PredicateTag dataclass
│   │   ├── human_schema.py       # Layer 1
│   │   ├── llm_annotator.py      # Layer 2
│   │   └── system_validator.py   # Layer 3 + dynamic relabeling
│   ├── planner/
│   │   ├── __init__.py
│   │   ├── pddl_planner.py       # unified_planning wrapper + build_problem()
│   │   ├── pomdp_planner.py      # POMDPPlanners wrapper + build()
│   │   ├── task_graph.py         # TaskGraph: next_step, mark_done, mark_failed, is_complete
│   │   └── router.py             # D/U routing logic + force_relabel
│   ├── env/
│   │   ├── __init__.py
│   │   ├── ai2thor_env.py        # AI2-THOR wrapper (from EPoG)
│   │   └── scene_graph.py        # SceneGraph (from EPoG)
│   └── agent.py                  # Top-level execution loop
├── conf/
│   ├── config.yaml
│   ├── kg/default.yaml           # backend, threshold θ
│   ├── tagger/default.yaml       # α, β, γ weights, LLM model
│   └── task/make_tea.yaml
├── schema/
│   ├── predicates.yaml           # deterministic candidate allowlist
│   └── hard_constraints.yaml     # always-U predicates
├── pddl/
│   ├── domain.pddl
│   └── problems/
├── tests/
│   ├── test_tagger.py
│   ├── test_kg.py
│   └── test_planner.py
├── solver.py                     # existing, keep
├── pyproject.toml
└── POMDPPlanners/                # cloned, editable install
```

---

## 8. Technology Stack

| Component | Library |
|---|---|
| PDDL planning | `unified_planning` + fast-downward |
| POMDP solving | `POMDPPlanners` (local editable) |
| KG runtime | `networkx` |
| Config | `hydra-core` + `omegaconf` |
| Environment | `ai2thor` + EPoG env wrappers |
| LLM calls | `openai` |
| Package manager | `uv` |

---

## 9. Existing Code Reuse

| Source | Reuse |
|---|---|
| TAMPURA | ActionSchema dataclass, AbstractBelief, solver interface patterns |
| EPoG/PoG | AI2-THOR env wrapper, SceneGraph, GED action generation |
| DAVIS | KG construction patterns, inner monologue repair logic |
| hpomdp | Hierarchical POMDP design reference (not direct code reuse) |
| AdaptBot | LLM + KG iterative feedback pattern |

---

## 10. Baselines (for paper evaluation)

| Baseline | Description | Isolates |
|---|---|---|
| Pure PDDL | unified_planning only, no uncertainty handling | — |
| Pure POMDP | POMDPPlanners only, no symbolic skeleton | — |
| EPoG | Scene graph + GED + LLM local replanning (ICRA 2026) | — |
| DAVIS | KG inner monologue agent (EMNLP 2025) | — |
| SayCan / LLM-MCTS | Recent LLM-only planner baseline | — |
| KG-ADAPT w/o Tagger | Static D/U assignment (human schema only, no calibration) | Tagger contribution |
| KG-ADAPT w/o KG | Pure PDDL+POMDP hybrid, no KG roles | KG contribution |
| KG-ADAPT (ours) | Full framework | — |

Ablations (rows 6-7) are essential for isolating the two primary contributions at top venues.
