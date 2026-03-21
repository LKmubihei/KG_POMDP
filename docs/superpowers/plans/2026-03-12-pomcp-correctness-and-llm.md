# POMCP Correctness Fixes + LLM Annotation Integration Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix five POMCP correctness issues (belief resample, is_terminal, initial_state_dist, observe observation mismatch, stale comment) and wire OpenAI LLM annotation into KGAdaptAgent.

**Architecture:** Two independent groups of changes. Group 1 fixes the POMDP world-model so POMCP simulations are semantically correct. Group 2 adds an `LLMAnnotator` call in `KGAdaptAgent.__init__` / `annotate_task()` so predicate certainty comes from GPT-4o instead of hardcoded values.

**Tech Stack:** `POMDPPlanners` (local), `openai` Python SDK (OpenAI-compatible), Python 3.10

---

## Chunk 1: POMCP correctness fixes

### Task 1: Fix BeliefState.update — full particle resample instead of single-append

**Files:**
- Modify: `src/kg_adapt/planner/pomdp_planner.py` (lines 61–95)
- Test: `tests/test_pomdp_planner.py`

**Problem:** `update()` appends one new particle to the existing list. After N calls the list has N+1 entries but the original particles are never resampled, so the belief barely moves.

**Fix:** Replace the single-append with a proper SIR (Sequential Importance Resampling) step:
1. For each existing particle, propagate through `pomdp.state_transition_model(state, action).sample()[0]`
2. Weight each propagated particle by `pomdp.observation_model(next_state, action).probability([obs_str])[0]`
3. Normalize weights and build new `BeliefState`

- [ ] **Step 1: Write failing test**

```python
# Add to tests/test_pomdp_planner.py
def test_belief_update_resamples_all_particles():
    """After update, belief should shift toward observed state, not just grow."""
    kg = _make_kg()
    env = KGAdaptPOMDP(kg=kg, candidate_actions=["PickUp"])
    # cup_01 has certainty=0.9 → P(found|cup_01,PickUp)=0.9
    # table_01 has certainty=1.0 (default) → P(found|table_01,PickUp)=1.0
    b = BeliefState(particles={"cup_01": 0.5, "table_01": 0.5})
    b2 = b.update(action="PickUp", observation={"obs": "found"}, pomdp=env)
    # After observing "found", both states are plausible but weights should differ
    assert isinstance(b2, BeliefState)
    assert set(b2.particles.keys()) == {"cup_01", "table_01"}
    # Weights must sum to 1
    assert abs(sum(b2.particles.values()) - 1.0) < 1e-6
    # Particle count stays the same (not growing)
    assert len(b2.particles) == 2
```

- [ ] **Step 2: Run to confirm FAIL**

```bash
PYTHONPATH=/home/pc/KG_pomdp/src .venv/bin/python -m pytest tests/test_pomdp_planner.py::test_belief_update_resamples_all_particles -v 2>&1 | tail -10
```

- [ ] **Step 3: Rewrite `BeliefState.update()` in `pomdp_planner.py`**

Replace the `update` method body (keep signature unchanged):

```python
def update(
    self,
    action: Any,
    observation: Any,
    pomdp: Optional[Any] = None,
) -> "BeliefState":
    """Bayesian belief update via SIR particle filter.

    For each existing particle:
      1. Propagate through transition model T(s'|s,a)
      2. Weight by observation likelihood O(o|s',a)
    Then normalize and return new BeliefState.

    Falls back to copy if pomdp is None or particles are empty.
    """
    if pomdp is None or not self.particles:
        return BeliefState(particles=dict(self.particles))

    # Normalise observation to string
    if isinstance(observation, dict):
        obs_str = observation.get("obs", "none")
    else:
        obs_str = str(observation)

    new_particles: Dict[str, float] = {}
    try:
        for state, weight in self.particles.items():
            # Step 1: propagate
            next_state = pomdp.state_transition_model(
                state=state, action=str(action)
            ).sample()[0]
            # Step 2: weight by observation likelihood
            obs_prob = float(
                pomdp.observation_model(
                    next_state=next_state, action=str(action)
                ).probability([obs_str])[0]
            )
            new_w = weight * obs_prob
            new_particles[next_state] = new_particles.get(next_state, 0.0) + new_w
    except (ValueError, RuntimeError, IndexError) as exc:
        logger.warning("Belief update failed (%s); returning copy.", exc)
        return BeliefState(particles=dict(self.particles))

    total = sum(new_particles.values())
    if total == 0.0:
        # All weights zeroed out — fall back to uniform over propagated states
        n = len(new_particles)
        new_particles = {k: 1.0 / n for k in new_particles} if n > 0 else dict(self.particles)
    else:
        new_particles = {k: v / total for k, v in new_particles.items()}

    return BeliefState(particles=new_particles)
```

- [ ] **Step 4: Run tests**

```bash
PYTHONPATH=/home/pc/KG_pomdp/src .venv/bin/python -m pytest tests/test_pomdp_planner.py -v 2>&1 | tail -15
```
Expected: all pass including new test.

- [ ] **Step 5: Commit**

```bash
git add src/kg_adapt/planner/pomdp_planner.py tests/test_pomdp_planner.py
git commit -m "fix(pomdp): replace single-append belief update with full SIR particle filter"
```

---

### Task 2: Fix is_terminal + initial_state_dist in KGAdaptPOMDP

**Files:**
- Modify: `src/kg_adapt/planner/kg_adapt_pomdp.py` (lines 152–161)
- Modify: `src/kg_adapt/agent.py` (pass `goal_state` to KGAdaptPOMDP)
- Test: `tests/test_kg_adapt_pomdp.py`

**Problems:**
1. `is_terminal` always returns `False` — POMCP rollouts never terminate early
2. `initial_state_dist` uses uniform distribution, ignoring KG node certainty

**Fix:**
1. `KGAdaptPOMDP.__init__` already accepts no `goal_state` param — add it back
2. `is_terminal(state)` returns `True` when `state == self.goal_state`
3. `initial_state_dist` weights nodes by their `certainty` value

- [ ] **Step 1: Write failing tests**

```python
# Add to tests/test_kg_adapt_pomdp.py
def test_is_terminal_true_for_goal_state():
    env = KGAdaptPOMDP(kg=_make_kg(), candidate_actions=["PickUp"], goal_state="cup_01")
    assert env.is_terminal("cup_01") is True
    assert env.is_terminal("table_01") is False

def test_initial_state_dist_weighted_by_certainty():
    """Higher-certainty nodes should have higher initial probability."""
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="high", type="object", certainty=0.9))
    kg.add_node(KGNode(id="low", type="object", certainty=0.1))
    env = KGAdaptPOMDP(kg=kg, candidate_actions=["observe"])
    dist = env.initial_state_dist()
    # Sample many times and check high-certainty node is more frequent
    samples = [dist.sample()[0] for _ in range(200)]
    high_count = samples.count("high")
    low_count = samples.count("low")
    assert high_count > low_count
```

- [ ] **Step 2: Run to confirm FAIL**

```bash
PYTHONPATH=/home/pc/KG_pomdp/src .venv/bin/python -m pytest tests/test_kg_adapt_pomdp.py::test_is_terminal_true_for_goal_state tests/test_kg_adapt_pomdp.py::test_initial_state_dist_weighted_by_certainty -v 2>&1 | tail -10
```

- [ ] **Step 3: Update `KGAdaptPOMDP`**

In `src/kg_adapt/planner/kg_adapt_pomdp.py`:

```python
# Change __init__ signature to add goal_state:
def __init__(
    self,
    kg: KnowledgeGraph,
    candidate_actions: List[str],
    discount_factor: float = 0.95,
    goal_state: Optional[str] = None,
) -> None:
    self._kg = kg
    self._candidate_actions = list(candidate_actions)
    self._goal_state = goal_state
    super().__init__(...)

# Fix is_terminal:
def is_terminal(self, state: Any) -> bool:
    if self._goal_state is None:
        return False
    return str(state) == self._goal_state

# Fix initial_state_dist — weight by node certainty:
def initial_state_dist(self) -> DiscreteDistribution:
    nodes = self._kg.get_all_nodes()
    if not nodes:
        return DiscreteDistribution(values=["unknown"], probabilities=[1.0])
    ids = [n.id for n in nodes]
    weights = np.array([n.certainty for n in nodes], dtype=float)
    total = weights.sum()
    if total == 0.0:
        weights = np.ones(len(nodes), dtype=float) / len(nodes)
    else:
        weights /= total
    return DiscreteDistribution(values=ids, probabilities=list(weights))
```

Also add `from typing import Optional` if not already imported.

- [ ] **Step 4: Update `agent.py` to pass `goal_state`**

In `_run_u_step`, change:
```python
pomdp_env = KGAdaptPOMDP(
    kg=self.kg,
    candidate_actions=action_names,
)
```
to:
```python
pomdp_env = KGAdaptPOMDP(
    kg=self.kg,
    candidate_actions=action_names,
    goal_state=obj_id,
)
```

- [ ] **Step 5: Run full suite**

```bash
PYTHONPATH=/home/pc/KG_pomdp/src .venv/bin/python -m pytest tests/ -q 2>&1 | tail -5
```
Expected: 75+ passed, 0 failed.

- [ ] **Step 6: Commit**

```bash
git add src/kg_adapt/planner/kg_adapt_pomdp.py src/kg_adapt/agent.py tests/test_kg_adapt_pomdp.py
git commit -m "fix(pomdp): is_terminal uses goal_state; initial_state_dist weighted by KG certainty"
```

---

### Task 3: Fix observe observation mismatch + stale comment

**Files:**
- Modify: `src/kg_adapt/agent.py` (line 134)
- Modify: `tests/test_e2e.py` (line 61)

**Problems:**
1. `agent.py:134` maps `obs.success` → `"found"/"not_found"` but never produces `"none"`. The `observe` action in `_KGObservation` returns `"none"` with probability 1.0, so when POMCP picks `"observe"`, the belief update weights all particles to 0.
2. `test_e2e.py:61` has stale comment "With stub POMDP".

**Fix:** In `_run_u_step`, map the observation correctly:
- If action is `"observe"` → `obs_str = "none"`
- Otherwise → `obs_str = "found" if obs.success else "not_found"`

- [ ] **Step 1: Write failing test**

```python
# Add to tests/test_e2e.py
def test_e2e_observe_action_produces_none_observation():
    """When POMCP picks 'observe', belief update should use 'none' not 'found'."""
    from kg_adapt.planner.kg_adapt_pomdp import KGAdaptPOMDP
    from kg_adapt.planner.pomdp_planner import BeliefState

    kg = _make_kg()
    env_pomdp = KGAdaptPOMDP(kg=kg, candidate_actions=["observe"])
    b = BeliefState(particles={"cup_01": 0.6, "table_01": 0.4})
    # observe action → obs_str must be "none" for non-zero weight
    b2 = b.update(action="observe", observation={"obs": "none"}, pomdp=env_pomdp)
    # With correct obs="none", weights are non-zero → belief is valid
    assert sum(b2.particles.values()) > 0
    assert abs(sum(b2.particles.values()) - 1.0) < 1e-6
```

- [ ] **Step 2: Run to confirm current behavior**

```bash
PYTHONPATH=/home/pc/KG_pomdp/src .venv/bin/python -m pytest tests/test_e2e.py::test_e2e_observe_action_produces_none_observation -v 2>&1 | tail -10
```

- [ ] **Step 3: Fix `agent.py` observation mapping**

In `_run_u_step`, replace:
```python
obs_str = "found" if obs.success else "not_found"
```
with:
```python
obs_str = "none" if action == "observe" else ("found" if obs.success else "not_found")
```

- [ ] **Step 4: Fix stale comment in `test_e2e.py`**

Replace line 61:
```python
    # With stub POMDP, belief won't converge → step fails → task incomplete
    # This tests the loop runs without crashing
```
with:
```python
    # With real POMCP, belief may or may not converge in 5 steps
    # This tests the loop runs without crashing
```

- [ ] **Step 5: Run full suite**

```bash
PYTHONPATH=/home/pc/KG_pomdp/src .venv/bin/python -m pytest tests/ -q 2>&1 | tail -5
```

- [ ] **Step 6: Commit**

```bash
git add src/kg_adapt/agent.py tests/test_e2e.py
git commit -m "fix(agent): map observe action to 'none' observation; fix stale test comment"
```

---

## Chunk 2: LLM annotation integration

### Task 4: Wire OpenAI LLMAnnotator into KGAdaptAgent

**Files:**
- Modify: `src/kg_adapt/agent.py`
- Modify: `src/kg_adapt/tagger/llm_annotator.py` (minor: default model → gpt-4o)
- Test: `tests/test_agent_llm.py` (new file)

**Design:** Add `annotate_task(task_description, predicates)` method to `KGAdaptAgent`. When `llm_client` is provided, it calls `LLMAnnotator.annotate()` and updates `TaskStep.tag.certainty` for each step whose predicate matches. This is called once before `run()` starts, or can be called manually.

`KGAdaptAgent.__init__` already stores `llm_client`. We add:
- `self._annotator = LLMAnnotator(llm_client, model=llm_model) if llm_client else None`
- `annotate_task(task_description, task_graph)` method that annotates all steps

- [ ] **Step 1: Write failing tests**

```python
# tests/test_agent_llm.py
import pytest
from unittest.mock import MagicMock, patch
from kg_adapt.agent import KGAdaptAgent
from kg_adapt.tagger.human_schema import HumanSchema
from kg_adapt.tagger.predicate_tag import PredicateTag
from kg_adapt.planner.task_graph import TaskGraph, TaskStep


def _make_schema():
    return HumanSchema(
        deterministic_candidates=["on", "in"],
        always_uncertain=["holding"],
        ontology={}
    )


def _make_mock_llm_client(certainty_map: dict):
    """Return a mock OpenAI client that returns given certainties."""
    import json
    client = MagicMock()
    def fake_create(**kwargs):
        # Parse predicates from prompt
        content = kwargs["messages"][0]["content"]
        # Return JSON matching all predicates with given certainties
        items = []
        for pred, cert in certainty_map.items():
            items.append({"predicate": pred, "certainty": cert, "rationale": "mock"})
        response = MagicMock()
        response.choices[0].message.content = json.dumps(items)
        return response
    client.chat.completions.create = fake_create
    return client


def test_agent_has_annotator_when_llm_client_provided():
    client = _make_mock_llm_client({"on": 0.9})
    agent = KGAdaptAgent(schema=_make_schema(), llm_client=client, llm_model="gpt-4o")
    assert agent._annotator is not None


def test_agent_no_annotator_without_llm_client():
    agent = KGAdaptAgent(schema=_make_schema())
    assert agent._annotator is None


def test_annotate_task_updates_step_certainty():
    """annotate_task() should update step tag certainty from LLM response."""
    client = _make_mock_llm_client({"on": 0.3})  # LLM says "on" is uncertain
    agent = KGAdaptAgent(schema=_make_schema(), llm_client=client, llm_model="gpt-4o")

    step = TaskStep(
        id="place_cup",
        goal_conditions=["on(cup_01, table_01)"],
        tag=PredicateTag(name="on", certainty=0.9),  # starts as D
    )
    task_graph = TaskGraph(steps=[step])

    agent.annotate_task("place cup on table", task_graph)

    # LLM returned 0.3 → below theta=0.8 → should now be U
    assert step.tag.certainty == pytest.approx(0.3)
    assert step.tag.source == "llm"


def test_annotate_task_noop_without_llm_client():
    """annotate_task() should be a no-op when no LLM client is set."""
    agent = KGAdaptAgent(schema=_make_schema())
    step = TaskStep(
        id="place_cup",
        goal_conditions=["on(cup_01)"],
        tag=PredicateTag(name="on", certainty=0.9),
    )
    task_graph = TaskGraph(steps=[step])
    agent.annotate_task("place cup", task_graph)
    assert step.tag.certainty == pytest.approx(0.9)  # unchanged


def test_annotate_task_skips_always_uncertain():
    """annotate_task() should not override always_uncertain predicates."""
    client = _make_mock_llm_client({"holding": 0.95})  # LLM wrongly says deterministic
    agent = KGAdaptAgent(schema=_make_schema(), llm_client=client, llm_model="gpt-4o")
    step = TaskStep(
        id="hold_cup",
        goal_conditions=["holding(cup_01)"],
        tag=PredicateTag(name="holding", certainty=0.1),
    )
    task_graph = TaskGraph(steps=[step])
    agent.annotate_task("hold cup", task_graph)
    # "holding" is in always_uncertain → certainty must stay <= theta
    assert step.tag.certainty < 0.8
```

- [ ] **Step 2: Run to confirm FAIL**

```bash
PYTHONPATH=/home/pc/KG_pomdp/src .venv/bin/python -m pytest tests/test_agent_llm.py -v 2>&1 | tail -15
```
Expected: `AttributeError: 'KGAdaptAgent' object has no attribute '_annotator'`

- [ ] **Step 3: Update `KGAdaptAgent`**

In `src/kg_adapt/agent.py`:

1. Add import at top:
```python
from kg_adapt.tagger.llm_annotator import LLMAnnotator
```

2. In `__init__`, after `self._repair = ...`, add:
```python
self._annotator: Optional[LLMAnnotator] = (
    LLMAnnotator(llm_client, model=llm_model) if llm_client is not None else None
)
```

3. Add new method after `__init__`:
```python
def annotate_task(self, task_description: str, task_graph: TaskGraph) -> None:
    """Annotate task step certainties using LLM.

    For each step, extracts the predicate name from its tag and calls
    LLMAnnotator to get an LLM-estimated certainty. Skips steps whose
    predicate is in schema.always_uncertain. No-op if no LLM client.

    Args:
        task_description: Natural language description of the task.
        task_graph: TaskGraph whose steps will be annotated in-place.
    """
    if self._annotator is None:
        return

    # Collect predicates to annotate (skip always_uncertain)
    steps_to_annotate = [
        s for s in task_graph.steps
        if not self.schema.is_candidate(s.tag.name) is False
        or s.tag.name not in self.schema.always_uncertain
    ]
    predicates = list({s.tag.name for s in steps_to_annotate
                       if s.tag.name not in self.schema.always_uncertain})
    if not predicates:
        return

    kg_context = {
        "nodes": [n.id for n in self.kg.get_all_nodes()],
        "edge_count": len(self.kg._edges),
    }
    tags = self._annotator.annotate(task_description, predicates, kg_context)

    for step in task_graph.steps:
        if step.tag.name in self.schema.always_uncertain:
            continue
        if step.tag.name in tags:
            step.tag.certainty = tags[step.tag.name].certainty
            step.tag.source = tags[step.tag.name].source
            step.tag.evidence = tags[step.tag.name].evidence
```

- [ ] **Step 4: Fix `LLMAnnotator` default model**

In `src/kg_adapt/tagger/llm_annotator.py`, change:
```python
def __init__(self, client: Any, model: str = "gpt-4o") -> None:
```
(already correct — verify it says `gpt-4o` not `gpt-4`)

- [ ] **Step 5: Run tests**

```bash
PYTHONPATH=/home/pc/KG_pomdp/src .venv/bin/python -m pytest tests/test_agent_llm.py -v 2>&1 | tail -15
```

- [ ] **Step 6: Run full suite**

```bash
PYTHONPATH=/home/pc/KG_pomdp/src .venv/bin/python -m pytest tests/ -q 2>&1 | tail -5
```
Expected: 80+ passed, 0 failed.

- [ ] **Step 7: Commit**

```bash
git add src/kg_adapt/agent.py src/kg_adapt/tagger/llm_annotator.py tests/test_agent_llm.py
git commit -m "feat(agent): wire LLMAnnotator into KGAdaptAgent.annotate_task() with OpenAI client"
```

---

### Task 5: Add usage example script

**Files:**
- Create: `experiments/run_with_llm.py`

A minimal runnable script showing how to use `KGAdaptAgent` with a real OpenAI client. Uses `OPENAI_API_KEY` from environment.

- [ ] **Step 1: Create script**

```python
# experiments/run_with_llm.py
"""Minimal example: KGAdaptAgent with OpenAI LLM annotation.

Usage:
    OPENAI_API_KEY=sk-... python experiments/run_with_llm.py
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from openai import OpenAI
from kg_adapt.agent import KGAdaptAgent
from kg_adapt.kg.graph import KnowledgeGraph, KGNode, KGEdge
from kg_adapt.tagger.human_schema import HumanSchema
from kg_adapt.tagger.predicate_tag import PredicateTag
from kg_adapt.planner.task_graph import TaskGraph, TaskStep
from kg_adapt.env.observation import Observation
from unittest.mock import MagicMock


def make_mock_env():
    env = MagicMock()
    env.execute.return_value = Observation(success=True, state={"on": [("cup_01", "table_01")]})
    return env


def main():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Set OPENAI_API_KEY to use real LLM annotation. Running with no-LLM fallback.")
        client = None
    else:
        client = OpenAI(api_key=api_key)

    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object", certainty=0.7))
    kg.add_node(KGNode(id="table_01", type="location"))
    kg.add_edge(KGEdge(src="cup_01", dst="table_01", relation="on", weight=0.6))

    schema = HumanSchema(
        deterministic_candidates=["on", "in", "open"],
        always_uncertain=["holding", "visible"],
        ontology={},
    )

    agent = KGAdaptAgent(
        schema=schema,
        kg=kg,
        llm_client=client,
        llm_model="gpt-4o",
        max_inner_steps=5,
    )

    step = TaskStep(
        id="place_cup",
        goal_conditions=["on(cup_01, table_01)"],
        tag=PredicateTag(name="on", certainty=0.5),
    )
    task_graph = TaskGraph(steps=[step])

    print("Before annotation:", step.tag.certainty, step.tag.label)
    agent.annotate_task("Place the cup on the table", task_graph)
    print("After annotation: ", step.tag.certainty, step.tag.label)

    result = agent.run(task_graph=task_graph, env=make_mock_env())
    print("Result:", result)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify script runs without error (no API key needed)**

```bash
PYTHONPATH=/home/pc/KG_pomdp/src .venv/bin/python experiments/run_with_llm.py 2>&1 | tail -10
```
Expected: prints "Set OPENAI_API_KEY..." then runs and prints Result.

- [ ] **Step 3: Commit**

```bash
git add experiments/run_with_llm.py
git commit -m "feat(experiments): add run_with_llm.py usage example for LLM-annotated agent"
```
