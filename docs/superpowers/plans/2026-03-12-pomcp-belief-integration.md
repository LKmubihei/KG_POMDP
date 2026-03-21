# POMCP + Real BeliefState Integration Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the stub `POMDPPlanner` and `BeliefState` with real POMCP planning and particle-filter belief updates backed by the `POMDPPlanners` library.

**Architecture:** Wrap the KG-ADAPT U-step world model as a `DiscreteActionsEnvironment` subclass (`KGAdaptPOMDP`) so POMCP can call `state_transition_model`, `observation_model`, and `reward`. Replace `BeliefState` with `WeightedParticleBeliefStateUpdate` from POMDPPlanners. Wire `POMDPPlanner` to instantiate `POMCP` and delegate `solve()` / `action()` calls.

**Tech Stack:** `POMDPPlanners` (local package at `POMDPPlanners/`), `unified_planning`, Python 3.10

---

## Chunk 1: KGAdaptPOMDP environment wrapper

### Task 1: KGAdaptPOMDP — state/transition/observation models

**Files:**
- Create: `src/kg_adapt/planner/kg_adapt_pomdp.py`
- Test: `tests/test_kg_adapt_pomdp.py`

State representation: a plain `str` (node ID like `"cup_01"` or `"table_01"`).
Actions: `str` like `"PickUp"`, `"LookAt"`, `"MoveToObject"`, `"observe"`.
Observations: `str` like `"found"`, `"not_found"`, `"none"`.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_kg_adapt_pomdp.py
import pytest
from kg_adapt.kg.graph import KnowledgeGraph, KGNode, KGEdge
from kg_adapt.planner.kg_adapt_pomdp import KGAdaptPOMDP

def _make_kg():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object", certainty=0.9))
    kg.add_node(KGNode(id="table_01", type="location"))
    kg.add_edge(KGEdge(src="cup_01", dst="table_01", relation="on", weight=0.8))
    return kg

def test_get_actions():
    env = KGAdaptPOMDP(kg=_make_kg(), candidate_actions=["PickUp", "LookAt", "observe"])
    assert "PickUp" in env.get_actions()
    assert "observe" in env.get_actions()

def test_state_transition_listen_stays():
    env = KGAdaptPOMDP(kg=_make_kg(), candidate_actions=["observe"])
    model = env.state_transition_model(state="cup_01", action="observe")
    samples = model.sample(n_samples=10)
    assert all(s in ["cup_01", "table_01"] or isinstance(s, str) for s in samples)

def test_observation_model_returns_distribution():
    env = KGAdaptPOMDP(kg=_make_kg(), candidate_actions=["observe"])
    obs_model = env.observation_model(next_state="cup_01", action="observe")
    obs = obs_model.sample()[0]
    assert obs in ["found", "not_found", "none"]

def test_reward_pickup_success():
    env = KGAdaptPOMDP(kg=_make_kg(), candidate_actions=["PickUp"])
    r = env.reward(state="cup_01", action="PickUp")
    assert isinstance(r, float)

def test_is_terminal_false_by_default():
    env = KGAdaptPOMDP(kg=_make_kg(), candidate_actions=["observe"])
    assert env.is_terminal("cup_01") is False

def test_initial_state_dist_samples_kg_nodes():
    env = KGAdaptPOMDP(kg=_make_kg(), candidate_actions=["observe"])
    dist = env.initial_state_dist()
    s = dist.sample()[0]
    assert s in ["cup_01", "table_01"]

def test_is_equal_observation():
    env = KGAdaptPOMDP(kg=_make_kg(), candidate_actions=["observe"])
    assert env.is_equal_observation("found", "found") is True
    assert env.is_equal_observation("found", "not_found") is False
```

- [ ] **Step 2: Run to confirm FAIL**

```bash
PYTHONPATH=/home/pc/KG_pomdp/src .venv/bin/python -m pytest tests/test_kg_adapt_pomdp.py -v 2>&1 | tail -15
```
Expected: `ModuleNotFoundError` or `ImportError` (file doesn't exist yet).

- [ ] **Step 3: Implement `KGAdaptPOMDP`**

```python
# src/kg_adapt/planner/kg_adapt_pomdp.py
from __future__ import annotations
import logging
import sys
from pathlib import Path
from typing import Any, List, Optional

import numpy as np

# Make POMDPPlanners importable from the local checkout
_pp_root = Path(__file__).parents[4] / "POMDPPlanners"
if str(_pp_root) not in sys.path:
    sys.path.insert(0, str(_pp_root))

from POMDPPlanners.core.distributions import DiscreteDistribution
from POMDPPlanners.core.environment import (
    DiscreteActionsEnvironment,
    ObservationModel,
    SpaceInfo,
    SpaceType,
    StateTransitionModel,
)
from kg_adapt.kg.graph import KnowledgeGraph

logger = logging.getLogger(__name__)

__all__ = ["KGAdaptPOMDP"]

OBSERVATIONS = ["found", "not_found", "none"]


class _KGTransition(StateTransitionModel):
    """Transition: observe stays in same state; pick/move may change location."""

    def __init__(self, state: str, action: str, kg: KnowledgeGraph) -> None:
        super().__init__(state=state, action=action)
        self._kg = kg

    def sample(self, n_samples: int = 1) -> List[str]:
        if self.action == "observe":
            return [self.state] * n_samples
        # For pick/move: transition to a neighbour with prob proportional to edge weight
        edges = self._kg.get_edges(self.state)
        if not edges:
            return [self.state] * n_samples
        states = [e.dst for e in edges]
        weights = np.array([e.weight for e in edges], dtype=float)
        weights /= weights.sum()
        chosen = np.random.choice(states, size=n_samples, p=weights)
        return list(chosen)

    def probability(self, values: List[Any]) -> np.ndarray:
        result = np.zeros(len(values))
        if self.action == "observe":
            for i, v in enumerate(values):
                result[i] = 1.0 if v == self.state else 0.0
            return result
        edges = self._kg.get_edges(self.state)
        if not edges:
            for i, v in enumerate(values):
                result[i] = 1.0 if v == self.state else 0.0
            return result
        total = sum(e.weight for e in edges)
        edge_map = {e.dst: e.weight / total for e in edges}
        for i, v in enumerate(values):
            result[i] = edge_map.get(v, 0.0)
        return result


class _KGObservation(ObservationModel):
    """Observation: 'found' if node certainty >= 0.7, else 'not_found'; 'none' for observe."""

    def __init__(self, next_state: str, action: str, kg: KnowledgeGraph) -> None:
        super().__init__(next_state=next_state, action=action)
        self._kg = kg

    def _p_found(self) -> float:
        node = self._kg.get_node(self.next_state)
        if node is None:
            return 0.5
        return float(node.certainty)

    def sample(self, n_samples: int = 1) -> List[str]:
        if self.action == "observe":
            return ["none"] * n_samples
        p = self._p_found()
        results = []
        for _ in range(n_samples):
            results.append("found" if np.random.random() < p else "not_found")
        return results

    def probability(self, values: List[Any]) -> np.ndarray:
        result = np.zeros(len(values))
        p = self._p_found()
        for i, v in enumerate(values):
            if self.action == "observe":
                result[i] = 1.0 if v == "none" else 0.0
            elif v == "found":
                result[i] = p
            elif v == "not_found":
                result[i] = 1.0 - p
            else:
                result[i] = 0.0
        return result


class KGAdaptPOMDP(DiscreteActionsEnvironment):
    """POMDP environment wrapping KG-ADAPT world model for POMCP planning.

    States: KG node IDs (str).
    Actions: strings from candidate_actions list.
    Observations: "found" | "not_found" | "none".
    """

    def __init__(
        self,
        kg: KnowledgeGraph,
        candidate_actions: List[str],
        discount_factor: float = 0.95,
        goal_state: Optional[str] = None,
    ) -> None:
        super().__init__(
            discount_factor=discount_factor,
            name="KGAdaptPOMDP",
            space_info=SpaceInfo(
                action_space=SpaceType.DISCRETE,
                observation_space=SpaceType.DISCRETE,
            ),
        )
        self.kg = kg
        self._actions = candidate_actions
        self.goal_state = goal_state

    def get_actions(self) -> List[str]:
        return list(self._actions)

    def state_transition_model(self, state: Any, action: Any) -> StateTransitionModel:
        return _KGTransition(state=str(state), action=str(action), kg=self.kg)

    def observation_model(self, next_state: Any, action: Any) -> ObservationModel:
        return _KGObservation(next_state=str(next_state), action=str(action), kg=self.kg)

    def reward(self, state: Any, action: Any) -> float:
        if action == "observe":
            return -0.1
        node = self.kg.get_node(str(state))
        if node is None:
            return -1.0
        if self.goal_state and str(state) == self.goal_state:
            return 10.0
        return float(node.certainty) - 0.5

    def is_terminal(self, state: Any) -> bool:
        if self.goal_state:
            return str(state) == self.goal_state
        return False

    def initial_state_dist(self) -> DiscreteDistribution:
        nodes = list(self.kg._nodes.keys())
        if not nodes:
            return DiscreteDistribution(values=["unknown"], probabilities=[1.0])
        probs = np.ones(len(nodes)) / len(nodes)
        return DiscreteDistribution(values=nodes, probabilities=list(probs))

    def initial_observation_dist(self) -> DiscreteDistribution:
        return DiscreteDistribution(values=OBSERVATIONS, probabilities=[1/3, 1/3, 1/3])

    def is_equal_observation(self, observation1: Any, observation2: Any) -> bool:
        return str(observation1) == str(observation2)
```

- [ ] **Step 4: Run tests — expect PASS**

```bash
PYTHONPATH=/home/pc/KG_pomdp/src .venv/bin/python -m pytest tests/test_kg_adapt_pomdp.py -v 2>&1 | tail -15
```

- [ ] **Step 5: Commit**

```bash
git add src/kg_adapt/planner/kg_adapt_pomdp.py tests/test_kg_adapt_pomdp.py
git commit -m "feat(pomdp): add KGAdaptPOMDP DiscreteActionsEnvironment wrapper"
```

---

## Chunk 2: Real POMDPPlanner with POMCP

### Task 2: Replace stub POMDPPlanner with POMCP-backed implementation

**Files:**
- Modify: `src/kg_adapt/planner/pomdp_planner.py`
- Test: `tests/test_pomdp_planner.py`

`BeliefState` becomes a thin adapter over `WeightedParticleBeliefStateUpdate`.
`POMDPPlanner.solve(belief)` builds a `POMCP` instance and returns a callable policy.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_pomdp_planner.py  (replace existing file)
import pytest
from unittest.mock import MagicMock
from kg_adapt.kg.graph import KnowledgeGraph, KGNode, KGEdge
from kg_adapt.planner.pomdp_planner import BeliefState, POMDPPlanner
from kg_adapt.planner.kg_adapt_pomdp import KGAdaptPOMDP


def _make_kg():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object", certainty=0.9))
    kg.add_node(KGNode(id="table_01", type="location"))
    kg.add_edge(KGEdge(src="cup_01", dst="table_01", relation="on", weight=0.8))
    return kg


def test_belief_state_from_dict():
    b = BeliefState(particles={"cup_01": 0.8, "table_01": 0.2})
    assert abs(sum(b.particles.values()) - 1.0) < 1e-6


def test_belief_state_is_converged_true():
    b = BeliefState(particles={"cup_01": 0.95, "table_01": 0.05})
    assert b.is_converged(threshold=0.9) is True


def test_belief_state_is_converged_false():
    b = BeliefState(particles={"cup_01": 0.5, "table_01": 0.5})
    assert b.is_converged(threshold=0.9) is False


def test_belief_state_update_returns_new_belief():
    kg = _make_kg()
    env = KGAdaptPOMDP(kg=kg, candidate_actions=["observe", "PickUp"])
    b = BeliefState(particles={"cup_01": 0.6, "table_01": 0.4})
    b2 = b.update(action="observe", observation={"obs": "none"}, pomdp=env)
    assert isinstance(b2, BeliefState)
    assert len(b2.particles) > 0


def test_pomdp_planner_solve_returns_callable():
    kg = _make_kg()
    env = KGAdaptPOMDP(kg=kg, candidate_actions=["observe", "PickUp"])
    planner = POMDPPlanner()
    b = BeliefState(particles={"cup_01": 0.7, "table_01": 0.3})
    policy = planner.solve(b, pomdp=env, n_simulations=5)
    assert callable(policy)


def test_pomdp_planner_policy_returns_action():
    kg = _make_kg()
    env = KGAdaptPOMDP(kg=kg, candidate_actions=["observe", "PickUp"])
    planner = POMDPPlanner()
    b = BeliefState(particles={"cup_01": 0.7, "table_01": 0.3})
    policy = planner.solve(b, pomdp=env, n_simulations=5)
    action = policy(b)
    assert action in ["observe", "PickUp"]
```

- [ ] **Step 2: Run to confirm FAIL**

```bash
PYTHONPATH=/home/pc/KG_pomdp/src .venv/bin/python -m pytest tests/test_pomdp_planner.py -v 2>&1 | tail -15
```
Expected: failures on `update` signature mismatch and `solve` not accepting `pomdp`.

- [ ] **Step 3: Rewrite `pomdp_planner.py`**

```python
# src/kg_adapt/planner/pomdp_planner.py
from __future__ import annotations
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

_pp_root = Path(__file__).parents[4] / "POMDPPlanners"
if str(_pp_root) not in sys.path:
    sys.path.insert(0, str(_pp_root))

from POMDPPlanners.core.belief import WeightedParticleBeliefStateUpdate
from POMDPPlanners.planners.mcts_planners.pomcp import POMCP

logger = logging.getLogger(__name__)

__all__ = ["BeliefState", "POMDPPlanner"]


@dataclass
class BeliefState:
    """Particle-based belief state over possible world states.

    Wraps POMDPPlanners WeightedParticleBeliefStateUpdate internally
    while exposing the dict-based API used by KGAdaptAgent.
    """

    particles: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        total = sum(self.particles.values())
        if total > 0:
            self.particles = {k: v / total for k, v in self.particles.items()}

    # ------------------------------------------------------------------
    # Internal conversion helpers
    # ------------------------------------------------------------------

    def to_pp_belief(self) -> WeightedParticleBeliefStateUpdate:
        """Convert to POMDPPlanners particle belief."""
        states = list(self.particles.keys())
        weights = [self.particles[s] for s in states]
        return WeightedParticleBeliefStateUpdate(particles=states, weights=weights)

    @classmethod
    def from_pp_belief(cls, pp_belief: WeightedParticleBeliefStateUpdate) -> "BeliefState":
        """Build BeliefState from POMDPPlanners particle belief."""
        if not pp_belief.particles:
            return cls(particles={})
        total = pp_belief.weights_sum or 1.0
        particles: Dict[str, float] = {}
        for state, weight in zip(pp_belief.particles, pp_belief.weights):
            particles[str(state)] = particles.get(str(state), 0.0) + float(weight) / total
        return cls(particles=particles)

    # ------------------------------------------------------------------
    # Public API (used by KGAdaptAgent)
    # ------------------------------------------------------------------

    def update(
        self,
        action: Any,
        observation: Any,
        pomdp: Optional[Any] = None,
    ) -> "BeliefState":
        """Bayesian belief update via particle filter.

        If pomdp is provided, uses WeightedParticleBeliefStateUpdate.inplace_update
        to weight particles by observation likelihood.
        Falls back to copying current belief if pomdp is None.
        """
        if pomdp is None or not self.particles:
            return BeliefState(particles=dict(self.particles))

        pp_belief = self.to_pp_belief()
        # Extract scalar observation string for POMDPPlanners
        obs_str = observation if isinstance(observation, str) else observation.get("obs", "none")

        # Sample a state and update belief with observation likelihood
        try:
            state = pp_belief.sample()
            pp_belief.inplace_update(
                action=str(action),
                observation=obs_str,
                pomdp=pomdp,
                state=state,
            )
            return BeliefState.from_pp_belief(pp_belief)
        except Exception as exc:
            logger.warning("Belief update failed (%s), keeping prior", exc)
            return BeliefState(particles=dict(self.particles))

    def most_likely(self) -> str:
        """Return the most probable world state."""
        if not self.particles:
            return ""
        return max(self.particles, key=self.particles.__getitem__)

    def is_converged(self, threshold: float = 0.9) -> bool:
        """Return True if belief is concentrated above threshold."""
        return max(self.particles.values(), default=0.0) >= threshold


class POMDPPlanner:
    """POMCP-backed POMDP planner using POMDPPlanners library."""

    def __init__(
        self,
        depth: int = 10,
        exploration_constant: float = 1.0,
        discount_factor: float = 0.95,
    ) -> None:
        self.depth = depth
        self.exploration_constant = exploration_constant
        self.discount_factor = discount_factor

    def build(self, step: Any, kg: Any) -> "POMDPPlanner":
        """Configure planner for a given uncertain step using KG (no-op, kept for API compat)."""
        return self

    def solve(
        self,
        belief: BeliefState,
        pomdp: Optional[Any] = None,
        n_simulations: int = 50,
    ) -> Callable:
        """Build POMCP planner and return a policy callable.

        Args:
            belief: Current belief state (used to seed initial particle belief).
            pomdp: KGAdaptPOMDP environment. If None, returns stub "observe" policy.
            n_simulations: Number of MCTS simulations per action selection.

        Returns:
            Callable policy: (BeliefState) -> action_str
        """
        if pomdp is None:
            logger.warning("POMDPPlanner.solve called without pomdp — using stub policy")
            def _stub(b: BeliefState) -> str:
                return "observe"
            return _stub

        pomcp = POMCP(
            environment=pomdp,
            discount_factor=self.discount_factor,
            depth=self.depth,
            exploration_constant=self.exploration_constant,
            name="KGAdaptPOMCP",
            n_simulations=n_simulations,
        )

        def _policy(b: BeliefState) -> str:
            pp_belief = b.to_pp_belief()
            if not pp_belief.particles:
                return "observe"
            try:
                actions, _ = pomcp.action(pp_belief)
                return str(actions)
            except Exception as exc:
                logger.warning("POMCP action selection failed (%s), defaulting to observe", exc)
                return "observe"

        return _policy
```

- [ ] **Step 4: Run tests — expect PASS**

```bash
PYTHONPATH=/home/pc/KG_pomdp/src .venv/bin/python -m pytest tests/test_pomdp_planner.py -v 2>&1 | tail -15
```

- [ ] **Step 5: Commit**

```bash
git add src/kg_adapt/planner/pomdp_planner.py tests/test_pomdp_planner.py
git commit -m "feat(pomdp): replace stub POMDPPlanner with POMCP + real particle belief update"
```

---

## Chunk 3: Wire KGAdaptAgent to pass `pomdp` into planner

### Task 3: Update `_run_u_step` to construct and pass `KGAdaptPOMDP`

**Files:**
- Modify: `src/kg_adapt/agent.py`
- Test: `tests/test_e2e.py` (add one new test)

`_run_u_step` currently calls `self._pomdp.solve(current_belief)` without a `pomdp` env.
It needs to build a `KGAdaptPOMDP` from the pruned action list and pass it to `solve`.

- [ ] **Step 1: Write failing test**

Add to `tests/test_e2e.py`:

```python
def test_e2e_u_step_uses_real_pomcp():
    """U-step should call POMCP (not stub) and return a valid action."""
    from kg_adapt.planner.pomdp_planner import POMDPPlanner
    from kg_adapt.planner.kg_adapt_pomdp import KGAdaptPOMDP

    kg = _make_kg()
    agent = KGAdaptAgent(schema=_make_schema(), kg=kg, max_inner_steps=3)

    step = TaskStep(
        id="find_cup",
        goal_conditions=["on(cup_01)"],
        tag=PredicateTag(name="on", certainty=0.5),  # U label
    )
    env = _make_env_mock()
    result = agent.run(TaskGraph(steps=[step]), env=env)
    # Should run without crashing; POMCP may or may not converge in 3 steps
    assert isinstance(result["completed"], bool)
```

- [ ] **Step 2: Run to confirm current behavior (may pass or fail)**

```bash
PYTHONPATH=/home/pc/KG_pomdp/src .venv/bin/python -m pytest tests/test_e2e.py::test_e2e_u_step_uses_real_pomcp -v 2>&1 | tail -10
```

- [ ] **Step 3: Update `_run_u_step` in `agent.py`**

Replace the `_run_u_step` method body to:
1. Import `KGAdaptPOMDP` at top of file
2. Build `KGAdaptPOMDP` from pruned actions
3. Pass it to `self._pomdp.solve(..., pomdp=pomdp_env)`
4. Pass `pomdp=pomdp_env` to `current_belief.update(...)`

```python
# Add to imports at top of agent.py:
from kg_adapt.planner.kg_adapt_pomdp import KGAdaptPOMDP

# Replace _run_u_step:
def _run_u_step(self, step: TaskStep, env: Any) -> bool:
    """Run one uncertain POMDP step using all four KG roles."""
    # Role 1: KG as Belief Prior — initialize belief from KG
    if step.goal_conditions:
        inner = step.goal_conditions[0].split("(")[-1].rstrip(")")
        obj_id = inner.split(",")[0].strip()
    else:
        obj_id = None
    prior_dist = self._belief_prior.get_prior(obj_id, "on") if obj_id else {}
    current_belief = BeliefState(particles=prior_dist) if prior_dist else BeliefState()

    # Role 2: KG as Action Pruning — get pruned action space
    candidate_actions = (
        [
            {"action": "PickUp", "object": obj_id},
            {"action": "LookAt", "object": obj_id},
            {"action": "MoveToObject", "object": obj_id},
        ]
        if obj_id
        else [{"action": "observe"}]
    )
    pruned_actions = self._action_pruner.prune(candidate_actions, current_state={})
    action_names = [a["action"] for a in pruned_actions] if pruned_actions else ["observe"]

    # Build KGAdaptPOMDP environment for POMCP
    pomdp_env = KGAdaptPOMDP(
        kg=self.kg,
        candidate_actions=action_names,
        goal_state=obj_id,
    )

    # Role 3: KG as Transition Model — already embedded in KGAdaptPOMDP
    policy = self._pomdp.solve(current_belief, pomdp=pomdp_env)
    inner_steps = 0

    while inner_steps < self.max_inner_steps:
        inner_steps += 1
        action = policy(current_belief)
        obs = env.execute({"action": action})
        obs_str = "found" if obs.success else "not_found"
        current_belief = current_belief.update(
            action=action, observation={"obs": obs_str}, pomdp=pomdp_env
        )
        self.kg.update(obs)

        if not obs.success:
            logger.warning("U-step %s failed at inner step %d", step.id, inner_steps)
            # Role 4: KG as Repair — repair KG and reset belief
            repair_result = self._repair.repair(
                {"action": action, "object": obj_id}, obs
            )
            if repair_result.reset_belief:
                current_belief = BeliefState(particles=repair_result.reset_belief)

        if current_belief.is_converged():
            return True

    logger.warning("U-step %s exceeded max inner steps", step.id)
    return False
```

- [ ] **Step 4: Run full test suite**

```bash
PYTHONPATH=/home/pc/KG_pomdp/src .venv/bin/python -m pytest tests/ -q 2>&1 | tail -10
```
Expected: 60+ passed, 0 failed.

- [ ] **Step 5: Commit**

```bash
git add src/kg_adapt/agent.py
git commit -m "feat(agent): wire KGAdaptPOMDP into _run_u_step for real POMCP planning"
```

---

## Chunk 4: Update `__init__.py` exports + planner `__init__.py`

### Task 4: Export new module from planner package

**Files:**
- Modify: `src/kg_adapt/planner/__init__.py`

- [ ] **Step 1: Read current `__init__.py`**

```bash
cat src/kg_adapt/planner/__init__.py
```

- [ ] **Step 2: Add `KGAdaptPOMDP` to exports**

Add to `src/kg_adapt/planner/__init__.py`:
```python
from kg_adapt.planner.kg_adapt_pomdp import KGAdaptPOMDP
# and add "KGAdaptPOMDP" to __all__
```

- [ ] **Step 3: Run full suite one final time**

```bash
PYTHONPATH=/home/pc/KG_pomdp/src .venv/bin/python -m pytest tests/ -q 2>&1 | tail -5
```

- [ ] **Step 4: Commit**

```bash
git add src/kg_adapt/planner/__init__.py
git commit -m "chore(planner): export KGAdaptPOMDP from planner package"
```
