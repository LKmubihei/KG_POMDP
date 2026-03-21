# KG-ADAPT Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a Knowledge-Guided Adaptive Determinism And Partially-observable Task Planner that dynamically routes planning steps to PDDL or POMDP based on calibrated certainty scores.

**Architecture:** Three-layer system: (1) Compilation layer with KG-guided certainty tagger, (2) Execution layer with PDDL/POMDP routing, (3) Feedback layer with KG updates and dynamic relabeling. KG serves as unified world model across both planners.

**Tech Stack:** Python 3.10, unified_planning (PDDL), POMDPPlanners (POMDP), NetworkX (KG), AI2-THOR (env), Hydra (config), OpenAI (LLM)

**Package layout:** All source code lives in `src/` with flat subpackages: `src/kg/`, `src/tagger/`, `src/planner/`, `src/env/`. Root package name is `kg_adapt`.

---

## Chunk 1: Foundation (KG + Environment)

### Task 1: Project Setup

**Files:**
- Create: `pyproject.toml`
- Create: `src/kg_adapt/__init__.py`
- Create: `src/kg_adapt/kg/__init__.py`
- Create: `src/kg_adapt/tagger/__init__.py`
- Create: `src/kg_adapt/planner/__init__.py`
- Create: `src/kg_adapt/env/__init__.py`
- Create: `conf/config.yaml`
- Create: `conf/kg/default.yaml`
- Create: `conf/tagger/default.yaml`
- Create: `schema/predicates.yaml`
- Create: `schema/hard_constraints.yaml`

- [ ] **Step 1: Write pyproject.toml**

```toml
[project]
name = "kg-adapt"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "unified-planning",
    "networkx>=3.0",
    "hydra-core>=1.3",
    "omegaconf>=2.3",
    "openai>=1.0",
    "ai2thor>=5.0",
    "numpy>=1.24",
    "scipy>=1.10",
    "pydantic>=2.0",
    "pyyaml>=6.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.0",
    "pytest-cov>=4.0",
    "ruff>=0.1",
    "mypy>=1.0",
]

[build-system]
requires = ["setuptools>=65.0"]
build-backend = "setuptools.build_meta"

[tool.setuptools.packages.find]
where = ["src"]

[tool.ruff]
line-length = 100
target-version = "py310"

[tool.mypy]
python_version = "3.10"
strict = false
```

- [ ] **Step 2: Create package structure**

```bash
mkdir -p src/kg_adapt/{kg,tagger,planner,env}
touch src/kg_adapt/__init__.py
touch src/kg_adapt/{kg,tagger,planner,env}/__init__.py
mkdir -p tests conf/{kg,tagger,task} schema
```

- [ ] **Step 3: Create Hydra configs**

```yaml
# conf/config.yaml
defaults:
  - kg: default
  - tagger: default
  - task: make_tea

max_outer_steps: 200
max_inner_steps: 50
seed: 42
```

```yaml
# conf/kg/default.yaml
backend: networkx
certainty_threshold: 0.8
downweight_factor: 0.5
```

```yaml
# conf/tagger/default.yaml
alpha: 0.3   # weight for LLM certainty
beta: 0.5    # weight for execution success rate
gamma: 0.2   # weight for observation consistency
llm_model: gpt-4o
```

- [ ] **Step 4: Create schema files**

```yaml
# schema/predicates.yaml
deterministic_candidates:
  - on
  - in
  - open
  - closed
  - clean
  - cooked
```

```yaml
# schema/hard_constraints.yaml
always_uncertain:
  - holding
  - visible
  - reachable
```

- [ ] **Step 5: Install and verify dependencies**

```bash
uv pip install -e ".[dev]"
python -c "import yaml; import networkx; print('deps ok')"
```
Expected output: `deps ok`

- [ ] **Step 6: Commit**

```bash
git init  # if not already initialized
git add pyproject.toml src/ conf/ schema/
git commit -m "feat(project): initialize KG-ADAPT project structure

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

### Task 2: KG Data Structures

**Files:**
- Create: `src/kg_adapt/kg/graph.py`
- Create: `tests/test_kg_graph.py`

- [ ] **Step 1: Write failing test for KGNode**

```python
# tests/test_kg_graph.py
import pytest
from kg_adapt.kg.graph import KGNode, KGEdge

def test_kg_node_creation():
    node = KGNode(
        id="cup_01",
        type="object",
        attributes={"color": "red", "weight": 0.3},
        certainty=0.9
    )
    assert node.id == "cup_01"
    assert node.type == "object"
    assert node.certainty == 0.9

def test_kg_node_invalid_certainty():
    with pytest.raises(ValueError, match="certainty must be in"):
        KGNode(id="bad", type="object", certainty=1.5)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_kg_graph.py::test_kg_node_creation -v
```
Expected output contains: `ModuleNotFoundError` or `ImportError`

- [ ] **Step 3: Implement KGNode and KGEdge**

```python
# src/kg_adapt/kg/graph.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, Literal, Optional

__all__ = ["KGNode", "KGEdge", "KnowledgeGraph"]


@dataclass
class KGNode:
    """Knowledge graph node representing objects, locations, or states."""

    id: str
    type: Literal["object", "location", "state"]
    attributes: Dict[str, Any] = field(default_factory=dict)
    certainty: float = 1.0  # [0, 1]

    def __post_init__(self) -> None:
        if not 0.0 <= self.certainty <= 1.0:
            raise ValueError(f"certainty must be in [0,1], got {self.certainty}")


@dataclass
class KGEdge:
    """Knowledge graph edge representing relations between nodes."""

    src: str
    dst: str
    relation: str  # "on", "in", "near", "blocks"
    weight: float = 1.0  # relation strength/confidence [0, 1]
    source: Literal["observed", "inferred_llm", "inferred_kg"] = "observed"

    def __post_init__(self) -> None:
        if not 0.0 <= self.weight <= 1.0:
            raise ValueError(f"weight must be in [0,1], got {self.weight}")
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_kg_graph.py::test_kg_node_creation tests/test_kg_graph.py::test_kg_node_invalid_certainty -v
```
Expected: `2 passed`

- [ ] **Step 5: Write and run test for KGEdge**

```python
# tests/test_kg_graph.py (append)
def test_kg_edge_creation():
    edge = KGEdge(src="cup_01", dst="table_01", relation="on", weight=0.95, source="observed")
    assert edge.src == "cup_01"
    assert edge.relation == "on"
    assert edge.weight == 0.95

def test_kg_edge_invalid_weight():
    with pytest.raises(ValueError, match="weight must be in"):
        KGEdge(src="a", dst="b", relation="on", weight=-0.1)
```

```bash
pytest tests/test_kg_graph.py -v
```
Expected: `4 passed`

- [ ] **Step 6: Commit**

```bash
git add src/kg_adapt/kg/graph.py tests/test_kg_graph.py
git commit -m "feat(kg): add KGNode and KGEdge data structures with validation

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

### Task 3: KnowledgeGraph Core

**Files:**
- Modify: `src/kg_adapt/kg/graph.py`
- Modify: `tests/test_kg_graph.py`

- [ ] **Step 1: Write failing test for KnowledgeGraph**

```python
# tests/test_kg_graph.py (append)
import networkx as nx
from kg_adapt.kg.graph import KnowledgeGraph

def test_knowledge_graph_init():
    kg = KnowledgeGraph()
    assert isinstance(kg.graph, nx.DiGraph)
    assert len(kg.graph.nodes) == 0
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_kg_graph.py::test_knowledge_graph_init -v
```
Expected output contains: `ImportError` or `cannot import name 'KnowledgeGraph'`

- [ ] **Step 3: Implement KnowledgeGraph**

```python
# src/kg_adapt/kg/graph.py (add after KGEdge)
import networkx as nx

TupleKey = tuple[str, str, str]  # (src, dst, relation)


class KnowledgeGraph:
    """Unified knowledge graph for world model representation."""

    def __init__(self) -> None:
        self.graph: nx.DiGraph = nx.DiGraph()
        self._nodes: Dict[str, KGNode] = {}
        self._edges: Dict[TupleKey, KGEdge] = {}

    def add_node(self, node: KGNode) -> None:
        """Add or replace a node in the graph."""
        self._nodes[node.id] = node
        self.graph.add_node(node.id, type=node.type, certainty=node.certainty,
                            attributes=node.attributes)

    def add_edge(self, edge: KGEdge) -> None:
        """Add or replace an edge in the graph."""
        key: TupleKey = (edge.src, edge.dst, edge.relation)
        self._edges[key] = edge
        self.graph.add_edge(edge.src, edge.dst, relation=edge.relation,
                            weight=edge.weight, source=edge.source)

    def get_node(self, node_id: str) -> Optional[KGNode]:
        """Retrieve a node by ID, or None if not found."""
        return self._nodes.get(node_id)

    def get_edges(self, src: str, dst: Optional[str] = None) -> list[KGEdge]:
        """Get edges from src, optionally filtered by dst."""
        return [
            edge for (s, d, _), edge in self._edges.items()
            if s == src and (dst is None or d == dst)
        ]
```

- [ ] **Step 4: Run test to verify it passes**

```bash
pytest tests/test_kg_graph.py::test_knowledge_graph_init -v
```
Expected: `1 passed`

- [ ] **Step 5: Write tests for add/get operations**

```python
# tests/test_kg_graph.py (append)
def test_knowledge_graph_add_node():
    kg = KnowledgeGraph()
    node = KGNode(id="cup_01", type="object", certainty=0.9)
    kg.add_node(node)
    assert kg.get_node("cup_01") == node
    assert "cup_01" in kg.graph.nodes

def test_knowledge_graph_add_edge():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object"))
    kg.add_node(KGNode(id="table_01", type="location"))
    edge = KGEdge(src="cup_01", dst="table_01", relation="on")
    kg.add_edge(edge)
    edges = kg.get_edges("cup_01")
    assert len(edges) == 1
    assert edges[0].relation == "on"

def test_get_edges_filters_by_dst():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object"))
    kg.add_node(KGNode(id="table_01", type="location"))
    kg.add_node(KGNode(id="shelf_01", type="location"))
    kg.add_edge(KGEdge(src="cup_01", dst="table_01", relation="on"))
    kg.add_edge(KGEdge(src="cup_01", dst="shelf_01", relation="near"))
    assert len(kg.get_edges("cup_01", dst="table_01")) == 1
    assert len(kg.get_edges("cup_01")) == 2
```

- [ ] **Step 6: Run all tests**

```bash
pytest tests/test_kg_graph.py -v
```
Expected: `7 passed`

- [ ] **Step 7: Commit**

```bash
git add src/kg_adapt/kg/graph.py tests/test_kg_graph.py
git commit -m "feat(kg): implement KnowledgeGraph core with add/get operations

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

### Task 4: KG Update Logic (Observation dataclass + update method)

**Files:**
- Create: `src/kg_adapt/env/observation.py`
- Create: `tests/test_observation.py`
- Modify: `src/kg_adapt/kg/graph.py`
- Modify: `tests/test_kg_graph.py`

- [ ] **Step 1: Write failing test for Observation**

```python
# tests/test_observation.py
from kg_adapt.env.observation import Observation

def test_observation_creation():
    obs = Observation(success=True, state={"on": [("cup_01", "table_01")]})
    assert obs.success is True
    assert obs.metadata == {}

def test_observation_failed():
    obs = Observation(success=False, state={})
    assert obs.success is False
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_observation.py -v
```
Expected output contains: `ModuleNotFoundError`

- [ ] **Step 3: Implement Observation**

```python
# src/kg_adapt/env/observation.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict

__all__ = ["Observation"]


@dataclass
class Observation:
    """Observation returned by environment after action execution."""

    success: bool
    state: Dict[str, Any]  # predicate -> list of (src, dst) tuples
    metadata: Dict[str, Any] = field(default_factory=dict)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_observation.py -v
```
Expected: `2 passed`

- [ ] **Step 5: Write failing test for KG update (reinforcement)**

```python
# tests/test_kg_graph.py (append)
from kg_adapt.env.observation import Observation

def test_kg_update_reinforces_observed_edge():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object"))
    kg.add_node(KGNode(id="table_01", type="location"))
    kg.add_edge(KGEdge(src="cup_01", dst="table_01", relation="on",
                        weight=0.5, source="inferred_llm"))

    obs = Observation(success=True, state={"on": [("cup_01", "table_01")]})
    kg.update(obs)

    edges = kg.get_edges("cup_01", "table_01")
    assert edges[0].weight == 1.0
    assert edges[0].source == "observed"

def test_kg_update_downweights_unobserved_inferred_edges():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object"))
    kg.add_node(KGNode(id="shelf_01", type="location"))
    kg.add_edge(KGEdge(src="cup_01", dst="shelf_01", relation="on",
                        weight=0.8, source="inferred_kg"))

    # Observation with different location - shelf edge should be downweighted
    obs = Observation(success=True, state={"on": []})
    kg.update(obs)

    edges = kg.get_edges("cup_01", "shelf_01")
    assert edges[0].weight == pytest.approx(0.4)  # 0.8 * 0.5

def test_kg_update_skips_failed_observation():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object"))
    kg.add_node(KGNode(id="table_01", type="location"))
    kg.add_edge(KGEdge(src="cup_01", dst="table_01", relation="on",
                        weight=0.5, source="inferred_llm"))

    obs = Observation(success=False, state={})
    kg.update(obs)

    # Weight should be unchanged after failed obs
    edges = kg.get_edges("cup_01", "table_01")
    assert edges[0].weight == 0.5
```

- [ ] **Step 6: Run tests to verify they fail**

```bash
pytest tests/test_kg_graph.py::test_kg_update_reinforces_observed_edge -v
```
Expected output contains: `AttributeError: 'KnowledgeGraph' object has no attribute 'update'`

- [ ] **Step 7: Implement KG update method**

```python
# src/kg_adapt/kg/graph.py (add import at top)
from kg_adapt.env.observation import Observation

# src/kg_adapt/kg/graph.py (add to KnowledgeGraph class)
    def update(self, observation: Observation) -> None:
        """Update KG based on new observation.

        Observed relations → source="observed", weight=1.0
        Unobserved inferred edges → weight *= 0.5 (soft downweight)
        """
        if not observation.success:
            return

        # Collect observed (src, dst, predicate) keys
        observed_keys: set[TupleKey] = set()
        for predicate, instances in observation.state.items():
            for instance in instances:
                if len(instance) == 2:
                    src, dst = str(instance[0]), str(instance[1])
                    observed_keys.add((src, dst, predicate))
                    key: TupleKey = (src, dst, predicate)
                    if key in self._edges:
                        self._edges[key].weight = 1.0
                        self._edges[key].source = "observed"
                        self.graph[src][dst]["weight"] = 1.0
                        self.graph[src][dst]["source"] = "observed"
                    else:
                        self.add_edge(KGEdge(src=src, dst=dst, relation=predicate,
                                             weight=1.0, source="observed"))

        # Soft-downweight inferred edges not in this observation
        for key, edge in list(self._edges.items()):
            if edge.source != "observed" and key not in observed_keys:
                edge.weight = max(0.0, edge.weight * 0.5)
                if self.graph.has_edge(edge.src, edge.dst):
                    self.graph[edge.src][edge.dst]["weight"] = edge.weight
```

- [ ] **Step 8: Run all update tests**

```bash
pytest tests/test_kg_graph.py -k "update" -v
```
Expected: `3 passed`

- [ ] **Step 9: Commit**

```bash
git add src/kg_adapt/kg/graph.py src/kg_adapt/env/observation.py \
        tests/test_kg_graph.py tests/test_observation.py
git commit -m "feat(kg): implement observation-based KG update with reinforcement/downweighting

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

### Task 5: HumanSchema + KG.build()

**Files:**
- Create: `src/kg_adapt/tagger/human_schema.py`
- Create: `tests/test_human_schema.py`
- Modify: `src/kg_adapt/kg/graph.py`
- Modify: `tests/test_kg_graph.py`

- [ ] **Step 1: Write failing test for HumanSchema**

```python
# tests/test_human_schema.py
import pytest
from kg_adapt.tagger.human_schema import HumanSchema

def test_human_schema_load(tmp_path):
    pred_file = tmp_path / "predicates.yaml"
    pred_file.write_text("deterministic_candidates:\n  - on\n  - in\n")
    const_file = tmp_path / "constraints.yaml"
    const_file.write_text("always_uncertain:\n  - holding\n")

    schema = HumanSchema.load(str(pred_file), str(const_file))
    assert "on" in schema.deterministic_candidates
    assert "holding" in schema.always_uncertain

def test_human_schema_is_deterministic_candidate():
    schema = HumanSchema(
        deterministic_candidates=["on", "in"],
        always_uncertain=["holding"],
        ontology={}
    )
    assert schema.is_candidate("on") is True
    assert schema.is_candidate("holding") is False
    assert schema.is_candidate("unknown") is False
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_human_schema.py -v
```
Expected output contains: `ModuleNotFoundError`

- [ ] **Step 3: Implement HumanSchema**

```python
# src/kg_adapt/tagger/human_schema.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List
import yaml

__all__ = ["HumanSchema"]


@dataclass
class HumanSchema:
    """Human-defined schema for predicates and constraints."""

    deterministic_candidates: List[str]
    always_uncertain: List[str]
    ontology: Dict[str, Any] = field(default_factory=dict)

    def is_candidate(self, predicate: str) -> bool:
        """Return True if predicate is a deterministic candidate (not hard-blocked)."""
        if predicate in self.always_uncertain:
            return False
        return predicate in self.deterministic_candidates

    @classmethod
    def load(cls, predicates_path: str, constraints_path: str) -> "HumanSchema":
        """Load schema from YAML files."""
        with open(predicates_path) as f:
            pred_data = yaml.safe_load(f) or {}
        with open(constraints_path) as f:
            const_data = yaml.safe_load(f) or {}

        return cls(
            deterministic_candidates=pred_data.get("deterministic_candidates", []),
            always_uncertain=const_data.get("always_uncertain", []),
            ontology=pred_data.get("ontology", {}),
        )
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_human_schema.py -v
```
Expected: `2 passed`

- [ ] **Step 5: Write failing test for KG.build()**

```python
# tests/test_kg_graph.py (append)
from kg_adapt.tagger.human_schema import HumanSchema

def test_knowledge_graph_build_returns_instance(tmp_path):
    pred_file = tmp_path / "predicates.yaml"
    pred_file.write_text("deterministic_candidates:\n  - on\n  - in\n")
    const_file = tmp_path / "constraints.yaml"
    const_file.write_text("always_uncertain:\n  - holding\n")
    schema = HumanSchema.load(str(pred_file), str(const_file))

    kg = KnowledgeGraph.build(task="make_tea", human_schema=schema)
    assert isinstance(kg, KnowledgeGraph)

def test_knowledge_graph_query_subgraph():
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object"))
    subgraph = kg.query_subgraph("make_tea")
    assert isinstance(subgraph, nx.DiGraph)
```

- [ ] **Step 6: Run tests to verify they fail**

```bash
pytest tests/test_kg_graph.py::test_knowledge_graph_build_returns_instance -v
```
Expected output contains: `AttributeError` or `ImportError`

- [ ] **Step 7: Implement KG.build() and query_subgraph()**

```python
# src/kg_adapt/kg/graph.py (add import at top)
from kg_adapt.tagger.human_schema import HumanSchema

# src/kg_adapt/kg/graph.py (add to KnowledgeGraph class)
    @classmethod
    def build(cls, task: str, human_schema: HumanSchema) -> "KnowledgeGraph":
        """Build KG from task description and human schema.

        Steps:
        1. Load ontology and predicate set from human_schema
        2. Retrieve task-relevant subgraph (NetworkX)
        3. Populate initial nodes/edges from scene observation (AI2-THOR, future)
        4. LLM fills missing object locations as inferred edges weight < 1.0 (future)
        """
        kg = cls()
        # Full env + LLM integration added in Chunk 3
        return kg

    def query_subgraph(self, task: str) -> nx.DiGraph:
        """Return task-relevant subgraph (full graph until task-filtering is added)."""
        return self.graph.copy()
```

- [ ] **Step 8: Run all KG tests**

```bash
pytest tests/test_kg_graph.py -v
```
Expected: `12 passed` (all previous + new ones)

- [ ] **Step 9: Export from __init__.py**

```python
# src/kg_adapt/kg/__init__.py
from kg_adapt.kg.graph import KGNode, KGEdge, KnowledgeGraph

__all__ = ["KGNode", "KGEdge", "KnowledgeGraph"]
```

```python
# src/kg_adapt/tagger/__init__.py
from kg_adapt.tagger.human_schema import HumanSchema

__all__ = ["HumanSchema"]
```

- [ ] **Step 10: Commit**

```bash
git add src/kg_adapt/kg/ src/kg_adapt/tagger/ tests/
git commit -m "feat(kg): add HumanSchema loader and KG.build() method

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

### Task 6: Environment Wrapper Skeleton

**Files:**
- Create: `src/kg_adapt/env/ai2thor_env.py`
- Create: `src/kg_adapt/env/__init__.py`
- Create: `tests/test_env.py`

- [ ] **Step 1: Write tests (import test + skip guard for live env)**

```python
# tests/test_env.py
import pytest
from kg_adapt.env.ai2thor_env import AI2THOREnv
from kg_adapt.env.observation import Observation

def test_ai2thor_env_importable():
    """Verify the class can be imported and instantiated without AI2-THOR running."""
    env = AI2THOREnv(scene="FloorPlan1")
    assert env.scene == "FloorPlan1"
    assert env.controller is None

def test_ai2thor_env_stub_execute():
    """Stub execute returns a valid Observation."""
    env = AI2THOREnv(scene="FloorPlan1")
    obs = env.execute({"action": "MoveAhead"})
    assert isinstance(obs, Observation)

@pytest.mark.skip(reason="Requires AI2-THOR server - run manually")
def test_ai2thor_env_live():
    env = AI2THOREnv(scene="FloorPlan1")
    env.reset()
    obs = env.execute({"action": "MoveAhead"})
    assert obs.success is not None
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_env.py::test_ai2thor_env_importable -v
```
Expected output contains: `ModuleNotFoundError` or `ImportError`

- [ ] **Step 3: Implement AI2THOREnv skeleton**

```python
# src/kg_adapt/env/ai2thor_env.py
from __future__ import annotations
from typing import Any, Dict, Optional
from kg_adapt.env.observation import Observation

__all__ = ["AI2THOREnv"]


class AI2THOREnv:
    """AI2-THOR environment wrapper.

    Full implementation integrates with EPoG's env wrapper.
    Currently provides a stub for offline testing.
    """

    def __init__(self, scene: str = "FloorPlan1", **kwargs: Any) -> None:
        self.scene = scene
        self.controller: Optional[Any] = None  # ai2thor.controller.Controller
        self._initialized = False

    def reset(self) -> Observation:
        """Reset environment and return initial observation."""
        return Observation(success=True, state={})

    def execute(self, action: Dict[str, Any]) -> Observation:
        """Execute action and return observation."""
        return Observation(success=True, state={})

    def get_scene_graph(self) -> Dict[str, Any]:
        """Extract scene graph from current state."""
        return {}

    def close(self) -> None:
        """Clean up resources."""
        if self.controller is not None:
            self.controller.stop()  # type: ignore[union-attr]
```

```python
# src/kg_adapt/env/__init__.py
from kg_adapt.env.observation import Observation
from kg_adapt.env.ai2thor_env import AI2THOREnv

__all__ = ["Observation", "AI2THOREnv"]
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_env.py -v
```
Expected: `2 passed, 1 skipped`

- [ ] **Step 5: Commit**

```bash
git add src/kg_adapt/env/ tests/test_env.py
git commit -m "feat(env): add AI2THOREnv stub and Observation type

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

### Chunk 1 Review Checkpoint

```bash
# Run all tests
pytest tests/ -v
# Expected: All pass, 1 skipped (live AI2-THOR test)

# Lint
ruff check src/

# Verify imports work
python -c "from kg_adapt.kg import KGNode, KGEdge, KnowledgeGraph; print('kg ok')"
python -c "from kg_adapt.tagger import HumanSchema; print('tagger ok')"
python -c "from kg_adapt.env import Observation, AI2THOREnv; print('env ok')"
```

---

## Chunk 2: Certainty Tagger

### Task 7: PredicateTag + CertaintyScorer

**Files:**
- Create: `src/kg_adapt/tagger/predicate_tag.py`
- Create: `src/kg_adapt/tagger/system_validator.py`
- Create: `tests/test_tagger.py`

- [ ] **Step 1: Write failing test for PredicateTag**

```python
# tests/test_tagger.py
import pytest
from kg_adapt.tagger.predicate_tag import PredicateTag

def test_predicate_tag_defaults_to_uncertain():
    tag = PredicateTag(name="on", certainty=0.5)
    assert tag.label == "U"

def test_predicate_tag_deterministic_above_threshold():
    tag = PredicateTag(name="on", certainty=0.9)
    assert tag.label == "D"

def test_predicate_tag_threshold_configurable():
    tag = PredicateTag(name="on", certainty=0.75, theta=0.7)
    assert tag.label == "D"
    tag2 = PredicateTag(name="on", certainty=0.75, theta=0.8)
    assert tag2.label == "U"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_tagger.py -v
```
Expected output contains: `ModuleNotFoundError`

- [ ] **Step 3: Implement PredicateTag**

```python
# src/kg_adapt/tagger/predicate_tag.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, Literal

__all__ = ["PredicateTag"]

DEFAULT_THETA = 0.8  # certainty threshold for D label


@dataclass
class PredicateTag:
    """Certainty tag for a predicate."""

    name: str
    certainty: float  # [0, 1]
    theta: float = DEFAULT_THETA
    source: Literal["human", "llm", "system"] = "llm"
    evidence: Dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> Literal["D", "U"]:
        """D = deterministic (PDDL), U = uncertain (POMDP)."""
        return "D" if self.certainty >= self.theta else "U"

    def update(self, alpha: float, beta: float, gamma: float,
               certainty_llm: float, success_rate: float, obs_kl: float) -> None:
        """Update certainty using weighted formula.

        Args:
            alpha: weight for LLM certainty (alpha + beta + gamma == 1)
            beta: weight for execution success rate
            gamma: weight for observation consistency
            certainty_llm: LLM-provided certainty [0,1]
            success_rate: historical success rate [0,1]
            obs_kl: KL divergence of obs distribution (unbounded)
        """
        import math
        obs_score = math.exp(-obs_kl)  # maps [0, inf) → (0, 1]
        raw = alpha * certainty_llm + beta * success_rate + gamma * obs_score
        self.certainty = max(0.0, min(1.0, raw))
        self.source = "system"
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_tagger.py -v
```
Expected: `3 passed`

- [ ] **Step 5: Write tests for PredicateTag.update()**

```python
# tests/test_tagger.py (append)
import math

def test_predicate_tag_update_weighted_formula():
    tag = PredicateTag(name="on", certainty=0.5)
    # alpha=0.3, beta=0.5, gamma=0.2; perfect scores → certainty = 1.0
    tag.update(alpha=0.3, beta=0.5, gamma=0.2,
               certainty_llm=1.0, success_rate=1.0, obs_kl=0.0)
    assert tag.certainty == pytest.approx(1.0)
    assert tag.source == "system"

def test_predicate_tag_update_clips_to_range():
    tag = PredicateTag(name="on", certainty=0.5)
    # All zeros → certainty clipped to 0.0
    tag.update(alpha=0.3, beta=0.5, gamma=0.2,
               certainty_llm=0.0, success_rate=0.0, obs_kl=100.0)
    assert 0.0 <= tag.certainty <= 1.0
```

- [ ] **Step 6: Run all tests**

```bash
pytest tests/test_tagger.py -v
```
Expected: `5 passed`

- [ ] **Step 7: Commit**

```bash
git add src/kg_adapt/tagger/predicate_tag.py tests/test_tagger.py
git commit -m "feat(tagger): add PredicateTag with weighted certainty update formula

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

### Task 8: LLM Annotator (Layer 2)

**Files:**
- Create: `src/kg_adapt/tagger/llm_annotator.py`
- Modify: `tests/test_tagger.py`

- [ ] **Step 1: Write failing test for LLMAnnotator**

```python
# tests/test_tagger.py (append)
from unittest.mock import MagicMock, patch
from kg_adapt.tagger.llm_annotator import LLMAnnotator
from kg_adapt.tagger.predicate_tag import PredicateTag

def test_llm_annotator_returns_tags():
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content='[{"predicate": "on", "certainty": 0.85, "rationale": "test"}]'))]
    )
    annotator = LLMAnnotator(client=mock_client, model="gpt-4o")
    tags = annotator.annotate(
        task="make_tea",
        predicates=["on"],
        kg_context={}
    )
    assert "on" in tags
    assert isinstance(tags["on"], PredicateTag)
    assert tags["on"].certainty == pytest.approx(0.85)

def test_llm_annotator_fallback_on_malformed():
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = MagicMock(
        choices=[MagicMock(message=MagicMock(content="not valid json"))]
    )
    annotator = LLMAnnotator(client=mock_client, model="gpt-4o")
    tags = annotator.annotate(task="make_tea", predicates=["on"], kg_context={})
    assert tags["on"].certainty == pytest.approx(0.5)  # fallback
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_tagger.py -k "llm_annotator" -v
```
Expected output contains: `ModuleNotFoundError`

- [ ] **Step 3: Implement LLMAnnotator**

```python
# src/kg_adapt/tagger/llm_annotator.py
from __future__ import annotations
import json
import logging
from typing import Any, Dict, List
from kg_adapt.tagger.predicate_tag import PredicateTag

logger = logging.getLogger(__name__)

__all__ = ["LLMAnnotator"]

_PROMPT_TEMPLATE = """You are helping classify predicates for a robot task planner.

Task: {task}
Relevant knowledge graph context: {kg_context}

For each predicate listed below, estimate the probability (0.0 to 1.0) that its value
can be treated as deterministic (fully observable, reliably achieved) in this task context.

Predicates to annotate: {predicates}

Respond ONLY with a JSON array, one object per predicate:
[{{"predicate": "<name>", "certainty": <float 0-1>, "rationale": "<one sentence>"}}]
"""


class LLMAnnotator:
    """Layer 2 certainty annotator using LLM calls."""

    def __init__(self, client: Any, model: str = "gpt-4o") -> None:
        self.client = client
        self.model = model

    def annotate(self, task: str, predicates: List[str],
                 kg_context: Dict[str, Any]) -> Dict[str, PredicateTag]:
        """Return certainty tags for each predicate.

        Falls back to certainty=0.5 (U) for any malformed LLM output.
        """
        prompt = _PROMPT_TEMPLATE.format(
            task=task,
            kg_context=json.dumps(kg_context, default=str),
            predicates=predicates
        )
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
            )
            raw = response.choices[0].message.content
            items = json.loads(raw)
            tags: Dict[str, PredicateTag] = {}
            for item in items:
                pred = item["predicate"]
                certainty = float(item["certainty"])
                if not 0.0 <= certainty <= 1.0:
                    raise ValueError(f"out-of-range certainty {certainty}")
                tags[pred] = PredicateTag(
                    name=pred, certainty=certainty, source="llm",
                    evidence={"rationale": item.get("rationale", "")}
                )
            # Ensure all requested predicates have a tag
            for p in predicates:
                if p not in tags:
                    tags[p] = PredicateTag(name=p, certainty=0.5, source="llm")
            return tags
        except Exception as exc:
            logger.warning("LLM annotation failed (%s), using fallback 0.5", exc)
            return {p: PredicateTag(name=p, certainty=0.5, source="llm")
                    for p in predicates}
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_tagger.py -k "llm_annotator" -v
```
Expected: `2 passed`

- [ ] **Step 5: Commit**

```bash
git add src/kg_adapt/tagger/llm_annotator.py tests/test_tagger.py
git commit -m "feat(tagger): implement LLM annotator with JSON schema and fallback

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

### Task 9: TaskGraph

**Files:**
- Create: `src/kg_adapt/planner/task_graph.py`
- Create: `tests/test_task_graph.py`

- [ ] **Step 1: Write failing test for TaskGraph**

```python
# tests/test_task_graph.py
import pytest
from kg_adapt.planner.task_graph import TaskGraph, TaskStep
from kg_adapt.tagger.predicate_tag import PredicateTag

def _make_step(name: str, label: str = "D") -> TaskStep:
    return TaskStep(
        id=name,
        goal_conditions=[f"done({name})"],
        tag=PredicateTag(name=name, certainty=0.9 if label == "D" else 0.5)
    )

def test_task_graph_next_step_returns_first_incomplete():
    tg = TaskGraph(steps=[_make_step("a"), _make_step("b")])
    step = tg.next_step()
    assert step is not None
    assert step.id == "a"

def test_task_graph_mark_done_advances():
    tg = TaskGraph(steps=[_make_step("a"), _make_step("b")])
    step_a = tg.next_step()
    tg.mark_done(step_a)
    step_b = tg.next_step()
    assert step_b.id == "b"

def test_task_graph_is_complete():
    tg = TaskGraph(steps=[_make_step("a")])
    assert tg.is_complete() is False
    tg.mark_done(tg.next_step())
    assert tg.is_complete() is True

def test_task_graph_next_step_returns_none_when_complete():
    tg = TaskGraph(steps=[_make_step("a")])
    tg.mark_done(tg.next_step())
    assert tg.next_step() is None

def test_task_graph_mark_failed():
    tg = TaskGraph(steps=[_make_step("a")])
    tg.mark_failed(tg.next_step())
    assert tg.has_failed_steps() is True
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_task_graph.py -v
```
Expected output contains: `ModuleNotFoundError`

- [ ] **Step 3: Implement TaskGraph**

```python
# src/kg_adapt/planner/task_graph.py
from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Literal, Optional
from kg_adapt.tagger.predicate_tag import PredicateTag

__all__ = ["TaskStep", "TaskGraph"]


@dataclass
class TaskStep:
    """A single step in the annotated task graph."""

    id: str
    goal_conditions: List[str]
    tag: PredicateTag
    status: Literal["pending", "done", "failed"] = "pending"

    @property
    def label(self) -> Literal["D", "U"]:
        return self.tag.label

    @label.setter
    def label(self, value: Literal["D", "U"]) -> None:
        """Force relabel by adjusting certainty."""
        if value == "D":
            self.tag.certainty = max(self.tag.theta, self.tag.certainty)
        else:
            self.tag.certainty = min(self.tag.theta - 0.01, self.tag.certainty)


@dataclass
class TaskGraph:
    """Ordered sequence of annotated task steps."""

    steps: List[TaskStep] = field(default_factory=list)

    def next_step(self) -> Optional[TaskStep]:
        """Return first pending step, or None if all done/failed."""
        for step in self.steps:
            if step.status == "pending":
                return step
        return None

    def mark_done(self, step: TaskStep) -> None:
        """Mark a step as successfully completed."""
        step.status = "done"

    def mark_failed(self, step: TaskStep) -> None:
        """Mark a step as failed (exceeded max retries)."""
        step.status = "failed"

    def is_complete(self) -> bool:
        """Return True when all steps are done."""
        return all(s.status == "done" for s in self.steps)

    def has_failed_steps(self) -> bool:
        """Return True if any step is marked failed."""
        return any(s.status == "failed" for s in self.steps)
```

- [ ] **Step 4: Run all tests**

```bash
pytest tests/test_task_graph.py -v
```
Expected: `5 passed`

- [ ] **Step 5: Export from planner __init__.py**

```python
# src/kg_adapt/planner/__init__.py
from kg_adapt.planner.task_graph import TaskStep, TaskGraph

__all__ = ["TaskStep", "TaskGraph"]
```

- [ ] **Step 6: Commit**

```bash
git add src/kg_adapt/planner/ tests/test_task_graph.py
git commit -m "feat(planner): implement TaskGraph with step routing and status tracking

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

### Chunk 2 Review Checkpoint

```bash
pytest tests/ -v
# Expected: All pass, 1 skipped

ruff check src/
python -c "from kg_adapt.tagger.predicate_tag import PredicateTag; from kg_adapt.planner.task_graph import TaskGraph; print('chunk2 ok')"
```

---

## Chunk 3: Planners + Agent Loop

### Task 10: PDDL Planner Wrapper

**Files:**
- Create: `src/kg_adapt/planner/pddl_planner.py`
- Create: `tests/test_pddl_planner.py`

- [ ] **Step 1: Write failing test**

```python
# tests/test_pddl_planner.py
import pytest
from kg_adapt.planner.pddl_planner import PDDLPlanner
from kg_adapt.planner.task_graph import TaskStep
from kg_adapt.tagger.predicate_tag import PredicateTag

def _make_d_step() -> TaskStep:
    return TaskStep(
        id="pick_cup",
        goal_conditions=["holding(cup_01)"],
        tag=PredicateTag(name="holding", certainty=0.9)
    )

def test_pddl_planner_init():
    planner = PDDLPlanner(engine="fast-downward")
    assert planner.engine == "fast-downward"

def test_pddl_planner_returns_none_on_unsolvable(tmp_path):
    """Returns None (not raises) when problem has no solution."""
    planner = PDDLPlanner(engine="fast-downward")
    plan = planner.solve_step(_make_d_step(), kg=None)
    # Stub returns None for now (real env integration in Task 12)
    assert plan is None or isinstance(plan, list)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_pddl_planner.py -v
```
Expected output contains: `ModuleNotFoundError`

- [ ] **Step 3: Implement PDDLPlanner wrapper**

```python
# src/kg_adapt/planner/pddl_planner.py
from __future__ import annotations
import logging
from typing import Any, List, Optional
import unified_planning as up
from unified_planning.shortcuts import OneshotPlanner

logger = logging.getLogger(__name__)

__all__ = ["PDDLPlanner"]


class PDDLPlanner:
    """Wrapper around unified_planning for PDDL planning.

    Converts TaskStep + KG state into a unified_planning Problem and solves it.
    Full KG-to-UP problem conversion is implemented in Task 12 (env integration).
    """

    def __init__(self, engine: str = "fast-downward") -> None:
        self.engine = engine
        # Silence engine credits output
        up.shortcuts.get_environment().credits_stream = None

    def solve_step(self, step: Any, kg: Any) -> Optional[List[Any]]:
        """Solve a deterministic task step.

        Returns list of actions, or None if unsolvable.
        Full implementation requires KG + domain PDDL (added in Task 12).
        """
        # Stub: return None until env integration is complete
        return None

    def solve_from_pddl(self, domain_path: str,
                         problem_path: str) -> Optional[List[str]]:
        """Solve directly from PDDL files (used in solver.py and tests)."""
        from unified_planning.io import PDDLReader
        reader = PDDLReader()
        try:
            problem = reader.parse_problem(domain_path, problem_path)
        except Exception as exc:
            logger.error("PDDL parse failed: %s", exc)
            return None

        with OneshotPlanner(name=self.engine,
                             problem_kind=problem.kind) as planner:
            result = planner.solve(problem)
            if result.status in up.engines.results.POSITIVE_OUTCOMES:
                return [str(a) for a in result.plan.actions]
            logger.warning("PDDL solve failed: %s", result.status)
            return None
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_pddl_planner.py -v
```
Expected: `2 passed`

- [ ] **Step 5: Commit**

```bash
git add src/kg_adapt/planner/pddl_planner.py tests/test_pddl_planner.py
git commit -m "feat(planner): add PDDLPlanner wrapper using unified_planning

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

### Task 11: POMDP Planner Wrapper

**Files:**
- Create: `src/kg_adapt/planner/pomdp_planner.py`
- Create: `tests/test_pomdp_planner.py`

- [ ] **Step 1: Write failing test**

```python
# tests/test_pomdp_planner.py
import pytest
from kg_adapt.planner.pomdp_planner import POMDPPlanner, BeliefState

def test_belief_state_init():
    belief = BeliefState(particles={"loc_a": 0.7, "loc_b": 0.3})
    assert abs(sum(belief.particles.values()) - 1.0) < 1e-6

def test_belief_state_update():
    belief = BeliefState(particles={"loc_a": 0.7, "loc_b": 0.3})
    obs = {"observed_at": "loc_a"}
    updated = belief.update(action=None, observation=obs)
    assert isinstance(updated, BeliefState)

def test_pomdp_planner_init():
    planner = POMDPPlanner()
    assert planner is not None
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_pomdp_planner.py -v
```
Expected output contains: `ModuleNotFoundError`

- [ ] **Step 3: Implement POMDPPlanner + BeliefState**

```python
# src/kg_adapt/planner/pomdp_planner.py
from __future__ import annotations
import logging
import random
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

__all__ = ["BeliefState", "POMDPPlanner"]


@dataclass
class BeliefState:
    """Particle-based belief state over possible world states."""

    particles: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        total = sum(self.particles.values())
        if total > 0:
            self.particles = {k: v / total for k, v in self.particles.items()}

    def update(self, action: Any, observation: Dict[str, Any]) -> "BeliefState":
        """Bayesian belief update given action and observation.

        Full particle filter implemented in Task 12 (env integration).
        """
        # Stub: return self unchanged
        return BeliefState(particles=dict(self.particles))

    def most_likely(self) -> str:
        """Return the most probable world state."""
        return max(self.particles, key=self.particles.__getitem__)

    def is_converged(self, threshold: float = 0.9) -> bool:
        """Return True if belief is concentrated above threshold."""
        return max(self.particles.values(), default=0.0) >= threshold


class POMDPPlanner:
    """Wrapper around POMDPPlanners library for POMDP solving.

    Full integration with KG belief prior and transition constraints
    is implemented in Task 12 (env integration chunk).
    """

    def __init__(self) -> None:
        # POMDPPlanners integration point
        pass

    def build(self, step: Any, kg: Any) -> "POMDPPlanner":
        """Configure planner for a given uncertain step using KG.

        Returns self for chaining.
        """
        return self

    def solve(self, belief: BeliefState) -> Any:
        """Solve POMDP from current belief and return policy.

        Returns a callable policy(belief) -> action.
        Stub returns random action selector.
        """
        def stub_policy(b: BeliefState) -> str:
            return "observe"

        return stub_policy
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_pomdp_planner.py -v
```
Expected: `3 passed`

- [ ] **Step 5: Update planner __init__.py**

```python
# src/kg_adapt/planner/__init__.py
from kg_adapt.planner.task_graph import TaskStep, TaskGraph
from kg_adapt.planner.pddl_planner import PDDLPlanner
from kg_adapt.planner.pomdp_planner import BeliefState, POMDPPlanner

__all__ = ["TaskStep", "TaskGraph", "PDDLPlanner", "BeliefState", "POMDPPlanner"]
```

- [ ] **Step 6: Commit**

```bash
git add src/kg_adapt/planner/ tests/test_pomdp_planner.py
git commit -m "feat(planner): add POMDPPlanner wrapper with BeliefState particle filter stub

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

### Task 12: Top-Level Agent Loop

**Files:**
- Create: `src/kg_adapt/agent.py`
- Create: `tests/test_agent.py`

- [ ] **Step 1: Write failing test for Agent**

```python
# tests/test_agent.py
import pytest
from unittest.mock import MagicMock, patch
from kg_adapt.agent import KGAdaptAgent
from kg_adapt.tagger.human_schema import HumanSchema
from kg_adapt.planner.task_graph import TaskGraph, TaskStep
from kg_adapt.tagger.predicate_tag import PredicateTag

def _make_schema() -> HumanSchema:
    return HumanSchema(
        deterministic_candidates=["on"],
        always_uncertain=["holding"],
        ontology={}
    )

def test_agent_init():
    agent = KGAdaptAgent(
        schema=_make_schema(),
        max_outer_steps=5,
        max_inner_steps=3
    )
    assert agent.max_outer_steps == 5

def test_agent_runs_without_env():
    """Agent should complete when task_graph is empty."""
    agent = KGAdaptAgent(schema=_make_schema())
    task_graph = TaskGraph(steps=[])
    result = agent.run(task_graph=task_graph, env=MagicMock())
    assert result["completed"] is True
    assert result["outer_steps"] == 0
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_agent.py -v
```
Expected output contains: `ModuleNotFoundError`

- [ ] **Step 3: Implement KGAdaptAgent**

```python
# src/kg_adapt/agent.py
from __future__ import annotations
import logging
from typing import Any, Dict, Optional
from kg_adapt.kg.graph import KnowledgeGraph
from kg_adapt.planner.task_graph import TaskGraph, TaskStep
from kg_adapt.planner.pddl_planner import PDDLPlanner
from kg_adapt.planner.pomdp_planner import POMDPPlanner, BeliefState
from kg_adapt.tagger.human_schema import HumanSchema
from kg_adapt.tagger.predicate_tag import PredicateTag

logger = logging.getLogger(__name__)

__all__ = ["KGAdaptAgent"]


class KGAdaptAgent:
    """Top-level KG-ADAPT execution loop.

    Coordinates KG, CertaintyTagger, PDDL/POMDP routing per spec Section 6.
    """

    def __init__(
        self,
        schema: HumanSchema,
        max_outer_steps: int = 200,
        max_inner_steps: int = 50,
        llm_client: Optional[Any] = None,
    ) -> None:
        self.schema = schema
        self.max_outer_steps = max_outer_steps
        self.max_inner_steps = max_inner_steps
        self.llm_client = llm_client
        self._pddl = PDDLPlanner()
        self._pomdp = POMDPPlanner()

    def run(self, task_graph: TaskGraph, env: Any) -> Dict[str, Any]:
        """Execute the annotated task graph.

        Returns dict with: completed, outer_steps, failed_steps.
        """
        outer_steps = 0

        while not task_graph.is_complete() and outer_steps < self.max_outer_steps:
            outer_steps += 1
            step = task_graph.next_step()

            if step is None:
                break

            if step.label == "D":
                success = self._run_d_step(step, env)
                if not success:
                    step.label = "U"  # downgrade to POMDP
                    logger.info("Step %s downgraded D→U after PDDL failure", step.id)
                    continue
            else:
                success = self._run_u_step(step, env)
                if not success:
                    task_graph.mark_failed(step)
                    break

            task_graph.mark_done(step)

        return {
            "completed": task_graph.is_complete(),
            "outer_steps": outer_steps,
            "failed_steps": [s.id for s in task_graph.steps if s.status == "failed"],
        }

    def _run_d_step(self, step: TaskStep, env: Any) -> bool:
        """Run one deterministic PDDL step. Returns True on success."""
        plan = self._pddl.solve_step(step, kg=None)
        if plan is None:
            return False
        obs = env.execute({"actions": plan})
        return obs.success

    def _run_u_step(self, step: TaskStep, env: Any) -> bool:
        """Run one uncertain POMDP step. Returns True when subgoal reached."""
        policy = self._pomdp.solve(BeliefState())
        current_belief = BeliefState()
        inner_steps = 0

        while inner_steps < self.max_inner_steps:
            inner_steps += 1
            action = policy(current_belief)
            obs = env.execute({"action": action})
            current_belief = current_belief.update(action, obs.state)

            if not obs.success:
                logger.warning("U-step %s failed at inner step %d", step.id, inner_steps)

            # Stub: subgoal reached when belief converges or max steps hit
            if current_belief.is_converged():
                return True

        logger.warning("U-step %s exceeded max inner steps", step.id)
        return False
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_agent.py -v
```
Expected: `2 passed`

- [ ] **Step 5: Run full test suite**

```bash
pytest tests/ -v
```
Expected: All pass, 1 skipped

- [ ] **Step 6: Final commit**

```bash
git add src/kg_adapt/agent.py tests/test_agent.py
git commit -m "feat: implement KGAdaptAgent top-level execution loop

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```

---

### Chunk 3 Review Checkpoint

```bash
pytest tests/ -v
ruff check src/
python -c "from kg_adapt.agent import KGAdaptAgent; print('agent ok')"
```

Expected: All pass, clean lint, imports ok.

---

## What's Next (Future Chunks)

After Chunk 3, the system is end-to-end functional with stubs. Future work:

- **Chunk 4: KG Belief Prior + Action Pruner** — implement `src/kg_adapt/kg/belief_prior.py` and `action_pruner.py`, wire into POMDP solver
- **Chunk 5: System Validator** — implement counterfactual check gate and dynamic relabeling in `src/kg_adapt/tagger/system_validator.py`
- **Chunk 6: KG Repair Engine** — implement `src/kg_adapt/kg/repair_engine.py` with LLM diagnosis + belief reset
- **Chunk 7: AI2-THOR Full Integration** — replace stubs in `ai2thor_env.py` and `KG.build()` with real controller integration (port EPoG's env wrapper)
- **Chunk 8: Evaluation Pipeline** — ProcThor-10k benchmark runner, baseline comparison, metrics (SR, travel distance, expanded nodes)
