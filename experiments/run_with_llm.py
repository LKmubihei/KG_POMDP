"""Minimal example: KGAdaptAgent with OpenAI LLM annotation and decomposition.

Usage:
    # Classic mode (hand-crafted TaskGraph):
    OPENAI_API_KEY=sk-... python experiments/run_with_llm.py

    # Open-world mode (LLM decomposes natural-language goal):
    OPENAI_API_KEY=sk-... python experiments/run_with_llm.py --decompose "prepare breakfast"
"""
from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from kg_adapt.agent import KGAdaptAgent
from kg_adapt.kg.graph import KnowledgeGraph, KGNode, KGEdge
from kg_adapt.tagger.human_schema import HumanSchema
from kg_adapt.tagger.predicate_tag import PredicateTag
from kg_adapt.planner.task_graph import TaskGraph, TaskStep
from kg_adapt.env.observation import Observation


def make_mock_env():
    env = MagicMock()
    env.execute.return_value = Observation(
        success=True, state={"on": [("cup_01", "table_01")]}
    )
    return env


def _build_kg() -> KnowledgeGraph:
    kg = KnowledgeGraph()
    kg.add_node(KGNode(id="cup_01", type="object",
                       attributes={"category": "Cup"}, certainty=0.7))
    kg.add_node(KGNode(id="table_01", type="location",
                       attributes={"category": "Table"}, certainty=1.0))
    kg.add_edge(KGEdge(src="cup_01", dst="table_01", relation="on", weight=0.6))
    return kg


def _build_schema() -> HumanSchema:
    return HumanSchema(
        deterministic_candidates=["on", "in", "open"],
        always_uncertain=["holding", "visible"],
        ontology={},
    )


def run_classic(agent: KGAdaptAgent, env: Any) -> None:
    """Original hand-crafted TaskGraph path."""
    from kg_adapt.planner.task_graph import TaskGraph, TaskStep
    from kg_adapt.tagger.predicate_tag import PredicateTag

    step = TaskStep(
        id="place_cup",
        goal_conditions=["on(cup_01, table_01)"],
        tag=PredicateTag(name="on", certainty=0.5),
    )
    task_graph = TaskGraph(steps=[step])

    print(f"Before annotation: certainty={step.tag.certainty:.2f} label={step.tag.label}")
    agent.annotate_task("Place the cup on the table", task_graph)
    print(f"After annotation:  certainty={step.tag.certainty:.2f} label={step.tag.label}")

    result = agent.run(task_graph=task_graph, env=env)
    print(f"Result: {result}")


def run_decompose(agent: KGAdaptAgent, env: Any, goal: str) -> None:
    """Open-world path: LLM decomposes natural-language goal."""
    print(f"Goal: '{goal}'")
    print("Decomposing via LLM …")
    result = agent.decompose_and_run(goal, env)
    print(f"Result: {result}")


def main() -> None:
    parser = argparse.ArgumentParser(description="KGAdaptAgent LLM demo")
    parser.add_argument(
        "--decompose", metavar="GOAL",
        help="Use LLM to decompose this natural-language goal (open-world mode)",
    )
    parser.add_argument(
        "--model", default="gpt-4o",
        help="LLM model name (default: gpt-4o)",
    )
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        print(f"Using OpenAI model: {args.model}")
    else:
        print("OPENAI_API_KEY not set — running without LLM (annotation/decomposition disabled).")
        client = None

    kg = _build_kg()
    schema = _build_schema()
    agent = KGAdaptAgent(
        schema=schema,
        kg=kg,
        llm_client=client,
        llm_model=args.model,
        max_inner_steps=5,
    )
    env = make_mock_env()

    if args.decompose:
        if client is None:
            print("ERROR: --decompose requires OPENAI_API_KEY to be set.", file=sys.stderr)
            sys.exit(1)
        run_decompose(agent, env, args.decompose)
    else:
        run_classic(agent, env)


if __name__ == "__main__":
    main()

