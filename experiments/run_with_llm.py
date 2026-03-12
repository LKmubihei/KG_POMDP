"""Minimal example: KGAdaptAgent with OpenAI LLM annotation.

Usage:
    OPENAI_API_KEY=sk-... python experiments/run_with_llm.py
"""
from __future__ import annotations
import os
import sys
from pathlib import Path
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


def main():
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
    else:
        print("OPENAI_API_KEY not set — running without LLM annotation.")
        client = None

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

    print(f"Before annotation: certainty={step.tag.certainty:.2f} label={step.tag.label}")
    agent.annotate_task("Place the cup on the table", task_graph)
    print(f"After annotation:  certainty={step.tag.certainty:.2f} label={step.tag.label}")

    result = agent.run(task_graph=task_graph, env=make_mock_env())
    print(f"Result: {result}")


if __name__ == "__main__":
    main()
