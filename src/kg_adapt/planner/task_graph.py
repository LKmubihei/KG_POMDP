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
    route_policy: Literal["auto", "direct", "search"] = "auto"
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
