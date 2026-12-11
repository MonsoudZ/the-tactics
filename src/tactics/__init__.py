"""tactics — a goal-driven agent framework whose tactics learn from outcomes.

The whole framework is one loop:

    Goal -> pick a Tactic -> act on a Target -> measure the Outcome -> learn -> repeat

Every domain (a Rails app, a trading account, a lead list, a website) plugs in by
implementing a `Target`. Every unit of work is a `Tactic`. The `Agent` runs the
loop; the `Policy` decides which tactic to try next using what `Memory` has learned
from past `Outcome`s — judged through an `Estimator` (which can generalize across
similar situations) and credited through a `CreditAssigner` (which can spread a
delayed reward back over the moves that earned it).

The `colony` layer (``tactics.colony``) runs many tactics in parallel over a
shared `Blackboard`, coordinated by pheromones, planned by a `Planner`, and
verified by a `Critic`.
"""

from .core.approval import (
    ApprovalGate,
    AutoApprove,
    CallbackGate,
    DryRun,
    GateResult,
    PolicyGate,
    Proposal,
)
from .core.budget import Budget
from .core.context import Context
from .core.credit import CreditAssigner, DiscountedReturn, ImmediateCredit, Record, TrajectoryStep
from .core.engine import Agent, RunResult, Step
from .core.estimator import (
    Estimate,
    Estimator,
    ExactEstimator,
    SimilarityEstimator,
    feature_similarity,
)
from .core.goal import Goal
from .core.journal import Event, Journal
from .core.lessons import (
    InMemoryLessons,
    JsonlLessons,
    Lesson,
    LessonStore,
    render_lessons,
)
from .core.memory import (
    Entry,
    InMemoryStore,
    JsonRecencyStore,
    JsonStore,
    JsonTimeDecayStore,
    MemoryStore,
    RecencyStore,
    TacticStats,
    TimeDecayStore,
)
from .core.outcome import Outcome
from .core.policy import EpsilonGreedyPolicy, Policy, UCBPolicy, WithoutReplacement
from .core.tactic import FunctionTactic, Tactic
from .core.target import Target
from .env import load_env

__all__ = [
    "Agent",
    "ApprovalGate",
    "AutoApprove",
    "Budget",
    "CallbackGate",
    "Context",
    "CreditAssigner",
    "DiscountedReturn",
    "DryRun",
    "Entry",
    "EpsilonGreedyPolicy",
    "Estimate",
    "Estimator",
    "Event",
    "ExactEstimator",
    "FunctionTactic",
    "GateResult",
    "Goal",
    "ImmediateCredit",
    "InMemoryLessons",
    "InMemoryStore",
    "Journal",
    "JsonRecencyStore",
    "JsonStore",
    "JsonTimeDecayStore",
    "JsonlLessons",
    "Lesson",
    "LessonStore",
    "MemoryStore",
    "Outcome",
    "Policy",
    "PolicyGate",
    "Proposal",
    "RecencyStore",
    "Record",
    "RunResult",
    "SimilarityEstimator",
    "Step",
    "Tactic",
    "TacticStats",
    "Target",
    "TimeDecayStore",
    "TrajectoryStep",
    "UCBPolicy",
    "WithoutReplacement",
    "feature_similarity",
    "load_env",
    "render_lessons",
]

__version__ = "0.4.0"
