"""evalpolicy: policy-as-code for LLM evals."""

__version__ = "0.1.0"

from .adapters import load_runs  # noqa: E402
from .engine import Check, Report, Verdict, evaluate  # noqa: E402
from .policy import Policy, PolicyError, load_policy  # noqa: E402
from .schema import EvalRun, SampleResult  # noqa: E402

__all__ = [
    "Check",
    "EvalRun",
    "Policy",
    "PolicyError",
    "Report",
    "SampleResult",
    "Verdict",
    "evaluate",
    "load_policy",
    "load_runs",
    "__version__",
]
