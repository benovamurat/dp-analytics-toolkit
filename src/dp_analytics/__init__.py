"""DP Analytics Toolkit.

Differential privacy primitives for product analytics: Laplace and Gaussian
mechanisms, sensitivity helpers, basic / advanced / Renyi composition,
local-DP (randomized response, simplified RAPPOR), DP histograms and top-k,
plus accuracy-vs-epsilon and empirical-leakage audit utilities.
"""

from dp_analytics.mechanisms.laplace import (
    laplace_count,
    laplace_sum,
    laplace_mean,
    laplace_scale,
)
from dp_analytics.mechanisms.gaussian import (
    gaussian_mechanism,
    gaussian_sigma_classic,
)
from dp_analytics.sensitivity import (
    clip_contributions,
    bounded_sensitivity,
)
from dp_analytics.accounting.basic import BasicComposition
from dp_analytics.accounting.advanced import advanced_composition
from dp_analytics.accounting.rdp import RDPAccountant
from dp_analytics.local.randomized_response import (
    randomize_binary,
    estimate_proportion_rr,
)
from dp_analytics.local.rappor import RAPPOR
from dp_analytics.queries.histogram import dp_histogram
from dp_analytics.queries.topk import dp_topk
from dp_analytics.evaluation import (
    accuracy_vs_epsilon,
    empirical_leakage_audit,
)
from dp_analytics.data import (
    generate_synthetic_events,
    generate_binary_telemetry,
)

__version__ = "0.1.0"

__all__ = [
    "laplace_count",
    "laplace_sum",
    "laplace_mean",
    "laplace_scale",
    "gaussian_mechanism",
    "gaussian_sigma_classic",
    "clip_contributions",
    "bounded_sensitivity",
    "BasicComposition",
    "advanced_composition",
    "RDPAccountant",
    "randomize_binary",
    "estimate_proportion_rr",
    "RAPPOR",
    "dp_histogram",
    "dp_topk",
    "accuracy_vs_epsilon",
    "empirical_leakage_audit",
    "generate_synthetic_events",
    "generate_binary_telemetry",
    "__version__",
]
