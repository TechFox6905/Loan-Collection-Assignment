"""Machine Learning detectors (TF-IDF + calibrated linear models) for Tasks 1 and 2."""

from call_analyzer.ml.compliance import (
    DEFAULT_COMPLIANCE_MODEL_PATH,
    MLComplianceDetector,
)
from call_analyzer.ml.profanity import (
    DEFAULT_PROFANITY_MODEL_PATH,
    MLProfanityDetector,
)

__all__ = [
    "DEFAULT_COMPLIANCE_MODEL_PATH",
    "DEFAULT_PROFANITY_MODEL_PATH",
    "MLComplianceDetector",
    "MLProfanityDetector",
]
