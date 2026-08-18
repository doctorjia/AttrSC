"""AttrSC cache subpackage.

Lifted from `attrhc.cache` for the no-RAG pipeline. The PlanIndex
abstraction and the pickle-based `save_state` / `load_state` are removed.
"""
from .entry import CacheEntry, AttributeBucket, AttrPayload
from .attrsc import AttrSC, LookupResult, LookupState
from .aej import AttributeEnhancedJudge
from .online_learner import PerEntryOnlineLearner, FALLBACK_THRESHOLD
from .tier2_lookup import Tier2Result, lookup_tier2_adaptive, tier2_to_lookup_result
from .tier2_lookup_v5 import Tier2V5Result, lookup_tier2_v5
from .three_signal import (
    omega,
    phi_attr,
    phi_pres,
    omega_static,
    phi_attr_static,
    phi_pres_static,
    three_signal_matrix_static,
)
from .eviction import eviction_score, evict_to_capacity
from .warmup_calibrator import WarmupCalibrator, CalibrationQuery, CalibrationRecord

__all__ = [
    "CacheEntry",
    "AttributeBucket",
    "AttrPayload",
    "AttrSC",
    "LookupResult",
    "LookupState",
    "AttributeEnhancedJudge",
    "PerEntryOnlineLearner",
    "FALLBACK_THRESHOLD",
    "Tier2Result",
    "lookup_tier2_adaptive",
    "tier2_to_lookup_result",
    "Tier2V5Result",
    "lookup_tier2_v5",
    "omega",
    "phi_attr",
    "phi_pres",
    "omega_static",
    "phi_attr_static",
    "phi_pres_static",
    "three_signal_matrix_static",
    "eviction_score",
    "evict_to_capacity",
    "WarmupCalibrator",
    "CalibrationQuery",
    "CalibrationRecord",
]
