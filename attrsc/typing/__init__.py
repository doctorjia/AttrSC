"""JSON-friendly fingerprint of one typed sub-goal.

SubGoalPattern is the cross-version-stable view of a SubGoal used for
inspection, cache-key construction, and JSON serialisation. Embeddings
live on the cache entry / payload — never here.
"""

from .subgoal import SubGoalPattern

# Re-export the runtime SubGoal from the decompose schema so callers can
# import everything they need for cache-key construction from one place.
from ..decompose.schema import SubGoal

__all__ = [
    "SubGoal",
    "SubGoalPattern",
]