import numpy as np

from attrhc.cache.entry import CacheEntry
from attrhc.cache.set_cover import set_cover_greedy


def make_entry(eid: str, covered: set[int]) -> CacheEntry:
    e = CacheEntry(query=eid, answer=eid, query_embedding=np.zeros(4))
    e.entry_id = eid
    e._covered = covered  # ad hoc attr used by the coverage_fn below
    return e


def test_greedy_set_cover_picks_min_set():
    entries = [
        make_entry("a", {0, 1}),
        make_entry("b", {1, 2}),
        make_entry("c", {2, 3}),
        make_entry("d", {3, 4}),
        make_entry("e", {0, 2, 4}),
    ]
    chosen, covered = set_cover_greedy(
        entries,
        sub_goal_ids=[0, 1, 2, 3, 4],
        coverage_fn=lambda c, gid: gid in c._covered,
    )
    assert covered == {0, 1, 2, 3, 4}
    # greedy picks 'e' first (3 new), then 'a' (covers 1) or similar
    chosen_ids = [c.entry_id for c in chosen]
    assert chosen_ids[0] == "e"
    assert len(chosen) <= 3


def test_set_cover_partial_when_uncoverable():
    entries = [make_entry("a", {0}), make_entry("b", {1})]
    chosen, covered = set_cover_greedy(
        entries,
        sub_goal_ids=[0, 1, 2],  # 2 uncoverable
        coverage_fn=lambda c, gid: gid in c._covered,
    )
    assert covered == {0, 1}
    assert len(chosen) == 2
