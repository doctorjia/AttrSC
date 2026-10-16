from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from baseline.krites import KritesWrapper


class _Encoder:
    @staticmethod
    def encode(text: str, **_: object) -> np.ndarray:
        vectors = {
            "cached": np.asarray([1.0, 0.0], dtype=np.float32),
            "candidate": np.asarray([0.83, 0.557763], dtype=np.float32),
        }
        return vectors[text]


class _Judge:
    def __init__(self, answer: str) -> None:
        self.answer = answer

    def generate(self, *_: object, **__: object) -> SimpleNamespace:
        return SimpleNamespace(
            text=self.answer,
            usage={"prompt_tokens": 7, "completion_tokens": 1},
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"capacity": -1},
        {"sigma_min": -0.1},
        {"sigma_min": 0.9, "threshold": 0.85},
        {"threshold": 1.1},
    ],
)
def test_constructor_validates_thresholds(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        KritesWrapper(sentence_model=_Encoder(), **kwargs)


def test_verify_candidate_returns_decision_and_optional_promotion() -> None:
    cache = KritesWrapper(
        capacity=2,
        threshold=0.85,
        sigma_min=0.82,
        sentence_model=_Encoder(),
    )
    cache.insert_static("cached", "answer")
    lookup = cache.lookup("candidate")
    assert lookup.grey_zone is True
    assert lookup.static_candidate == ("cached", "answer")

    accepted, usage = cache.verify_candidate(
        "candidate",
        "cached",
        "answer",
        _Judge("YES"),
        promote=True,
    )

    assert accepted is True
    assert usage == {"prompt_tokens": 7, "completion_tokens": 1}
    assert cache.promotions == 1
    assert cache.hits_dynamic == 0


def test_verify_candidate_rejects_non_exact_yes_without_promotion() -> None:
    cache = KritesWrapper(sentence_model=_Encoder())

    accepted, _ = cache.verify_candidate(
        "candidate",
        "cached",
        "answer",
        _Judge("yesterday"),
        promote=True,
    )

    assert accepted is False
    assert cache.promotions == 0
