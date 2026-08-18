from attrhc.metrics import exact_match, f1_score, normalize_answer, recall_at_k


def test_em_normalizes():
    assert exact_match("The Apple", "apple") == 1.0
    assert exact_match("apples", "apple") == 0.0


def test_f1_partial_overlap():
    assert f1_score("the apple pie", "apple pie") > 0.7


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], ["b"], k=2) == 1.0
    assert recall_at_k(["a", "b", "c"], ["d"], k=2) == 0.0


def test_normalize_drops_articles():
    assert normalize_answer("the brown fox") == "brown fox"
