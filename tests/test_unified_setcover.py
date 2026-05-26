# tests/test_unified_setcover.py — GeoCoordLookup tests
from attrhc.retrieval.geo_lookup import GeoCoordLookup
from attrhc.encoders.geo_encoder import GeoEncoder


def test_geo_coord_lookup_returns_float_pair_or_none():
    lookup = GeoCoordLookup()
    result = lookup.lookup("Paris")
    if result is not None:
        lat, lon = result
        assert -90 <= lat <= 90
        assert -180 <= lon <= 180


def test_geo_coord_lookup_caches_result():
    lookup = GeoCoordLookup()
    r1 = lookup.lookup("London")
    r2 = lookup.lookup("London")
    assert r1 == r2


def test_geo_coord_lookup_unknown_name():
    lookup = GeoCoordLookup()
    result = lookup.lookup("xyzzy_not_a_real_place_12345")
    assert result is None


def test_geo_coord_lookup_encode_batch_produces_8d():
    lookup = GeoCoordLookup()
    enc = GeoEncoder()
    embs = lookup.encode_batch(["Paris", "London"], enc)
    assert len(embs) == 2
    for emb in embs:
        assert emb.shape == (8,)


def test_geo_coord_lookup_encode_batch_consistent_space():
    """Encoding with known lat/lon directly and via lookup give same xyz component."""
    import numpy as np
    import pytest
    lookup = GeoCoordLookup()
    enc = GeoEncoder()
    coords = lookup.lookup("Paris")
    if coords is None:
        pytest.skip("network unavailable")
    lat, lon = coords
    direct = enc.encode(lat=lat, lon=lon, name="Paris")
    batch_result = lookup.encode_batch(["Paris"], enc)[0]
    np.testing.assert_allclose(direct, batch_result, atol=1e-6)
