"""computePixels tiling: coverage, byte cap, retry and split on repeated computation errors."""
import numpy as np
import pytest

from arable_land.acquire.compute_pixels import (Stats, error_kind, fetch_tile, quarters, tile_side, tiles,
                                                to_float_bands)

CP = {"tile_px": 512, "min_tile_px": 64, "max_request_bytes": 32 * 1024 * 1024, "attempts": 4, "backoff_max_s": 1}


def covered(parts, w, h):
    m = np.zeros((h, w), int)
    for c, r, tw, th in parts:
        m[r:r + th, c:c + tw] += 1
    return m


def test_tiles_cover_once():
    assert (covered(tiles(1000, 700, 256), 1000, 700) == 1).all()


def test_tile_side_capped_by_bytes():
    assert tile_side(CP, 4) == 512
    assert tile_side({**CP, "max_request_bytes": 4 * 4 * 100 * 100}, 4) == 100


def test_quarters_cover_once():
    for t in [(0, 0, 7, 5), (10, 20, 1, 9), (3, 3, 2, 2)]:
        q = quarters(t)
        m = covered([(c - t[0], r - t[1], w, h) for c, r, w, h in q], t[2], t[3])
        assert (m == 1).all()


@pytest.mark.parametrize("msg,kind", [
    ("User memory limit exceeded.", "split"), ("Computation timed out.", "split"),
    ("Too many concurrent aggregations.", "split"), ("Too many requests", "retry"),
    ("503 Service Unavailable", "retry"), ("Image.select: band not found", "fatal")])
def test_error_kind(msg, kind):
    assert error_kind(msg) == kind


def test_persistent_memory_error_splits_until_it_fits():
    def fake(t):
        if max(t[2], t[3]) > 128:
            raise RuntimeError("User memory limit exceeded.")
        return np.full((4, t[3], t[2]), 1.0, np.float32)

    stats = Stats()
    parts = fetch_tile(fake, (0, 0, 512, 300), CP, stats, sleep=lambda s: None)
    assert (covered([p[0] for p in parts], 512, 300) == 1).all()
    assert stats.c["splits"] >= 2 and all(max(p[0][2], p[0][3]) <= 128 for p in parts)


def test_transient_error_is_retried_without_split():
    calls = []

    def fake(t):
        calls.append(t)
        if len(calls) < 3:
            raise RuntimeError("Too many requests")
        return np.zeros((4, t[3], t[2]), np.float32)

    stats = Stats()
    parts = fetch_tile(fake, (0, 0, 100, 100), CP, stats, sleep=lambda s: None)
    assert len(parts) == 1 and stats.c["retries"] == 2 and stats.c["splits"] == 0


def test_fatal_error_raises_and_small_tile_gives_up():
    with pytest.raises(RuntimeError, match="band not found"):
        fetch_tile(lambda t: (_ for _ in ()).throw(RuntimeError("band not found")), (0, 0, 10, 10), CP, Stats())
    with pytest.raises(RuntimeError, match="failed after"):
        fetch_tile(lambda t: (_ for _ in ()).throw(RuntimeError("Computation timed out.")), (0, 0, 64, 64), CP,
                   Stats(), sleep=lambda s: None)


def test_sentinel_becomes_nan_per_band():
    arr = np.zeros((2, 2), dtype=[("a", "<f4"), ("b", "<f4")])
    arr["a"] = [[-9999.0, 0.5], [0.1, 0.2]]
    arr["b"] = [[0.3, -9999.0], [0.4, -0.0]]
    out = to_float_bands(arr, ["a", "b"], -9999.0)
    assert out.dtype == np.float32
    assert np.isnan(out[0, 0, 0]) and out[1, 0, 0] == np.float32(0.3)      # masked in a, valid in b
    assert np.isnan(out[1, 0, 1]) and out[0, 0, 1] == np.float32(0.5)
