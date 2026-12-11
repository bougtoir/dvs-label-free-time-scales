"""Semantic tests: observed count (Eq. 2) and expected count (Eq. 3) over the same in-sensor pixels.

References come from revision_r2/reference_model.py (explicit coordinate enumeration); no edge-padded
reference is used. test_legacy_edge_padding_fails confirms that an edge-padded rate sum fails.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'revision_r2'))
import event_driven as ed  # noqa: E402
import reference_model as ref  # noqa: E402

DT = np.dtype([('x', '<i8'), ('y', '<i8'), ('t', '<i8'), ('p', '<i8')])


def make(rows):
    ev = np.zeros(len(rows), dtype=DT)
    for i, r in enumerate(rows):
        ev[i] = (r[0], r[1], r[2], r[3] if len(r) > 3 else 1)
    return ev


def legacy_edge_rate(rate, shape, radius):
    lam = np.pad(rate.reshape(shape), radius, mode='edge')
    k = 2 * radius + 1
    return np.array([[lam[y:y + k, x:x + k].sum() for x in range(shape[1])] for y in range(shape[0])])


def ref_box(rate, shape, r):
    H, W = shape
    return np.array([[ref.rate_sum(rate, x, y, H, W, r) for x in range(W)] for y in range(H)])


@pytest.mark.parametrize('shape', [(1, 1), (1, 5), (2, 3), (3, 3), (5, 7), (12, 10)])
@pytest.mark.parametrize('r', [0, 1, 3])
def test_rate_sum_matches_enumeration(shape, r):
    rng = np.random.default_rng(hash((shape, r)) % 2 ** 32)
    for rate in (np.full(shape[0] * shape[1], 2.5e-6), rng.uniform(1e-7, 5e-5, shape[0] * shape[1])):
        impl = ed._neighbourhood_rate(rate, shape, r)
        assert np.allclose(impl, ref_box(rate, shape, r), rtol=1e-12, atol=0)


def test_uniform_rate_corner_edge_interior_r1():
    lam = 3e-6
    shape = (6, 8)
    box = ed._neighbourhood_rate(np.full(48, lam), shape, 1) / lam
    assert np.isclose(box[0, 0], 4) and np.isclose(box[5, 7], 4)
    assert np.isclose(box[0, 3], 6) and np.isclose(box[2, 0], 6)
    assert np.isclose(box[2, 3], 9)


def test_uniform_rate_r3_small_sensor():
    # 3 x 4 sensor, r = 3: every box covers the whole sensor (12 pixels)
    box = ed._neighbourhood_rate(np.ones(12), (3, 4), 3)
    assert np.allclose(box, 12)


def test_legacy_edge_padding_fails():
    shape = (5, 6)
    rate = np.arange(30, dtype=float) + 1.0
    legacy = legacy_edge_rate(rate, shape, 1)
    correct = ref_box(rate, shape, 1)
    assert not np.allclose(legacy, correct)          # border differs
    assert np.allclose(legacy[1:-1, 1:-1], correct[1:-1, 1:-1])  # interior agrees
    # uniform rate: legacy gives 9 lambda at a corner, the in-sensor set 4 lambda
    assert np.isclose(legacy_edge_rate(np.ones(30), shape, 1)[0, 0], 9)
    assert np.isclose(ed._neighbourhood_rate(np.ones(30), shape, 1)[0, 0], 4)


def _random_stream(rng, H, W, n, tmax, ties=True):
    t = np.sort(rng.integers(0, tmax, n))
    if ties:
        t[10:16] = t[10]
    return [(int(rng.integers(0, W)), int(rng.integers(0, H)), int(tt)) for tt in t]


@pytest.mark.parametrize('r', [0, 1, 3])
def test_counts_and_scores_match_enumeration(r):
    rng = np.random.default_rng(7 + r)
    H, W = 6, 7
    rows = _random_stream(rng, H, W, 250, 40_000)
    ev = make(rows)
    win = 3_000.0
    n_impl = ed._window_counts(ev['x'], ev['y'], ev['t'], H, W, r, win)
    assert n_impl.astype(int).tolist() == ref.prior_counts(rows, H, W, r, win)
    rate = rng.uniform(1e-6, 4e-5, H * W)
    p_impl = np.asarray(ed.sliding_window_lr(ev, (H, W), radius=r, window_us=win, rate=rate), float)
    p_ref = np.array(ref.score(rows, rate, H, W, r, win))
    assert np.allclose(p_impl, p_ref, rtol=2e-6, atol=1e-7)  # float32 output


def test_count_and_rate_use_same_pixels_at_every_position():
    # one earlier event at every pixel at t=0; the event at (x, y, 1) must count exactly the pixels of its
    # in-sensor box, and that number equals the rate sum for unit rates
    H, W, r = 4, 5, 1
    for y in range(H):
        for x in range(W):
            rows = [(xx, yy, 0) for yy in range(H) for xx in range(W)] + [(x, y, 1)]
            ev = make(rows)
            n = ed._window_counts(ev['x'], ev['y'], ev['t'], H, W, r, 10.0)[-1]
            lam = ed._neighbourhood_rate(np.ones(H * W), (H, W), r)[y, x]
            assert n == lam == len(ref.neighbourhood(x, y, H, W, r))


def test_current_event_ties_left_endpoint():
    H, W = 5, 5
    # current event excluded; tie with an earlier-in-order event counted, later one never
    assert ed._window_counts(*[make([(2, 2, 7)])[k] for k in 'xyt'], H, W, 1, 10.0).tolist() == [0]
    e = make([(2, 2, 7), (2, 3, 7), (2, 2, 7)])
    assert ed._window_counts(e['x'], e['y'], e['t'], H, W, 1, 10.0).astype(int).tolist() == [0, 1, 2]
    # closed left end: t_j = t_i - W counted, t_j = t_i - W - 1 not
    e = make([(2, 2, 0), (2, 2, 10)])
    assert ed._window_counts(e['x'], e['y'], e['t'], H, W, 1, 10.0).tolist() == [0, 1]
    e = make([(2, 2, 0), (2, 2, 11)])
    assert ed._window_counts(e['x'], e['y'], e['t'], H, W, 1, 10.0).tolist() == [0, 0]


def test_units_floor_zero_count_startup():
    H, W = 5, 5
    rate_hz = 10.0
    rate = np.full(H * W, rate_hz * 1e-6)              # events per microsecond
    win = 100_000.0                                     # 100 ms
    e = make([(2, 2, 0), (2, 2, 5)])
    p = np.asarray(ed.sliding_window_lr(e, (H, W), radius=1, window_us=win, rate=rate), float)
    lam = 9 * rate_hz * 0.1                             # 9 pixels x 10 Hz x 0.1 s = 9 expected events
    assert p[0] == 1.0                                  # N = 0 -> 1
    assert np.isclose(p[1], ref.upper_tail(1, lam), rtol=1e-6)
    # start-up: the first events see a truncated past but Lambda uses the full W (specification)
    assert np.isclose(p[1], ref.upper_tail(1, 9 * rate_hz * 1e-6 * win), rtol=1e-6)
    # floor: Lambda = max(., 1e-3)
    tiny = np.full(H * W, 1e-15)
    p = np.asarray(ed.sliding_window_lr(e, (H, W), radius=1, window_us=win, rate=tiny), float)
    assert np.isclose(p[1], ref.upper_tail(1, 1e-3), rtol=1e-5)


def test_polarity_and_multiscale_paths():
    rng = np.random.default_rng(3)
    H, W = 6, 6
    rows = [(x, y, t, int(rng.integers(0, 2))) for x, y, t in _random_stream(rng, H, W, 150, 30_000, False)]
    ev = make(rows)
    rate = rng.uniform(1e-6, 3e-5, H * W)
    # polarity: opposite-polarity count against Lambda/2 over the same in-sensor box
    p_impl = np.asarray(ed.polarity_pair_lr(ev, (H, W), radius=1, window_us=4000.0, rate=rate), float)
    p_ref = []
    for i, (x, y, t, pol) in enumerate(rows):
        nb = set(ref.neighbourhood(x, y, H, W, 1))
        n = sum(1 for j in range(i) if (rows[j][0], rows[j][1]) in nb and t - 4000 <= rows[j][2] <= t
                and rows[j][3] != pol)
        p_ref.append(ref.upper_tail(n, max(0.5 * 4000 * ref.rate_sum(rate, x, y, H, W, 1), 1e-3)))
    assert np.allclose(p_impl, p_ref, rtol=2e-6, atol=1e-7)
    # multiscale: Fisher combination of the per-scale tests
    scales = ((1, 2000.0), (2, 5000.0))
    m_impl = np.asarray(ed.multiscale_lr(ev, (H, W), scales=scales, rate=rate), float)
    stat = sum(-2 * np.log(np.clip(np.array(ref.score([r[:3] for r in rows], rate, H, W, rr, ww)), 1e-300, 1))
               for rr, ww in scales)
    assert np.allclose(m_impl, chi2.sf(stat, 4), rtol=5e-5, atol=1e-6)


def test_waiting_time_rate_uses_in_sensor_box():
    from scipy.special import gammainc
    H, W, r, k = 5, 5, 1, 2
    rows = [(0, 0, 0), (1, 0, 10), (0, 1, 30), (4, 4, 40), (0, 0, 55)]
    ev = make(rows)
    rate = np.full(H * W, 1e-4)
    p = np.asarray(ed.waiting_time_lr(ev, (H, W), radius=r, k=k, rate=rate), float)
    # last event at the corner: 2nd previous neighbour is at t=10 -> dt = 45; Lambda = 4 pixels x 1e-4
    assert np.isclose(p[-1], gammainc(k, 4 * 1e-4 * 45), rtol=1e-6)
    assert p[0] == 1.0 and p[1] == 1.0


def test_adaptive_window_independent():
    rng = np.random.default_rng(11)
    H, W = 4, 6                       # small sensor: most events sit on the border
    rows = _random_stream(rng, H, W, 300, 1_000_000, False)
    ev = make(rows)
    rate = rng.uniform(1e-6, 1e-5, H * W)
    for r in (1, 3):
        _, w = ed.adaptive_window_us(ev, (H, W), radius=r, expected_count=16.0, rate=rate)
        assert np.isclose(w, ref.adaptive_window(rows, rate, H, W, r), rtol=1e-12)
        # the border model changes W, hence Lambda of interior events too
        legacy = legacy_edge_rate(rate, (H, W), r)
        w_legacy = float(np.clip(16.0 / np.median(legacy[ev['y'], ev['x']]), 1e3, 2e6))
        assert w > w_legacy
    # clip at both ends and the floor
    _, w = ed.adaptive_window_us(ev, (H, W), radius=1, rate=np.full(H * W, 1.0))
    assert w == 1e3
    _, w = ed.adaptive_window_us(ev, (H, W), radius=1, rate=np.full(H * W, 1e-14))
    assert w == 2e6
