"""Reference implementation of Eqs. (2)-(4) and of the adaptive window by explicit enumeration.

Written without calling event_driven, NumPy padding or box filters: the neighbourhood of an event is the
list of in-sensor pixel coordinates (x', y') with |x' - x| <= r and |y' - y| <= r, and both the observed
count (Eq. (2)) and the expected count (Eq. (3)) are taken over that one list.
"""
import math


def neighbourhood(x, y, H, W, r):
    """In-sensor (x', y') of the (2r+1)^2 box centred on (x, y), centre pixel included."""
    return [(xx, yy) for yy in range(y - r, y + r + 1) for xx in range(x - r, x + r + 1)
            if 0 <= xx < W and 0 <= yy < H]


def rate_sum(rate, x, y, H, W, r):
    """sum of lambda over the neighbourhood; rate is indexed y * W + x (events per microsecond)."""
    return sum(rate[yy * W + xx] for xx, yy in neighbourhood(x, y, H, W, r))


def prior_counts(events, H, W, r, window_us):
    """N_i of Eq. (2): earlier events in stable time order (j < i), t_i - W <= t_j <= t_i, in the neighbourhood."""
    out = []
    for i, (xi, yi, ti) in enumerate(events):
        nb = set(neighbourhood(xi, yi, H, W, r))
        out.append(sum(1 for j in range(i) if (events[j][0], events[j][1]) in nb
                       and ti - window_us <= events[j][2] <= ti))
    return out


def upper_tail(n, lam):
    """Pr(X >= n), X ~ Poisson(lam), by the finite sum; 1 for n <= 0."""
    if n <= 0:
        return 1.0
    return 1.0 - sum(math.exp(-lam) * lam ** j / math.factorial(j) for j in range(int(n)))


def score(events, rate, H, W, r, window_us, floor=1e-3, polarity_factor=1.0):
    """P_i of Eq. (4) with Lambda_i = max(polarity_factor * W * rate_sum, floor)."""
    n = prior_counts(events, H, W, r, window_us)
    return [upper_tail(n[i], max(polarity_factor * window_us * rate_sum(rate, e[0], e[1], H, W, r), floor))
            for i, e in enumerate(events)]


def median(v):
    s = sorted(v)
    m = len(s)
    return s[m // 2] if m % 2 else 0.5 * (s[m // 2 - 1] + s[m // 2])


def adaptive_window(events, rate, H, W, r, k=16.0, w_min=1e3, w_max=2e6, floor=1e-12):
    """W = clip(k / max(median over events of the rate sum, floor), w_min, w_max)."""
    med = median([rate_sum(rate, e[0], e[1], H, W, r) for e in events])
    return min(max(k / max(med, floor), w_min), w_max)
