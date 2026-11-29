"""Odds <-> probability utilities and overround (vig) removal.

The market's quoted decimal odds imply probabilities ``1/O`` that sum to more
than 1 — the excess is the bookmaker's margin ("overround"/"vig"). Removing it
gives the market's *fair* probability estimate, which is a useful sanity-check
baseline to compare your own model against.
"""

from __future__ import annotations

from typing import Dict, List


def decimal_to_prob(odds: float) -> float:
    """Implied (gross) probability of decimal odds."""
    if odds <= 0:
        raise ValueError("Decimal odds must be positive")
    return 1.0 / odds


def prob_to_decimal(prob: float) -> float:
    """Fair decimal odds for a probability."""
    if prob <= 0:
        return float("inf")
    return 1.0 / prob


def overround(odds: List[float]) -> float:
    """Total booked percentage minus 1 (the margin). 0 == a fair book."""
    return sum(1.0 / o for o in odds) - 1.0


def remove_overround_proportional(odds: List[float]) -> List[float]:
    """Fair probabilities via proportional normalisation of ``1/O``.

    Simple and robust; assumes the margin is applied proportionally across
    outcomes.
    """
    raw = [1.0 / o for o in odds]
    total = sum(raw)
    if total <= 0:
        raise ValueError("Invalid odds")
    return [r / total for r in raw]


def remove_overround_shin(odds: List[float], max_iter: int = 100, tol: float = 1e-12) -> List[float]:
    """Fair probabilities via Shin's (1992) model.

    Shin attributes the margin to a share ``z`` of insider money, which loads
    more of the margin onto longshots than proportional scaling does (so a
    17.0 outsider's fair chance comes out *lower*). We solve for the ``z`` at
    which the Shin probabilities sum to 1::

        p_i(z) = (sqrt(z^2 + 4 (1 - z) pi_i^2 / B) - z) / (2 (1 - z))

    with ``pi_i = 1/O_i`` and ``B = sum(pi_i)``. Falls back to proportional
    normalisation for a book with no margin (or a negative one).
    """
    raw = [1.0 / o for o in odds]
    booksum = sum(raw)
    if booksum <= 0:
        raise ValueError("Invalid odds")
    if booksum <= 1.0 + 1e-12 or len(raw) < 2:
        return remove_overround_proportional(odds)

    def probs(z):
        return [((z * z + 4.0 * (1.0 - z) * pi * pi / booksum) ** 0.5 - z) / (2.0 * (1.0 - z)) for pi in raw]

    def excess(z):
        return sum(probs(z)) - 1.0

    lo, hi = 0.0, 0.5
    if excess(lo) * excess(hi) > 0:
        return remove_overround_proportional(odds)
    for _ in range(max_iter):          # bisection: monotone, robust
        mid = 0.5 * (lo + hi)
        if excess(lo) * excess(mid) <= 0:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    p = probs(0.5 * (lo + hi))
    t = sum(p)
    return [x / t for x in p]


def fair_probabilities(odds: Dict[str, float], method: str = "proportional") -> Dict[str, float]:
    """Return ``{selection: fair probability}`` with the margin removed."""
    selections = list(odds.keys())
    values = [odds[s] for s in selections]
    if method == "shin":
        fair = remove_overround_shin(values)
    elif method == "proportional":
        fair = remove_overround_proportional(values)
    else:
        raise ValueError(f"Unknown method: {method}")
    return dict(zip(selections, fair))
