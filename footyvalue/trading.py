"""Exchange trading analytics for the daily research run.

Three kinds of idea are produced for each fixture:

1. **Under trade-out at kick-off** (the core strategy)
   Back Under X.5 at the kick-off price, then lay it back ("green up") at minute
   ``t`` (10-15'). If no goal goes in, time decay shortens the Under price and
   the position is closed for a profit; if a goal goes in, the position is
   closed for a loss (or is dead if the line is already beaten).

   The important modelling choice: *outcome probabilities* come from our model,
   but *exit prices* come from the **market's** own view (the goal expectation
   implied by the current Over/Under price), because that is who we trade out
   against. With no model edge the trade is ~zero-EV minus commission and spread
   — the time decay is already priced in. Profit comes from the model believing
   goals are less likely than the market does.

2. **Pre-match price trade**
   The Betfair price is out of line with the sharp-bookmaker consensus (Pinnacle
   de-vigged where available). Back now if Betfair is bigger than sharp fair and
   expect it to shorten (lay later); lay now if it is shorter and expect a drift.

3. **Value position (hold)**
   A blended probability (model weighted with sharp-market fair) against the
   Betfair back/lay price, after commission.

Everything is per unit stake so ideas are comparable; staking is applied later.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from scipy.optimize import brentq

from .inplay import inplay_markets, remaining_fraction
from .odds import fair_probabilities
from .scoreline import score_matrix
from .markets import over_under
from .value import evaluate_selection

# Relative scoring intensity through 90 minutes. A linear ramp from 0.8 to 1.2
# puts ~13.9% of goals in the first 15 minutes, in line with published
# goal-timing studies of European leagues (goals are rarer early, more frequent
# late). Approximate — override per league if you have better data.
def DEFAULT_INTENSITY(t: float) -> float:
    return 0.8 + 0.4 * t / 90.0


def fraction_played(minute: float, intensity: Optional[Callable[[float], float]] = DEFAULT_INTENSITY) -> float:
    """Share of the match's goal expectation used up by ``minute``."""
    return 1.0 - remaining_fraction(minute, intensity=intensity)


# --------------------------------------------------------------------------- #
# Market-implied goal expectation
# --------------------------------------------------------------------------- #
def implied_total_lambda(p_under: float, line: float, home_share: float = 0.55, rho: float = 0.0) -> float:
    """Total expected goals at which P(total < line) equals ``p_under``.

    ``home_share`` splits the total between the sides (we use the model's split;
    the Over/Under price is fairly insensitive to it).
    """
    p_under = min(max(p_under, 1e-4), 1 - 1e-4)

    def f(lam):
        m = score_matrix(lam * home_share, lam * (1 - home_share), max_goals=12, rho=rho)
        return over_under(m, line)["under"] - p_under

    lo, hi = 0.05, 9.0
    if f(lo) < 0:
        return lo
    if f(hi) > 0:
        return hi
    return float(brentq(f, lo, hi, xtol=1e-6))


def _poisson(k: int, mu: float) -> float:
    return math.exp(-mu) * mu ** k / math.factorial(k)


# --------------------------------------------------------------------------- #
# 1. Under trade-out
# --------------------------------------------------------------------------- #
@dataclass
class UnderTradeOut:
    market: str
    line: float
    entry_odds: float
    exit_minute: float
    p_no_goal_model: float        # P(0 goals by exit) — the "green" scenario
    p_no_goal_market: float
    green_odds: float             # market lay price at exit if 0-0
    green_return: float           # profit per unit stake if 0-0 (after commission)
    one_goal_return: float        # per unit stake if exactly one goal (avg of 1-0/0-1)
    ev_model: float               # expected return per unit stake (model outcomes)
    ev_if_market_right: float     # same, if the market's goal rate is correct
    hold_ev_model: float          # EV of just holding to full time
    model_total_xg: float
    market_total_xg: float
    breakeven_entry: float        # min entry odds for ev_model >= 0
    notes: List[str] = field(default_factory=list)
    side: str = "under"           # "under" or "over" (Over: green_* is the 0-0 *loss* case)
    used_total_xg: float = 0.0    # model total after shrinkage toward the market

    def as_dict(self) -> dict:
        return asdict(self)


def _side_prob(lam_h, lam_a, minute, hg, ag, line, rho, intensity, side="under") -> float:
    mk = inplay_markets(lam_h, lam_a, minute, hg, ag, rho=rho, ou_lines=(line,), intensity=intensity)
    return mk[f"over_under_{line}"][side]


def _trade_ev(entry, line, minute, model_lams, market_lams, rho, commission, exit_spread, intensity,
              max_window_goals=5, side="under"):
    """Return (ev_model, ev_market, exit_odds_00, ret_00, ret_one_goal, p0_model, p0_market).

    ``side="under"``: back Under at KO, lay it back at ``minute`` (profits if 0-0).
    ``side="over"``:  back Over at KO, lay it back at ``minute`` (profits on an early goal).
    """
    frac = fraction_played(minute, intensity)
    mh, ma = market_lams
    settled_win = (entry - 1.0) * (1.0 - commission)
    outcomes = {}  # (kh, ka) -> return per unit stake
    lays = {}
    for kh in range(max_window_goals + 1):
        for ka in range(max_window_goals + 1):
            if kh + ka > line:                       # line already beaten
                outcomes[(kh, ka)] = -1.0 if side == "under" else settled_win
                continue
            p_s = _side_prob(mh, ma, minute, kh, ka, line, rho, intensity, side)
            lay = max(1.01, (1.0 / max(p_s, 1e-9)) * (1.0 + exit_spread))
            lays[(kh, ka)] = lay
            ret = entry / lay - 1.0
            if ret > 0:
                ret *= (1.0 - commission)
            outcomes[(kh, ka)] = ret
    tail = -1.0 if side == "under" else settled_win

    def ev(lams):
        lh, la = lams[0] * frac, lams[1] * frac
        tot, mass = 0.0, 0.0
        for (kh, ka), r in outcomes.items():
            p = _poisson(kh, lh) * _poisson(ka, la)
            tot += p * r
            mass += p
        return tot + (1.0 - mass) * tail

    p0m = math.exp(-(model_lams[0] + model_lams[1]) * frac)
    p0k = math.exp(-(mh + ma) * frac)
    one = 0.5 * (outcomes.get((1, 0), tail) + outcomes.get((0, 1), tail))
    return ev(model_lams), ev(market_lams), lays[(0, 0)], outcomes[(0, 0)], one, p0m, p0k


def goals_tradeout(
    model_lams: Tuple[float, float],
    entry_odds: float,
    line: float,
    *,
    side: str = "under",
    market_fair_prob: Optional[float] = None,
    exit_minute: float = 12.0,
    rho: float = 0.0,
    commission: float = 0.05,
    exit_spread: float = 0.02,
    model_weight: float = 1.0,
    intensity: Optional[Callable[[float], float]] = DEFAULT_INTENSITY,
) -> "UnderTradeOut":
    """Analyse backing ``side`` (Under/Over) ``line`` at kick-off and laying it
    back at ``exit_minute``.

    ``market_fair_prob`` is the de-vigged market probability of ``side``. If
    omitted, ``1/entry_odds`` is used (entry price assumed fair).
    ``model_weight`` shrinks the model's total goal expectation toward the
    market's (1.0 = pure model). Outcome probabilities use the shrunk total;
    exit prices always use the market's own view.
    ``exit_spread`` is how much worse than fair the lay-off is matched.
    """
    if side not in ("under", "over"):
        raise ValueError("side must be 'under' or 'over'")
    lam_h, lam_a = model_lams
    share = lam_h / (lam_h + lam_a)
    p_mkt = market_fair_prob if market_fair_prob else 1.0 / entry_odds
    p_mkt_under = p_mkt if side == "under" else 1.0 - p_mkt
    mkt_total = implied_total_lambda(p_mkt_under, line, home_share=share, rho=rho)
    market_lams = (mkt_total * share, mkt_total * (1 - share))
    raw_total = lam_h + lam_a
    used_total = model_weight * raw_total + (1.0 - model_weight) * mkt_total
    used_lams = (used_total * share, used_total * (1 - share))

    ev_m, ev_k, exit_00, ret_00, one, p0m, p0k = _trade_ev(
        entry_odds, line, exit_minute, used_lams, market_lams, rho, commission, exit_spread, intensity,
        side=side)

    p_side_model = over_under(score_matrix(*used_lams, max_goals=12, rho=rho), line)[side]
    hold = p_side_model * (entry_odds - 1) * (1 - commission) - (1 - p_side_model)

    def f(o):
        return _trade_ev(o, line, exit_minute, used_lams, market_lams, rho, commission,
                         exit_spread, intensity, side=side)[0]
    try:
        lo, hi = 1.02, 20.0
        be = brentq(f, lo, hi, xtol=1e-3) if f(lo) < 0 < f(hi) else (lo if f(lo) >= 0 else float("inf"))
    except ValueError:
        be = float("inf")

    label = side.capitalize()
    notes = []
    if p_side_model > p_mkt + 0.03:
        notes.append(f"model rates {label} {p_side_model:.0%} vs market {p_mkt:.0%}")
    if abs(raw_total - mkt_total) > 0.15:
        notes.append(f"raw model xG {raw_total:.2f} vs market-implied {mkt_total:.2f}"
                     + (f" (used {used_total:.2f})" if model_weight < 1 else ""))
    return UnderTradeOut(
        market=f"over_under_{line}", line=line, entry_odds=entry_odds, exit_minute=exit_minute,
        p_no_goal_model=p0m, p_no_goal_market=p0k, green_odds=exit_00, green_return=ret_00,
        one_goal_return=one, ev_model=ev_m, ev_if_market_right=ev_k, hold_ev_model=hold,
        model_total_xg=raw_total, market_total_xg=mkt_total, breakeven_entry=be, notes=notes,
        side=side, used_total_xg=used_total,
    )


def under_tradeout(model_lams, entry_odds, line, *, market_fair_under=None, **kw) -> "UnderTradeOut":
    """Back Under at KO, lay off at ``exit_minute`` (see :func:`goals_tradeout`)."""
    return goals_tradeout(model_lams, entry_odds, line, side="under", market_fair_prob=market_fair_under, **kw)


# --------------------------------------------------------------------------- #
# Sharp consensus
# --------------------------------------------------------------------------- #
SHARP_BOOKS = ("pinnacle",)
EXCHANGE_BOOKS = ("betfair_ex_uk", "betfair_ex_eu", "betfair_ex_au")


def sharp_fair(books: Dict[str, Dict[str, Dict[str, float]]], market: str) -> Tuple[Optional[Dict[str, float]], str]:
    """De-vigged fair probabilities for ``market``.

    Prefer a sharp book (Pinnacle); otherwise the median of every non-exchange
    book's de-vigged probabilities. Returns ``(probs, source_label)``.
    """
    for b in SHARP_BOOKS:
        prices = books.get(b, {}).get(market)
        if prices and _complete(market, prices):
            return fair_probabilities(_strip(prices), method="shin"), b
    per_book = []
    for b, mk in books.items():
        if b in EXCHANGE_BOOKS:
            continue
        prices = mk.get(market)
        if prices and _complete(market, prices):
            per_book.append(fair_probabilities(_strip(prices), method="shin"))
    if len(per_book) >= 2:
        sels = per_book[0].keys()
        med = {s: statistics.median(p[s] for p in per_book if s in p) for s in sels}
        tot = sum(med.values())
        return {s: v / tot for s, v in med.items()}, f"consensus({len(per_book)})"
    return None, ""


def _strip(prices: Dict[str, float]) -> Dict[str, float]:
    return {k: v for k, v in prices.items() if v and v > 1.0}


def _complete(market: str, prices: Dict[str, float]) -> bool:
    need = {"match_odds": 3, "btts": 2}.get(market, 2)
    return len(_strip(prices)) >= need


def exchange_mid_fair(back: Dict[str, float], lay: Dict[str, float]) -> Optional[Dict[str, float]]:
    """Fair probabilities from the exchange back/lay mid-prices."""
    sels = [s for s in back if s in lay and back[s] > 1 and lay[s] > 1]
    if len(sels) < 2:
        return None
    mids = {s: 2.0 / (1.0 / back[s] + 1.0 / lay[s]) for s in sels}
    return fair_probabilities(mids, method="shin")


# --------------------------------------------------------------------------- #
# 2. Pre-match price trades
# --------------------------------------------------------------------------- #
@dataclass
class PriceTrade:
    market: str
    selection: str
    action: str              # "BACK now -> LAY later" | "LAY now -> BACK later"
    entry_odds: float
    target_odds: float       # sharp fair price we expect convergence toward
    gap: float               # % mispricing vs sharp fair
    green_return: float      # per unit back stake if target is hit (after comm.)
    model_agrees: bool
    model_prob: float
    sharp_prob: float
    sharp_source: str

    def as_dict(self) -> dict:
        return asdict(self)


def prematch_price_trades(
    market: str,
    bf_back: Dict[str, float],
    bf_lay: Dict[str, float],
    sharp: Dict[str, float],
    sharp_source: str,
    model: Dict[str, float],
    *,
    min_gap: float = 0.03,
    commission: float = 0.05,
) -> List[PriceTrade]:
    """Flag Betfair prices that sit outside the sharp fair price by ``min_gap``."""
    out = []
    for sel, p in sharp.items():
        if p <= 0:
            continue
        fair = 1.0 / p
        mp = float(model.get(sel, float("nan")))
        b = bf_back.get(sel)
        if b and b > 1 and b >= fair * (1 + min_gap):
            green = (b / fair - 1.0) * (1 - commission)
            out.append(PriceTrade(market, sel, "BACK now -> LAY later", b, fair, b / fair - 1, green,
                                  bool(mp == mp and mp > 1 / b), mp, p, sharp_source))
        l = bf_lay.get(sel)
        if l and l > 1 and l <= fair / (1 + min_gap):
            # Lay at l, back later at fair: profit per unit backer stake.
            green = (fair / l - 1.0) * (1 - commission)  # per unit of later back stake equiv.
            out.append(PriceTrade(market, sel, "LAY now -> BACK later", l, fair, fair / l - 1, green,
                                  bool(mp == mp and mp < 1 / l), mp, p, sharp_source))
    out.sort(key=lambda t: t.gap, reverse=True)
    return out


# --------------------------------------------------------------------------- #
# 3. Value positions (hold)
# --------------------------------------------------------------------------- #
def blend(model: Dict[str, float], market: Optional[Dict[str, float]], model_weight: float) -> Dict[str, float]:
    """Linear pool of model and market-fair probabilities, renormalised."""
    if not market:
        return dict(model)
    sels = [s for s in market if s in model]
    raw = {s: model_weight * model[s] + (1 - model_weight) * market[s] for s in sels}
    tot = sum(raw.values())
    return {s: v / tot for s, v in raw.items()} if tot > 0 else raw


def value_positions(market, blended, bf_back, bf_lay, *, commission=0.05, min_ev=0.03, kelly_cap=0.1, bankroll=0.0):
    out = []
    for sel, p in blended.items():
        opp = evaluate_selection(market, sel, p, back_odds=bf_back.get(sel), lay_odds=bf_lay.get(sel),
                                 back_bookmaker="Betfair", lay_bookmaker="Betfair", commission=commission,
                                 min_ev=min_ev, kelly_cap=kelly_cap, bankroll=bankroll)
        if opp:
            out.append(opp)
    return out
