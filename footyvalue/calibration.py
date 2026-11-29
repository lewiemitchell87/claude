"""Out-of-sample check: does the model add anything to the market's prices?

Fits ratings on everything before ``cutoff`` and, for matches on/after it,
compares Brier scores of blends ``w * model + (1 - w) * market`` for Match Odds
(1X2) and Under 2.5, using football-data.co.uk Pinnacle (or market-average)
prices. ``prices="closing"`` uses closing odds (the kick-off price, which is
what trade-outs at KO trade against); ``prices="early"`` uses the earlier
quoted odds (closer to a ~24h-ahead price).

The weight with the lowest Brier score is the evidence-based setting for
``ResearchConfig.model_weight`` / ``goals_model_weight``. A best weight of 0
means the model adds no information beyond the market.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Callable, Dict, List, Sequence

import numpy as np

from .data.football_data import load_matches_auto
from .markets import over_under
from .odds import fair_probabilities
from .ratings import Match, fit_dixon_coles
from .scoreline import score_matrix

DEFAULT_GROUPS: Dict[str, List[str]] = {
    "England": ["E0", "E1", "E2", "E3", "EC"],
    "Scotland": ["SC0", "SC1"],
    "Spain": ["SP1", "SP2"],
    "Italy": ["I1", "I2"],
    "Germany": ["D1", "D2"],
    "France": ["F1", "F2"],
}

_KEYS = {
    "closing": {"mo": [("PSCH", "AvgCH"), ("PSCD", "AvgCD"), ("PSCA", "AvgCA")],
                "ou": [("PC>2.5", "AvgC>2.5"), ("PC<2.5", "AvgC<2.5")]},
    "early": {"mo": [("PSH", "AvgH"), ("PSD", "AvgD"), ("PSA", "AvgA")],
              "ou": [("P>2.5", "Avg>2.5"), ("P<2.5", "Avg<2.5")]},
}
WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.0)


@dataclass
class CalibrationResult:
    n_match_odds: int
    n_totals: int
    match_odds_brier: Dict[float, float]
    under25_brier: Dict[float, float]

    @property
    def best_match_odds_weight(self) -> float:
        return min(self.match_odds_brier, key=self.match_odds_brier.get)

    @property
    def best_goals_weight(self) -> float:
        return min(self.under25_brier, key=self.under25_brier.get)


def _get(row, pairs):
    out = []
    for a, b in pairs:
        v = row.get(a) or row.get(b)
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            return None
    return out


def season_codes(d: date, n: int = 2) -> List[str]:
    start = d.year if d.month >= 7 else d.year - 1
    return [f"{(start - k) % 100:02d}{(start - k + 1) % 100:02d}" for k in range(n)]


def run_calibration(fetch: Callable[[str], str], cutoff: date, *, prices: str = "closing",
                    groups: Dict[str, Sequence[str]] = DEFAULT_GROUPS, xi: float = 0.0019,
                    weights: Sequence[float] = WEIGHTS) -> CalibrationResult:
    keys = _KEYS[prices]
    pm, pk, y = [], [], []        # 1X2
    um, uk, uy = [], [], []       # Under 2.5
    seasons = season_codes(cutoff)
    for codes in groups.values():
        train, test = [], []
        for code in codes:
            for s in seasons:
                try:
                    txt = fetch(f"https://www.football-data.co.uk/mmz4281/{s}/{code}.csv")
                except Exception:
                    continue
                train += [m for m in load_matches_auto(txt)
                          if m.match_date and cutoff - timedelta(days=760) <= m.match_date < cutoff]
                if s != seasons[0]:
                    continue
                for row in csv.DictReader(io.StringIO(txt.lstrip("﻿"))):
                    d = Match.parse_date(row.get("Date"))
                    if d and d >= cutoff and row.get("FTHG", "") != "":
                        test.append(row)
        if len(train) < 50:
            continue
        r = fit_dixon_coles(train, xi=xi)
        for row in test:
            h, a = row["HomeTeam"].strip(), row["AwayTeam"].strip()
            if h not in r.attack or a not in r.attack:
                continue
            lh, la = r.expected_goals(h, a)
            goals = int(float(row["FTHG"])) + int(float(row["FTAG"]))
            mo = _get(row, keys["mo"])
            if mo and row.get("FTR") in ("H", "D", "A"):
                m = r.market_probabilities(h, a)["match_odds"]
                pm.append([m["home"], m["draw"], m["away"]])
                fp = fair_probabilities({"h": mo[0], "d": mo[1], "a": mo[2]}, method="shin")
                pk.append([fp["h"], fp["d"], fp["a"]])
                y.append([row["FTR"] == "H", row["FTR"] == "D", row["FTR"] == "A"])
            ou = _get(row, keys["ou"])
            if ou:
                um.append(over_under(score_matrix(lh, la, rho=r.rho), 2.5)["under"])
                uk.append(fair_probabilities({"o": ou[0], "u": ou[1]}, method="shin")["u"])
                uy.append(1.0 if goals < 2.5 else 0.0)
    PM, PK, Y = np.array(pm), np.array(pk), np.array(y, float)
    UM, UK, UY = np.array(um), np.array(uk), np.array(uy)
    mo_b = {w: float(np.mean(np.sum((w * PM + (1 - w) * PK - Y) ** 2, axis=1))) for w in weights} if len(Y) else {}
    u_b = {w: float(np.mean((w * UM + (1 - w) * UK - UY) ** 2)) for w in weights} if len(UY) else {}
    return CalibrationResult(len(Y), len(UY), mo_b, u_b)
