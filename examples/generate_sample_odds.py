"""Generate examples/sample_odds_events.json: SYNTHETIC Odds-API-shaped prices
(Betfair back/lay, Pinnacle, a UK book) for the offline `research --demo` run.

Prices are derived from a "true" goal expectation plus noise, with a few
deliberately mispriced lines so every idea type shows up. Not real data.
"""
import json
import os
import random

from footyvalue.scoreline import score_matrix
from footyvalue.markets import all_markets

HERE = os.path.dirname(__file__)
random.seed(7)

FIXTURES = [
    ("Lions", "Eagles", 1.35, 1.05, "2026-01-10T12:30:00Z"),
    ("Bears", "Foxes", 1.10, 0.85, "2026-01-10T15:00:00Z"),
    ("Wolves", "Otters", 1.60, 1.20, "2026-01-10T15:00:00Z"),
    ("Moles", "Rabbits", 1.20, 1.00, "2026-01-10T17:30:00Z"),
    ("Eagles", "Bears", 1.40, 0.95, "2026-01-11T14:00:00Z"),
    ("Foxes", "Wolves", 1.25, 1.30, "2026-01-11T16:30:00Z"),
]


def price(p, margin):
    return round(max(1.01, 1.0 / (p * (1 + margin))), 2)


def event(home, away, lh, la, ko, i):
    m = all_markets(score_matrix(lh, la, rho=-0.05), ou_lines=(1.5, 2.5, 3.5))
    mo = m["match_odds"]
    names = {"home": home, "away": away, "draw": "Draw"}

    def h2h(margin, jitter=0.0, key="h2h"):
        return {"key": key, "outcomes": [
            {"name": names[s], "price": price(mo[s] * (1 + random.uniform(-jitter, jitter)), margin)}
            for s in ("home", "draw", "away")]}

    def totals(margin, shift=0.0):
        outs = []
        for ln in (1.5, 2.5, 3.5):
            pu = min(0.97, max(0.03, m[f"over_under_{ln}"]["under"] + shift))
            outs += [{"name": "Over", "price": price(1 - pu, margin), "point": ln},
                     {"name": "Under", "price": price(pu, margin), "point": ln}]
        return {"key": "totals", "outcomes": outs}

    # Fixture 1 and 3: the market over-rates goals (Under too big) -> trade-out ideas.
    shift = -0.02 if i in (0, 2) else 0.0
    bf_back = h2h(-0.005, 0.04 if i == 3 else 0.0)
    bf_lay = h2h(0.005, 0.0, key="h2h_lay")
    for o, ob in zip(bf_lay["outcomes"], bf_back["outcomes"]):
        o["price"] = max(o["price"], round(ob["price"] + 0.02, 2))
    return {
        "id": f"demo{i}", "sport_key": "demo_league", "commence_time": ko,
        "home_team": home, "away_team": away,
        "bookmakers": [
            {"key": "betfair_ex_uk", "title": "Betfair", "markets": [bf_back, bf_lay, totals(-0.01, shift)]},
            {"key": "pinnacle", "title": "Pinnacle", "markets": [h2h(0.025), totals(0.025)]},
            {"key": "williamhill", "title": "William Hill", "markets": [h2h(0.06), totals(0.07, shift)]},
        ],
    }


if __name__ == "__main__":
    data = {"demo_league": [event(*f, i) for i, f in enumerate(FIXTURES)]}
    with open(os.path.join(HERE, "sample_odds_events.json"), "w") as fh:
        json.dump(data, fh, indent=1)
    print("wrote sample_odds_events.json")
