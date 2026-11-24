import json
import os
from datetime import date, datetime, timezone

import pytest

from footyvalue.data.football_data import load_matches_auto
from footyvalue.data.odds_api import parse_event_books
from footyvalue.leagues import LEAGUES_BY_KEY, history_urls, season_code
from footyvalue.ratings import fit_dixon_coles
from footyvalue.data.football_data import load_matches_csv
from footyvalue.research import (FileOddsSource, LeagueModel, ResearchConfig, build_shortlist,
                                 run_research, write_outputs)
from footyvalue.leagues import League
from footyvalue.teams import resolve
from footyvalue.trading import (blend, fraction_played, implied_total_lambda, prematch_price_trades,
                                sharp_fair, under_tradeout)

EX = os.path.join(os.path.dirname(__file__), "..", "examples")


# --- leagues / data ---------------------------------------------------------
def test_season_code_and_urls():
    assert season_code(date(2026, 11, 24)) == "2627"
    assert season_code(date(2027, 3, 1)) == "2627"
    urls = history_urls(LEAGUES_BY_KEY["soccer_epl"], date(2026, 11, 24), seasons=2)
    assert urls[0].endswith("/mmz4281/2627/E0.csv") and urls[1].endswith("/mmz4281/2526/E0.csv")
    assert history_urls(LEAGUES_BY_KEY["soccer_austria_bundesliga"], date(2026, 11, 24))[0].endswith("/new/AUT.csv")


def test_load_matches_auto_both_schemas():
    main = "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG\nE0,16/08/2025,Liverpool,Bournemouth,4,2\n"
    extra = "﻿Country,League,Season,Date,Time,Home,Away,HG,AG,Res\nAustria,Bundesliga,2025/2026,02/08/2025,16:00,Rapid Vienna,Ried,2,1,H\n"
    assert load_matches_auto(main)[0].home == "Liverpool"
    m = load_matches_auto(extra)[0]
    assert (m.home, m.away, m.home_goals, m.away_goals) == ("Rapid Vienna", "Ried", 2, 1)


# --- team names -------------------------------------------------------------
@pytest.mark.parametrize("feed,expected", [
    ("Manchester United", "Man United"),
    ("Nottingham Forest", "Nott'm Forest"),
    ("Brighton and Hove Albion", "Brighton"),
    ("Arsenal", "Arsenal"),
    ("Eintracht Frankfurt", "Ein Frankfurt"),
    ("Atlético Madrid", "Ath Madrid"),
    ("Bayern Munich", "Bayern Munich"),
    ("Chelsea FC", "Chelsea"),
])
def test_resolve_names(feed, expected):
    known = ["Man United", "Man City", "Nott'm Forest", "Brighton", "Arsenal", "Chelsea",
             "Ein Frankfurt", "Ath Madrid", "Bayern Munich", "Real Madrid"]
    assert resolve(feed, known) == expected


def test_resolve_unknown_returns_none():
    assert resolve("Some Random Club", ["Arsenal", "Chelsea", "Everton"]) is None


# --- odds parsing -------------------------------------------------------------
def test_parse_event_books_lay_and_totals():
    ev = {"home_team": "A", "away_team": "B", "bookmakers": [
        {"key": "betfair_ex_uk", "markets": [
            {"key": "h2h", "outcomes": [{"name": "A", "price": 2.0}, {"name": "B", "price": 4.0},
                                        {"name": "Draw", "price": 3.5}]},
            {"key": "h2h_lay", "outcomes": [{"name": "A", "price": 2.02}, {"name": "B", "price": 4.1},
                                            {"name": "Draw", "price": 3.55}]},
            {"key": "totals", "outcomes": [{"name": "Over", "price": 1.9, "point": 2.5},
                                           {"name": "Under", "price": 2.0, "point": 2.5}]}]}]}
    b = parse_event_books(ev)["betfair_ex_uk"]
    assert b["match_odds"] == {"home": 2.0, "away": 4.0, "draw": 3.5}
    assert b["match_odds__lay"]["home"] == 2.02
    assert b["over_under_2.5"] == {"over": 1.9, "under": 2.0}


# --- trading maths ------------------------------------------------------------
def test_goal_timing_profile():
    assert 0.13 < fraction_played(15) < 0.15
    assert fraction_played(90) == pytest.approx(1.0)


def test_implied_total_lambda_roundtrip():
    from footyvalue.scoreline import score_matrix
    from footyvalue.markets import over_under
    p = over_under(score_matrix(1.4, 1.1, max_goals=12), 2.5)["under"]
    assert implied_total_lambda(p, 2.5, home_share=1.4 / 2.5) == pytest.approx(2.5, abs=1e-3)


def test_tradeout_is_zero_ev_without_edge_or_costs():
    # Fair entry, model == market, no commission/spread -> martingale, EV 0.
    r = under_tradeout((1.3, 1.0), 2.0, 2.5, market_fair_under=0.5, exit_minute=12,
                       commission=0.0, exit_spread=0.0)
    assert abs(r.ev_if_market_right) < 1e-4


def test_tradeout_costs_make_no_edge_negative_and_edge_positive():
    no_edge = under_tradeout((1.3, 1.0), 2.0, 2.5, market_fair_under=0.5)
    assert no_edge.ev_if_market_right < 0
    edge = under_tradeout((0.9, 0.7), 2.0, 2.5, market_fair_under=0.5)
    assert edge.ev_model > 0 and edge.p_no_goal_model > edge.p_no_goal_market
    assert edge.green_return > 0 > edge.one_goal_return
    assert edge.green_odds < 2.0


def test_sharp_fair_prefers_pinnacle_then_consensus():
    books = {"pinnacle": {"match_odds": {"home": 2.0, "draw": 3.4, "away": 4.0}},
             "bet365": {"match_odds": {"home": 1.9, "draw": 3.3, "away": 3.9}}}
    probs, src = sharp_fair(books, "match_odds")
    assert src == "pinnacle" and sum(probs.values()) == pytest.approx(1.0)
    del books["pinnacle"]
    books["williamhill"] = {"match_odds": {"home": 1.95, "draw": 3.3, "away": 3.8}}
    probs, src = sharp_fair(books, "match_odds")
    assert src.startswith("consensus")


def test_price_trades_both_directions():
    sharp = {"home": 0.5, "draw": 0.25, "away": 0.25}
    t = prematch_price_trades("match_odds", {"home": 2.2}, {"away": 3.7}, sharp, "pinnacle",
                              {"home": 0.52, "draw": 0.24, "away": 0.24})
    actions = {(x.selection, x.action.split()[0]) for x in t}
    assert ("home", "BACK") in actions and ("away", "LAY") in actions


def test_blend_normalises():
    b = blend({"a": 0.6, "b": 0.4}, {"a": 0.5, "b": 0.5}, 0.4)
    assert b["a"] == pytest.approx(0.54) and sum(b.values()) == pytest.approx(1.0)


# --- pipeline -----------------------------------------------------------------
def _demo_run(cfg=None):
    cfg = cfg or ResearchConfig()
    demo = League("demo_league", "Demo", "X", "DEMO")
    matches = load_matches_csv(os.path.join(EX, "sample_history.csv"))
    ratings = fit_dixon_coles(matches)
    lm = LeagueModel(demo, ratings, {t: 99 for t in ratings.teams}, len(matches))
    return run_research(cfg, FileOddsSource(os.path.join(EX, "sample_odds_events.json")),
                        fetch_history=lambda u: "", now=datetime(2026, 1, 10, 9, tzinfo=timezone.utc),
                        league_models={"demo_league": lm}, leagues=[demo])


def test_demo_pipeline_end_to_end(tmp_path):
    res = _demo_run()
    assert len(res.reports) == 6 and not any(r.skipped for r in res.reports)
    assert res.shortlist
    j, m = write_outputs(res, str(tmp_path))
    data = json.load(open(j))
    assert data["shortlist"] and "Quant trade sheet" in open(m).read()


def test_shortlist_respects_risk_caps():
    cfg = ResearchConfig(bankroll=1000, max_stake_pct=0.02, max_fixture_pct=0.03, max_daily_pct=0.05)
    res = _demo_run(cfg)
    total = sum(i["stake"] for i in res.shortlist)
    assert total <= 50.0 + 1e-6
    per = {}
    for i in res.shortlist:
        assert i["stake"] <= 20.0 + 1e-6
        per[i["fixture"]] = per.get(i["fixture"], 0) + i["stake"]
    assert all(v <= 30.0 + 1e-6 for v in per.values())
    keys = [(i["fixture"], i["detail"].get("market"),
             "under" if i["type"] == "UNDER TRADE-OUT" else i["detail"].get("selection")) for i in res.shortlist]
    assert len(keys) == len(set(keys))


def test_unmatched_team_is_skipped_not_priced():
    from footyvalue.research import analyse_fixture
    from footyvalue.data.odds_api import EventBooks
    demo = League("demo_league", "Demo", "X", "DEMO")
    ratings = fit_dixon_coles(load_matches_csv(os.path.join(EX, "sample_history.csv")))
    lm = LeagueModel(demo, ratings, {}, 0)
    rep = analyse_fixture(EventBooks("x", "demo_league", "Zzyzx United", "Lions", "2026-01-10T15:00:00Z"),
                          lm, ResearchConfig())
    assert rep.skipped and "Zzyzx" in rep.skipped
