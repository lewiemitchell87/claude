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


# --- fixes from the first live runs -------------------------------------------
@pytest.mark.parametrize("feed,expected", [
    ("Celta Fortuna", "Celta B"),          # was mis-matched to La Coruna
    ("Deportivo La Coruña", "La Coruna"),
    ("Union Saint-Gilloise", "St. Gilloise"),
    ("Basaksehir", "Buyuksehyr"),
    ("Erzurum BB", "Erzurumspor"),
    ("Vitória SC", "Guimaraes"),
    (" Zagłębie Lubin", "Zaglebie"),       # leading space + Polish ł
    ("Bodø/Glimt", "Bodo/Glimt"),
])
def test_resolve_live_run_names(feed, expected):
    known = ["Celta B", "Celta", "La Coruna", "St. Gilloise", "Gent", "Buyuksehyr", "Erzurumspor",
             "Guimaraes", "Zaglebie", "Zaglebie Sosnowiec", "Bodo/Glimt", "Molde"]
    assert resolve(feed, known) == expected


def test_fuzzy_needs_shared_word_and_respects_reserves():
    assert resolve("Celta Fortuna", ["La Coruna", "Oviedo"]) is None
    assert resolve("Real Madrid Castilla", ["Real Madrid", "Getafe"]) is None
    assert resolve("Real Sociedad B", ["Sociedad", "Sociedad B"]) == "Sociedad B"


def test_shin_shrinks_longshot_versus_proportional():
    from footyvalue.odds import fair_probabilities
    odds = {"home": 1.22, "draw": 7.0, "away": 17.0}
    prop, shin = fair_probabilities(odds), fair_probabilities(odds, method="shin")
    assert shin["away"] < prop["away"] and shin["home"] > prop["home"]
    assert sum(shin.values()) == pytest.approx(1.0)


def test_over_tradeout_zero_ev_without_edge_and_mirrors_under():
    from footyvalue.trading import goals_tradeout
    r = goals_tradeout((1.3, 1.0), 2.0, 2.5, side="over", market_fair_prob=0.5, exit_minute=15,
                       commission=0.0, exit_spread=0.0)
    assert abs(r.ev_if_market_right) < 1e-4
    assert r.green_return < 0 < r.one_goal_return      # Over loses if 0-0, wins on a goal


def test_goals_model_weight_shrinks_toward_market():
    from footyvalue.trading import goals_tradeout
    full = goals_tradeout((0.9, 0.7), 2.0, 2.5, market_fair_prob=0.5, model_weight=1.0)
    half = goals_tradeout((0.9, 0.7), 2.0, 2.5, market_fair_prob=0.5, model_weight=0.5)
    assert full.ev_model > half.ev_model > half.ev_if_market_right
    assert full.market_total_xg > half.used_total_xg > 1.6


def _event(books):
    from footyvalue.data.odds_api import EventBooks
    return EventBooks("x", "demo_league", "Lions", "Eagles", "2026-01-10T15:00:00Z", books)


def _lm():
    demo = League("demo_league", "Demo", "X", "DEMO")
    ratings = fit_dixon_coles(load_matches_csv(os.path.join(EX, "sample_history.csv")))
    return LeagueModel(demo, ratings, {t: 99 for t in ratings.teams}, 0)


def test_totals_entry_prefers_matchbook_over_bookmakers():
    from footyvalue.research import analyse_fixture
    books = {"williamhill": {"over_under_2.5": {"over": 1.5, "under": 3.6}},
             "matchbook": {"over_under_2.5": {"over": 1.45, "under": 3.4}},
             "pinnacle": {"over_under_2.5": {"over": 1.40, "under": 3.05}}}
    rep = analyse_fixture(_event(books), _lm(), ResearchConfig(min_tradeout_ev=-1.0))
    srcs = {(t["side"], t["price_source"], t["entry_odds"]) for t in rep.tradeouts if t["line"] == 2.5}
    assert ("under", "matchbook", 3.4) in srcs and ("over", "matchbook", 1.45) in srcs
    books["betfair_ex_uk"] = {"over_under_2.5": {"over": 1.46, "under": 3.45}}
    rep = analyse_fixture(_event(books), _lm(), ResearchConfig(min_tradeout_ev=-1.0))
    assert {t["price_source"] for t in rep.tradeouts if t["line"] == 2.5} == {"betfair_ex_uk"}


def test_value_filters_drop_longshots():
    from footyvalue.research import analyse_fixture
    books = {"betfair_ex_uk": {"match_odds": {"home": 1.3, "draw": 6.0, "away": 30.0},
                               "match_odds__lay": {"home": 1.31, "draw": 6.2, "away": 32.0}},
             "pinnacle": {"match_odds": {"home": 1.28, "draw": 5.8, "away": 13.0}}}
    rep = analyse_fixture(_event(books), _lm(), ResearchConfig(min_value_ev=0.0, min_price_gap=0.0))
    assert all(v["odds"] <= 8.0 for v in rep.value)
    assert all(p["entry_odds"] <= 8.0 for p in rep.price_trades)


def test_shortlist_one_goals_position_per_fixture_and_value_budget():
    cfg = ResearchConfig(bankroll=4000, commission=0.02)
    res = _demo_run(cfg)
    goals = [(i["fixture"]) for i in res.shortlist if i["detail"].get("market", "").startswith("over_under")]
    assert len(goals) == len(set(goals))
    value = sum(i["stake"] for i in res.shortlist if i["budget"] == "value")
    assert value <= cfg.bankroll * cfg.max_daily_pct * cfg.max_value_share + 1e-6


# --- BBC club feeds -------------------------------------------------------------
def test_news_feeds_cover_all_clubs():
    from footyvalue.news_feeds import CLUBS, all_feeds, feed_url
    eng = sum(len(CLUBS[d]) for d in ("Premier League", "Championship", "League One", "League Two"))
    sco = sum(len(v) for k, v in CLUBS.items() if k.startswith("Scottish"))
    assert (eng, sco) == (92, 42)
    urls = [u for _, _, u in all_feeds()]
    assert len(set(urls)) == len(urls)
    assert feed_url("Man United").endswith("/teams/manchester-united/rss.xml")


def test_parse_feed_flags_team_news():
    from footyvalue.news_feeds import parse_feed
    xml = """<rss><channel>
      <item><title>Striker ruled out for six weeks with hamstring injury</title><description>x</description>
        <link>https://www.bbc.co.uk/sport/football/1</link><pubDate>Sun, 29 Nov 2026 10:00:00 GMT</pubDate></item>
      <item><title>Club unveil new away kit</title><description>y</description>
        <link>https://www.bbc.co.uk/sport/football/2</link><pubDate>Sun, 29 Nov 2026 09:00:00 GMT</pubDate></item>
    </channel></rss>"""
    hs = parse_feed(xml, "Exeter")
    assert [h.relevant for h in hs] == [True, False]
    assert hs[0].published.startswith("2026-11-29T10:00")


def test_news_watch_groups_new_headlines_by_fixture(monkeypatch, capsys, tmp_path):
    import requests
    from footyvalue import cli
    from footyvalue.data import odds_api
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")
    rss = (f"<rss><channel><item><title>Striker ruled out of Exeter clash</title><description>d</description>"
           f"<link>https://www.bbc.co.uk/sport/football/x</link><pubDate>{now}</pubDate></item>"
           f"<item><title>New kit launched</title><description>k</description><link>l</link>"
           f"<pubDate>{now}</pubDate></item></channel></rss>")

    class Resp:
        text = rss
        content = rss.encode("utf-8")
        def raise_for_status(self): pass

    monkeypatch.setenv("ODDS_API_KEY", "dummy")
    monkeypatch.setattr(requests, "get", lambda url, **kw: Resp())
    monkeypatch.setattr(odds_api.OddsApiResearchClient, "list_events",
                        lambda self, sport, a, b: [{"home_team": "Exeter City", "away_team": "Crawley Town",
                                                    "commence_time": "2026-12-01T19:45:00Z"}]
                        if sport == "soccer_england_league2" else [])
    out = tmp_path / "nw.json"
    assert cli.main(["news-watch", "--json", str(out)]) == 0
    data = json.load(open(out))
    assert len(data["fixtures"]) == 1
    fx = data["fixtures"][0]
    assert fx["fixture"] == "Exeter City v Crawley Town"
    assert {h["team"] for h in fx["headlines"]} == {"Exeter", "Crawley Town"}
    assert all("ruled out" in h["title"] for h in fx["headlines"])     # kit story filtered out


def test_news_watch_europe_matches_league_feed_items(monkeypatch, tmp_path):
    import requests
    from footyvalue import cli
    from footyvalue.data import odds_api
    from datetime import datetime, timezone
    now = datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")
    rss = (f"<rss><channel><item><title>Cagliari, tornano Mina e Winks per la sfida contro il Milan</title>"
           f"<description>convocati</description><link>https://g/1</link><pubDate>{now}</pubDate></item>"
           f"<item><title>Inter, infortunio per Lautaro</title><description>x</description><link>https://g/2</link>"
           f"<pubDate>{now}</pubDate></item></channel></rss>").encode()

    class Resp:
        content = rss
        def raise_for_status(self): pass

    monkeypatch.setenv("ODDS_API_KEY", "dummy")
    monkeypatch.setattr(requests, "get", lambda url, **kw: Resp())
    monkeypatch.setattr(odds_api.OddsApiResearchClient, "list_events",
                        lambda self, sport, a, b: [{"home_team": "Cagliari", "away_team": "AC Milan",
                                                    "commence_time": "2026-11-30T19:45:00Z"}]
                        if sport == "soccer_italy_serie_a" else [])
    out = tmp_path / "eu.json"
    assert cli.main(["news-watch", "--region", "europe", "--json", str(out)]) == 0
    fx = json.load(open(out))["fixtures"]
    assert [f["fixture"] for f in fx] == ["Cagliari v AC Milan"]
    assert [h["link"] for h in fx[0]["headlines"]] == ["https://g/1"]     # Inter story not matched to Milan


# --- 1 Dec fixes: unsupported leagues, cups, article reader, probability bias check ---
def test_unsupported_odds_api_leagues_removed_and_cups_added():
    from footyvalue.leagues import LEAGUES_BY_KEY
    for k in ("soccer_england_national_league", "soccer_scotland_championship",
              "soccer_scotland_league_one", "soccer_scotland_league_two"):
        assert k not in LEAGUES_BY_KEY
    fa = LEAGUES_BY_KEY["soccer_fa_cup"]
    urls = history_urls(fa, date(2026, 12, 1), seasons=2)
    codes = {u.rsplit("/", 1)[1][:-4] for u in urls}
    assert codes == {"E0", "E1", "E2", "E3", "EC"} and len(urls) == 10
    assert "SC1" in {u.rsplit("/", 1)[1][:-4] for u in history_urls(LEAGUES_BY_KEY["soccer_spl"], date(2026, 12, 1))}


def test_extract_text_prefers_article_body():
    from footyvalue.articles import extract_text
    body = " ".join(["Marco Silva restores his strongest eleven for the visit of Famalicao tonight."] * 3)
    page = ("<html><head><title>Benfica news</title><script>var x='ignore me please';</script></head><body>"
            "<ul><li>Ten winter boots you will want to wear with everything this season</li></ul>"
            + "".join(f'<p class="news-content__paragraph">{body} {i}</p>' for i in range(4))
            + "<footer><p>Copyright notice that is long enough to count as a paragraph</p></footer></body></html>")
    t = extract_text(page)
    assert t.startswith("Benfica news") and "strongest eleven" in t
    assert "winter boots" not in t and "Copyright" not in t and "ignore me" not in t


def test_bias_warning_compares_probabilities():
    res = _demo_run()
    lines = [w for w in res.warnings if w.startswith("model calibration")]
    assert all("P(Under 2.5)" in w for w in lines)


@pytest.mark.parametrize("feed,expected", [
    ("Plymouth Parkway FC", None),            # non-league; must not become Plymouth Argyle
    ("Plymouth Argyle", "Plymouth"),
    ("Kidderminster Harriers FC", "Kidderminster"),
    ("Stockport County FC", "Stockport"),
    ("Peterborough United", "Peterboro"),
    ("Sheffield Wednesday", "Sheffield Weds"),
    ("Wimborne Town FC", None),
])
def test_strict_cup_matching(feed, expected):
    known = ["Plymouth", "Kidderminster", "Stockport", "Peterboro", "Sheffield Weds", "Barnet", "Bradford"]
    assert resolve(feed, known, strict=True) == expected
