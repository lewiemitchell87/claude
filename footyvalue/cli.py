"""Command-line interface for footyvalue.

Examples
--------
    # Fit ratings from a historical CSV (football-data.co.uk format)
    python -m footyvalue.cli fit --history E0.csv --out ratings.json --xi 0.003

    # Scan fixtures + odds supplied in a JSON file
    python -m footyvalue.cli scan --ratings ratings.json --fixtures fixtures.json \
        --min-ev 0.03 --bankroll 1000

    # Price a single in-play situation
    python -m footyvalue.cli inplay --ratings ratings.json \
        --home "Arsenal" --away "Chelsea" --minute 60 --score 1-0 \
        --odds '{"match_odds": {"home": 1.5, "draw": 4.0, "away": 8.0}}'

    # Run the bundled, offline end-to-end demo (no network, no API key)
    python -m footyvalue.cli demo

    # Daily pre-match research run (needs ODDS_API_KEY) / offline demo
    python -m footyvalue.cli research --hours-to 36 --bankroll 1000
    python -m footyvalue.cli research --demo
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

from .ratings import TeamRatings, fit_dixon_coles
from .engine import ScanConfig, FixtureResult, evaluate_fixture, scan_fixtures
from .data.football_data import load_matches_csv, load_backtest_matches
from .value import ValueOpportunity
from .backtest import run_backtest
from .scanner import PreGameScanner, FixtureOdds, ScannerHit

EXAMPLES_DIR = os.path.join(os.path.dirname(__file__), "..", "examples")


# --------------------------------------------------------------------------- #
# Output formatting
# --------------------------------------------------------------------------- #
def format_opportunity(o: ValueOpportunity) -> str:
    stake = f"  stake {o.stake:,.2f}" if o.stake else ""
    book = f" @{o.bookmaker}" if o.bookmaker else ""
    return (
        f"    [{o.market:<16}] {o.selection:<6} "
        f"@ {o.odds:>6.2f}{book}  model {o.model_prob*100:5.1f}%  "
        f"fair {o.fair_odds:>6.2f}  edge {o.edge*100:+5.1f}%  "
        f"EV {o.ev*100:+5.1f}%{stake}"
    )


def print_results(results: List[FixtureResult], show_all: bool = False) -> int:
    total = 0
    for r in results:
        if not r.opportunities and not show_all:
            continue
        state = ""
        if r.minute is not None and r.score is not None:
            state = f"  [LIVE {r.minute}'  {r.score[0]}-{r.score[1]}]"
        print(f"\n{r.home} vs {r.away}{state}")
        print(f"    xG: {r.lam_home:.2f} - {r.lam_away:.2f}")
        if not r.opportunities:
            print("    (no value found)")
            continue
        for o in r.opportunities:
            print(format_opportunity(o))
            total += 1
    print(f"\n{total} value opportunit{'y' if total == 1 else 'ies'} found.\n")
    return total


def _config_from_args(args) -> ScanConfig:
    return ScanConfig(
        min_ev=args.min_ev,
        min_edge=args.min_edge,
        kelly_cap=args.kelly_cap,
        bankroll=args.bankroll,
    )


def _parse_score(score: Optional[str]):
    if not score:
        return 0, 0
    try:
        h, a = score.split("-")
        return int(h), int(a)
    except ValueError:
        raise SystemExit(f"Invalid --score '{score}'. Use e.g. 1-0")


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def cmd_fit(args) -> int:
    from .ratings import Match as _Match
    from_date = _Match.parse_date(args.from_date) if args.from_date else None

    if args.format == "international":
        from .data.international import (
            load_international_url, load_international_csv, DATASET_URL,
        )
        kwargs = dict(
            from_date=from_date,
            exclude_friendlies=args.exclude_friendlies,
            tournaments=[t.strip() for t in args.tournaments.split(",")] if args.tournaments else None,
        )
        if args.history:
            matches = load_international_csv(args.history, **kwargs)
            src = args.history
        else:
            src = args.url or DATASET_URL
            print(f"Downloading international results from {src} ...")
            matches = load_international_url(src, **kwargs)
    else:  # football-data
        if not args.history:
            print("football-data format requires --history <csv>", file=sys.stderr)
            return 1
        matches = load_matches_csv(args.history)
        src = args.history

    if not matches:
        print(f"No matches loaded from {src}", file=sys.stderr)
        return 1

    n_neutral = sum(1 for m in matches if m.neutral)
    ratings = fit_dixon_coles(matches, xi=args.xi, fit_rho=not args.no_rho)
    ratings.save(args.out)
    print(
        f"Fitted {len(ratings.teams)} teams from {len(matches)} matches "
        f"({n_neutral} at neutral venues).\n"
        f"  home advantage: {ratings.home_advantage:+.3f} (log-goals)\n"
        f"  rho:            {ratings.rho:+.3f}\n"
        f"  saved -> {args.out}"
    )
    return 0


def cmd_scan(args) -> int:
    ratings = TeamRatings.load(args.ratings)
    config = _config_from_args(args)

    if args.live:
        from .data.odds_api import OddsApiClient

        books = [b.strip() for b in args.bookmakers.split(",")] if args.bookmakers else None
        client = OddsApiClient(api_key=args.api_key)
        fx = client.fetch_odds(sport=args.sport, bookmakers=books)
        fixtures = [
            {"home": f.home, "away": f.away, "markets": f.markets, "sources": f.sources}
            for f in fx
        ]
    else:
        with open(args.fixtures) as fh:
            fixtures = json.load(fh)

    results = scan_fixtures(ratings, fixtures, config)
    print_results(results, show_all=args.show_all)
    return 0


def cmd_inplay(args) -> int:
    ratings = TeamRatings.load(args.ratings)
    config = _config_from_args(args)
    home_goals, away_goals = _parse_score(args.score)
    odds = json.loads(args.odds) if args.odds else {}

    result = evaluate_fixture(
        ratings, args.home, args.away, odds, config,
        minute=args.minute, home_goals=home_goals, away_goals=away_goals,
    )
    print_results([result], show_all=True)
    return 0


def cmd_backtest(args) -> int:
    history = args.history or os.path.join(EXAMPLES_DIR, "sample_backtest.csv")
    matches = load_backtest_matches(history)
    priced = [m for m in matches if m["odds"]]
    if not priced:
        print(f"No matches with odds found in {history}", file=sys.stderr)
        return 1

    result = run_backtest(
        matches,
        min_train_matches=args.min_train,
        refit_every=args.refit_every,
        xi=args.xi,
        min_ev=args.min_ev,
        min_edge=args.min_edge,
        commission=args.commission,
        allow_lay=args.lay,
        staking=args.staking,
        stake_unit=args.stake_unit,
        kelly_cap=args.kelly_cap,
        starting_bankroll=args.bankroll if args.bankroll > 0 else 1000.0,
    )
    print(f"Backtest over {len(matches)} matches ({len(priced)} with odds), "
          f"staking={args.staking}, min_ev={args.min_ev}, "
          f"lay={'on' if args.lay else 'off'}, commission={args.commission}\n")
    print(result.summary_text())
    return 0


def _format_hit(hit: ScannerHit) -> str:
    o = hit.opportunity
    when = hit.commence_time or "?"
    book = f" ({o.bookmaker})" if o.bookmaker else ""
    return (
        f"[{o.side.upper()}] {hit.home} v {hit.away} ({when})  "
        f"{o.market}/{o.selection} @ {o.odds:.2f}{book}  "
        f"model {o.model_prob*100:.1f}%  EV {o.ev*100:+.1f}%"
        + (f"  stake {o.stake:,.2f}" if o.stake else "")
    )


def cmd_watch(args) -> int:
    if args.ratings:
        ratings = TeamRatings.load(args.ratings)
    elif args.demo:
        ratings = fit_dixon_coles(
            load_matches_csv(os.path.join(EXAMPLES_DIR, "sample_history.csv")),
            xi=0.0, fit_rho=True,
        )
    else:
        print("watch requires --ratings (or use --demo)", file=sys.stderr)
        return 1

    if args.demo:
        from datetime import datetime, timedelta, timezone
        with open(os.path.join(EXAMPLES_DIR, "sample_fixtures.json")) as fh:
            raw = json.load(fh)
        soon = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
        demo_fixtures = [
            FixtureOdds(event_id=str(i), home=fx["home"], away=fx["away"],
                        commence_time=soon, back=fx["markets"],
                        back_sources=fx.get("sources", {}))
            for i, fx in enumerate(raw) if "minute" not in fx
        ]
        source = lambda: demo_fixtures
        max_polls = 2
    else:
        from .scanner import odds_api_source
        books = [b.strip() for b in args.bookmakers.split(",")] if args.bookmakers else None
        source = odds_api_source(sport=args.sport, api_key=args.api_key, bookmakers=books)
        max_polls = args.max_polls

    scanner = PreGameScanner(
        ratings, source,
        min_ev=args.min_ev, min_edge=args.min_edge, kelly_cap=args.kelly_cap,
        bankroll=args.bankroll, commission=args.commission,
        min_seconds_to_start=args.min_seconds_to_start,
    )

    poll_no = {"n": 0}

    def on_hit(hit: ScannerHit):
        print("  " + _format_hit(hit))

    def announce():
        poll_no["n"] += 1
        print(f"\n--- poll {poll_no['n']} @ {args.poll}s interval ---")

    # Run with a wrapper that announces each poll.
    import time as _t
    polls = 0
    while max_polls is None or polls < max_polls:
        announce()
        hits = scanner.poll_once()
        if not hits:
            print("  (no new value)")
        for h in hits:
            on_hit(h)
        polls += 1
        if max_polls is not None and polls >= max_polls:
            break
        _t.sleep(args.poll)
    return 0


def cmd_demo(args) -> int:
    """Self-contained end-to-end demo: fit -> price -> value, no network."""
    history = os.path.join(EXAMPLES_DIR, "sample_history.csv")
    fixtures_path = os.path.join(EXAMPLES_DIR, "sample_fixtures.json")

    print("Fitting ratings from bundled sample history...")
    matches = load_matches_csv(history)
    ratings = fit_dixon_coles(matches, xi=0.0, fit_rho=True)
    print(f"  {len(ratings.teams)} teams, {len(matches)} matches, "
          f"home advantage {ratings.home_advantage:+.3f}")

    with open(fixtures_path) as fh:
        fixtures = json.load(fh)

    config = ScanConfig(min_ev=0.02, bankroll=1000.0, kelly_cap=0.25)
    print("\nScanning bundled fixtures for value (bankroll 1000, fractional Kelly 0.25)...")
    results = scan_fixtures(ratings, fixtures, config)
    print_results(results, show_all=True)
    return 0


def cmd_research(args) -> int:
    """Daily pre-match research run (quant desk): writes shortlist + trade sheet."""
    from datetime import datetime, timezone
    from .research import (FileOddsSource, LeagueModel, ResearchConfig, http_text_fetcher,
                           render_markdown, run_research, write_outputs)
    from .leagues import League

    cfg = ResearchConfig(
        hours_from=args.hours_from, hours_to=args.hours_to,
        groups=args.groups.split(",") if args.groups else None,
        league_keys=args.leagues.split(",") if args.leagues else None,
        bankroll=args.bankroll, commission=args.commission, model_weight=args.model_weight,
        goals_model_weight=args.goals_model_weight,
        cache_dir=args.cache_dir,
    )
    if args.demo:
        demo = League("demo_league", "Demo League (SYNTHETIC)", "Nowhere", "DEMO")
        matches = load_matches_csv(os.path.join(EXAMPLES_DIR, "sample_history.csv"))
        ratings = fit_dixon_coles(matches, xi=0.0)
        games = {t: 99 for t in ratings.teams}
        res = run_research(cfg, FileOddsSource(os.path.join(EXAMPLES_DIR, "sample_odds_events.json")),
                           fetch_history=lambda url: "", now=datetime(2026, 1, 10, 9, 0, tzinfo=timezone.utc),
                           league_models={"demo_league": LeagueModel(demo, ratings, games, len(matches))},
                           leagues=[demo])
    else:
        from .data.odds_api import OddsApiResearchClient
        try:
            client = OddsApiResearchClient()
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        res = run_research(cfg, client, http_text_fetcher(os.path.join(cfg.cache_dir, "history")))
    out_dir = args.out or os.path.join("reports", res.generated_at[:10] + ("-demo" if args.demo else ""))
    jpath, mpath = write_outputs(res, out_dir)
    print(render_markdown(res))
    print(f"Wrote {jpath} and {mpath}")
    return 0


def cmd_calibrate(args) -> int:
    """Does the model add anything to market prices? (out-of-sample Brier test)"""
    from datetime import date, datetime, timedelta
    from .calibration import run_calibration
    from .research import http_text_fetcher
    if args.cutoff:
        cutoff = datetime.strptime(args.cutoff, "%Y-%m-%d").date()
    else:   # 1st of the previous month: leaves a full month of matches to test
        first = date.today().replace(day=1)
        cutoff = (first - timedelta(days=1)).replace(day=1)
    res = run_calibration(http_text_fetcher(os.path.join(args.cache_dir, "history")), cutoff, prices=args.prices)
    print(f"Fit before {cutoff}, tested on later matches vs {args.prices} prices")
    for name, n, table, best in (("Match odds", res.n_match_odds, res.match_odds_brier, res.best_match_odds_weight),
                                 ("Under 2.5", res.n_totals, res.under25_brier, res.best_goals_weight)):
        print(f"\n{name} (n={n}) - Brier by model weight (lower is better):")
        for w, b in table.items():
            print(f"  {w:.1f}  {b:.4f}{'  <- best' if w == best else ''}")
    print(f"\nSuggested: --model-weight {res.best_match_odds_weight} --goals-model-weight {res.best_goals_weight}"
          "  (0 = the model adds nothing beyond the market)")
    return 0


def cmd_feeds(args) -> int:
    """BBC club RSS feeds: --check every URL, or show recent team-news headlines."""
    from datetime import datetime, timedelta, timezone
    import requests
    from .news_feeds import all_feeds, fetch_headlines

    def get(url):
        r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0 (footyvalue-scout)"})
        r.raise_for_status()
        return r.content

    if args.check:
        bad = 0
        for div, team, url in all_feeds():
            try:
                n = get(url).count(b"<item>")
                ok = n > 0
            except Exception as exc:
                ok, n = False, str(exc)[:60]
            if not ok:
                bad += 1
            if not ok or args.verbose:
                print(f"{'OK ' if ok else 'BAD'} {div:22s} {team:20s} {n}  {url}")
        print(f"\n{len(all_feeds()) - bad}/{len(all_feeds())} feeds OK")
        return 1 if bad else 0
    teams = [t.strip() for t in (args.teams or "").split(",") if t.strip()]
    if not teams:
        print("give --teams 'Exeter,Crawley Town' (football-data names) or --check", file=sys.stderr)
        return 2
    since = (datetime.now(timezone.utc) - timedelta(hours=args.hours)).isoformat()
    for h in fetch_headlines(teams, get, since_iso=since, only_relevant=not args.all):
        print(f"{h.published[:16]}  [{h.team}] {h.title}\n    {h.summary}\n    {h.link}")
    return 0


def cmd_news_watch(args) -> int:
    """Team-news watch: upcoming EFL/SPFL fixtures (free Odds API events call)
    x BBC club feeds -> new team-news headlines grouped by fixture."""
    import json as _json
    from datetime import datetime, timedelta, timezone
    import requests
    from .data.odds_api import OddsApiResearchClient
    from .leagues import select_leagues
    from .news_feeds import CLUBS, fetch_headlines
    from .teams import resolve

    def get(url):
        r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0 (footyvalue-scout)"})
        r.raise_for_status()
        return r.content

    try:
        client = OddsApiResearchClient()
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    now = datetime.now(timezone.utc)
    t0, t1 = (now.strftime("%Y-%m-%dT%H:%M:%SZ"),
              (now + timedelta(hours=args.hours_ahead)).strftime("%Y-%m-%dT%H:%M:%SZ"))
    since = (now - timedelta(hours=args.since_hours)).isoformat()
    feed_teams = [t for clubs in CLUBS.values() for t in clubs]
    out, warnings = [], []
    if args.region in ("europe", "all"):
        from .leagues import LEAGUES_BY_KEY
        from .news_feeds import LEAGUE_FEEDS, match_league_news
        cache = {}
        for key, urls in LEAGUE_FEEDS.items():
            lg = LEAGUES_BY_KEY.get(key)
            if lg is None:
                continue
            try:
                events = client.list_events(key, t0, t1)          # free endpoint
            except Exception as exc:
                warnings.append(f"{lg.name}: {exc}")
                continue
            if not events:
                continue
            xs = []
            for u in urls:
                if u not in cache:
                    try:
                        cache[u] = get(u)
                    except Exception as exc:
                        cache[u] = None
                        warnings.append(f"{lg.name}: feed unavailable {u} ({str(exc)[:60]})")
                if cache[u]:
                    xs.append(cache[u])
            fixtures = [(e.get("home_team", ""), e.get("away_team", "")) for e in events]
            kick = {(e.get("home_team", ""), e.get("away_team", "")): e.get("commence_time", "") for e in events}
            matched = match_league_news(xs, fixtures, since_iso=since)
            for fx in fixtures:
                hs = matched.get(fx, [])
                if hs or args.all:
                    out.append({"league": f"{lg.name} ({lg.country})", "kickoff": kick[fx],
                                "fixture": f"{fx[0]} v {fx[1]}",
                                "headlines": [{"team": "", "title": h.title, "summary": h.summary[:300],
                                               "link": h.link, "published": h.published} for h in hs]})
    for lg in (select_leagues(["uk"]) if args.region in ("uk", "all") else []):
        try:
            events = client.list_events(lg.odds_key, t0, t1)      # free endpoint
        except Exception as exc:
            warnings.append(f"{lg.name}: {exc}")
            continue
        for ev in events:
            home, away = ev.get("home_team", ""), ev.get("away_team", "")
            fx = {"league": lg.name, "kickoff": ev.get("commence_time", ""), "fixture": f"{home} v {away}",
                  "headlines": []}
            for name in (home, away):
                t = resolve(name, feed_teams)
                if not t:
                    warnings.append(f"no feed for {name}")
                    continue
                try:
                    for h in fetch_headlines([t], get, since_iso=since):
                        fx["headlines"].append({"team": t, "title": h.title, "summary": h.summary,
                                                "link": h.link, "published": h.published})
                except Exception as exc:
                    warnings.append(f"{t}: feed error {exc}")
            if fx["headlines"] or args.all:
                out.append(fx)
    out.sort(key=lambda f: f["kickoff"])
    for fx in out:
        print(f"\n{fx['kickoff'][5:16].replace('T', ' ')}  {fx['fixture']}  ({fx['league']})")
        for h in fx["headlines"]:
            tag = f"[{h['team']}] " if h["team"] else ""
            print(f"  {h['published'][5:16].replace('T', ' ')} {tag}{h['title']}\n      {h['summary']}\n      {h['link']}")
    if not out:
        print(f"No new team-news headlines in the last {args.since_hours:g}h for fixtures in the next {args.hours_ahead:g}h.")
    for w in warnings:
        print(f"warning: {w}")
    if args.json:
        with open(args.json, "w") as fh:
            _json.dump({"generated_at": now.isoformat(), "fixtures": out, "warnings": warnings}, fh, indent=2)
    return 0


def cmd_read(args) -> int:
    """Readable text of a news article (fallback when page tools are refused)."""
    from .articles import fetch_article
    try:
        print(fetch_article(args.url, max_chars=args.max_chars))
    except Exception as exc:
        print(f"error: could not read {args.url}: {exc}", file=sys.stderr)
        return 1
    return 0


# --------------------------------------------------------------------------- #
# Argument parsing
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="footyvalue", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def add_thresholds(sp):
        sp.add_argument("--min-ev", type=float, default=0.02,
                        help="Minimum expected value to flag a bet (default 0.02 = +2%%)")
        sp.add_argument("--min-edge", type=float, default=0.0,
                        help="Minimum probability edge to flag a bet")
        sp.add_argument("--kelly-cap", type=float, default=0.25,
                        help="Cap on the Kelly staking fraction (fractional Kelly)")
        sp.add_argument("--bankroll", type=float, default=0.0,
                        help="Bankroll for stake sizing (0 = no stake shown)")

    # fit
    f = sub.add_parser("fit", help="Fit team ratings from a results CSV")
    f.add_argument("--history", help="CSV of results (omit with --format international "
                                     "to download the dataset)")
    f.add_argument("--format", choices=["football-data", "international"],
                   default="football-data", help="Input schema")
    f.add_argument("--url", help="Override the international dataset URL")
    f.add_argument("--from-date", help="Only use matches on/after this date (YYYY-MM-DD)")
    f.add_argument("--exclude-friendlies", action="store_true",
                   help="Drop friendlies (international format)")
    f.add_argument("--tournaments", help="Comma-separated tournament names to keep "
                                         "(international format)")
    f.add_argument("--out", default="ratings.json", help="Output ratings file")
    f.add_argument("--xi", type=float, default=0.0,
                   help="Time-decay per day (e.g. 0.003). 0 = equal weighting")
    f.add_argument("--no-rho", action="store_true", help="Disable Dixon-Coles rho")
    f.set_defaults(func=cmd_fit)

    # scan
    s = sub.add_parser("scan", help="Scan fixtures/odds for value")
    s.add_argument("--ratings", required=True, help="Ratings JSON from `fit`")
    s.add_argument("--fixtures", help="Fixtures+odds JSON file")
    s.add_argument("--live", action="store_true", help="Fetch live odds via The Odds API")
    s.add_argument("--sport", default="soccer_epl", help="Odds API sport key (with --live)")
    s.add_argument("--api-key", default=None, help="Odds API key (or ODDS_API_KEY env)")
    s.add_argument("--bookmakers", default=None,
                   help="Comma-separated books to restrict to (e.g. bet365,williamhill)")
    s.add_argument("--show-all", action="store_true", help="Show fixtures with no value too")
    add_thresholds(s)
    s.set_defaults(func=cmd_scan)

    # inplay
    i = sub.add_parser("inplay", help="Price a single in-play situation")
    i.add_argument("--ratings", required=True, help="Ratings JSON from `fit`")
    i.add_argument("--home", required=True)
    i.add_argument("--away", required=True)
    i.add_argument("--minute", type=int, required=True)
    i.add_argument("--score", default="0-0", help="Current score, e.g. 1-0")
    i.add_argument("--odds", help="Odds JSON, e.g. '{\"match_odds\":{\"home\":1.5,...}}'")
    add_thresholds(i)
    i.set_defaults(func=cmd_inplay)

    # backtest
    b = sub.add_parser("backtest", help="Walk-forward backtest with CLV/ROI metrics")
    b.add_argument("--history", help="Results+odds CSV (football-data format). "
                                     "Omit to use the bundled synthetic dataset.")
    b.add_argument("--min-train", type=int, default=60,
                   help="Matches required before betting starts")
    b.add_argument("--refit-every", type=int, default=10,
                   help="Refit ratings every N matches (speed/accuracy trade-off)")
    b.add_argument("--xi", type=float, default=0.0, help="Time-decay per day")
    b.add_argument("--staking", choices=["flat", "kelly"], default="flat",
                   help="Level stakes (flat) or compounding fractional Kelly")
    b.add_argument("--stake-unit", type=float, default=1.0, help="Flat stake size")
    b.add_argument("--lay", action="store_true",
                   help="Also consider lay bets (treats the price as a lay price)")
    b.add_argument("--commission", type=float, default=0.0,
                   help="Exchange commission on net winnings (e.g. 0.02)")
    add_thresholds(b)
    b.set_defaults(func=cmd_backtest)

    # watch (continuous pre-game scanner)
    w = sub.add_parser("watch", help="Continuously scan pre-game fixtures for value")
    w.add_argument("--ratings", help="Ratings JSON from `fit` (omit with --demo)")
    w.add_argument("--sport", default="soccer_epl", help="Odds API sport key")
    w.add_argument("--api-key", default=None, help="Odds API key (or ODDS_API_KEY env)")
    w.add_argument("--bookmakers", default=None,
                   help="Comma-separated books to restrict to (e.g. bet365,williamhill)")
    w.add_argument("--poll", type=float, default=60.0, help="Seconds between polls")
    w.add_argument("--max-polls", type=int, default=None, help="Stop after N polls")
    w.add_argument("--commission", type=float, default=0.0,
                   help="Exchange commission (for lay staking with an exchange feed)")
    w.add_argument("--min-seconds-to-start", type=float, default=0.0,
                   help="Skip fixtures starting sooner than this many seconds")
    w.add_argument("--demo", action="store_true",
                   help="Run offline against bundled fixtures (no network/API key)")
    add_thresholds(w)
    w.set_defaults(func=cmd_watch)

    # demo
    d = sub.add_parser("demo", help="Run the bundled offline end-to-end demo")
    d.set_defaults(func=cmd_demo)

    # research
    r = sub.add_parser("research", help="Daily pre-match research run (trade sheet)")
    r.add_argument("--demo", action="store_true", help="Offline run on bundled SYNTHETIC prices")
    r.add_argument("--groups", help="Comma list of league groups: uk,big5,europe (default all)")
    r.add_argument("--leagues", help="Comma list of Odds API sport keys (overrides groups)")
    r.add_argument("--hours-from", type=float, default=0.0)
    r.add_argument("--hours-to", type=float, default=36.0)
    r.add_argument("--bankroll", type=float, default=1000.0)
    r.add_argument("--commission", type=float, default=0.05, help="Betfair commission rate")
    r.add_argument("--model-weight", type=float, default=0.1,
                   help="Weight on model vs sharp-market fair for match-odds value (see `calibrate`)")
    r.add_argument("--goals-model-weight", type=float, default=0.1,
                   help="Shrink model total goals toward the market (see `calibrate`)")
    r.add_argument("--cache-dir", default="data_cache")
    r.add_argument("--out", help="Output dir (default reports/<date>)")
    r.set_defaults(func=cmd_research)

    # calibrate
    c = sub.add_parser("calibrate", help="Out-of-sample test: does the model beat market prices?")
    c.add_argument("--cutoff", help="Fit before / test from this date (default: 1st of last month)")
    c.add_argument("--prices", choices=["closing", "early"], default="closing")
    c.add_argument("--cache-dir", default="data_cache")
    c.set_defaults(func=cmd_calibrate)

    # feeds
    fd = sub.add_parser("feeds", help="BBC club news feeds (EFL + Scotland): check URLs / recent team news")
    fd.add_argument("--check", action="store_true", help="Test every feed URL")
    fd.add_argument("--teams", help="Comma list of teams (football-data names)")
    fd.add_argument("--hours", type=float, default=48, help="Look-back window")
    fd.add_argument("--all", action="store_true", help="Show all headlines, not just team-news ones")
    fd.add_argument("--verbose", action="store_true")
    fd.set_defaults(func=cmd_feeds)

    # news-watch
    nw = sub.add_parser("news-watch", help="New team-news headlines for upcoming EFL/SPFL fixtures")
    nw.add_argument("--hours-ahead", type=float, default=36, help="Fixtures kicking off within this window")
    nw.add_argument("--since-hours", type=float, default=6, help="Only headlines newer than this")
    nw.add_argument("--all", action="store_true", help="List fixtures even with no new headlines")
    nw.add_argument("--region", choices=["uk", "europe", "all"], default="uk",
                    help="uk = BBC club feeds (EFL/SPFL); europe = league feeds (Spain, Italy, Portugal, Norway, "
                         "Germany/France once their hosts are allowed)")
    nw.add_argument("--json", help="Also write results to this JSON file")
    nw.set_defaults(func=cmd_news_watch)

    # read
    rd = sub.add_parser("read", help="Print the readable text of a news article URL")
    rd.add_argument("url")
    rd.add_argument("--max-chars", type=int, default=6000)
    rd.set_defaults(func=cmd_read)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # scan needs either --fixtures or --live
    if args.command == "scan" and not args.live and not args.fixtures:
        parser.error("scan requires --fixtures or --live")
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
