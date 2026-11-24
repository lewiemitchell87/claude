"""Daily pre-match research run: the "quant desk" of the research team.

For every covered league with fixtures kicking off in the look-ahead window:

1. fit (or load today's cached) Dixon-Coles ratings from football-data.co.uk,
2. pull Betfair Exchange back/lay prices + sharp/bookmaker prices (The Odds API),
3. resolve team names, price every market from the model,
4. produce three idea types (see :mod:`footyvalue.trading`):
   Under trade-outs at kick-off, pre-match price trades, value positions,
5. apply risk rules (per-trade / per-fixture / daily exposure caps),
6. write ``shortlist.json`` and ``trade_sheet.md`` for the qualitative
   researchers (team news, line-ups, motivation) to verify before anything is
   placed.

Nothing here places bets.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional, Tuple

from .data.football_data import load_matches_auto
from .data.odds_api import EventBooks, events_to_books
from .leagues import League, LEAGUES_BY_KEY, history_urls, select_leagues
from .ratings import Match, TeamRatings, fit_dixon_coles
from .teams import resolve
from .trading import (EXCHANGE_BOOKS, blend, exchange_mid_fair, prematch_price_trades,
                      sharp_fair, under_tradeout, value_positions)


@dataclass
class ResearchConfig:
    hours_from: float = 0.0
    hours_to: float = 36.0
    groups: Optional[List[str]] = None        # uk / big5 / europe (None = all)
    league_keys: Optional[List[str]] = None
    bankroll: float = 1000.0
    commission: float = 0.05                  # Betfair market-base rate (check yours)
    exit_spread: float = 0.02
    exit_minutes: Tuple[float, ...] = (10.0, 15.0)
    under_lines: Tuple[float, ...] = (1.5, 2.5, 3.5)
    model_weight: float = 0.4                 # blend weight on the model vs sharp fair
    min_tradeout_ev: float = 0.005            # per unit stake, model view
    min_value_ev: float = 0.03
    min_price_gap: float = 0.03
    tradeout_stake_pct: float = 0.01          # of bankroll per trade-out
    value_kelly_cap: float = 0.10
    max_stake_pct: float = 0.02               # any single position
    max_fixture_pct: float = 0.03             # all positions on one fixture
    max_daily_pct: float = 0.10               # total stake/liability for the day
    min_team_games: int = 8
    xi: float = 0.0019                        # ~1-year half-life
    seasons: int = 2
    cache_dir: str = "data_cache"


# --------------------------------------------------------------------------- #
# Data sources (injectable so the pipeline is testable offline)
# --------------------------------------------------------------------------- #
def http_text_fetcher(cache_dir: str) -> Callable[[str], str]:
    """Fetch a URL as text, cached on disk for the day."""
    import hashlib

    import requests

    def fetch(url: str) -> str:
        os.makedirs(cache_dir, exist_ok=True)
        tag = hashlib.sha1(url.encode()).hexdigest()[:16]
        path = os.path.join(cache_dir, f"{date.today().isoformat()}_{tag}.csv")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                return fh.read()
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        text = r.content.decode("utf-8-sig", errors="replace")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return text

    return fetch


@dataclass
class LeagueModel:
    league: League
    ratings: TeamRatings
    games: Dict[str, int]
    n_matches: int


def build_league_model(league: League, today: date, fetch: Callable[[str], str], cfg: ResearchConfig) -> LeagueModel:
    matches: List[Match] = []
    errors = []
    for url in history_urls(league, today, cfg.seasons):
        try:
            matches.extend(load_matches_auto(fetch(url)))
        except Exception as exc:  # a missing older season is fine
            errors.append(f"{url}: {exc}")
    if not matches:
        raise RuntimeError("; ".join(errors) or "no history")
    cutoff = today - timedelta(days=int(365 * cfg.seasons) + 30)
    matches = [m for m in matches if m.match_date is None or (cutoff <= m.match_date < today)]
    if len(matches) < 30:
        raise RuntimeError(f"only {len(matches)} matches of history for {league.name}")
    ratings = fit_dixon_coles(matches, xi=cfg.xi)
    games: Dict[str, int] = {}
    recent = sorted(matches, key=lambda m: m.match_date or date.min)[-400:]
    for m in recent:
        games[m.home] = games.get(m.home, 0) + 1
        games[m.away] = games.get(m.away, 0) + 1
    return LeagueModel(league, ratings, games, len(matches))


# --------------------------------------------------------------------------- #
# Per-fixture analysis
# --------------------------------------------------------------------------- #
@dataclass
class FixtureReport:
    league: str
    league_key: str
    home: str
    away: str
    kickoff: str
    model_home: str = ""
    model_away: str = ""
    xg_home: float = 0.0
    xg_away: float = 0.0
    model: Dict[str, Dict[str, float]] = field(default_factory=dict)
    sharp: Dict[str, Dict[str, float]] = field(default_factory=dict)
    betfair_back: Dict[str, Dict[str, float]] = field(default_factory=dict)
    betfair_lay: Dict[str, Dict[str, float]] = field(default_factory=dict)
    tradeouts: List[dict] = field(default_factory=list)
    price_trades: List[dict] = field(default_factory=list)
    value: List[dict] = field(default_factory=list)
    flags: List[str] = field(default_factory=list)
    skipped: str = ""


def _exchange(books, suffix=""):
    for b in EXCHANGE_BOOKS:
        if b in books:
            return {k[: len(k) - len(suffix)] if suffix else k: v
                    for k, v in books[b].items() if (k.endswith(suffix) if suffix else "__lay" not in k)}
    return {}


def _best_book_price(books, market, sel):
    best, src = None, ""
    for b, mk in books.items():
        p = mk.get(market, {}).get(sel)
        if p and (best is None or p > best):
            best, src = p, b
    return best, src


def analyse_fixture(ev: EventBooks, lm: LeagueModel, cfg: ResearchConfig) -> FixtureReport:
    rep = FixtureReport(lm.league.name, lm.league.odds_key, ev.home, ev.away, ev.commence_time)
    known = lm.ratings.teams
    h, a = resolve(ev.home, known), resolve(ev.away, known)
    if not h or not a:
        rep.skipped = f"unmatched team name(s): {ev.home if not h else ''} {ev.away if not a else ''}".strip()
        return rep
    rep.model_home, rep.model_away = h, a
    for t in (h, a):
        if lm.games.get(t, 0) < cfg.min_team_games:
            rep.flags.append(f"{t}: only {lm.games.get(t, 0)} recent games in data (promoted/new?)")

    lh, la = lm.ratings.expected_goals(h, a)
    rep.xg_home, rep.xg_away = lh, la
    model = lm.ratings.market_probabilities(h, a, ou_lines=cfg.under_lines)
    rep.model = model
    back = _exchange(ev.books)
    lay = _exchange(ev.books, "__lay")
    rep.betfair_back, rep.betfair_lay = back, lay
    if not back:
        rep.flags.append("no Betfair Exchange prices in feed — check liquidity on Betfair")

    markets = ["match_odds"] + [f"over_under_{ln}" for ln in cfg.under_lines]
    for m in markets:
        s, src = sharp_fair(ev.books, m)
        if not s and m in back and m in lay:
            s, src = exchange_mid_fair(back[m], lay[m]), "betfair_mid"
        if s:
            rep.sharp[m] = {**s, "_source": src}

    # 1. Under trade-outs
    for ln in cfg.under_lines:
        m = f"over_under_{ln}"
        entry = back.get(m, {}).get("under")
        src = "betfair_ex"
        if not entry:
            entry, src = _best_book_price(ev.books, m, "under")
        if not entry or entry < 1.15:
            continue
        sh = rep.sharp.get(m)
        fair_u = sh["under"] if sh else None
        best = None
        for t in cfg.exit_minutes:
            r = under_tradeout((lh, la), entry, ln, market_fair_under=fair_u, exit_minute=t,
                               rho=lm.ratings.rho, commission=cfg.commission, exit_spread=cfg.exit_spread)
            if best is None or r.ev_model > best.ev_model:
                best = r
        if best and best.ev_model >= cfg.min_tradeout_ev:
            d = best.as_dict()
            d["price_source"] = src
            if src != "betfair_ex":
                d["notes"].append(f"entry price from {src}; confirm Betfair Under price/liquidity")
            if not fair_u:
                d["notes"].append("no sharp reference price; market view = entry price")
            rep.tradeouts.append(d)

    # 2. Pre-match price trades & 3. value positions
    for m in markets:
        sh = rep.sharp.get(m)
        if not sh or m not in model:
            continue
        sharp_p = {k: v for k, v in sh.items() if not k.startswith("_")}
        mp = {k: v for k, v in model[m].items() if k != "push"}
        if sh["_source"] != "betfair_mid":
            for pt in prematch_price_trades(m, back.get(m, {}), lay.get(m, {}), sharp_p, sh["_source"], mp,
                                            min_gap=cfg.min_price_gap, commission=cfg.commission):
                rep.price_trades.append(pt.as_dict())
        bl = blend(mp, sharp_p, cfg.model_weight)
        for o in value_positions(m, bl, back.get(m, {}), lay.get(m, {}), commission=cfg.commission,
                                 min_ev=cfg.min_value_ev, kelly_cap=cfg.value_kelly_cap, bankroll=cfg.bankroll):
            d = o.as_dict()
            d["raw_model_prob"] = mp.get(o.selection)
            d["sharp_prob"] = sharp_p.get(o.selection)
            rep.value.append(d)
    return rep


# --------------------------------------------------------------------------- #
# Risk manager: turn ideas into a staked, capped shortlist
# --------------------------------------------------------------------------- #
def build_shortlist(reports: List[FixtureReport], cfg: ResearchConfig) -> List[dict]:
    ideas = []
    for r in reports:
        if r.skipped:
            continue
        fx = f"{r.home} v {r.away}"
        base = {"fixture": fx, "league": r.league, "kickoff": r.kickoff, "flags": r.flags}
        for t in r.tradeouts:
            ideas.append({**base, "type": "UNDER TRADE-OUT", "score": t["ev_model"],
                          "summary": (f"Back Under {t['line']} @ {t['entry_odds']:.2f} at KO, lay off at "
                                      f"{t['exit_minute']:.0f}' if 0-0 (target lay ~{t['green_odds']:.2f})"),
                          "stake": cfg.bankroll * cfg.tradeout_stake_pct, "detail": t})
        for p in r.price_trades:
            ideas.append({**base, "type": "PRICE TRADE", "score": p["gap"] * (1.0 if p["model_agrees"] else 0.5),
                          "summary": (f"{p['action']}: {p['market']} {p['selection']} @ {p['entry_odds']:.2f}, "
                                      f"target {p['target_odds']:.2f} ({p['sharp_source']} fair)"),
                          "stake": cfg.bankroll * cfg.tradeout_stake_pct, "detail": p})
        for v in r.value:
            ideas.append({**base, "type": "VALUE " + v["side"].upper(), "score": v["ev"],
                          "summary": (f"{v['side'].upper()} {v['market']} {v['selection']} @ {v['odds']:.2f} "
                                      f"(blended {v['model_prob']:.1%}, EV {v['ev']:+.1%})"),
                          "stake": v["stake"], "detail": v})
    ideas.sort(key=lambda i: i["score"], reverse=True)

    # One position per (fixture, market, selection): keep the best-scoring idea
    # and record which other idea types agree (they are the same exposure).
    merged: Dict[tuple, dict] = {}
    for i in ideas:
        d = i["detail"]
        sel = "under" if i["type"] == "UNDER TRADE-OUT" else d.get("selection")
        key = (i["fixture"], d.get("market"), sel)
        if key in merged:
            merged[key].setdefault("also_supported_by", []).append(i["type"])
        else:
            merged[key] = i
    ideas = list(merged.values())

    out, per_fixture, day = [], {}, 0.0
    cap1, capf, capd = (cfg.bankroll * x for x in (cfg.max_stake_pct, cfg.max_fixture_pct, cfg.max_daily_pct))
    for i in ideas:
        stake = min(i["stake"], cap1)
        stake = min(stake, capf - per_fixture.get(i["fixture"], 0.0), capd - day)
        if stake < cfg.bankroll * 0.002:
            continue
        i["stake"] = round(stake, 2)
        per_fixture[i["fixture"]] = per_fixture.get(i["fixture"], 0.0) + stake
        day += stake
        out.append(i)
    return out


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
@dataclass
class ResearchResult:
    generated_at: str
    window: Tuple[str, str]
    config: dict
    reports: List[FixtureReport]
    shortlist: List[dict]
    warnings: List[str]
    credits_remaining: Optional[str] = None


def run_research(
    cfg: ResearchConfig,
    odds_source,                                  # .list_sports(), .fetch_event_books(sport, from, to)
    fetch_history: Callable[[str], str],
    now: Optional[datetime] = None,
    league_models: Optional[Dict[str, LeagueModel]] = None,
    leagues: Optional[List[League]] = None,
) -> ResearchResult:
    now = now or datetime.now(timezone.utc)
    t0 = (now + timedelta(hours=cfg.hours_from)).strftime("%Y-%m-%dT%H:%M:%SZ")
    t1 = (now + timedelta(hours=cfg.hours_to)).strftime("%Y-%m-%dT%H:%M:%SZ")
    warnings: List[str] = []
    leagues = leagues if leagues is not None else select_leagues(cfg.groups, cfg.league_keys)
    try:
        active = {s["key"] for s in odds_source.list_sports() if s.get("active", True)}
    except Exception as exc:
        warnings.append(f"could not list sports ({exc}); trying every configured league")
        active = {lg.odds_key for lg in leagues}
    reports: List[FixtureReport] = []
    league_models = dict(league_models or {})
    for lg in leagues:
        if lg.odds_key not in active:
            continue
        try:
            events = odds_source.fetch_event_books(lg.odds_key, t0, t1)
        except Exception as exc:
            warnings.append(f"{lg.name}: odds fetch failed ({exc})")
            continue
        if not events:
            continue
        lm = league_models.get(lg.odds_key)
        if lm is None:
            try:
                lm = build_league_model(lg, now.date(), fetch_history, cfg)
                league_models[lg.odds_key] = lm
            except Exception as exc:
                warnings.append(f"{lg.name}: ratings unavailable ({exc}); {len(events)} fixture(s) skipped")
                continue
        for ev in events:
            reports.append(analyse_fixture(ev, lm, cfg))
    shortlist = build_shortlist(reports, cfg)
    return ResearchResult(now.isoformat(), (t0, t1), asdict(cfg), reports, shortlist, warnings,
                          getattr(odds_source, "remaining", None))


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def write_outputs(res: ResearchResult, out_dir: str) -> Tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    jpath = os.path.join(out_dir, "shortlist.json")
    with open(jpath, "w") as fh:
        json.dump({
            "generated_at": res.generated_at, "window": res.window, "config": res.config,
            "warnings": res.warnings, "credits_remaining": res.credits_remaining,
            "shortlist": res.shortlist,
            "fixtures": [asdict(r) for r in res.reports],
        }, fh, indent=2, default=str)
    mpath = os.path.join(out_dir, "trade_sheet.md")
    with open(mpath, "w") as fh:
        fh.write(render_markdown(res))
    return jpath, mpath


def render_markdown(res: ResearchResult) -> str:
    L = [f"# Quant trade sheet — {res.generated_at[:16].replace('T', ' ')} UTC", "",
         f"Window: {res.window[0]} → {res.window[1]}  ",
         f"Fixtures analysed: {sum(1 for r in res.reports if not r.skipped)} "
         f"(skipped {sum(1 for r in res.reports if r.skipped)})  ",
         f"Bankroll {res.config['bankroll']:.0f}, commission {res.config['commission']:.0%}", ""]
    if res.credits_remaining is not None:
        L.append(f"Odds API credits remaining: {res.credits_remaining}  ")
    L += ["", "## Shortlist (pre-verification — researchers must check team news)", ""]
    if not res.shortlist:
        L.append("_No ideas cleared the thresholds today._")
    else:
        L.append("| # | KO (UTC) | Fixture | League | Type | Idea | Stake | Score |")
        L.append("|---|---|---|---|---|---|---|---|")
        for n, i in enumerate(res.shortlist, 1):
            also = f" _(+{', '.join(i['also_supported_by'])})_" if i.get("also_supported_by") else ""
            L.append(f"| {n} | {i['kickoff'][5:16].replace('T', ' ')} | {i['fixture']} | {i['league']} | "
                     f"{i['type']} | {i['summary']}{also} | {i['stake']:.2f} | {i['score']:+.3f} |")
    L += ["", "## Under trade-out detail", ""]
    for r in res.reports:
        for t in r.tradeouts:
            L.append(f"- **{r.home} v {r.away}** U{t['line']} @ {t['entry_odds']:.2f} ({t['price_source']}): "
                     f"P(0-0 at {t['exit_minute']:.0f}') model {t['p_no_goal_model']:.0%} / mkt "
                     f"{t['p_no_goal_market']:.0%}; green {t['green_return']:+.1%}, one goal "
                     f"{t['one_goal_return']:+.1%}; trade EV {t['ev_model']:+.2%} (if market right "
                     f"{t['ev_if_market_right']:+.2%}); hold-to-FT EV {t['hold_ev_model']:+.1%}; "
                     f"xG model {t['model_total_xg']:.2f} vs mkt {t['market_total_xg']:.2f}; "
                     f"break-even entry {t['breakeven_entry']:.2f}. {'; '.join(t['notes'])}")
    flagged = [r for r in res.reports if r.flags and not r.skipped]
    if flagged:
        L += ["", "## Data-quality flags", ""]
        L += [f"- {r.home} v {r.away}: {'; '.join(r.flags)}" for r in flagged]
    skipped = [r for r in res.reports if r.skipped]
    if skipped:
        L += ["", "## Skipped fixtures", ""]
        L += [f"- {r.league}: {r.home} v {r.away} — {r.skipped}" for r in skipped]
    if res.warnings:
        L += ["", "## Warnings", ""] + [f"- {w}" for w in res.warnings]
    L.append("")
    return "\n".join(L)


# --------------------------------------------------------------------------- #
# Offline demo source
# --------------------------------------------------------------------------- #
class FileOddsSource:
    """Serves Odds-API-shaped events from a JSON file ``{sport_key: [event, ...]}``."""

    def __init__(self, path: str):
        with open(path) as fh:
            self.data = json.load(fh)
        self.remaining = None

    def list_sports(self):
        return [{"key": k, "active": True} for k in self.data]

    def fetch_event_books(self, sport, commence_from, commence_to):
        return [events_to_books(e, sport) for e in self.data.get(sport, [])
                if commence_from <= e.get("commence_time", "") <= commence_to]
