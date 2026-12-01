"""Competition registry: maps The Odds API sport keys to football-data.co.uk
history files so the daily research run can fit ratings and fetch prices for
every league it covers.

football-data.co.uk publishes two families of CSV:

* ``main``  — ``mmz4281/<season>/<code>.csv`` (e.g. ``mmz4281/2627/E0.csv``),
  one file per season, columns ``HomeTeam, AwayTeam, FTHG, FTAG``.
* ``extra`` — ``new/<code>.csv`` (e.g. ``new/AUT.csv``), one file holding every
  season, columns ``Home, Away, HG, AG`` plus a ``Season`` column.

Odds API sport keys can change; the research run validates each against the
free ``/v4/sports`` endpoint and skips (with a warning) any that are unknown or
out of season. The Odds API does not offer the National League or the Scottish
Championship/League One/League Two (checked 1 Dec 2026), so they are not listed;
their clubs still have BBC feeds for team news. Edit ``LEAGUES`` to add or remove competitions.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, List, Optional, Tuple

FD_BASE = "https://www.football-data.co.uk"


@dataclass(frozen=True)
class League:
    odds_key: str        # The Odds API sport key
    name: str
    country: str
    fd_code: str         # football-data.co.uk code
    fd_format: str = "main"   # "main" (per-season files) or "extra" (one file)
    group: str = "europe"     # "uk", "big5", "europe"
    # Rough prior on market efficiency; thinner markets tend to be softer but
    # also less liquid on the exchange. Used only for ranking/notes.
    liquidity: str = "medium"  # "high" | "medium" | "low"
    # Extra football-data codes fitted together with ``fd_code`` (one combined
    # model), e.g. cups that mix divisions.
    extra_codes: Tuple[str, ...] = ()


LEAGUES: List[League] = [
    # --- United Kingdom ------------------------------------------------------
    League("soccer_epl", "Premier League", "England", "E0", group="uk", liquidity="high"),
    League("soccer_efl_champ", "Championship", "England", "E1", group="uk", liquidity="high"),
    League("soccer_england_league1", "League One", "England", "E2", group="uk"),
    League("soccer_england_league2", "League Two", "England", "E3", group="uk"),
    League("soccer_spl", "Scottish Premiership", "Scotland", "SC0", group="uk",
           extra_codes=("SC1",)),        # SC1 so promoted/relegated clubs keep history
    # Cups mix divisions: one combined English model (top four tiers + National
    # League). Non-league sides below that have no data and are skipped.
    League("soccer_fa_cup", "FA Cup", "England", "E0", group="uk", liquidity="medium",
           extra_codes=("E1", "E2", "E3", "EC")),
    League("soccer_england_efl_cup", "EFL Cup", "England", "E0", group="uk", liquidity="medium",
           extra_codes=("E1", "E2", "E3")),
    # --- Big 5 ------------------------------------------------------------------
    League("soccer_spain_la_liga", "La Liga", "Spain", "SP1", group="big5", liquidity="high"),
    League("soccer_italy_serie_a", "Serie A", "Italy", "I1", group="big5", liquidity="high"),
    League("soccer_germany_bundesliga", "Bundesliga", "Germany", "D1", group="big5", liquidity="high"),
    League("soccer_france_ligue_one", "Ligue 1", "France", "F1", group="big5", liquidity="high"),
    # Second tiers of the big 5 (often softer)
    League("soccer_spain_segunda_division", "La Liga 2", "Spain", "SP2"),
    League("soccer_italy_serie_b", "Serie B", "Italy", "I2"),
    League("soccer_germany_bundesliga2", "2. Bundesliga", "Germany", "D2"),
    League("soccer_france_ligue_two", "Ligue 2", "France", "F2"),
    # --- Other European top flights ----------------------------------------------
    League("soccer_netherlands_eredivisie", "Eredivisie", "Netherlands", "N1"),
    League("soccer_portugal_primeira_liga", "Primeira Liga", "Portugal", "P1"),
    League("soccer_belgium_first_div", "Pro League", "Belgium", "B1"),
    League("soccer_turkey_super_league", "Super Lig", "Turkey", "T1"),
    League("soccer_greece_super_league", "Super League", "Greece", "G1", liquidity="low"),
    League("soccer_austria_bundesliga", "Bundesliga", "Austria", "AUT", "extra", liquidity="low"),
    League("soccer_switzerland_superleague", "Super League", "Switzerland", "SWZ", "extra", liquidity="low"),
    League("soccer_denmark_superliga", "Superliga", "Denmark", "DNK", "extra", liquidity="low"),
    League("soccer_norway_eliteserien", "Eliteserien", "Norway", "NOR", "extra", liquidity="low"),
    League("soccer_sweden_allsvenskan", "Allsvenskan", "Sweden", "SWE", "extra", liquidity="low"),
    League("soccer_poland_ekstraklasa", "Ekstraklasa", "Poland", "POL", "extra", liquidity="low"),
    League("soccer_league_of_ireland", "Premier Division", "Ireland", "IRL", "extra", liquidity="low"),
]

LEAGUES_BY_KEY: Dict[str, League] = {lg.odds_key: lg for lg in LEAGUES}


def season_code(d: date) -> str:
    """football-data season code for a date, e.g. 2026-11-24 -> ``"2627"``.

    European seasons roll over in July.
    """
    start = d.year if d.month >= 7 else d.year - 1
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def history_urls(league: League, today: date, seasons: int = 2) -> List[str]:
    """CSV URLs holding the last ``seasons`` seasons of results for a league."""
    if league.fd_format == "extra":
        return [f"{FD_BASE}/new/{league.fd_code}.csv"]
    out = []
    start = today.year if today.month >= 7 else today.year - 1
    for code in (league.fd_code,) + tuple(league.extra_codes):
        for k in range(seasons):
            y = start - k
            out.append(f"{FD_BASE}/mmz4281/{y % 100:02d}{(y + 1) % 100:02d}/{code}.csv")
    return out


def select_leagues(groups: Optional[List[str]] = None, keys: Optional[List[str]] = None) -> List[League]:
    """Filter the registry by group names (``uk``/``big5``/``europe``) or keys."""
    out = LEAGUES
    if groups:
        g = {x.strip().lower() for x in groups}
        out = [lg for lg in out if lg.group in g]
    if keys:
        k = {x.strip() for x in keys}
        out = [lg for lg in out if lg.odds_key in k]
    return list(out)
