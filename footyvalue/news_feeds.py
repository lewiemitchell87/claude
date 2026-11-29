"""BBC Sport per-club RSS feeds for the scouts (England: 92 league clubs;
Scotland: all 42 SPFL clubs), 2026-27 divisions.

Keys are football-data.co.uk team names (what the ratings use); values are
BBC team slugs. Feed URL: ``https://feeds.bbci.co.uk/sport/football/teams/<slug>/rss.xml``.

BBC RSS feeds are published for automated reading. (NewsNow is deliberately
NOT used: its robots.txt disallows ``anthropic-ai`` from the whole site.)

Divisions change every summer: re-check with ``footyvalue feeds --check`` and
update promoted/relegated clubs.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Callable, Dict, Iterable, List, Optional

FEED_URL = "https://feeds.bbci.co.uk/sport/football/teams/{slug}/rss.xml"

CLUBS: Dict[str, Dict[str, str]] = {
    "Premier League": {
        "Arsenal": "arsenal", "Aston Villa": "aston-villa", "Bournemouth": "afc-bournemouth",
        "Brentford": "brentford", "Brighton": "brighton-and-hove-albion", "Chelsea": "chelsea",
        "Coventry": "coventry-city", "Crystal Palace": "crystal-palace", "Everton": "everton",
        "Fulham": "fulham", "Hull": "hull-city", "Ipswich": "ipswich-town", "Leeds": "leeds-united",
        "Liverpool": "liverpool", "Man City": "manchester-city", "Man United": "manchester-united",
        "Newcastle": "newcastle-united", "Nott'm Forest": "nottingham-forest", "Sunderland": "sunderland",
        "Tottenham": "tottenham-hotspur",
    },
    "Championship": {
        "Birmingham": "birmingham-city", "Blackburn": "blackburn-rovers", "Bolton": "bolton-wanderers",
        "Bristol City": "bristol-city", "Burnley": "burnley", "Cardiff": "cardiff-city",
        "Charlton": "charlton-athletic", "Derby": "derby-county", "Lincoln": "lincoln-city",
        "Middlesbrough": "middlesbrough", "Millwall": "millwall", "Norwich": "norwich-city",
        "Portsmouth": "portsmouth", "Preston": "preston-north-end", "QPR": "queens-park-rangers",
        "Sheffield United": "sheffield-united", "Southampton": "southampton", "Stoke": "stoke-city",
        "Swansea": "swansea-city", "Watford": "watford", "West Brom": "west-bromwich-albion",
        "West Ham": "west-ham-united", "Wolves": "wolverhampton-wanderers", "Wrexham": "wrexham",
    },
    "League One": {
        "AFC Wimbledon": "afc-wimbledon", "Barnsley": "barnsley", "Blackpool": "blackpool",
        "Bradford": "bradford-city", "Bromley": "bromley", "Burton": "burton-albion",
        "Cambridge": "cambridge-united", "Doncaster": "doncaster-rovers", "Huddersfield": "huddersfield-town",
        "Leicester": "leicester-city", "Leyton Orient": "leyton-orient", "Luton": "luton-town",
        "Mansfield": "mansfield-town", "Milton Keynes Dons": "milton-keynes-dons", "Notts County": "notts-county",
        "Oxford": "oxford-united", "Peterboro": "peterborough-united", "Plymouth": "plymouth-argyle",
        "Reading": "reading", "Sheffield Weds": "sheffield-wednesday", "Stevenage": "stevenage",
        "Stockport": "stockport-county", "Wigan": "wigan-athletic", "Wycombe": "wycombe-wanderers",
    },
    "League Two": {
        "Accrington": "accrington-stanley", "Barnet": "barnet", "Bristol Rvs": "bristol-rovers",
        "Cheltenham": "cheltenham-town", "Chesterfield": "chesterfield", "Colchester": "colchester-united",
        "Crawley Town": "crawley-town", "Crewe": "crewe-alexandra", "Exeter": "exeter-city",
        "Fleetwood Town": "fleetwood-town", "Gillingham": "gillingham", "Grimsby": "grimsby-town",
        "Newport County": "newport-county", "Northampton": "northampton-town", "Oldham": "oldham-athletic",
        "Port Vale": "port-vale", "Rochdale": "rochdale", "Rotherham": "rotherham-united",
        "Salford": "salford-city", "Shrewsbury": "shrewsbury-town", "Swindon": "swindon-town",
        "Tranmere": "tranmere-rovers", "Walsall": "walsall", "York": "york-city",
    },
    "Scottish Premiership": {
        "Aberdeen": "aberdeen", "Celtic": "celtic", "Dundee": "dundee", "Dundee United": "dundee-united",
        "Falkirk": "falkirk", "Hearts": "heart-of-midlothian", "Hibernian": "hibernian",
        "Kilmarnock": "kilmarnock", "Motherwell": "motherwell", "Rangers": "rangers",
        "St Johnstone": "st-johnstone", "St Mirren": "st-mirren",
    },
    "Scottish Championship": {
        "Arbroath": "arbroath", "Ayr": "ayr-united", "Dunfermline": "dunfermline-athletic",
        "Inverness C": "inverness-caledonian-thistle", "Livingston": "livingston", "Morton": "greenock-morton",
        "Partick": "partick-thistle", "Queens Park": "queens-park", "Raith Rvs": "raith-rovers",
        "Stenhousemuir": "stenhousemuir",
    },
    "Scottish League One": {
        "Airdrie Utd": "airdrieonians", "Alloa": "alloa-athletic", "Cove Rangers": "cove-rangers",
        "East Fife": "east-fife", "East Kilbride": "east-kilbride", "Hamilton": "hamilton-academical",
        "Montrose": "montrose", "Peterhead": "peterhead", "Queen of Sth": "queen-of-the-south",
        "Ross County": "ross-county",
    },
    "Scottish League Two": {
        "Annan Athletic": "annan-athletic", "Clyde": "clyde", "Dumbarton": "dumbarton",
        "Edinburgh City": "edinburgh-city", "Elgin": "elgin-city", "Forfar": "forfar-athletic",
        "Kelty Hearts": "kelty-hearts", "Spartans": "the-spartans", "Stirling": "stirling-albion",
        "Stranraer": "stranraer",
    },
}

# Headlines worth opening for pre-match trading.
NEWS_KEYWORDS = re.compile(
    r"injur|ruled out|out for|sidelined|doubt|fitness|hamstring|knee|ankle|surgery|suspen|ban(ned)?\b|"
    r"red card|returns? from|back in contention|available again|sack|appoint|interim|caretaker|"
    r"new (manager|head coach|boss)|steps? down|leaves? (the )?club|"
    r"rotat|rest(ed)?\b|team news|line-?up|squad|illness|virus|postpone|pitch|weather",
    re.I,
)


def feed_url(team: str) -> Optional[str]:
    for clubs in CLUBS.values():
        if team in clubs:
            return FEED_URL.format(slug=clubs[team])
    return None


def all_feeds() -> List[tuple]:
    """``[(division, team, url), ...]`` for every club."""
    return [(div, t, FEED_URL.format(slug=s)) for div, clubs in CLUBS.items() for t, s in clubs.items()]


@dataclass
class Headline:
    team: str
    title: str
    link: str
    published: str
    summary: str
    relevant: bool


def parse_feed(xml_text: str, team: str = "") -> List[Headline]:
    root = ET.fromstring(xml_text)
    out = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        desc = (item.findtext("description") or "").strip()
        pub = item.findtext("pubDate") or ""
        try:
            pub = parsedate_to_datetime(pub).isoformat()
        except (TypeError, ValueError):
            pass
        out.append(Headline(team, title, (item.findtext("link") or "").strip(), pub, desc,
                            bool(NEWS_KEYWORDS.search(title + " " + desc))))
    return out


def fetch_headlines(teams: Iterable[str], get: Callable[[str], str], since_iso: str = "",
                    only_relevant: bool = True) -> List[Headline]:
    out = []
    for t in teams:
        url = feed_url(t)
        if not url:
            continue
        for h in parse_feed(get(url), t):
            if since_iso and h.published and h.published < since_iso:
                continue
            if only_relevant and not h.relevant:
                continue
            out.append(h)
    out.sort(key=lambda h: h.published, reverse=True)
    return out
