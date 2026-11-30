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


def _clean(text: Optional[str]) -> str:
    """Strip literal CDATA wrappers some feeds double-encode (e.g. Record.pt)."""
    t = (text or "").strip()
    t = re.sub(r"^<!\[CDATA\[\s*|\s*\]\]>$", "", t)
    return t.strip()


def parse_feed(xml_text, team: str = "") -> List[Headline]:
    """Parse RSS from ``str`` or raw ``bytes`` (bytes avoids mis-guessed encodings)."""
    root = ET.fromstring(xml_text)
    out = []
    for item in root.iter("item"):
        title = _clean(item.findtext("title"))
        desc = _clean(item.findtext("description"))
        pub = item.findtext("pubDate") or ""
        try:
            from datetime import timezone
            d = parsedate_to_datetime(pub)
            if d.tzinfo is None:
                d = d.replace(tzinfo=timezone.utc)
            pub = d.astimezone(timezone.utc).isoformat()   # UTC so string comparison works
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


# --------------------------------------------------------------------------- #
# League-level feeds for foreign leagues (no per-club feeds exist). Items are
# matched to fixtures by team name, then filtered with multilingual keywords.
# --------------------------------------------------------------------------- #
LEAGUE_FEEDS: Dict[str, List[str]] = {
    "soccer_spain_la_liga": ["https://www.marca.com/rss/futbol/primera-division.xml"],
    "soccer_spain_segunda_division": ["https://www.marca.com/rss/futbol/segunda-division.xml"],
    "soccer_italy_serie_a": ["https://www.gazzetta.it/rss/serie-a.xml", "https://www.tuttomercatoweb.com/rss/"],
    "soccer_italy_serie_b": ["https://www.gazzetta.it/rss/serie-b.xml", "https://www.tuttomercatoweb.com/rss/"],
    "soccer_portugal_primeira_liga": ["https://www.record.pt/rss"],
    "soccer_norway_eliteserien": ["https://www.nrk.no/sport/toppsaker.rss", "https://www.nrk.no/sport/siste.rss"],
    # Hosts newsfeed.kicker.de and dwh.lequipe.fr (allowed 30 Nov 2026)
    "soccer_germany_bundesliga": ["https://newsfeed.kicker.de/news/bundesliga"],
    "soccer_germany_bundesliga2": ["https://newsfeed.kicker.de/news/2-bundesliga"],
    "soccer_france_ligue_one": ["https://dwh.lequipe.fr/api/edito/rss?path=/Football/Ligue-1/"],
    "soccer_france_ligue_two": ["https://dwh.lequipe.fr/api/edito/rss?path=/Football/Ligue-2/"],
}

# Extra UK feeds (previews with team news) used alongside the BBC club feeds.
UK_EXTRA_FEEDS = ["https://www.sportsmole.co.uk/football/rss.xml",
                  "https://www.dailyrecord.co.uk/sport/football/?service=rss"]

FOREIGN_KEYWORDS = re.compile(
    # Italian
    r"infortun|squalific|indisponibil|assent|recuper|rientr|esoner|nuovo allenatore|turnover|"
    r"formazion|convocat|lesion|stop di|\bko\b|\bout\b|"
    # Spanish
    r"lesi[oó]n|lesionad|baja|sanci[oó]n|sancionad|suspendid|recupera|vuelve|destitu|cesad|"
    r"nuevo entrenador|rotaci|alineaci|convocatoria|\bonce\b|"
    # Portuguese
    r"les[aã]o|lesionad|castig|suspens[aã]o|baixa|aus[eê]ncia|regress|despedid|novo treinador|"
    r"rota[cç]|\bonze\b|convocad|"
    # Norwegian / Swedish
    r"skad|utestengt|suspensjon|karantene|sparken|ny trener|rotasjon|lagoppstilling|tropp|"
    r"avst[aä]ng|sparka|ny tr[aä]nare|startelva|trupp|"
    # German / French
    r"verletz|gesperrt|\bsperre|ausfall|f[aä]llt\b[^.]{0,30}\baus\b|trainerwechsel|entlassen|startelf|aufstellung|comeback|"
    r"bless|suspendu|forfait|\babsent|entra[iî]neur lim|de retour|int[eé]rim|composition",
    re.I,
)

_GENERIC = {"real", "club", "city", "united", "town", "calcio", "futbol", "football", "deportivo",
            "sporting", "athletic", "atletico", "sport", "fc", "cf", "sc", "ac", "as", "us", "cd", "ud",
            "rcd", "sd", "fk", "if", "bk", "sk", "aik", "and"}


# Clubs sharing a city word, or best known by a nickname/short name.
_TOKEN_OVERRIDES = {
    "real madrid": ["real madrid", "merengue", "blancos"],
    "atletico madrid": ["atletico", "atleti", "colchonero"],
    "athletic club": ["athletic", "bilbao"],
    "athletic bilbao": ["athletic", "bilbao"],
    "real sociedad": ["real sociedad", "la real"],
    "real betis": ["betis"],
    "inter milan": ["inter", "nerazzurri"],
    "internazionale": ["inter", "nerazzurri"],
    "ac milan": ["milan", "rossoneri"],
    "juventus": ["juventus", "juve", "bianconeri"],
    "as roma": ["roma", "giallorossi"],
    "ss lazio": ["lazio", "biancocelesti"],
    "sporting cp": ["sporting"],
    "sporting lisbon": ["sporting"],
    "fc porto": ["porto", "dragoes"],
    "sl benfica": ["benfica", "encarnados"],
    "sc braga": ["braga", "arsenalistas"],
    "vitoria sc": ["vitoria", "guimaraes"],
    "bodo glimt": ["bodo glimt", "glimt"],
}


def team_tokens(name: str) -> List[str]:
    """Distinctive words/phrases of a team name to look for in headlines."""
    from .teams import normalise
    if normalise(name) in _TOKEN_OVERRIDES:
        return _TOKEN_OVERRIDES[normalise(name)]
    toks = [t for t in normalise(name).split() if len(t) >= 4 and t not in _GENERIC]
    return toks or [t for t in normalise(name).split() if len(t) >= 3]


def mentions(text: str, team: str) -> bool:
    from .teams import normalise
    padded = f" {normalise(text)} "
    return any(f" {t} " in padded for t in team_tokens(team))


def match_league_news(xml_texts: Iterable[str], fixtures: Iterable[tuple], since_iso: str = "") -> Dict[tuple, List[Headline]]:
    """Assign feed items to ``(home, away)`` fixtures that they mention, keeping
    only team-news items (multilingual keywords) newer than ``since_iso``."""
    items: List[Headline] = []
    for x in xml_texts:
        try:
            items += parse_feed(x)
        except ET.ParseError:
            continue
    out: Dict[tuple, List[Headline]] = {}
    seen = set()
    for fx in fixtures:
        for h in items:
            text = h.title + " " + re.sub(r"<[^>]+>", " ", h.summary)
            if since_iso and h.published and h.published < since_iso:
                continue
            if not (NEWS_KEYWORDS.search(text) or FOREIGN_KEYWORDS.search(text)):
                continue
            if (fx, h.link) in seen:
                continue
            if mentions(text, fx[0]) or mentions(text, fx[1]):
                seen.add((fx, h.link))
                out.setdefault(fx, []).append(h)
    return out
