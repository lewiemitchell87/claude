"""Match team names between odds feeds and results data.

The Odds API says "Manchester United", football-data.co.uk says "Man United";
"Nottingham Forest" vs "Nott'm Forest"; "Borussia Monchengladbach" vs "M'gladbach".
We resolve a feed name to a ratings name in three steps:

1. explicit alias table (known awkward cases),
2. exact match after normalisation (accents, punctuation, club suffixes),
3. fuzzy match (token overlap + difflib ratio) above a confidence threshold.

Unresolved names return ``None`` so the caller can skip the fixture rather than
silently pricing it with league-average ratings.
"""

from __future__ import annotations

import difflib
import re
import unicodedata
from typing import Dict, Iterable, Optional

# feed name (normalised) -> football-data name
ALIASES: Dict[str, str] = {
    "manchester united": "Man United",
    "manchester city": "Man City",
    "nottingham forest": "Nott'm Forest",
    "wolverhampton wanderers": "Wolves",
    "tottenham hotspur": "Tottenham",
    "brighton and hove albion": "Brighton",
    "west ham united": "West Ham",
    "newcastle united": "Newcastle",
    "leeds united": "Leeds",
    "sheffield wednesday": "Sheffield Weds",
    "sheffield united": "Sheffield United",
    "queens park rangers": "QPR",
    "west bromwich albion": "West Brom",
    "peterborough united": "Peterboro",
    "milton keynes dons": "Milton Keynes Dons",
    "mk dons": "Milton Keynes Dons",
    "afc wimbledon": "AFC Wimbledon",
    "paris saint germain": "Paris SG",
    "psg": "Paris SG",
    "athletic bilbao": "Ath Bilbao",
    "athletic club": "Ath Bilbao",
    "atletico madrid": "Ath Madrid",
    "real sociedad": "Sociedad",
    "rayo vallecano": "Vallecano",
    "celta vigo": "Celta",
    "espanyol": "Espanol",
    "inter milan": "Inter",
    "internazionale": "Inter",
    "ac milan": "Milan",
    "as roma": "Roma",
    "borussia dortmund": "Dortmund",
    "borussia monchengladbach": "M'gladbach",
    "bayer leverkusen": "Leverkusen",
    "eintracht frankfurt": "Ein Frankfurt",
    "fc koln": "FC Koln",
    "1 fc koln": "FC Koln",
    "vfb stuttgart": "Stuttgart",
    "rb leipzig": "RB Leipzig",
    "fsv mainz 05": "Mainz",
    "psv eindhoven": "PSV Eindhoven",
    "sporting lisbon": "Sp Lisbon",
    "sporting cp": "Sp Lisbon",
    "fc porto": "Porto",
    "sc braga": "Sp Braga",
    "celtic": "Celtic",
    "rangers": "Rangers",
    "heart of midlothian": "Hearts",
}

_SUFFIXES = {"fc", "afc", "cf", "sc", "ac", "fk", "sk", "bk", "if", "cd", "ud", "sv", "club", "de", "the"}


def normalise(name: str) -> str:
    """Lowercase, strip accents/punctuation, collapse whitespace."""
    s = unicodedata.normalize("NFKD", name)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _core(name: str) -> str:
    toks = [t for t in normalise(name).split() if t not in _SUFFIXES]
    return " ".join(toks) or normalise(name)


def _score(a: str, b: str) -> float:
    ca, cb = _core(a), _core(b)
    ratio = difflib.SequenceMatcher(None, ca, cb).ratio()
    ta, tb = set(ca.split()), set(cb.split())
    overlap = len(ta & tb) / max(1, min(len(ta), len(tb)))
    # Prefix match helps abbreviations ("Ein Frankfurt" / "Eintracht Frankfurt").
    prefix = 1.0 if (ca.startswith(cb) or cb.startswith(ca)) else 0.0
    return max(ratio, 0.6 * ratio + 0.4 * overlap, 0.5 * ratio + 0.5 * prefix)


def resolve(feed_name: str, known: Iterable[str], threshold: float = 0.72) -> Optional[str]:
    """Map a feed team name to one of ``known`` ratings names, or ``None``."""
    known = list(known)
    if feed_name in known:
        return feed_name
    by_norm = {normalise(k): k for k in known}
    n = normalise(feed_name)
    alias = ALIASES.get(n)
    if alias and alias in known:
        return alias
    if n in by_norm:
        return by_norm[n]
    core = _core(feed_name)
    by_core = {_core(k): k for k in known}
    if core in by_core:
        return by_core[core]
    best, best_score = None, 0.0
    for k in known:
        sc = _score(feed_name, k)
        if sc > best_score:
            best, best_score = k, sc
    return best if best_score >= threshold else None
