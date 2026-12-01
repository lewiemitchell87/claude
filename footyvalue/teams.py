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
    # Belgium / Turkey / Portugal / Poland / Spain B teams (seen in live runs)
    "union saint gilloise": "St. Gilloise",
    "union st gilloise": "St. Gilloise",
    "royale union saint gilloise": "St. Gilloise",
    "standard liege": "Standard",
    "basaksehir": "Buyuksehyr",
    "istanbul basaksehir": "Buyuksehyr",
    "erzurum bb": "Erzurumspor",
    "erzurumspor fk": "Erzurumspor",
    "goztepe": "Goztep",
    "vitoria sc": "Guimaraes",
    "vitoria guimaraes": "Guimaraes",
    "zaglebie lubin": "Zaglebie",
    "celta fortuna": "Celta B",
    "celta vigo b": "Celta B",
    "real sociedad b": "Sociedad B",
    "aek athens": "AEK",
}

_SUFFIXES = {"fc", "afc", "cf", "sc", "ac", "fk", "sk", "bk", "if", "cd", "ud", "sv", "club", "de", "the"}


# Letters NFKD does not decompose into a base letter + accent.
_SPECIAL = str.maketrans({"ł": "l", "Ł": "L", "ø": "o", "Ø": "O", "æ": "ae", "Æ": "AE",
                          "ß": "ss", "đ": "d", "Đ": "D", "ı": "i", "œ": "oe", "þ": "th", "ð": "d"})


def normalise(name: str) -> str:
    """Lowercase, strip accents/punctuation, collapse whitespace."""
    s = name.translate(_SPECIAL)
    s = unicodedata.normalize("NFKD", s)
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


def resolve(feed_name: str, known: Iterable[str], threshold: float = 0.72,
            strict: bool = False) -> Optional[str]:
    """Map a feed team name to one of ``known`` ratings names, or ``None``.

    ``strict`` (used for cups, where non-league clubs appear): a non-exact
    match is rejected if the feed name has a word the matched club's full name
    does not, e.g. "Plymouth Parkway" must not become "Plymouth" (Argyle).
    """
    known = list(known)
    feed_name = feed_name.strip()
    if strict:
        hit = resolve(feed_name, known, threshold)
        if hit is None or normalise(hit) == normalise(feed_name) or ALIASES.get(normalise(feed_name)) == hit:
            return hit
        return hit if _extra_words_ok(feed_name, hit) else None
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
        if not _shares_token(feed_name, k) or _is_reserve(feed_name) != _is_reserve(k):
            continue
        sc = _score(feed_name, k)
        if sc > best_score:
            best, best_score = k, sc
    return best if best_score >= threshold else None


_RESERVE = {"b", "ii", "2", "u21", "u23", "reserves", "fortuna", "atletic", "castilla"}


def _is_reserve(name: str) -> bool:
    """Reserve/B sides must never be matched to the senior club (or vice versa)."""
    return bool(set(normalise(name).split()) & _RESERVE)


def _shares_token(a: str, b: str) -> bool:
    """A fuzzy match needs at least one real word in common (or a word that is a
    prefix of the other, e.g. 'Ein' / 'Eintracht'). Stops 'Celta Fortuna' ->
    'La Coruna' style look-alike matches."""
    ta = [t for t in _core(a).split() if len(t) >= 3]
    tb = [t for t in _core(b).split() if len(t) >= 3]
    return any(x == y or x.startswith(y) or y.startswith(x) for x in ta for y in tb)


# Words that legitimately appear in full English/Scottish club names but are
# dropped in football-data short names ("Plymouth Argyle" -> "Plymouth").
_CLUB_WORDS = {"city", "town", "united", "county", "rovers", "wanderers", "athletic", "albion", "harriers",
               "borough", "orient", "stanley", "alexandra", "argyle", "hotspur", "wednesday", "dons", "academical",
               "thistle", "north", "end", "forest", "villa", "palace", "and", "hove", "rangers", "park", "fc", "afc"}


def _full_name_words(short: str) -> set:
    """Words of the club's full name, from the BBC feed slugs where known."""
    from .news_feeds import CLUBS
    for clubs in CLUBS.values():
        if short in clubs:
            return set(clubs[short].split("-"))
    return set()


def _extra_words_ok(feed_name: str, matched: str) -> bool:
    short = set(_core(matched).split())
    exact = short | _full_name_words(matched) | _CLUB_WORDS
    for w in _core(feed_name).split():
        # Exact word, or the short name abbreviates it ("Peterboro" -> Peterborough).
        if w in exact or any(len(h) >= 3 and w.startswith(h) for h in short):
            continue
        return False
    return True
