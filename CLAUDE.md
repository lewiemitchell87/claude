# CLAUDE.md

This repo is `footyvalue`, a football value/trading engine used to produce a
**daily Betfair Exchange pre-match trade sheet**.

- When asked to run the daily research / trade sheet, follow
  `research/PLAYBOOK.md` exactly (quant run → scouts → market analyst → risk
  manager → editor).
- Never invent prices, team news or results. If data access is blocked
  (missing `ODDS_API_KEY`, blocked hosts), report what is blocked and stop.
- Nothing in this repo places bets; output is advisory for manual placement.
- Tests: `python -m pytest -q`. Offline demo: `python -m footyvalue.cli research --demo`.
- Model check: `python -m footyvalue.cli calibrate` (monthly). Install with `python -m pip`, not `pip`.
- Team news: `python -m footyvalue.cli feeds --teams "..."` (BBC club RSS, 92 EFL + 42 SPFL clubs). Never use NewsNow (robots.txt bars anthropic-ai).
- Article text when page tools are refused: `python -m footyvalue.cli read <url>`.
- Network hosts needed: `api.the-odds-api.com` (odds), `www.football-data.co.uk` (results history), `feeds.bbci.co.uk`, `newsfeed.kicker.de`, `dwh.lequipe.fr` and the news sites listed in `research/PLAYBOOK.md`.
