"""Build the ipl_cricket database from Cricsheet's ball-by-ball IPL files.

    python -m fresh_eval.build_ipl_cricket data/cricsheet/ipl_json.zip

The zip comes from https://cricsheet.org/downloads/ (Open Data Commons Attribution License).
We add the balls up into one row per batter, bowler and innings, so the database stays small.

Choices:
- a team that changed its name keeps one row, under its latest name,
- the season is the year the match was played in,
- super overs are left out, as in official statistics,
- winner_id is empty for a match without a result; a tie counts for the super-over winner.
"""

import json
import sqlite3
import sys
import zipfile
from pathlib import Path

OUT = Path(__file__).parent / "database" / "ipl_cricket" / "ipl_cricket.sqlite"

SCHEMA = """
CREATE TABLE teams (
    team_id INTEGER PRIMARY KEY,
    team_name TEXT NOT NULL
);
CREATE TABLE players (
    player_id INTEGER PRIMARY KEY,
    player_name TEXT NOT NULL
);
CREATE TABLE venues (
    venue_id INTEGER PRIMARY KEY,
    venue_name TEXT NOT NULL,
    city TEXT
);
CREATE TABLE matches (
    match_id INTEGER PRIMARY KEY,
    season INTEGER NOT NULL,
    match_date TEXT NOT NULL,
    stage TEXT NOT NULL,
    venue_id INTEGER NOT NULL REFERENCES venues(venue_id),
    team1_id INTEGER NOT NULL REFERENCES teams(team_id),
    team2_id INTEGER NOT NULL REFERENCES teams(team_id),
    toss_winner_id INTEGER NOT NULL REFERENCES teams(team_id),
    toss_decision TEXT NOT NULL,
    result TEXT NOT NULL,
    winner_id INTEGER REFERENCES teams(team_id),
    win_by_runs INTEGER,
    win_by_wickets INTEGER,
    player_of_match_id INTEGER REFERENCES players(player_id)
);
CREATE TABLE innings (
    match_id INTEGER NOT NULL REFERENCES matches(match_id),
    innings_number INTEGER NOT NULL,
    batting_team_id INTEGER NOT NULL REFERENCES teams(team_id),
    total_runs INTEGER NOT NULL,
    wickets_lost INTEGER NOT NULL,
    balls_bowled INTEGER NOT NULL,
    extras INTEGER NOT NULL,
    PRIMARY KEY (match_id, innings_number)
);
CREATE TABLE batting (
    match_id INTEGER NOT NULL REFERENCES matches(match_id),
    player_id INTEGER NOT NULL REFERENCES players(player_id),
    team_id INTEGER NOT NULL REFERENCES teams(team_id),
    batting_position INTEGER NOT NULL,
    runs INTEGER NOT NULL,
    balls_faced INTEGER NOT NULL,
    fours INTEGER NOT NULL,
    sixes INTEGER NOT NULL,
    how_out TEXT NOT NULL,
    PRIMARY KEY (match_id, player_id)
);
CREATE TABLE bowling (
    match_id INTEGER NOT NULL REFERENCES matches(match_id),
    player_id INTEGER NOT NULL REFERENCES players(player_id),
    team_id INTEGER NOT NULL REFERENCES teams(team_id),
    balls_bowled INTEGER NOT NULL,
    runs_conceded INTEGER NOT NULL,
    wickets INTEGER NOT NULL,
    dot_balls INTEGER NOT NULL,
    wides INTEGER NOT NULL,
    no_balls INTEGER NOT NULL,
    PRIMARY KEY (match_id, player_id)
);
"""

LATEST_NAME = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}
NOT_THE_BOWLERS = {"run out", "retired hurt", "retired not out", "retired out", "obstructing the field", "timed out",
                   "hit the ball twice"}
NOT_A_WICKET = {"retired hurt", "retired not out"}  # the batter could have come back


def score_innings(innings: dict) -> tuple[dict, dict, dict]:
    """(totals, batting by name, bowling by name) for one innings."""
    total = {"runs": 0, "wickets": 0, "balls": 0, "extras": 0}
    batting, bowling = {}, {}

    def batter(name):
        return batting.setdefault(
            name, {"position": len(batting) + 1, "runs": 0, "balls": 0, "fours": 0, "sixes": 0, "how_out": "not out"}
        )

    for over in innings.get("overs", []):
        for ball in over["deliveries"]:
            runs, extras = ball["runs"], ball.get("extras", {})
            legal = "wides" not in extras and "noballs" not in extras
            striker = batter(ball["batter"])
            batter(ball["non_striker"])
            bowler = bowling.setdefault(
                ball["bowler"], {"balls": 0, "runs": 0, "wickets": 0, "dots": 0, "wides": 0, "no_balls": 0}
            )

            total["runs"] += runs["total"]
            total["extras"] += runs["extras"]
            total["balls"] += legal

            striker["runs"] += runs["batter"]
            striker["balls"] += "wides" not in extras
            boundary = not runs.get("non_boundary")
            striker["fours"] += runs["batter"] == 4 and boundary
            striker["sixes"] += runs["batter"] == 6 and boundary

            conceded = runs["batter"] + extras.get("wides", 0) + extras.get("noballs", 0)
            bowler["balls"] += legal
            bowler["runs"] += conceded
            bowler["dots"] += legal and conceded == 0
            bowler["wides"] += "wides" in extras
            bowler["no_balls"] += "noballs" in extras

            for wicket in ball.get("wickets", []):
                kind = wicket["kind"]
                batter(wicket["player_out"])["how_out"] = kind
                total["wickets"] += kind not in NOT_A_WICKET
                bowler["wickets"] += kind not in NOT_THE_BOWLERS
    # penalty runs given before or after the innings aren't part of any ball
    penalties = sum(innings.get("penalty_runs", {}).values())
    total["runs"] += penalties
    total["extras"] += penalties
    return total, batting, bowling


class Ids:
    """Numbers 1, 2, 3, ... in order of first appearance."""

    def __init__(self):
        self.ids, self.names = {}, {}

    def get(self, key, name=None):
        number = self.ids.setdefault(key, len(self.ids) + 1)
        self.names[number] = name or key  # the latest spelling wins
        return number


def build(matches: list[tuple[int, dict]], path: Path = OUT) -> Path:
    teams, players, venues, cities = Ids(), Ids(), Ids(), {}
    rows = {"matches": [], "innings": [], "batting": [], "bowling": []}

    for match_id, match in sorted(matches, key=lambda m: (m[1]["info"]["dates"][0], m[0])):
        info = match["info"]
        registry = info["registry"]
        team = lambda name: teams.get(LATEST_NAME.get(name, name))
        player = lambda name: players.get(registry["people"][name], name)
        name, _, suffix = info["venue"].partition(",")
        venue_id = venues.get(registry.get("venues", {}).get(info["venue"], name), name.strip())
        if info.get("city") or suffix:
            cities.setdefault(venue_id, info.get("city") or suffix.strip())

        team1, team2 = info["teams"]
        outcome, by = info["outcome"], info["outcome"].get("by", {})
        winner = outcome.get("winner") or outcome.get("eliminator")
        best = info.get("player_of_match")
        rows["matches"].append((
            match_id, int(info["dates"][0][:4]), info["dates"][0], info["event"].get("stage", "League"), venue_id,
            team(team1), team(team2), team(info["toss"]["winner"]), info["toss"]["decision"],
            outcome.get("result", "win"), team(winner) if winner else None, by.get("runs"), by.get("wickets"),
            player(best[0]) if best else None,
        ))
        played = [i for i in match["innings"] if not i.get("super_over")]
        for number, innings in enumerate(played, start=1):
            batting_team = innings["team"]
            bowling_team = team2 if batting_team == team1 else team1
            total, batting, bowling = score_innings(innings)
            rows["innings"].append(
                (match_id, number, team(batting_team), total["runs"], total["wickets"], total["balls"], total["extras"])
            )
            for name, b in batting.items():
                rows["batting"].append((match_id, player(name), team(batting_team), b["position"], b["runs"], b["balls"],
                                        b["fours"], b["sixes"], b["how_out"]))
            for name, b in bowling.items():
                rows["bowling"].append((match_id, player(name), team(bowling_team), b["balls"], b["runs"], b["wickets"],
                                        b["dots"], b["wides"], b["no_balls"]))

    tables = {
        "teams": list(teams.names.items()),
        "players": list(players.names.items()),
        "venues": [(i, name, cities.get(i)) for i, name in venues.names.items()],
        **rows,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")
    con.executescript(SCHEMA)
    for table, table_rows in tables.items():
        con.executemany(f"INSERT INTO {table} VALUES ({', '.join('?' * len(table_rows[0]))})", table_rows)
        print(f"{table}: {len(table_rows)} rows")
    con.commit()
    con.execute("VACUUM")
    con.close()
    return path


def read_zip(zip_path: str) -> list[tuple[int, dict]]:
    with zipfile.ZipFile(zip_path) as z:
        return [(int(Path(n).stem), json.loads(z.read(n))) for n in z.namelist() if n.endswith(".json")]


if __name__ == "__main__":
    print(build(read_zip(sys.argv[1])))
