import sqlite3

import pytest

from fresh_eval import build_ipl_cricket, build_train_bookings


@pytest.fixture(scope="module")
def trains(tmp_path_factory):
    con = sqlite3.connect(build_train_bookings.build(tmp_path_factory.mktemp("trains") / "t.sqlite"))
    yield con
    con.close()


# Each query looks for rows that break a rule, so it must return nothing.
@pytest.mark.parametrize("broken", [
    "SELECT pnr FROM bookings WHERE booking_date > journey_date",
    "SELECT pnr FROM bookings b WHERE total_fare != (SELECT sum(fare) FROM tickets t WHERE t.pnr = b.pnr)",
    "SELECT pnr FROM bookings WHERE pnr NOT IN (SELECT pnr FROM tickets)",
    "SELECT b.pnr FROM bookings b LEFT JOIN train_stops f ON f.train_number = b.train_number AND f.station_code = b.from_station "
    "LEFT JOIN train_stops t ON t.train_number = b.train_number AND t.station_code = b.to_station "
    "WHERE f.stop_number IS NULL OR t.stop_number IS NULL OR f.stop_number >= t.stop_number",
    "SELECT pnr FROM cancellations JOIN bookings USING (pnr) WHERE cancelled_on NOT BETWEEN booking_date AND journey_date "
    "OR refund_amount > total_fare",
    "SELECT 1 FROM tickets JOIN bookings USING (pnr) WHERE seat_number IS NOT NULL "
    "GROUP BY train_number, journey_date, coach, seat_number HAVING count(*) > 1",
    "SELECT 1 FROM tickets JOIN bookings USING (pnr) GROUP BY passenger_id, journey_date HAVING count(*) > 1",
    "SELECT ticket_id FROM tickets WHERE (status = 'Confirmed') != (seat_number IS NOT NULL)",
    "SELECT full_name FROM passengers GROUP BY full_name HAVING count(*) > 1",
    "SELECT 1 FROM train_stops a JOIN train_stops b ON a.train_number = b.train_number AND b.stop_number = a.stop_number + 1 "
    "WHERE b.distance_km <= a.distance_km OR b.day_number * 1440 + substr(b.arrival_time, 1, 2) * 60 + substr(b.arrival_time, 4) "
    "<= a.day_number * 1440 + substr(a.departure_time, 1, 2) * 60 + substr(a.departure_time, 4) - 1440 * (a.departure_time < a.arrival_time)",
])
def test_train_data_makes_sense(trains, broken):
    assert trains.execute(broken).fetchall() == []


def test_train_data_is_the_same_every_time(trains, tmp_path):
    again = sqlite3.connect(build_train_bookings.build(tmp_path / "t.sqlite"))
    assert list(again.iterdump()) == list(trains.iterdump())
    again.close()


def ball(batter, bowler, runs=0, non_striker="B", extras=None, wicket=None):
    extra = sum((extras or {}).values())
    d = {"batter": batter, "bowler": bowler, "non_striker": non_striker,
         "runs": {"batter": runs, "extras": extra, "total": runs + extra}}
    if extras:
        d["extras"] = extras
    if wicket:
        d["wickets"] = [{"player_out": batter, "kind": wicket}]
    return d


def test_one_innings_is_added_up_like_a_scorecard():
    innings = {"team": "X", "overs": [{"over": 0, "deliveries": [
        ball("A", "P", 4),
        ball("A", "P", 6),
        ball("A", "P", extras={"wides": 1}),  # not a ball faced or bowled, but the bowler pays
        ball("A", "P", 1, extras={"noballs": 1}),  # faced, not a legal ball
        ball("A", "P", extras={"legbyes": 2}),  # a dot ball for the bowler
        ball("A", "P", wicket="run out"),  # not the bowler's wicket
        ball("C", "P", wicket="bowled"),
        ball("D", "P", wicket="retired hurt"),  # not a wicket
    ]}]}
    total, batting, bowling = build_ipl_cricket.score_innings(innings)
    assert total == {"runs": 15, "wickets": 2, "balls": 6, "extras": 4}
    assert batting["A"] == {"position": 1, "runs": 11, "balls": 5, "fours": 1, "sixes": 1, "how_out": "run out"}
    assert batting["B"]["position"] == 2 and batting["B"]["how_out"] == "not out"
    assert bowling["P"] == {"balls": 6, "runs": 13, "wickets": 1, "dots": 4, "wides": 1, "no_balls": 1}


def test_ipl_build_joins_renamed_teams_and_skips_super_overs(tmp_path):
    def match(day, team1, team2, outcome, super_over=False):
        innings = [{"team": team1, "overs": [{"over": 0, "deliveries": [ball("A", "P", 4)]}]},
                   {"team": team2, "overs": [{"over": 0, "deliveries": [ball("P", "A", 4, non_striker="Q")]}]}]
        if super_over:
            innings.append({**innings[0], "super_over": True})
        return {"info": {"dates": [day], "teams": [team1, team2], "venue": "Ground, Delhi", "event": {"name": "IPL"},
                         "toss": {"winner": team1, "decision": "bat"}, "outcome": outcome,
                         "registry": {"people": {n: n * 8 for n in "ABPQ"}, "venues": {"Ground, Delhi": "v1"}}},
                "innings": innings}

    path = build_ipl_cricket.build([
        (2, match("2021-04-10", "Delhi Capitals", "Punjab Kings", {"result": "tie", "eliminator": "Punjab Kings"}, True)),
        (1, match("2012-04-10", "Delhi Daredevils", "Kings XI Punjab", {"result": "no result"})),
    ], tmp_path / "ipl.sqlite")
    con = sqlite3.connect(path)
    assert con.execute("SELECT team_name FROM teams ORDER BY team_id").fetchall() == [("Delhi Capitals",), ("Punjab Kings",)]
    assert con.execute("SELECT season, result, winner_id FROM matches ORDER BY season").fetchall() == [
        (2012, "no result", None), (2021, "tie", 2)]
    assert con.execute("SELECT count(*) FROM innings").fetchone() == (4,)
    assert con.execute("SELECT venue_name, city FROM venues").fetchall() == [("Ground", "Delhi")]
    con.close()


# Well-known records, to check the committed database against the real world
@pytest.mark.parametrize("query, expected", [
    ("SELECT player_name, runs, balls_faced, sixes FROM batting JOIN players USING (player_id) ORDER BY runs DESC LIMIT 1",
     ("CH Gayle", 175, 66, 17)),
    ("SELECT player_name, season, sum(runs) AS total FROM batting JOIN matches USING (match_id) JOIN players USING (player_id) "
     "GROUP BY player_id, season ORDER BY total DESC LIMIT 1", ("V Kohli", 2016, 973)),
    ("SELECT total_runs FROM innings WHERE wickets_lost = 10 ORDER BY total_runs LIMIT 1", (49,)),
    ("SELECT team_name FROM matches JOIN teams ON team_id = winner_id WHERE season = 2008 AND stage = 'Final'",
     ("Rajasthan Royals",)),
])
def test_ipl_database_matches_known_records(query, expected):
    con = sqlite3.connect(build_ipl_cricket.OUT)
    assert con.execute(query).fetchone() == expected
    con.close()
