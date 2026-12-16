from pitch_replay.espn import parse_clock, parse_game, possessions

PLAYERS = {"home": [f"h{i}" for i in range(7)], "away": [f"a{i}" for i in range(7)]}
TEAM = {"home": "9", "away": "5"}


def play(kind, side, clock, *who, made=False, shot=False, period=1, at=(25, -8)):
    return {
        "type": {"text": kind}, "text": f"{kind} by {who}", "team": {"id": TEAM[side]} if side else {},
        "period": {"number": period}, "clock": {"displayValue": clock}, "shootingPlay": shot, "scoringPlay": made,
        "coordinate": {"x": at[0], "y": at[1]}, "homeScore": 0, "awayScore": 0,
        "participants": [{"athlete": {"id": w}} for w in who],
    }


def game(*plays):
    return parse_game({
        "header": {"competitions": [{"competitors": [
            {"homeAway": s, "team": {"id": TEAM[s], "abbreviation": s.upper()}} for s in TEAM]}]},
        "boxscore": {"players": [{"team": {"id": TEAM[s]}, "statistics": [{"athletes": [
            {"starter": i < 5, "athlete": {"id": p, "displayName": p, "jersey": str(i)}}
            for i, p in enumerate(PLAYERS[s])]}]} for s in TEAM]},
        "plays": list(plays),
    })


def test_clock():
    assert parse_clock("11:45") == 705
    assert parse_clock("27.8") == 27.8


def test_possessions_continue_through_offensive_rebounds_and_and_ones():
    g = game(
        play("Jump Shot", "home", "11:40", "h0", shot=True),
        play("Offensive Rebound", "home", "11:38", "h1"),
        play("Layup Shot", "home", "11:36", "h1", shot=True, made=True),
        play("Shooting Foul", "away", "11:36", "a0"),
        play("Free Throw - 1 of 1", "home", "11:36", "h1", shot=True, made=True),
        play("Bad Pass\nTurnover", "away", "11:20", "a1"),
        play("Jump Shot", "home", "11:05", "h0", shot=True),
        play("Defensive Rebound", "away", "11:04", "a2"),
        play("Free Throw - 1 of 2", "away", "10:50", "a0", shot=True, made=True),
        play("Free Throw - 2 of 2", "away", "10:50", "a0", shot=True, made=True),
    )
    assert [(p.offence, p.start_s, p.end_s) for p in possessions(g)] == [
        ("home", 720, 696), ("away", 696, 680), ("home", 680, 664), ("away", 664, 650)]
    assert sum(p.is_shot for p in g.plays) == 3


def test_lineups_follow_substitutions_and_changes_between_periods():
    g = game(
        play("Substitution", "home", "6:00", "h5", "h0"),
        play("Jump Shot", "home", "5:00", "h5", shot=True),
        play("Jump Shot", "home", "11:00", "h6", shot=True, period=2),  # h6 came on between periods
        play("Substitution", "home", "9:00", "h0", "h5", period=2),
        play("Jump Shot", "away", "8:00", "a0", shot=True, period=2),
    )
    home = [{i for i in p.on_floor if i[0] == "h"} for p in g.plays]
    assert home[0] == home[1] == {"h1", "h2", "h3", "h4", "h5"}
    assert {"h5", "h6"} <= home[2] and "h0" not in home[2] and len(home[2]) == 5
    assert "h0" in home[4] and "h5" not in home[4] and len(home[4]) == 5
