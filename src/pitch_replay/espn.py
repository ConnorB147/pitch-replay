"""ESPN's play-by-play for one NBA game: plays, who was on the floor, and possessions."""

from dataclasses import dataclass, replace
import json
from pathlib import Path
import urllib.request

SUMMARY_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={}"
QUARTER_SECONDS, OVERTIME_SECONDS = 720.0, 300.0


@dataclass(frozen=True)
class Player:
    id: str
    name: str
    jersey: str
    side: str  # "home" or "away"
    starter: bool


@dataclass(frozen=True)
class Play:
    period: int
    clock_s: float  # seconds left in the period, as logged
    side: str | None  # team the play is credited to
    kind: str  # ESPN's own label, e.g. "Pullup Jump Shot"
    text: str
    player_ids: tuple[str, ...]
    is_shot: bool  # field goal attempts only
    made: bool
    shot_xy: tuple[float, float] | None  # feet: x 0-50 across with the basket at 25, y out from the basket
    home_score: int
    away_score: int
    on_floor: frozenset[str] = frozenset()  # player ids after this play


@dataclass(frozen=True)
class Possession:
    number: int  # counts from 1 over the whole game
    period: int
    start_s: float
    end_s: float
    offence: str  # "home" or "away"
    plays: tuple[Play, ...]


@dataclass(frozen=True)
class Game:
    teams: dict[str, str]  # side -> abbreviation
    players: dict[str, Player]
    plays: list[Play]


def get_game(event_id: str, cache: Path) -> Game:
    """Download a finished game once, then read it from the cache folder."""
    path = Path(cache) / f"espn_{event_id}.json"
    if not path.exists():
        with urllib.request.urlopen(SUMMARY_URL.format(int(event_id)), timeout=30) as response:
            data = response.read()
        if not json.loads(data).get("plays"):
            raise ValueError(f"ESPN has no play-by-play for NBA game {event_id}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return parse_game(json.loads(path.read_text(encoding="utf-8")))


def parse_clock(text: str) -> float:
    """Seconds left from "11:45" or "27.8"."""
    minutes, _, seconds = text.rpartition(":")
    return int(minutes or 0) * 60 + float(seconds)


def parse_game(data: dict) -> Game:
    """Turn ESPN's summary JSON into a Game, with the five players on the floor worked out for every play."""
    competitors = data["header"]["competitions"][0]["competitors"]
    sides = {c["team"]["id"]: c["homeAway"] for c in competitors}
    teams = {c["homeAway"]: c["team"]["abbreviation"] for c in competitors}
    players = {}
    for team in data["boxscore"]["players"]:
        for row in team["statistics"][0]["athletes"]:
            athlete = row["athlete"]
            players[athlete["id"]] = Player(
                athlete["id"], athlete["displayName"], athlete.get("jersey", ""), sides[team["team"]["id"]],
                bool(row.get("starter")),
            )
    plays = []
    for raw in data["plays"]:
        kind = " ".join(raw["type"]["text"].split())
        is_shot = bool(raw.get("shootingPlay")) and "Free Throw" not in kind
        at = raw.get("coordinate") or {}
        plays.append(
            Play(
                raw["period"]["number"], parse_clock(raw["clock"]["displayValue"]),
                sides.get(raw.get("team", {}).get("id")), kind, " ".join(raw["text"].split()),
                tuple(p["athlete"]["id"] for p in raw.get("participants", [])), is_shot, bool(raw.get("scoringPlay")),
                (float(at["x"]), float(at["y"])) if is_shot and 0 <= at.get("x", -1) <= 50 else None,
                raw["homeScore"], raw["awayScore"],
            )
        )
    return Game(teams, players, _with_lineups(plays, players))


def _with_lineups(plays, players):
    """Fill in on_floor. ESPN logs no substitutions between periods, so each period's first five is inferred:
    anyone who does something, or is subbed out, before being subbed in must have started the period."""
    result, previous = [], {p.id for p in players.values() if p.starter}
    for period in sorted({p.period for p in plays}):
        period_plays = [p for p in plays if p.period == period]
        started, entered = [], set()
        for play in period_plays:
            if play.kind == "Substitution":
                came_in, went_out = play.player_ids[:2]
                if went_out not in entered and went_out not in started:
                    started.append(went_out)
                entered.add(came_in)
            elif "Technical" not in play.kind:  # the bench can be called for those
                started += [i for i in play.player_ids if i in players and i not in entered and i not in started]
        floor = set()
        for side in ("home", "away"):
            five = [i for i in started if players[i].side == side][:5]
            # Anyone still missing did nothing all period; the previous five is the best guess.
            five += [i for i in previous if players[i].side == side and i not in five and i not in entered][: 5 - len(five)]
            floor |= set(five)
        for play in period_plays:
            if play.kind == "Substitution":
                floor = (floor - {play.player_ids[1]}) | {play.player_ids[0]}
            result.append(replace(play, on_floor=frozenset(floor)))
        previous = floor
    return result


def _ends_possession(play, following):
    """The side that just lost the ball, or None. `following` is the rest of the period."""
    other = {"home": "away", "away": "home"}
    if play.kind == "Defensive Rebound":
        return other[play.side]
    if "Turnover" in play.kind:
        return play.side
    if "Free Throw" in play.kind:
        taken, _, total = play.kind.rpartition(" - ")[2].partition(" of ")
        last = total and taken == total and "Flagrant" not in play.kind
        return play.side if last and play.made else None
    if play.is_shot and play.made:
        # An and-one keeps the possession going until its free throw.
        and_one = any(p.kind.endswith("1 of 1") and p.clock_s == play.clock_s and p.side == play.side for p in following)
        return None if and_one else play.side
    return None


def possessions(game: Game) -> list[Possession]:
    """Every possession in order. An offensive rebound continues the same one."""
    result = []
    for period in sorted({p.period for p in game.plays}):
        plays = [p for p in game.plays if p.period == period]
        start = QUARTER_SECONDS if period <= 4 else OVERTIME_SECONDS
        current, offence = [], None
        for i, play in enumerate(plays):
            current.append(play)
            lost = _ends_possession(play, plays[i + 1 :])
            if lost is None and play.kind != "End Period":
                if offence is None and play.side and (play.is_shot or "Free Throw" in play.kind):
                    offence = play.side
                continue
            offence = lost or offence
            # ESPN can log a steal and the basket off it, or a putback, at the same second.
            if offence and (start > play.clock_s or any(p.is_shot for p in current)):
                result.append(Possession(len(result) + 1, period, start, play.clock_s, offence, tuple(current)))
                start, current = play.clock_s, []
            offence = None
    return result
