"""
loader.py
---------
Loads raw StatsBomb open-data JSON files.
Assumes the canonical open-data directory structure:

    <root>/
        data/
            competitions.json
            matches/{competition_id}/{season_id}.json
            events/{match_id}.json
            lineups/{match_id}.json
"""

import json
from pathlib import Path


class StatsBombLoader:
    def __init__(self, root: str | Path):
        """
        Parameters
        ----------
        root : path to the open-data repo root (the folder that contains /data)
        """
        self.root = Path(root)
        self.data = self.root / "data"
        self._check_structure()

    def _check_structure(self):
        for sub in ["competitions.json", "matches", "events", "lineups"]:
            p = self.data / sub
            if not p.exists():
                raise FileNotFoundError(
                    f"Expected '{p}' — is '{self.root}' the open-data root?"
                )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def competitions(self) -> list[dict]:
        return self._load_json(self.data / "competitions.json")

    def matches(self, competition_id: int, season_id: int) -> list[dict]:
        p = self.data / "matches" / str(competition_id) / f"{season_id}.json"
        return self._load_json(p)

    def events(self, match_id: int) -> list[dict]:
        return self._load_json(self.data / "events" / f"{match_id}.json")

    def lineups(self, match_id: int) -> list[dict]:
        return self._load_json(self.data / "lineups" / f"{match_id}.json")

    def find_match(
        self,
        competition_id: int,
        season_id: int,
        home_team: str | None = None,
        away_team: str | None = None,
        match_id: int | None = None,
    ) -> dict:
        """
        Find a specific match. Supply either match_id or (home_team, away_team).
        Returns the match metadata dict.
        """
        matches = self.matches(competition_id, season_id)

        if match_id is not None:
            for m in matches:
                if m["match_id"] == match_id:
                    return m
            raise ValueError(f"match_id {match_id} not found in {competition_id}/{season_id}")

        if home_team or away_team:
            for m in matches:
                ht = m["home_team"]["home_team_name"]
                at = m["away_team"]["away_team_name"]
                if (home_team is None or home_team.lower() in ht.lower()) and \
                   (away_team is None or away_team.lower() in at.lower()):
                    return m
            raise ValueError(
                f"No match found for home='{home_team}' away='{away_team}' "
                f"in competition {competition_id} season {season_id}"
            )

        raise ValueError("Supply match_id or at least one of home_team / away_team")

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _load_json(path: Path) -> list | dict:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        with open(path, encoding="utf-8") as f:
            return json.load(f)
