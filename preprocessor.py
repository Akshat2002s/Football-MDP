"""
preprocessor.py
---------------
Transforms raw StatsBomb event list into a clean, analysis-ready DataFrame.

Pipeline:
  1. Flatten nested JSON → tabular rows
  2. Filter out non-game events
  3. Infer attacking direction per (team, period) from shot locations
  4. Normalize coordinates so every team always attacks right (x → 120)
  5. Discretize pitch into NX × NY zones
  6. Label decision events and compute next_state / turnover / reward
"""

import pandas as pd
import numpy as np

# ------------------------------------------------------------------
# Constants
# ------------------------------------------------------------------

NON_GAME_EVENTS = {
    "Starting XI", "Half Start", "Half End",
    "Substitution", "Injury Stoppage", "Tactical Shift",
    "Referee Ball-Drop", "50/50",
}

DECISION_EVENTS = {"Pass", "Carry", "Shot", "Dribble"}

TURNOVER_STATE = -1

NX_DEFAULT = 8
NY_DEFAULT = 6
PITCH_X = 120.0
PITCH_Y = 80.0


# ------------------------------------------------------------------
# Flattening
# ------------------------------------------------------------------

def flatten_event(e: dict) -> dict:
    row = {
        "event_id":        e.get("id"),
        "index":           e.get("index"),
        "period":          e.get("period"),
        "minute":          e.get("minute"),
        "second":          e.get("second"),
        "possession":      e.get("possession"),
        "possession_team": e.get("possession_team", {}).get("name"),
        "team":            e.get("team", {}).get("name"),
        "player":          e.get("player", {}).get("name"),
        "play_pattern":    e.get("play_pattern", {}).get("name"),
        "event_type":      e.get("type", {}).get("name"),
        "start_x": None, "start_y": None,
        "end_x":   None, "end_y":   None,
        "outcome": None, "shot_xg": None,
    }

    loc = e.get("location")
    if loc:
        row["start_x"], row["start_y"] = loc[0], loc[1]

    if "pass" in e:
        el = e["pass"].get("end_location")
        if el:
            row["end_x"], row["end_y"] = el[0], el[1]
        row["outcome"] = e["pass"].get("outcome", {}).get("name")

    elif "carry" in e:
        el = e["carry"].get("end_location")
        if el:
            row["end_x"], row["end_y"] = el[0], el[1]

    elif "shot" in e:
        el = e["shot"].get("end_location")
        if el:
            row["end_x"], row["end_y"] = el[0], el[1]
        row["outcome"]  = e["shot"].get("outcome", {}).get("name")
        row["shot_xg"]  = e["shot"].get("statsbomb_xg")

    elif "dribble" in e:
        row["outcome"] = e["dribble"].get("outcome", {}).get("name")

    return row


def flatten_events(events: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame([flatten_event(e) for e in events])
    df = df[~df["event_type"].isin(NON_GAME_EVENTS)].copy()
    df = df.sort_values(["period", "index"]).reset_index(drop=True)
    return df


# ------------------------------------------------------------------
# Direction normalization
# ------------------------------------------------------------------

def _infer_attacking_direction(df: pd.DataFrame) -> dict[tuple, bool]:
    """
    Returns {(team, period): attacking_right} using mean shot x.
    Falls back to True (attacking right) when no shots exist for a pair.
    """
    shots = df[df["event_type"] == "Shot"].copy()
    if shots.empty:
        teams   = df["team"].unique()
        periods = df["period"].unique()
        return {(t, p): True for t in teams for p in periods}

    direction = (
        shots.groupby(["team", "period"])["start_x"]
        .mean()
        .reset_index()
    )
    direction["attacking_right"] = direction["start_x"] > (PITCH_X / 2)
    lookup = {
        (row["team"], row["period"]): row["attacking_right"]
        for _, row in direction.iterrows()
    }

    # fill missing (team, period) combos
    for team in df["team"].unique():
        for period in df["period"].unique():
            if (team, period) not in lookup:
                lookup[(team, period)] = True

    return lookup


def normalize_coords(df: pd.DataFrame) -> pd.DataFrame:
    """Add norm_x, norm_y, norm_end_x, norm_end_y columns."""
    lookup = _infer_attacking_direction(df)

    def _norm(row):
        ar = lookup.get((row["team"], row["period"]), True)
        if ar:
            row["norm_x"]     = row["start_x"]
            row["norm_y"]     = row["start_y"]
            row["norm_end_x"] = row["end_x"]
            row["norm_end_y"] = row["end_y"]
        else:
            row["norm_x"]     = (PITCH_X - row["start_x"]) if pd.notna(row["start_x"]) else None
            row["norm_y"]     = row["start_y"]
            row["norm_end_x"] = (PITCH_X - row["end_x"])   if pd.notna(row["end_x"])   else None
            row["norm_end_y"] = row["end_y"]
        return row

    return df.apply(_norm, axis=1)


# ------------------------------------------------------------------
# Zone discretization
# ------------------------------------------------------------------

def get_zone(x, y, nx: int = NX_DEFAULT, ny: int = NY_DEFAULT) -> int | None:
    if pd.isna(x) or pd.isna(y):
        return None
    zx = min(int(x // (PITCH_X / nx)), nx - 1)
    zy = min(int(y // (PITCH_Y / ny)), ny - 1)
    return zy * nx + zx


def assign_zones(df: pd.DataFrame, nx: int = NX_DEFAULT, ny: int = NY_DEFAULT) -> pd.DataFrame:
    """Uses raw (not normalized) start coords — call after flatten."""
    df = df.copy()
    df["zone"] = df.apply(lambda r: get_zone(r["start_x"], r["start_y"], nx, ny), axis=1)
    return df


# ------------------------------------------------------------------
# Decision-event labeling
# ------------------------------------------------------------------

def build_decisions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter to decision events, compute next_state and reward.

    next_state:
        TURNOVER_STATE (-1)  if possession changes or sequence ends
        zone of next event   otherwise

    reward:
        shot_xg              for Shot events
        0                    otherwise
    """
    df_dec = (
        df[df["event_type"].isin(DECISION_EVENTS)]
        .copy()
        .sort_values(["period", "index"])
        .reset_index(drop=True)
    )

    df_dec["next_zone"] = df_dec["zone"].shift(-1)
    df_dec["next_team"] = df_dec["team"].shift(-1)

    df_dec["turnover"] = (
        (df_dec["team"] != df_dec["next_team"]) |
        df_dec["next_zone"].isna()
    )

    df_dec["next_state"] = df_dec.apply(
        lambda r: TURNOVER_STATE if r["turnover"] else int(r["next_zone"]),
        axis=1,
    )

    df_dec["reward"] = df_dec.apply(
        lambda r: r["shot_xg"] if r["event_type"] == "Shot" and pd.notna(r["shot_xg"]) else 0.0,
        axis=1,
    )

    return df_dec


# ------------------------------------------------------------------
# Top-level convenience
# ------------------------------------------------------------------

def preprocess(
    events: list[dict],
    nx: int = NX_DEFAULT,
    ny: int = NY_DEFAULT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Full preprocessing pipeline.

    Returns
    -------
    df       : all events (normalized coords + zones)
    df_dec   : decision events with next_state and reward columns
    """
    df = flatten_events(events)
    df = normalize_coords(df)
    df = assign_zones(df, nx, ny)
    df_dec = build_decisions(df)
    return df, df_dec
