"""
mdp_builder.py
--------------
Builds the MDP components from the decision-event DataFrame:
  - transition probability table  P(s' | s, a)
  - reward table                  R(s, a)
  - MDP dict (states, actions, transitions, rewards, discount)

The turnover state (-1 / "turnover") is treated as an absorbing state
with a self-loop on every action and zero reward.
"""

import pandas as pd
import numpy as np
from preprocessor import TURNOVER_STATE


# ------------------------------------------------------------------
# Transition & reward tables
# ------------------------------------------------------------------

def build_transition_probs(df_dec: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a DataFrame with columns:
        zone, event_type, next_state, count, total, prob
    """
    counts = (
        df_dec
        .groupby(["zone", "event_type", "next_state"])
        .size()
        .reset_index(name="count")
    )

    totals = (
        counts
        .groupby(["zone", "event_type"])["count"]
        .sum()
        .reset_index(name="total")
    )

    probs = counts.merge(totals, on=["zone", "event_type"])
    probs["prob"] = probs["count"] / probs["total"]
    return probs


def build_reward_table(df_dec: pd.DataFrame) -> pd.DataFrame:
    """
    R(s, a) = mean reward observed for (zone, event_type).
    Only Shot rows ever have non-zero reward (xG), so this is sparse.

    Returns DataFrame with columns: zone, event_type, reward
    """
    return (
        df_dec
        .groupby(["zone", "event_type"])["reward"]
        .mean()
        .reset_index()
    )


# ------------------------------------------------------------------
# MDP dict
# ------------------------------------------------------------------

def build_mdp(
    transition_probs: pd.DataFrame,
    reward_table: pd.DataFrame,
    discount: float = 0.99,
    nx: int = 8,
    ny: int = 6,
) -> dict:
    """
    Assembles a structured MDP dict:

    {
        "states":   ["z0", ..., "z47", "turnover"],
        "actions":  ["Pass", "Carry", "Shot", "Dribble"],
        "discount": 0.99,

        # nested: transitions[state][action] = [(next_state, prob), ...]
        "transitions": { ... },

        # nested: rewards[state][action] = float
        "rewards": { ... },
    }

    Design choices:
    - Only (zone, action) pairs with observed data are included.
    - Turnover is absorbing: self-loop on all actions, reward 0.
    - State names: z0..z{NX*NY-1} + "turnover".
    """
    n_states = nx * ny

    def zone_name(z):
        return "turnover" if z == TURNOVER_STATE else f"z{int(z)}"

    all_zones    = [f"z{i}" for i in range(n_states)]
    all_states   = all_zones + ["turnover"]
    all_actions  = sorted(transition_probs["event_type"].unique().tolist())

    # ------------------------------------------------------------------
    # Transitions
    # ------------------------------------------------------------------
    transitions: dict[str, dict[str, list[tuple[str, float]]]] = {
        s: {} for s in all_states
    }

    for _, row in transition_probs.iterrows():
        src    = zone_name(row["zone"])
        action = row["event_type"]
        dst    = zone_name(row["next_state"])
        prob   = round(float(row["prob"]), 6)

        if action not in transitions[src]:
            transitions[src][action] = []
        transitions[src][action].append((dst, prob))

    # Turnover absorbing self-loops
    for action in all_actions:
        transitions["turnover"][action] = [("turnover", 1.0)]

    # ------------------------------------------------------------------
    # Rewards
    # ------------------------------------------------------------------
    rewards: dict[str, dict[str, float]] = {s: {} for s in all_states}

    for _, row in reward_table.iterrows():
        src    = zone_name(row["zone"])
        action = row["event_type"]
        r      = float(row["reward"])
        if r != 0.0:
            rewards[src][action] = round(r, 6)

    return {
        "states":      all_states,
        "actions":     all_actions,
        "discount":    discount,
        "transitions": transitions,
        "rewards":     rewards,
        "nx":          nx,
        "ny":          ny,
    }


# ------------------------------------------------------------------
# Validation helpers
# ------------------------------------------------------------------

def validate_mdp(mdp: dict) -> list[str]:
    """
    Lightweight sanity checks. Returns list of warning strings.
    Mirrors Bellman's validator logic.
    """
    warnings = []
    transitions = mdp["transitions"]
    actions     = mdp["actions"]

    for state, action_map in transitions.items():
        if state == "turnover":
            continue

        if not action_map:
            warnings.append(f"WARNING: '{state}' has no outgoing transitions (dead-end zone).")
            continue

        for action, outcomes in action_map.items():
            total = sum(p for _, p in outcomes)
            if abs(total - 1.0) > 1e-4:
                warnings.append(
                    f"WARNING: P(·|{state},{action}) sums to {total:.4f} ≠ 1.0"
                )

    # Check for zones that appear in transitions but not declared
    declared = set(mdp["states"])
    for state, action_map in transitions.items():
        for action, outcomes in action_map.items():
            for dst, _ in outcomes:
                if dst not in declared:
                    warnings.append(f"ERROR: undeclared destination state '{dst}'")

    return warnings


# ------------------------------------------------------------------
# Top-level convenience
# ------------------------------------------------------------------

def build_all(
    df_dec: pd.DataFrame,
    discount: float = 0.99,
    nx: int = 8,
    ny: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Returns (transition_probs, reward_table, mdp_dict)
    """
    tp  = build_transition_probs(df_dec)
    rt  = build_reward_table(df_dec)
    mdp = build_mdp(tp, rt, discount=discount, nx=nx, ny=ny)
    return tp, rt, mdp
