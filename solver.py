"""
solver.py
---------
Value Iteration and Policy Iteration over the MDP dict from mdp_builder.

Both solvers return a SolverResult dict:
{
    "V":       {state: float},          # optimal state values
    "policy":  {state: action | None},  # optimal action per state
    "Q":       {state: {action: float}},# Q-values
    "iterations": int,
    "delta":      float,                # final max-delta (VI) or 0 (PI)
    "method":     "vi" | "pi",
}

States with no outgoing transitions (dead-ends / turnover) get V=0, policy=None.
"""

import numpy as np
from typing import Any


MDP   = dict[str, Any]
State = str
Action = str


# ------------------------------------------------------------------
# Shared helpers
# ------------------------------------------------------------------

def _q_values(state: State, V: dict[State, float], mdp: MDP) -> dict[Action, float]:
    """Compute Q(s, a) for all available actions at `state`."""
    gamma       = mdp["discount"]
    transitions = mdp["transitions"]
    rewards     = mdp["rewards"]
    action_map  = transitions.get(state, {})

    q = {}
    for action, outcomes in action_map.items():
        r = rewards.get(state, {}).get(action, 0.0)
        q[action] = r + gamma * sum(p * V.get(dst, 0.0) for dst, p in outcomes)
    return q


def _greedy_policy(V: dict[State, float], mdp: MDP) -> dict[State, Action | None]:
    policy = {}
    for state in mdp["states"]:
        q = _q_values(state, V, mdp)
        policy[state] = max(q, key=q.__getitem__) if q else None
    return policy


def _compute_all_q(V: dict[State, float], mdp: MDP) -> dict[State, dict[Action, float]]:
    return {s: _q_values(s, V, mdp) for s in mdp["states"]}


# ------------------------------------------------------------------
# Value Iteration
# ------------------------------------------------------------------

def value_iteration(
    mdp: MDP,
    epsilon: float = 1e-4,
    max_iter: int = 10_000,
) -> dict:
    V = {s: 0.0 for s in mdp["states"]}

    for i in range(1, max_iter + 1):
        delta = 0.0
        V_new = {}
        for state in mdp["states"]:
            q = _q_values(state, V, mdp)
            v_new = max(q.values()) if q else 0.0
            delta = max(delta, abs(v_new - V[state]))
            V_new[state] = v_new
        V = V_new
        if delta < epsilon:
            break

    Q      = _compute_all_q(V, mdp)
    policy = _greedy_policy(V, mdp)

    return {
        "V": V, "policy": policy, "Q": Q,
        "iterations": i, "delta": delta, "method": "vi",
    }


# ------------------------------------------------------------------
# Policy Iteration
# ------------------------------------------------------------------

def _policy_evaluation(
    policy: dict[State, Action | None],
    mdp: MDP,
    eval_epsilon: float = 1e-6,
    max_iter: int = 10_000,
) -> dict[State, float]:
    """Iterative policy evaluation (works without matrix inversion)."""
    gamma       = mdp["discount"]
    transitions = mdp["transitions"]
    rewards     = mdp["rewards"]
    V = {s: 0.0 for s in mdp["states"]}

    for _ in range(max_iter):
        delta = 0.0
        for state in mdp["states"]:
            action = policy.get(state)
            if action is None:
                continue
            outcomes = transitions.get(state, {}).get(action, [])
            r = rewards.get(state, {}).get(action, 0.0)
            v_new = r + gamma * sum(p * V.get(dst, 0.0) for dst, p in outcomes)
            delta = max(delta, abs(v_new - V[state]))
            V[state] = v_new
        if delta < eval_epsilon:
            break

    return V


def policy_iteration(
    mdp: MDP,
    eval_epsilon: float = 1e-6,
    max_iter: int = 1_000,
) -> dict:
    # Initialize with arbitrary policy (first available action, or None)
    policy: dict[State, Action | None] = {}
    for state in mdp["states"]:
        actions = list(mdp["transitions"].get(state, {}).keys())
        policy[state] = actions[0] if actions else None

    for i in range(1, max_iter + 1):
        V       = _policy_evaluation(policy, mdp, eval_epsilon)
        new_pol = _greedy_policy(V, mdp)

        if new_pol == policy:
            break
        policy = new_pol

    Q = _compute_all_q(V, mdp)

    return {
        "V": V, "policy": policy, "Q": Q,
        "iterations": i, "delta": 0.0, "method": "pi",
    }


# ------------------------------------------------------------------
# Compare both
# ------------------------------------------------------------------

def compare_solvers(
    mdp: MDP,
    epsilon: float = 1e-4,
) -> dict:
    """
    Run both solvers and return a comparison dict:
    {
        "vi":  SolverResult,
        "pi":  SolverResult,
        "max_V_diff":    float,   # max |V_vi - V_pi| across states
        "policy_agreement": float # fraction of states with matching policy
    }
    """
    vi = value_iteration(mdp, epsilon=epsilon)
    pi = policy_iteration(mdp)

    states = mdp["states"]
    v_diffs = [abs(vi["V"][s] - pi["V"][s]) for s in states]
    p_agree = sum(vi["policy"][s] == pi["policy"][s] for s in states) / len(states)

    return {
        "vi": vi,
        "pi": pi,
        "max_V_diff":       max(v_diffs),
        "policy_agreement": p_agree,
    }


# ------------------------------------------------------------------
# Pretty print
# ------------------------------------------------------------------

def print_result(result: dict, mdp: MDP, top_n: int = 10):
    method = result["method"].upper()
    print(f"\n{'='*50}")
    print(f"  Solver: {method}  |  Iterations: {result['iterations']}  |  Δ: {result['delta']:.6f}")
    print(f"{'='*50}")

    V      = result["V"]
    policy = result["policy"]
    Q      = result["Q"]

    # Top-N states by value (exclude turnover)
    ranked = sorted(
        [(s, v) for s, v in V.items() if s != "turnover"],
        key=lambda x: x[1], reverse=True
    )

    print(f"\nTop {top_n} states by V*(s):")
    for state, val in ranked[:top_n]:
        act = policy.get(state, "—")
        print(f"  {state:<12}  V* = {val:8.4f}   π* = {act}")

    print(f"\nQ-values for top state ({ranked[0][0]}):")
    top_state = ranked[0][0]
    for action, q in sorted(Q[top_state].items(), key=lambda x: x[1], reverse=True):
        print(f"  Q({top_state}, {action:<8}) = {q:.4f}")
