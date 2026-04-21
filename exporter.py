"""
exporter.py
-----------
Exports the MDP dict (from mdp_builder) to a Bellman-compatible .mdp file.

Design choices (documented in main README):
- Only (zone, action) pairs with observed data are emitted.
- Turnover is absorbing: self-loop on all actions, reward 0.
- Transition probs are rounded to 6 dp; rows that don't sum exactly
  to 1.0 due to rounding have their largest outcome adjusted.
"""

from pathlib import Path
import pandas as pd


def _fix_probs(outcomes: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """Ensure probabilities sum to exactly 1.0 after rounding."""
    total = sum(p for _, p in outcomes)
    diff  = round(1.0 - total, 6)
    if diff == 0.0 or not outcomes:
        return outcomes
    # add residual to the highest-prob outcome
    idx_max = max(range(len(outcomes)), key=lambda i: outcomes[i][1])
    lst = list(outcomes)
    dst, p = lst[idx_max]
    lst[idx_max] = (dst, round(p + diff, 6))
    return lst


def export_mdp(
    mdp: dict,
    name: str,
    path: str | Path,
) -> Path:
    """
    Write a Bellman .mdp file.

    Parameters
    ----------
    mdp  : MDP dict from mdp_builder.build_mdp()
    name : MDP name used in the mdp { } header
    path : output file path (e.g. "output/football.mdp")

    Returns
    -------
    Path to the written file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    states      = mdp["states"]
    actions     = mdp["actions"]
    discount    = mdp["discount"]
    transitions = mdp["transitions"]
    rewards     = mdp["rewards"]

    lines = []
    w = lines.append  # shorthand

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------
    w(f"mdp {name} {{")
    w("")

    # States
    w(f"    states: {', '.join(states)};")

    # Actions
    w(f"    actions: {', '.join(actions)};")

    # Discount
    w(f"    discount: {discount};")
    w("")

    # ------------------------------------------------------------------
    # Rewards  R(s, a)
    # ------------------------------------------------------------------
    non_zero_rewards = [
        (s, a, r)
        for s, action_map in rewards.items()
        for a, r in action_map.items()
        if r != 0.0
    ]

    if non_zero_rewards:
        w("    rewards:")
        for s, a, r in sorted(non_zero_rewards):
            w(f"        {s}, {a} = {r:.6f};")
        w("")

    # ------------------------------------------------------------------
    # Transitions
    # ------------------------------------------------------------------
    w("    transitions:")

    for state in states:
        action_map = transitions.get(state, {})
        for action in sorted(action_map.keys()):
            outcomes = action_map[action]
            outcomes = _fix_probs(outcomes)
            for dst, prob in sorted(outcomes, key=lambda x: x[1], reverse=True):
                w(f"        {state}, {action} :- {dst} : {prob:.6f};")

    w("")

    # ------------------------------------------------------------------
    # Footer
    # ------------------------------------------------------------------
    w("}")

    output = "\n".join(lines) + "\n"
    path.write_text(output, encoding="utf-8")

    print(f"[exporter] Written → {path}  ({len(lines)} lines)")
    return path


# ------------------------------------------------------------------
# Policy report — plain text file
# ------------------------------------------------------------------

def _compute_actual_policy(df_dec: pd.DataFrame) -> dict[str, str]:
    """
    Derives the 'actual' policy from data: most frequent action per zone.
    Returns {state_name: action}.
    """
    actual = (
        df_dec[df_dec["zone"].notna()]
        .groupby("zone")["event_type"]
        .agg(lambda x: x.value_counts().idxmax())
        .to_dict()
    )
    return {f"z{int(z)}": a for z, a in actual.items()}


def _action_counts_per_zone(df_dec: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Returns {state_name: {action: count}} from observed data."""
    result = {}
    for zone, grp in df_dec[df_dec["zone"].notna()].groupby("zone"):
        counts = grp["event_type"].value_counts().to_dict()
        result[f"z{int(zone)}"] = counts
    return result


def export_policy_report(
    mdp: dict,
    results: dict,
    path: str | Path,
    df_dec: pd.DataFrame | None = None,
) -> Path:
    """
    Writes a human-readable policy report covering all solvers in `results`.
    If df_dec is provided, also writes a policy deviation section comparing
    optimal vs actual (most frequent) action per zone.

    `results` is either {"vi": ..., "pi": ..., "max_V_diff": ..., "policy_agreement": ...}
    or {"vi": ...} / {"pi": ...}.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    w = lines.append

    w("=" * 60)
    w("  FOOTBALL MDP — OPTIMAL POLICY REPORT")
    w("=" * 60)
    w(f"  States  : {len(mdp['states'])}")
    w(f"  Actions : {', '.join(mdp['actions'])}")
    w(f"  Discount: {mdp['discount']}")
    w("")

    solver_results = {}
    if "vi" in results and "pi" in results and "max_V_diff" in results:
        solver_results["VI"] = results["vi"]
        solver_results["PI"] = results["pi"]
        w("  Solver comparison:")
        w(f"    Max |V_vi - V_pi|  : {results['max_V_diff']:.6f}")
        w(f"    Policy agreement   : {results['policy_agreement']*100:.1f}%")
        w("")
    elif "vi" in results:
        solver_results["VI"] = results["vi"]
    elif "pi" in results:
        solver_results["PI"] = results["pi"]

    # ------------------------------------------------------------------
    # Per-solver: full value + Q table
    # ------------------------------------------------------------------
    for method, res in solver_results.items():
        w("=" * 60)
        w(f"  {method}  |  Iterations: {res['iterations']}  |  Δ: {res['delta']:.6f}")
        w("=" * 60)
        w("")

        V      = res["V"]
        policy = res["policy"]
        Q      = res["Q"]

        ranked = sorted(
            [(s, V[s]) for s in mdp["states"] if s != "turnover"],
            key=lambda x: x[1], reverse=True,
        )

        w(f"  {'State':<14} {'V*(s)':>10}  {'π*(s)':<10}  Q-values")
        w(f"  {'-'*14} {'-'*10}  {'-'*10}  {'-'*30}")

        for state, val in ranked:
            act = policy.get(state) or "—"
            q_str = "  ".join(
                f"{a}={v:.4f}"
                for a, v in sorted(Q.get(state, {}).items(), key=lambda x: x[1], reverse=True)
            )
            w(f"  {state:<14} {val:>10.4f}  {act:<10}  {q_str}")

        w(f"  {'turnover':<14} {V.get('turnover', 0.0):>10.4f}  {'—':<10}  absorbing")
        w("")

    # ------------------------------------------------------------------
    # Policy deviation section
    # ------------------------------------------------------------------
    if df_dec is not None:
        actual_policy = _compute_actual_policy(df_dec)
        action_counts = _action_counts_per_zone(df_dec)

        for method, res in solver_results.items():
            optimal_policy = res["policy"]
            V              = res["V"]

            deviations = [
                (state, actual_policy[state], optimal_policy[state], V[state])
                for state in actual_policy
                if state in optimal_policy
                and optimal_policy[state] is not None
                and actual_policy[state] != optimal_policy[state]
            ]

            # Sort by V* descending — high-value disagreements are most interesting
            deviations.sort(key=lambda x: x[3], reverse=True)

            w("=" * 60)
            w(f"  POLICY DEVIATIONS — {method}")
            w(f"  Zones where optimal π* ≠ actual most-frequent action")
            w("=" * 60)
            w(f"  {len(deviations)} deviation(s) out of {len(actual_policy)} observed zones")
            w("")
            w(f"  {'State':<14} {'V*(s)':>10}  {'Actual':>10}  {'Optimal':>10}  {'Counts'}")
            w(f"  {'-'*14} {'-'*10}  {'-'*10}  {'-'*10}  {'-'*30}")

            for state, actual, optimal, val in deviations:
                counts = action_counts.get(state, {})
                count_str = "  ".join(f"{a}:{n}" for a, n in
                                      sorted(counts.items(), key=lambda x: x[1], reverse=True))
                w(f"  {state:<14} {val:>10.4f}  {actual:>10}  {optimal:>10}  {count_str}")

            w("")

            if not deviations:
                w("  No deviations — optimal policy matches observed behavior everywhere.")
                w("")

            # Summary by action pair
            w("  Deviation breakdown (actual → optimal):")
            pair_counts: dict[tuple, int] = {}
            for _, actual, optimal, _ in deviations:
                pair_counts[(actual, optimal)] = pair_counts.get((actual, optimal), 0) + 1
            for (actual, optimal), cnt in sorted(pair_counts.items(), key=lambda x: x[1], reverse=True):
                w(f"    {actual:<10} → {optimal:<10}  ({cnt} zone(s))")
            w("")

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[exporter] Policy report → {path}")
    return path


# ------------------------------------------------------------------
# Convenience: export solver result as annotated comments
# ------------------------------------------------------------------

def export_mdp_with_solution(
    mdp: dict,
    solver_result: dict,
    name: str,
    path: str | Path,
) -> Path:
    """
    Same as export_mdp but prepends V* and π* as comments at the top.
    Useful for archiving a solved instance alongside its .mdp definition.
    """
    path = Path(path)
    base_path = path.with_suffix(".mdp")
    export_mdp(mdp, name, base_path)

    V      = solver_result["V"]
    policy = solver_result["policy"]
    method = solver_result["method"].upper()

    comment_lines = [
        f"// Solved with {method}  "
        f"(iterations={solver_result['iterations']}, delta={solver_result['delta']:.6f})",
        "//",
        "// State Values V*(s):",
    ]

    for state in sorted(V, key=lambda s: V[s], reverse=True):
        act = policy.get(state) or "—"
        comment_lines.append(f"//   {state:<12}  V* = {V[state]:8.4f}   π* = {act}")

    comment_lines.append("//")
    comment_lines.append("")

    original = base_path.read_text(encoding="utf-8")
    base_path.write_text("\n".join(comment_lines) + original, encoding="utf-8")

    print(f"[exporter] Annotated with solver results → {base_path}")
    return base_path