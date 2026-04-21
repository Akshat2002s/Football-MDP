"""
main.py
-------
Football MDP pipeline — full run from StatsBomb open-data to solved MDP.

Usage:
    python main.py
    python main.py --solver pi
    python main.py --match_id 3749246 --solver compare --discount 0.99
    python main.py --open_data_root ../open-data --nx 8 --ny 6

Or import and call run() with a custom cfg dict.
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from loader       import StatsBombLoader
from preprocessor import preprocess
from mdp_builder  import build_all, validate_mdp
from solver       import value_iteration, policy_iteration, compare_solvers, print_result
from exporter     import export_mdp, export_mdp_with_solution, export_policy_report
from visualizer   import (
    plot_event_density, plot_value_map,
    plot_policy_map, plot_q_action, plot_mdp_graph,
)

import matplotlib.pyplot as plt

# ------------------------------------------------------------------
# Defaults
# ------------------------------------------------------------------

DEFAULTS = {
    "open_data_root": "../open-data",
    "competition_id": 2,
    "season_id":      44,
    "match_id":       3749246,
    "home_team":      "Manchester United",
    "away_team":      "Arsenal",
    "match_number":   1,           # used in folder name if multiple games
    "season_label":   "2003-04",   # season for folder name
    "nx":             8,
    "ny":             6,
    "discount":       0.99,
    "solver":         "compare",   # "vi" | "pi" | "compare"
    "output_dir":     "output",
}


# ------------------------------------------------------------------
# Output folder naming
# ------------------------------------------------------------------

def make_output_dir(cfg: dict) -> Path:
    """
    Creates and returns:
        output/<HomeTeam>_vs_<AwayTeam>_<season>_match<N>/
    """
    home  = cfg["home_team"].replace(" ", "")
    away  = cfg["away_team"].replace(" ", "")
    label = f"{home}_vs_{away}_{cfg['season_label']}_match{cfg['match_number']}"
    out   = Path(cfg["output_dir"]) / label
    out.mkdir(parents=True, exist_ok=True)
    return out


# ------------------------------------------------------------------
# Pipeline
# ------------------------------------------------------------------

def run(cfg: dict = None) -> dict:
    if cfg is None:
        cfg = DEFAULTS

    out = make_output_dir(cfg)
    print(f"Output folder: {out}\n")

    print("[1/5] Loading StatsBomb data...")
    loader = StatsBombLoader(cfg["open_data_root"])
    events = loader.events(cfg["match_id"])
    print(f"      {len(events)} raw events (match_id={cfg['match_id']})")

    print("[2/5] Preprocessing...")
    df, df_dec = preprocess(events, nx=cfg["nx"], ny=cfg["ny"])
    print(f"      {len(df)} events | {len(df_dec)} decision events")
    print(f"      Zones occupied: {df['zone'].nunique()} / {cfg['nx'] * cfg['ny']}")

    print("[3/5] Building MDP...")
    tp, rt, mdp = build_all(df_dec, discount=cfg["discount"], nx=cfg["nx"], ny=cfg["ny"])
    print(f"      States: {len(mdp['states'])} | Actions: {mdp['actions']}")

    warnings = validate_mdp(mdp)
    if warnings:
        print("      Validation warnings:")
        for w in warnings:
            print(f"        {w}")

    print(f"[4/5] Solving ({cfg['solver']})...")
    match cfg["solver"]:
        case "vi":
            result  = value_iteration(mdp)
            results = {"vi": result}
            print_result(result, mdp)
        case "pi":
            result  = policy_iteration(mdp)
            results = {"pi": result}
            print_result(result, mdp)
        case _:  # compare
            cmp     = compare_solvers(mdp)
            result  = cmp["vi"]
            results = cmp
            print_result(cmp["vi"], mdp)
            print_result(cmp["pi"], mdp)
            print(f"\n  Max |V_vi - V_pi|    : {cmp['max_V_diff']:.6f}")
            print(f"  Policy agreement     : {cmp['policy_agreement']*100:.1f}%")

    print("[5/5] Exporting...")
    mdp_name = f"{cfg['home_team'].replace(' ','')}vs{cfg['away_team'].replace(' ','')}"

    # .mdp file (Bellman-compatible, annotated)
    export_mdp_with_solution(mdp, result, mdp_name, out / f"{mdp_name}.mdp")

    # Policy report text file
    export_policy_report(mdp, results, out / "policy_report.txt", df_dec=df_dec)

    nx, ny = cfg["nx"], cfg["ny"]

    _save(plot_event_density(df, nx, ny),          out / "event_density.png")
    _save(plot_value_map(result, nx, ny),           out / "value_map.png")
    _save(plot_policy_map(result, nx, ny),          out / "policy_map.png")
    _save(plot_q_action(result, "Shot", nx, ny),    out / "q_shot.png")
    _save(plot_q_action(result, "Pass", nx, ny),    out / "q_pass.png")
    _save(plot_mdp_graph(mdp, result),              out / "mdp_graph.png")

    print(f"\nAll outputs written to: {out}")
    return {
        "df": df, "df_dec": df_dec,
        "mdp": mdp, "transition_probs": tp,
        "reward_table": rt, "results": results,
        "output_dir": out,
    }


def _save(ax_or_fig, path: Path):
    """Save an Axes or Figure to disk."""
    fig = ax_or_fig if isinstance(ax_or_fig, plt.Figure) else ax_or_fig.get_figure()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path.name}")


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def _parse_args() -> dict:
    p = argparse.ArgumentParser(description="Football MDP Pipeline")
    p.add_argument("--open_data_root", default=DEFAULTS["open_data_root"])
    p.add_argument("--competition_id", type=int,   default=DEFAULTS["competition_id"])
    p.add_argument("--season_id",      type=int,   default=DEFAULTS["season_id"])
    p.add_argument("--match_id",       type=int,   default=DEFAULTS["match_id"])
    p.add_argument("--home_team",                  default=DEFAULTS["home_team"])
    p.add_argument("--away_team",                  default=DEFAULTS["away_team"])
    p.add_argument("--season_label",               default=DEFAULTS["season_label"])
    p.add_argument("--match_number",   type=int,   default=DEFAULTS["match_number"])
    p.add_argument("--nx",             type=int,   default=DEFAULTS["nx"])
    p.add_argument("--ny",             type=int,   default=DEFAULTS["ny"])
    p.add_argument("--discount",       type=float, default=DEFAULTS["discount"])
    p.add_argument("--solver",         choices=["vi", "pi", "compare"],
                                                   default=DEFAULTS["solver"])
    p.add_argument("--output_dir",                 default=DEFAULTS["output_dir"])
    return vars(p.parse_args())


if __name__ == "__main__":
    run(_parse_args())