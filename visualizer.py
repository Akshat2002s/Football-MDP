"""
visualizer.py
-------------
Pitch-aware visualizations for the football MDP.

All plots use raw pitch coordinates (0–120 × 0–80).
Zone layout matches preprocessor.py: row-major, bottom-to-top.

Functions
---------
plot_event_density   — heatmap of event counts per zone
plot_value_map       — V*(s) heatmap on the pitch
plot_policy_map      — optimal action per zone as text overlay
plot_q_action        — Q-value heatmap for a single action
plot_all             — convenience: renders all four in a 2×2 grid
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import pandas as pd
from typing import Any

PITCH_X = 120.0
PITCH_Y = 80.0

ACTION_COLORS = {
    "Pass":    "#4C72B0",
    "Carry":   "#DD8452",
    "Shot":    "#55A868",
    "Dribble": "#C44E52",
    None:      "#AAAAAA",
}


# ------------------------------------------------------------------
# Internals
# ------------------------------------------------------------------

def _zone_to_xy(zone_id: int, nx: int, ny: int) -> tuple[float, float]:
    """Return (center_x, center_y) for a zone id."""
    zx = zone_id % nx
    zy = zone_id // nx
    cx = (zx + 0.5) * (PITCH_X / nx)
    cy = (zy + 0.5) * (PITCH_Y / ny)
    return cx, cy


def _make_grid(values: dict[int, float], nx: int, ny: int) -> np.ndarray:
    """Convert {zone_id: value} → 2D array (shape ny × nx)."""
    grid = np.full((ny, nx), np.nan)
    for zone_id, val in values.items():
        if 0 <= zone_id < nx * ny:
            zy = zone_id // nx
            zx = zone_id % nx
            grid[zy, zx] = val
    return grid


def _draw_pitch_grid(ax, nx, ny):
    zone_w = PITCH_X / nx
    zone_h = PITCH_Y / ny
    for i in range(nx + 1):
        ax.axvline(i * zone_w, color="white", lw=0.5, alpha=0.4)
    for j in range(ny + 1):
        ax.axhline(j * zone_h, color="white", lw=0.5, alpha=0.4)
    ax.set_xlim(0, PITCH_X)
    ax.set_ylim(0, PITCH_Y)
    ax.set_xlabel("x (attacking →)")
    ax.set_ylabel("y")


# ------------------------------------------------------------------
# Individual plots
# ------------------------------------------------------------------

def plot_event_density(
    df: pd.DataFrame,
    nx: int = 8,
    ny: int = 6,
    ax=None,
    title: str = "Event Density by Zone",
) -> plt.Axes:
    counts = df["zone"].value_counts().to_dict()
    grid   = _make_grid(counts, nx, ny)

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6))

    im = ax.imshow(
        grid, origin="lower", extent=[0, PITCH_X, 0, PITCH_Y],
        cmap="YlOrRd", aspect="equal",
        norm=Normalize(vmin=0, vmax=np.nanmax(grid)),
    )
    plt.colorbar(im, ax=ax, label="Event Count", shrink=0.8)
    _draw_pitch_grid(ax, nx, ny)

    zone_w = PITCH_X / nx
    zone_h = PITCH_Y / ny
    for zone_id, cnt in counts.items():
        cx, cy = _zone_to_xy(zone_id, nx, ny)
        ax.text(cx, cy, str(cnt), ha="center", va="center",
                fontsize=7, color="black", fontweight="bold")

    ax.set_title(title)
    return ax


def plot_value_map(
    result: dict[str, Any],
    nx: int = 8,
    ny: int = 6,
    ax=None,
    title: str = "V*(s) — Expected xG from Zone",
) -> plt.Axes:
    V = result["V"]
    zone_vals = {
        int(s[1:]): v
        for s, v in V.items()
        if s.startswith("z") and s != "turnover"
    }
    grid = _make_grid(zone_vals, nx, ny)

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6))

    vmax = max(abs(v) for v in zone_vals.values()) if zone_vals else 0.1
    im = ax.imshow(
        grid, origin="lower", extent=[0, PITCH_X, 0, PITCH_Y],
        cmap="RdYlGn", aspect="equal",
        norm=Normalize(vmin=0, vmax=vmax),
    )
    plt.colorbar(im, ax=ax, label="V*(s)", shrink=0.8)
    _draw_pitch_grid(ax, nx, ny)

    for zone_id, val in zone_vals.items():
        cx, cy = _zone_to_xy(zone_id, nx, ny)
        ax.text(cx, cy, f"{val:.3f}", ha="center", va="center",
                fontsize=6.5, color="black")

    ax.set_title(title)
    return ax


def plot_policy_map(
    result: dict[str, Any],
    nx: int = 8,
    ny: int = 6,
    ax=None,
    title: str = "π*(s) — Optimal Action per Zone",
) -> plt.Axes:
    policy = result["policy"]

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6))

    ax.set_facecolor("#2a5f2a")
    ax.set_xlim(0, PITCH_X)
    ax.set_ylim(0, PITCH_Y)
    _draw_pitch_grid(ax, nx, ny)

    zone_w = PITCH_X / nx
    zone_h = PITCH_Y / ny

    for s, action in policy.items():
        if not s.startswith("z") or s == "turnover":
            continue
        zone_id = int(s[1:])
        zx = zone_id % nx
        zy = zone_id // nx
        color = ACTION_COLORS.get(action, "#AAAAAA")
        rect = mpatches.Rectangle(
            (zx * zone_w, zy * zone_h), zone_w, zone_h,
            linewidth=0, facecolor=color, alpha=0.7,
        )
        ax.add_patch(rect)
        cx, cy = _zone_to_xy(zone_id, nx, ny)
        ax.text(cx, cy, action or "—", ha="center", va="center",
                fontsize=7, color="white", fontweight="bold")

    # Legend
    patches = [
        mpatches.Patch(color=c, label=a)
        for a, c in ACTION_COLORS.items()
        if a is not None
    ]
    ax.legend(handles=patches, loc="lower right", fontsize=8)
    ax.set_title(title)
    return ax


def plot_q_action(
    result: dict[str, Any],
    action: str,
    nx: int = 8,
    ny: int = 6,
    ax=None,
) -> plt.Axes:
    Q = result["Q"]
    zone_vals = {
        int(s[1:]): q_map[action]
        for s, q_map in Q.items()
        if s.startswith("z") and action in q_map
    }
    grid = _make_grid(zone_vals, nx, ny)

    if ax is None:
        _, ax = plt.subplots(figsize=(10, 6))

    vmax = max(abs(v) for v in zone_vals.values()) if zone_vals else 0.1
    im = ax.imshow(
        grid, origin="lower", extent=[0, PITCH_X, 0, PITCH_Y],
        cmap="Blues", aspect="equal",
        norm=Normalize(vmin=0, vmax=vmax),
    )
    plt.colorbar(im, ax=ax, label=f"Q(s, {action})", shrink=0.8)
    _draw_pitch_grid(ax, nx, ny)

    for zone_id, val in zone_vals.items():
        cx, cy = _zone_to_xy(zone_id, nx, ny)
        ax.text(cx, cy, f"{val:.3f}", ha="center", va="center",
                fontsize=6.5, color="black")

    ax.set_title(f"Q(s, {action})")
    return ax


def plot_mdp_graph(
    mdp: dict,
    result: dict,
    max_states: int = 30,
    ax=None,
    title: str = "MDP Graph — Transitions & Optimal Policy",
) -> plt.Figure:
    """
    Draws a directed graph of the MDP similar to Bellman's Graphviz output:
      - Nodes: state name + V*(s) + π*(s)
      - Edges: colored by action, labeled with probability
      - Only edges with prob ≥ 0.05 are shown (avoids hairball)
      - Limits to top max_states zones by V* to keep it readable
    Requires: pip install networkx
    """
    try:
        import networkx as nx
    except ImportError:
        raise ImportError("pip install networkx  — required for plot_mdp_graph")

    V      = result["V"]
    policy = result["policy"]

    # Pick top N states by value (always include turnover)
    ranked = sorted(
        [(s, V[s]) for s in mdp["states"] if s != "turnover"],
        key=lambda x: x[1], reverse=True,
    )[:max_states]
    shown = {s for s, _ in ranked} | {"turnover"}

    G = nx.DiGraph()

    for state in shown:
        v   = V.get(state, 0.0)
        act = policy.get(state) or "—"
        if state == "turnover":
            label = "turnover\nV=0.0\nπ=—"
        else:
            label = f"{state}\nV={v:.3f}\nπ={act}"
        G.add_node(state, label=label)

    edge_actions = {}  # (src, dst) → action for coloring
    transitions  = mdp["transitions"]

    for state in shown:
        for action, outcomes in transitions.get(state, {}).items():
            for dst, prob in outcomes:
                if dst not in shown or prob < 0.05:
                    continue
                key = (state, dst, action)
                G.add_edge(state, dst, prob=prob, action=action)
                edge_actions[(state, dst)] = action

    fig, ax_inner = plt.subplots(figsize=(18, 12))
    if ax is None:
        ax = ax_inner

    try:
        pos = nx.nx_agraph.graphviz_layout(G, prog="dot")
    except Exception:
        pos = nx.spring_layout(G, seed=42, k=2.5)

    # Draw nodes
    node_colors = [
        "#FFDDDD" if n == "turnover" else "#DDEEFF"
        for n in G.nodes()
    ]
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=node_colors,
                           node_size=2000, node_shape="o")

    labels = nx.get_node_attributes(G, "label")
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=6.5)

    # Draw edges grouped by action color
    action_groups = {}
    for (src, dst, action) in G.edges(data="action"):
        action_groups.setdefault(action, []).append((src, dst))

    for action, edges in action_groups.items():
        color = ACTION_COLORS.get(action, "#888888")
        nx.draw_networkx_edges(
            G, pos, edgelist=edges, ax=ax,
            edge_color=color, arrows=True,
            arrowsize=15, width=1.5,
            connectionstyle="arc3,rad=0.15",
        )

    # Edge probability labels
    edge_labels = {
        (s, d): f"{data['action']}: {data['prob']:.2f}"
        for s, d, data in G.edges(data=True)
    }
    nx.draw_networkx_edge_labels(
        G, pos, edge_labels=edge_labels, ax=ax,
        font_size=5.5, label_pos=0.35,
    )

    # Legend
    patches = [
        mpatches.Patch(color=c, label=a)
        for a, c in ACTION_COLORS.items() if a is not None
    ]
    ax.legend(handles=patches, loc="upper left", fontsize=8)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.axis("off")

    return fig


# ------------------------------------------------------------------
# All-in-one (kept for notebook convenience)
# ------------------------------------------------------------------

def plot_all(
    df: pd.DataFrame,
    result: dict[str, Any],
    nx: int = 8,
    ny: int = 6,
    save_dir: str | Path | None = None,
) -> list[plt.Figure]:
    """Render all plots separately. If save_dir given, saves each to disk."""
    plots = {
        "event_density": plot_event_density(df, nx, ny),
        "value_map":     plot_value_map(result, nx, ny),
        "policy_map":    plot_policy_map(result, nx, ny),
        "q_shot":        plot_q_action(result, "Shot", nx, ny),
        "mdp_graph":     plot_mdp_graph(result=result, mdp={}),
    }

    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        for name, ax_or_fig in plots.items():
            fig = ax_or_fig if isinstance(ax_or_fig, plt.Figure) else ax_or_fig.get_figure()
            fig.savefig(save_dir / f"{name}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

    return list(plots.values())