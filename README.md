# football_mdp

Modular pipeline: StatsBomb event data → MDP → solved policy → Bellman `.mdp` export.

## Structure

```
football_mdp/
    src/
        loader.py           # StatsBomb JSON loader
        preprocessor.py     # flatten, normalize, zone discretization
        mdp_builder.py      # P(s'|s,a), R(s,a), MDP dict
        solver.py           # Value Iteration + Policy Iteration
        exporter.py         # Bellman .mdp file emitter
        visualizer.py       # pitch heatmaps, value/policy maps
        main.py             # full pipeline entrypoint
    output/
        *.mdp               # Bellman-compatible exports
        *.png               # analysis plots
    open-data/              # StatsBomb open-data repo (git submodule or clone)
```

## Setup

```bash
# Clone StatsBomb open-data alongside this project
git clone https://github.com/statsbomb/open-data

pip install pandas numpy matplotlib
```

## Run

```bash
cd "Python MDP"

# Default run (compare both solvers, Man Utd vs Arsenal 2003-04)
python main.py

# Specific solver
python main.py --solver vi
python main.py --solver pi

# Custom match
python main.py --match_id 3749246 --home_team "Manchester United" --away_team "Arsenal"

# Custom grid resolution
python main.py --nx 16 --ny 12

# Full custom example
python main.py --solver compare --match_id 3749246 --discount 0.99 --nx 8 --ny 6 \
               --home_team "Manchester United" --away_team "Arsenal" \
               --season_label 2003-04 --match_number 1
```

## CLI Parameter Reference

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--open_data_root` | str | `../open-data` | Path to StatsBomb open-data repo root |
| `--competition_id` | int | `2` | StatsBomb competition ID |
| `--season_id` | int | `44` | StatsBomb season ID |
| `--match_id` | int | `3749246` | StatsBomb match ID |
| `--home_team` | str | `Manchester United` | Home team name (used in output folder) |
| `--away_team` | str | `Arsenal` | Away team name (used in output folder) |
| `--season_label` | str | `2003-04` | Human-readable season (used in output folder) |
| `--match_number` | int | `1` | Match number within season (used in output folder) |
| `--nx` | int | `8` | Pitch zones — horizontal |
| `--ny` | int | `6` | Pitch zones — vertical |
| `--discount` | float | `0.99` | MDP discount factor γ |
| `--solver` | str | `compare` | Solver: `vi`, `pi`, or `compare` |
| `--output_dir` | str | `output` | Root output directory |

Any flag you omit falls back to its default. Only specify what you're changing.

## Or from a notebook

```python
import sys; sys.path.insert(0, "src")
from main import run, DEFAULTS

cfg = {**DEFAULTS, "solver": "compare", "match_id": 3749246}
artifacts = run(cfg)

df, mdp, results = artifacts["df"], artifacts["mdp"], artifacts["results"]
```

## Module API

### loader.py
```python
loader = StatsBombLoader("open-data")
events = loader.events(match_id=3749246)
match  = loader.find_match(competition_id=2, season_id=44, home_team="Arsenal")
```

### preprocessor.py
```python
df, df_dec = preprocess(events, nx=8, ny=6)
# df     — all events with norm coords + zone
# df_dec — decision events with next_state + reward
```

### mdp_builder.py
```python
tp, rt, mdp = build_all(df_dec, discount=0.99, nx=8, ny=6)
warnings = validate_mdp(mdp)
```

### solver.py
```python
vi_result  = value_iteration(mdp, epsilon=1e-4)
pi_result  = policy_iteration(mdp)
comparison = compare_solvers(mdp)
print_result(vi_result, mdp)
```

### exporter.py
```python
# Plain .mdp
export_mdp(mdp, name="ManUtdVsArsenal", path="output/football.mdp")

# Annotated with V* and π* as comments
export_mdp_with_solution(mdp, vi_result, name="ManUtdVsArsenal", path="output/football.mdp")
```

### visualizer.py
```python
plot_all(df, vi_result, nx=8, ny=6, save_path="output/analysis.png")

# Individual plots
plot_value_map(vi_result)
plot_policy_map(vi_result)
plot_q_action(vi_result, action="Shot")
plot_event_density(df)
```

## Bellman integration

The exported `.mdp` file is directly loadable in the Bellman DSL:

```
import MDP::Main;
main(|project://MDP_DSL/examples/mdp/ManUtdVsArsenal.mdp|, solver="compare", viz="policy");
```

Copy `output/ManUtdVsArsenal.mdp` → `MDP_DSL/examples/mdp/` and run.

## MDP design

| Parameter     | Value                      |
|---------------|----------------------------|
| State space   | 48 zones (8×6) + turnover  |
| Action space  | Pass, Carry, Shot, Dribble |
| Transitions   | Empirical from StatsBomb   |
| Reward        | xG (shots only)            |
| Discount γ    | 0.99                       |
| Turnover      | Absorbing self-loop, R=0   |
| Sparse (s,a)  | Omitted (not imputed)      |