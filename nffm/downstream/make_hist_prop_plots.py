"""
Plot histograms of per-molecule property distributions for any subset of
{guided, refined, unguided}, overlaid together.

Each stage's files are found via a glob PATTERN (not a fixed folder
convention), since guided/refined use a per-property-subdirectory layout
(root/{property}/*_full.csv, one file per seed) while an unguided run may
use a flat layout instead (root/*_full.csv, all properties as columns in
one file per letter). A pattern containing "{property}" gets that
placeholder substituted per property being plotted; a pattern without it
is used as-is (matching the flat, multi-property-per-file case).

Usage:
    python plot_property_histograms.py --stages guided refined
    python plot_property_histograms.py --stages unguided
    python plot_property_histograms.py --stages guided refined unguided
    python plot_property_histograms.py --stages guided --properties mu alpha
    python plot_property_histograms.py --unguided-pattern "unguided_stats/*_full.csv"
"""

import argparse
import csv
import glob
import os
import seaborn as sns

import matplotlib
matplotlib.use("Agg")  # no display needed, just save files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

UNITS = {
    "mu": "Debye", "alpha": "Bohr^3", "homo": "Hartree", "lumo": "Hartree",
    "gap": "Hartree", "cv": "cal/(mol*K)",
}

DEFAULT_PROPERTIES = ["mu", "alpha", "gap", "homo", "lumo", "cv"]

##OG Colors
# STAGE_DEFAULTS = {
#     # "guided":   {"pattern": "best_guided_stats/guided_{property}*_full.csv",   "color": "#7DCCEB"},
#     # "refined":  {"pattern": "best_guided_stats/refined_{property}*_full.csv",  "color": "#D629BF"},
#     "guided":   {"pattern": "xl_stats/{property}/guided_samples/*_full.csv",   "color": "#BDD7F1"},
#     "refined":  {"pattern": "xl_stats/{property}/refined_samples/*_full.csv",  "color": "#F6BCCF"},
#     "unguided": {"pattern": "unguided_stats/nffm_*_full.csv",            "color": "#CDBCF6"},
# }

# STAGE_STAT_DEFAULTS = {
#     "guided":   {"pattern": "xl_stats/{property}/guided_samples/*_stats.csv",   "color": "#BDD7F1"},
#     "refined":  {"pattern": "xl_stats/{property}/refined_samples/*_stats.csv",  "color": "#F6BCCF"},
#     "unguided": {"pattern": "unguided_stats/nffm_*_stats.csv",            "color": "#CDBCF6"},
# }

## New colors
STAGE_DEFAULTS = {
    # "guided":   {"pattern": "best_guided_stats/guided_{property}*_full.csv",   "color": "#7DCCEB"},
    # "refined":  {"pattern": "best_guided_stats/refined_{property}*_full.csv",  "color": "#D629BF"},
    "guided":   {"pattern": "guided_stats/*_full.csv",   "color": "#9AC7F4"},
    "refined":  {"pattern": "refined_stats/*_full.csv",  "color": "#EB99B5"},
    "unguided": {"pattern": "unguided_stats/nffm_*_full.csv",            "color": "#AE95F2"},
}

STAGE_STAT_DEFAULTS = {
    "guided":   {"pattern": "guided_stats/*_stats.csv",   "color": "#9AC7F4"},
    "refined":  {"pattern": "refined_stats/*_stats.csv",  "color": "#EB99B5"},
    "unguided": {"pattern": "unguided_stats/nffm_*_stats.csv",            "color": "#AE95F2"},
}



def discover_properties(guided_pattern: str) -> list:
    """
    Try to auto-discover properties from a per-property-subdirectory
    pattern's root, e.g. "guided_stats/{property}/*_full.csv" ->
    look for subdirectories under "guided_stats/". Returns None if the
    pattern has no "{property}" placeholder (flat layout) or the root
    doesn't exist -- caller should fall back to DEFAULT_PROPERTIES.
    """
    if "{property}" not in guided_pattern:
        return None
    root = guided_pattern.split("{property}")[0].rstrip("/")
    if not os.path.isdir(root):
        return None
    return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))


def load_property_values(pattern: str, property_name: str, include_invalid_frag: bool = False) -> np.ndarray:
    """
    Pool one property's raw values across every file matching pattern
    (with "{property}" substituted if present), optionally filtering out
    molecules that weren't a single fragment. Works for both the
    per-property-subdirectory layout and a flat, multi-property-per-file
    layout -- the column lookup by property_name is the same either way.
    """
    resolved_pattern = pattern.format(property=property_name) if "{property}" in pattern else pattern
    paths = sorted(glob.glob(resolved_pattern))

    values = []
    for path in paths:
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not include_invalid_frag and row.get("valid_frag") == "0":
                    continue
                v = row.get(property_name, "")
                if v != "":
                    values.append(float(v))

    return np.array(values)

def compute_property_stats(prop_values: np.array, property_name: str, stats_dict: dict):
    mean = np.mean(prop_values)
    std = np.std(prop_values)

def plot_histogram(values_by_stage: dict, property_name: str, output_path: str, bins: int = 80, density: bool = False) -> None:
    """
    values_by_stage: dict[stage_name -> np.ndarray], any number of stages
    (1, 2, or 3) -- all overlaid on the same shared bin edges.
    """
    non_empty = [v for v in values_by_stage.values() if len(v) > 0]
    if not non_empty:
        print(f"Warning: no values found for '{property_name}' in any selected stage -- skipping plot.")
        return

    bin_edges = np.histogram_bin_edges(np.concatenate(non_empty), bins=bins)

    #OG dimensions (7, 5)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    stage_names = ["unguided", "guided", "refined"]
    for stage_name in stage_names:
        values = values_by_stage[stage_name]
        if len(values) == 0:
            continue
        color = STAGE_DEFAULTS.get(stage_name, {}).get("color")
        ax.hist(values, bins=bin_edges, alpha=0.55, label=f"{stage_name} (n={len(values)})", color=color, density=density)
        if density:
            sns.kdeplot(values, ax=ax, color=color, linewidth=2)
        else:
            ax.hist(values, bins=bin_edges, histtype="step", linewidth=3, color=color)

    unit = UNITS.get(property_name, "")
    ax.set_xlabel(f"{property_name}" + (f" ({unit})" if unit else ""), fontsize=16)
    ax.tick_params(axis='both', which='major', labelsize=14)
    if density:
        ax.set_ylabel("Density", fontsize=16)
    else:
        ax.set_ylabel("Count")
    ax.set_title(f"{property_name}: " + " vs ".join(values_by_stage.keys()))
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_violin_plots(values_by_stage: dict, property_name: str, output_path: str) -> None:
    """
    values_by_stage: dict[stage_name -> np.ndarray], any number of stages
    (1, 2, or 3) -- each rendered as its own violin along a shared property
    axis, side by side, so distribution shape/spread can be compared
    directly. Mean and median are both marked on each violin, so a
    mean/median gap (a real skew signal) is visible at a glance.
    """
    stage_names = [s for s, v in values_by_stage.items() if len(v) > 0]
    data = [values_by_stage[s] for s in stage_names]

    if not data:
        print(f"Warning: no values found for '{property_name}' in any selected stage -- skipping plot.")
        return

    fig, ax = plt.subplots(figsize=(max(4, 2 * len(data) + 2), 5))
    parts = ax.violinplot(data, showmeans=True, showmedians=True)

    for i, body in enumerate(parts["bodies"]):
        color = STAGE_DEFAULTS.get(stage_names[i], {}).get("color")
        if color:
            body.set_facecolor(color)
            body.set_alpha(0.6)

    ax.set_xticks(range(1, len(stage_names) + 1))
    ax.set_xticklabels([f"{s}\n(n={len(values_by_stage[s])})" for s in stage_names])

    unit = UNITS.get(property_name, "")
    ax.set_ylabel(f"{property_name}" + (f" ({unit})" if unit else ""))
    ax.set_title(f"{property_name}: " + " vs ".join(stage_names))
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

def plot_ecdf(values_by_stage: dict, property_name: str, output_path: str) -> None:
    """
    values_by_stage: dict[stage_name -> np.ndarray], any number of stages
    (1, 2, or 3) -- each rendered as an empirical CDF step function on a
    shared axis. Small, real shifts that are hard to see in an overlapping
    histogram/violin often show up clearly here as one curve sitting
    consistently to the side of another across the whole range.
    """
    non_empty = [v for v in values_by_stage.values() if len(v) > 0]
    if not non_empty:
        print(f"Warning: no values found for '{property_name}' in any selected stage -- skipping plot.")
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    stage_names = ["unguided", "guided", "refined"]
    for stage_name in stage_names:
        values = values_by_stage[stage_name]
        if len(values) == 0:
            continue
        color = STAGE_DEFAULTS.get(stage_name, {}).get("color")

        sorted_vals = np.sort(values)
        ecdf_y = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals)
        ax.step(sorted_vals, ecdf_y, where="post", label=f"{stage_name} (n={len(values)})", color=color, linewidth=1.5)

    unit = UNITS.get(property_name, "")
    ax.set_xlabel(f"{property_name}" + (f" ({unit})" if unit else ""))
    ax.set_ylabel("cumulative probability")
    ax.set_title(f"{property_name}: " + " vs ".join(values_by_stage.keys()))
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_forest(values_by_stage: dict, property_name: str, output_path: str, ci_multiplier: float = 1.96) -> None:
    """
    Point-and-error-bar plot of mean +/- ci_multiplier*SEM per stage,
    stacked vertically. Makes a small-but-real shift the primary visual
    object, rather than something to infer from overlapping distributions.
    ci_multiplier=1.96 gives an approximate 95% CI.
    """
    stage_names = ["unguided", "guided", "refined"]
    entries = []
    for stage_name in stage_names:
        values = values_by_stage[stage_name]
        if len(values) == 0:
            continue
        mean = values.mean()
        sem = values.std() / np.sqrt(len(values))
        entries.append((stage_name, mean, sem, len(values)))

    if not entries:
        print(f"Warning: no values found for '{property_name}' in any selected stage -- skipping plot.")
        return

    fig, ax = plt.subplots(figsize=(6, max(3, 0.6 * len(entries) + 1)))
    y_positions = list(range(len(entries)))[::-1]
    for y, (stage_name, mean, sem, n) in zip(y_positions, entries):
        color = STAGE_DEFAULTS.get(stage_name, {}).get("color")
        ax.errorbar(mean, y, xerr=ci_multiplier * sem, fmt="o", color=color, capsize=4)
        ax.text(mean, y + 0.15, f"n={n}", fontsize=7, ha="center", color=color)

    ax.set_yticks(y_positions)
    ax.set_yticklabels([stage_name for stage_name, _, _, _ in entries])
    unit = UNITS.get(property_name, "")
    ax.set_xlabel(f"mean {property_name}" + (f" ({unit})" if unit else "") + "  (error bars: ~95% CI)")
    ax.set_title(f"{property_name}: " + " vs ".join(values_by_stage.keys()))
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

def plot_valid_counts(values_by_stage: dict, property_name: str, output_path: str) -> None:
    """
    values_by_stage: dict[stage_name -> np.ndarray], any number of stages
    (1, 2, or 3) -- one bar per stage showing the raw count of valid
    molecules (i.e. len() of that stage's array, since values_by_stage is
    already filtered to valid_frag == 1 the same way as everywhere else).
    """
    stage_names = [s for s, v in values_by_stage.items() if len(v) > 0]

    if not stage_names:
        print(f"Warning: no values found for '{property_name}' in any selected stage -- skipping plot.")
        return

    counts = [len(values_by_stage[s]) / 30000 * 100 for s in stage_names]
    colors = [STAGE_DEFAULTS.get(s, {}).get("color") for s in stage_names]

    # fig, ax = plt.subplots(figsize=(max(4, 1.5 * len(stage_names) + 2), 5))
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.scatter(stage_names, counts, color=colors, alpha=0.8, s=200)
    ax.set_ylim(87, 97)

    ax.set_ylabel("count of valid molecules")
    # ax.set_title(f"{property_name}: valid molecule counts, " + " vs ".join(stage_names))
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

# def build_and_report_stats_table(all_values: dict, properties: list, stages: list, output_csv: str) -> pd.DataFrame:
#     """
#     all_values[property][stage] -> np.ndarray (already filtered to
#     valid_frag == 1 when loaded).

#     Returns and writes a table: rows = stages, columns = properties,
#     each cell "mean ± std".
#     """
#     table = pd.DataFrame(index=stages, columns=properties)

#     for prop in properties:
#         for stage in stages:
#             values = all_values[prop][stage]
#             mean, std = values.mean(), values.std()
#             table.loc[stage, prop] = f"{mean:.4f} ± {std:.4f}"

#     print(table.to_string())
#     table.to_csv(output_csv)
#     return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot property histograms for any subset of guided/refined/unguided.")
    parser.add_argument(
        "--stages", nargs="+", default=["unguided","guided", "refined"],
        choices=["guided", "refined", "unguided"],
        help="Which stage(s) to plot, in any combination (default: all three)",
    )
    parser.add_argument("--guided-pattern", default=STAGE_DEFAULTS["guided"]["pattern"])
    parser.add_argument("--refined-pattern", default=STAGE_DEFAULTS["refined"]["pattern"])
    parser.add_argument("--unguided-pattern", default=STAGE_DEFAULTS["unguided"]["pattern"])
    parser.add_argument(
        "--properties", nargs="+", default=None,
        help="Which properties to plot (default: auto-discover from the first "
             "per-property-subdirectory stage selected, else fall back to the standard 6)",
    )
    parser.add_argument("--output-dir", default="histograms", help="Directory to save plot PNGs into")
    parser.add_argument("--bins", type=int, default=50, help="Number of histogram bins (ignored for violin plots)")
    parser.add_argument(
        "--plot-type", nargs="+", default=["histogram"], choices=["histogram", "violin", "ecdf", "forest"],
        help="Which plot type(s) to generate (default: histogram only)",
    )
    parser.add_argument(
        "--include-invalid-frag", action="store_true",
        help="Include molecules with valid_frag == 0 (excluded by default)",
    )
    parser.add_argument(
            "--use-density", action="store_true",
            help="Do a density plot for histogram",
        )
    parser.add_argument(
            "--make-table", action="store_true",
            help="Make a table and save it",
        )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    patterns = {
        "guided": args.guided_pattern,
        "refined": args.refined_pattern,
        "unguided": args.unguided_pattern,
    }
    active_patterns = {stage: patterns[stage] for stage in args.stages}

    properties = args.properties
    if properties is None:
        for stage in args.stages:
            properties = discover_properties(active_patterns[stage])
            if properties is not None:
                print(f"Auto-discovered properties from '{stage}': {properties}")
                break
        if properties is None:
            properties = DEFAULT_PROPERTIES
            print(f"No per-property-subdirectory stage found to auto-discover from; using default list: {properties}")

    print(f"Stages: {args.stages}")
    print(f"Plot type(s): {args.plot_type}")
    print(f"Properties: {properties}\n")


    if args.make_table:
        stats_dict = {}
        for stage in args.stages:
            stats_dict[stage] = {}

    for prop in properties:
        # Loaded once per property, reused for whichever plot type(s) were requested.
        values_by_stage = {
            stage: load_property_values(active_patterns[stage], prop, args.include_invalid_frag)
            for stage in args.stages
        }
        counts = ", ".join(f"{s} n={len(v)}" for s, v in values_by_stage.items())
        stage_suffix = "_".join(args.stages)

        if args.make_table:
            for stage in args.stages:
                mean = np.mean(values_by_stage[stage])
                sem = (np.std(values_by_stage[stage])) / np.sqrt(len(values_by_stage[stage]))
                stats_dict[stage][prop] = [mean, sem, len(values_by_stage[stage])]

        if "histogram" in args.plot_type:
            if args.use_density:
                output_path = os.path.join(args.output_dir, f"{prop}_{stage_suffix}_density_hist.png")
            else:
                output_path = os.path.join(args.output_dir, f"{prop}_{stage_suffix}_hist.png")
            plot_histogram(values_by_stage, prop, output_path, args.bins, args.use_density)
            print(f"  {prop} [histogram]: {counts} -> {output_path}")

        if "violin" in args.plot_type:
            output_path = os.path.join(args.output_dir, f"{prop}_{stage_suffix}_violin.png")
            plot_violin_plots(values_by_stage, prop, output_path)
            print(f"  {prop} [violin]:    {counts} -> {output_path}")

        if "ecdf" in args.plot_type:
                    output_path = os.path.join(args.output_dir, f"{prop}_{stage_suffix}_ecdf.png")
                    plot_ecdf(values_by_stage, prop, output_path)
                    print(f"  {prop} [ecdf]:    {counts} -> {output_path}")

        if "forest" in args.plot_type:
                    output_path = os.path.join(args.output_dir, f"{prop}_{stage_suffix}_forest.png")
                    plot_forest(values_by_stage, prop, output_path)
                    print(f"  {prop} [forest]:    {counts} -> {output_path}")

        output_path = os.path.join(args.output_dir, f"{prop}_{stage_suffix}_val_line.png")
        plot_valid_counts(values_by_stage, prop, output_path)
        print(f"  {prop} [val line]:    {counts} -> {output_path}")

    if args.make_table:
        stats_pd = pd.DataFrame.from_dict(stats_dict)
        print(stats_pd.to_string())
        stats_pd.to_csv("unguided_guided_refined_stats_table.csv")
