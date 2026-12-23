import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--limit-tasks",
    type=int,
    default=None,
)

args = parser.parse_args()


INPUT_DIR = (
    ROOT
    / "results"
    / "evaluation"
    / (
        f"preview_{args.limit_tasks}"
        if args.limit_tasks is not None
        else "full"
    )
)

OUTPUT_DIR = INPUT_DIR / "figures"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


MODELS = [
    "t0",
    "chronos2",
    "tirex2",
]

LABELS = {
    "t0": "t0-gamma",
    "chronos2": "Chronos-2",
    "tirex2": "TiRex-2",
}

COLORS = {
    "t0": "#4477AA",
    "chronos2": "#228833",
    "tirex2": "#EE7733",
}

METRICS = {
    "skill_wql_pct": "wQL Skill (%)",
    "skill_wape_pct": "WAPE Skill (%)",
}

PREVIEW = (
    f" — preliminary ({args.limit_tasks} tasks)"
    if args.limit_tasks is not None
    else ""
)

plt.rcParams.update({
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.2,
    "axes.axisbelow": True,
})


def save_figure(fig, name):

    fig.savefig(
        OUTPUT_DIR / f"{name}.png",
        dpi=300,
        bbox_inches="tight",
    )

    fig.savefig(
        OUTPUT_DIR / f"{name}.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved {name}.png and .pdf")


# 1. Overall comparison

overall = pd.read_csv(
    INPUT_DIR / "overall_metrics.csv"
)

overall = (
    overall.set_index("model")
    .loc[MODELS]
    .reset_index()
)

fig, ax = plt.subplots(
    figsize=(9, 5),
    layout="constrained",
)

x = np.arange(len(MODELS))

width = 0.35

bars_wql = ax.bar(
    x - width / 2,
    overall["skill_wql_pct"],
    width,
    label="wQL Skill",
    color="#4477AA",
)

bars_wape = ax.bar(
    x + width / 2,
    overall["skill_wape_pct"],
    width,
    label="WAPE Skill",
    color="#EE7733",
)

ax.bar_label(
    bars_wql,
    fmt="%.1f%%",
    padding=3,
)

ax.bar_label(
    bars_wape,
    fmt="%.1f%%",
    padding=3,
)

ax.set_xticks(
    x,
    [LABELS[m] for m in MODELS],
)

ax.axhline(
    0,
    color="black",
    linewidth=0.8,
)

ax.set_ylabel("Skill score (%)")

ax.set_title(
    "Net1 - Overall performance" + PREVIEW
)

ax.legend()

ax.margins(y=0.15)

save_figure(
    fig,
    "overall_skill",
)


# 2. Replay vs Novel

scenario = pd.read_csv(
    INPUT_DIR / "scenario_metrics.csv"
)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 5),
    layout="constrained",
)

for ax, (metric, ylabel) in zip(
    axes,
    METRICS.items(),
):

    replay = (
        scenario[
            scenario["scenario"] == "replay"
        ]
        .set_index("model")
        .loc[MODELS, metric]
    )

    novel = (
        scenario[
            scenario["scenario"] == "novel"
        ]
        .set_index("model")
        .loc[MODELS, metric]
    )

    bars_replay = ax.bar(
        x - width / 2,
        replay,
        width,
        label="Replay",
        color="#4477AA",
    )

    bars_novel = ax.bar(
        x + width / 2,
        novel,
        width,
        label="Novel",
        color="#EE7733",
    )

    ax.bar_label(
        bars_replay,
        fmt="%.1f%%",
        padding=3,
    )

    ax.bar_label(
        bars_novel,
        fmt="%.1f%%",
        padding=3,
    )

    ax.set_xticks(
        x,
        [LABELS[m] for m in MODELS],
    )

    ax.set_ylabel(ylabel)

    ax.axhline(
        0,
        color="black",
        linewidth=0.8,
    )

    ax.legend()

    ax.margins(y=0.15)

fig.suptitle(
    "Net1 - Replay vs Novel" + PREVIEW
)

save_figure(
    fig,
    "replay_vs_novel",
)


# 3. Experimental dimensions

def plot_dimension(
    filename,
    column,
    xlabel,
    figure_name,
    log_scale=False,
):

    frame = pd.read_csv(
        INPUT_DIR / filename
    )

    frame = frame[
        frame["model"].isin(MODELS)
    ].copy()

    if frame[column].nunique() < 2:

        print(
            f"Skipping {figure_name}: "
            f"only one value available"
        )

        return

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 9),
        layout="constrained",
    )

    for i, (metric, ylabel) in enumerate(
        METRICS.items()
    ):

        for j, scenario_name in enumerate(
            ["replay", "novel"]
        ):

            ax = axes[i, j]

            subset = frame[
                frame["scenario"]
                == scenario_name
            ]

            for model in MODELS:

                model_data = subset[
                    subset["model"] == model
                ].sort_values(column)

                if model_data.empty:
                    continue

                ax.plot(
                    model_data[column],
                    model_data[metric],
                    marker="o",
                    linewidth=1.8,
                    color=COLORS[model],
                    label=LABELS[model],
                )

            if log_scale:

                ax.set_xscale(
                    "log",
                    base=2,
                )

            ax.axhline(
                0,
                color="black",
                linewidth=0.8,
            )

            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)

            ax.set_title(
                scenario_name.capitalize()
            )

            ax.legend()

    fig.suptitle(
        f"Net1 - Effect of {xlabel}"
        + PREVIEW
    )

    save_figure(
        fig,
        figure_name,
    )


plot_dimension(
    filename="covariate_metrics.csv",
    column="n_covariates",
    xlabel="Number of covariates",
    figure_name="effect_of_covariates",
)

plot_dimension(
    filename="configuration_metrics.csv",
    column="configuration",
    xlabel="Context configuration",
    figure_name="effect_of_configuration",
)

plot_dimension(
    filename="event_length_metrics.csv",
    column="event_length",
    xlabel="Event length",
    figure_name="effect_of_event_length",
    log_scale=True,
)

plot_dimension(
    filename="history_events_metrics.csv",
    column="n_events",
    xlabel="Number of historical events",
    figure_name="effect_of_history_events",
    log_scale=True,
)

plot_dimension(
    filename="regime_metrics.csv",
    column="regime",
    xlabel="Historical event regime",
    figure_name="effect_of_regime",
)


# 4. Inference times

fig, ax = plt.subplots(
    figsize=(8, 5),
    layout="constrained",
)

bars = ax.bar(
    [LABELS[m] for m in MODELS],
    overall["mean_inference_seconds"],
    color=[
        COLORS[m]
        for m in MODELS
    ],
)

ax.bar_label(
    bars,
    fmt="%.3f s",
    padding=3,
)

ax.set_ylabel(
    "Mean inference time (seconds)"
)

ax.set_title(
    "Net1 - Inference latency" + PREVIEW
)

ax.margins(y=0.15)

save_figure(
    fig,
    "inference_latency",
)


print("\nFigures saved to:", OUTPUT_DIR)

print("Plot generation PASSED.")