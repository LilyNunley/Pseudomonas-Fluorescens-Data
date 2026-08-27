from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


INPUT_FILE = Path("experiment_data.csv")
OUTPUT_FILE = Path("experiment_summary.csv")
TRIAL_TABLE_PREFIX = "trial_"
GRAPH_FILE = Path("experiment_time_course.png")


def load_experiment(input_file: Path) -> pd.DataFrame:
    data = pd.read_csv(input_file)

    required_columns = {"group", "trial", "hour", "measurement"}
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing required column(s): {missing}")

    data["measurement"] = pd.to_numeric(data["measurement"], errors="coerce")
    return data.dropna(subset=["group", "trial", "hour", "measurement"])


def analyze_experiment(input_file: Path) -> pd.DataFrame:
    data = load_experiment(input_file)

    summary = (
        data.groupby(["group", "hour"], as_index=False)
        .agg(
            trials=("trial", "nunique"),
            mean=("measurement", "mean"),
            standard_deviation=("measurement", "std"),
            minimum=("measurement", "min"),
            maximum=("measurement", "max"),
        )
        .sort_values(["group", "hour"])
    )

    if "expected" in data.columns:
        expected = pd.to_numeric(data["expected"], errors="coerce")
        data["expected"] = expected
        expected_by_hour = data.groupby(
            ["group", "hour"], as_index=False
        )["expected"].mean()
        summary = summary.merge(expected_by_hour, on=["group", "hour"], how="left")
        summary["percentage_error"] = (
            (summary["mean"] - summary["expected"]).abs()
            / summary["expected"].abs()
            * 100
        ).where(summary["expected"] != 0)

    return summary


def write_trial_tables(data: pd.DataFrame) -> None:
    for trial, trial_data in data.groupby("trial", sort=True):
        table = trial_data.pivot(index="group", columns="hour", values="measurement")
        table = table.sort_index(axis=0).sort_index(axis=1)
        table.columns = [f"hour_{hour}" for hour in table.columns]
        table.to_csv(f"{TRIAL_TABLE_PREFIX}{trial}.csv")


def write_time_course_graph(summary: pd.DataFrame) -> None:
    figure, axis = plt.subplots(figsize=(10, 6))

    for group, group_data in summary.groupby("group", sort=True):
        standard_deviation = group_data["standard_deviation"].fillna(0)
        axis.errorbar(
            group_data["hour"],
            group_data["mean"],
            yerr=standard_deviation,
            marker="o",
            capsize=4,
            linewidth=2,
            label=group,
        )

    axis.set_title("Experiment measurements over time")
    axis.set_xlabel("Hour")
    axis.set_ylabel("Measurement")
    axis.set_xticks(sorted(summary["hour"].unique()))
    axis.grid(True, alpha=0.3)
    axis.legend(title="Treatment", bbox_to_anchor=(1.02, 1), loc="upper left")
    figure.tight_layout()
    figure.savefig(GRAPH_FILE, dpi=200)
    plt.close(figure)


if __name__ == "__main__":
    data = load_experiment(INPUT_FILE)
    write_trial_tables(data)
    result = analyze_experiment(INPUT_FILE)
    result.to_csv(OUTPUT_FILE, index=False)
    write_time_course_graph(result)
    print(result.to_string(index=False))
    print(f"\nSaved comparison table to {OUTPUT_FILE}")
    print(f"Saved individual trial tables as {TRIAL_TABLE_PREFIX}<trial>.csv")
    print(f"Saved graph to {GRAPH_FILE}")