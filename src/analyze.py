import argparse
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import pandas as pd


LEVELS = ["prompt_L1", "prompt_L2", "prompt_L3", "prompt_L4"]
LEVEL_TO_INDEX = {level: idx for idx, level in enumerate(LEVELS, start=1)}


def ensure_level_index(df: pd.DataFrame) -> pd.DataFrame:
    if "level_index" not in df.columns:
        df["level_index"] = df["level"].map(LEVEL_TO_INDEX)
    return df


def load_csvs(csv_paths: List[Path], labels: Optional[List[str]] = None) -> pd.DataFrame:
    frames = []
    for i, path in enumerate(csv_paths):
        df = pd.read_csv(path)
        if labels and i < len(labels):
            df["model"] = labels[i]
        elif "model" not in df.columns:
            df["model"] = path.stem.replace("_evaluation", "")
        frames.append(ensure_level_index(df))
    if not frames:
        raise ValueError("No CSVs loaded.")
    return pd.concat(frames, ignore_index=True)


def compute_breakpoints(structured_df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    rows = []
    grouped = structured_df.groupby(["model", "task_type"], as_index=False)
    for (model, task_type), group in grouped:
        g = group.groupby(["level_index", "level"], as_index=False)["accuracy"].mean().sort_values("level_index")
        below = g[g["accuracy"] < threshold]
        breakpoint_level = None
        breakpoint_accuracy = None
        if not below.empty:
            breakpoint_level = below.iloc[0]["level"]
            breakpoint_accuracy = float(below.iloc[0]["accuracy"])

        rows.append(
            {
                "model": model,
                "task_type": task_type,
                "accuracy_threshold": threshold,
                "breakpoint_level": breakpoint_level,
                "breakpoint_accuracy": breakpoint_accuracy,
            }
        )
    return pd.DataFrame(rows)


def plot_metric_by_level(
    df: pd.DataFrame,
    metric: str,
    y_label: str,
    title: str,
    output_path: Path,
):
    plt.figure(figsize=(8, 5))
    grouped = (
        df.groupby(["model", "level_index", "level"], as_index=False)[metric]
        .mean()
        .sort_values(["model", "level_index"])
    )

    for model, group in grouped.groupby("model"):
        plt.plot(
            group["level_index"],
            group[metric],
            marker="o",
            linewidth=2,
            label=model,
        )

    plt.xticks([1, 2, 3, 4], ["L1", "L2", "L3", "L4"])
    plt.xlabel("Compression Level")
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(alpha=0.3, linestyle="--")
    plt.legend()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def run_analysis(
    csv_paths: List[Path],
    output_dir: Path,
    labels: Optional[List[str]],
    accuracy_threshold: float,
    input_price_per_1k: float,
    output_price_per_1k: float,
):
    df = load_csvs(csv_paths=csv_paths, labels=labels)
    output_dir.mkdir(parents=True, exist_ok=True)

    df["estimated_cost"] = (
        (df["input_tokens"] / 1000.0) * input_price_per_1k
        + (df["output_tokens"] / 1000.0) * output_price_per_1k
    )

    structured = df[df["accuracy"].notna()].copy()

    overall_metrics = (
        df.groupby(["model", "level_index", "level"], as_index=False)
        .agg(
            failure_rate=("failure", "mean"),
            avg_input_tokens=("input_tokens", "mean"),
            avg_output_tokens=("output_tokens", "mean"),
            avg_total_tokens=("total_tokens", "mean"),
            avg_output_words=("output_word_count", "mean"),
            avg_coherence=("coherence_score_1_5", "mean"),
            avg_completeness=("completeness_score_1_5", "mean"),
            avg_semantic_similarity=("semantic_similarity", "mean"),
            avg_estimated_cost=("estimated_cost", "mean"),
        )
        .sort_values(["model", "level_index"])
    )
    overall_metrics.to_csv(output_dir / "overall_metrics.csv", index=False)

    if not structured.empty:
        structured_metrics = (
            structured.groupby(["model", "task_type", "level_index", "level"], as_index=False)
            .agg(
                accuracy=("accuracy", "mean"),
                failure_rate=("failure", "mean"),
                avg_total_tokens=("total_tokens", "mean"),
                avg_estimated_cost=("estimated_cost", "mean"),
            )
            .sort_values(["model", "task_type", "level_index"])
        )
        structured_metrics.to_csv(output_dir / "structured_task_metrics.csv", index=False)
        breakpoints = compute_breakpoints(structured_df=structured, threshold=accuracy_threshold)
        breakpoints.to_csv(output_dir / "breakpoint_analysis.csv", index=False)
    else:
        structured_metrics = pd.DataFrame()
        breakpoints = pd.DataFrame()

    # Plots
    if not structured.empty:
        plot_metric_by_level(
            df=structured,
            metric="accuracy",
            y_label="Accuracy",
            title="Accuracy vs Compression Level",
            output_path=output_dir / "accuracy_vs_compression.png",
        )

    plot_metric_by_level(
        df=df,
        metric="avg_total_tokens" if "avg_total_tokens" in df.columns else "total_tokens",
        y_label="Average Total Tokens",
        title="Token Usage vs Compression Level",
        output_path=output_dir / "token_usage_vs_compression.png",
    )
    plot_metric_by_level(
        df=df,
        metric="failure",
        y_label="Failure Rate",
        title="Failure Rate vs Compression Level",
        output_path=output_dir / "failure_vs_compression.png",
    )
    plot_metric_by_level(
        df=df,
        metric="estimated_cost",
        y_label="Estimated Cost per Task",
        title="Estimated Cost vs Compression Level",
        output_path=output_dir / "cost_vs_compression.png",
    )

    print(f"Saved analysis artifacts to: {output_dir}")
    print(f"Rows analyzed: {len(df)}")
    if not structured.empty:
        print("Structured accuracy means by model/level:")
        print(
            structured.groupby(["model", "level"], as_index=False)["accuracy"]
            .mean()
            .pivot(index="model", columns="level", values="accuracy")
        )
    if not breakpoints.empty:
        print("Breakpoint analysis:")
        print(breakpoints)


def parse_args():
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Analyze evaluation CSVs and produce plots/tables.")
    parser.add_argument("--csv-paths", nargs="+", type=Path, required=True)
    parser.add_argument("--labels", nargs="*", default=None)
    parser.add_argument("--output-dir", type=Path, default=root / "results" / "analysis")
    parser.add_argument("--accuracy-threshold", type=float, default=0.5)
    parser.add_argument(
        "--input-price-per-1k",
        type=float,
        default=0.0015,
        help="Hypothetical input token price per 1k tokens.",
    )
    parser.add_argument(
        "--output-price-per-1k",
        type=float,
        default=0.002,
        help="Hypothetical output token price per 1k tokens.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    run_analysis(
        csv_paths=args.csv_paths,
        output_dir=args.output_dir,
        labels=args.labels,
        accuracy_threshold=args.accuracy_threshold,
        input_price_per_1k=args.input_price_per_1k,
        output_price_per_1k=args.output_price_per_1k,
    )


if __name__ == "__main__":
    main()
