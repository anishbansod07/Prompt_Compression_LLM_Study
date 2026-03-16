from pathlib import Path

from analyze import run_analysis


def main():
    root = Path(__file__).resolve().parent.parent
    run_analysis(
        csv_paths=[root / "results" / "flan_t5_evaluation.csv"],
        output_dir=root / "results" / "analysis_flan_t5",
        labels=["flan_t5"],
        accuracy_threshold=0.5,
        input_price_per_1k=0.0015,
        output_price_per_1k=0.002,
    )


if __name__ == "__main__":
    main()
