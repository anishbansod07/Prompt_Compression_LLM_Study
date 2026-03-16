from pathlib import Path

from evaluate import evaluate_file


def main():
    root = Path(__file__).resolve().parent.parent
    evaluate_file(
        input_path=root / "results" / "phi2_outputs.json",
        output_path=root / "results" / "phi2_evaluation.csv",
        model_label="phi2",
    )


if __name__ == "__main__":
    main()
