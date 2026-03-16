from pathlib import Path

from evaluate import evaluate_file


def main():
    root = Path(__file__).resolve().parent.parent
    evaluate_file(
        input_path=root / "results" / "flan_t5_outputs.json",
        output_path=root / "results" / "flan_t5_evaluation.csv",
        model_label="flan_t5",
    )


if __name__ == "__main__":
    main()
