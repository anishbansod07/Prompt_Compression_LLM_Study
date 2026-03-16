from pathlib import Path

from evaluate import evaluate_file


def main():
    root = Path(__file__).resolve().parent.parent
    evaluate_file(
        input_path=root / "results" / "qwen3b_outputs.json",
        output_path=root / "results" / "qwen3b_evaluation.csv",
        model_label="qwen3b",
    )


if __name__ == "__main__":
    main()
