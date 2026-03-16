from pathlib import Path

from run_model import run_experiment


def main():
    root = Path(__file__).resolve().parent.parent
    run_experiment(
        model_id="google/flan-t5-base",
        model_type="seq2seq",
        dataset_path=root / "data" / "dataset.json",
        output_path=root / "results" / "flan_t5_outputs.json",
        device="auto",
        max_new_tokens=100,
        quantize_4bit=False,
        seed=42,
    )


if __name__ == "__main__":
    main()
