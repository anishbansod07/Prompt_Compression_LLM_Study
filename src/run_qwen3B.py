from pathlib import Path

from run_model import run_experiment


def main():
    root = Path(__file__).resolve().parent.parent
    run_experiment(
        model_id="Qwen/Qwen2.5-3B-Instruct",
        model_type="causal",
        dataset_path=root / "data" / "dataset.json",
        output_path=root / "results" / "qwen3b_outputs.json",
        device="auto",
        max_new_tokens=80,
        quantize_4bit=True,
        seed=42,
    )


if __name__ == "__main__":
    main()
