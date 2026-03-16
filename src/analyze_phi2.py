from pathlib import Path

from analyze import run_analysis


def resolve_phi2_eval_csv(root: Path) -> Path:
    candidates = [
        root / "results" / "phi2_evaluation.csv",
        root / "results" / "phi2_evaluation_new.csv",
        root / "results" / "phi2_evaluation_v2.csv",
    ]
    existing = [p for p in candidates if p.exists()]
    if not existing:
        return candidates[0]
    return max(existing, key=lambda p: p.stat().st_mtime)


def main():
    root = Path(__file__).resolve().parent.parent
    eval_csv = resolve_phi2_eval_csv(root)
    run_analysis(
        csv_paths=[eval_csv],
        output_dir=root / "results" / "analysis_phi2",
        labels=["phi2"],
        accuracy_threshold=0.5,
        input_price_per_1k=0.0015,
        output_price_per_1k=0.002,
    )


if __name__ == "__main__":
    main()
