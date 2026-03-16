from pathlib import Path

import pandas as pd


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
    df = pd.read_csv(resolve_phi2_eval_csv(root))
    structured = df[df["accuracy"].notna()]
    accuracy_table = structured.groupby(["task_type", "level"])["accuracy"].mean().unstack()
    print("\n=== Phi-2 Task-wise Accuracy ===")
    print(accuracy_table)


if __name__ == "__main__":
    main()
