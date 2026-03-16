# Prompt Compression Study

This repository evaluates how prompt compression (L1 to L4) impacts model performance, robustness, and efficiency.

## Structure

- `data/dataset.json`: task dataset with 4 prompt compression levels per task.
- `src/run_model.py`: unified inference runner for causal and seq2seq models.
- `src/evaluate.py`: unified evaluator (accuracy, failure, token metrics, verbosity, optional semantic similarity).
- `src/analyze.py`: unified analysis script (plots, breakpoint analysis, cost simulation).
- `results/`: model outputs, evaluation CSVs, and analysis artifacts.

## Quick Start

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run model inference:

```bash
python src/run_phi2.py
python src/run_flan_full.py
python src/run_qwen3B.py
```

3. Evaluate outputs:

```bash
python src/evaluate_phi2.py
python src/evaluate_flan.py
python src/evaluate.py --input-path results/qwen3b_outputs.json --output-path results/qwen3b_evaluation.csv --model-label qwen3b
```

4. Analyze and generate plots:

```bash
python src/analyze.py --csv-paths results/flan_t5_evaluation.csv results/phi2_evaluation.csv results/qwen3b_evaluation.csv --labels flan_t5 phi2 qwen3b
```

## Notes

- `evaluate.py` supports both legacy list-style output JSON and the new `metadata + tasks` schema.
- Semantic similarity uses `sentence-transformers/all-MiniLM-L6-v2` if available; otherwise the column is populated as `NA`.
- Cost simulation in `analyze.py` uses hypothetical token pricing and can be overridden via CLI arguments.
