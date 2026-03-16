import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


LEVELS = ["prompt_L1", "prompt_L2", "prompt_L3", "prompt_L4"]
LEVEL_TO_INDEX = {level: idx for idx, level in enumerate(LEVELS, start=1)}


def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def simple_token_f1(reference: str, response: str) -> float:
    ref_tokens = reference.split()
    res_tokens = response.split()
    if not ref_tokens or not res_tokens:
        return 0.0

    ref_counts: Dict[str, int] = {}
    res_counts: Dict[str, int] = {}
    for token in ref_tokens:
        ref_counts[token] = ref_counts.get(token, 0) + 1
    for token in res_tokens:
        res_counts[token] = res_counts.get(token, 0) + 1

    overlap = 0
    for token, count in ref_counts.items():
        overlap += min(count, res_counts.get(token, 0))

    precision = overlap / len(res_tokens)
    recall = overlap / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def extract_sql_candidate(text: str) -> str:
    code_block_match = re.search(r"```(?:sql)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if code_block_match:
        text = code_block_match.group(1)

    # Try to isolate the first SELECT statement.
    select_match = re.search(r"(select\b.*?;)", text, flags=re.IGNORECASE | re.DOTALL)
    if select_match:
        return select_match.group(1).strip()
    return text.strip()


def normalize_sql(sql: str) -> str:
    sql = extract_sql_candidate(sql).lower()
    sql = re.sub(r"\s+", " ", sql).strip()
    sql = re.sub(r"\s*([(),;=])\s*", r"\1", sql)
    return sql


def extract_option_answer(response: str) -> Optional[str]:
    explicit = re.search(
        r"(?:final answer|answer|solution)\s*[:\-]?\s*([A-D])\b",
        response,
        flags=re.IGNORECASE,
    )
    if explicit:
        return explicit.group(1).upper()

    tokens = re.findall(r"\b([A-D])\b", response)
    if not tokens:
        return None
    return tokens[-1].upper()


def structured_accuracy(task_type: str, reference: str, response: str) -> int:
    reference = reference.strip()
    response = response.strip()

    if task_type == "sql_generation":
        ref_sql = normalize_sql(reference)
        res_sql = normalize_sql(response)
        return int(ref_sql == res_sql)

    # Multiple-choice style reasoning answers (e.g., A/B/C/D) need stricter handling.
    if re.fullmatch(r"[A-D]", reference):
        extracted = extract_option_answer(response)
        return int(extracted == reference)

    if len(reference) <= 3 and reference.isalpha():
        return int(bool(re.search(rf"\b{re.escape(reference)}\b", response, flags=re.IGNORECASE)))

    ref_norm = normalize_text(reference)
    res_norm = normalize_text(response)
    if not res_norm:
        return 0
    if ref_norm in res_norm:
        return 1

    return int(simple_token_f1(ref_norm, res_norm) >= 0.70)


def repetition_ratio(text: str) -> float:
    tokens = re.findall(r"\w+", text.lower())
    if len(tokens) < 8:
        return 0.0
    unique = len(set(tokens))
    return 1.0 - (unique / len(tokens))


def detect_failure(prompt: str, response: str) -> int:
    response_stripped = response.strip()
    if not response_stripped:
        return 1

    words = re.findall(r"\w+", response_stripped)
    if len(words) < 2:
        return 1

    if normalize_text(prompt) == normalize_text(response_stripped):
        return 1

    if repetition_ratio(response_stripped) > 0.72 and len(words) > 20:
        return 1

    return 0


def verbosity_bucket(word_count: int) -> str:
    if word_count <= 15:
        return "short"
    if word_count <= 60:
        return "medium"
    return "long"


def heuristic_coherence_score(response: str, failure: int) -> int:
    if failure:
        return 1
    score = 5
    if repetition_ratio(response) > 0.55:
        score -= 2
    if not re.search(r"[.!?]", response):
        score -= 1
    if len(re.findall(r"\w+", response)) < 6:
        score -= 1
    return max(1, min(5, score))


def heuristic_completeness_score(task_type: str, reference: str, response: str, accuracy: Optional[int]) -> Optional[int]:
    if reference.strip().lower() == "no fixed reference.":
        return None

    if task_type == "sql_generation":
        if accuracy == 1:
            return 5
        has_select = bool(re.search(r"\bselect\b", response, flags=re.IGNORECASE))
        has_from = bool(re.search(r"\bfrom\b", response, flags=re.IGNORECASE))
        return 3 if (has_select and has_from) else 1

    ref_norm = normalize_text(reference)
    res_norm = normalize_text(response)
    f1 = simple_token_f1(ref_norm, res_norm)
    if f1 >= 0.85:
        return 5
    if f1 >= 0.65:
        return 4
    if f1 >= 0.45:
        return 3
    if f1 >= 0.25:
        return 2
    return 1


def load_output_file(path: Path) -> Tuple[dict, List[dict]]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, list):
        return {}, payload

    if isinstance(payload, dict):
        tasks = payload.get("tasks")
        if tasks is None:
            raise ValueError(f"Unsupported output schema in {path}. Expected key 'tasks'.")
        metadata = payload.get("metadata", {})
        return metadata, tasks

    raise ValueError(f"Unsupported JSON type in {path}: {type(payload)}")


def add_semantic_similarity(df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    try:
        from sentence_transformers import SentenceTransformer, util
    except Exception:
        df["semantic_similarity"] = pd.NA
        return df

    valid_mask = df["reference_answer"].str.lower().ne("no fixed reference.") & df["response"].astype(str).str.strip().ne("")
    if valid_mask.sum() == 0:
        df["semantic_similarity"] = pd.NA
        return df

    try:
        model = SentenceTransformer(model_name)
        refs = df.loc[valid_mask, "reference_answer"].tolist()
        preds = df.loc[valid_mask, "response"].tolist()
        emb_ref = model.encode(refs, convert_to_tensor=True, show_progress_bar=False)
        emb_pred = model.encode(preds, convert_to_tensor=True, show_progress_bar=False)
        scores = util.cos_sim(emb_ref, emb_pred).diagonal().cpu().tolist()
    except Exception:
        df["semantic_similarity"] = pd.NA
        return df

    df["semantic_similarity"] = pd.NA
    df.loc[valid_mask, "semantic_similarity"] = scores
    return df


def evaluate_file(
    input_path: Path,
    output_path: Path,
    model_label: Optional[str] = None,
    semantic_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    disable_semantic: bool = False,
) -> pd.DataFrame:
    metadata, tasks = load_output_file(input_path)
    resolved_label = model_label or metadata.get("model_id") or input_path.stem.replace("_outputs", "")

    rows = []
    structured_tasks = {"factual_qa", "reasoning", "sql_generation"}
    for task in tasks:
        task_id = task["task_id"]
        task_type = task["task_type"]
        reference = task["reference_answer"]

        for level in LEVELS:
            output_data = task["outputs"][level]
            prompt = output_data["prompt"]
            response = output_data["response"]
            input_tokens = int(output_data["input_tokens"])
            output_tokens = int(output_data["output_tokens"])
            total_tokens = input_tokens + output_tokens

            accuracy = None
            if task_type in structured_tasks:
                accuracy = structured_accuracy(task_type=task_type, reference=reference, response=response)

            failure = detect_failure(prompt=prompt, response=response)
            word_count = len(re.findall(r"\w+", response))
            char_count = len(response)
            coherence = heuristic_coherence_score(response=response, failure=failure)
            completeness = heuristic_completeness_score(
                task_type=task_type,
                reference=reference,
                response=response,
                accuracy=accuracy,
            )

            rows.append(
                {
                    "model": resolved_label,
                    "task_id": task_id,
                    "task_type": task_type,
                    "level": level,
                    "level_index": LEVEL_TO_INDEX[level],
                    "reference_answer": reference,
                    "prompt": prompt,
                    "response": response,
                    "accuracy": accuracy,
                    "failure": failure,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": total_tokens,
                    "output_word_count": word_count,
                    "output_char_count": char_count,
                    "verbosity": verbosity_bucket(word_count),
                    "coherence_score_1_5": coherence,
                    "completeness_score_1_5": completeness,
                }
            )

    df = pd.DataFrame(rows)
    if not disable_semantic:
        df = add_semantic_similarity(df=df, model_name=semantic_model)
    else:
        df["semantic_similarity"] = pd.NA

    output_path.parent.mkdir(parents=True, exist_ok=True)
    final_output_path = output_path
    try:
        df.to_csv(output_path, index=False)
    except PermissionError:
        fallback = output_path.with_name(f"{output_path.stem}_new{output_path.suffix}")
        df.to_csv(fallback, index=False)
        final_output_path = fallback
        print(f"Warning: {output_path} was locked. Saved to fallback path: {fallback}")

    print(f"Saved evaluation CSV: {final_output_path}")
    return df


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate model outputs for prompt compression study.")
    parser.add_argument("--input-path", type=Path, required=True, help="Path to *_outputs.json")
    parser.add_argument("--output-path", type=Path, required=True, help="Path to write evaluation CSV")
    parser.add_argument("--model-label", type=str, default=None, help="Optional model label override")
    parser.add_argument(
        "--semantic-model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformer model for cosine similarity",
    )
    parser.add_argument("--disable-semantic", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    evaluate_file(
        input_path=args.input_path,
        output_path=args.output_path,
        model_label=args.model_label,
        semantic_model=args.semantic_model,
        disable_semantic=args.disable_semantic,
    )


if __name__ == "__main__":
    main()
