import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer, BitsAndBytesConfig


LEVELS = ["prompt_L1", "prompt_L2", "prompt_L3", "prompt_L4"]


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset(dataset_path: Path):
    with dataset_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def infer_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


def load_model_and_tokenizer(
    model_id: str,
    model_type: str,
    device: str,
    quantize_4bit: bool,
):
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    if model_type == "causal":
        model_cls = AutoModelForCausalLM
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
    else:
        model_cls = AutoModelForSeq2SeqLM

    kwargs = {}
    if quantize_4bit:
        if device != "cuda":
            raise ValueError("4-bit quantization requires CUDA. Use --device cuda or disable --quantize-4bit.")
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        kwargs["device_map"] = "auto"

    model = model_cls.from_pretrained(model_id, **kwargs)
    if not quantize_4bit:
        model.to(torch.device(device))
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def generate_response(
    model,
    tokenizer,
    prompt: str,
    model_type: str,
    device: str,
    max_new_tokens: int,
):
    inputs = tokenizer(prompt, return_tensors="pt")
    if "input_ids" not in inputs:
        raise ValueError("Tokenizer did not return input_ids.")

    if getattr(model, "device", None) is not None:
        model_device = model.device
    else:
        model_device = torch.device(device)
    inputs = {k: v.to(model_device) for k, v in inputs.items()}
    input_token_count = int(inputs["input_ids"].shape[1])

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "pad_token_id": tokenizer.pad_token_id,
    }
    output_ids = model.generate(**inputs, **gen_kwargs)

    if model_type == "causal":
        generated_ids = output_ids[0][input_token_count:]
    else:
        generated_ids = output_ids[0]

    response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    output_token_count = int(generated_ids.shape[0])
    return response, input_token_count, output_token_count


def run_experiment(
    model_id: str,
    model_type: str,
    dataset_path: Path,
    output_path: Path,
    device: str = "auto",
    max_new_tokens: int = 80,
    quantize_4bit: bool = False,
    seed: int = 42,
):
    set_seed(seed)
    resolved_device = infer_device(device)
    dataset = load_dataset(dataset_path)
    model, tokenizer = load_model_and_tokenizer(
        model_id=model_id,
        model_type=model_type,
        device=resolved_device,
        quantize_4bit=quantize_4bit,
    )

    print(f"Running model={model_id} type={model_type} device={resolved_device}")
    results = []
    for task in tqdm(dataset, desc="Tasks"):
        task_result = {
            "task_id": task["task_id"],
            "task_type": task["task_type"],
            "reference_answer": task["reference_answer"],
            "outputs": {},
        }

        for level in LEVELS:
            prompt = task[level]
            response, input_tokens, output_tokens = generate_response(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                model_type=model_type,
                device=resolved_device,
                max_new_tokens=max_new_tokens,
            )
            task_result["outputs"][level] = {
                "prompt": prompt,
                "response": response,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
            }
        results.append(task_result)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {
            "model_id": model_id,
            "model_type": model_type,
            "device": resolved_device,
            "quantize_4bit": quantize_4bit,
            "max_new_tokens": max_new_tokens,
            "seed": seed,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        "tasks": results,
    }
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Saved outputs: {output_path}")


def parse_args():
    root = project_root()
    parser = argparse.ArgumentParser(description="Run prompt compression inference for a model.")
    parser.add_argument("--model-id", required=True, help="Hugging Face model ID.")
    parser.add_argument("--model-type", choices=["causal", "seq2seq"], required=True)
    parser.add_argument("--dataset-path", type=Path, default=root / "data" / "dataset.json")
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--quantize-4bit", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    run_experiment(
        model_id=args.model_id,
        model_type=args.model_type,
        dataset_path=args.dataset_path,
        output_path=args.output_path,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
        quantize_4bit=args.quantize_4bit,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
