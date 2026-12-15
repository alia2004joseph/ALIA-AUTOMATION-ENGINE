"""Colab-ready QLoRA fine-tuning and GGUF export helper for Qwen2.5-VL-3B-Instruct.

Intended workflow on Google Colab (T4 16GB GPU):
1. Install dependencies:
   pip install -U transformers peft bitsandbytes accelerate pillow
2. Train LoRA with assistant-only loss masking:
   python train_qwen25vl_colab.py --dataset-dir qwen_jsonl --output-dir qwen_lora_out
3. Merge LoRA into FP16 HuggingFace weights:
   python train_qwen25vl_colab.py --dataset-dir qwen_jsonl --output-dir qwen_lora_out --merge-only --merged-dir qwen_merged_fp16
4. Quantize on Colab with llama.cpp for CPU inference on HP ProBook 6470b:
   python llama.cpp/convert_hf_to_gguf.py qwen_merged_fp16 --outfile alia-qwen25vl-3b-f16.gguf
   ./llama.cpp/build/bin/llama-quantize alia-qwen25vl-3b-f16.gguf alia-qwen25vl-3b-Q4_K_M.gguf Q4_K_M
   python llama.cpp/convert_hf_to_gguf.py qwen_merged_fp16 --mmproj --outfile alia-qwen25vl-3b-mmproj-f16.gguf
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Any


MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def evaluate_prediction_metrics(
    predictions: list[tuple[dict[str, Any], str]],
) -> dict[str, float]:
    """Compute CAD-specific metrics from (gold_json, predicted_raw_text) pairs."""
    if not predictions:
        return {"json_valid_rate": 0.0, "view_type_acc": 0.0, "role_acc": 0.0, "dim_f1": 0.0}

    valid_json = 0
    view_type_hits = 0
    role_total = 0
    role_hits = 0
    dim_tp = 0
    dim_fp = 0
    dim_fn = 0

    def _dim_set(items: Any) -> set[str]:
        out: set[str] = set()
        for item in items or []:
            if isinstance(item, dict):
                txt = str(item.get("raw_text") or "").strip()
            else:
                txt = str(item).strip()
            if txt:
                out.add(txt)
        return out

    for gold, raw_pred in predictions:
        cleaned = raw_pred.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            cleaned = "\n".join(lines[1:-1] if len(lines) >= 2 and lines[-1].strip() == "```" else lines[1:])
        try:
            pred = json.loads(cleaned)
        except json.JSONDecodeError:
            continue
        if not isinstance(pred, dict):
            continue
        valid_json += 1

        if "view_type" in gold:
            if pred.get("view_type") == gold.get("view_type"):
                view_type_hits += 1
        elif "task" in gold and pred.get("task") == gold.get("task"):
            view_type_hits += 1

        if gold.get("view_type") == "orthographic_sheet":
            g_views = gold.get("views") or []
            p_views = pred.get("views") or []
            for idx, gv in enumerate(g_views):
                role_total += 1
                if idx < len(p_views) and isinstance(p_views[idx], dict):
                    if p_views[idx].get("role") == gv.get("role"):
                        role_hits += 1
            g_dims = set()
            for v in g_views:
                g_dims |= _dim_set(v.get("dimensions"))
            p_dims = set()
            for v in p_views:
                if isinstance(v, dict):
                    p_dims |= _dim_set(v.get("dimensions"))
        else:
            g_dims = _dim_set(gold.get("dimensions"))
            p_dims = _dim_set(pred.get("dimensions"))

        dim_tp += len(g_dims & p_dims)
        dim_fp += len(p_dims - g_dims)
        dim_fn += len(g_dims - p_dims)

    n = len(predictions)
    prec = dim_tp / max(1, dim_tp + dim_fp)
    rec = dim_tp / max(1, dim_tp + dim_fn)
    dim_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else (1.0 if dim_tp == 0 and dim_fp == 0 and dim_fn == 0 else 0.0)
    return {
        "json_valid_rate": round(valid_json / n, 4),
        "view_type_acc": round(view_type_hits / n, 4),
        "role_acc": round(role_hits / role_total, 4) if role_total else 1.0,
        "dim_f1": round(dim_f1, 4),
    }


def merge_lora_weights(base_model_id: str, lora_dir: Path, merged_dir: Path) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        base_model_id,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base, str(lora_dir))
    merged = model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    processor = AutoProcessor.from_pretrained(str(lora_dir))
    processor.save_pretrained(str(merged_dir))
    print(f"Merged FP16 model saved to {merged_dir}")


def train(args: argparse.Namespace) -> None:
    import torch
    from PIL import Image
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

    dataset_dir = args.dataset_dir.resolve()
    train_rows = load_jsonl(dataset_dir / "train.jsonl")
    val_path = dataset_dir / "val.jsonl"
    val_rows = load_jsonl(val_path) if val_path.is_file() else []
    if not train_rows:
        raise ValueError("train.jsonl is empty.")

    processor = AutoProcessor.from_pretrained(
        args.model_id,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    def _encode_sample(row: dict[str, Any]) -> dict[str, torch.Tensor]:
        sys_msg, user_msg, asst_msg = row["messages"]
        user_text = user_msg["content"].replace("<image>\n", "").strip()
        pil_images = []
        for rel in row["images"]:
            with Image.open(dataset_dir / rel) as im:
                pil_images.append(im.convert("RGB"))

        prompt_conv = [
            {"role": "system", "content": [{"type": "text", "text": sys_msg["content"]}]},
            {
                "role": "user",
                "content": (
                    [{"type": "image"} for _ in pil_images]
                    + [{"type": "text", "text": user_text}]
                ),
            },
        ]
        full_conv = prompt_conv + [
            {"role": "assistant", "content": [{"type": "text", "text": asst_msg["content"]}]}
        ]
        prompt_str = processor.apply_chat_template(prompt_conv, tokenize=False, add_generation_prompt=True)
        full_str = processor.apply_chat_template(full_conv, tokenize=False, add_generation_prompt=False)

        prompt_inputs = processor(text=[prompt_str], images=pil_images, return_tensors="pt")
        full_inputs = processor(text=[full_str], images=pil_images, return_tensors="pt")

        labels = full_inputs["input_ids"].clone()
        prompt_len = prompt_inputs["input_ids"].shape[1]
        labels[:, :prompt_len] = -100
        full_inputs["labels"] = labels
        return {k: v.to(model.device) for k, v in full_inputs.items()}

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(train_rows)
        rng.shuffle(order)
        optimizer.zero_grad()
        running_loss = 0.0

        for step, row in enumerate(order, start=1):
            batch = _encode_sample(row)
            outputs = model(**batch)
            loss = outputs.loss / args.grad_accum
            loss.backward()
            running_loss += float(outputs.loss.detach().cpu())

            if step % args.grad_accum == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

        avg_loss = running_loss / len(order)
        metrics: dict[str, Any] = {"epoch": epoch, "train_loss": round(avg_loss, 4)}

        if val_rows:
            model.eval()
            val_preds: list[tuple[dict[str, Any], str]] = []
            with torch.inference_mode():
                for row in val_rows:
                    sys_msg, user_msg, asst_msg = row["messages"]
                    user_text = user_msg["content"].replace("<image>\n", "").strip()
                    pil_images = []
                    for rel in row["images"]:
                        with Image.open(dataset_dir / rel) as im:
                            pil_images.append(im.convert("RGB"))
                    conv = [
                        {"role": "system", "content": [{"type": "text", "text": sys_msg["content"]}]},
                        {
                            "role": "user",
                            "content": (
                                [{"type": "image"} for _ in pil_images]
                                + [{"type": "text", "text": user_text}]
                            ),
                        },
                    ]
                    prompt_str = processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
                    inputs = processor(text=[prompt_str], images=pil_images, return_tensors="pt").to(model.device)
                    gen_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
                    trimmed = gen_ids[:, inputs["input_ids"].shape[1]:]
                    pred_text = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
                    val_preds.append((json.loads(asst_msg["content"]), pred_text))
            metrics.update(evaluate_prediction_metrics(val_preds))

        print(json.dumps(metrics))
        epoch_dir = out_dir / f"epoch_{epoch}"
        model.save_pretrained(str(epoch_dir))
        processor.save_pretrained(str(epoch_dir))

    model.save_pretrained(str(out_dir))
    processor.save_pretrained(str(out_dir))
    print(f"Saved final LoRA adapter to {out_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-VL-3B-Instruct on Colab.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--min-pixels", type=int, default=256 * 28 * 28)
    parser.add_argument("--max-pixels", type=int, default=784 * 28 * 28)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--merged-dir", type=Path, default=Path("qwen_merged_fp16"))
    args = parser.parse_args()

    if args.merge_only:
        merge_lora_weights(args.model_id, args.output_dir, args.merged_dir)
    else:
        train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
