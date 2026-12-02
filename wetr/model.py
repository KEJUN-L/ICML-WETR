"""Local InternVL3.5-4B loading and frozen single-clip inference."""

import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer, GenerationConfig

from .hooks import register_wetr_hooks
from .prompts import (
    NEG_SPAN,
    POS_SPAN,
    build_prompt_and_tokens,
    build_question,
    get_caption_indices_and_labels_from_query,
    get_span_indices_from_query,
    parse_response,
)
from .video import load_video


def model_identity(path):
    root = Path(path).expanduser().resolve(strict=True)
    config = json.loads((root / "config.json").read_text())
    llm = config.get("llm_config", {})
    if (
        config.get("architectures") != ["InternVLChatModel"]
        or llm.get("model_type") != "qwen3"
        or (llm.get("num_hidden_layers"), llm.get("hidden_size")) != (36, 2560)
    ):
        raise ValueError("The checkpoint must be InternVL3.5-4B (Qwen3-4B, 36 layers).")
    index = json.loads((root / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if not shards or any(not (root / file).is_file() for file in shards):
        raise ValueError("The local safetensors checkpoint is incomplete.")
    suffixes = {".json", ".py", ".safetensors", ".txt", ".jinja", ".model"}
    return {
        "path": str(root),
        "files": {
            p.name: [p.stat().st_size, p.stat().st_mtime_ns]
            for p in sorted(root.iterdir())
            if p.is_file() and p.suffix in suffixes
        },
    }


def load_model(path, device, flash_vision=True):
    identity = model_identity(path)
    device = torch.device(device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    with torch.inference_mode():
        model = (
            AutoModel.from_pretrained(
                identity["path"],
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
                local_files_only=True,
                use_flash_attn=flash_vision and device.type == "cuda",
            )
            .requires_grad_(False)
            .eval()
            .to(device)
        )
    # The published 4B hooks require the eager Qwen3 additive causal mask, independently of vision attention.
    language = model.language_model
    language.config._attn_implementation = "eager"
    language.model.config._attn_implementation = "eager"
    for layer in language.model.layers:
        layer.self_attn.config._attn_implementation = "eager"
    if model.training or any(
        parameter.requires_grad for parameter in model.parameters()
    ):
        raise RuntimeError("The backbone must be frozen in evaluation mode.")
    tokenizer = AutoTokenizer.from_pretrained(
        identity["path"], trust_remote_code=True, local_files_only=True, use_fast=True
    )
    if not tokenizer.is_fast:
        raise RuntimeError("A fast tokenizer is required for prompt span offsets.")
    return model, tokenizer


@torch.inference_mode()
def predict(model, tokenizer, path, caption, labels):
    pixels, patch_counts = load_video(str(path))
    question = build_question(caption, len(patch_counts), labels)
    ids, mask, _, query, offsets, template = build_prompt_and_tokens(
        tokenizer, model, question, sum(patch_counts)
    )
    image_tokens = ids[0].eq(model.img_context_token_id)
    visual = image_tokens.nonzero().flatten()
    if len(visual) != sum(patch_counts) * model.num_image_token:
        raise RuntimeError("Visual token count differs from the extracted image tiles.")
    eligible = mask[0].bool() & ~image_tokens
    text, _ = get_caption_indices_and_labels_from_query(
        tokenizer, query, caption, ids[0], eligible, offsets
    )
    positive, _ = get_span_indices_from_query(
        tokenizer, query, POS_SPAN, ids[0], eligible, offsets
    )
    negative, _ = get_span_indices_from_query(
        tokenizer, query, NEG_SPAN, ids[0], eligible, offsets
    )
    trace = []
    handles = register_wetr_hooks(
        model.language_model,
        visual,
        text,
        positive,
        negative,
        prompt_len=ids.shape[1],
        trace=trace,
    )
    try:
        outputs = model.generate(
            pixel_values=pixels.to(device=model.device, dtype=model.dtype),
            input_ids=ids,
            attention_mask=mask,
            generation_config=GenerationConfig(max_new_tokens=128, do_sample=False),
        )
    finally:
        for handle in handles:
            handle.remove()
    if [item["layer"] for item in trace] != [18, 27, 36]:
        raise RuntimeError(
            "Expected WETR hooks to execute at prefill layers 18, 27 and 36."
        )
    response = (
        tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
        .split(template.sep.strip())[0]
        .strip()
    )
    return {
        "prediction": parse_response(response, labels),
        "response": response,
        "generated_ids": outputs[0].tolist(),
        "layers": [v["layer"] for v in trace],
        "visual_budgets": [v["visual_budget"] for v in trace],
        "text_budgets": [v["text_budget"] for v in trace],
    }
