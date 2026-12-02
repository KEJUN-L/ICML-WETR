import torch
from importlib import import_module


def build_prompt_and_tokens(tokenizer, model, question, num_patches):
    if "<image>" not in question:
        question = "<image>\n" + question

    get_conv_template = import_module(type(model).__module__).get_conv_template
    IMG_START, IMG_END, IMG_CTX = "<img>", "</img>", "<IMG_CONTEXT>"
    model.img_context_token_id = tokenizer.convert_tokens_to_ids(IMG_CTX)

    tmpl = get_conv_template(model.template)
    tmpl.system_message = model.system_message
    tmpl.append_message(tmpl.roles[0], question)
    tmpl.append_message(tmpl.roles[1], None)
    query = tmpl.get_prompt()

    image_tokens = IMG_START + IMG_CTX * (model.num_image_token * num_patches) + IMG_END
    query = query.replace("<image>", image_tokens, 1)

    model_inputs = tokenizer(query, return_tensors="pt", return_offsets_mapping=True)
    input_ids = model_inputs["input_ids"].to(model.device)
    attention_mask = model_inputs["attention_mask"].to(model.device)
    offset_mapping = model_inputs["offset_mapping"][0].tolist()
    eos_token_id = tokenizer.convert_tokens_to_ids(tmpl.sep.strip())
    return input_ids, attention_mask, eos_token_id, query, offset_mapping, tmpl


def get_caption_indices_and_labels_from_query(
    tokenizer, query, caption, input_ids_row, txt_mask_row_bool, offset_mapping
):
    try:
        s0 = query.index(caption)
        e0 = s0 + len(caption)
    except ValueError:
        idx = txt_mask_row_bool.nonzero().squeeze(1)
        return idx, tokenizer.convert_ids_to_tokens(input_ids_row[idx].tolist())

    keep = []
    for i, (s, e) in enumerate(offset_mapping):
        if e <= s:
            continue
        if s >= s0 and e <= e0 and bool(txt_mask_row_bool[i].item()):
            keep.append(i)
    if not keep:
        idx = txt_mask_row_bool.nonzero().squeeze(1)
        return idx, tokenizer.convert_ids_to_tokens(input_ids_row[idx].tolist())
    keep = torch.tensor(keep, device=input_ids_row.device, dtype=torch.long)
    return keep, tokenizer.convert_ids_to_tokens(input_ids_row[keep].tolist())


def get_span_indices_from_query(
    tokenizer, query, span_text, input_ids_row, txt_mask_row_bool, offset_mapping
):
    """
    Find token indices corresponding to span_text in query using offset_mapping.
    Fallback: subsequence match of tokenizer(span_text) within text tokens.
    """
    # Try exact substring range using offset_mapping
    try:
        s0 = query.index(span_text)
        e0 = s0 + len(span_text)
        keep = []
        for i, (s, e) in enumerate(offset_mapping):
            if e <= s:
                continue
            if s >= s0 and e <= e0 and bool(txt_mask_row_bool[i].item()):
                keep.append(i)
        if keep:
            keep = torch.tensor(keep, device=input_ids_row.device, dtype=torch.long)
            return keep, tokenizer.convert_ids_to_tokens(input_ids_row[keep].tolist())
    except Exception:
        pass

    # Fallback: subsequence match inside text tokens
    span_ids = tokenizer(span_text, add_special_tokens=False)["input_ids"]
    txt_idx = txt_mask_row_bool.nonzero().squeeze(1).tolist()
    txt_ids = input_ids_row[txt_idx].tolist()

    for st in range(0, max(0, len(txt_ids) - len(span_ids) + 1)):
        if txt_ids[st : st + len(span_ids)] == span_ids:
            keep = torch.tensor(
                txt_idx[st : st + len(span_ids)],
                device=input_ids_row.device,
                dtype=torch.long,
            )
            return keep, tokenizer.convert_ids_to_tokens(input_ids_row[keep].tolist())

    # Last resort: take all text tokens
    keep = txt_mask_row_bool.nonzero().squeeze(1)
    return keep, tokenizer.convert_ids_to_tokens(input_ids_row[keep].tolist())


POS_SPAN = "Q_pos: Please focus on decision-critical emotion cues/triggers (facial actions, body language, negation, intensity, contrast, sentiment)."
NEG_SPAN = "Q_neg: Please focus on objective facts and scene description (entities, actions, time, location, background), not emotion judgments."


def build_question(caption, frames, labels):
    prefix = "".join(f"Frame-{i+1}: <image>\n" for i in range(frames))
    return f"""Input:
[input-video]:\x20
{prefix}[input-text]:\x20
{caption}

{POS_SPAN}{NEG_SPAN}

Task:
- Please select the emotion closest to the [input-video] and [input-text] from the allowed set.
- Allowed labels (ONLY these {len(labels)}): {', '.join(labels)}.
- Do NOT output any other label, synonym, explanation, punctuation variants, or extra text.

Answer Format:
Predict: [category]."""


def parse_response(response, labels):
    label = (
        response.split("Predict:")[-1]
        .split(".")[0]
        .split("I'm")[0]
        .split("The")[0]
        .split("Let")[0]
        .split("\n")[0]
        .strip()
        .lower()
    )
    if label == "surprised" and "surprise" in labels:
        label = "surprise"
    return label if label in labels else "other"
