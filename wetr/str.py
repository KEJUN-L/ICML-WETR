import torch


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):

    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:

    b, hk, t, d = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(b, hk, n_rep, t, d)
    return hidden_states.reshape(b, hk * n_rep, t, d)


def _infer_attn_meta_qwen3(attn):

    cfg = getattr(attn, "config", None)
    head_dim = getattr(attn, "head_dim", None) or (
        getattr(cfg, "head_dim", None) if cfg is not None else None
    )

    Hq = getattr(cfg, "num_attention_heads", None) if cfg is not None else None
    Hk = getattr(cfg, "num_key_value_heads", None) if cfg is not None else None
    if Hq is None:
        Hq = getattr(attn, "num_heads", None) or getattr(
            attn, "num_attention_heads", None
        )
    if Hk is None:
        Hk = getattr(attn, "num_key_value_heads", None)

    q_proj = getattr(attn, "q_proj", None)
    k_proj = getattr(attn, "k_proj", None)
    assert (
        q_proj is not None and k_proj is not None
    ), "Qwen3Attention missing q_proj/k_proj."
    q_out = getattr(q_proj, "out_features", None) or q_proj.weight.shape[0]
    k_out = getattr(k_proj, "out_features", None) or k_proj.weight.shape[0]

    if head_dim is None:
        if Hq is not None and int(q_out) % int(Hq) == 0:
            head_dim = int(q_out) // int(Hq)

    if Hq is None and head_dim is not None and int(q_out) % int(head_dim) == 0:
        Hq = int(q_out) // int(head_dim)
    if Hk is None and head_dim is not None and int(k_out) % int(head_dim) == 0:
        Hk = int(k_out) // int(head_dim)

    if Hq is None or Hk is None or head_dim is None:
        raise RuntimeError(f"infer_attn_meta failed: Hq={Hq}, Hk={Hk}, D={head_dim}")

    return int(Hq), int(Hk), int(head_dim)


@torch.no_grad()
def qwen3_rebuild_attn_qk(attn, hidden_states_normed, position_embeddings):
    """
    Rebuild the SAME query/key that Qwen3Attention.forward uses:
      q = q_norm(q_proj(hs)).view(...).transpose
      k = k_norm(k_proj(hs)).view(...).transpose
      apply RoPE with (cos,sin)=position_embeddings
      repeat_kv for GQA
    Returns:
      q: [B, Hq, T, D]
      k: [B, Hq, T, D]   (already repeated to Hq)
      scaling: float
    """
    B, T, _ = hidden_states_normed.shape
    Hq, Hk, D = _infer_attn_meta_qwen3(attn)

    q = attn.q_proj(hidden_states_normed).view(B, T, Hq, D).transpose(1, 2)
    k = attn.k_proj(hidden_states_normed).view(B, T, Hk, D).transpose(1, 2)

    if hasattr(attn, "q_norm"):
        q = attn.q_norm(q)
    if hasattr(attn, "k_norm"):
        k = attn.k_norm(k)

    cos, sin = position_embeddings
    q, k = _apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)

    num_kv_groups = getattr(attn, "num_key_value_groups", None)
    if num_kv_groups is None:

        num_kv_groups = Hq // Hk
    if Hk != Hq:
        k = _repeat_kv(k, int(num_kv_groups))

    scaling = getattr(attn, "scaling", None)
    if scaling is None:
        scaling = float(D) ** -0.5

    k_pre = attn.k_proj(hidden_states_normed).view(B, T, Hk, D).transpose(1, 2)
    if hasattr(attn, "k_norm"):
        k_pre = attn.k_norm(k_pre)

    k_pre_mean = k_pre.mean(dim=1).squeeze(0)

    return q, k, float(scaling), k_pre_mean


@torch.no_grad()
def qwen3_attn_mean_over_queries(
    q,
    k,
    q_pos: torch.LongTensor,
    k_pos: torch.LongTensor,
    attention_mask_4d: torch.Tensor,
    scaling: float,
    *,
    chunk_q=256,
    dtype_compute=torch.float32,
):
    """
    Compute mean softmax attention over a subset of queries and keys,
    using TRUE logits = (q @ k^T) * scaling + causal_mask (sliced).
    Returns:
      mean_prob: [Nk]  (mean over heads and queries; sums to 1 over Nk)
    """
    assert q.dim() == 4 and k.dim() == 4
    B, H, T, D = q.shape
    assert B == 1, "This helper assumes B==1 (your pipeline)."
    q_pos = q_pos.to(q.device)
    k_pos = k_pos.to(q.device)

    Nk = int(k_pos.numel())
    if Nk == 0:
        return torch.zeros((0,), device=q.device, dtype=torch.float32)

    acc = torch.zeros((H, Nk), device=q.device, dtype=torch.float32)
    cnt = 0

    k_sel = k.index_select(2, k_pos).to(dtype_compute)

    for s in range(0, int(q_pos.numel()), int(chunk_q)):
        q_chunk_pos = q_pos[s : s + int(chunk_q)]
        if q_chunk_pos.numel() == 0:
            continue

        q_sel = q.index_select(2, q_chunk_pos).to(dtype_compute)

        logits = torch.einsum("bhqd,bhkd->bhqk", q_sel, k_sel) * float(scaling)

        if attention_mask_4d is not None:

            m = attention_mask_4d[:, :, q_chunk_pos, :].index_select(3, k_pos)
            logits = logits + m.to(dtype_compute)

        probs = torch.softmax(logits, dim=-1)

        probs_mq = probs.mean(dim=2).squeeze(0)

        acc += probs_mq.float()
        cnt += 1

    acc = acc / max(cnt, 1)

    return acc.mean(dim=0)


@torch.no_grad()
def qwen3_attn_predict_from_queries(
    q,
    k,
    q_pos: torch.LongTensor,
    k_pos: torch.LongTensor,
    attention_mask_4d: torch.Tensor,
    scaling: float,
    z_keys: torch.Tensor,
    *,
    chunk_q=128,
    dtype_compute=torch.float32,
):
    """
    JEPA-style predictor using reconstructed attention:
      pred_z(q_i) = sum_j softmax( (q_i · k_j)*scaling + mask ) * z_keys(j)

    Returns:
      pred: [Nq, D]
    """
    assert q.dim() == 4 and k.dim() == 4
    B, H, T, D = q.shape
    assert B == 1, "assume B==1"
    q_pos = q_pos.to(q.device)
    k_pos = k_pos.to(q.device)

    Nk = int(k_pos.numel())
    Nq = int(q_pos.numel())
    if Nk == 0 or Nq == 0:
        return torch.zeros((Nq, z_keys.shape[-1]), device=q.device, dtype=torch.float32)

    k_sel = k.index_select(2, k_pos).to(dtype_compute)
    z_keys = z_keys.to(dtype_compute)

    pred_out = torch.empty((Nq, z_keys.shape[-1]), device=q.device, dtype=torch.float32)

    out_offset = 0
    for s in range(0, Nq, int(chunk_q)):
        q_chunk_pos = q_pos[s : s + int(chunk_q)]
        if q_chunk_pos.numel() == 0:
            continue

        q_sel = q.index_select(2, q_chunk_pos).to(dtype_compute)
        logits = torch.einsum("bhqd,bhkd->bhqk", q_sel, k_sel) * float(scaling)

        if attention_mask_4d is not None:
            m = attention_mask_4d[:, :, q_chunk_pos, :].index_select(3, k_pos)
            logits = logits + m.to(dtype_compute)

        probs = torch.softmax(logits, dim=-1)
        probs = probs.mean(dim=1).squeeze(0)

        pred = probs @ z_keys
        pred_out[out_offset : out_offset + pred.shape[0]] = pred.float()
        out_offset += pred.shape[0]

    return pred_out
