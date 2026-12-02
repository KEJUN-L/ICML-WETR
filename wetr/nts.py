import math
import torch


@torch.no_grad()
def qwen3_attn_raw_mean_over_queries(
    q: torch.Tensor,
    k: torch.Tensor,
    q_pos: torch.Tensor,
    k_pos: torch.Tensor,
    attention_mask_4d: torch.Tensor,
    scaling: float,
    chunk_q: int = 256,
    reduce_q: str = "mean",
    reduce_head: str = "mean",
    lse_center: bool = True,
    dtype: torch.dtype = torch.float32,
):
    """
    Aggregate pre-softmax attention logits into a score for each key.
    """

    assert (
        q.dim() == 4 and k.dim() == 4
    ), f"Expect q/k [B,H,T,D], got {q.shape} {k.shape}"
    B, H, T, D = q.shape
    device = q.device

    q_pos = q_pos.to(device)
    k_pos = k_pos.to(device)

    k_sub = k.index_select(dim=2, index=k_pos).to(dtype)

    Nk = k_pos.numel()

    if reduce_q == "mean":
        acc = torch.zeros((B, H, Nk), device=device, dtype=dtype)
        n_total = 0
    elif reduce_q == "max":
        acc = torch.full((B, H, Nk), -torch.inf, device=device, dtype=dtype)
    elif reduce_q == "logsumexp":

        acc = torch.full((B, H, Nk), -torch.inf, device=device, dtype=dtype)
    else:
        raise ValueError(f"Unknown reduce_q={reduce_q}")

    for s in range(0, q_pos.numel(), chunk_q):
        q_idx = q_pos[s : s + chunk_q]

        q_sub = q.index_select(dim=2, index=q_idx).to(dtype)

        logits = torch.einsum("bhqd,bhkd->bhqk", q_sub, k_sub) * float(scaling)

        if attention_mask_4d is not None:
            m = attention_mask_4d

            if m.dim() == 4:

                m_q = m.index_select(dim=2, index=q_idx)
                m_qk = m_q.index_select(dim=3, index=k_pos)

                if m_qk.size(1) == 1 and H != 1:
                    m_qk = m_qk.expand(B, H, m_qk.size(2), m_qk.size(3))
                logits = logits + m_qk.to(dtype)
            else:

                pass

        if reduce_q == "mean":

            acc = acc + logits.sum(dim=2)
            n_total += logits.size(2)
        elif reduce_q == "max":
            acc = torch.maximum(acc, logits.max(dim=2).values)
        elif reduce_q == "logsumexp":

            lse_chunk = torch.logsumexp(logits, dim=2)

            acc = torch.logaddexp(acc, lse_chunk)

    if reduce_q == "mean":
        out = acc / max(1, n_total)
    elif reduce_q == "max":
        out = acc
    elif reduce_q == "logsumexp":
        out = acc
        if lse_center:
            out = out - math.log(max(1, q_pos.numel()))
    else:
        raise RuntimeError

    if reduce_head == "mean":
        out = out.mean(dim=1)
    elif reduce_head == "max":
        out = out.max(dim=1).values
    else:
        raise ValueError(f"Unknown reduce_head={reduce_head}")

    return out.squeeze(0)
