from .nts import qwen3_attn_raw_mean_over_queries
from .str import (
    qwen3_attn_mean_over_queries,
    qwen3_attn_predict_from_queries,
    qwen3_rebuild_attn_qk,
)


def register_wetr_hooks(
    qwen_lm,
    vis_idx,
    cap_idx,
    pos_idx,
    neg_idx,
    *,
    emo_idx=None,
    prompt_len: int,
    interval=9,
    mid_start=18,
    keep_p_vis=0.03,
    keep_p_txt=0.20,
    keep_p_vis_anc=0.01,
    keep_p_txt_anc=0.01,
    prune_floor=0.0001,
    delta=4,
    lambda_red=0.5,
    lambda_comp=0.5,
    scale_clip=(0.0, 15.0),
    keep_mean=False,
    protect_anchor_min=0.95,
    schedule_mode="exp",
    dynamic_mask=True,
    task_gate_eta=0.7,
    task_gate_eps=0.05,
    hard_zero=True,
    hard_zero_all_layers=True,
    trace=None,
):
    """Install the original 4B NTS and STR hooks for one prompt prefill."""
    import math
    import torch

    handles = []
    dev = next(qwen_lm.parameters()).device
    prompt_len = int(prompt_len)

    gamma_min = float(scale_clip[0])
    gamma_max = float(scale_clip[1])

    def _sanitize(idx):
        if idx is None:
            return None
        if not torch.is_tensor(idx):
            idx = torch.as_tensor(idx, device=dev)
        else:
            idx = idx.to(dev)
        idx = idx.long().view(-1)
        return idx[(idx >= 0) & (idx < prompt_len)]

    vis_idx = _sanitize(vis_idx)
    cap_idx = _sanitize(cap_idx)
    pos_idx = _sanitize(pos_idx)
    neg_idx = _sanitize(neg_idx)

    if emo_idx is None:
        emo_idx = pos_idx
    emo_idx = _sanitize(emo_idx)

    if (
        vis_idx is None
        or cap_idx is None
        or pos_idx is None
        or neg_idx is None
        or emo_idx is None
    ):
        return handles
    if vis_idx.numel() == 0 or cap_idx.numel() == 0 or pos_idx.numel() == 0:
        return handles

    keep_mask = torch.ones(prompt_len, device=dev, dtype=torch.bool)

    state = {"keep_mask": keep_mask}

    anc_vis = None
    anc_txt = None

    n_layers = len(qwen_lm.model.layers)
    trigger_lids = [
        lid
        for lid in range(n_layers)
        if ((lid + 1) % int(interval) == 0) and ((lid + 1) >= int(mid_start))
    ]
    if not trigger_lids:
        return handles

    n_steps = len(trigger_lids)
    step_id = 0
    Nv0, Nt0 = None, None

    def _schedule_frac(step, n_steps, p_final, mode="exp"):
        if n_steps <= 0:
            return float(p_final)
        s = max(1, min(int(step), int(n_steps)))
        p_final = float(max(min(p_final, 1.0), 0.0))
        if mode == "linear":
            return 1.0 - (1.0 - p_final) * (s / n_steps)
        if p_final <= 0.0:
            return 0.0
        return p_final ** (s / n_steps)

    def _norm01(x: torch.Tensor):
        x = x.detach().float()
        mn, mx = x.min(), x.max()
        return (x - mn) / (mx - mn + 1e-9) if (mx > mn) else torch.zeros_like(x)

    def top_p_keep_indices(scores, keep_p):
        n = int(scores.numel())
        k = max(1, int(round(float(keep_p) * n)))
        _, idx = torch.topk(scores, k, largest=True, sorted=True)
        return idx.sort().values

    def _apply_dynamic_attention_mask(attn_mask, keep_mask_1d: torch.Tensor):
        if attn_mask is None:
            return None
        km = keep_mask_1d
        if isinstance(attn_mask, torch.Tensor) and attn_mask.dim() == 4:
            out = attn_mask.clone()
            neg_inf = torch.finfo(out.dtype).min
            out[:, :, :, ~km] = neg_inf
            return out
        return attn_mask

    def safe_znorm(x: torch.Tensor, eps: float = 1e-6):
        x = x.detach().float()
        if x.numel() < 2:
            return torch.zeros_like(x)
        z = (x - x.mean()) / (x.std(unbiased=False) + eps)
        return torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)

    def sigmoid_gate(x, temp=1.0):
        z = safe_znorm(x)
        return torch.sigmoid(z / max(float(temp), 1e-6))

    def make_block_out_hook(layer_id):
        def block_out_hook(module, inputs, output):
            hs = output[0] if isinstance(output, (tuple, list)) else output
            if (not torch.is_tensor(hs)) or hs.dim() != 3:
                return output

            B, Q, C = hs.shape

            if B != 1 or Q != prompt_len:
                return output

            km = state.get("keep_mask", None)
            if km is None or km.numel() != prompt_len:
                return output

            hs2 = hs.clone()
            hs2[:, ~km, :] = 0

            if isinstance(output, (tuple, list)):
                out = list(output)
                out[0] = hs2
                return tuple(out)
            return hs2

        return block_out_hook

    def make_attn_hook(layer_id):
        def attn_hook(attn_module, args, kwargs):
            nonlocal keep_mask, anc_vis, anc_txt, step_id, Nv0, Nt0

            hs = None
            if args is not None and len(args) > 0:
                hs = args[0]
            elif kwargs is not None:
                hs = kwargs.get("hidden_states", None)

            if hs is None or (not torch.is_tensor(hs)) or hs.dim() != 3:
                return (args, kwargs)

            B, Q, _ = hs.shape
            if B != 1 or Q != prompt_len:
                return (args, kwargs)

            lid1 = int(layer_id) + 1
            if lid1 < int(mid_start):
                return (args, kwargs)

            if kwargs is None:
                return (args, kwargs)

            attention_mask_4d = kwargs.get("attention_mask", None)
            position_embeddings = kwargs.get("position_embeddings", None)
            if position_embeddings is None:
                return (args, kwargs)

            with torch.no_grad():

                q, k, scaling, k_pre_mean = qwen3_rebuild_attn_qk(
                    attn_module, hs, position_embeddings
                )

                vis_eff = vis_idx[keep_mask[vis_idx]]
                cap_eff = cap_idx[keep_mask[cap_idx]]
                emo_eff = emo_idx[keep_mask[emo_idx]]
                if vis_eff.numel() == 0 or cap_eff.numel() == 0 or emo_eff.numel() == 0:
                    return (args, kwargs)

                if Nv0 is None:
                    Nv0 = int(vis_eff.numel())
                if Nt0 is None:
                    Nt0 = int(cap_eff.numel())

                step_id += 1

                pos_eff = pos_idx[keep_mask[pos_idx]]
                neg_eff = neg_idx[keep_mask[neg_idx]]
                if pos_eff.numel() == 0:
                    pos_eff = pos_idx
                if neg_eff.numel() == 0:
                    neg_eff = neg_idx

                pos2vis = qwen3_attn_raw_mean_over_queries(
                    q,
                    k,
                    pos_eff,
                    vis_eff,
                    attention_mask_4d,
                    scaling,
                    chunk_q=256,
                    reduce_q="logsumexp",
                    reduce_head="mean",
                )
                neg2vis = qwen3_attn_raw_mean_over_queries(
                    q,
                    k,
                    neg_eff,
                    vis_eff,
                    attention_mask_4d,
                    scaling,
                    chunk_q=256,
                    reduce_q="logsumexp",
                    reduce_head="mean",
                )
                pos2txt = qwen3_attn_raw_mean_over_queries(
                    q,
                    k,
                    pos_eff,
                    cap_eff,
                    attention_mask_4d,
                    scaling,
                    chunk_q=256,
                    reduce_q="logsumexp",
                    reduce_head="mean",
                )
                neg2txt = qwen3_attn_raw_mean_over_queries(
                    q,
                    k,
                    neg_eff,
                    cap_eff,
                    attention_mask_4d,
                    scaling,
                    chunk_q=256,
                    reduce_q="logsumexp",
                    reduce_head="mean",
                )

                baseV = pos2vis - neg2vis
                baseT = pos2txt - neg2txt

                txt2vis = qwen3_attn_raw_mean_over_queries(
                    q,
                    k,
                    cap_eff,
                    vis_eff,
                    attention_mask_4d,
                    scaling,
                    chunk_q=256,
                    reduce_q="logsumexp",
                    reduce_head="mean",
                )
                vis2txt = qwen3_attn_raw_mean_over_queries(
                    q,
                    k,
                    vis_eff,
                    cap_eff,
                    attention_mask_4d,
                    scaling,
                    chunk_q=256,
                    reduce_q="logsumexp",
                    reduce_head="mean",
                )

                sv = _norm01(_norm01(baseV) + 1 * _norm01(txt2vis))
                st = _norm01(_norm01(baseT) + 1 * _norm01(vis2txt))

                Nv_cur = int(vis_eff.numel())
                Nt_cur = int(cap_eff.numel())

                p_vis_s = _schedule_frac(
                    step_id, n_steps, float(keep_p_vis), mode=schedule_mode
                )
                p_txt_s = _schedule_frac(
                    step_id, n_steps, float(keep_p_txt), mode=schedule_mode
                )

                K_vis = int(math.ceil(p_vis_s * float(Nv0)))
                K_txt = int(math.ceil(p_txt_s * float(Nt0)))

                if step_id >= n_steps:
                    K_vis = int(math.ceil(float(keep_p_vis) * float(Nv0)))
                    K_txt = int(math.ceil(float(keep_p_txt) * float(Nt0)))

                K_vis = max(1, min(K_vis, Nv_cur))
                K_txt = max(1, min(K_txt, Nt_cur))

                keep_vis_abs = vis_eff[torch.topk(sv, K_vis, largest=True).indices]
                keep_txt_abs = cap_eff[torch.topk(st, K_txt, largest=True).indices]

                anc_vis = vis_eff[top_p_keep_indices(sv, keep_p_vis_anc)]
                anc_txt = cap_eff[top_p_keep_indices(st, keep_p_txt_anc)]

                new_keep = keep_mask.clone()

                new_keep[vis_idx] = False
                new_keep[cap_idx] = False

                new_keep[keep_vis_abs] = True
                new_keep[keep_txt_abs] = True

                new_keep[emo_idx] = True
                new_keep[pos_idx] = True
                new_keep[neg_idx] = True

                keep_mask = new_keep
                state["keep_mask"] = keep_mask

                if dynamic_mask and ("attention_mask" in kwargs):
                    kwargs["attention_mask"] = _apply_dynamic_attention_mask(
                        kwargs["attention_mask"], keep_mask
                    )

                vis_eff2 = vis_idx[keep_mask[vis_idx]]
                cap_eff2 = cap_idx[keep_mask[cap_idx]]
                if vis_eff2.numel() == 0 or cap_eff2.numel() == 0:
                    return (args, kwargs)

                if k_pre_mean is None:
                    k_pre_mean = k.mean(dim=1).squeeze(0)
                k_pre_mean = k_pre_mean.to(torch.float32)

                ZV = k_pre_mean.index_select(0, vis_eff2)
                ZT = k_pre_mean.index_select(0, cap_eff2)

                predV = qwen3_attn_predict_from_queries(
                    q,
                    k,
                    q_pos=vis_eff2,
                    k_pos=cap_eff2,
                    attention_mask_4d=attention_mask_4d,
                    scaling=scaling,
                    z_keys=ZT,
                    chunk_q=128,
                )
                predT = qwen3_attn_predict_from_queries(
                    q,
                    k,
                    q_pos=cap_eff2,
                    k_pos=vis_eff2,
                    attention_mask_4d=attention_mask_4d,
                    scaling=scaling,
                    z_keys=ZV,
                    chunk_q=128,
                )

                errV = torch.norm(ZV - predV, dim=-1)
                errT = torch.norm(ZT - predT, dim=-1)

                err_all = torch.cat([errV, errT], dim=0).detach().float()
                temp_err = 0.25
                err_z = safe_znorm(err_all)
                err_all_n = torch.sigmoid(err_z / max(temp_err, 1e-6))
                errVn = err_all_n[: errV.numel()]
                errTn = err_all_n[errV.numel() :]

                pos_eff2 = pos_idx[keep_mask[pos_idx]]
                neg_eff2 = neg_idx[keep_mask[neg_idx]]
                pos2vis2 = qwen3_attn_mean_over_queries(
                    q, k, pos_eff2, vis_eff2, attention_mask_4d, scaling, chunk_q=256
                )
                neg2vis2 = qwen3_attn_mean_over_queries(
                    q, k, neg_eff2, vis_eff2, attention_mask_4d, scaling, chunk_q=256
                )
                pos2txt2 = qwen3_attn_mean_over_queries(
                    q, k, pos_eff2, cap_eff2, attention_mask_4d, scaling, chunk_q=256
                )
                neg2txt2 = qwen3_attn_mean_over_queries(
                    q, k, neg_eff2, cap_eff2, attention_mask_4d, scaling, chunk_q=256
                )

                baseV2 = pos2vis2 - neg2vis2
                baseT2 = pos2txt2 - neg2txt2

                gV2_raw = sigmoid_gate(baseV2, temp=1.0)
                gT2_raw = sigmoid_gate(baseT2, temp=1.0)

                gV2 = gV2_raw
                gT2 = gT2_raw

                eta = float(task_gate_eta)
                eps = float(task_gate_eps)
                gV2 = (1.0 - eta) + eta * (eps + (1.0 - eps) * gV2_raw)
                gT2 = (1.0 - eta) + eta * (eps + (1.0 - eps) * gT2_raw)

                rV = (1.0 - gV2) * (1.0 - errVn)
                rT = (1.0 - gT2) * (1.0 - errTn)

                cV = gV2 * errVn
                cT = gT2 * errTn

                biasV = float(lambda_comp) * cV - float(lambda_red) * rV
                biasT = float(lambda_comp) * cT - float(lambda_red) * rT

                bias_temp = 1.0
                biasV = torch.tanh(biasV / bias_temp)
                biasT = torch.tanh(biasT / bias_temp)

                biasV = float(delta) * biasV
                biasT = float(delta) * biasT

                scale_q = torch.ones((Q,), device=hs.device, dtype=torch.float32)
                scale_q[vis_eff2] = 1.0 + biasV
                scale_q[cap_eff2] = 1.0 + biasT

                scale_q = torch.clamp(scale_q, min=gamma_min, max=gamma_max)

                if float(prune_floor) != 1.0:
                    scale_q[~keep_mask] = float(prune_floor)

                if keep_mean and keep_mask.any():
                    scale_q = scale_q / (scale_q[keep_mask].mean() + 1e-9)

                if anc_vis is not None and anc_vis.numel() > 0:
                    av = anc_vis[keep_mask[anc_vis]]
                    if av.numel() > 0:
                        scale_q[av] = torch.clamp(
                            scale_q[av], min=float(protect_anchor_min)
                        )
                if anc_txt is not None and anc_txt.numel() > 0:
                    at = anc_txt[keep_mask[anc_txt]]
                    if at.numel() > 0:
                        scale_q[at] = torch.clamp(
                            scale_q[at], min=float(protect_anchor_min)
                        )

                if trace is not None:
                    trace.append(
                        dict(
                            layer=lid1,
                            visual=vis_eff2.cpu().tolist(),
                            text=cap_eff2.cpu().tolist(),
                            visual_budget=K_vis,
                            text_budget=K_txt,
                            visual_anchors=anc_vis[keep_mask[anc_vis]].cpu().tolist(),
                            text_anchors=anc_txt[keep_mask[anc_txt]].cpu().tolist(),
                            protected=keep_mask[torch.cat((pos_idx, neg_idx))]
                            .all()
                            .item(),
                        )
                    )

            hs_scaled = hs * scale_q.to(hs.dtype).view(1, Q, 1)

            if "hidden_states" in kwargs:
                kwargs["hidden_states"] = hs_scaled
                if args is not None and len(args) > 0:
                    args = tuple(args[1:])
                return (args, kwargs)

            if args is None:
                args = ()
            if len(args) > 0:
                new_args = (hs_scaled,) + tuple(args[1:])
            else:
                new_args = (hs_scaled,)
            return (new_args, kwargs)

        return attn_hook

    for lid in trigger_lids:
        layer = qwen_lm.model.layers[lid]
        h = layer.self_attn.register_forward_pre_hook(
            make_attn_hook(lid), with_kwargs=True
        )
        handles.append(h)

    if hard_zero:
        if hard_zero_all_layers:
            for lid in range(max(0, int(mid_start) - 1), n_layers):
                layer = qwen_lm.model.layers[lid]
                h2 = layer.register_forward_hook(make_block_out_hook(lid))
                handles.append(h2)
        else:
            for lid in trigger_lids:
                layer = qwen_lm.model.layers[lid]
                h2 = layer.register_forward_hook(make_block_out_hook(lid))
                handles.append(h2)

    return handles
