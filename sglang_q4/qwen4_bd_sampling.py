# Copyright 2026 Metask Lab.
# SPDX-License-Identifier: Apache-2.0

from typing import NamedTuple

class K4LikeVerifyResult(NamedTuple):
    accept_lens: object
    num_accepted_drafts: object
    accept_index: object
    next_token_ids: object

def _rows(value, ref, dtype):
    import torch
    return torch.as_tensor(value, device=ref.device, dtype=dtype).reshape(-1).expand(ref.size(0))

def compute_penalized_target_probs_step(logits_2d, seen_mask, presence_penalty,
                                        repetition_penalty, temperature, top_p, top_k=-1,
                                        mask_token_id=248070, apply_mask_token_ban=False):
    import torch
    x = logits_2d.float().clone()
    if x.ndim != 2 or seen_mask.shape != x.shape:
        raise ValueError("invalid logits or seen-mask shape")
    if apply_mask_token_ban and 0 <= mask_token_id < x.size(1):
        x[:, mask_token_id] = -torch.inf
    pres, rep, temp, nucleus = [
        _rows(v, x, torch.float32)[:, None]
        for v in (presence_penalty, repetition_penalty, temperature, top_p)
    ]
    if not ((rep > 0) & torch.isfinite(rep) & torch.isfinite(pres) &
            torch.isfinite(temp) & (nucleus >= 0) & (nucleus <= 1)).all():
        raise ValueError("invalid sampling parameters")
    penalized = x - pres
    x = torch.where(seen_mask.bool(), torch.where(penalized > 0, penalized / rep,
                                                   penalized * rep), x)
    peak = x.amax(1, keepdim=True)
    if not torch.isfinite(peak).all():
        raise ValueError("empty or nonfinite target support")
    greedy = temp <= 1e-6
    ordered, ids = ((x - peak) / torch.where(greedy, 1., temp)).sort(
        dim=1, descending=True, stable=True)
    k = _rows(top_k, x, torch.long)[:, None]
    ranks = torch.arange(x.size(1), device=x.device)
    p = ordered.masked_fill((k > 0) & (ranks >= k), -torch.inf).softmax(1)
    before = torch.nn.functional.pad(p.double().cumsum(1)[:, :-1], (1, 0))
    p = p.masked_fill((nucleus > 0) & (nucleus < 1) & (before >= nucleus), 0)
    p = torch.where(greedy, (ranks == 0).float(), p / p.sum(1, keepdim=True))
    return torch.zeros_like(p).scatter_(1, ids, p)

def _draw(p, u):
    import torch
    cdf = p.double().cumsum(1)
    if (cdf[:, -1] <= 0).any():
        raise ValueError("empty residual")
    threshold = (u.double() * cdf[:, -1]).minimum(torch.nextafter(
        cdf[:, -1].contiguous(), torch.zeros_like(u, dtype=torch.float64)))
    return torch.searchsorted(cdf, threshold[:, None].contiguous(), right=True)[:, 0]

def verify_block_point_mass_unbiased(target_logits_3d, draft_ids_2d, *, seen_mask,
                                     presence_penalty, repetition_penalty, temperatures,
                                     top_ps, top_ks=None, mask_token_id=248070,
                                     apply_mask_token_ban=False, eos_ids=None,
                                     max_new_tokens_remaining=None, rng=None,
                                     u_accept=None, u_residual=None):
    import torch
    x = target_logits_3d
    b, w, v = x.shape
    if not w or draft_ids_2d.shape != (b, w) or seen_mask.shape != (b, v):
        raise ValueError("invalid verify block")
    def uniforms(u, width):
        if u is None:
            return torch.rand((b, width), device=x.device, generator=rng)
        if u.shape != (b, width) or not ((u >= 0) & (u < 1)).all():
            raise ValueError("invalid explicit uniforms")
        return u.to(x.device)

    ua, ur = uniforms(u_accept, w-1), uniforms(u_residual, w)
    seen = seen_mask.clone()
    rows = torch.arange(b, device=x.device)
    tokens = torch.zeros_like(draft_ids_2d, dtype=torch.long)
    index = torch.full_like(tokens, -1)
    lens = torch.zeros(b, device=x.device, dtype=torch.int32)
    count = torch.zeros_like(lens)
    params = [_rows(y, x, torch.float32) for y in
              (presence_penalty, repetition_penalty, temperatures, top_ps)]
    ks = _rows(-1 if top_ks is None else top_ks, x, torch.long)
    cap = _rows(0 if max_new_tokens_remaining is None else max_new_tokens_remaining, x, torch.long)
    eos_2d = None if eos_ids is None else torch.as_tensor(eos_ids, device=x.device).reshape(b, -1)
    for r in range(w):
        if rows.numel() == 0:
            break
        p = compute_penalized_target_probs_step(x[rows, r], seen[rows],
                *(y[rows] for y in params), ks[rows], mask_token_id, apply_mask_token_ban)
        if r == w-1:
            tok = _draw(p, ur[rows, r])
            keep = torch.zeros_like(tok, dtype=torch.bool)
        else:
            prop = draft_ids_2d[rows, r+1].long()
            alpha = p.gather(1, prop[:, None])[:, 0]
            keep = (alpha == 1) | (ua[rows, r] < alpha)
            count[rows] += keep.int()
            tok = prop.clone()
            reject = ~keep
            if reject.any():
                residual = p[reject].scatter_(1, prop[reject, None], 0.)
                tok[reject] = _draw(residual, ur[rows[reject], r])
        tokens[rows, r] = tok
        index[rows, r] = rows * w + r
        lens[rows] = r + 1
        seen[rows, tok] = True
        keep &= (cap[rows] <= 0) | (r+1 < cap[rows])
        if eos_2d is not None:
            keep &= ~(tok[:, None] == eos_2d[rows]).any(1)
        rows = rows[keep]
    return K4LikeVerifyResult(lens, count, index, tokens)

def supports_residual_sampling(batch):
    if bool(getattr(batch, "has_grammar", False)):
        return False
    si = getattr(batch, "sampling_info", None)
    if any(getattr(si,k,None) is not None for k in ("logit_bias","grammar_mask")):
        return False
    if any(g is not None for g in (getattr(si,"grammars",None) or ())):
        return False
    if getattr(si,"has_watermark_candidates",False) or getattr(si,"has_custom_logit_processor",False):
        return False
    stochastic = False
    for req in getattr(batch, "reqs", ()) or ():
        if getattr(req, "grammar", None) is not None:
            return False
        sp = getattr(req, "sampling_params", None)
        if sp is None:
            return False
        if getattr(sp, "grammar", None) is not None:
            return False
        if any(getattr(obj,k,None) for obj in (req,sp) for k in
               ("frequency_penalty","min_new_tokens","logit_bias","grammar","custom_logit_processor","watermark")):
            return False
        if getattr(sp, "min_p", 0) or getattr(sp, "top_p", 1.) <= 0:
            return False
        stochastic |= getattr(sp, "temperature", 0) >= 1e-6 and getattr(sp, "top_k", -1) != 1
    return stochastic

def verify_block_leviathan_chen_unbiased(target_logits_3d, draft_ids_2d,
                                     draft_cand_ids_3d=None, draft_cand_probs_3d=None, *, seen_mask,
                                     presence_penalty, repetition_penalty, temperatures,
                                     top_ps, top_ks=None, mask_token_id=248070,
                                     apply_mask_token_ban=False, eos_ids=None,
                                     max_new_tokens_remaining=None, rng=None,
                                     u_accept=None, u_residual=None):
    import torch
    if draft_cand_ids_3d is None and draft_cand_probs_3d is None:
        return verify_block_point_mass_unbiased(
            target_logits_3d, draft_ids_2d, seen_mask=seen_mask, presence_penalty=presence_penalty,
            repetition_penalty=repetition_penalty, temperatures=temperatures, top_ps=top_ps,
            top_ks=top_ks, mask_token_id=mask_token_id, apply_mask_token_ban=apply_mask_token_ban,
            eos_ids=eos_ids, max_new_tokens_remaining=max_new_tokens_remaining, rng=rng,
            u_accept=u_accept, u_residual=u_residual)
    ids, probs = draft_cand_ids_3d, draft_cand_probs_3d
    x = target_logits_3d
    b, w, v = x.shape
    if not w or draft_ids_2d.shape != (b, w) or seen_mask.shape != (b, v):
        raise ValueError("invalid verify block")
    if (ids is None or probs is None or ids.ndim != 3 or ids.shape != probs.shape
            or ids.size(0) != b or ids.size(1) not in (w-1, w) or not ids.size(2)
            or ids.is_floating_point()):
        raise ValueError("invalid sparse proposal shape or IDs")
    if ids.size(1) == w:
        ids, probs = ids[:, 1:], probs[:, 1:]

    def uniforms(u, width):
        if u is None:
            return torch.rand((b, width), device=x.device, generator=rng, dtype=torch.float64)
        if u.shape != (b, width) or not ((u >= 0) & (u < 1)).all():
            raise ValueError("invalid explicit uniforms")
        return u.to(x.device)

    ua, ur = uniforms(u_accept, w-1), uniforms(u_residual, w)
    seen = seen_mask.clone()
    rows = torch.arange(b, device=x.device)
    tokens = torch.zeros_like(draft_ids_2d, dtype=torch.long)
    index = torch.full_like(tokens, -1)
    lens = torch.zeros(b, device=x.device, dtype=torch.int32)
    count = torch.zeros_like(lens)
    params = [_rows(y, x, torch.float32) for y in
              (presence_penalty, repetition_penalty, temperatures, top_ps)]
    ks = _rows(-1 if top_ks is None else top_ks, x, torch.long)
    cap = _rows(0 if max_new_tokens_remaining is None else max_new_tokens_remaining, x, torch.long)
    eos_2d = None if eos_ids is None else torch.as_tensor(eos_ids, device=x.device).reshape(b, -1)
    for r in range(w):
        if rows.numel() == 0:
            break
        p = compute_penalized_target_probs_step(x[rows, r], seen[rows],
                *(y[rows] for y in params), ks[rows], mask_token_id, apply_mask_token_ban)
        if r == w-1:
            tok = _draw(p, ur[rows, r])
            keep = torch.zeros_like(tok, dtype=torch.bool)
        else:
            prop = draft_ids_2d[rows, r+1].long()
            c_ids, c_probs = ids[rows, r].long(), probs[rows, r].double()
            if not bool(((c_ids >= 0) & (c_ids < v) & (c_probs >= 0)).all()
                        & ((c_probs.sum(1) - 1).abs() <= 1e-3).all()):
                raise ValueError("invalid sparse proposal support or mass")
            r_d = (c_probs * (c_ids == prop[:, None]).double()).sum(1)
            if not bool((r_d > 0).all()):
                raise ValueError("draft token has zero proposal mass")
            p_d = p.gather(1, prop[:, None])[:, 0].double()
            alpha = (p_d / r_d).clamp(0., 1.)
            keep = (alpha >= 1. - 1e-12) | (ua[rows, r].double() < alpha)
            count[rows] += keep.int()
            tok = prop.clone()
            reject = ~keep
            if reject.any():
                res = p[reject].double().clone()
                res.scatter_add_(1, c_ids[reject], -c_probs[reject])
                res.clamp_min_(0.)
                empty = res.sum(1) <= 1e-15
                if empty.any():
                    res[empty] = p[reject][empty].double()
                tok[reject] = _draw(res, ur[rows[reject], r])
        tokens[rows, r] = tok
        index[rows, r] = rows * w + r
        lens[rows] = r + 1
        seen[rows, tok] = True
        keep &= (cap[rows] <= 0) | (r+1 < cap[rows])
        if eos_2d is not None:
            keep &= ~(tok[:, None] == eos_2d[rows]).any(1)
        rows = rows[keep]
    return K4LikeVerifyResult(lens, count, index, tokens)

DEFAULT_QWEN4_DRAFT_TOPK = 20
DEFAULT_QWEN36_DRAFT_TOPK = 20
DEFAULT_QWEN4_TD_SCHEDULE: tuple[float, ...] = (
    0.8511, 0.8213, 0.7825, 0.7320, 0.6740, 0.6207, 0.5780, 0.5469,
    0.5255, 0.5122, 0.5032, 0.4936, 0.4839, 0.4734, 0.4628,
)
DEFAULT_QWEN36_TD_SCHEDULE: tuple[float, ...] = (
    0.5665, 0.3362, 0.1995, 0.1184, 0.0703, 0.0417, 0.0248, 0.0147,
    0.0087, 0.0067, 0.0067, 0.0067, 0.0067, 0.0067, 0.0067,
)

def resolve_draft_topk(env_key="QWEN4_DRAFT_TOPK", default=None):
    import os
    if default is None:
        default = DEFAULT_QWEN36_DRAFT_TOPK if env_key == "CLOVER_P2_DRAFT_TOPK" else DEFAULT_QWEN4_DRAFT_TOPK
    k = int(os.getenv(env_key, default))
    if k < 1:
        raise ValueError("draft top-k must be positive")
    return k

def resolve_td_schedule(base_schedule=DEFAULT_QWEN4_TD_SCHEDULE, env_key=None, num_slots=15):
    import math
    import os
    raw = os.getenv(env_key) if env_key else None
    values = tuple(map(float, raw.split(",") if raw is not None else base_schedule))
    if num_slots < 1 or not values or any(not math.isfinite(t) or t < 0 for t in values):
        raise ValueError("invalid draft temperature schedule")
    return (values + (values[-1],) * num_slots)[:num_slots]

def build_batch_slot_temperatures(target_temperatures, top_ks=None, *, num_slots=15,
                                  base_schedule=DEFAULT_QWEN4_TD_SCHEDULE, env_key=None, device=None):
    import torch
    t = torch.as_tensor(target_temperatures, device=device, dtype=torch.float32).reshape(-1, 1)
    greedy = t <= 1e-5
    if top_ks is not None:
        if isinstance(top_ks, (list, tuple)):
            top_ks = [-1 if k is None else k for k in top_ks]
        greedy = greedy | (_rows(top_ks, t, torch.long)[:, None] == 1)
    sched = t.new_tensor(resolve_td_schedule(base_schedule, env_key, num_slots))
    return torch.where(greedy, 0., sched * (t / .6))

def sample_sparse_proposal_step(cand_ids_2d, cand_scores_2d, slot_td_1d, u_1d):
    import torch
    scores = cand_scores_2d.float()
    if scores.ndim != 2 or scores.shape != cand_ids_2d.shape or not scores.size(1):
        raise ValueError("invalid candidate shape")
    td = slot_td_1d.float().reshape(-1, 1)
    peak = scores.amax(-1, keepdim=True)
    valid = torch.isfinite(peak).all() & torch.isfinite(td).all()
    if scores.is_cuda:
        torch._assert_async(valid, "empty or nonfinite proposal support")
    elif not valid:
        raise ValueError("empty or nonfinite proposal support")
    greedy = td <= 1e-5
    hard = torch.zeros_like(scores).scatter_(1, scores.argmax(-1, keepdim=True), 1.)
    soft = ((scores - peak) / torch.where(greedy, 1., td)).softmax(-1)
    soft = soft.masked_fill(soft < 1e-12, 0.)
    probs = torch.where(greedy, hard, soft / soft.sum(-1, keepdim=True))
    u = u_1d.reshape(-1)
    if scores.is_cuda:
        cdf = probs.double().cumsum(1)
        total = cdf[:, -1].contiguous()
        threshold = (u.double() * total).minimum(torch.nextafter(total, torch.zeros_like(total)))
        chosen = torch.searchsorted(cdf, threshold[:, None].contiguous(), right=True)[:, 0]
    else:
        chosen = _draw(probs, u)
    chosen = torch.where(probs.gather(1, chosen[:, None])[:, 0] > 0, chosen, probs.argmax(-1))
    return cand_ids_2d.gather(1, chosen[:, None])[:, 0], probs

def sample_parallel_block_proposals(slot_logits_3d, *, k_d, slot_td_2d, draft_u_2d,
                                    special_token_ids=(), anchor_ids_1d=None):
    import torch
    b, slots, vocab = slot_logits_3d.shape
    if not slots or not 0 < k_d <= vocab:
        raise ValueError("invalid proposal dimensions")
    scores, ids = slot_logits_3d.topk(k_d, dim=-1)
    used = {i: (anchor_ids_1d.reshape(b) == i if anchor_ids_1d is not None else
                torch.zeros(b, device=ids.device, dtype=torch.bool)) for i in special_token_ids}
    drafts, probs = [], []
    for j in range(slots):
        c, x = ids[:, j], scores[:, j]
        for i, flag in used.items():
            masked = x.masked_fill(flag[:, None] & (c == i), -torch.inf)
            x = torch.where(torch.isfinite(masked).any(-1, keepdim=True), masked, x)
        d, q = sample_sparse_proposal_step(c, x, slot_td_2d[:, j], draft_u_2d[:, j])
        drafts.append(d)
        probs.append(q)
        for i in used:
            used[i] = used[i] | (d == i)
    return torch.stack(drafts, 1), ids, torch.stack(probs, 1)
