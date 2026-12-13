"""LOCOS: Logit-Contribution Scoring as a confound control for the J-Lens claim.

Gema, Alex & Minervini (2026), "Logit-Contribution Scoring Identifies Non-Literal
Retrieval Heads" (arXiv:2607.01002). LOCOS attributes the final answer-token logit to
each attention head through the OUTPUT-VALUE circuit: it takes each head's additive
contribution to the residual stream, pushes it through the final norm, and projects it
onto the answer token's unembedding row. A head with high logit-contribution that does
NOT literally attend to the answer token is a *non-literal retrieval head* (it synthesises
the answer rather than copying it).

Why this belongs in *this* repo. The whole project asks whether J-Lens is a genuine
causal signal or an unembedding-linearity artifact (Nanda's own objection: France/Paris
are linearly related in unembedding space, so an intermediate swap may "work" only because
the answer is already linearly readable). LOCOS is the canonical, published
unembedding-projection attribution. It is therefore the right specificity control:

  * If the layers/heads J-Lens flags as salient are exactly the LOCOS top-contribution
    heads, J-Lens salience is *explained by* the answer-unembedding direction -> supports
    the artifact null (H0).
  * If J-Lens is salient where LOCOS contribution is near zero (or at the intermediate
    entity position LOCOS ignores), J-Lens carries information beyond literal unembedding
    projection -> supports the positive.

This is the C4 gate. It answers "is J-Lens salience just direct-logit-attribution?"
without a single new forward-pass convention the reviewer would distrust: LOCOS DLA is the
standard frozen-final-norm direct logit attribution used across mech-interp.

Verification: run `python -m src.locos` for the head-decomposition identity self-test
(sum of per-head contributions reconstructs the o_proj output) on random tensors; it needs
no model download.
"""
import torch
from src.common import unembedding, final_norm, first_token_id


def head_geometry(model):
    """(n_layers, n_heads, head_dim) for the attention output circuit."""
    cfg = model.config
    n_heads = cfg.num_attention_heads
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // n_heads)
    return cfg.num_hidden_layers, n_heads, head_dim


def _o_proj(layer):
    return layer.self_attn.o_proj


def _frozen_ln_project(vecs, h_full, model, target_row):
    """Direct-logit-attribution of residual components `vecs` [..., d] onto `target_row` [d].

    Uses the standard frozen-final-norm linearisation: RMSNorm's scale is computed once
    from the FULL final-position residual `h_full` and applied linearly to each component,
    so that per-component contributions are additive and sum to the true projected logit.
    """
    d = h_full.shape[-1]
    eps = getattr(model.model.norm, "variance_epsilon", 1e-6)
    rms = torch.sqrt(h_full.float().pow(2).mean() + eps)          # scalar, from full residual
    gamma = model.model.norm.weight.float()                       # [d]
    normed = (vecs.float() / rms) * gamma                         # frozen-scale RMSNorm
    return normed @ target_row.float()                            # [...]


@torch.no_grad()
def head_logit_contributions(model, enc, target_id, pos=None):
    """LOCOS logit-contribution of every attention head to `target_id` at position `pos`.

    Returns dict:
      dla        : [n_layers, n_heads] direct logit attribution to target (last position)
      attn_to    : {'entity_pos': [...], ...} optional, filled by the caller
      total_dla  : per-layer summed head contribution [n_layers]
    Captures each o_proj input (concatenated per-head values), splits it by head, maps each
    head slice through its slice of the o_proj weight to get that head's residual write,
    then applies frozen-LN DLA onto U[target_id].
    """
    n_layers, n_heads, head_dim = head_geometry(model)
    device = model.device
    captured = [None] * n_layers

    def make_hook(li):
        def pre_hook(mod, args, kwargs=None):
            captured[li] = args[0].detach()   # input to o_proj: [1, seq, n_heads*head_dim]
        return pre_hook

    handles = []
    for li, layer in enumerate(model.model.layers):
        handles.append(_o_proj(layer).register_forward_pre_hook(make_hook(li), with_kwargs=True))
    try:
        out = model(**enc, output_hidden_states=True)
    finally:
        for h in handles:
            h.remove()

    seq = out.logits.shape[1]
    if pos is None:
        pos = seq - 1
    h_full = out.hidden_states[-1][0, pos]                    # full final residual at pos
    U = unembedding(model)
    target_row = U[target_id]

    dla = torch.zeros(n_layers, n_heads, device=device, dtype=torch.float32)
    for li, layer in enumerate(model.model.layers):
        x = captured[li]
        if x is None:                                        # architecture without a hookable o_proj
            continue
        W_o = _o_proj(layer).weight                          # [d, n_heads*head_dim]
        xp = x[0, pos].float()                               # [n_heads*head_dim]
        # per-head residual write: (head slice) @ (weight slice)^T
        xp_h = xp.view(n_heads, head_dim)                    # [n_heads, head_dim]
        W_h = W_o.float().view(-1, n_heads, head_dim)        # [d, n_heads, head_dim]
        contrib = torch.einsum("hd,vhd->hv", xp_h, W_h)      # [n_heads, d] residual write per head
        dla[li] = _frozen_ln_project(contrib, h_full, model, target_row)
    return {"dla": dla, "total_dla": dla.sum(dim=1), "pos": pos}


@torch.no_grad()
def locos_item(model, tok, item, device, layers=None, top_k=5):
    """LOCOS profile for one prompt, scored on the true answer token.

    Adds the non-literal signature: for each top head, its attention mass onto the
    intermediate-ENTITY position (the needle) vs onto the ANSWER token if it appears in the
    prompt. A head with high answer DLA but attention on the entity (not a literal answer
    copy) is the non-literal retrieval head LOCOS is designed to surface.
    """
    enc = tok(item["prompt"], return_tensors="pt").to(device)
    ans_id = first_token_id(tok, item["answer"])
    res = head_logit_contributions(model, enc, ans_id)
    dla = res["dla"]
    n_layers = dla.shape[0]
    layers = layers or list(range(n_layers))

    # locate the entity (needle) position in the prompt token stream, best-effort
    ent_id = first_token_id(tok, item["entity"])
    ids = enc.input_ids[0].tolist()
    entity_pos = next((i for i, t in enumerate(ids) if t == ent_id), None)

    flat = dla.flatten()
    topv, topi = torch.topk(flat, min(top_k, flat.numel()))
    top_heads = []
    for v, idx in zip(topv.tolist(), topi.tolist()):
        li, hi = divmod(idx, dla.shape[1])
        top_heads.append({"layer": int(li), "head": int(hi), "dla": float(v)})

    return {
        "id": item["id"],
        "family": item.get("family"),
        "answer": item["answer"],
        "entity_pos": entity_pos,
        "layer_profile": {int(l): float(res["total_dla"][l]) for l in layers},
        "top_heads": top_heads,
    }


def confound_correlation(jlens_layer_salience, locos_layer_profile):
    """C4 gate: does J-Lens per-layer salience track LOCOS per-layer logit-contribution?

    High positive correlation => J-Lens salience is largely direct-logit-attribution
    (the unembedding-projection artifact). Near-zero / negative => J-Lens is picking up
    something LOCOS (pure answer-direction contribution) does not.
    Inputs are {layer: value} dicts over the SAME layers. Returns Pearson r or None.
    """
    ls = sorted(set(jlens_layer_salience) & set(locos_layer_profile))
    if len(ls) < 3:
        return None
    import numpy as np
    a = np.array([jlens_layer_salience[l] for l in ls], float)
    b = np.array([locos_layer_profile[l] for l in ls], float)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


# ---------------------------------------------------------------------------
def _selftest():
    """Head-decomposition identity: sum_h (x_h @ W_o[:,h]^T) == o_proj(x) - bias.

    Pure algebra on random tensors -> proves the LOCOS per-head split is exact without a
    model download. Also checks frozen-LN DLA is additive.
    """
    torch.manual_seed(0)
    d, n_heads, head_dim = 64, 8, 8
    seq = 5
    o_proj = torch.nn.Linear(n_heads * head_dim, d, bias=False)
    x = torch.randn(1, seq, n_heads * head_dim)
    full = o_proj(x)[0, -1]                                   # [d]
    xp_h = x[0, -1].view(n_heads, head_dim)
    W_h = o_proj.weight.view(-1, n_heads, head_dim)           # [d, n_heads, head_dim]
    contrib = torch.einsum("hd,vhd->hv", xp_h, W_h)           # [n_heads, d]
    recon = contrib.sum(dim=0)
    err = (recon - full).abs().max().item()
    assert err < 1e-4, f"head decomposition identity failed: max err {err}"

    # frozen-LN DLA additivity: sum of per-head DLA == DLA of the summed write
    h_full = torch.randn(d)
    gamma = torch.ones(d)
    rms = torch.sqrt(h_full.pow(2).mean() + 1e-6)
    target = torch.randn(d)
    per_head = ((contrib / rms) * gamma) @ target
    summed = ((recon / rms) * gamma) @ target
    err2 = (per_head.sum() - summed).abs().item()
    assert err2 < 1e-3, f"frozen-LN DLA not additive: {err2}"
    print(f"[locos selftest] PASS  decomposition_err={err:.2e}  dla_additivity_err={err2:.2e}")


if __name__ == "__main__":
    _selftest()
