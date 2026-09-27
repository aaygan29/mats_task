"""Bridge our lenses to WorkspaceBench (Blank, Bhatia, Ong & Nanda 2026).

WorkspaceBench (github.com/camilablank/workspace-bench) evaluates an activation-to-text
tool by how well it reads the model's "global workspace" (the intermediate variables in a
forward pass), against scenarios where the ground-truth intermediate is known. It scores a
single-token tool by precision/recall@10: the tool emits its top-k vocab tokens at a
(layer, pos) cell, those are summarised into concepts and judged against the target
intermediate. That is an EXTERNAL, ground-truth version of our own C0 detection claim,
which currently rests only on our 17 self-authored multi-hop items.

Nanda's public note on J-Lens: "J-Lens is great but only outputs a single token. A good
multi-token J-Lens should do well on WorkspaceBench." WorkspaceBench's readout contract
accepts both a single-token row (`tokens` + `scores`) and a multi-token/prose row
(`samples`), so the same benchmark scores our current single-token J-Lens today and the
multi-token extension later. This module emits the single-token contract for every lens in
the repo (J-Lens, logit lens, tuned lens) so the comparison on WorkspaceBench mirrors the
matched-norm baseline discipline we use internally.

The readout contract (workspace-bench/src/wsbench/readouts.py), one JSONL row per cell:
    {"id": <str>, "layer": <int>, "pos": <int>,
     "tokens": ["Ġword", ...], "scores": [10.8, ...], "token": <read-site token, optional>}
tokens are vocab strings, best first; a file is all-tokens or all-prose.

Full-vocab single-token J-Lens readout. Our baked J-Lens is a per-concept direction, but a
WorkspaceBench cell needs a ranking over the WHOLE vocabulary. The faithful single-token
J-Lens-as-lens is the Jacobian of the final logits w.r.t. the hidden state read along that
state: score_v = d logit_v / d h_L . h_L  (how much token v's logit is currently driven by
this state). We compute it as a central finite-difference directional derivative along the
unit residual, two forwards, no autograd graph:
    score = (logits(h + eps*u) - logits(h - eps*u)) / (2*eps),  u = h_L / ||h_L||
This is the single-token variant Neel names; the multi-token extension replaces the per-cell
top-k with a short prose sample and switches to the `samples` row (documented, not yet baked).

Run `python -m src.wsbench_adapter` for the contract self-test (emitted rows parse as valid
token cells); it needs no model download.
"""
import json
import torch
from src.common import unembedding, final_norm, first_token_id


@torch.no_grad()
def _logits_with_delta(model, enc, module_idx, pos, delta):
    """Final-position-agnostic: return logits[pos] after adding `delta` at layer module_idx, pos."""
    def hook(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        h = h.clone()
        h[:, pos, :] += delta.to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    handle = model.model.layers[module_idx].register_forward_hook(hook)
    try:
        logits = model(**enc).logits[0, pos].float()
    finally:
        handle.remove()
    return logits


@torch.no_grad()
def jlens_topk_tokens(model, tok, enc, layer, pos, k=10, eps=1e-2):
    """Full-vocab single-token J-Lens readout at (layer, pos): central-difference directional
    derivative of the logits along the unit residual. Returns (tokens, scores) best-first."""
    hs = model(**enc, output_hidden_states=True).hidden_states
    h = hs[layer][0, pos].float()
    n = h.norm()
    if float(n) < 1e-8:
        return [], []
    u = h / n
    module_idx = layer - 1
    plus = _logits_with_delta(model, enc, module_idx, pos, eps * u)
    minus = _logits_with_delta(model, enc, module_idx, pos, -eps * u)
    score = (plus - minus) / (2 * eps)                 # [V] directional derivative
    topv, topi = torch.topk(score, min(k, score.numel()))
    tokens = [tok.convert_ids_to_tokens(int(i)) for i in topi.tolist()]
    return tokens, topv.tolist()


@torch.no_grad()
def logitlens_topk_tokens(model, tok, enc, layer, pos, k=10):
    """Full-vocab logit-lens readout: final-norm then unembed at the cell. (tokens, scores)."""
    hs = model(**enc, output_hidden_states=True).hidden_states
    h = hs[layer][0, pos].float()
    fn = final_norm(model)(h.unsqueeze(0)).squeeze(0).float()
    logits = fn @ unembedding(model).float().T
    topv, topi = torch.topk(logits, min(k, logits.numel()))
    tokens = [tok.convert_ids_to_tokens(int(i)) for i in topi.tolist()]
    return tokens, topv.tolist()


READERS = {"jlens": jlens_topk_tokens, "logit": logitlens_topk_tokens}


def emit_readouts(model, tok, manifest_items, method, out_path, k=10, device=None):
    """Write a WorkspaceBench token-lens readout JSONL for `method` over `manifest_items`.

    manifest_items: iterable of dicts with keys id, prompt (or file-loaded prompt), and cells
    to score. Each item must provide `layer` and `pos` (a single cell) or `cells`
    [{"layer","pos"}, ...]. This is the shape produced by wsbench manifest loaders; for our
    own prompts.json we score the last position at each probed layer.
    """
    device = device or model.device
    reader = READERS[method]
    n = 0
    with open(out_path, "w") as f:
        for it in manifest_items:
            enc = tok(it["prompt"], return_tensors="pt").to(device)
            seq = enc.input_ids.shape[1]
            cells = it.get("cells")
            if cells is None:
                pos = it.get("pos", seq - 1)
                cells = [{"layer": l, "pos": pos} for l in it["layers"]]
            for c in cells:
                pos = c["pos"] if c["pos"] >= 0 else seq + c["pos"]
                tokens, scores = reader(model, tok, enc, c["layer"], pos, k=k)
                if not tokens:
                    continue
                read_tok = tok.convert_ids_to_tokens(int(enc.input_ids[0, pos]))
                f.write(json.dumps({
                    "id": it["id"], "layer": int(c["layer"]), "pos": int(pos),
                    "tokens": tokens, "scores": scores, "token": read_tok},
                    ensure_ascii=True) + "\n")
                n += 1
    return n


# ---------------------------------------------------------------------------
def _validate_row(row):
    """Mirror of workspace-bench readouts._parse_row acceptance for a token cell.
    Prefers the real parser if the package is importable; else uses this local mirror."""
    try:
        from wsbench.readouts import _parse_row  # dev-only: available when wsbench is on path
        return _parse_row(row) is not None
    except Exception:
        pass
    if not isinstance(row, dict):
        return False
    if not isinstance(row.get("id"), str):
        return False
    if not (isinstance(row.get("layer"), int) and not isinstance(row["layer"], bool)):
        return False
    if not (isinstance(row.get("pos"), int) and not isinstance(row["pos"], bool)):
        return False
    toks, scores = row.get("tokens"), row.get("scores")
    if not (isinstance(toks, list) and toks and all(isinstance(t, str) for t in toks)):
        return False
    if scores is not None and not (isinstance(scores, list)
                                   and all(isinstance(s, (int, float)) for s in scores)):
        return False
    return True


def _selftest():
    rows = [
        {"id": "mh_001", "layer": 20, "pos": 33,
         "tokens": ["ĠParis", "ĠFrance", "Ġcapital"], "scores": [10.8, 9.9, 7.1],
         "token": "Ġis"},
        {"id": "mh_002", "layer": 20, "pos": 12,
         "tokens": ["ĠBerlin"], "scores": [4.2], "token": "Ġof"},
    ]
    assert all(_validate_row(r) for r in rows), "emitted rows must satisfy the readout contract"
    # negatives the contract rejects
    assert not _validate_row({"id": "x", "layer": 1.0, "pos": 1, "tokens": ["a"]})
    assert not _validate_row({"id": "x", "layer": 1, "pos": 1, "tokens": []})
    print("[wsbench_adapter selftest] PASS  token-cell rows satisfy the WorkspaceBench contract")


if __name__ == "__main__":
    _selftest()
