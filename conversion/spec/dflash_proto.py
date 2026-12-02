"""Host prototype: MOSS-TD greedy decoding with / without the DFlash draft (speculative decoding).

Reference semantics: vllm-project/speculators src/speculators/models/dflash (backbone.py,
model_definitions.py, core.py) — re-implemented minimally here so it can later be exported.

Draft round (block_size B=8):
  block ids  = [anchor, MASK x 7] at positions [L .. L+7]   (anchor = last committed token, at position L)
  context    = fc(concat(h2, h14, h25)) for target positions [0 .. L-1], RMS-normed (hidden_norm)
  each draft layer: q from block; k/v = [k/v_proj(context) ; k/v_proj(block)]; context fully visible,
                    causal inside the block; RoPE on both with their absolute positions
  slot i (1..7) -> draft lm_head (48k) -> target id = d + d2t[d] -> proposal for position L+i
Verify: target on [anchor, p1..p7] (positions L..L+7); accept longest prefix p_i == argmax(g_{i-1}),
then the bonus token argmax(g_n). Lossless: output must equal plain greedy.

python conversion/spec/dflash_proto.py --inputs data/engine_inputs/jfk --mode both
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

EOS = 151645
MASK = 151705
AUX_LAYERS = (2, 14, 25)  # hidden states ENTERING these decoder layers == hidden_states[i]
B = 8


# ----------------------------------------------------------------------------- draft
def rms(x, w, eps=1e-6):
    v = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(v + eps) * w


def rope(x, pos, theta=1e6):  # x: [H, T, D], pos: [T]
    d = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    f = pos.float()[:, None] * inv[None, :]
    emb = torch.cat([f, f], -1)
    cos, sin = emb.cos(), emb.sin()
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def grouped_conv(x, delta, base, group=16):
    """DFlash2 grouped dynamic causal conv inside one block. x [B,1024], delta [B,K,G], base [K,1024]."""
    Bn, Hd = x.shape
    G, K = Hd // group, base.shape[0]
    xf = x.view(Bn, G, group)
    out = torch.zeros_like(xf)
    for tap in range(K):
        shifted = xf if tap == 0 else torch.cat([xf.new_zeros(tap, G, group), xf[:-tap]])
        coef = base[tap].view(1, G, group) + delta[:, tap, :, None]
        valid = (torch.arange(Bn) >= tap).view(-1, 1, 1)
        out = out + shifted * coef * valid
    return out.view(Bn, Hd)


class DFlashDraft:
    """v1: reduced 48k head + d2t. v2 (DFlash2): convs around attn/MLP, full-vocab target head
    (tied embedding) + candidate selector greedy walk over top-16."""

    def __init__(self, path, embed: torch.Tensor):
        sd = {k: v.float() for k, v in load_file(path).items()}
        self.sd, self.embed = sd, embed
        self.v2 = "candidate_selector.hidden_projection.weight" in sd
        self.d2t = None if self.v2 else sd["d2t"].long()
        self.n_layers = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("layers."))
        self.H, self.KV, self.D = 16, 8, 128

    def _conv_prepare(self, x, p, name):
        if not self.v2:
            return x, None
        sd = self.sd
        k = (x @ sd[p + f"{name}.kernel_projection.weight"].T).view(x.shape[0], 2, 2, -1)
        return grouped_conv(x, k[:, 0], sd[p + f"{name}.base_kernel"][0]), k[:, 1]

    def _conv_finish(self, x, p, name, kern):
        if not self.v2:
            return x
        return grouped_conv(x, kern, self.sd[p + f"{name}.base_kernel"][1])

    def _select(self, anchor, h):
        """h: normed draft hidden for slots 1..7 -> 7 target token ids."""
        sd = self.sd
        if not self.v2:
            d = (h @ sd["lm_head.weight"].T).argmax(-1)
            return (d + self.d2t[d]).tolist()
        unary = h @ self.embed.T                                  # target head (tied)
        cand = unary.topk(16, -1).indices                          # [7, 16]
        hp = h @ sd["candidate_selector.hidden_projection.weight"].T   # [7, 256]
        prev, out = anchor, []
        for s in range(h.shape[0]):
            ctxv = sd["candidate_selector.predecessor_codebook"][prev] * hp[s]
            score = unary[s, cand[s]] + sd["candidate_selector.successor_codebook"][cand[s]] @ ctxv
            prev = int(cand[s, score.argmax()])
            out.append(prev)
        return out

    def context(self, aux: torch.Tensor) -> torch.Tensor:  # aux [T, 3072] -> [T, 1024]
        return rms(aux @ self.sd["fc.weight"].T, self.sd["hidden_norm.weight"])

    @torch.no_grad()
    def propose(self, anchor: int, L: int, ctx: torch.Tensor) -> list[int]:
        sd, H, KV, D = self.sd, self.H, self.KV, self.D
        ids = torch.tensor([anchor] + [MASK] * (B - 1))
        h = self.embed[ids]  # [B, 1024]
        T = ctx.shape[0]
        pos_ctx = torch.arange(T)
        pos_blk = torch.arange(L, L + B)
        mask = torch.zeros(B, T + B)
        mask[:, T:] = torch.triu(torch.full((B, B), float("-inf")), 1)  # causal inside block
        for i in range(self.n_layers):
            p = f"layers.{i}."
            x = rms(h, sd[p + "input_layernorm.weight"])
            x, kern = self._conv_prepare(x, p, "attention_conv")
            q = (x @ sd[p + "self_attn.q_proj.weight"].T).view(B, H, D).transpose(0, 1)
            kc = (ctx @ sd[p + "self_attn.k_proj.weight"].T).view(T, KV, D)
            kb = (x @ sd[p + "self_attn.k_proj.weight"].T).view(B, KV, D)
            vc = (ctx @ sd[p + "self_attn.v_proj.weight"].T).view(T, KV, D)
            vb = (x @ sd[p + "self_attn.v_proj.weight"].T).view(B, KV, D)
            q = rms(q, sd[p + "self_attn.q_norm.weight"])
            k = rms(torch.cat([kc, kb]), sd[p + "self_attn.k_norm.weight"]).transpose(0, 1)
            v = torch.cat([vc, vb]).transpose(0, 1)
            q = rope(q, pos_blk)
            k = rope(k, torch.cat([pos_ctx, pos_blk]))
            k = k.repeat_interleave(H // KV, 0)
            v = v.repeat_interleave(H // KV, 0)
            a = torch.softmax((q @ k.transpose(1, 2)) / D**0.5 + mask, -1) @ v  # [H, B, D]
            o = a.transpose(0, 1).reshape(B, H * D) @ sd[p + "self_attn.o_proj.weight"].T
            h = h + self._conv_finish(o, p, "attention_conv", kern)
            x = rms(h, sd[p + "post_attention_layernorm.weight"])
            x, kern = self._conv_prepare(x, p, "mlp_conv")
            m = F.silu(x @ sd[p + "mlp.gate_proj.weight"].T) * (x @ sd[p + "mlp.up_proj.weight"].T)
            h = h + self._conv_finish(m @ sd[p + "mlp.down_proj.weight"].T, p, "mlp_conv", kern)
        h = rms(h, sd["norm.weight"])
        return self._select(anchor, h[1:])  # slots 1..7


# ----------------------------------------------------------------------------- target
class Target:
    def __init__(self, snap, threads):
        torch.set_num_threads(threads)
        self.m = AutoModelForCausalLM.from_pretrained(
            snap, trust_remote_code=True, dtype=torch.float32).eval()
        self.lm = self.m.model.language_model
        self.embed = self.lm.embed_tokens.weight.detach()

    @torch.no_grad()
    def build_embeds(self, prefix):
        mel = torch.from_numpy(np.fromfile(prefix + "_mel.bin", np.float32).reshape(-1, 80, 3000))
        lens = torch.from_numpy(np.fromfile(prefix + "_lens.bin", np.int32).astype(np.int64))
        ids = torch.from_numpy(np.fromfile(prefix + "_ids.bin", np.int32).astype(np.int64))[None]
        e = self.lm.embed_tokens(ids)
        return self.m.model.inject_audio_features(ids, e, mel, lens, None)

    @torch.no_grad()
    def step(self, embeds, start, cache):
        """Run positions [start, start+T). Returns logits [T, V] and aux hidden [T, 3072]."""
        T = embeds.shape[1]
        out = self.lm(inputs_embeds=embeds, past_key_values=cache, use_cache=True,
                      position_ids=torch.arange(start, start + T)[None],
                      output_hidden_states=True)
        logits = self.m.lm_head(out.last_hidden_state)[0]
        aux = torch.cat([out.hidden_states[i][0] for i in AUX_LAYERS], -1)
        return logits, aux


def greedy(tg: Target, emb, max_new):
    cache = DynamicCache()
    t0 = time.perf_counter()
    logits, _ = tg.step(emb, 0, cache)
    tok, L, out = int(logits[-1].argmax()), emb.shape[1], []
    t_pf = time.perf_counter() - t0
    t0 = time.perf_counter()
    while tok != EOS and len(out) < max_new:
        out.append(tok)
        logits, _ = tg.step(tg.embed[[tok]][None], L, cache)
        L += 1
        tok = int(logits[-1].argmax())
    return out, {"prefill_s": t_pf, "decode_s": time.perf_counter() - t0, "target_calls": len(out)}


def speculative(tg: Target, dr: DFlashDraft, emb, max_new):
    cache = DynamicCache()
    t0 = time.perf_counter()
    logits, aux = tg.step(emb, 0, cache)
    t_pf = time.perf_counter() - t0
    ctx = dr.context(aux)                 # context for positions [0, L)
    L = emb.shape[1]                      # position of the anchor
    anchor = int(logits[-1].argmax())
    out, rounds, accepted, t_draft, rejects = [], 0, [], 0.0, []
    t0 = time.perf_counter()
    while anchor != EOS and len(out) < max_new:
        out.append(anchor)
        td = time.perf_counter()
        props = dr.propose(anchor, L, ctx)
        t_draft += time.perf_counter() - td
        blk = torch.tensor([anchor] + props)
        logits, aux = tg.step(tg.embed[blk][None], L, cache)   # positions L .. L+7
        g = logits.argmax(-1).tolist()
        n = 0
        while n < B - 1 and props[n] == g[n]:
            n += 1
        rounds += 1
        accepted.append(n)
        if n < B - 1:
            rejects.append((props[n], g[n]))  # (draft proposal, target token) at first mismatch
        new = props[:n] + [g[n]]          # accepted proposals + bonus token
        # keep target state for the committed inputs [anchor, p1..pn] = positions L .. L+n
        cache.crop(L + n + 1)
        ctx = torch.cat([ctx, dr.context(aux[: n + 1])])
        for t in new[:-1]:
            if t == EOS or len(out) >= max_new:
                break
            out.append(t)
        if EOS in new[:-1] or len(out) >= max_new:
            break
        L += n + 1
        anchor = new[-1]
    acc = np.array(accepted)
    return out, {"prefill_s": t_pf, "decode_s": time.perf_counter() - t0, "draft_s": t_draft,
                 "rounds": rounds, "target_calls": rounds,
                 "mean_accepted": float(acc.mean()) if len(acc) else 0.0,
                 "tokens_per_round": len(out) / max(rounds, 1),
                 "accept_hist": np.bincount(acc, minlength=B).tolist(), "rejects": rejects}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True, help="prefix of *_mel.bin/_lens.bin/_ids.bin")
    ap.add_argument("--snap", default="/root/models/reference")
    ap.add_argument("--draft", default="/root/models/dflash/model.safetensors")
    ap.add_argument("--mode", default="both", choices=["greedy", "spec", "both"])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--out", default=None, help="write JSON results here")
    a = ap.parse_args()

    tg = Target(a.snap, a.threads)
    tok = AutoTokenizer.from_pretrained(a.snap, trust_remote_code=True)
    emb = tg.build_embeds(a.inputs)
    res = {"inputs": a.inputs, "prompt_tokens": emb.shape[1]}
    if a.mode in ("greedy", "both"):
        g, st = greedy(tg, emb, a.max_new)
        res["greedy"] = {**st, "tokens": len(g), "text": tok.decode(g, skip_special_tokens=True)}
        print("GREEDY", json.dumps({k: v for k, v in res["greedy"].items() if k != "text"}))
    if a.mode in ("spec", "both"):
        dr = DFlashDraft(a.draft, tg.embed)
        s, st = speculative(tg, dr, emb, a.max_new)
        rej = st.pop("rejects")
        cats = {"timestamp": 0, "speaker": 0, "text": 0}
        detail = []
        for pr, tg_tok in rej:
            t = tok.decode([tg_tok])
            c = ("timestamp" if any(ch.isdigit() or ch in "[]." for ch in t) and not t.strip("[]").startswith("S")
                 else "speaker" if "S0" in t or t.startswith("[S") else "text")
            cats[c] += 1
            detail.append([tok.decode([pr]), t, c])
        res["spec"] = {**st, "tokens": len(s), "text": tok.decode(s, skip_special_tokens=True),
                       "reject_categories": cats, "rejects": detail}
        print("SPEC", json.dumps({k: v for k, v in res["spec"].items() if k not in ("text", "rejects")},
                                 ensure_ascii=False))
    if a.mode == "both":
        same = g == s
        res["identical"] = same
        if not same:
            k = next((i for i, (x, y) in enumerate(zip(g, s)) if x != y), min(len(g), len(s)))
            res["first_diff_token"] = k
        print("IDENTICAL", same)
    for m in ("greedy", "spec"):
        if m in res:
            print(f"--- {m}:", res[m]["text"][:400])
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
