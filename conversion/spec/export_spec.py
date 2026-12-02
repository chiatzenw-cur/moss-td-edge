"""Export the speculative-decoding graphs for MOSS-TD Edge (LiteRT, litert-torch 0.9.1).

Components (run from WSL with the moss venv):
  decoder   MOSS-TD Qwen3 decoder (port's MossDecoderBody) + `aux` output (hidden states ENTERING layers
            2/14/25, concat -> (1,S,3072)) and an extra `verify_8` signature.
  embedder  port's embedder + `logits_8` signature (full-vocab head for the draft's 7 slots).
  draft     DFlash2 draft backbone with its own context KV cache (5 layers, BTNH):
              ctx_128 / ctx_1024 : append S context rows (prompt prefill chunks)
              propose            : append 8 context rows, then run the block [anchor, MASK x7]
                                   -> dhidden (1,7,1024) normed, selh (1,7,256) selector projection
  selector  candidate-selector codebooks dumped as fp16 .bin for the C++ greedy walk.

  python conversion/spec/export_spec.py --component decoder --quantize dynamic_int8 --kv-len 2048
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from torch import nn

PORT = os.path.join(os.path.dirname(__file__), "../../third_party/litert-moss/litert/samples/asr")
sys.path.insert(0, os.path.abspath(PORT))
try:  # litert-torch's lora.py imports TF's TFLite schema; use ai-edge-litert's copy if TF is absent
    import tensorflow  # noqa: F401
except ImportError:
    sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tfshim"))

import litert_torch  # noqa: E402
from litert_torch.generative.layers import kv_cache as kv_utils  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

from moss_td import common  # noqa: E402
from moss_td import export as port_export  # noqa: E402

AUX_LAYERS = (2, 14, 25)
MASK_TOKEN = 151705
BLOCK = 8
H, KVH, D, HID = 16, 8, 128, 1024


# ----------------------------------------------------------------------------- target decoder
class MossDecoderBodyAux(common.MossDecoderBody):
    @torch.inference_mode()
    def forward(self, input_embeds, input_pos, mask, kv_cache):
        attn_config = self.config.block_config(0).attn_config
        n_elem = int(attn_config.rotary_percentage * attn_config.head_dim)
        rope = self.config.build_rope(input_pos, n_elem, attn_config.rotary_base)
        x, updated, aux = input_embeds, [], []
        for i, block in enumerate(self.transformer_blocks):
            if i in AUX_LAYERS:
                aux.append(x)                       # hidden state entering layer i
            x, entry = block(x, rope, mask, input_pos, kv_cache.caches[i])
            updated.append(entry)
        return {"hidden": self.final_norm(x), "aux": torch.cat(aux, -1),
                "kv_cache": kv_utils.KVCache(tuple(updated))}


def export_decoder(snap, out, quantize, kv_len, prefill_lens=(128, 1024), verify=BLOCK):
    body = MossDecoderBodyAux(snap, kv_len)
    kv = kv_utils.KVCache.from_model_config(kv_len, body.config)
    conv = None
    for name, S in [(f"prefill_{s}", s) for s in prefill_lens] + [(f"verify_{verify}", verify), ("decode", 1)]:
        kw = {"input_embeds": torch.zeros(1, S, HID),
              "input_pos": torch.arange(0, S, dtype=torch.int),
              "mask": torch.zeros(1, 1, S, kv_len), "kv_cache": kv}
        conv = (litert_torch.signature(name, body, sample_kwargs=kw) if conv is None
                else conv.signature(name, body, sample_kwargs=kw))
    edge = conv.convert(quant_config=port_export.quant_config(quantize, body.config))
    p = os.path.join(out, f"moss_td_decoder_spec_{port_export.suffix(quantize)}_ekv{kv_len}.tflite")
    edge.export(p)
    return p


# ----------------------------------------------------------------------------- embedder
def export_embedder(snap, out, quantize):
    emb = common.MossEmbedder(snap)
    conv = litert_torch.signature("embed_1", common.EmbedWrapper(emb), (torch.zeros(1, 1, dtype=torch.int),))
    conv = conv.signature("embed_128", common.EmbedWrapper(emb), (torch.zeros(1, 128, dtype=torch.int),))
    conv = conv.signature("logits", common.LogitsWrapper(emb), (torch.zeros(1, 1, HID),))
    conv = conv.signature("logits_8", common.LogitsWrapper(emb), (torch.zeros(1, BLOCK, HID),))
    edge = conv.convert(quant_config=port_export.quant_config(quantize))
    p = os.path.join(out, f"moss_td_embedder_spec_{port_export.suffix(quantize)}.tflite")
    edge.export(p)
    return p


# ----------------------------------------------------------------------------- draft
def _rms(x, w, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def _rope(x, pos, theta=1e6):  # x (S, heads, D), pos (S,) int
    inv = 1.0 / (theta ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
    f = pos.to(torch.float32)[:, None] * inv[None, :]
    emb = torch.cat([f, f], -1)[:, None, :]
    cos, sin = emb.cos(), emb.sin()
    x1, x2 = x[..., : D // 2], x[..., D // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


class DraftLayer(nn.Module):
    def __init__(self, sd, i):
        super().__init__()
        p = f"layers.{i}."
        g = lambda k: nn.Parameter(sd[p + k].float(), requires_grad=False)  # noqa: E731
        self.ln1, self.ln2 = g("input_layernorm.weight"), g("post_attention_layernorm.weight")
        self.wq, self.wk = g("self_attn.q_proj.weight"), g("self_attn.k_proj.weight")
        self.wv, self.wo = g("self_attn.v_proj.weight"), g("self_attn.o_proj.weight")
        self.qn, self.kn = g("self_attn.q_norm.weight"), g("self_attn.k_norm.weight")
        self.w1, self.w3 = g("mlp.gate_proj.weight"), g("mlp.up_proj.weight")
        self.w2 = g("mlp.down_proj.weight")
        self.ac_base, self.ac_proj = g("attention_conv.base_kernel"), g("attention_conv.kernel_projection.weight")
        self.mc_base, self.mc_proj = g("mlp_conv.base_kernel"), g("mlp_conv.kernel_projection.weight")
        self.register_buffer("valid1", (torch.arange(BLOCK) >= 1).float().view(BLOCK, 1, 1), persistent=False)

    def _conv(self, x, delta, base):  # x (8,1024), delta (8,2,64), base (2,1024)
        xf = x.view(BLOCK, 64, 16)
        sh = torch.cat([torch.zeros_like(xf[:1]), xf[:-1]], 0)
        c0 = base[0].view(1, 64, 16) + delta[:, 0, :, None]
        c1 = base[1].view(1, 64, 16) + delta[:, 1, :, None]
        return (xf * c0 + sh * c1 * self.valid1).view(BLOCK, HID)

    def ctx_kv(self, c, pos):
        """c (S,1024) normed fc context -> cache slices in the transposed layout:
        k (1,8,S,128) [BNTH], v (1,8,128,S) [BNHT]."""
        S = c.shape[0]
        k = _rope(_rms((c @ self.wk.T).view(S, KVH, D), self.kn), pos)
        v = (c @ self.wv.T).view(S, KVH, D)
        return k.permute(1, 0, 2)[None], v.permute(1, 2, 0)[None]

    def block(self, h, pos, mask_g, kc, vc):
        """h (8,1024); kc (1,8,T,128); vc (1,8,128,T); mask_g (1,16,T+8) rows = (q-head-in-group, token).
        GQA without materializing the cache: the 2 query heads of each KV head are folded into rows, the
        context and block scores are computed separately, only the small score matrix is concatenated."""
        T = kc.shape[2]
        x = _rms(h, self.ln1)
        kern = (x @ self.ac_proj.T).view(BLOCK, 2, 2, 64)
        x = self._conv(x, kern[:, 0], self.ac_base[0])
        q = _rope(_rms((x @ self.wq.T).view(BLOCK, H, D), self.qn), pos)          # (8 tok, 16, 128)
        kb = _rope(_rms((x @ self.wk.T).view(BLOCK, KVH, D), self.kn), pos)       # (8 tok, 8, 128)
        vb = (x @ self.wv.T).view(BLOCK, KVH, D)
        g = H // KVH
        qg = q.view(BLOCK, KVH, g, D).permute(1, 2, 0, 3).reshape(KVH, g * BLOCK, D)  # (8, 16, 128)
        kbt = kb.permute(1, 0, 2)                                                  # (8, 8 tok, 128)
        vbt = vb.permute(1, 0, 2)
        s_ctx = torch.matmul(qg, kc[0].transpose(-1, -2))                         # (8, 16, T)
        s_blk = torch.matmul(qg, kbt.transpose(-1, -2))                            # (8, 16, 8)
        s = torch.cat([s_ctx, s_blk], -1) * (D ** -0.5) + mask_g
        p = torch.softmax(s, -1)
        o = torch.matmul(p[..., :T], vc[0].transpose(-1, -2)) + torch.matmul(p[..., T:], vbt)  # (8, 16, 128)
        a = o.view(KVH, g, BLOCK, D).permute(2, 0, 1, 3).reshape(BLOCK, H * D)  # head = kvh*g + r
        h = h + self._conv(a @ self.wo.T, kern[:, 1], self.ac_base[1])
        x = _rms(h, self.ln2)
        kern = (x @ self.mc_proj.T).view(BLOCK, 2, 2, 64)
        x = self._conv(x, kern[:, 0], self.mc_base[0])
        m = (torch.nn.functional.silu(x @ self.w1.T) * (x @ self.w3.T)) @ self.w2.T
        return h + self._conv(m, kern[:, 1], self.mc_base[1])


class DFlash2Draft(nn.Module):
    def __init__(self, draft_path, embed_weight):
        super().__init__()
        sd = load_file(draft_path)
        n = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("layers."))
        self.layers = nn.ModuleList(DraftLayer(sd, i) for i in range(n))
        self.fc = nn.Parameter(sd["fc.weight"].float(), requires_grad=False)
        self.hn = nn.Parameter(sd["hidden_norm.weight"].float(), requires_grad=False)
        self.norm = nn.Parameter(sd["norm.weight"].float(), requires_grad=False)
        self.selp = nn.Parameter(sd["candidate_selector.hidden_projection.weight"].float(), requires_grad=False)
        self.mask_emb = nn.Parameter(embed_weight[MASK_TOKEN].float().clone(), requires_grad=False)
        self.n = n
        self.eval()

    def _append(self, ctx_aux, ctx_pos, kv):
        c = _rms(ctx_aux[0] @ self.fc.T, self.hn)
        entries = []
        for i, layer in enumerate(self.layers):
            k, v = layer.ctx_kv(c, ctx_pos)
            entries.append(kv_utils.update_transposed(kv.caches[i], ctx_pos, k, v))
        return entries

    @torch.inference_mode()
    def forward(self, ctx_aux, ctx_pos, kv_cache, anchor_embed=None, blk_pos=None, mask=None):
        entries = self._append(ctx_aux, ctx_pos, kv_cache)
        out = {"kv_cache": kv_utils.KVCache(tuple(entries))}
        if anchor_embed is None:
            return out
        h = torch.cat([anchor_embed[0], self.mask_emb[None].expand(BLOCK - 1, HID)], 0)
        m = mask[0, 0]                                                  # (8 tok, T+8)
        mask_g = torch.cat([m] * (H // KVH), 0)[None]                   # (1, 16, T+8), rows (r, tok)
        for i, layer in enumerate(self.layers):
            h = layer.block(h, blk_pos, mask_g, entries[i].k_cache, entries[i].v_cache)
        h = _rms(h, self.norm)[1:]                                  # slots 1..7
        out["dhidden"] = h[None]
        out["selh"] = (h @ self.selp.T)[None]
        return out


def draft_kv(kv_len, n_layers):
    entries = tuple(kv_utils.KVCacheEntry(torch.zeros(1, KVH, kv_len, D), torch.zeros(1, KVH, D, kv_len),
                                          kv_layout=kv_utils.KV_LAYOUT_TRANSPOSED)
                    for _ in range(n_layers))
    return kv_utils.KVCache(entries)


def export_draft(snap, draft_path, out, quantize, kv_len, ctx_lens=(128, 1024)):
    emb = common.MossEmbedder(snap).weight.detach()
    m = DFlash2Draft(draft_path, emb)
    kv = draft_kv(kv_len, m.n)
    conv = None
    for S in ctx_lens:
        kw = {"ctx_aux": torch.zeros(1, S, 3 * HID), "ctx_pos": torch.arange(S, dtype=torch.int), "kv_cache": kv}
        conv = (litert_torch.signature(f"ctx_{S}", m, sample_kwargs=kw) if conv is None
                else conv.signature(f"ctx_{S}", m, sample_kwargs=kw))
    kw = {"ctx_aux": torch.zeros(1, BLOCK, 3 * HID), "ctx_pos": torch.arange(BLOCK, dtype=torch.int),
          "kv_cache": kv, "anchor_embed": torch.zeros(1, 1, HID),
          "blk_pos": torch.arange(BLOCK, dtype=torch.int), "mask": torch.zeros(1, 1, BLOCK, kv_len + BLOCK)}
    conv = conv.signature("propose", m, sample_kwargs=kw)
    edge = conv.convert(quant_config=port_export.quant_config(quantize))
    p = os.path.join(out, f"moss_td_dflash2_{port_export.suffix(quantize)}_ekv{kv_len}.tflite")
    edge.export(p)
    return p


def export_selector(draft_path, out):
    sd = load_file(draft_path)
    p = os.path.join(out, "moss_td_dflash2_selector_f16.bin")
    with open(p, "wb") as f:
        for k in ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"):
            f.write(sd[k].to(torch.float16).numpy().tobytes())   # (151936, 256) each, row-major
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--component", required=True, choices=["decoder", "embedder", "draft", "selector"])
    ap.add_argument("--snap", default="/root/models/reference")
    ap.add_argument("--draft", default="/root/models/dflash2/model.safetensors")
    ap.add_argument("--quantize", default="none",
                    choices=["none", "fp16", "dynamic_int8", "dynamic_int4_block32", "dynamic_int4_block128"])
    ap.add_argument("--kv-len", type=int, default=2048)
    ap.add_argument("--out", default="/root/models/spec")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.component == "decoder":
        p = export_decoder(a.snap, a.out, a.quantize, a.kv_len)
    elif a.component == "embedder":
        p = export_embedder(a.snap, a.out, a.quantize)
    elif a.component == "draft":
        p = export_draft(a.snap, a.draft, a.out, a.quantize, a.kv_len)
    else:
        p = export_selector(a.draft, a.out)
    print("exported:", p, f"{os.path.getsize(p) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
