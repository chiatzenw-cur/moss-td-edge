"""Export the three LiteRT-LM sections for a stock-runtime MOSS-TD .litertlm (see docs/litertlm_design.md).

  audio_encoder_hw : `encode(audio [1,386,1280], mask [1,386] bool) -> features [1,386,1024], mask_out [1,386] bool`
                     Whisper log-mel in-graph (STFT as conv1d) + MOSS-TD Whisper encoder/merge/adaptor + time-marker
                     digit embeddings gathered into the fixed 30 s span layout; mask_out marks the valid prefix.
  embedder         : `decode_embedder` / `prefill_embedder_{128,512}`: token_ids -> embeddings (tied table).
  prefill_decode   : `prefill_{128,512}` / `decode`: embeddings, input_pos, mask, kv -> kv (+ logits on decode),
                     head-major (transposed) KV like litert-community LiteRT-LM releases.

python conversion/litertlm/export_litertlm_graphs.py --component encoder --quantize dynamic_int8
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = os.path.join(HERE, "../../third_party/litert-moss/litert/samples/asr")
sys.path.insert(0, os.path.abspath(PORT))
try:  # litert-torch's lora.py imports TF's TFLite schema; use ai-edge-litert's copy if TF is absent
    import tensorflow  # noqa: F401
except ImportError:
    sys.path.append(os.path.join(HERE, "../spec/_tfshim"))

import litert_torch  # noqa: E402
from litert_torch.generative.layers import kv_cache as kv_utils  # noqa: E402
from transformers import AutoTokenizer, WhisperFeatureExtractor  # noqa: E402

from moss_td import common  # noqa: E402
from moss_td import export as port_export  # noqa: E402

FRAME = 1280            # samples per frame = 1 audio token (80 ms)
N_SLOTS = 386           # 375 audio tokens + 11 marker digits ("5","10",...,"30") for a full 30 s window
N_AUDIO = 375
WIN = 480000


# ----------------------------------------------------------------------------- exact GELU without erf
# litert-torch 0.9.1 lowers aten.gelu (erf form) through its JAX bridge, which fails to serialize
# ("Failed to serialize StableHLO to plugin version 1.19.0") in this environment. Whisper uses exact GELU,
# so rebuild erf from basic ops: Abramowitz & Stegun 7.1.26, max abs error 1.5e-7 (below fp32 noise here).
_A = (0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429)


def _erf(x):
    ax = torch.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = ((((_A[4] * t + _A[3]) * t + _A[2]) * t + _A[1]) * t + _A[0]) * t
    return torch.sign(x) * (1.0 - poly * torch.exp(-ax * ax))


def gelu_exact_no_erf(x, approximate="none"):
    return 0.5 * x * (1.0 + _erf(x * 0.7071067811865476))


def gelu_exact_delegable(x, approximate="none"):
    """Same exact GELU, built only from ops XNNPACK and the GPU delegate run (no EXP, no SIGN).
    x*erf(x/sqrt2) = |x|*E(|x|/sqrt2) with E(a) = 1 - poly(a)*exp(-a^2), and exp(-y) = 1/sigmoid(y) - 1
    (y >= 0, abs error ~1e-7). The polynomial version left 26 EXP ops on the slow reference path (~0.45 s)."""
    ax = torch.abs(x)
    a = ax * 0.7071067811865476
    t = 1.0 / (1.0 + 0.3275911 * a)
    poly = ((((_A[4] * t + _A[3]) * t + _A[2]) * t + _A[1]) * t + _A[0]) * t
    e = 1.0 / torch.sigmoid(a * a) - 1.0
    return 0.5 * (x + ax * (1.0 - poly * e))


GELU_IMPLS = {"exact": gelu_exact_no_erf, "delegable": gelu_exact_delegable}


def patch_gelu(module: nn.Module, mode="exact"):
    """Route Whisper's functional and module GELUs through the chosen erf-free GELU (call before tracing)."""
    import transformers.activations as act
    import transformers.models.whisper.modeling_whisper as mw
    fn = GELU_IMPLS[mode]
    mw.nn.functional.gelu = fn  # conv1/conv2 activations call nn.functional.gelu directly
    for sub in module.modules():
        if isinstance(sub, act.GELUActivation):
            sub.act = fn


# ----------------------------------------------------------------------------- marker layout
def span_layout(digit_ids):
    """Full-window span as gather indices into [audio(375); digits(10)] + per-marker inclusion thresholds."""
    idx, a = [], 0
    for tok in common.audio_span_ids(N_AUDIO, {str(d): -1 - d for d in range(10)}):
        if tok == common.AUDIO_TOKEN_ID:
            idx.append(a)
            a += 1
        else:
            idx.append(N_AUDIO + (-1 - tok))
    assert len(idx) == N_SLOTS and a == N_AUDIO, (len(idx), a)
    every = common.TIME_MARKER_EVERY_SECONDS
    tpm = int(common.AUDIO_TOKENS_PER_SECOND * every)                                     # 62 audio tokens per marker
    thr = [math.ceil(common.AUDIO_TOKENS_PER_SECOND * every * k) for k in range(1, 7)]   # 63,125,188,250,313,375
    nd = [len(str(every * k)) for k in range(1, 7)]
    base = [tpm * k for k in range(1, 7)]                                                  # audio before marker k
    pos = [base[k] + sum(nd[:k]) for k in range(6)]                                        # slot of marker k
    return idx, thr, nd, base, pos


def dynamic_indices(n, idx, thr, base, pos):
    """Gather indices for a clip of n audio tokens. A marker is emitted only once the duration reaches it
    (n >= thr); if base < n < thr the remaining audio tokens take the marker's slots instead.
    Mirrors LMAudioEncoder.forward (numpy reference used by the self-check)."""
    out = np.array(idx, dtype=np.int64)
    slots = np.arange(N_SLOTS)
    for b, t, p in zip(base, thr, pos):
        if b < n < t:
            sel = (slots >= p) & (slots < p + (n - b))
            out[sel] = slots[sel] - p + b
    return out


def check_layout(tok):
    digit = {d: tok.encode(d, add_special_tokens=False)[0] for d in "0123456789"}
    idx, thr, nd, base, pos = span_layout(digit)
    for n in range(1, N_AUDIO + 1):
        di = dynamic_indices(n, idx, thr, base, pos)
        valid = n + sum(d for t, d in zip(thr, nd) if n >= t)
        got = [common.AUDIO_TOKEN_ID if j < N_AUDIO else digit[str(j - N_AUDIO)] for j in di[:valid]]
        ref = common.audio_span_ids(n, digit)
        assert got == ref, n
        aud = [j for j in di[:valid] if j < N_AUDIO]
        assert aud == list(range(n)), n          # audio tokens in order, each exactly once
    print(f"marker layout ok for n_tok 1..{N_AUDIO}: thresholds {thr}, digits {nd}, marker slots {pos}")


# ----------------------------------------------------------------------------- encoder
class LMAudioEncoder(nn.Module):
    def __init__(self, snap, tok_dir):
        super().__init__()
        self.enc = common.MossAudioEncoder(snap)
        fe = WhisperFeatureExtractor.from_pretrained(tok_dir)
        tok = AutoTokenizer.from_pretrained(tok_dir)
        n = torch.arange(400, dtype=torch.float64)
        win = 0.5 - 0.5 * torch.cos(2 * math.pi * n / 400)                          # periodic Hann
        k = torch.arange(201, dtype=torch.float64)[:, None]
        ang = 2 * math.pi * k * n[None] / 400
        dft = torch.cat([torch.cos(ang) * win, -torch.sin(ang) * win], 0)            # (402, 400)
        self.register_buffer("dft", dft.float()[:, None, :], persistent=False)      # conv1d weight (402,1,400)
        # (201, 80): kept as the RIGHT operand so the int8 hybrid matmul is legal (TFLite BATCH_MATMUL only
        # allows float lhs x int8 rhs; an int8 constant on the left fails to prepare).
        self.register_buffer("melfb_t", torch.tensor(np.asarray(fe.mel_filters), dtype=torch.float32),
                             persistent=False)
        digit = {d: tok.encode(d, add_special_tokens=False)[0] for d in "0123456789"}
        emb_w = common.load_state_dict(snap)["model.language_model.embed_tokens.weight"]
        self.register_buffer("digit_emb", torch.stack([emb_w[digit[str(d)]] for d in range(10)]).float(),
                             persistent=False)                                       # (10, 1024)
        idx, thr, nd, base, pos = span_layout(digit)
        self.register_buffer("idx", torch.tensor(idx, dtype=torch.float32), persistent=False)
        self.register_buffer("thr", torch.tensor(thr, dtype=torch.float32), persistent=False)
        self.register_buffer("nd", torch.tensor(nd, dtype=torch.float32), persistent=False)
        self.register_buffer("base", torch.tensor(base, dtype=torch.float32)[:, None], persistent=False)  # (6,1)
        self.register_buffer("pos", torch.tensor(pos, dtype=torch.float32)[:, None], persistent=False)    # (6,1)
        self.register_buffer("slots", torch.arange(N_SLOTS, dtype=torch.float32), persistent=False)
        self.eval()

    def log_mel(self, x, z):
        """x (1, 480000) -> (1, 80, 3000), WhisperFeatureExtractor semantics. `z` is a runtime zero: adding it
        makes the DFT kernel and filterbank non-constant, so dynamic int8 quantization (constant weights only)
        leaves the front end in float. Quantizing it dropped feature cosine from 0.998 to ~0.96."""
        xp = torch.nn.functional.pad(x[:, None, :], (200, 200), mode="reflect")    # center=True
        spec = torch.nn.functional.conv1d(xp, self.dft + z, stride=160)            # (1, 402, 3001)
        re, im = spec[:, :201], spec[:, 201:]
        mel = torch.matmul((re * re + im * im).transpose(1, 2), self.melfb_t + z).transpose(1, 2)  # (1, 80, 3001)
        logm = torch.log10(torch.clamp(mel, min=1e-10))[:, :, :3000]
        logm = torch.maximum(logm, logm.amax(dim=(1, 2), keepdim=True) - 8.0)
        return (logm + 4.0) / 4.0

    @torch.inference_mode()
    def forward(self, audio, mask):
        # No rank-0 tensors anywhere: the GPU delegate rejects them ("bad input dims size: 0").
        x = audio.reshape(1, N_SLOTS * FRAME)[:, :WIN]
        n_valid = mask.to(torch.float32).sum(dim=1)                                  # (1,)
        # Runtime zero (see log_mel). `n_valid * 0.0` was folded away by the converter (the DFT kernel and filterbank
        # were quantized anyway); relu(-n) is 0 for n >= 0 but no folding pass can prove it.
        z = torch.relu(-n_valid)
        emb = self.enc(self.log_mel(x, z))[0]                                        # (375, 1024)
        table = torch.cat([emb, self.digit_emb], 0)                                  # (385, 1024)
        n_tok = torch.clamp(n_valid, max=float(N_AUDIO))                             # (1,)
        # pending marker (base < n < thr): remaining audio takes its slots (see dynamic_indices)
        pend = ((n_tok > self.base[:, 0]) & (n_tok < self.thr)).to(torch.float32)[:, None]   # (6,1)
        sel = pend * (self.slots[None] >= self.pos).to(torch.float32) \
            * (self.slots[None] < self.pos + (n_tok - self.base)).to(torch.float32)         # (6,386)
        alt = self.slots[None] - self.pos + self.base                                        # (6,386)
        s = sel.sum(0)
        idxf = self.idx * (1.0 - s) + (sel * alt).sum(0)
        idxi = torch.clamp(idxf, 0, N_AUDIO + 9).to(torch.int32)
        feats = torch.index_select(table, 0, idxi)[None]                             # (1, 386, 1024)
        valid = n_tok + ((n_tok >= self.thr).to(torch.float32) * self.nd).sum(dim=0, keepdim=True)  # (1,)
        return {"features": feats, "mask_out": (self.slots < valid)[None]}


def verify_encoder_torch(snap, tok_dir, wav, gelu="exact"):
    """LMAudioEncoder (PyTorch, before conversion) vs the reference path: HF WhisperFeatureExtractor ->
    MossAudioEncoder -> prompt span (build_input_ids order) with digit embeddings, for several clip lengths."""
    import soundfile as sf
    m = LMAudioEncoder(snap, tok_dir)
    fe = WhisperFeatureExtractor.from_pretrained(tok_dir)
    tok = AutoTokenizer.from_pretrained(tok_dir)
    digit = {d: tok.encode(d, add_special_tokens=False)[0] for d in "0123456789"}
    emb_w = common.load_state_dict(snap)["model.language_model.embed_tokens.weight"].float()
    pcm, sr = sf.read(wav, dtype="float32")
    lengths = (11.0, 14.95, 15.0, 24.9, 30.0)        # n_tok = 138, 187 (pending marker), 188, 312, 375
    refs = {}
    for secs in lengths:  # references with the ORIGINAL erf GELU, computed before patching
        x = pcm[: int(secs * 16000)]
        n_tok = common.chunk_token_lengths(len(x))[0]
        feats = fe([np.pad(x, (0, WIN - len(x)))], sampling_rate=16000, return_tensors="pt")["input_features"]
        with torch.no_grad():
            audio_emb = m.enc(feats.float())[0, :n_tok]
        ref, k = [], 0
        for t in common.audio_span_ids(n_tok, digit):
            if t == common.AUDIO_TOKEN_ID:
                ref.append(audio_emb[k]); k += 1
            else:
                ref.append(emb_w[t])
        refs[secs] = (x, n_tok, torch.stack(ref))
    patch_gelu(m, gelu)  # the exported graph uses an erf-free GELU
    for secs in lengths:
        x, n_tok, ref = refs[secs]
        a = torch.zeros(1, N_SLOTS * FRAME)
        a[0, :len(x)] = torch.from_numpy(x)
        msk = torch.zeros(1, N_SLOTS, dtype=torch.bool)
        msk[0, :n_tok] = True
        out = m(a.view(1, N_SLOTS, FRAME), msk)
        valid = int(out["mask_out"].sum())
        d = (out["features"][0, :valid] - ref).abs().max().item() if valid == len(ref) else float("nan")
        print(f"  {secs:5.2f}s n_tok={n_tok:3d} valid={valid} ref_len={len(ref)} max|diff|={d:.2e}")


def qconfig(quantize, mcfg=None):
    """Port recipes + weight-only int8 (int8 weights, float activations)."""
    if quantize == "weight_only_int8":
        from litert_torch.generative.quantize import quant_recipes
        return quant_recipes.full_weight_only_recipe(mcfg) if mcfg is not None else quant_recipes.full_weight_only_recipe()
    return port_export.quant_config(quantize, mcfg)


def qsuffix(quantize):
    return "w8" if quantize == "weight_only_int8" else port_export.suffix(quantize)


def export_encoder(snap, tok_dir, out, quantize, gelu="exact"):
    m = LMAudioEncoder(snap, tok_dir)
    patch_gelu(m, gelu)
    kw = {"audio": torch.zeros(1, N_SLOTS, FRAME), "mask": torch.ones(1, N_SLOTS, dtype=torch.bool)}
    edge = litert_torch.signature("encode", m, sample_kwargs=kw).convert(quant_config=qconfig(quantize))
    tag = "" if gelu == "exact" else f"_{gelu}"
    p = os.path.join(out, f"moss_td_lm_audio_encoder_{qsuffix(quantize)}{tag}.tflite")
    edge.export(p)
    return p


# ----------------------------------------------------------------------------- embedder
class LMEmbedder(nn.Module):
    def __init__(self, snap):
        super().__init__()
        self.w = nn.Parameter(common.MossEmbedder(snap).weight.detach().float(), requires_grad=False)

    @torch.inference_mode()
    def forward(self, token_ids):
        return {"embeddings": torch.nn.functional.embedding(token_ids, self.w)}


def export_embedder(snap, out, quantize, prefill_lens):
    m = LMEmbedder(snap)
    conv = litert_torch.signature("decode_embedder", m, sample_kwargs={"token_ids": torch.zeros(1, 1, dtype=torch.int)})
    for S in prefill_lens:
        conv = conv.signature(f"prefill_embedder_{S}", m, sample_kwargs={"token_ids": torch.zeros(1, S, dtype=torch.int)})
    edge = conv.convert(quant_config=port_export.quant_config(quantize))
    p = os.path.join(out, f"moss_td_lm_embedder_{port_export.suffix(quantize)}.tflite")
    edge.export(p)
    return p


# ----------------------------------------------------------------------------- prefill_decode
class LMDecoder(common.MossDecoderBody):
    """Port's decoder body with LiteRT-LM I/O names; decode (S == 1) also returns tied-head logits."""

    def __init__(self, snap, kv_len):
        super().__init__(snap, kv_len)
        self.head = nn.Parameter(common.MossEmbedder(snap).weight.detach().float(), requires_grad=False)

    @torch.inference_mode()
    def forward(self, embeddings, input_pos, mask, kv_cache):
        out = super().forward(embeddings, input_pos, mask, kv_cache)
        res = {"kv_cache": out["kv_cache"]}
        if embeddings.shape[1] == 1:
            res["logits"] = torch.matmul(out["hidden"], self.head.t())
        return res


def export_decoder(snap, out, quantize, kv_len, prefill_lens):
    body = LMDecoder(snap, kv_len)
    kv = kv_utils.KVCache.from_model_config(kv_len, body.config, kv_layout=kv_utils.KV_LAYOUT_TRANSPOSED)
    conv = None
    for name, S in [(f"prefill_{s}", s) for s in prefill_lens] + [("decode", 1)]:
        kw = {"embeddings": torch.zeros(1, S, common.HIDDEN), "input_pos": torch.arange(S, dtype=torch.int),
              "mask": torch.zeros(1, 1, S, kv_len), "kv_cache": kv}
        conv = (litert_torch.signature(name, body, sample_kwargs=kw) if conv is None
                else conv.signature(name, body, sample_kwargs=kw))
    edge = conv.convert(quant_config=port_export.quant_config(quantize, body.config))
    p = os.path.join(out, f"moss_td_lm_prefill_decode_{port_export.suffix(quantize)}_ekv{kv_len}.tflite")
    edge.export(p)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--component", required=True, choices=["check", "encoder", "embedder", "decoder"])
    # check: marker layout for every length + PyTorch encoder graph vs the reference path
    ap.add_argument("--snap", default="/root/models/reference")
    ap.add_argument("--tok", default="models/litert/tokenizer")
    ap.add_argument("--quantize", default="dynamic_int8",
                    choices=["none", "fp16", "dynamic_int8", "weight_only_int8", "dynamic_int4_block32",
                             "dynamic_int4_block128"])
    ap.add_argument("--gelu", default="delegable", choices=sorted(GELU_IMPLS),
                    help="encoder GELU (both exact to 5e-7): delegable (XNNPACK/GPU ops only; default) or exact (v1, "
                         "polynomial with EXP that XNNPACK leaves on the reference path)")
    ap.add_argument("--kv-len", type=int, default=1024)
    ap.add_argument("--prefill-lens", default="128,512")
    ap.add_argument("--out", default="/root/models/lm")
    ap.add_argument("--wav", default="data/audio/zh_first90s.wav", help="16 kHz clip for the encoder check")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lens = [int(x) for x in a.prefill_lens.split(",")]
    if a.component == "check":
        check_layout(AutoTokenizer.from_pretrained(a.tok))
        verify_encoder_torch(a.snap, a.tok, a.wav, a.gelu)
        return
    if a.component == "encoder":
        p = export_encoder(a.snap, a.tok, a.out, a.quantize, a.gelu)
    elif a.component == "embedder":
        p = export_embedder(a.snap, a.out, a.quantize, lens)
    else:
        p = export_decoder(a.snap, a.out, a.quantize, a.kv_len, lens)
    print("exported:", p, f"{os.path.getsize(p) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
