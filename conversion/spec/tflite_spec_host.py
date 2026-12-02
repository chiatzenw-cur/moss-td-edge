"""Host check of the exported speculative-decoding graphs (LiteRT Interpreter, KV round-tripped in numpy).

Runs greedy + DFlash2 speculation entirely through the .tflite files (decoder_spec, embedder_spec, dflash2,
selector .bin); prompt embeddings come from the official PyTorch model so only the exported graphs are tested.
Compares the transcript with the PyTorch greedy reference written by dflash_proto.py.

python conversion/spec/tflite_spec_host.py --inputs data/engine_inputs/jfk --q f32 \
    --ref benchmarks/results/spec/jfk_f32.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np
from ai_edge_litert.interpreter import Interpreter

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from dflash_proto import Target  # noqa: E402

EOS, B, V, HID = 151645, 8, 151936, 1024
NEG = -1e30


class Sig:
    def __init__(self, interp, name):
        self.r = interp.get_signature_runner(name)
        self.inp = self.r.get_input_details()

    def __call__(self, **kw):
        return self.r(**kw)


def kv_names(det):
    return sorted([k for k in det if k.startswith("kv_cache")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--dir", default="/root/models/spec")
    ap.add_argument("--q", default="f32", help="file suffix: f32 | q8 | q4b32")
    ap.add_argument("--draft-q", default=None, help="draft suffix (default: same as --q)")
    ap.add_argument("--kv", type=int, default=2048)
    ap.add_argument("--ref", default=None, help="dflash_proto JSON with the PyTorch greedy text")
    ap.add_argument("--mode", default="spec", choices=["spec", "greedy"])
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dq = a.draft_q or a.q

    dec = Interpreter(f"{a.dir}/moss_td_decoder_spec_{a.q}_ekv{a.kv}.tflite", num_threads=a.threads)
    emb = Interpreter(f"{a.dir}/moss_td_embedder_spec_{a.q}.tflite", num_threads=a.threads)
    drf = Interpreter(f"{a.dir}/moss_td_dflash2_{dq}_ekv{a.kv}.tflite", num_threads=a.threads)
    sel = np.memmap(f"{a.dir}/moss_td_dflash2_selector_f16.bin", np.float16, "r", shape=(2, V, 256))
    pred_cb, succ_cb = sel[0], sel[1]

    s_pf = {S: Sig(dec, f"prefill_{S}") for S in (128, 1024)}
    s_ver, s_dec = Sig(dec, "verify_8"), Sig(dec, "decode")
    s_e1, s_lg, s_lg8 = Sig(emb, "embed_1"), Sig(emb, "logits"), Sig(emb, "logits_8")
    s_ctx = {S: Sig(drf, f"ctx_{S}") for S in (128, 1024)}
    s_prop = Sig(drf, "propose")

    dkv = {k: np.zeros(s_ver.inp[k]["shape"], np.float32) for k in kv_names(s_ver.inp)}
    rkv = {k: np.zeros(s_prop.inp[k]["shape"], np.float32) for k in kv_names(s_prop.inp)}

    def causal(start, S):
        m = np.full((1, 1, S, a.kv), NEG, np.float32)
        for i in range(S):
            m[0, 0, i, : start + i + 1] = 0
        return m

    def run_dec(sig, x, start):
        S = x.shape[1]
        o = sig(input_embeds=x.astype(np.float32), input_pos=np.arange(start, start + S, dtype=np.int32),
                mask=causal(start, S), **dkv)
        for k in dkv:
            dkv[k] = o[k]
        return o["hidden"][0], o["aux"]

    def ctx_append(aux, start):
        S = aux.shape[1]
        o = s_ctx[S](ctx_aux=aux.astype(np.float32), ctx_pos=np.arange(start, start + S, dtype=np.int32), **rkv)
        for k in rkv:
            rkv[k] = o[k]

    def embed(t):
        return s_e1(args_0=np.array([[t]], np.int32))["output_0"][0, 0]

    tg = Target("/root/models/reference", a.threads)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("/root/models/reference", trust_remote_code=True)
    x = tg.build_embeds(a.inputs).numpy()
    L0 = x.shape[1]
    t0 = time.perf_counter()
    # ---- prefill (1024 chunks, then 128 chunks), feeding the draft context in the same chunks
    pos, last_h = 0, None
    while pos < L0:
        S = 1024 if L0 - pos >= 1024 else 128
        n = min(S, L0 - pos)
        chunk = np.zeros((1, S, HID), np.float32)
        chunk[0, :n] = x[0, pos:pos + n]
        h, aux = run_dec(s_pf[S], chunk, pos)
        if a.mode == "spec":
            ctx_append(aux, pos)
        last_h, pos = h[n - 1], pos + n
    anchor = int(np.argmax(s_lg(args_0=last_h[None, None])["output_0"]))
    t_pf = time.perf_counter() - t0

    out, L, rounds, acc = [], L0, 0, []
    prev_aux = np.zeros((1, B, 3 * HID), np.float32)   # first propose: dummy rows at L, masked out
    prev_pos = L0
    t0 = time.perf_counter()
    while anchor != EOS and len(out) < a.max_new:
        out.append(anchor)
        if a.mode == "greedy":
            h, _ = run_dec(s_dec, embed(anchor)[None, None], L)
            L += 1
            anchor = int(np.argmax(s_lg(args_0=h[None, :1])["output_0"]))
            rounds += 1
            continue
        # ---- draft
        m = np.full((1, 1, B, a.kv + B), NEG, np.float32)
        m[0, 0, :, :L] = 0
        for i in range(B):
            m[0, 0, i, a.kv: a.kv + i + 1] = 0
        o = s_prop(ctx_aux=prev_aux, ctx_pos=np.arange(prev_pos, prev_pos + B, dtype=np.int32),
                   anchor_embed=embed(anchor)[None, None].astype(np.float32),
                   blk_pos=np.arange(L, L + B, dtype=np.int32), mask=m, **rkv)
        for k in rkv:
            rkv[k] = o[k]
        dh = np.zeros((1, B, HID), np.float32)
        dh[0, :7] = o["dhidden"][0]
        unary = s_lg8(args_0=dh)["output_0"][0, :7]
        selh = o["selh"][0]
        props, prev = [], anchor
        for s in range(7):
            cand = np.argpartition(-unary[s], 16)[:16]
            ctxv = pred_cb[prev].astype(np.float32) * selh[s]
            score = unary[s, cand] + succ_cb[cand].astype(np.float32) @ ctxv
            prev = int(cand[np.argmax(score)])
            props.append(prev)
        # ---- verify
        blk = np.stack([embed(t) for t in [anchor] + props])[None]
        h, aux = run_dec(s_ver, blk, L)
        g = np.argmax(s_lg8(args_0=h[None])["output_0"][0], -1)
        n = 0
        while n < B - 1 and props[n] == g[n]:
            n += 1
        rounds += 1
        acc.append(n)
        prev_aux, prev_pos = aux, L
        stop = False
        for t in props[:n]:
            if t == EOS or len(out) >= a.max_new:
                stop = True
                break
            out.append(t)
        if stop:
            break
        L += n + 1
        anchor = int(g[n])
    t_dec = time.perf_counter() - t0

    text = tok.decode(out, skip_special_tokens=True)
    res = {"mode": a.mode, "q": a.q, "draft_q": dq, "prompt_tokens": L0, "tokens": len(out), "rounds": rounds,
           "tokens_per_round": len(out) / max(rounds, 1),
           "accept_hist": np.bincount(np.array(acc, int), minlength=B).tolist() if acc else [],
           "prefill_s": t_pf, "decode_s": t_dec}
    if a.ref:
        ref = json.load(open(a.ref, encoding="utf-8"))["greedy"]["text"]
        res["identical_to_torch_greedy"] = text == ref
    print("RESULT", json.dumps(res))
    print("TEXT", text[:300])
    if a.out:
        res["text"] = text
        json.dump(res, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
