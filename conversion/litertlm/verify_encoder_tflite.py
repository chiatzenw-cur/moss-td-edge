"""Exported LiteRT-LM audio encoder (.tflite) vs the reference path (HF mel -> port encoder -> span), several lengths.
Measures what quantizing the in-graph mel front end costs.
python conversion/litertlm/verify_encoder_tflite.py /root/models/lm/moss_td_lm_audio_encoder_q8.tflite"""
import os
import sys

import numpy as np
import soundfile as sf
import torch
from ai_edge_litert.interpreter import Interpreter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_litertlm_graphs as g  # noqa: E402
from export_litertlm_graphs import common  # noqa: E402
from transformers import AutoTokenizer, WhisperFeatureExtractor  # noqa: E402

tok_dir, snap = "models/litert/tokenizer", "/root/models/reference"
it = Interpreter(model_path=sys.argv[1], num_threads=8)
run = it.get_signature_runner("encode")
fe = WhisperFeatureExtractor.from_pretrained(tok_dir)
tok = AutoTokenizer.from_pretrained(tok_dir)
digit = {d: tok.encode(d, add_special_tokens=False)[0] for d in "0123456789"}
enc = common.MossAudioEncoder(snap)
emb_w = common.load_state_dict(snap)["model.language_model.embed_tokens.weight"].float()
pcm, _ = sf.read("data/audio/zh_first90s.wav", dtype="float32")
for secs in (11.0, 14.95, 24.9, 30.0):
    x = pcm[: int(secs * 16000)]
    n_tok = common.chunk_token_lengths(len(x))[0]
    feats = fe([np.pad(x, (0, g.WIN - len(x)))], sampling_rate=16000, return_tensors="pt")["input_features"]
    with torch.no_grad():
        ae = enc(feats.float())[0, :n_tok]
    ref, k = [], 0
    for t in common.audio_span_ids(n_tok, digit):
        if t == common.AUDIO_TOKEN_ID:
            ref.append(ae[k].numpy()); k += 1
        else:
            ref.append(emb_w[t].numpy())
    ref = np.stack(ref)
    a = np.zeros((1, g.N_SLOTS * g.FRAME), np.float32)
    a[0, :len(x)] = x
    m = np.zeros((1, g.N_SLOTS), bool)
    m[0, :n_tok] = True
    o = run(audio=a.reshape(1, g.N_SLOTS, g.FRAME), mask=m)
    valid = int(o["mask_out"].sum())
    f = o["features"][0, :valid]
    cos = np.sum(f * ref, -1) / (np.linalg.norm(f, axis=-1) * np.linalg.norm(ref, axis=-1) + 1e-9)
    print(f"{secs:5.2f}s n_tok={n_tok} valid={valid}/{len(ref)} cos min={cos.min():.4f} mean={cos.mean():.4f} "
          f"max|diff|={np.abs(f - ref).max():.3f} (ref |x| max {np.abs(ref).max():.2f})")
    # baseline: the port's q8 encoder (HF mel in), audio tokens only
    if len(sys.argv) > 2:
        bi = Interpreter(model_path=sys.argv[2], num_threads=8)
        bi.allocate_tensors()
        bi.set_tensor(bi.get_input_details()[0]["index"], feats.numpy().astype(np.float32))
        bi.invoke()
        be = bi.get_tensor(bi.get_output_details()[0]["index"])[0, :n_tok]
        r = ae.numpy()
        c2 = np.sum(be * r, -1) / (np.linalg.norm(be, axis=-1) * np.linalg.norm(r, axis=-1) + 1e-9)
        print(f"        baseline port q8 encoder (HF mel): cos min={c2.min():.4f} mean={c2.mean():.4f}")
