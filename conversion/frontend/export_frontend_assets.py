"""Export the small, fixed assets the native (C++) front end needs, so the phone needs no Python/tokenizer:

  mel_filters_80x201.f32   Slaney mel filterbank from WhisperFeatureExtractor, row-major [80][201] float32
  prompt.json              prompt token ids before/after the audio span, digit token ids, special ids
  vocab.bin                detokenizer table: u32 vocab_size, u32 offsets[vocab_size+1], then the bytes;
                           special/added tokens map to empty (== skip_special_tokens=True)

python conversion/frontend/export_frontend_assets.py --tok models/litert/tokenizer --out models/frontend
"""
import argparse
import json
import os
import struct
import sys

import numpy as np
from transformers import AutoTokenizer, WhisperFeatureExtractor

PORT = os.path.join(os.path.dirname(__file__), "../../third_party/litert-moss/litert/samples/asr")
sys.path.insert(0, os.path.abspath(PORT))
from moss_td import common  # noqa: E402


def bytes_decoder():
    """GPT-2 byte-level BPE: unicode char -> byte (inverse of bytes_to_unicode)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default="models/litert/tokenizer")
    ap.add_argument("--out", default="models/frontend")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.tok)
    fe = WhisperFeatureExtractor.from_pretrained(a.tok)

    # --- mel filterbank: fe.mel_filters is [201, 80]; store transposed [80][201]
    filt = np.asarray(fe.mel_filters, dtype=np.float32).T.copy()
    assert filt.shape == (80, 201), filt.shape
    filt.tofile(os.path.join(a.out, "mel_filters_80x201.f32"))

    # --- prompt pieces (exact split used by common.build_input_ids)
    digit = {}
    for d in "0123456789":
        ids = tok.encode(d, add_special_tokens=False)
        assert len(ids) == 1
        digit[d] = ids[0]
    prompt = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
              "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|>\n"
              + common.DEFAULT_PROMPT + "<|im_end|>\n<|im_start|>assistant\n")
    before, after = prompt.split("<|audio_pad|>")
    meta = {
        "before": tok.encode(before, add_special_tokens=False),
        "after": tok.encode(after, add_special_tokens=False),
        "digits": [digit[str(i)] for i in range(10)],
        "audio_token_id": common.AUDIO_TOKEN_ID,
        "eos_token_id": common.EOS_TOKEN_ID,
        "time_marker_every_seconds": common.TIME_MARKER_EVERY_SECONDS,
        "audio_tokens_per_second": common.AUDIO_TOKENS_PER_SECOND,
        "prompt_text": common.DEFAULT_PROMPT,
    }
    # self-check against the reference builder for a few lengths
    for n in (1, 62, 138, 375, 1125, 1126):
        ref = common.build_input_ids(tok, n)
        mine = meta["before"] + common.audio_span_ids(n, digit) + meta["after"]
        assert ref == mine, n
    with open(os.path.join(a.out, "prompt.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    # flat binary for C++ (little-endian i32): n_before, before..., n_after, after..., digits[10],
    # audio_token_id, eos_token_id, time_marker_every_seconds, tokens_per_marker (= int(12.5 * every))
    flat = ([len(meta["before"])] + meta["before"] + [len(meta["after"])] + meta["after"] + meta["digits"]
            + [meta["audio_token_id"], meta["eos_token_id"], meta["time_marker_every_seconds"],
               int(common.AUDIO_TOKENS_PER_SECOND * common.TIME_MARKER_EVERY_SECONDS)])
    np.asarray(flat, dtype="<i4").tofile(os.path.join(a.out, "prompt.bin"))

    # --- detokenizer table
    dec = bytes_decoder()
    special = set(tok.all_special_ids) | {i for i, t in tok.added_tokens_decoder.items() if t.special}
    V = max(len(tok), max(tok.get_vocab().values()) + 1)
    id2tok = {i: t for t, i in tok.get_vocab().items()}
    blobs = []
    for i in range(V):
        t = id2tok.get(i)
        if t is None or i in special:
            blobs.append(b"")
        elif i in tok.added_tokens_decoder:          # non-special added tokens are plain text
            blobs.append(t.encode("utf-8"))
        else:
            blobs.append(bytes(dec[c] for c in t))
    offs = [0]
    for b in blobs:
        offs.append(offs[-1] + len(b))
    with open(os.path.join(a.out, "vocab.bin"), "wb") as f:
        f.write(struct.pack("<I", V))
        f.write(struct.pack(f"<{V + 1}I", *offs))
        f.write(b"".join(blobs))
    # self-check: table decode == tokenizer decode on a real transcript's ids
    sample = tok.encode("[5.37][S01]各位委员同仁，大家好。[9.61] And so, my fellow Americans,[2.32]",
                        add_special_tokens=False) + [common.EOS_TOKEN_ID]
    mine = b"".join(blobs[i] for i in sample).decode("utf-8")
    assert mine == tok.decode(sample, skip_special_tokens=True), (mine,)
    print(f"ok: filters {filt.shape}, prompt before={len(meta['before'])} after={len(meta['after'])}, vocab {V}")


if __name__ == "__main__":
    main()
