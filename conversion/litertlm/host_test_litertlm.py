"""Run the MOSS-TD .litertlm through Google's stock LiteRT-LM runtime (litert-lm Python API, CPU) on the host.
/root/venvs/lm/bin/python conversion/litertlm/host_test_litertlm.py /root/models/lm/MOSS-TD-Edge_q8.litertlm a.wav b.wav"""
import sys
import time

import litert_lm
from litert_lm import Content, Contents, Message
from litert_lm.interfaces import CPU

model, wavs = sys.argv[1], sys.argv[2:]
t0 = time.perf_counter()
engine = litert_lm.Engine(model, backend=CPU(), audio_backend=CPU())
print(f"engine init {time.perf_counter() - t0:.1f}s", flush=True)
for w in wavs:
    conv = engine.create_conversation(sampler_config=litert_lm.SamplerConfig(top_k=1, top_p=1.0, temperature=0.0),
                                      max_output_tokens=512)
    t0 = time.perf_counter()
    resp = conv.send_message(Message.user(Contents.of([Content.AudioFile(w), Content.Text("Transcribe.")])))
    dt = time.perf_counter() - t0
    text = str(resp) if type(resp) is not dict else "".join(
        p.get("text", "") for p in resp.get("content", []) if isinstance(p, dict))
    print(f"=== {w.rsplit('/', 1)[-1]}  {dt:.1f}s\n{text}\n", flush=True)
    conv.close()
