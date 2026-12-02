"""Write LlmMetadata + builder TOML for the MOSS-TD .litertlm and (optionally) build it.

Run the template check with the moss venv (needs the port + tokenizer), build with the LiteRT-LM tools venv:
  /root/venvs/moss/bin/python conversion/litertlm/build_litertlm.py --check
  /root/venvs/lm/bin/python  conversion/litertlm/build_litertlm.py --build --q q8 --kv 1024
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../.."))

# MOSS-TD's trained instruction (moss_td.common.DEFAULT_PROMPT). The template always uses it: the model was trained
# on exactly this prompt, so whatever text a host app (e.g. Gallery) sends is ignored.
PROMPT = ("请将音频转写为文本，每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，"
          "正文为对应的语音内容，并在段末标注结束时间戳，以清晰标明该段语音范围。")
SYSTEM = "You are a helpful assistant."

# The runtime replaces <|audio_pad|> with: <|audio_start|> + encoder features (time-marked span) + "<|audio_end|>".
JINJA = (
    "{{ '<|im_start|>system\\n" + SYSTEM + "<|im_end|>\\n' }}"
    "{%- for message in messages -%}"
    "{%- if message.role == 'user' -%}"
    "{{ '<|im_start|>user\\n' }}"
    "{%- if message.content is not string -%}{%- for item in message.content -%}"
    "{%- if item.type == 'audio' -%}{{ '<|audio_pad|>' }}{%- endif -%}"
    "{%- endfor -%}{%- endif -%}"
    "{{ '\\n" + PROMPT + "<|im_end|>\\n<|im_start|>assistant\\n' }}"
    "{%- elif message.role == 'model' or message.role == 'assistant' -%}"
    "{%- if message.content is string -%}{{ message.content }}{%- else -%}"
    "{%- for item in message.content -%}{%- if item.type == 'text' -%}{{ item.text }}{%- endif -%}{%- endfor -%}"
    "{%- endif -%}{{ '<|im_end|>\\n' }}"
    "{%- endif -%}"
    "{%- endfor -%}"
)


def pbtext_escape(s):
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def metadata(kv_len):
    return f"""stop_tokens {{
  token_ids {{
    ids: 151645
  }}
}}
stop_tokens {{
  token_ids {{
    ids: 151643
  }}
}}
max_num_tokens: {kv_len}
llm_model_type {{
  generic_model {{
    audio_enabled: true
    delimiter_regex: "(<\\\\|audio_pad\\\\|>)"
    audio_token_regex: "<\\\\|audio_pad\\\\|>"
    skip_mel_spectrogram_extraction: true
    audio_sample_rate_hz: 16000
    audio_num_channels: 1
    audio_frame_length: 1280
    audio_hop_length: 1280
    audio_input_scale: 1.0
    start_of_audio_token {{
      token_str: "<|audio_start|>"
    }}
    audio_suffix: "<|audio_end|>"
    add_audio_end: false
  }}
}}
jinja_prompt_template: "{pbtext_escape(JINJA)}"
"""


def check():
    """Render the template like the runtime would and compare with the reference prompt string."""
    import jinja2
    sys.path.insert(0, os.path.join(ROOT, "third_party/litert-moss/litert/samples/asr"))
    from moss_td import common
    assert PROMPT == common.DEFAULT_PROMPT
    msgs = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "Transcribe this."}]}]
    rendered = jinja2.Environment().from_string(JINJA).render(messages=msgs)
    as_runtime = rendered.replace("<|audio_pad|>", "<|audio_start|><|audio_pad|><|audio_end|>")
    ref = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
           "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|>\n"
           + common.DEFAULT_PROMPT + "<|im_end|>\n<|im_start|>assistant\n")
    assert as_runtime == ref, (as_runtime, ref)
    print("template ok: renders the exact MOSS-TD training prompt (user text ignored)")


def build(q, kv, lm_dir, out, enc_q=None):
    enc_q = enc_q or q
    stage = os.path.join(lm_dir, "stage")
    os.makedirs(stage, exist_ok=True)
    with open(os.path.join(stage, "LlmMetadataProto.pbtext"), "w", encoding="utf-8") as f:
        f.write(metadata(kv))
    tok = os.path.join(ROOT, "models/litert/tokenizer/tokenizer.json")
    toml = f"""[system_metadata]
entries = [
  {{ key = "Authors", value_type = "String", value = "MOSS-TD Edge (port of OpenMOSS-Team/MOSS-Transcribe-Diarize, Apache-2.0)" }},
]

[[section]]
section_type = "LlmMetadata"
data_path = "{stage}/LlmMetadataProto.pbtext"

[[section]]
section_type = "HF_Tokenizer"
data_path = "{tok}"

[[section]]
model_type = "embedder"
section_type = "TFLiteModel"
data_path = "{lm_dir}/moss_td_lm_embedder_{q}.tflite"

[[section]]
model_type = "prefill_decode"
section_type = "TFLiteModel"
data_path = "{lm_dir}/moss_td_lm_prefill_decode_{q}_ekv{kv}.tflite"

[[section]]
model_type = "audio_encoder_hw"
section_type = "TFLiteModel"
data_path = "{lm_dir}/moss_td_lm_audio_encoder_{enc_q}.tflite"
"""
    tp = os.path.join(stage, "model.toml")
    with open(tp, "w", encoding="utf-8") as f:
        f.write(toml)
    cmd = [sys.executable, "-m", "litert_lm_builder.litertlm_builder_cli", "toml", "--path", tp, "output", "--path", out]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"built {out}: {os.path.getsize(out) / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--q", default="q8")
    ap.add_argument("--kv", type=int, default=1024)
    ap.add_argument("--enc-q", default="w8", help="encoder file suffix (w8 = weight-only int8)")
    ap.add_argument("--lm-dir", default="/root/models/lm")
    ap.add_argument("--out", default="/root/models/lm/MOSS-TD-Edge_q8.litertlm")
    a = ap.parse_args()
    if a.check:
        check()
    if a.build:
        build(a.q, a.kv, a.lm_dir, a.out, a.enc_q)


if __name__ == "__main__":
    main()
