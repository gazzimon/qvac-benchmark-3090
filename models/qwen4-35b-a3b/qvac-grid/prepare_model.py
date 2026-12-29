#!/usr/bin/env python3
"""Lab copy of the W4A16 checkpoint for Grid and SGLang: same weights (hard links), changed config.json.
prepare_model.py SOURCE_DIR TARGET_DIR   (both on the same disk; TARGET_DIR must not exist)

Both engines strip parts of the layer names, so they would not recognise the original list of unquantized layers.
The copy declares the opposite: only the experts are INT4. Nothing in SOURCE_DIR changes."""
import json, os, shutil, sys

src, dst = sys.argv[1:3]
os.makedirs(dst)
for name in os.listdir(src):
    if name.endswith(".safetensors"):
        os.link(f"{src}/{name}", f"{dst}/{name}")
for name in ("model.safetensors.index.json", "generation_config.json", "preprocessor_config.json",
             "video_preprocessor_config.json", "LICENSE"):
    shutil.copy(f"{src}/{name}", dst)
for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja"):
    shutil.copy(f"{src}/tokenizer-compat/{name}", dst)

config = json.load(open(f"{src}/config.json"))
config["model_type"] = "qwen4_exp"
config["architectures"] = ["Qwen4ExpForConditionalGeneration"]
config["text_config"]["model_type"] = "qwen4_exp_text"
config["vision_config"]["model_type"] = "qwen4_exp"
quant = config["quantization_config"]
layers = quant["extra_config"]
assert all(v["bits"] == 16 for v in layers.values())
assert not any(".mlp.experts" in k and not k.startswith("mtp.") for k in layers)
quant["extra_config"] = {r".*\.mlp\.experts.*": {"bits": 4, "group_size": 128, "sym": True}}
quant["block_name_to_quantize"] = "only-what-extra_config-lists"
config["language_model_only"] = True
json.dump(config, open(f"{dst}/config.json", "w"), indent=1)
print("ready:", dst)
