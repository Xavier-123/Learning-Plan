"""Day 0 · 只下载各模型的 config.json（几 KB），抽出 D1 要用的结构参数。

下载件是不可信数据：统一落到 _dl/<模型名>/ 这个空目录里，脚本本身不放在那儿。
用法：
    conda run -n swift python -I plan-c/w6-attention-kv-cache/d0_fetch_configs.py

HF 不通也没关系：脚本最后会打印一张内置的对照表（数值来自 2026-12-24 实测下载）。
"""
import json
import sys
from pathlib import Path

MODELS = [
    "gpt2",                              # MHA
    "facebook/opt-1.3b",                 # MHA
    "microsoft/phi-2",                   # MHA
    "Qwen/Qwen2.5-0.5B",                 # GQA 2/14
    "Qwen/Qwen2.5-7B",                   # GQA 4/28
    "Qwen/Qwen3-8B",                     # GQA 8/32
    "meta-llama/Meta-Llama-3-8B",        # GQA 8/32（gated，可能 401/403）
    "mistralai/Mistral-7B-v0.1",         # GQA 8/32 + 滑窗 4096（gated）
    "deepseek-ai/DeepSeek-V2-Lite",      # MLA（小号，适合读结构）
    "deepseek-ai/DeepSeek-V3",           # MLA
]

KEYS = [
    "model_type", "num_hidden_layers", "hidden_size",
    "num_attention_heads", "num_key_value_heads",
    "kv_lora_rank", "q_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim",
    "v_head_dim", "sliding_window", "max_position_embeddings",
]

dl_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "_dl"

fetched = {}
try:
    from huggingface_hub import hf_hub_download
except Exception as e:  # noqa: BLE001
    print("huggingface_hub 不可用：", type(e).__name__, e)
else:
    for name in MODELS:
        d = dl_root / name.replace("/", "__")
        d.mkdir(parents=True, exist_ok=True)
        try:
            p = hf_hub_download(name, "config.json", local_dir=str(d))
            cfg = json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            print(f"{name:34s} 拉取失败: {type(e).__name__}: {str(e)[:70]}")
            continue
        fetched[name] = cfg
        print(f"{name}")
        print("   ", {k: cfg[k] for k in KEYS if k in cfg})
        if name == "mistralai/Mistral-7B-v0.1":
            pass

print("\n==== 可直接抄进 notes.md 的对照表（只用下载成功的） ====")
print(f"{'模型':34s} {'L':>3s} {'d':>5s} {'H':>4s} {'KV':>3s} {'hd':>4s}  类型")
for name, c in fetched.items():
        # gpt2 这类老配置把层数/宽度写成 n_layer / n_embd，取不到就显示 None
        L = c.get("num_hidden_layers", c.get("n_layer"))
        d = c.get("hidden_size", c.get("n_embd"))
        H = c.get("num_attention_heads", c.get("n_head"))
        kv = c.get("num_key_value_heads", H)
        hd = c.get("head_dim") or (d // H if d and H else None)
        kind = "?"
        if H and kv is not None:
            kind = "MHA" if kv == H else "GQA"
        if c.get("kv_lora_rank"):
            kind = f"MLA(dc={c['kv_lora_rank']}, drope={c.get('qk_rope_head_dim')})"
        print(f"{name:34s} {str(L):>3s} {str(d):>5s} {str(H):>4s} {str(kv):>3s} {str(hd):>4s}  {kind}")
