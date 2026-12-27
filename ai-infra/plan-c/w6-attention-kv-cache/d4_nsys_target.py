"""D4 配套 · 给 nsys 抓 kernel 用的被测脚本：看 cuDNN decode / prefill kernel 的 grid 长什么样

单独跑它没有输出意义，要用 Nsight Systems 包起来（不需要管理员权限）：

    NSYS="C:/Program Files/NVIDIA Corporation/Nsight Systems 2025.6.3/target-windows-x64/nsys.exe"
    PY="E:/LenovoSoftstore/Install/miniconda3/envs/swift/python.exe"
    cd E:/LLM/7-Study/Generative-AI-Studies/Inference/ai-infra
    "$NSYS" profile --trace=cuda --force-overwrite=true -o "$TEMP/w6_d4" \
        "$PY" -X utf8 plan-c/w6-attention-kv-cache/d4_nsys_target.py
    "$NSYS" stats --report cuda_gpu_trace --format csv "$TEMP/w6_d4.nsys-rep" \
        | grep cudnn_generated | awk -F, '{print "grid " $4 "x" $5 "x" $6 ", " $7 " 线程/块"}' | uniq -c

每个形状先预热 3 次、再正式跑 1 次，所以每种形状在输出里占连续 4 行（grid 相同），
uniq -c 会把它们并成一行、左边标 4。6 个形状 → 6 行，顺序和下面代码里的调用顺序一致。
想看每个 kernel 跑了多久：把 awk 里的 $4 换成 $2/1000（微秒）。
"""
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

dev = "cuda"
torch.manual_seed(0)
D, Hq = 128, 32


def decode(B, kv, L):
    k = torch.randn(B, kv, L, D, device=dev, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    q = torch.randn(B, Hq, 1, D, device=dev, dtype=torch.bfloat16)
    for _ in range(4):
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        torch.cuda.synchronize()
    del k, v, q
    torch.cuda.empty_cache()


def prefill(B, S):
    q = torch.randn(B, Hq, S, D, device=dev, dtype=torch.bfloat16)
    for _ in range(4):
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            F.scaled_dot_product_attention(q, q, q, is_causal=True)
        torch.cuda.synchronize()
    del q
    torch.cuda.empty_cache()


# ---- decode：下面 5 个形状要读的 KV 都是 67 MB ----
decode(1, 32, 4096)     # 32 个 KV 头
decode(1, 8, 16384)     # 8 个
decode(1, 2, 65536)     # 2 个
decode(1, 1, 131072)    # 1 个（MQA）
decode(4, 8, 4096)      # batch 从 1 变 4，KV 头 8 个
# ---- 对照：prefill（有 S 行 Q 可并行）----
prefill(1, 4096)
print("done")
