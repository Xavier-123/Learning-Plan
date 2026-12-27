"""D0 · 开工前的环境体检：本周依赖的 PyTorch 能力，这台机器上到底哪些能用（约 1 分钟）

查 5 件事：
  1. 显卡与 PyTorch 版本
  2. F.scaled_dot_product_attention 的四个后端，哪个能用、不能用的是为什么
  3. 不限定后端时默认跑的是哪个 kernel
  4. GQA / MQA 走融合 kernel 的条件：enable_gqa 的坑，以及 MQA 的 stride-0 技巧
  5. D6 要用的自定义算子 / Dynamo / Triton 在不在

用法：conda run -n swift python -X utf8 plan-c/w6-attention-kv-cache/d0_sdpa_backends.py
"""
import math
import shutil
import warnings

import torch
import torch.backends.cuda as bc
import torch.nn.functional as F
from torch.nn.attention import SDPAParams, SDPBackend, sdpa_kernel
from torch.profiler import ProfilerActivity, profile

dev = "cuda"
torch.manual_seed(0)


def sdpa_only(bk, q, k, v, **kw):
    with sdpa_kernel([bk]):
        return F.scaled_dot_product_attention(q, k, v, **kw)


def cuda_kernel_kinds(fn):
    """跑一次，把发出的 CUDA kernel 归类计数。"""
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    out: dict[str, int] = {}
    for e in prof.events():
        if e.device_type.name != "CUDA":
            continue
        n = e.name.lower()
        for key in ("fmha", "cudnn", "gemv", "gemm", "direct_copy", "bfloat16_copy", "softmax"):
            if key in n:
                out[key] = out.get(key, 0) + 1
                break
    return out


def bench(fn, iters=5, warm=5, reps=5):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ms = []
    for _ in range(reps):
        st, en = torch.cuda.Event(True), torch.cuda.Event(True)
        st.record()
        for _ in range(iters):
            fn()
        en.record()
        torch.cuda.synchronize()
        ms.append(st.elapsed_time(en) / iters)
    ms.sort()
    return ms[len(ms) // 2]


print("=" * 78)
print("1. 环境")
print("=" * 78)
p = torch.cuda.get_device_properties(0)
print(f"torch {torch.__version__} | {torch.cuda.get_device_name(0)} | cc {p.major}.{p.minor} | "
      f"{p.multi_processor_count} 个 SM | L2 {p.L2_cache_size >> 20} MB | 显存 {p.total_memory >> 20} MiB")

print()
print("=" * 78)
print("2. SDPA 四个后端（bf16，4 维，head_dim=128）：能不能用、为什么")
print("=" * 78)
q = torch.randn(1, 8, 256, 128, device=dev, dtype=torch.bfloat16)
params = SDPAParams(q, q, q, None, 0.0, False, False)
for name, fn_name in [("FLASH_ATTENTION", "can_use_flash_attention"), ("EFFICIENT_ATTENTION", "can_use_efficient_attention"),
                      ("CUDNN_ATTENTION", "can_use_cudnn_attention")]:
    bk = getattr(SDPBackend, name)
    ok = bool(getattr(bc, fn_name)(params))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            sdpa_only(bk, q, q, q)
            ran = "跑得起来"
        except Exception as e:  # noqa: BLE001
            ran = f"跑不起来（{type(e).__name__}）"
    msgs = sorted({str(x.message).split(" (Triggered")[0] for x in w
                   if "not used because" not in str(x.message) and "runtime disabled" not in str(x.message)})
    print(f"{name:20s} 判定 {'可用' if ok else '不可用'}，{ran}" + (f"  原因：{' / '.join(msgs)}" if not ok and msgs else ""))
sdpa_only(SDPBackend.MATH, q, q, q)
print(f"{'MATH':20s} 判定 可用（纯 PyTorch 算子拼出来的，永远能跑，但不是融合 kernel）")

print()
print("=" * 78)
print("3. 不限定后端时，默认跑的是哪个 kernel")
print("=" * 78)
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    F.scaled_dot_product_attention(q, q, q)
    torch.cuda.synchronize()
for n in sorted({e.name for e in prof.events() if e.device_type.name == "CUDA"}):
    print("   ", n[:120])
print("   → 名字里带 fmha_cutlass 的是 mem-efficient（CUTLASS）kernel。")

print()
print("=" * 78)
print("4. GQA / MQA 怎样才能走融合 kernel（decode：B=2，S=16384，32 个 Q 头，D=128）")
print("=" * 78)
del q
for KV in [4, 1]:
    B, Hq, S, D = 2, 32, 16384, 128
    g = Hq // KV
    k = torch.randn(B, KV, S, D, device=dev, dtype=torch.bfloat16)
    v = torch.randn(B, KV, S, D, device=dev, dtype=torch.bfloat16)
    q = torch.randn(B, Hq, 1, D, device=dev, dtype=torch.bfloat16)
    kv_bytes = 2 * B * KV * S * D * 2
    print(f"--- KV 头 {KV} 个（每 {g} 个 Q 头共享一个 KV 头）；K/V 共 {kv_bytes / 1e6:.0f} MB，"
          f"按 315 GB/s 读一遍要 {kv_bytes / 315e9 * 1e3:.3f} ms")
    ref = torch.empty(B, KV, g, 1, D, device=dev)             # fp32 参考：按组循环，不复制 K/V
    q4 = q.view(B, KV, g, 1, D).float()
    for gi in range(g):
        s = (q4[:, :, gi] @ k.float().transpose(-1, -2)) / math.sqrt(D)
        ref[:, :, gi] = torch.softmax(s, -1) @ v.float()
    ref = ref.reshape(B, Hq, 1, D)

    cases = [("enable_gqa=True，不限定后端", lambda: F.scaled_dot_product_attention(q, k, v, enable_gqa=True)),
             ("enable_gqa=True + 只许 cuDNN", lambda: sdpa_only(SDPBackend.CUDNN_ATTENTION, q, k, v, enable_gqa=True))]
    if KV == 1:
        kx, vx = k.expand(B, Hq, S, D), v.expand(B, Hq, S, D)   # 头维 stride = 0：不复制，只有 KV=1 做得到
        print(f"    expand 视图的 shape {tuple(kx.shape)}，stride {tuple(kx.stride())}（头那一维是 0）")
        cases += [("expand 视图，不限定后端", lambda: F.scaled_dot_product_attention(q, kx, vx)),
                  ("expand 视图 + 只许 mem-efficient", lambda: sdpa_only(SDPBackend.EFFICIENT_ATTENTION, q, kx, vx)),
                  ("expand 视图 + 只许 cuDNN", lambda: sdpa_only(SDPBackend.CUDNN_ATTENTION, q, kx, vx))]
    for name, fn in cases:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        try:
            o = fn()
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001
            print(f"{name:34s} 跑不起来：{type(e).__name__}: {str(e)[:60]}")
            continue
        peak = (torch.cuda.max_memory_allocated() - base) / 2**20
        ms = bench(fn)
        print(f"{name:34s} {ms:7.3f} ms  {kv_bytes / (ms / 1e3) / 1e9:6.1f} GB/s  额外显存峰值 {peak:7.1f} MiB  "
              f"误差 {(o.float() - ref).abs().max().item():.1e}  kernels {cuda_kernel_kinds(fn)}")
    del k, v, q, ref
    torch.cuda.empty_cache()
print("→ 读法：不限定后端时 enable_gqa 掉进了 MATH 路径 —— kernel 列表里是 copy + gemv + softmax，")
print("  还把 K/V 复制了 g 份（看额外显存那列）；只许 cuDNN 才是 1 个融合 kernel，而且最快。")
print("  MQA 还有个不依赖 enable_gqa 的写法：把 K/V 用 stride-0 的 expand 视图「假扩」成 32 个头（不复制），")
print("  两个融合后端都认 —— 但 mem-efficient 的 decode kernel 比 cuDNN 慢（D1 会量），所以结论不变：")
print("  本周所有 GQA/MQA 的 SDPA 调用都显式写 sdpa_kernel([SDPBackend.CUDNN_ATTENTION])。")

print()
print("=" * 78)
print("5. D6 要用的东西")
print("=" * 78)
print(f"torch.library.custom_op            : {'有' if hasattr(torch.library, 'custom_op') else '没有'}")
print(f"torch.library.opcheck              : {'有' if hasattr(torch.library, 'opcheck') else '没有'}")
print(f"torch._dynamo.explain              : {'有' if hasattr(torch._dynamo, 'explain') else '没有'}")
try:
    import triton

    print(f"triton                             : {triton.__version__}（inductor 可用）")
except Exception as e:  # noqa: BLE001
    print(f"triton                             : 没有（{type(e).__name__}）→ torch.compile 的 inductor 后端不可用，")
    print("                                     D6 只用到 Dynamo 和 aot_eager 两层")
for be in ["eager", "aot_eager", "inductor"]:
    try:
        torch.compile(lambda x: x * 2, backend=be)(torch.randn(4, device=dev))
        print(f"torch.compile(backend={be!r:10s})     : 能跑")
    except Exception as e:  # noqa: BLE001
        print(f"torch.compile(backend={be!r:10s})     : 跑不起来（{type(e).__name__}）")
print(f"nsys 在 PATH 里                    : {shutil.which('nsys') or '不在（用 README 里给的完整路径）'}")
