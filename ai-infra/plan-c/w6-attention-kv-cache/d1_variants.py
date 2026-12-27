"""D1 · 注意力变体：MHA / GQA / MQA / MLA

四段：
  1. 等价性   —— GQA/MQA 就是「KV 头被若干 Q 头共享」的 MHA，三种写法数值必须一致
  2. KV 显存  —— 用真实模型的 config 算每 token 的 KV 字节数，和「同规格 MHA」比
  3. 解码带宽 —— decode 一步要读多少 KV、实测耗时、折成有效带宽
  3b. SDPA 的 enable_gqa=True 在这个 torch 里到底做了什么（抓 kernel 名）
  4. MLA      —— 低秩压缩 + 权重吸收的代数恒等式（float64 验证）

环境：Windows `swift`（torch 2.13.0+cu132，RTX 5060 Laptop 8 GB）
用法：conda run -n swift python -X utf8 plan-c/w6-attention-kv-cache/d1_variants.py [段号]
      段号可选 1 / 2 / 3 / 3b / 4，不给就全跑（第 3 段最吃显存，约 2.5 GB）
"""
import math
import sys

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

dev = "cuda"
torch.manual_seed(0)
GiB = 1024**3
HBM_BW = 315e9  # 第 4 周 D1 实测的读写带宽（315 GB/s → B/s）
B, L, Hq, D = 8, 16384, 32, 128   # 第 3 / 3b 段的形状


def bench(fn, iters=10, warm=5, reps=5):
    """5 轮、每轮 iters 次，取中位数。笔记本有功耗墙，单轮数字会抖。"""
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


def sec1():
    print("=" * 72)
    print("1. 等价性：展开 KV 头版 / 分组 einsum 版 / SDPA(enable_gqa) 版")
    print("=" * 72)

    def attn_repeat(q, k, v):
        """把 KV 头复制到和 Q 头一样多，再按普通 MHA 算。"""
        g = q.shape[1] // k.shape[1]
        if g > 1:
            k = k.repeat_interleave(g, dim=1)
            v = v.repeat_interleave(g, dim=1)
        s = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        return torch.softmax(s, dim=-1) @ v

    def attn_grouped(q, k, v):
        """不复制：Q 头按所属 KV 组重排成 [B, KV, g, ...]。kv_head = q_head // g"""
        B_, Hq_, S, D_ = q.shape
        KV = k.shape[1]
        g = Hq_ // KV
        q5 = q.view(B_, KV, g, S, D_)
        s = torch.einsum("bkgsd,bkld->bkgsl", q5, k) / math.sqrt(D_)
        p = torch.softmax(s, dim=-1)
        o = torch.einsum("bkgsl,bkld->bkgsd", p, v)
        return o.reshape(B_, Hq_, S, D_)

    B_, Hq_, S, D_ = 2, 8, 16, 64
    q = torch.randn(B_, Hq_, S, D_, device=dev)
    for name, KV in [("GQA (KV=4，每组 2 个 Q 头)", 4), ("MQA (KV=1，8 个 Q 头共享)", 1)]:
        k = torch.randn(B_, KV, S, D_, device=dev)
        v = torch.randn(B_, KV, S, D_, device=dev)
        a = attn_repeat(q, k, v)
        b = attn_grouped(q, k, v)
        # 小张量 + fp32：这里只验数学，SDPA 走哪个后端无所谓（cuDNN 后端只收 fp16/bf16，
        # 实测传 fp32 报 Expected ... dtype: {Half, BFloat16}）
        c = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        print(name)
        print(f"   展开版 vs 分组版 最大绝对误差 : {(a - b).abs().max().item():.3e}")
        print(f"   展开版 vs SDPA   最大绝对误差 : {(a - c).abs().max().item():.3e}")
        print(f"   K、V 张量合计 {2 * KV * S * D_ * 4:6d} B；若 Q 头各存一份是 "
              f"{2 * Hq_ * S * D_ * 4:6d} B → KV 只剩 {KV / Hq_:.3f}")


def sec2():
    print()
    print("=" * 72)
    print("2. 每 token 的 KV Cache 字节数（BF16）与「同规格 MHA」的节省倍数")
    print("=" * 72)
    # 2026-12-24 用 d0_fetch_configs.py 从 HF 拉到的真实 config（Llama-3-8B 是 gated 仓库，手填）
    configs = [
        # 名称,                       层数 L, Q 头 H, KV 头, 头维 d, 类型
        ("Qwen2.5-0.5B",             24, 14,  2,  64, "GQA"),
        ("Qwen2.5-7B",               28, 28,  4, 128, "GQA"),
        ("Qwen3-8B",                 36, 32,  8, 128, "GQA"),
        ("Mistral-7B-v0.1",          32, 32,  8, 128, "GQA"),
        ("Llama-3-8B（手填）",        32, 32,  8, 128, "GQA"),
        ("DeepSeek-V2-Lite",         27, 16, 16, 128, "MLA"),
        ("DeepSeek-V3 / R1",         61, 128, 128, 128, "MLA"),
    ]
    print(f"{'模型':22s} {'KV/token':>10s} {'同规格 MHA':>12s} {'省':>6s}  4K×B16    32K×B1")
    for name, L_, H, KV, d, kind in configs:
        mha = 2 * L_ * H * d * 2                       # K + V
        if kind == "GQA":
            real = 2 * L_ * KV * d * 2
        else:                                         # MLA：只存 c_kv(512) + k_rope(64)
            real = L_ * (512 + 64) * 2
        print(f"{name:22s} {real:8d} B  {mha:9d} B  {mha / real:5.1f}×  "
              f"{real * 4096 * 16 / GiB:6.2f} GiB  {real * 32768 / 2**20:7.1f} MiB")

    print()
    print("MLA 的参照系（每层每 token 缓存的元素个数，BF16 下 ×2 字节）：")
    for tag, elems in [("同规格 MHA（DeepSeek-V3 的 128 头）", 2 * 128 * 128),
                       ("GQA-8", 2 * 8 * 128),
                       ("MLA：c_kv 512 + k_rope 64", 512 + 64),
                       ("MQA：1 个共享 KV 头", 2 * 128)]:
        print(f"   {tag:34s} {elems:6d}")
    print("   → MLA 比同规格 MHA 小 57 倍、比 GQA-8 还小，但比 MQA 大 2.25 倍；")
    print("     它的卖点不是「最小」，而是「接近 MHA 的质量 + 比 GQA-8 还省」")


def sec3():
    print()
    print("=" * 72)
    print("3. decode 一步的注意力：读多少 KV、实测多久、有效带宽多少")
    print("=" * 72)
    print(f"形状：B={B}，KV 长度 L={L}，Q 头 {Hq}，头维 {D}，BF16；工作集都大于 32 MB 的 L2")

    def decode_expand(q, k, v):
        g = q.shape[1] // k.shape[1]
        if g > 1:
            k = k.repeat_interleave(g, dim=1)
            v = v.repeat_interleave(g, dim=1)
        s = (q @ k.transpose(-1, -2)) / math.sqrt(D)
        p = torch.softmax(s.float(), dim=-1).to(v.dtype)
        return p @ v

    def decode_grouped(q, k, v):
        """对 g 做 Python 循环：每个组员单独一轮 GEMV，不复制 K/V。"""
        B_, Hq_, _, D_ = q.shape
        g = Hq_ // k.shape[1]
        kT = k.transpose(-1, -2)
        outs = []
        for gi in range(g):                              # 第 gi 个循环处理 Q 头 {gi, gi+g, gi+2g, ...}
            s = (q[:, gi::g] @ kT) / math.sqrt(D_)        # [B, KV, 1, L]
            p = torch.softmax(s.float(), dim=-1).to(v.dtype)
            outs.append(p @ v)
        return torch.stack(outs, dim=2).reshape(B_, Hq_, 1, D_)

    def sdpa_backend(bk):
        def fn(q, k, v):
            with sdpa_kernel([bk]):
                return F.scaled_dot_product_attention(q, k, v)
        return fn

    def sdpa_gqa_cudnn(q, k, v):
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

    print(f"{'变体':5s} {'实现':24s} {'KV 字节':>9s} {'实测 ms':>8s} {'有效 GB/s':>9s} "
          f"{'峰值 MiB':>8s} {'/理想':>6s}")
    for tag, KV in [("MHA", 32), ("GQA", 8), ("MQA", 1)]:
        k = torch.randn(B, KV, L, D, device=dev, dtype=torch.bfloat16)
        v = torch.randn(B, KV, L, D, device=dev, dtype=torch.bfloat16)
        q = torch.randn(B, Hq, 1, D, device=dev, dtype=torch.bfloat16)
        kv_bytes = 2 * B * KV * L * D * 2
        ideal_ms = kv_bytes / HBM_BW * 1e3
        ref = decode_grouped(q.float(), k.float(), v.float())
        impls = [("展开成 MHA 再算", decode_expand), ("分组循环（不复制）", decode_grouped)]
        if KV == Hq:
            impls += [("SDPA mem-efficient", sdpa_backend(SDPBackend.EFFICIENT_ATTENTION)),
                      ("SDPA cuDNN", sdpa_backend(SDPBackend.CUDNN_ATTENTION))]
        else:  # mem-efficient + enable_gqa 在这个 torch 里报 No available kernel（见 3b），只能走 cuDNN
            impls += [("SDPA cuDNN + enable_gqa", sdpa_gqa_cudnn)]
        for impl_name, fn in impls:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            o = fn(q, k, v)
            err = (o.float() - ref).abs().max().item()
            peak = (torch.cuda.max_memory_allocated() - base) / 2**20
            ms = bench(lambda: fn(q, k, v), iters=5)
            print(f"{tag:5s} {impl_name:24s} {kv_bytes / 1e9:6.3f} GB {ms:8.3f} "
                  f"{kv_bytes / (ms / 1e3) / 1e9:9.1f} {peak:8.1f} {ideal_ms / ms:6.2f}×"
                  f"  (误差 {err:.1e})")
        print(f"      → 理想下限 = {kv_bytes / 1e9:.3f} GB / 315 GB/s = {ideal_ms:.3f} ms")
        del k, v, q, ref
        torch.cuda.empty_cache()
    print("→ 读法：「有效 GB/s」= KV 字节 ÷ 实测时间。只有 kernel 原生支持分组时，")
    print("  GQA/MQA 的时间才随 KV 字节等比例下降（cuDNN 那一行）。其余写法要么先把 K/V 复制展开，")
    print("  要么每个 Q 头组各扫一遍 K/V —— 省下的显存还在，省下的带宽没了。")


def sec3b():
    print()
    print("3b. SDPA 的 enable_gqa=True 到底做了什么？（B=1，抓 kernel 名）")
    print("-" * 72)
    from torch.profiler import ProfilerActivity, profile  # noqa: E402

    B1 = 1
    k = torch.randn(B1, 8, L, D, device=dev, dtype=torch.bfloat16)
    v = torch.randn(B1, 8, L, D, device=dev, dtype=torch.bfloat16)
    q = torch.randn(B1, 32, 1, D, device=dev, dtype=torch.bfloat16)

    def sdpa_gqa(q, k, v):
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

    def sdpa_gqa_cudnn(q, k, v):
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

    def sdpa_manual(q, k, v):
        g = q.shape[1] // k.shape[1]
        return F.scaled_dot_product_attention(
            q, k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1))

    kv_mib = 2 * k.numel() * 2 / 2**20
    print(f"K、V 本身 {kv_mib:.0f} MiB（8 个 KV 头）；若展开成 32 个 Q 头各一份 = {kv_mib * 4:.0f} MiB")
    for name, fn in [("enable_gqa=True（不限定后端）", sdpa_gqa),
                     ("enable_gqa=True + 限定 cuDNN", sdpa_gqa_cudnn),
                     ("手工 repeat_interleave 后再 SDPA", sdpa_manual)]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        fn(q, k, v)
        peak = (torch.cuda.max_memory_allocated() - base) / 2**20
        ms = bench(lambda: fn(q, k, v), iters=5)
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn(q, k, v)
            torch.cuda.synchronize()
        kinds: dict[str, int] = {}
        for e in prof.events():
            if e.device_type.name != "CUDA":
                continue
            n = e.name.lower()
            for key in ("fmha", "cudnn", "gemv", "gemm", "direct_copy", "bfloat16_copy", "softmax"):
                if key in n:
                    kinds[key] = kinds.get(key, 0) + 1
                    break
        print(f"{name:30s} {ms:8.3f} ms   峰值 {peak:8.1f} MiB   kernels: "
              + (", ".join(f"{a}×{b}" for a, b in kinds.items()) or "(见源码 kernel 名)"))
    print("→ 不限定后端时跑的是 cuBLAS gemv×2 + softmax + 一堆 copy：回退到了 MATH 后端，")
    print("  而且 K/V 先被复制展开（峰值 ≫ K/V 本身）。限定 mem-efficient 直接报 No available kernel。")
    print("  只有 cuDNN 这一条路在这个 torch 里给出了融合的 GQA kernel。")
    print("  真正的 GQA kernel 不复制 K/V：vLLM 的 Triton decode 里是 cur_kv_head = cur_head // kv_group_num。")
    del k, v, q
    torch.cuda.empty_cache()


def sec4():
    print()
    print("=" * 72)
    print("4. MLA：显式展开 K/V  vs  把 W_UK / W_UV 吸收进 Q / O（float64 验证恒等）")
    print("=" * 72)
    # DeepSeek-V2-Lite 的维度：d=2048, H=16, c_kv=512, d_nope=128, d_rope=64, d_v=128
    Sq, Sl, H, d_model, dc, d_nope, d_rope, d_v = 6, 10, 16, 2048, 512, 128, 64, 128
    dt = torch.float64
    g = torch.Generator().manual_seed(0)
    h_q = torch.randn(Sq, d_model, dtype=dt, generator=g)       # query 侧 hidden
    h_k = torch.randn(Sl, d_model, dtype=dt, generator=g)       # key 侧 hidden（要被缓存的那侧）

    def w(*shape):
        return torch.randn(*shape, dtype=dt, generator=g) / math.sqrt(shape[0])

    W_DKV, W_UK, W_UV = w(d_model, dc), w(dc, H, d_nope), w(dc, H, d_v)
    W_UQ, W_QR, W_KR = w(d_model, H, d_nope), w(d_model, H, d_rope), w(d_model, d_rope)

    q_nope = torch.einsum("sd,dhn->shn", h_q, W_UQ)             # [S,H,128]
    q_rope = torch.einsum("sd,dhr->shr", h_q, W_QR)             # [S,H,64]
    c_kv = h_k @ W_DKV                                           # [L,512]  ← 进 KV Cache 的东西
    k_rope = h_k @ W_KR                                          # [L,64]   ← 也进 KV Cache

    # (a) 显式：把 c_kv 解压回每个头的 K、V，再算注意力
    k_nope = torch.einsum("lc,chn->lhn", c_kv, W_UK)
    v_expl = torch.einsum("lc,chn->lhn", c_kv, W_UV)
    s_expl = (torch.einsum("shn,lhn->hsl", q_nope, k_nope)
              + torch.einsum("shr,lr->hsl", q_rope, k_rope))
    p = torch.softmax(s_expl, dim=-1)
    o_expl = torch.einsum("hsl,lhn->shn", p, v_expl)

    # (b) 吸收：不解压 K/V。q_nope 先乘 W_UK^T 进到 c_kv 空间；p 先乘 c_kv 再乘 W_UV
    q_abs = torch.einsum("shn,chn->shc", q_nope, W_UK)          # [S,H,512]
    s_abs = (torch.einsum("shc,lc->hsl", q_abs, c_kv)
             + torch.einsum("shr,lr->hsl", q_rope, k_rope))
    o_abs = torch.einsum("hsc,chn->shn", torch.einsum("hsl,lc->hsc", p, c_kv), W_UV)

    print(f"score   显式 vs 吸收 最大绝对误差 : {(s_expl - s_abs).abs().max().item():.3e}")
    print(f"softmax 显式 vs 吸收 最大绝对误差 : {(torch.softmax(s_abs, -1) - p).abs().max().item():.3e}")
    print(f"output  显式 vs 吸收 最大绝对误差 : {(o_expl - o_abs).abs().max().item():.3e}")
    print()
    print("代价对比：")
    print(f"   显式：算一个 score 乘加 d_nope + d_rope = {d_nope + d_rope} 个数；")
    print(f"         但每个历史 token 都要先把 c_kv 解压成 {H}×(d_nope+d_v) = {H * (d_nope + d_v)} 个数")
    print(f"   吸收：算一个 score 乘加 dc + d_rope = {dc + d_rope} 个数，"
          f"FLOPs 是显式的 {(dc + d_rope) / (d_nope + d_rope):.2f} 倍；")
    print(f"         换来 HBM 上每个 token 只读 {dc}+{d_rope} 个数 —— decode 是访存受限，这笔买卖划算")
    print(f"   副作用：吸收后每个头的 Q 变成 {dc}+{d_rope} 维、且各头的 W_UK 不同，")
    print("         没法像 GQA 那样把一组 Q 头打包进一个 CTA —— 需要专门的 MLA kernel")


if __name__ == "__main__":
    want = sys.argv[1] if len(sys.argv) > 1 else "123b4"
    for n in ["1", "2", "3", "3b", "4"]:
        if n in want:
            globals()[f"sec{n}"]()
