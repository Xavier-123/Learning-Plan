"""D4 · FlashDecoding：decode 阶段的并行度从哪来

decode 时 Q 只有 1 行。FlashAttention 的 grid 是 (B, H, ceil(1/Br)) = (B, H, 1)：
一个 CTA 串行扫完这个头的整条 KV —— B 小、KV 头少的时候，26 个 SM 大部分在闲着。
FlashDecoding 把 KV 长度也切进 grid 的第三维：grid = (B, H_kv, num_splits)，
每段各算各的（还是 online softmax），最后用一个很小的 merge kernel 合并。

四段：
  1. 并行度算术：CTA 个数 = B × KV 头 × splits，对照 26 个 SM
  2. 纯 PyTorch 的 split-KV：三种合并写法（其中一种是错的）+ 在 PyTorch 层面切了到底快不快
  3. 用 cuDNN 的 decode kernel 测 batch 缩放：B=1 的 KV 切 4 段，形状上等价于 B=4
  4. KV 长度缩放：什么情况下 decode 喂不满带宽（FlashDecoding 的适用区间）
（第 3、4 段都用 CUDA Graph 回放计时，去掉 CPU 侧 launch 开销。）

用法：conda run -n swift python -X utf8 plan-c/w6-attention-kv-cache/d4_flash_decoding.py [段号]
"""
import math
import sys

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

dev = "cuda"
torch.manual_seed(0)
SMS = 26
HBM_BW = 315e9
Hq, KV, D = 32, 8, 128   # Llama-3-8B / Qwen3-8B 的头配置：32 个 Q 头、8 个 KV 头


def bench(fn, iters=10, warm=5, reps=5):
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


def bench_graph(fn, iters=50, reps=5):
    """把 fn 录成 CUDA Graph 再回放：去掉 CPU 侧的 launch 开销，只量 GPU 时间。

    decode 的 kernel 只有几十微秒，直接 eager 计时量到的大半是 CPU 在发 kernel（第 4 周见过同一件事）。
    """
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()
    ms = []
    for _ in range(reps):
        st, en = torch.cuda.Event(True), torch.cuda.Event(True)
        st.record()
        for _ in range(iters):
            graph.replay()
        en.record()
        torch.cuda.synchronize()
        ms.append(st.elapsed_time(en) / iters)
    ms.sort()
    return ms[len(ms) // 2]


# =============================================================================
def sec1():
    print("=" * 72)
    print(f"1. 并行度算术：grid = (B, KV 头, splits)，这张卡有 {SMS} 个 SM")
    print("=" * 72)
    print(f"{'模型':22s} {'KV头':>4s} " + " ".join(f"{'B=' + str(b):>10s}" for b in [1, 2, 4, 8, 16, 32]))
    for name, kv in [("Qwen2.5-7B", 4), ("Llama-3-8B / Qwen3-8B", 8), ("Mistral-7B", 8), ("MHA（32 头）", 32)]:
        cells = [f"{b * kv:4d}({min(b * kv / SMS, 1.0):4.0%})" for b in [1, 2, 4, 8, 16, 32]]
        print(f"{name:22s} {kv:4d} " + " ".join(f"{c:>10s}" for c in cells))
    print("格式：CTA 个数（按每 SM 常驻 1 个 CTA 估的 SM 占用上限，封顶 100%）。")
    print("→ B=1 时 Llama-3-8B 只有 8 个 CTA，最多喂饱 8 个 SM；Qwen2.5-7B 更惨，只有 4 个。")
    print("  切成 8 段：8×8 = 64 个 CTA，26 个 SM 才排满 —— 这就是 FlashDecoding 的全部动机。")
    print("  反过来，B×KV 头 已经远超 26 的场合（比如 B=32 的 MHA），再切 KV 只会增加合并的开销，")
    print("  所以 vLLM 的 decode kernel 把 splits 当参数（NUM_KV_SPLITS），按 B 和 KV 长度动态决定。")


# =============================================================================
def decode_split(q, k, v, nsplit):
    """split-KV 版 decode。q [B,Hq,1,D]，k/v [B,KV,L,D]，沿 L 切 nsplit 段。

    每段在显存里是完整的，所以段内直接用「减 max 的 softmax」。注意：**每段减的是自己的局部 max**，
    所以每段要带三样东西出来：局部输出 o、指数和 l、局部 max m。
    """
    B_, KV_, L, D_ = k.shape
    g = q.shape[1] // KV_
    Ls = L // nsplit
    ks = k.view(B_, KV_, nsplit, Ls, D_)
    vs = v.view(B_, KV_, nsplit, Ls, D_)
    scale = 1 / math.sqrt(D_)
    outs, ls, mses = [], [], []
    for gi in range(g):                                   # 对 g 循环：不把 K/V 复制 g 份
        s = torch.einsum("bkd,bksld->bksl", q.view(B_, KV_, g, D_)[:, :, gi], ks) * scale
        m = s.amax(-1)                                    # [B,KV,nsplit]  局部 max
        e = torch.exp(s.float() - m[..., None])
        l = e.sum(-1)                                     # [B,KV,nsplit]  相对局部 max 的指数和
        outs.append(torch.einsum("bksl,bksld->bksd", e.to(v.dtype), vs) / l[..., None])
        ls.append(l)
        mses.append(m)
    return torch.stack(outs, 3), torch.stack(ls, 3), torch.stack(mses, 3)   # [B,KV,nsplit,g,(D)]


def combine_by_ml(o_s, l_s, m_s):
    """写法一（对）：先把各段的 l 换算到全局 max 上，再按 l 加权 —— 就是 D2 的 merge。"""
    m = m_s.amax(2, keepdim=True)                         # [B,KV,1,g] 全局 max
    l = l_s * torch.exp(m_s - m)                          # 基准不同的 l 换算到同一个基准
    return (o_s * (l / l.sum(2, keepdim=True))[..., None]).sum(2)


def combine_by_lse(o_s, l_s, m_s):
    """写法二（对）：逐对合并，照抄 vLLM triton_merge_attn_states.py:166-206 的 LSE 公式。"""
    lse = m_s + torch.log(l_s)                            # log-sum-exp = m + log l
    out_lse = torch.full_like(lse[:, :, 0], -math.inf)
    out = torch.zeros_like(o_s[:, :, 0])
    for s_ in range(o_s.shape[2]):
        max_lse = torch.maximum(out_lse, lse[:, :, s_])
        p_se, s_se = torch.exp(out_lse - max_lse), torch.exp(lse[:, :, s_] - max_lse)
        out_se = p_se + s_se
        out = out * (p_se / out_se)[..., None] + o_s[:, :, s_] * (s_se / out_se)[..., None]
        out_lse = torch.log(out_se) + max_lse
    return out


def combine_l_only_wrong(o_s, l_s):
    """反例（错）：只按 l 加权，不管各段 max 不同。我写这个脚本的第一版就是这么错的。"""
    w = l_s / l_s.sum(2, keepdim=True)
    return (o_s * w[..., None]).sum(2)


def sec2():
    print()
    print("=" * 72)
    print("2. 纯 PyTorch 的 split-KV：三种合并 + 切了到底快不快（B=1, L=65536, 32 Q 头 / 8 KV 头 / D=128）")
    print("=" * 72)
    B_, L = 1, 65536
    k = torch.randn(B_, KV, L, D, device=dev, dtype=torch.bfloat16)
    v = torch.randn(B_, KV, L, D, device=dev, dtype=torch.bfloat16)
    q = torch.randn(B_, Hq, 1, D, device=dev, dtype=torch.bfloat16)
    kv_bytes = 2 * B_ * KV * L * D * 2
    g = Hq // KV
    ref = torch.empty(B_, KV, g, 1, D, device=dev)       # fp32 参考值：整条 KV 一次算完
    q4 = q.view(B_, KV, g, 1, D).float()
    for gi in range(g):
        s = (q4[:, :, gi] @ k.float().transpose(-1, -2)) / math.sqrt(D)
        ref[:, :, gi] = torch.softmax(s, -1) @ v.float()
    ref = ref.reshape(B_, Hq, 1, D)

    print(f"参考输出最大绝对值 {ref.abs().max().item():.4f}（q、k 是标准正态，softmax 很平，输出本来就这么小）")
    print(f"{'splits':>6s} {'每段长度':>8s} {'(m,l) 合并':>11s} {'LSE 合并':>10s} {'只按 l 加权(错)':>15s} "
          f"{'CTA 数':>6s} {'实测 ms':>8s}")
    for nsplit in [1, 2, 4, 8, 16, 32]:
        o_s, l_s, m_s = decode_split(q, k, v, nsplit)

        def err(o):
            return (o.reshape(B_, Hq, 1, D) - ref).abs().max().item()

        ms = bench(lambda: combine_by_ml(*decode_split(q, k, v, nsplit)), iters=5)
        print(f"{nsplit:6d} {L // nsplit:8d} {err(combine_by_ml(o_s, l_s, m_s)):11.2e} "
              f"{err(combine_by_lse(o_s, l_s, m_s)):10.2e} {err(combine_l_only_wrong(o_s, l_s)):15.2e} "
              f"{B_ * KV * nsplit:6d} {ms:8.3f}")
    o_s, l_s, m_s = decode_split(q, k, v, 2)
    b_, kv_, gi_ = 0, 0, 0
    print(f"n_splits=2 时同一个头：(m0, l0) = ({m_s[b_, kv_, 0, gi_]:.2f}, {l_s[b_, kv_, 0, gi_]:.0f})，"
          f"(m1, l1) = ({m_s[b_, kv_, 1, gi_]:.2f}, {l_s[b_, kv_, 1, gi_]:.0f})")
    print("→ 前两种写法的误差在 1e-4（bf16 噪声）；最后一列错了四成。两段的局部 max 不同，")
    print("  l 的基准就不同，直接加权是在把两个不同尺度上的数相加 —— 必须先换算到同一个 max。")
    print("  这就是 online softmax 要同时带 m 和 l 的原因，也是 D2 那张追踪表里 α 的来历。")
    print(f"→ KV 共 {kv_bytes / 1e6:.0f} MB，按 315 GB/s 的下限是 {kv_bytes / HBM_BW * 1e3:.3f} ms；")
    print("  PyTorch 版 3.4-3.9 ms，而且切多少段都差不多：这里的矩阵乘是 cuBLAS 的 batched GEMV，")
    print("  它本来就按输出元素并行，不存在「一个 CTA 串行扫完整条 KV」的问题，切了只是多几个 kernel。")
    print("  切分的收益只发生在融合 kernel 里 —— 那里并行的唯一来源就是 grid。")
    del k, v, q, ref
    torch.cuda.empty_cache()


def sec3():
    print()
    print("=" * 72)
    print("3. 融合 kernel 的 batch 缩放（cuDNN decode，L=65536）：B=1 切 4 段 ≈ 形状变成 B=4")
    print("=" * 72)
    L = 65536
    print(f"{'B':>3s} {'KV 字节':>10s} {'实测 ms':>8s} {'有效 GB/s':>9s} {'相对 B=1':>8s} {'CTA 数(B×8)':>11s}")
    base = None
    for B_ in [1, 2, 4, 8, 16]:
        k = torch.randn(B_, KV, L, D, device=dev, dtype=torch.bfloat16)
        v = torch.randn(B_, KV, L, D, device=dev, dtype=torch.bfloat16)
        q = torch.randn(B_, Hq, 1, D, device=dev, dtype=torch.bfloat16)

        def fn():
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
                return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

        kv_bytes = 2 * B_ * KV * L * D * 2
        ms = bench_graph(fn, iters=20)
        base = base or ms
        print(f"{B_:3d} {kv_bytes / 1e9:7.3f} GB {ms:8.3f} {kv_bytes / (ms / 1e3) / 1e9:9.1f} "
              f"{ms / base:7.2f}× {B_ * KV:11d}")
        del k, v, q
        torch.cuda.empty_cache()
    print("→ 时间随 B 线性涨（每字节 KV 的耗时不变）。在 L=65536 这么长的 KV 上，B=1 的 8 个工作项")
    print("  已经把 HBM 带宽用满（330-370 GB/s，贴着纯读带宽），再切 KV 也不会更快 —— 带宽才是上限。")
    print("  那什么时候并行度才是瓶颈？第 5 段把字节数固定住，只改 KV 头数。")


def sec4():
    print()
    print("=" * 72)
    print("4. KV 长度缩放（cuDNN decode，B=1）：短 KV 才是 FlashDecoding 的主场")
    print("=" * 72)
    print(f"{'L':>7s} {'KV 字节':>10s} {'GPU µs':>8s} {'有效 GB/s':>9s} {'/理想':>6s} {'eager µs':>9s}  工作项 B×KV头")
    for L in [1024, 2048, 4096, 8192, 16384, 32768, 65536]:
        k = torch.randn(1, KV, L, D, device=dev, dtype=torch.bfloat16)
        v = torch.randn(1, KV, L, D, device=dev, dtype=torch.bfloat16)
        q = torch.randn(1, Hq, 1, D, device=dev, dtype=torch.bfloat16)

        def fn():
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
                return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

        kv_bytes = 2 * KV * L * D * 2
        us = bench_graph(fn, iters=50) * 1e3
        eager_us = bench(fn, iters=50) * 1e3
        ideal_us = kv_bytes / HBM_BW * 1e6
        print(f"{L:7d} {kv_bytes / 1e6:7.1f} MB {us:8.1f} {kv_bytes / (us / 1e6) / 1e9:9.1f} "
              f"{ideal_us / us:6.2f}× {eager_us:9.1f}  {1 * KV}")
        del k, v, q
        torch.cuda.empty_cache()
    print("→ 三个现象：")
    print("  (1) GPU 时间有个 ~27 µs 的地板（L=1024 和 L=4096 几乎一样快）：kernel 再小也要花这么多，")
    print("      这是延迟，不是带宽 —— 单请求短上下文的 decode 注意力就卡在这个地板上。")
    print("  (2) L ≤ 8K 时「有效 GB/s」超过了 HBM：工作集 ≤ 34 MB，回放时 KV 一直待在 32 MB 的 L2 里")
    print("      （第 4 周讲过的 L2 假象）。真实 decode 每层都会被别的层的读写挤出 L2，这几行不能当带宽看。")
    print("  (3) L ≥ 16K 才是真正的 HBM 受限区：330-355 GB/s，贴着纯读带宽。")
    print("  eager 列是同一个调用不走 CUDA Graph 的时间：kernel 小的时候是 GPU 时间的 3-5 倍，全是 CPU 在")
    print("  发 kernel —— 这就是 vLLM 对 decode 用 CUDA Graph 的原因（第 7 周展开）。")


def sec5():
    print()
    print("=" * 72)
    print("5. 固定 KV 总量（67 MB，远大于 L2），只改并行度：B=1，32 个 Q 头，KV 头从 32 减到 1")
    print("=" * 72)
    print(f"{'KV 头':>5s} {'L':>7s} {'每组 Q 头':>8s} {'GPU µs':>7s} {'有效 GB/s':>9s} {'/理想':>6s}  工作项 B×KV头")
    for kv in [32, 16, 8, 4, 2, 1]:
        L = 16384 * 8 // kv
        k = torch.randn(1, kv, L, D, device=dev, dtype=torch.bfloat16)
        v = torch.randn(1, kv, L, D, device=dev, dtype=torch.bfloat16)
        q = torch.randn(1, Hq, 1, D, device=dev, dtype=torch.bfloat16)

        def fn():
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
                return F.scaled_dot_product_attention(q, k, v, enable_gqa=True)

        kv_bytes = 2 * kv * L * D * 2
        us = bench_graph(fn, iters=50) * 1e3
        ideal_us = kv_bytes / HBM_BW * 1e6
        print(f"{kv:5d} {L:7d} {Hq // kv:8d} {us:7.1f} {kv_bytes / (us / 1e6) / 1e9:9.1f} "
              f"{ideal_us / us:6.2f}×  {1 * kv}")
        del k, v, q
        torch.cuda.empty_cache()
    print("→ 怎么读：每一行要读的字节完全一样。如果时间随 KV 头减少而变长，说明并行的来源就是")
    print("  「(请求, KV 头)」这些工作项 —— 工作项太少时访存并发不够，喂不满 HBM。")
    print("  这时把每个工作项的 KV 再切成几段（FlashDecoding），就能把工作项数补回来。")


if __name__ == "__main__":
    want = sys.argv[1] if len(sys.argv) > 1 else "12345"
    for n in "12345":
        if n in want:
            globals()[f"sec{n}"]()
