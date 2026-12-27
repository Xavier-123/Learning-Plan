"""D3 · FlashAttention 原理级复现（纯 PyTorch）—— 本周主项目

FlashAttention 的三个关键词，在这里各对应一段可验证的东西：
  Tiling          —— flash_attention() 的双层循环：外层 Q 块、内层 K/V 块
  Online Softmax  —— 每个 Q 块只带 m、l、acc 三个状态往前走（D2 讲过公式）
  Kernel Fusion   —— 真正省 HBM 的是这一步，而它**没法用 PyTorch 复现**，
                     只能量出来：看下面的「HBM 流量」表和显存峰值表

五段：
  1. 数值：naive / 纯 PyTorch flash / SDPA，三者必须一致（因果、非因果、GQA、非整除长度）
  2. 显存峰值：O(N²) vs O(N)
  3. 耗时与 TFLOPS（SDPA 两个后端 vs naive vs 纯 PyTorch flash）
  4. HBM 流量手算 + 分块大小扫描
  5. 因果掩码的块跳过省了多少

用法：conda run -n swift python -X utf8 plan-c/w6-attention-kv-cache/d3_flash_attention.py [段号]
"""
import math
import sys

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

dev = "cuda"
torch.manual_seed(0)
PEAK_TFLOPS = 30.0  # 第 4 周 D1 实测的 BF16 GEMM 峰值
MiB = 2**20


def bench(fn, iters=10, warm=5, reps=5):
    """5 轮取中位数（笔记本有功耗墙，单轮数字会抖）。"""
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


def peak_mib(fn):
    """跑一次 fn，返回 (结果, 峰值增量 MiB)。"""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn()
    peak = (torch.cuda.max_memory_allocated() - base) / MiB
    return out, peak


def naive_needs_mib(S, H=8, D=128):
    """bf16 naive 的峰值估算：分数矩阵 + masked_fill 的结果 + 布尔 mask。"""
    return H * S * S * 2 / MiB * 2 + S * S / MiB


def safe_to_run(need_mib):
    """这张卡显存溢出时不报 OOM、而是悄悄用系统内存（d0_vram_fallback.py 实测），得自己拦。"""
    free_mib = torch.cuda.mem_get_info()[0] / MiB
    return need_mib < 0.9 * free_mib


# =============================================================================
# 两个实现
# =============================================================================
def naive_attention(q, k, v, causal=False):
    """标准写法：S×S 的分数矩阵整个落在显存里，写一次、读回来、再写一次。"""
    s = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    if causal:
        S = q.shape[2]
        s = s.masked_fill(torch.ones(S, S, dtype=torch.bool, device=q.device).tril().logical_not(),
                          float("-inf"))
    return torch.softmax(s, dim=-1) @ v


def flash_attention(q, k, v, Br=128, Bc=128, causal=False, stats=None):
    """FlashAttention-2 的循环结构（外层 Q、内层 K/V），用 eager 算子拼出来。

    q, k, v: [B, H, S, D]
    每个 Q 块只带三样状态往前走：
        m_i  [B,H,br]   到目前为止见过的最大分数
        l_i  [B,H,br]   Σ exp(s - m_i)
        acc  [B,H,br,D] 未归一化的输出 Σ exp(s - m_i)·V
    stats: 可选 dict，传进来会记下内层循环跑了几次、其中几次需要 mask。
    """
    B, H, S, D = q.shape
    scale = 1 / math.sqrt(D)
    out = torch.empty(B, H, S, D, device=q.device, dtype=torch.float32)
    n_inner, n_masked = 0, 0
    for i in range(0, S, Br):
        qi = q[:, :, i:i + Br]                                  # 外层：这一块 Q 进「SRAM」
        br = qi.shape[2]
        m_i = qi.new_full((B, H, br), float("-inf"), dtype=torch.float32)
        l_i = torch.zeros_like(m_i)
        acc = torch.zeros(B, H, br, v.shape[-1], device=q.device, dtype=torch.float32)
        j_end = i + Br if causal else S                         # 因果：右下方的块整块不用算
        for j in range(0, j_end, Bc):
            kj, vj = k[:, :, j:j + Bc], v[:, :, j:j + Bc]      # 内层：这一块 K/V 进「SRAM」
            n_inner += 1
            s = (qi @ kj.transpose(-1, -2)).float() * scale     # [B,H,br,bc] 只活在这个块里
            if causal and j + Bc > i:                           # 只有压在对角线上的块要 mask
                rows = torch.arange(i, i + br, device=q.device)
                cols = torch.arange(j, j + kj.shape[2], device=q.device)
                s = s.masked_fill(rows[:, None] < cols[None, :], float("-inf"))
                n_masked += 1
            m_new = torch.maximum(m_i, s.amax(dim=-1))          # ← online softmax 更新，D2 的公式
            alpha = torch.exp(m_i - m_new)
            p = torch.exp(s - m_new[..., None])
            l_i = l_i * alpha + p.sum(dim=-1)
            acc = acc * alpha[..., None] + p.to(v.dtype) @ vj
            m_i = m_new
        out[:, :, i:i + Br] = acc / l_i[..., None]
    if stats is not None:
        stats["inner_iters"], stats["masked_iters"] = n_inner, n_masked
    return out


def sdpa(bk):
    def fn(q, k, v, causal=False):
        with sdpa_kernel([bk]):
            return F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    return fn


def sdpa_default(q, k, v, causal=False):
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


# =============================================================================
def sec1():
    print("=" * 78)
    print("1. 数值一致性（参考 = fp32 的 naive 实现）")
    print("=" * 78)

    def expand_kv(k, v, H):
        """手写版不认识 GQA：把 KV 头复制到和 Q 头一样多。"""
        g = H // k.shape[1]
        if g > 1:
            return k.repeat_interleave(g, 1), v.repeat_interleave(g, 1)
        return k, v

    def py_flash(q, k, v, causal):
        k, v = expand_kv(k, v, q.shape[1])
        return flash_attention(q, k, v, causal=causal)

    def py_naive(q, k, v, causal):
        k, v = expand_kv(k, v, q.shape[1])
        return naive_attention(q, k, v, causal=causal)

    def sdpa_bk(bk, gqa):
        def fn(q, k, v, causal):
            with sdpa_kernel([bk]):
                # GQA 只能走 cuDNN：mem-efficient 对 enable_gqa 报 No available kernel（d1 的 3b 抓过 kernel 名）
                return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=gqa)
        return fn

    impls = [("PyTorch flash", py_flash), ("SDPA mem-efficient", None),
             ("SDPA cuDNN", None), ("bf16 naive", py_naive)]
    print(f"{'形状':26s} {'因果':4s} " + " ".join(f"{n:>22s}" for n, _ in impls))
    for B, H, S, D, gqa, causal in [(2, 8, 300, 128, False, False), (2, 8, 300, 128, False, True),
                                    (2, 8, 1024, 128, False, True), (1, 16, 515, 64, False, True),
                                    (2, 4, 768, 128, True, True)]:
        KV = H // 4 if gqa else H
        impls[1] = ("SDPA mem-efficient", sdpa_bk(SDPBackend.EFFICIENT_ATTENTION, gqa))
        impls[2] = ("SDPA cuDNN", sdpa_bk(SDPBackend.CUDNN_ATTENTION, gqa))
        q = torch.randn(B, H, S, D, device=dev, dtype=torch.bfloat16)
        k = torch.randn(B, KV, S, D, device=dev, dtype=torch.bfloat16)
        v = torch.randn(B, KV, S, D, device=dev, dtype=torch.bfloat16)
        ref = naive_attention(q.float(), k.float(), v.float(), causal).float()
        top = ref.abs().max().item()
        cells = []
        for name, fn in impls:
            if gqa and name == "SDPA mem-efficient":
                cells.append(f"{'No available kernel':>22s}")
                continue
            err = (fn(q, k, v, causal).float() - ref).abs().max().item()
            cells.append(f"{err:9.2e} ({err / top:5.1e})")
        tag = f"B{B} H{H} S{S} D{D}" + (" GQA" if gqa else "")
        print(f"{tag:26s} {'是' if causal else '否':4s} " + " ".join(f"{c:>22s}" for c in cells))
    print("格式：最大绝对误差（相对最大输出）。bf16 只有 8 位尾数，几 e-3 的相对误差是 dtype 的上限；")
    print("      各列都在同一个量级 = 几个实现在 bf16 舍入噪声内一致。下面看 fp32：")

    q = torch.randn(1, 8, 4096, 128, device=dev)
    a = naive_attention(q, q, q, causal=True)
    b = flash_attention(q, q, q, causal=True)
    e = (a - b).abs().max().item()
    print(f"fp32、S=4096、因果：PyTorch flash vs naive 最大绝对误差 {e:.2e}"
          f"（相对 {e / a.abs().max().item():.1e}）← FlashAttention 不做任何近似")


def sec2():
    print()
    print("=" * 78)
    print("2. 显存峰值增量（MiB，B=1 H=8 D=128 BF16，因果）")
    print("=" * 78)
    print(f"{'S':>7s} {'S×S 分数矩阵':>14s} " + " ".join(
        f"{n:>14s}" for n in ["bf16 naive", "PyTorch flash", "SDPA mem-eff", "SDPA cuDNN"]))
    H, D = 8, 128
    for S in [2048, 4096, 8192, 16384]:
        q = torch.randn(1, H, S, D, device=dev, dtype=torch.bfloat16)
        cells = []
        for fi, fn in enumerate([lambda: naive_attention(q, q, q, causal=True),
                                 lambda: flash_attention(q, q, q, causal=True),
                                 lambda: sdpa(SDPBackend.EFFICIENT_ATTENTION)(q, q, q, causal=True),
                                 lambda: sdpa(SDPBackend.CUDNN_ATTENTION)(q, q, q, causal=True)]):
            if fi == 0 and not safe_to_run(naive_needs_mib(S, H, D)):
                cells.append(f"{'跳过(' + format(int(naive_needs_mib(S, H, D)), ',') + ')':>14s}")
                continue
            _, pk = peak_mib(fn)
            cells.append(f"{pk:14.1f}")
        print(f"{S:7d} {H * S * S * 2 / MiB:11.1f} MiB " + " ".join(cells))
        del q
        torch.cuda.empty_cache()
    print("格式：峰值增量 MiB。S=16384 的 naive 预计要 8448 MiB（实测过：超过 7.93 GiB 总显存，")
    print("      靠系统内存兜底才跑完，耗时是 S=8192 的 20 倍而不是 4 倍），所以这里主动跳过。")
    print("→ naive 的峰值随 S² 涨；flash 与 SDPA 随 S 线性涨（只剩 Q/K/V/输出本身）。")
    print("  纯 PyTorch flash 的峰值就是最大的那一块中间量 [H, Br, Bc]，与 S 几乎无关。")


def sec3():
    print()
    print("=" * 78)
    print("3. 耗时（ms）与有效 TFLOPS（B=1 H=8 D=128 BF16，因果）")
    print("=" * 78)
    H, D = 8, 128
    print(f"{'S':>7s} {'GFLOPs':>8s} " + " ".join(f"{n:>17s}" for n in
          ["bf16 naive", "PyTorch flash", "SDPA mem-eff", "SDPA cuDNN", "SDPA 默认"]))
    for S in [1024, 2048, 4096, 8192, 16384]:
        q = torch.randn(1, H, S, D, device=dev, dtype=torch.bfloat16)
        gflops = 2 * S * S * D * H / 1e9        # 因果：S²/2 对 × 两次 GEMM × 2 FLOP
        cells = []
        for name, fn, it in [("naive", lambda: naive_attention(q, q, q, causal=True), 10),
                             ("flash", lambda: flash_attention(q, q, q, causal=True), 1 if S >= 16384 else 2),
                             ("meff", lambda: sdpa(SDPBackend.EFFICIENT_ATTENTION)(q, q, q, causal=True), 10),
                             ("cudnn", lambda: sdpa(SDPBackend.CUDNN_ATTENTION)(q, q, q, causal=True), 10),
                             ("default", lambda: sdpa_default(q, q, q, causal=True), 10)]:
            if name == "naive" and not safe_to_run(naive_needs_mib(S, H, D)):
                cells.append("      (跳过)      ")   # 会溢出到系统内存，数字没有意义（见第 2 段）
                continue
            try:
                ms = bench(fn, iters=it, warm=2, reps=3)
                cells.append(f"{ms:8.3f} ({gflops / ms:5.1f}T)")
            except torch.cuda.OutOfMemoryError:
                cells.append("        OOM       ")
                torch.cuda.empty_cache()
        print(f"{S:7d} {gflops:8.1f} " + " ".join(f"{c:>17s}" for c in cells))
        del q
        torch.cuda.empty_cache()
    print(f"→ 括号里是有效 TFLOPS；这台卡的 BF16 GEMM 峰值实测约 {PEAK_TFLOPS:.0f} TFLOPS（第 4 周）。")
    print("  纯 PyTorch flash 比 naive 还慢：每个 (Q块,K块) 要发 ~10 个小 kernel，launch 开销主导。")
    print("  它复现的是**算法**，复现不了**融合** —— 省 HBM 的那一步只能在一个 kernel 里完成。")


def best_tile(M_elems, D):
    """FA1 论文的 SRAM 约束 Br·D + 2·Bc·D + Br·Bc ≤ M 下，让 Br 尽量大（K/V 流量 ∝ 1/Br）。"""
    best = None
    for Br in [16, 32, 64, 128, 256, 512, 1024]:
        for Bc in [16, 32, 64, 128, 256]:
            if Br * D + 2 * Bc * D + Br * Bc <= M_elems and (best is None or Br > best[0]):
                best = (Br, Bc)
    return best


def sec4():
    print()
    print("=" * 78)
    print("4. HBM 流量手算（单头、元素个数，BF16 下 ×2 字节；D=128，非因果）")
    print("=" * 78)
    D = 128
    machines = [("这张卡 100KB", 100 * 1024 // 2), ("A100 160KB", 160 * 1024 // 2),
                ("H100 228KB", 228 * 1024 // 2)]
    print("SRAM 约束 Br·D + 2·Bc·D + Br·Bc ≤ M；K/V 流量 = 2·S²·D/Br，所以 Br 越大越省：")
    for name, M in machines:
        print(f"   {name:14s} M = {M:6d} 个 BF16  →  Br 最大 {best_tile(M, D)[0]:4d}（Bc={best_tile(M, D)[1]}）")
    print()
    print(f"{'S':>7s} {'naive: 4S²+4SD':>15s} " + " ".join(f"{n:>22s}" for n, _ in machines)
          + f" {'PyTorch flash ≈6S²':>20s}")
    for S in [1024, 4096, 16384, 65536]:
        naive = 4 * S * S + 4 * S * D
        cells = []
        for _, M in machines:
            real = 3 * S * D + 2 * S * S * D / best_tile(M, D)[0]
            cells.append(f"{real:12.0f} ({naive / real:4.1f}×)")
        # PyTorch 版（Br=Bc=128）：每次内层迭代 s 写读、p 写读 ≈ 4·Br·Bc，acc 读改写 ≈ 2·Br·D，共 S²/(Br·Bc) 次
        py = (S * S / (128 * 128)) * (4 * 128 * 128 + 2 * 128 * D)
        print(f"{S:7d} {naive:15d} " + " ".join(f"{c:>22s}" for c in cells) + f" {py:20.0f}")
    print("格式：真 FlashAttention 的流量 3SD + 2S²D/Br，括号里是 naive ÷ 它。（因果的话两边都减半，倍数不变）")
    print("→ 同一份算法，SRAM 从 100 KB 换到 160 KB，HBM 流量再减半 —— 这就是 Θ(N²d²/M) 里 M 在分母上的")
    print("  含义，也是「A100 上的 FlashAttention 调优经验不能照抄到这张 100 KB 的卡」的原因。")
    print("  PyTorch 版每块都要把 s、p 落一次 HBM，总流量和 naive 同阶甚至更高 —— 峰值显存小 ≠ 流量小。")

    print()
    print("分块大小扫描（S=4096，因果，B=1 H=8；结果应全部相同）")
    q = torch.randn(1, 8, 4096, 128, device=dev, dtype=torch.bfloat16)
    ref = flash_attention(q, q, q, causal=True)
    print(f"{'Br':>5s} {'Bc':>5s} {'内层迭代数':>10s} {'耗时 ms':>9s} {'每次迭代':>10s} {'最大绝对误差':>13s}")
    for Br_, Bc_ in [(64, 64), (128, 64), (128, 128), (256, 128), (256, 256)]:
        st = {}
        o = flash_attention(q, q, q, Br=Br_, Bc=Bc_, causal=True, stats=st)
        ms = bench(lambda: flash_attention(q, q, q, Br=Br_, Bc=Bc_, causal=True), iters=1, warm=1, reps=3)
        print(f"{Br_:5d} {Bc_:5d} {st['inner_iters']:10d} {ms:9.1f} {ms / st['inner_iters'] * 1e3:8.0f} µs "
              f"{(o - ref).abs().max().item():13.2e}")
    del q, ref
    torch.cuda.empty_cache()
    print("→ 结果不随分块变（误差都在 bf16 噪声内）；耗时 ∝ 内层迭代数。每次迭代那零点几毫秒")
    print("  是 CPU 发射十几个小 kernel 的开销，不是 GPU 在算 —— 真 kernel 的一轮内层循环只碰 SRAM。")


def sec5():
    print()
    print("=" * 78)
    print("5. 因果掩码的块跳过（S=4096，Br=Bc=128）")
    print("=" * 78)
    S, Br, Bc = 4096, 128, 128
    q = torch.randn(1, 8, S, 128, device=dev, dtype=torch.bfloat16)
    s_nc, s_c = {}, {}
    o_nc = flash_attention(q, q, q, Br, Bc, causal=False, stats=s_nc)
    o_c = flash_attention(q, q, q, Br, Bc, causal=True, stats=s_c)
    full = (S // Br) * (S // Bc)
    print(f"全部 (Q块,K块) 组合           : {full}")
    print(f"非因果 实际迭代 / 其中要 mask  : {s_nc['inner_iters']} / {s_nc['masked_iters']}")
    print(f"因果   实际迭代 / 其中要 mask  : {s_c['inner_iters']} / {s_c['masked_iters']}"
          f"   ← 少算 {1 - s_c['inner_iters'] / full:.1%} 的块")
    print(f"因果 vs 非因果输出形状 {tuple(o_c.shape)}，前 {Br} 行只看前 {Br} 个 key")


if __name__ == "__main__":
    want = sys.argv[1] if len(sys.argv) > 1 else "12345"
    for n in "12345":
        if n in want:
            globals()[f"sec{n}"]()
