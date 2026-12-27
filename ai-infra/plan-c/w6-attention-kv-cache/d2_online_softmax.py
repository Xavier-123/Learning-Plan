"""D2 · Online Softmax：FlashAttention 的地基

四段：
  1. 三趟 softmax vs 流式（online）softmax，数值必须一致
  2. 打印一张逐步的 (m, l, 修正因子 α) 追踪表 —— 手算一遍就懂了
  3. 两个「半成品」怎么合并：merge((m1,l1,o1), (m2,l2,o2))，以及 vLLM 用的 LSE 写法
  4. 三个反例：去掉修正 / 不减 max / 分块大小变化，分别会发生什么

用法：conda run -n swift python -X utf8 plan-c/w6-attention-kv-cache/d2_online_softmax.py
"""
import math

import torch

torch.manual_seed(0)
dev = "cpu"  # 这一天全是标量循环 + .item() 同步，放 CPU 上反而快；GPU 在 D3/D4 再上


def softmax_three_pass(x):
    """教科书三趟：每一趟都要把整行 x 从头读一遍。"""
    m = x.max(dim=-1, keepdim=True).values          # 第 1 趟：求 max
    e = torch.exp(x - m)                            # 第 2 趟：exp
    return e / e.sum(dim=-1, keepdim=True)          # 第 3 趟：求和并归一化


def online_softmax(x, chunk, with_correction=True):
    """流式：只维护 (m, l) 两个标量，每来一块只更新它们。

    返回 (out, m, l)，其中 m 是全局最大值、l 是 exp(x - m) 的和。
    with_correction=False 是故意的错误版本（第 4 段用）。
    """
    m, l = -math.inf, 0.0
    for i in range(0, x.numel(), chunk):
        xj = x[i:i + chunk]
        mj = xj.max().item()
        m_new = max(m, mj)
        alpha = math.exp(m - m_new) if with_correction else 1.0
        l = l * alpha + torch.exp(xj - m_new).sum().item()
        m = m_new
    out = torch.exp(x - m) / l
    return out, m, l


def merge(m1, l1, o1, m2, l2, o2):
    """把两段各自的 (最大值, 指数和, 未归一化加权和) 合成一段。o 已经除过 l。"""
    m = torch.maximum(m1, m2)
    l1s = l1 * torch.exp(m1 - m)     # 把旧基准 m1 换算到新基准 m
    l2s = l2 * torch.exp(m2 - m)
    l = l1s + l2s
    o = (o1 * l1s + o2 * l2s) / l
    return o, m, l


def merge_lse(lse1, o1, lse2, o2):
    """vLLM triton_merge_attn_states.py:166-206 的写法：只带 log-sum-exp，不带 (m, l)。"""
    max_lse = torch.maximum(lse1, lse2)
    p_se, s_se = torch.exp(lse1 - max_lse), torch.exp(lse2 - max_lse)
    out_se = p_se + s_se
    out_lse = torch.log(out_se) + max_lse
    return (o1 * (p_se / out_se) + o2 * (s_se / out_se)), out_lse


# =============================================================================
print("=" * 72)
print("1. 三趟 softmax vs 流式 softmax")
print("=" * 72)
N = 100_000
x = torch.randn(N, device=dev) * 30            # 方差放大，逼出数值问题
ref = torch.softmax(x, dim=0)
o_big = ref.argmax().item()                   # 最大的那个元素：看相对误差才有意义
for chunk in [1, 7, 1_000, 1_000_000]:
    o, m, l = online_softmax(x, chunk)
    print(f"chunk={chunk:9d}  最大绝对误差 {(o - ref).abs().max().item():.3e}  "
          f"最大元素的相对误差 {abs(o[o_big] / ref[o_big] - 1).item():.2e}  m={m:7.3f}  l={l:.4e}")

print(f"三趟版 最大绝对误差 {(softmax_three_pass(x) - ref).abs().max().item():.3e}")

# =============================================================================
print()
print("=" * 72)
print("2. 追踪表：x = [1 2 3 | 4 5 6 | 7 8]，chunk=3（拿笔跟着算一遍）")
print("=" * 72)
xs = torch.tensor([1.0, 2, 3, 4, 5, 6, 7, 8])
m, l, trace = -math.inf, 0.0, []
for i in range(0, xs.numel(), 3):
    xj = xs[i:i + 3]
    m_new = max(m, xj.max().item())
    alpha = math.exp(m - m_new)                 # m=-inf 时 alpha=0：旧累积整体作废
    l = l * alpha + torch.exp(xj - m_new).sum().item()
    m = m_new
    trace.append((i, xj.tolist(), m_new, alpha, l))
print(f"{'块':>2s} {'元素':14s} {'块内 max':>8s} {'新 m':>6s} {'α=e^(m_old-m_new)':>18s} {'l（累积后）':>12s}")
for i, elems, mm, al, ll in trace:
    print(f"{i // 3:2d} {str([int(e) for e in elems]):14s} {max(elems):8.1f} {mm:6.1f} {al:18.6f} {ll:12.6f}")
o, m, l = online_softmax(xs, 1)
print(f"逐元素流式的最终 l = {l:.6f}，softmax(x)[0] = {torch.softmax(xs, 0)[0].item():.6f}，"
      f"e^(1-m)/l = {math.exp(1 - m) / l:.6f}")
print(f"torch.softmax(x)[0] = {torch.softmax(xs, 0)[0].item():.6f}")

# =============================================================================
print()
print("=" * 72)
print("3. 两段合并：merge((m1,l1,o1),(m2,l2,o2)) 与 LSE 写法")
print("=" * 72)
xw = torch.randn(64, device=dev) * 20
w = torch.randn_like(xw)                        # 权重行（当作 V）
half = 32


def part(x_, w_):
    """一段内的「未归一化注意力」：o = softmax(x)·w，外加 (m, l)。"""
    m_ = x_.max()
    e_ = torch.exp(x_ - m_)
    l_ = e_.sum()
    return m_, l_, (e_ @ w_) / l_


m1, l1, o1 = part(xw[:half], w[:half])
m2, l2, o2 = part(xw[half:], w[half:])
ref = torch.softmax(xw, 0) @ w
o_a, _, _ = merge(m1, l1, o1, m2, l2, o2)
o_b, _ = merge_lse(m1 + torch.log(l1), o1, m2 + torch.log(l2), o2)
print(f"整段直接算                 : {ref.item():.10f}")
print(f"merge 两段（(m,l) 写法）   : {o_a.item():.10f}   误差 {abs(o_a - ref).item():.2e}")
print(f"merge 两段（LSE 写法）     : {o_b.item():.10f}   误差 {abs(o_b - ref).item():.2e}")

# 换一种不等的切法，结果必须不变 —— 这就是 FlashDecoding 能任意切 KV 的原因
c = 7
m1, l1, o1 = part(xw[:c], w[:c])
m2, l2, o2 = part(xw[c:], w[c:])
o_c, _, _ = merge(m1, l1, o1, m2, l2, o2)
print(f"merge 两段（在 7 处切开）  : {o_c.item():.10f}   误差 {abs(o_c - ref).item():.2e}")

# =============================================================================
print()
print("=" * 72)
print("4. 三个反例")
print("=" * 72)
o_ok, _, _ = online_softmax(x, 1_000, with_correction=True)
o_bad, _, _ = online_softmax(x, chunk=1_000, with_correction=False)
print(f"4a 去掉修正因子 α（块内 max 直接当全局 max）: 最大绝对误差 {(o_bad - o_ok).abs().max().item():.3e}"
      f"  ← 新块 max 更大时，旧累积没有被缩放，结果偏大")
print(f"4b 不减 max 直接 exp：e^{{max}} = e^{x.max().item():.1f} = ", end="")
print(torch.exp(x.max()).item(), "← inf：这就是 softmax 必须先减 max 的原因")
print(f"    x 的最大值 {x.max().item():.1f}，直接 exp 就已经溢出了；"
      f"所以 4c 换一组小数：")
xs2 = torch.tensor([1.0, 2.0, 3.0], device=dev)
print(f"4c 平移不变性：softmax(x+1000) == softmax(x)? ", end="")
print(torch.allclose(torch.softmax(xs2 + 1000, 0), torch.softmax(xs2, 0)))
print(f"    直接 exp(x+1000) → {torch.exp(xs2 + 1000).tolist()}（inf），"
      f"exp(x) → {[f'{v:.3f}' for v in torch.exp(xs2).tolist()]}")

print()
print("HBM 视角（一行的长度 N，按 eager 里逐个 kernel 落 HBM 来数）：")
print("  三趟 softmax   : 读 x 4 遍（max / exp / sum / 归一化），写 2 遍（e、out）")
print("  online softmax : 读 x 1 遍、写 out 1 遍 —— 前提是 (m, l) 留在寄存器里")
print("  这份 PyTorch 版本的循环体里有 .item() 同步，只是用来讲原理，不是能上生产的实现")
