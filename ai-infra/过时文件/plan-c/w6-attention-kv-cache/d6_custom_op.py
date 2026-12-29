"""D6 · 自定义算子注册：vLLM 为什么要「注册」一个算子，注册解决了什么

vllm-demo/Level 6 - 自定义核心算子与缓存机制.py 只有一段 docstring、没有代码（README 里有说明）。
这一段是它的可跑替代：把 D3 那个纯 PyTorch 的 FlashAttention 注册成 torch 的自定义算子，
照着 vLLM 的做法走一遍，然后逐条验证「注册」到底解决了什么。

四段：
  1. 同一个函数的三种调用方式：直接调 / torch.library.custom_op / vLLM 的 Library.define+impl，
     外加 torch.library.opcheck 自检
  2. torch.compile 看到什么：没注册 → Dynamo 追进 Python 循环展开成几百个节点；注册 → 1 个节点
  3. 原地写入输出的算子（vLLM 的 unified_attention_with_output 就是这样）：漏写 mutates_args 的后果
  4. 调度开销 + CUDA Graph：custom_op 比直接调慢多少、vLLM 为什么自己写 direct_register_custom_op

本机没有 Triton，torch.compile 的 inductor 后端用不了；下面只用 Dynamo（追图）和 aot_eager
（函数化）这两层 —— 注册算子要解决的恰好只是这两层的事，生成代码是后面的事。

用法：conda run -n swift python -X utf8 plan-c/w6-attention-kv-cache/d6_custom_op.py [段号]
"""
import math
import sys
import time
from collections import Counter

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from d3_flash_attention import flash_attention as flash_attention_d3

dev = "cuda"
torch.manual_seed(0)


# =============================================================================
# 0. 被注册的函数 + 三种注册方式
# =============================================================================
def flash_attention_generic(q, k, v, causal=False, Br=128, Bc=128):
    """D3 的 flash_attention 放宽一个限制：K/V 的长度可以和 Q 不一样（decode 时 Q 只有 1 行）。

    D3 的版本内层循环写的是 range(0, S, Bc)，S 取的是 Q 的长度 —— 自注意力时两者相同，
    拿它做 decode 只会看 K/V 的前 Bc 个 token。这里改成按 K 的长度循环；因果 mask 加一个偏移
    （第 i 行 query 能看到 key 的位置 ≤ K 长度 − Q 长度 + i），Q、K 等长时和 D3 完全一样。
    """
    B, H, S, D = q.shape
    Sk, off = k.shape[2], k.shape[2] - S
    scale = 1 / math.sqrt(D)
    out = torch.empty(B, H, S, D, device=q.device, dtype=torch.float32)
    for i in range(0, S, Br):
        qi = q[:, :, i:i + Br]
        br = qi.shape[2]
        m_i = qi.new_full((B, H, br), -math.inf, dtype=torch.float32)
        l_i = torch.zeros_like(m_i)
        acc = torch.zeros(B, H, br, D, device=q.device, dtype=torch.float32)
        j_end = off + i + Br if causal else Sk
        for j in range(0, j_end, Bc):
            kj, vj = k[:, :, j:j + Bc], v[:, :, j:j + Bc]
            s = (qi @ kj.transpose(-1, -2)).float() * scale
            if causal and j + Bc > off + i:                       # 只有压在对角线上的块要 mask
                rows = off + torch.arange(i, i + br, device=q.device)
                cols = torch.arange(j, j + kj.shape[2], device=q.device)
                s = s.masked_fill(rows[:, None] < cols[None, :], -math.inf)
            m_new = torch.maximum(m_i, s.amax(dim=-1))
            alpha = torch.exp(m_i - m_new)
            p = torch.exp(s - m_new[..., None])
            l_i = l_i * alpha + p.sum(dim=-1)
            acc = acc * alpha[..., None] + p.to(v.dtype) @ vj
            m_i = m_new
        out[:, :, i:i + Br] = acc / l_i[..., None]
    return out


def fa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False) -> torch.Tensor:
    """被注册的函数。签名要收干净：注册算子要求每个参数都有类型标注。"""
    return flash_attention_generic(q, k, v, causal=causal)


def fa_fake(q, k, v, causal=False):
    """假实现：只回答「输出长什么样」，不跑真 kernel。追图 / 导出时用的是它。"""
    return torch.empty_like(q, dtype=torch.float32)


# 方式 B：PyTorch 官方推荐的写法 —— 一个装饰器把 schema、实现、假实现打包
fa_op = torch.library.custom_op("w6::flash_attention", mutates_args=())(fa)


@fa_op.register_fake
def _(q, k, v, causal=False):
    return torch.empty_like(q, dtype=torch.float32)


# 方式 C：vLLM 的写法，照抄 vllm/utils/torch_utils.py:1028 的 direct_register_custom_op
def direct_register_custom_op(lib, op_name, op_func, mutates_args=None, fake_impl=None, dispatch_key="CUDA"):
    if mutates_args is None:
        mutates_args = []
    schema_str = torch.library.infer_schema(op_func, mutates_args=mutates_args)
    lib.define(op_name + schema_str)
    lib.impl(op_name, op_func, dispatch_key=dispatch_key)
    if fake_impl is not None:
        lib._register_fake(op_name, fake_impl)


w6v_lib = torch.library.Library("w6v", "FRAGMENT")   # 必须是模块级变量：库对象被回收，算子就跟着没了
direct_register_custom_op(w6v_lib, "flash_attention", fa, fake_impl=fa_fake)


def eager_bypass(op, op_func):
    """照抄 vllm/utils/torch_utils.py:1069 的 eager_bypass_custom_op：
    只有 Dynamo 追图时走算子（那里需要它当图边界），eager 调用直接进原函数（省掉调度开销）。"""
    def wrapper(*args, **kwargs):
        if torch.compiler.is_compiling():
            return op(*args, **kwargs)
        return op_func(*args, **kwargs)
    return wrapper


def bench_wall(fn, n, reps=3):
    """墙钟计时（先同步、跑 n 次、再同步）。kernel 小的时候瓶颈在 CPU 发射，用墙钟才量得到。"""
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) / n * 1e6)
    return min(ts)


# =============================================================================
def sec1():
    print("=" * 78)
    print("1. 同一个函数的三种调用方式")
    print("=" * 78)
    q = torch.randn(2, 8, 512, 64, device=dev, dtype=torch.bfloat16)
    k, v = torch.randn_like(q), torch.randn_like(q)
    with sdpa_kernel([SDPBackend.MATH]):
        ref = F.scaled_dot_product_attention(q.float(), k.float(), v.float())
    rows = [
        ("A 直接调 Python 函数 fa(q, k, v)", fa(q, k, v)),
        ("B torch.ops.w6.flash_attention(q, k, v)", torch.ops.w6.flash_attention(q, k, v)),
        ("C torch.ops.w6v.flash_attention(q, k, v)", torch.ops.w6v.flash_attention(q, k, v)),
    ]
    for name, out in rows:
        print(f"{name:46s} 最大绝对误差 {(out - ref).abs().max().item():.2e}")
    print()
    print("注册之后算子有了 schema（参数类型、返回类型都写在里面）：")
    print("   B:", torch.ops.w6.flash_attention.default._schema)
    print("   C:", torch.ops.w6v.flash_attention.default._schema)
    print()
    print("torch.library.opcheck —— 注册完先自检（它会把算子按各种方式各跑一遍，比对结果）：")
    for name, op in [("B", torch.ops.w6.flash_attention.default), ("C", torch.ops.w6v.flash_attention.default)]:
        res = torch.library.opcheck(op, (q, k, v), raise_exception=False)
        print(f"   {name}: " + "，".join(f"{t}={r if r == 'SUCCESS' else type(r).__name__}" for t, r in res.items()))
    print("→ 三种方式算出来是同一个东西。注册不改变计算，改变的只是「torch 的编译器怎么看你这个函数」。")
    qc, kc, vc = (torch.randn_like(q) for _ in range(3))
    same = torch.equal(fa(qc, kc, vc, causal=True), flash_attention_d3(qc, kc, vc, causal=True))
    print(f"（这里用的实现只是把 D3 的内层循环改成按 K 的长度走，好让它也能做 decode；Q、K 等长时两者逐元素相同：{same}）")


# =============================================================================
def sec2():
    print()
    print("=" * 78)
    print("2. torch.compile 看到什么（Dynamo 追图；输入 [1, 8, 512, 64]，块 128×128）")
    print("=" * 78)
    q = torch.randn(1, 8, 512, 64, device=dev, dtype=torch.bfloat16)
    k, v = torch.randn_like(q), torch.randn_like(q)
    torch._dynamo.explain(lambda x: x + 1)(torch.randn(4, device=dev))   # 先热身：Dynamo 初始化的那几秒不算在内

    def describe(name, fn):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ei = torch._dynamo.explain(fn)(q, k, v)
        dt = time.perf_counter() - t0
        nodes = [n for n in ei.graphs[0].graph.nodes if n.op in ("call_function", "call_method")]
        print(f"{name:36s} 图 {ei.graph_count} 个，断点 {ei.graph_break_count} 处，节点 {len(nodes):4d} 个，追图 {dt:.2f} s")
        return nodes

    nodes_a = describe("A 直接调 Python 函数", fa)
    nodes_b = describe("B 调用注册后的算子", lambda q, k, v: torch.ops.w6.flash_attention(q, k, v))
    print(f"   A 的节点里出现最多的：{Counter(str(n.target).split(' of ')[0] for n in nodes_a).most_common(6)}")
    print(f"   B 的节点只有一个：{nodes_b[0].target}  {nodes_b[0].target.default._schema}")
    print(f"→ 没注册时，Dynamo 把 Python 的两层 for 循环整个展开：块越多节点越多（16 次内层循环 → {len(nodes_a)} 个节点）。")
    print("  注册之后它是一个「黑盒」：编译器只看 schema 和假实现，不往里看。")
    print("  vLLM 的注意力后端是 Triton kernel、C++ 扩展、依赖数据的 host 逻辑 —— 这些 Dynamo 根本追不动，")
    print("  也没必要追：kernel 里面早就手工融合好了。注册 = 告诉编译器「到这里为止，别优化了」。")
    print()
    out_direct = torch.ops.w6.flash_attention(q, k, v)
    out_compiled = torch.compile(lambda q, k, v: torch.ops.w6.flash_attention(q, k, v), backend="eager")(q, k, v)
    print(f"编译后（backend='eager'）调用的结果和直接调一致：{torch.allclose(out_direct, out_compiled)}")
    try:
        torch.compile(lambda x: x * 2, backend="inductor")(torch.randn(4, device=dev))
        print("inductor 后端：可用")
    except Exception as e:  # noqa: BLE001
        print(f"inductor 后端：不可用（{type(e).__name__}：本机没装 Triton）。上面只验证了 Dynamo 和函数化两层，")
        print("             没验证生成代码那一层 —— 那一层对自定义算子同样只看 schema。")


# =============================================================================
def fa_with_output(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, output: torch.Tensor) -> None:
    """原地写入版：结果写进调用方给好的 output，不返回新张量。"""
    output.copy_(flash_attention_generic(q, k, v))


# 写对了：mutates_args 里声明 output 会被改
fa_out_good = torch.library.custom_op("w6::fa_with_output", mutates_args=["output"])(fa_with_output)


@fa_out_good.register_fake
def _(q, k, v, output):
    return None


# 写错了：函数一样，只是忘了声明 —— eager 完全正常，只有进了编译器才出事
fa_out_bad = torch.library.custom_op("w6::fa_with_output_bad", mutates_args=())(fa_with_output)


@fa_out_bad.register_fake
def _(q, k, v, output):
    return None


def sec3():
    print()
    print("=" * 78)
    print("3. 原地写入输出的算子：漏写 mutates_args 会怎样")
    print("=" * 78)
    q = torch.randn(1, 8, 512, 64, device=dev, dtype=torch.bfloat16)
    k, v = torch.randn_like(q), torch.randn_like(q)
    ref = flash_attention_generic(q, k, v)
    out = torch.zeros_like(q)

    def run(tag, op):
        out.zero_()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        op(q, k, v, out)
        torch.cuda.synchronize()
        eager_ok = torch.allclose(out.float(), ref, atol=1e-2, rtol=1e-2)
        out.zero_()
        r = torch.compile(op, backend="aot_eager")(q, k, v, out)   # 把 op 包起来编译（aot_eager = 跑完函数化就按 eager 执行）
        compiled_ok = torch.allclose(out.float(), ref, atol=1e-2, rtol=1e-2)
        print(f"{tag:34s} eager {'正确' if eager_ok else '错误'}，torch.compile 后 "
              f"{'正确' if compiled_ok else '错误（output 还是全 0，没有任何报错）'}")

    run("声明了 mutates_args=['output']", torch.ops.w6.fa_with_output.default)
    run("没声明 mutates_args=()", torch.ops.w6.fa_with_output_bad.default)
    res = torch.library.opcheck(torch.ops.w6.fa_with_output_bad.default, (q, k, v, out.clone()), raise_exception=False)
    print(f"   opcheck 能提前抓到它：{res['test_schema']}")
    print("→ 编译器先把函数「函数化」：每个算子被当成 输入 → 输出 的纯函数，原地修改要靠 schema 里的声明才知道。")
    print("  没声明的写入会被当成「这个算子什么也没做」直接丢掉 —— 不报错、结果静默出错。这是注册自定义算子")
    print("  最容易踩的坑，所以 vLLM 的注册调用里明确写着 mutates_args=['output', 'output_block_scale']：")
    print("    vllm/model_executor/layers/attention/attention.py:890   def unified_attention_with_output(query, key, value, output, layer_name, ...) -> None")
    print("    vllm/model_executor/layers/attention/attention.py:926   direct_register_custom_op(op_name='unified_attention_with_output', ..., mutates_args=[...])")
    print("    vllm/model_executor/layers/attention/attention.py:847   unified_kv_cache_update：往 KV cache 里写，但 mutates_args=[]，返回一个假张量")
    print("    vllm/model_executor/layers/attention/attention.py:901   假张量作为 kv_cache_dummy_dep 传给注意力算子 —— 制造数据依赖，保证编译器")
    print("                                                          不会把「写 KV」和「读 KV」两个黑盒调换顺序")
    print("    vllm/compilation/breakable_cudagraph.py:75             eager_break_during_capture：注意力是可断 CUDA Graph 的断点，必须原地写 output")
    print("                                                          （每次返回新张量的话地址每次都变，后面那段图就接不上了）")


# =============================================================================
def sec4():
    print()
    print("=" * 78)
    print("4. 调度开销 + CUDA Graph")
    print("=" * 78)
    print("4a. 每次调用 CPU 侧花多少微秒（算子是 x*2，GPU 侧几乎没有工作，量到的就是调度开销）")

    def dbl(x: torch.Tensor) -> torch.Tensor:
        return x * 2

    dbl_custom = torch.library.custom_op("w6::dbl", mutates_args=())(dbl)

    @dbl_custom.register_fake
    def _(x):
        return torch.empty_like(x)

    direct_register_custom_op(w6v_lib, "dbl", dbl, fake_impl=lambda x: torch.empty_like(x))
    op_cached = torch.ops.w6v.dbl.default
    rows = [
        ("直接调 Python 函数", dbl),
        ("torch.library.custom_op 对象", dbl_custom),
        ("torch.ops.w6.dbl(x)", lambda x: torch.ops.w6.dbl(x)),
        ("torch.ops.w6.dbl.default(x)", lambda x: torch.ops.w6.dbl.default(x)),
        ("Library.define/impl，每次查 .default", lambda x: torch.ops.w6v.dbl.default(x)),
        ("Library.define/impl，OpOverload 存成变量", op_cached),
        ("eager_bypass 包装（vLLM）", eager_bypass(op_cached, dbl)),
    ]
    x = torch.randn(1024, device=dev)
    us_rows = []
    for name, fn in rows:
        us_rows.append(bench_wall(lambda: fn(x), n=30000, reps=7))
    base = us_rows[0]
    for (name, _), us in zip(rows, us_rows):
        print(f"   {name:40s} {us:7.2f} µs   比直接调多 {us - base:+6.2f} µs")
    print("   （差的绝对值不到 5 µs 都算噪声：这台机器相邻两次运行的计时本身就有这么大的抖动。）")
    custom = sorted(us_rows[1:4])[1]
    lib = min(us_rows[4:6])
    print(f"→ custom_op 每次调用比直接调多 {custom - base:.0f} µs 左右（三种调法取中间值）：它为了通用性要处理自动求导、设备推断、各种调度键。")
    print(f"  Library.define/impl 只多 {lib - base:.0f} µs 左右，eager_bypass 包装和直接调没有区别。")
    print("  一个 decode 步里几十层、每层好几次这样的调用，而 GPU 侧每个 kernel 只有几十微秒 —— 这就是 vLLM 的")
    print("  torch_utils.py:1028 不要 custom_op、自己用 Library.define+impl 的原因（它的 docstring 原话：")
    print("  「torch.library.custom_op can have significant overhead」），也是 :1069 eager_bypass_custom_op 存在的原因。")

    print()
    print("4b. CUDA Graph：decode 一步的 attention（B=1, H=8, L=16384, D=128，K/V 共 67 MB）")
    L = 16384
    q = torch.randn(1, 8, 1, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, 8, L, 128, device=dev, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    out = torch.empty_like(q)

    def step():
        torch.ops.w6.fa_with_output.default(q, k, v, out)

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        step()
    n_kernels = sum(e.count for e in prof.key_averages() if e.device_type == torch.autograd.DeviceType.CUDA)
    eager_us = bench_wall(step, n=5)
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        for _ in range(3):
            step()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        step()
    torch.cuda.synchronize()

    def cudnn_step():
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            return F.scaled_dot_product_attention(q, k, v)

    with torch.cuda.stream(side):
        for _ in range(3):
            cudnn_step()
    torch.cuda.synchronize()
    graph2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph2):
        cudnn_step()
    torch.cuda.synchronize()
    with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
        ref = F.scaled_dot_product_attention(q, k, v).float()      # 独立的参考：cuDNN 的 decode kernel
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    ok = torch.allclose(out.float(), ref, atol=1e-2, rtol=1e-2)
    replay_us = bench_wall(graph.replay, n=50)
    cudnn_us = bench_wall(graph2.replay, n=200)
    print(f"   这一步发了 {n_kernels} 个 kernel（K/V 长度 {L} ÷ 块 128 = {L // 128} 次内层循环，每次 {n_kernels / (L // 128):.0f} 个左右）；"
          f"K/V 共 {2 * k.numel() * 2 / 1e6:.0f} MB，按 315 GB/s 读一遍要 {2 * k.numel() * 2 / 315e9 * 1e6:.0f} µs")
    print(f"   eager（CPU 一个一个发 kernel）      : {eager_us:9.1f} µs")
    print(f"   CUDA Graph 回放（只重放录好的 kernel）: {replay_us:9.1f} µs   快 {eager_us / replay_us:.0f}×，"
          f"和 cuDNN 的结果{'一致' if ok else '不一致'}")
    print(f"   对照：cuDNN 的融合 decode kernel，同样录进图回放: {cudnn_us:9.1f} µs")
    print("→ 注册成算子的调用是 ATen 世界的合法公民，CUDA Graph 能把它录进去；回放时 Python 那一层完全不存在，")
    print(f"  发射开销也就没有了。但回放的 {replay_us / 1e3:.1f} ms ≈ {n_kernels} 个 kernel × 每个约 {replay_us / n_kernels:.1f} µs 的固定间隔：")
    print("  录图只是去掉了 CPU 发射开销，两千多个小 kernel 还在。融合 kernel 把整个循环塞进一个 CTA，")
    print(f"  同样的计算只要 {cudnn_us:.0f} µs —— D3 的结论在 decode 上的翻版：先融合，再录图。")
    print("  vLLM 的 decode 正是把整步都录进图里，所以每个算子都必须原地写固定地址的输出 —— 和第 3 段对上了。")


if __name__ == "__main__":
    want = sys.argv[1] if len(sys.argv) > 1 else "1234"
    for n in "1234":
        if n in want:
            globals()[f"sec{n}"]()
