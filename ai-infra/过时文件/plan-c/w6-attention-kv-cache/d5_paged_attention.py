"""D5 · PagedAttention：block table、分块 decode、两类显存浪费

三段（第 1 段是纯 CPU 模拟，计划里说时间紧可以第一个砍；第 2、3 段必做）：
  1. 碎片模拟：静态预留 / 连续按需 / 分页 三种分配方式，同一批请求跑出吞吐和利用率
  2. 真实张量上的分页 KV：slot_mapping 写入、block table 间接寻址、按块循环的 decode（online softmax）
  3. 迷你 block manager：按需分配、引用计数、写时复制（Copy-on-Write）

用法：conda run -n swift python -X utf8 plan-c/w6-attention-kv-cache/d5_paged_attention.py [段号]
"""
import math
import random
import sys
from collections import defaultdict, deque

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

dev = "cuda"
torch.manual_seed(0)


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


# =============================================================================
# 1. 碎片模拟
# =============================================================================
CAP = 100_000        # KV 池能放多少个 token（抽象单位）
MAXLEN = 4096        # 一个请求最长多少 token
BLOCK = 16           # 分页的块大小（vLLM 的默认值）


class Arena:
    """连续分配器：first-fit，释放时和相邻空闲区间合并。代表「KV 必须放在一段连续显存里」。"""

    def __init__(self, size):
        self.free = [(0, size)]                 # [(start, length)]，按 start 排序

    def _take(self, i, n):
        s, ln = self.free[i]
        self.free[i] = (s + n, ln - n) if ln > n else None
        self.free = [x for x in self.free if x]

    def malloc(self, n):
        for i, (s, ln) in enumerate(self.free):
            if ln >= n:
                self._take(i, n)
                return s
        return None

    def free_span(self, s, n):
        self.free.append((s, n))
        self.free.sort()
        merged = []
        for fs, fn_ in self.free:                # 合并相邻区间
            if merged and merged[-1][0] + merged[-1][1] == fs:
                merged[-1] = (merged[-1][0], merged[-1][1] + fn_)
            else:
                merged.append((fs, fn_))
        self.free = merged

    def extend_in_place(self, s, n):
        """紧挨着 [s, s+n) 的下一个位置是空的 → 原地扩 1 个 token。"""
        for i, (fs, ln) in enumerate(self.free):
            if fs == s + n:
                self._take(i, 1)
                return True
        return False


ARRIVE = 0.25         # 每步平均到达的请求数（均值长度 ≈ 700 token；调到 0.3 连续分配的碎片失败会明显变多）


def simulate(mode, steps=2000, seed=0, arrive_p=ARRIVE):
    """mode: 'static' 静态预留 MAXLEN | 'contig' 连续按需 | 'paged' 分页。

    seed 是为了结果可复现（固定同一批请求），这里不涉及任何安全用途。
    """
    rng = random.Random(seed)
    arena = Arena(CAP) if mode != "paged" else None
    free_blocks = CAP // BLOCK
    waiting, running = deque(), []
    done = frag_fail = oom_fail = copies = 0
    used_sum = res_sum = 0
    for _ in range(steps):
        # 1. 新请求：prompt 和输出都是长尾分布（中位数 200 / 256，均值高出不少）
        while rng.random() < arrive_p:
            prompt = min(int(rng.lognormvariate(math.log(200), 0.8)), MAXLEN // 2)
            out = min(int(rng.lognormvariate(math.log(256), 1.0)), MAXLEN - prompt)
            waiting.append({"prompt": prompt, "out": max(out, 1), "len": 0, "start": None, "blocks": 0})

        # 2. 准入：先到先服务，队头进不来后面也别插队
        while waiting:
            r = waiting[0]
            if mode == "static":
                r["start"] = arena.malloc(MAXLEN)
                ok = r["start"] is not None
                r["len"] = r["prompt"]
            elif mode == "contig":
                r["start"] = arena.malloc(r["prompt"])
                ok = r["start"] is not None
                r["len"] = r["prompt"]
            else:
                need = -(-r["prompt"] // BLOCK)
                ok = free_blocks >= need + 1      # 多留 1 块给马上要生成的 token
                r["blocks"] = need
                free_blocks -= need
                r["len"] = r["prompt"]
            if not ok:
                break
            waiting.popleft()
            running.append(r)

        # 3. 每个在跑的请求生成一个 token
        still = []
        for r in running:
            r["len"] += 1
            if mode == "static":
                pass                             # 位置早就预留好了
            elif mode == "contig" and r["len"] > r["prompt"]:   # contig：prefill 时已一次分好，之后每个 token 都可能要扩
                if not arena.extend_in_place(r["start"], r["len"] - 1):
                    s = arena.malloc(r["len"])    # 后面没位置了：要么搬家，要么因为碎片失败
                    if s is None:
                        frag_fail += 1           # 总空闲够，但没有一整段连续的
                        arena.free_span(r["start"], r["len"] - 1)
                        continue
                    copies += 1
                    arena.free_span(r["start"], r["len"] - 1)
                    r["start"] = s
            elif r["len"] > r["blocks"] * BLOCK:  # paged：最后一块写满了 → 再拿一块
                if free_blocks == 0:
                    oom_fail += 1
                    free_blocks += r["blocks"]
                    continue
                r["blocks"] += 1
                free_blocks -= 1
            still.append(r)
        running = still

        # 4. 生成完的请求释放
        for r in [r for r in running if r["len"] >= r["prompt"] + r["out"]]:
            if mode == "static":
                arena.free_span(r["start"], MAXLEN)
            elif mode == "contig":
                arena.free_span(r["start"], r["len"])
            else:
                free_blocks += r["blocks"]
            running.remove(r)
            done += 1

        # 5. 统计：真正装着 KV 的 token 数 / 被占住的位置数
        used = sum(r["len"] for r in running)
        res = MAXLEN * len(running) if mode == "static" else (
            used if mode == "contig" else BLOCK * sum(r["blocks"] for r in running))
        used_sum += used
        res_sum += res
    return {"完成": done, "碎片失败": frag_fail, "显存不足": oom_fail, "搬家": copies,
            "利用率": used_sum / steps / CAP, "占用率": res_sum / steps / CAP}


def sec1():
    print("=" * 78)
    arrive = float(sys.argv[2]) if len(sys.argv) > 2 else ARRIVE   # 传个第 2 个参数就能换到达率
    print(f"1. 碎片模拟：容量 {CAP} 个 token，最长 {MAXLEN}，块大小 {BLOCK}；2000 步，每步平均到 {arrive} 个请求")
    print("=" * 78)
    print(f"{'分配方式':28s} {'完成':>5s} {'碎片失败':>8s} {'显存不足':>8s} {'搬家':>5s} {'利用率':>7s} {'占用率':>7s} {'浪费':>7s}")
    for mode, name in [("static", "静态预留（每次占满 MAXLEN）"), ("contig", "连续按需（像 torch.cat 扩 KV）"),
                       ("paged", "分页（块大小 16）")]:
        r = simulate(mode, arrive_p=arrive)
        print(f"{name:28s} {r['完成']:5d} {r['碎片失败']:8d} {r['显存不足']:8d} {r['搬家']:5d} "
              f"{r['利用率']:7.1%} {r['占用率']:7.1%} {r['占用率'] - r['利用率']:7.1%}")
    print("利用率 = 真正装着 KV 的 token ÷ 容量；占用率 = 被请求占住的位置 ÷ 容量；浪费 = 两者之差。")
    print("→ 静态预留：为每个请求按最大长度留位置，实际长度中位数只有几百 —— 池子 95% 被占住，")
    print("  却只有 15% 真的装着 KV（内部碎片：预留了没用上），完成的请求数只有另外两种的 1/4。")
    print("  连续按需：一个位置都不浪费，但总空闲够、却找不到一整段连续空间时会失败（外部碎片），")
    print("  扩容还要搬家几万次；占用率卡在 54% 左右再也上不去 —— 空闲的位置都是碎的。")
    print("  分页：只在每个请求最后一个没填满的块里浪费（最多 块大小-1 个 token，合计不到 1%），")
    print("  永远不要求连续，所以 0 次碎片失败；它只会因为池子真的满了而失败（显存不足那一列）。")


# =============================================================================
# 2. 真实张量上的分页 KV
# =============================================================================
def make_paged(pool_k, pool_v, table, L, KV, D):
    """把「全局 KV 池 + block table」包成两个 decode 实现。pool_*: [物理块数, 块大小, KV, D]。"""
    B, nblk = table.shape
    BS = pool_k.shape[1]

    def gather_then_sdpa(q):
        """方式 A：按 block table 把 K/V 收集成连续张量（一次拷贝），再交给普通 attention kernel。"""
        kg = pool_k[table].reshape(B, nblk * BS, KV, D)[:, :L].permute(0, 2, 1, 3)   # → [B, KV, L, D]
        vg = pool_v[table].reshape(B, nblk * BS, KV, D)[:, :L].permute(0, 2, 1, 3)
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            return F.scaled_dot_product_attention(q, kg, vg, enable_gqa=True)

    def paged_decode(q):
        """方式 B：不拷贝，按逻辑块逐块取物理块来算，块间用 online softmax 合并。

        这就是 PagedAttention kernel 的循环结构：`blk = table[:, j]` 那一行是间接寻址，
        后面几行和 vLLM triton_decode_attention.py:192-199 的更新公式一一对应。
        """
        g = q.shape[1] // KV
        q5 = q.reshape(B, KV, g, D).float()
        m = q.new_full((B, KV, g), -math.inf, dtype=torch.float32)
        l = torch.zeros_like(m)
        acc = torch.zeros(B, KV, g, D, device=q.device, dtype=torch.float32)
        for j in range(nblk):
            blk = table[:, j]                                       # [B] 各自去哪个物理块 —— 间接寻址
            kj = pool_k[blk].permute(0, 2, 1, 3)                    # [B, KV, BS, D]
            vj = pool_v[blk].permute(0, 2, 1, 3)
            s = torch.einsum("bkgd,bkld->bkgl", q5, kj.float()) / math.sqrt(D)     # [B,KV,g,BS]
            if (j + 1) * BS > L:                                    # 最后一块：没写过的位置不能参与
                pos = torch.arange(BS, device=q.device)
                s = s.masked_fill((pos >= L - j * BS)[None, None, None, :], -math.inf)
            m_new = torch.maximum(m, s.amax(-1))
            alpha = torch.exp(m - m_new)
            p = torch.exp(s - m_new[..., None])
            l = l * alpha + p.sum(-1)
            acc = acc * alpha[..., None] + torch.einsum("bkgl,bkld->bkgd", p.to(vj.dtype), vj).float()
            m = m_new
        return (acc / l[..., None]).reshape(B, 32, 1, D)

    return gather_then_sdpa, paged_decode


def sec2():
    print()
    print("=" * 78)
    print("2. 分页 KV Cache：slot_mapping 写入 + block table 间接寻址 + 按块循环的 decode")
    print("=" * 78)
    BS, NB = 16, 64                       # 块大小 16；一共 64 个物理块 = 1024 个 token 位
    KV, D, B, L = 8, 128, 3, 300          # 3 个请求、各 300 个 token → 每个要 19 块（最后一块只用 12 个位置）
    nblk = -(-L // BS)
    pool_k = torch.zeros(NB, BS, KV, D, device=dev, dtype=torch.bfloat16)   # 全局 KV 池，所有请求共用
    pool_v = torch.zeros(NB, BS, KV, D, device=dev, dtype=torch.bfloat16)
    table = torch.randperm(NB, device=dev)[: B * nblk].view(B, nblk)         # 逻辑块 → 物理块：乱序、不连续
    k_true = torch.randn(B, L, KV, D, device=dev, dtype=torch.bfloat16)     # 「刚算出来」的 K/V
    v_true = torch.randn(B, L, KV, D, device=dev, dtype=torch.bfloat16)
    q = torch.randn(B, 32, 1, D, device=dev, dtype=torch.bfloat16)

    # 写入：第 b 个请求的第 t 个 token 落在 物理块 table[b, t // BS] 的第 t % BS 个位置。
    # 物理块号 × 块大小 + 块内偏移 压成一个 flat slot —— vLLM 里叫 slot_mapping。
    slot = (table[:, :, None] * BS + torch.arange(BS, device=dev)).reshape(B, nblk * BS)[:, :L]
    pool_k.view(NB * BS, KV, D)[slot.reshape(-1)] = k_true.reshape(-1, KV, D)
    pool_v.view(NB * BS, KV, D)[slot.reshape(-1)] = v_true.reshape(-1, KV, D)
    print(f"请求 0 的 block table（前 8 个逻辑块 → 物理块）   : {table[0, :8].tolist()}")
    print(f"请求 0 前 20 个 token 的 slot（物理块×16+块内偏移）: {slot[0, :20].tolist()}")
    print(f"300 个 token 占 {nblk} 块 = {nblk * BS} 个位置，最后一块浪费 {nblk * BS - L} 个（最多 块大小-1）")

    # 参考：K/V 连续存放时的 GQA decode（D1 的分组循环）
    kc = k_true.permute(0, 2, 1, 3).float()                # [B, KV, L, D]
    vc = v_true.permute(0, 2, 1, 3).float()
    g = 32 // KV
    ref = []
    for gi in range(g):
        s = (q[:, gi::g].float() @ kc.transpose(-1, -2)) / math.sqrt(D)
        ref.append(torch.softmax(s, -1) @ vc)
    ref = torch.stack(ref, dim=2).reshape(B, 32, 1, D)

    gather_fn, paged_fn = make_paged(pool_k, pool_v, table, L, KV, D)
    a, b = gather_fn(q).float(), paged_fn(q).float()
    print(f"方式 A gather + cuDNN   vs 连续存放参考 : 最大绝对误差 {(a - ref).abs().max().item():.2e}")
    print(f"方式 B 按块循环         vs 连续存放参考 : 最大绝对误差 {(b - ref).abs().max().item():.2e}")

    # 同样的逻辑内容换一套物理布局：把每个物理块搬到另一个物理块，block table 跟着改，结果必须不变
    perm = torch.randperm(NB, device=dev)
    pool_k2, pool_v2 = torch.zeros_like(pool_k), torch.zeros_like(pool_v)
    pool_k2[perm[table]] = pool_k[table]
    pool_v2[perm[table]] = pool_v[table]
    _, paged_fn2 = make_paged(pool_k2, pool_v2, perm[table], L, KV, D)
    b2 = paged_fn2(q).float()
    print(f"物理块全部打乱重排后 方式 B 的误差     : 最大绝对误差 {(b2 - ref).abs().max().item():.2e}"
          "   ← 逻辑块→物理块的映射怎么变都行")

    # 计时：decode B=16、L=4096（256 个块/请求）
    print()
    B2, L2 = 16, 4096
    nblk2 = L2 // BS
    pool_k = torch.randn(B2 * nblk2, BS, KV, D, device=dev, dtype=torch.bfloat16)
    pool_v = torch.randn(B2 * nblk2, BS, KV, D, device=dev, dtype=torch.bfloat16)
    table = torch.randperm(B2 * nblk2, device=dev).view(B2, nblk2)
    q = torch.randn(B2, 32, 1, D, device=dev, dtype=torch.bfloat16)
    gather_fn, paged_fn = make_paged(pool_k, pool_v, table, L2, KV, D)
    kc = pool_k[table].reshape(B2, L2, KV, D).permute(0, 2, 1, 3).contiguous()    # 假装连续存放
    vc = pool_v[table].reshape(B2, L2, KV, D).permute(0, 2, 1, 3).contiguous()
    kv_bytes = 2 * B2 * KV * L2 * D * 2
    t_paged = bench(lambda: paged_fn(q), iters=3, reps=3)
    t_gather = bench(lambda: gather_fn(q), iters=10)

    def contig():
        with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]):
            return F.scaled_dot_product_attention(q, kc, vc, enable_gqa=True)

    t_contig = bench(contig, iters=10)
    print(f"decode B={B2} L={L2}（{nblk2} 个块/请求，K/V 共 {kv_bytes / 1e6:.0f} MB）；"
          f"按 315 GB/s 的下限是 {kv_bytes / 315e9 * 1e3:.3f} ms")
    print(f"   连续存放 + cuDNN kernel            : {t_contig:8.3f} ms")
    print(f"   gather 成连续（拷贝一遍 K/V）+ cuDNN: {t_gather:8.3f} ms   ← 多出来的是把 K/V 读一遍再写一遍")
    print(f"   PyTorch 按块循环（不拷贝）         : {t_paged:8.3f} ms   ← 每个块发 ~10 个小 kernel，共 {nblk2} 块")
    print("→ 方式 B 慢是因为 PyTorch 每个块都要从 CPU 重新发 kernel；真正的 PagedAttention kernel")
    print("  在一个 CTA 里顺着 block table 循环，间接寻址只是每次多读一个整数。")
    del pool_k, pool_v, kc, vc, q
    torch.cuda.empty_cache()


# =============================================================================
# 3. 迷你 block manager
# =============================================================================
class MiniBlockManager:
    """vLLM V1 的 BlockPool + KVCacheManager 缩到最小：只留 分配 / 释放 / 引用计数 / 写时复制。"""

    def __init__(self, num_blocks, block_size):
        self.block_size = block_size
        self.free_blocks = deque(range(num_blocks))   # 空闲物理块。这里先进先出，和书上 §5.3.1 的例子对得上
        self.tables: dict[str, list[int]] = {}   # 请求 → [逻辑块 0 的物理块, 逻辑块 1 的物理块, ...]
        self.ref = defaultdict(int)              # 物理块 → 被多少个请求引用
        self.cow_copies = 0

    def prefill(self, rid, n_tokens):
        need = -(-n_tokens // self.block_size)
        assert len(self.free_blocks) >= need, "没有足够的空闲块"
        self.tables[rid] = [self.free_blocks.popleft() for _ in range(need)]
        for b in self.tables[rid]:
            self.ref[b] += 1

    def fork(self, rid, new_rid):
        """并行采样 / beam search：新请求共享父请求已有的块，引用计数 +1。"""
        self.tables[new_rid] = list(self.tables[rid])
        for b in self.tables[new_rid]:
            self.ref[b] += 1

    def append(self, rid, len_now):
        """decode 出一个新 token，写下标为 len_now 的位置（从 0 数）。"""
        t = self.tables[rid]
        if len_now % self.block_size == 0:       # 上一块是满的 → 必须拿新块
            t.append(self.free_blocks.popleft())
            self.ref[t[-1]] += 1
        elif self.ref[t[-1]] > 1:                # 最后一块没满、但被别人共享着 → 写时复制
            old, new = t[-1], self.free_blocks.popleft()
            # 真实系统里这里是一次设备端拷贝（vLLM 把它记进待执行的 CoW 队列，由 worker 去做）
            self.cow_copies += 1
            self.ref[old] -= 1
            self.ref[new] += 1
            t[-1] = new

    def free(self, rid):
        for b in self.tables.pop(rid):
            self.ref[b] -= 1
            if self.ref[b] == 0:
                self.free_blocks.append(b)

    def show(self, title):
        print(f"  {title}")
        for rid, t in self.tables.items():
            print(f"     {rid}: block table {t}   引用计数 {[self.ref[b] for b in t]}")
        print(f"     空闲块 {list(self.free_blocks)}")

    def blocks_in_use(self):
        return sum(c > 0 for c in self.ref.values())


def sec3():
    print()
    print("=" * 78)
    print("3. 迷你 block manager：按需分配 → 共享 → 写时复制")
    print("=" * 78)
    print("场景一（书上 §5.3.1 的例子）：8 个物理块，块大小 4")
    m = MiniBlockManager(8, 4)
    m.prefill("A", 5)                            # "The capital city of France is" → 5 个 token
    m.prefill("B", 2)                            # "Hello world" → 2 个 token
    m.show("prefill 之后：")
    for i in range(5, 10):
        m.append("A", i)                         # A 再生成 5 个 token，到 10
    for i in range(2, 5):
        m.append("B", i)                         # B 再生成 3 个，到 5
    m.show("各自生成几个 token 之后：")
    m.free("A")
    m.show("A 结束并释放之后（它的块回到空闲池，B 的块不受影响）：")

    print()
    print("场景二：并行采样 n=2 —— 两个样本共享同一个 prompt 的 KV")
    m = MiniBlockManager(8, 4)
    m.prefill("S0", 5)                           # prompt 5 个 token：块 0 满，块 1 只用了 1 个位置
    m.fork("S0", "S1")
    m.show("fork 之后（两个样本指向同一批物理块）：")
    m.append("S0", 5)                            # S0 要往「块 1」写新 token，但块 1 被共享 → 写时复制
    m.show("S0 写了一个 token 之后（谁要写谁搬走：S0 拿到块 1 的私有副本，S1 继续用原块）：")
    m.append("S1", 5)
    m.append("S0", 6)
    m.show("各写各的之后（块 0 仍然共享 —— 它是满的，没人再往里写）：")
    print(f"  写时复制发生 {m.cow_copies} 次；现在占用 {m.blocks_in_use()} 块，"
          f"不共享的话两个样本各存一份要 4 块")
    print()
    print("对照 vLLM V1 源码（本地 vllm-Guide/vllm，2026-12-22 的 main）：")
    print("  vllm/v1/core/block_pool.py:109        class BlockPool —— 全部块 + free_block_queue + 哈希表")
    print("  vllm/v1/core/block_pool.py:704        get_new_blocks：从 free_block_queue 头上取，ref_cnt 置 1")
    print("  vllm/v1/core/block_pool.py:816        touch：前缀命中时 ref_cnt += 1（= 上面的 fork）")
    print("  vllm/v1/core/block_pool.py:840        free_blocks：ref_cnt -= 1，归零的块放回队列")
    print("  vllm/v1/core/single_type_kv_cache_manager.py:605  _apply_cow：改 block table + 记一次待执行的拷贝")
    print("  vllm/v1/core/kv_cache_utils.py:247    FreeKVCacheBlockQueue：双向链表（第 2 周手写过的那种）")


if __name__ == "__main__":
    want = sys.argv[1] if len(sys.argv) > 1 else "123"
    for n in "123":
        if n in want:
            globals()[f"sec{n}"]()
