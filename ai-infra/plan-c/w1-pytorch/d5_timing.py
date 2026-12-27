import time
import statistics
import torch

if not torch.cuda.is_available():
    raise RuntimeError("需要 CUDA GPU 环境才能运行此基准测试")

a = torch.randn(4096, 4096, device="cuda")
b = torch.randn(4096, 4096, device="cuda")

# a = torch.randn(128, 128, device="cuda")
# b = torch.randn(128, 128, device="cuda")

# =====================================================================
# 第一阶段：冷启动 vs 预热后（必须放最前面，才能抓到真正的冷启动）
# =====================================================================
# 首次矩阵乘会触发 CPU 端 cuBLAS 初始化和显存首次分配，用 time.time()+同步才能测全
torch.cuda.synchronize()
t0 = time.time()
c = a @ b
torch.cuda.synchronize()
print(f"1. 首次冷启动 (含初始化) : {(time.time() - t0) * 1e3:8.3f} ms")

# 充分预热（让 cuBLAS、显存池、GPU 频率进入稳定状态）
for _ in range(10):
    c = a @ b
torch.cuda.synchronize()

s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
s.record()
c = a @ b
e.record()
e.synchronize()  # 只需等待结束事件 e 完成即可读取耗时
print(f"2. 预热后纯 GPU (Event)  : {s.elapsed_time(e):8.3f} ms")


# =====================================================================
# 第二阶段：验证异步派发陷阱（此时已无冷启动干扰，现象最纯粹）
# =====================================================================
# 错误：未同步（此时能干净地看到 < 0.1 ms 的纯 CPU 派发耗时）
torch.cuda.synchronize()
t0 = time.time()
c = a @ b
t1 = time.time()
print(f"3. time.time 未同步(错)  : {(t1 - t0) * 1e3:8.3f} ms")

# 正确：前后同步（端到端耗时 = GPU 计算 + 微小的 CPU 派发与同步开销）
torch.cuda.synchronize()
t0 = time.time()
c = a @ b
torch.cuda.synchronize()
t1 = time.time()
print(f"4. time.time 前后同步    : {(t1 - t0) * 1e3:8.3f} ms")


# =====================================================================
# 第三阶段：工业级标准测速函数（预热 + 复用Event + 清L2 + 中位数）
# =====================================================================
def bench(fn, n=50, warmup=10, flush_l2=True):
    # 动态获取当前 GPU 的 L2 Cache 大小，申请双倍缓冲区用于清缓存
    cache = None
    if flush_l2:
        l2_bytes = torch.cuda.get_device_properties(0).L2_cache_size
        cache = torch.empty(max(l2_bytes * 2, 1024 * 1024), dtype=torch.uint8, device="cuda")

    # 1) 充分预热
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    # 2) 在循环外创建 Event，避免每次迭代重复申请/销毁
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    times = []
    for _ in range(n):
        if cache is not None:
            # 在开始计时前把 L2 刷掉；因在 start_ev 之前，不计入 fn 耗时
            cache.zero_()

        start_ev.record()
        fn()
        end_ev.record()
        # 用全局同步，防止 fn 内部开了多流导致只等单流不准确
        torch.cuda.synchronize()
        times.append(start_ev.elapsed_time(end_ev))

    # 3) 取中位数，抗后台调度抖动和偶发毛刺
    return statistics.median(times)


print(f"5. 工业级 bench (清L2)   : {bench(lambda: a @ b, flush_l2=True):8.3f} ms")
time.sleep(2)   # 散热，恢复GPU性能
print(f"6. 工业级 bench (不清L2) : {bench(lambda: a @ b, flush_l2=False):8.3f} ms")