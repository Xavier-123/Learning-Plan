import torch, time

# a = torch.randn(4096, 4096, device="cuda")
# b = torch.randn(4096, 4096, device="cuda")

a = torch.randn(1024, 1024, device="cuda")
b = torch.randn(1024, 1024, device="cuda")

# ================= 1. 默认流串行 =================
# 【synchronize()】：阻塞 CPU，等上面 randn 初始化在 GPU 上彻底跑完，保证测速起点干净
torch.cuda.synchronize()
t0 = time.time()
for _ in range(10):
    c = a @ b  # CPU 只是异步往默认流里塞任务，循环瞬间就会跑完
# 【synchronize()】：再次阻塞 CPU 等 GPU 算完。
# 不加这行，time.time() 测出来的只是“CPU 派发指令”的时间，而不是 GPU 真实计算耗时
# print(f"默认流串行 10 次: {(time.time()-t0)*1e3:.1f} ms")
torch.cuda.synchronize()
print(f"默认流串行 10 次: {(time.time()-t0)*1e3:.1f} ms")


# ================= 2. 两个独立流（为什么没能并行加速） =================
s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
torch.cuda.synchronize()
t0 = time.time()
with torch.cuda.stream(s1):
    for _ in range(10):
        c1 = a @ b  # 往 s1 队列派发 10 个矩阵乘
with torch.cuda.stream(s2):
    for _ in range(10):
        c2 = a @ b  # 往 s2 队列派发 10 个矩阵乘
        # (注：若 c1/c2 首次分配触发向驱动申请显存 cudaMalloc，还会引发隐式同步)
# 【synchronize()】：阻塞 CPU，等待 s1 和 s2 里的 20 个任务全部执行完毕
torch.cuda.synchronize()
# 【核心原因】：4096x4096 的矩阵乘计算量极大，s1 已经把 GPU 算力(SM)/显存带宽吃满了。
# 此时即使开了两个逻辑流，GPU 硬件层面没有多余资源给 s2 并发，结果依然是串行排队（耗时约等于单流 10 次的两倍）。
print(f"双流 10+10 次: {(time.time()-t0)*1e3:.1f} ms")


# ================= 3. 跨流依赖（流间同步） =================
with torch.cuda.stream(s1):
    r = a @ b
    ev = torch.cuda.Event()
    # 【record()】：在 s1 队列的当前位置插一个“标记(锚点)”，代表 r = a @ b 到此完成。
    # 特点：既不阻塞 CPU，也不阻塞 GPU，纯粹用于记录任务进度。
    ev.record(s1)

with torch.cuda.stream(s2):
    # 【wait_event()】：解决跨流数据依赖！让 s2 在 GPU 端等待 s1 的 ev 标记完成，再执行 out = r * 2。
    # 特点：只阻塞 GPU 的 s2 流，完全不卡 CPU（CPU 可以继续往下执行代码或发指令）。
    s2.wait_event(ev)
    out = r * 2
    out = out.unsqueeze(0)

# 【synchronize()】：阻塞 CPU，确保 GPU 端跨流任务已全部真正跑完（若后续 CPU 要读取 out 的数值，必须等它完）
torch.cuda.synchronize()
print("跨流依赖 OK:", out.shape)