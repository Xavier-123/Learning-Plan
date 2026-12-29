import torch
# 导入 PyTorch Profiler 的核心组件：
# - profile: 性能采集上下文管理器
# - record_function: 用于在代码段中自定义打标（划定逻辑区间）
# - ProfilerActivity: 指定采集 CPU 还是 CUDA（GPU）活动
# - schedule: 定义采集周期的状态机（等待、预热、正式采集、重复次数）
from torch.profiler import profile, record_function, ProfilerActivity, schedule

# 1. 准备测试数据：直接在 GPU 显存上创建两个 4096x4096 的随机单精度浮点矩阵
# 选较大的矩阵是为了让 GPU 计算耗时足够显著，便于观察性能瓶颈
a = torch.randn(4096, 4096, device="cuda")
b = torch.randn(4096, 4096, device="cuda")

# 2. 定义待测工作负载（Workload），模拟 LLM 推理的两阶段结构
def workload():
    # 使用 record_function 标记 "prefill" 区间，在最终报告和 Trace 图中可见
    with record_function("prefill"):
        c = a @ b            # 矩阵乘法（底层调用 cuBLAS GEMM kernel）
        c = torch.relu(c)    # 逐元素激活函数


    # 使用 record_function 标记 "decode" 区间
    with record_function("decode"):
        for _ in range(5):   # 模拟循环迭代计算
            c = c @ b
    return c

# 3. GPU 预热（Warmup）与同步
# 提前运行 3 次，消除首次运行带来的冷启动开销（如 CUDA 上下文初始化、内存池分配、cuBLAS 寻找最优算法等）
for _ in range(3):
    workload()
# 强制 CPU 等待 GPU 完成上述所有异步排队的计算任务，防止预热任务污染后续的 Profiler 数据
torch.cuda.synchronize()

# 4. 配置并启动 Profiler
with profile(
    # 同时采集 CPU 端（算子调度、Python 开销、Kernel 发射）和 GPU 端（Kernel 实际执行）耗时
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    # 设置采集调度计划：跳过前 1 步，预热 Profiler 1 步，正式采集 2 步，共执行 1 轮（总计需 4 步）
    schedule=schedule(wait=1, warmup=1, active=2, repeat=1),
    record_shapes=True,   # 记录每个算子的输入张量维度信息（如 [4096, 4096]）
    profile_memory=True,  # 追踪显存/内存的分配与释放统计
    with_stack=False,     # 关闭 Python 调用栈追踪（开启可定位代码行号，但会引入较大性能开销）
) as prof:
    # 循环次数必须与 schedule(1 + 1 + 2 = 4) 匹配
    for _ in range(4):
        workload()
        # 通知 Profiler 当前迭代结束，推动 schedule 状态机向前推进一格（非常关键！）
        prof.step()

# （注：离开 with 块时，Profiler 会自动等待 GPU 同步并汇总所有采集到的事件）

# 5. 打印统计摘要表
print(prof.key_averages().table(
    sort_by="self_cuda_time_total", # 按“算子自身在 GPU 上消耗的总时间”降序排列
    row_limit=15,                   # 只显示排名前 15 的算子
    max_name_column_width=50        # 限制算子名称列的最大宽度为 50 个字符，防止终端折行混乱
))

# 6. 导出可视化 Trace 文件
# 生成的 JSON 文件可在 Perfetto UI (ui.perfetto.dev) 或 Chrome (chrome://tracing) 中打开
prof.export_chrome_trace("w1_trace.json")
print("trace 已导出: w1_trace.json")