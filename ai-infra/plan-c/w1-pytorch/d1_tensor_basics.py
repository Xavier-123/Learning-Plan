import torch

# ==============================================================================
# 1. shape / stride / storage 的关系
# ==============================================================================
# 创建一个包含 0~11 的一维连续张量（底层 Storage 是一段连续的 12 个整数），
# 然后通过 reshape(3, 4) 改变视图形状为 3 行 4 列（不拷贝数据，与原张量共享底层存储）
x = torch.arange(12).reshape(3, 4)

# shape: 张量的逻辑形状，即 (3, 4)
# stride: 步长，表示在每个维度上移动 1 步时，在底层一维连续存储中需要跳过多少个元素。
# 对于 (3, 4) 的连续张量，stride 为 (4, 1)：换行需跳过 4 个元素，换列需跳过 1 个元素。
print("shape:", x.shape, "stride:", x.stride())

# transpose(0, 1) 交换第 0 维和第 1 维（矩阵转置）。
# 该操作【不会】复制或重排底层内存数据，只是返回一个新的视图（修改了 shape 和 stride 元信息）。
y = x.transpose(0, 1)

# 转置后 shape 变为 (4, 3)，对应的 stride 也跟着交换为 (1, 4)。
# is_contiguous(): 检查内存是否连续（按行优先存储时，stride 应严格从大到小排列且满足累乘关系）。
# 因为此时 stride=(1, 4) 变成了“跨行步长为 1、跨列步长为 4”，不再符合连续排列，因此返回 False。
print("transpose 后 stride:", y.stride(), "is_contiguous:", y.is_contiguous())

# view() 只能在连续（或 stride 兼容）的张量上直接修改形状，且不拷贝数据。
print("view 失败演示:", end=" ")
try:
    # 尝试将不连续的 y 展平为一维，会直接报错 RuntimeError: view size is not compatible...
    y.view(-1)
except RuntimeError as e:
    # 捕获异常并打印异常类型和前 60 个字符的报错信息
    print(type(e).__name__, str(e)[:60])

# 先调用 .contiguous()：在内存中新开辟一块空间，按当前形状 (4, 3) 重新把数据连续排列拷贝一份（stride 变为 (3, 1)），
# 变成连续张量后，就可以安全地调用 .view(-1) 展平为形状 (12,) 的一维张量了。
print("contiguous 后 OK:", y.contiguous().view(-1).shape)


# ==============================================================================
# 2. dtype 与字节数（显存/内存占用的基础计算）
# ==============================================================================
# 遍历常见的数据类型：单精度浮点(4字节)、脑浮点(2字节)、半精度浮点(2字节)、8位整型(1字节)
for dt in [torch.float32, torch.bfloat16, torch.float16, torch.int8]:
    # 在 CPU 上创建一个 1024x1024（共 1,048,576 个元素）的全零张量
    t = torch.zeros(1024, 1024, dtype=dt)
    # t.numel(): 张量中元素的总个数（1024 * 1024 = 1,048,576）
    # t.element_size(): 单个元素占用的字节数（float32=4, bfloat16/float16=2, int8=1）
    # 两者相乘得到总字节数，除以 1e6 换算成十进制 MB（注意：若按 1024*1024 算 MiB 则分别是 4/2/2/1 MiB）
    print(f"{str(dt):18s} {t.numel() * t.element_size() / 1e6:8.2f} MB")


# ==============================================================================
# 3. device 迁移是复制（跨设备必然触发数据拷贝）
# ==============================================================================
# 在默认设备（CPU 内存）上生成一个包含 1000 个标准正态分布随机数的张量
a = torch.randn(1000000)

# 将张量从 CPU 迁移到 GPU（CUDA 显存）。
# 因为 CPU 内存和 GPU 显存在物理上是隔离的，无法共享指针，所以跨设备 .to() 一定会申请新显存并拷贝数据。
# （注：如果原本就在同一设备上调用 .to(同一设备)，则不会复制，直接返回自身）
b = a.to("cuda")

# 打印两个张量所在的设备（a 在 cpu，b 在 cuda:0）
print("a.device:", a.device, "b.device:", b.device)

# data_ptr() 返回底层存储首元素的内存/显存地址指针。
# 由于发生了跨设备拷贝，两者指向完全不同的物理空间，因此结果必定为 False（不共享存储）。
print("共享存储?", a.data_ptr() == b.data_ptr())


# ==============================================================================
# 4. 显存三件套（PyTorch CUDA 缓存分配器的核心监控指标）
# ==============================================================================
# memory_allocated(): 当前所有活跃张量【实际占用】的显存大小（比如上面只有 b 在 GPU 上，约 4000 字节）。
print("allocated:", torch.cuda.memory_allocated() / 1e6, "MB")

# memory_reserved(): PyTorch 的 CUDA 缓存分配器当前向显卡驱动【申请并保留】的显存池总大小。
# PyTorch 为了避免频繁调用耗时的 cudaMalloc/cudaFree，会一次性向显卡批发较大块显存自己管理（类似内存池），
# 即使张量被 del 释放，这部分显存也会留在 reserved 中供后续复用，因此通常 reserved >= allocated。
print("reserved :", torch.cuda.memory_reserved() / 1e6, "MB")

# max_memory_allocated(): 自程序启动（或上次调用 reset_peak_memory_stats()）以来，
# 实际占用显存达到过的【历史峰值】，排查模型训练 OOM（显存溢出）时最看重这个指标。
print("max_alloc:", torch.cuda.max_memory_allocated() / 1e6, "MB")