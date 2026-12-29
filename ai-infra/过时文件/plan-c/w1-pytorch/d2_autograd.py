import torch  # 导入 PyTorch 深度学习框架

x = torch.randn(4, requires_grad=True)  # 创建一个长度为 4 的标准正态分布随机张量，并开启梯度追踪
print("x.is_leaf:", x.is_leaf)          # 打印 x 是否为叶子节点；用户直接创建且 requires_grad=True 的张量是叶子节点，输出 True

y = x * 2  # 对 x 执行乘法运算得到 y；由于输入 x 需要梯度，输出 y 也会自动开启梯度追踪（requires_grad=True）
print("y.is_leaf:", y.is_leaf, "y.grad_fn:", y.grad_fn)  # y 是由运算生成的，因此不是叶子节点（False），grad_fn 记录生成它的乘法节点 MulBackward0

z = y.sum()  # 对 y 的所有元素求和，得到一个标量张量 z（PyTorch 反向传播通常需要从标量出发）
print("z.grad_fn:", z.grad_fn)                             # 打印 z 的梯度函数 SumBackward0，表示 z 是通过求和操作生成的
print("z.grad_fn.next_functions:", z.grad_fn.next_functions)  # 查看计算图中 z 的前驱节点，会指向 y 的 grad_fn（即 MulBackward0），以此连成反向传播链条

z.backward()  # 从 z 出发执行反向传播，计算所有叶子节点的梯度（dz/dx = 2），并在计算完成后默认释放计算图
print("x.grad:", x.grad)  # 打印 x 累积到的梯度 tensor([2., 2., 2., 2.])（注：中间非叶子节点 y 的 grad 默认不会被保留）

# 梯度是累加不是覆盖 —— 这是最常见的 bug 来源
z2 = (x * 3).sum()  # 使用同一个叶子节点 x 构建一个新的计算图，这次理论梯度应为 3
z2.backward()       # 再次反向传播；算出的新梯度 [3, 3, 3, 3] 会直接“加”到原有的 x.grad 上，而不会清零覆盖
print("第二次 backward 后 x.grad（累加了）:", x.grad)  # 输出累加后的结果 tensor([5., 5., 5., 5.])（实际训练每次 step 前需用 zero_() 清零）

# retain_graph 的作用
w = torch.randn(4, requires_grad=True)  # 创建一个新的需要梯度的叶子张量 w
out = (w * 2).sum()                   # 构建以 w 为起点的计算图，得到标量输出 out
out.backward(retain_graph=True)       # 执行反向传播，但传入 retain_graph=True 强制保留计算图及其中间状态，不释放图结构
print("retain_graph 后可再来一次")     # 提示此时计算图依然存在，可以再次调用 backward
out.backward()                        # 对同一个计算图执行第二次反向传播（本次默认为 retain_graph=False，结束后释放图；w.grad 累加为 [4,4,4,4]；若再来第三次会报错）

# 推理为什么要 no_grad
def f(t):
    # 连续做 6 次 sin 运算
    # 因为 (sin(x))' = cos(x)，反向传播时 PyTorch 必须把每一步的输入 t 留在显存里
    for _ in range(6):
        t = torch.sin(t)
    return t.sum()

a = torch.randn(10000, 10000, device="cuda", requires_grad=True)  # 在 GPU 上创建 10000×10000 的 float32 张量（约占 400MB 显存），并开启梯度追踪
torch.cuda.reset_peak_memory_stats()  # 重置 CUDA 峰值显存统计（把当前已分配显存作为新的统计基准）
r = f(a)                              # 默认模式下执行前向计算：PyTorch 会构建计算图并记录算子依赖
print("带图峰值显存:", torch.cuda.max_memory_allocated() / 1e6, "MB")  # 打印本轮统计到的 GPU 峰值已分配显存（除以 1e6 换算为 MB）

# 关键：必须先释放上一轮保留了计算图的 r，再测下一轮
del r

torch.cuda.reset_peak_memory_stats()  # 再次重置 CUDA 峰值显存统计，准备测量 no_grad 模式
with torch.no_grad():                 # 进入无梯度上下文管理器：临时关闭代码块内所有张量的自动求导与计算图构建
    r = f(a)                          # 在不建图、不缓存反向传播中间激活值的情况下执行计算（模型推理/评估的标准做法）
print("no_grad 峰值显存:", torch.cuda.max_memory_allocated() / 1e6, "MB")  # 打印关闭梯度追踪后的 GPU 峰值显存