# 导入 PyTorch 核心库（包含张量运算、Dynamo 图捕获及 torch.compile 等功能）
import torch

# 1. Dispatcher 概念：同一个 API，不同后端
# 使用 hasattr 防御性检查 torch.overrides 中是否存在 get_default_backend 属性；
# 若存在则打印该函数对象，否则打印空字符串 ''（常规 PyTorch 版本中通常无此属性，会输出空行）
print("get_default_backend: ", torch.overrides.get_default_backend if hasattr(torch.overrides,'get_default_backend') else '')

# 2. explain：看图断裂（Graph Break）
# 定义一个“干净”的纯张量计算函数，无动态控制流或 Python 副作用
def f_clean(x):
    # 对输入张量 x 做逐元素乘以 2 的操作
    y = x * 2
    # 对 y 执行 ReLU 激活后再加 1，并返回结果（整个过程可完整捕获为 1 张计算图）
    return torch.relu(y) + 1

# 定义一个包含数据依赖分支的函数，用于演示图断裂
def f_break(x):
    # 对输入张量 x 做逐元素乘以 2 的操作
    y = x * 2
    # 判断张量元素之和是否大于 0；由于结果依赖运行时的 tensor 具体数值，
    # TorchDynamo 无法在编译期确定走哪个分支，因此会在此处触发“图断裂”
    if x.sum() > 0:      # 依赖 tensor 值 -> 断裂
        # 若满足条件，对 y 执行加 1 操作（会作为断裂后的新子图或回退到 Python 执行）
        y = y + 1
    # 返回最终张量 y
    return y

# 遍历测试列表，分别传入 (函数对象, 描述名称) 对比分析无分支与有分支函数的图捕获情况
for fn, name in [(f_clean, "无控制流"), (f_break, "有 tensor 分支")]:
    # 调用 torch._dynamo.explain(fn) 包装目标函数，并传入长度为 8 的随机正态分布张量试运行，
    # 返回包含捕获子图数量、断裂原因等诊断信息的 ExplainOutput 对象 r
    r = torch._dynamo.explain(fn)(torch.ones(8))
    r1 = torch._dynamo.explain(fn)(-torch.ones(8))
    # 格式化输出：名称、捕获到的计算图数量 (graph_count)，以及遍历 break_reasons 提取的每条断裂原因文本
    print(f"{name}: graph_count={r.graph_count}, break_reasons={[str(b.reason) for b in r.break_reasons]}")
    print(f"{name}: graph_count={r1.graph_count}, break_reasons={[str(b.reason) for b in r1.break_reasons]}")

# 3. 常见断裂源
# 定义一个包含 Python 副作用（Side Effect）的函数
def f_side_effect(x):
    # 调用 Python 内置 print 输出日志；这类 I/O 副作用无法安全放入纯张量计算图中，会触发图断裂
    print("side effect")      # Python 副作用 -> 断裂
    # 执行张量乘法并返回结果（print 之后的计算会切分到下一个子图中）
    return x * 2

# 使用 explain 分析 f_side_effect，传入长度为 8 的随机张量执行追踪
r = torch._dynamo.explain(f_side_effect)(torch.randn(8))
# 打印副作用导致的图数量以及具体的断裂原因列表
print("副作用: graph_count=", r.graph_count, [str(b.reason) for b in r.break_reasons])

# 4. 编译前后对比（需要 cl 在 PATH，否则会报 InvalidCxxCompiler）
# 使用 try 块捕获可能发生的编译/运行异常（如 Windows 下未配置 MSVC 编译器 cl.exe 或无 CUDA 环境）
try:
    # 使用 torch.compile 编译 f_clean（默认使用 Inductor 后端，将算子融合并生成高性能机器/GPU 代码）
    g = torch.compile(f_clean)
    # 在 CUDA（GPU）设备上创建一个 1024x1024 的随机正态分布浮点张量作为测试输入
    x = torch.randn(1024, 1024, device="cuda")
    # 循环执行 3 次（第 1 次会触发实际的图捕获与内核编译/预热，后续 2 次复用已编译好的内核）
    for _ in range(3):
        # 调用编译后的函数 g 处理张量 x
        g(x)
    # 若 3 次调用均顺利完成，打印编译成功提示
    print("compile 成功")
# 捕获 try 块中抛出的任意异常对象并赋值给 ex
except Exception as ex:
    # 打印失败提示、异常类名（如 InvalidCxxCompiler、AssertionError 等）以及异常信息的前 80 个字符
    print("compile 失败（预期，若 cl 未激活）:", type(ex).__name__, str(ex)[:80])