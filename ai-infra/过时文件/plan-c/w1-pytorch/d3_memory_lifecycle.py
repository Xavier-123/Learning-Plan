import torch

def show(tag):
    print(f"{tag:28s} alloc={torch.cuda.memory_allocated()/1e6:8.1f}MB "
          f"reserved={torch.cuda.memory_reserved()/1e6:8.1f}MB")

show("初始")
a = torch.zeros(1024, 1024, 32, device="cuda")   # 128 MB
show("分配 128MB")
b = torch.zeros(1024, 1024, 32, device="cuda")
show("再分配 128MB")
del a
show("del a（allocated 立刻降）")
del b
show("del b（reserved 不降）")
torch.cuda.empty_cache()
show("empty_cache 后")

# 碎片演示：总量够但形状不匹配
torch.cuda.empty_cache()
blocks = [torch.zeros(1024, 1024, 8, device="cuda") for _ in range(8)]  # 8 x 32MB
show("8 块 32MB")
del blocks[::2]        # 释放间隔的 4 块
show("释放间隔 4 块（出现空洞）")
try:
    big = torch.zeros(1024, 1024, 32, device="cuda")   # 要 128MB 连续
    show("申请 128MB 连续成功")
except RuntimeError as e:
    print("OOM:", str(e)[:100])