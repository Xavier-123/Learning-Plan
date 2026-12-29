"""Day 0 · 这张卡的显存溢出行为：不报 OOM，而是悄悄溢出到系统内存

Windows + NVIDIA 驱动默认开着 Sysmem Fallback：显存用满之后，多出来的页放进系统内存，
程序照常跑完，只是那部分访问慢好几倍。不先知道这件事，本周（以及第 4 周那种显存实验）
凡是「接近 8 GB 还跑通了」的数字都可能是假的。

2026-12-25 实测：合计占到显存 96% 时带宽掉一半，108% 时掉到 1/4，全程没有 OOM。

用法：conda run -n swift python -X utf8 plan-c/w6-attention-kv-cache/d0_vram_fallback.py
"""
import torch

dev = "cuda"
GiB = 2**30
total = torch.cuda.get_device_properties(0).total_memory
print(f"总显存 {total / GiB:.3f} GiB；当前已占用 {torch.cuda.memory_reserved() / GiB:.3f} GiB")


def bench(fn, iters=5, warm=1):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(True), torch.cuda.Event(True)
    st.record()
    for _ in range(iters):
        fn()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) / iters


print(f"{'两块张量合计':>10s} {'占显存':>7s} {'copy ms':>10s} {'GB/s':>8s}")
for gib in [2, 3, 3.5, 3.8, 4.0, 4.3]:
    try:
        a = torch.empty(int(gib * GiB), dtype=torch.uint8, device=dev)
        b = torch.empty_like(a)
        a.random_()                                   # 真写一遍，别让驱动偷懒
        ms = bench(lambda: b.copy_(a))
        print(f"{2 * gib:8.1f} GiB {2 * gib * GiB / total:7.1%} {ms:10.3f} {2 * a.numel() / (ms / 1e3) / 1e9:8.1f}")
        del a, b
        torch.cuda.empty_cache()
    except torch.cuda.OutOfMemoryError as e:
        print(f"{2 * gib:8.1f} GiB → OOM: {str(e)[:90]}")
        torch.cuda.empty_cache()
print("→ 规则：做任何显存/带宽实验，峰值占用别超过 ~90%（约 7.1 GiB）；")
print("  看到「数字突然变慢好几倍但没报错」，先怀疑溢出，而不是先怀疑算法。")
