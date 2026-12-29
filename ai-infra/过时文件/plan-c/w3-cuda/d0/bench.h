// 头文件保护指令：确保该头文件在同一个编译单元中只被包含一次，防止重复定义错误
#pragma once

// 引入算法库，用于后续调用 std::sort 对耗时结果排序以求中位数
#include <algorithm>
// 引入高精度时间库，用于计算预热（warmup）阶段流逝的毫秒数
#include <chrono>
// 引入 C 标准输入输出库，用于宏中的 printf 打印错误信息
#include <cstdio>
// 引入 C 标准库，用于宏中的 exit(1) 在发生 CUDA 错误时终止程序
#include <cstdlib>
// 引入动态数组容器，用于保存每次正式计时测得的耗时
#include <vector>
// 引入 CUDA 运行时 API 头文件（提供 cudaError_t、cudaEvent_t 等类型与函数）
#include <cuda_runtime.h>

// 定义 CUDA 错误检查宏；"\" 为续行符，表示多行属于同一个宏定义
// do { ... } while (0) 将多条语句打包成安全的作用域，防止外部加分号或配合 if/else 时出错
#define CUDA_CHECK(x) do { cudaError_t e_ = (x);                                       \
    /* 判断 CUDA API 返回的错误码 e_ 是否不等于 cudaSuccess（0 表示成功） */              \
    if (e_ != cudaSuccess) {                                                           \
        /* 打印错误：#x 将参数代码转为字符串，__LINE__ 替换为当前行号，cudaGetErrorString 获取错误描述 */ \
        printf("CUDA error: %s @%d: %s\n", #x, __LINE__, cudaGetErrorString(e_));      \
        /* 立即以非零状态码退出程序，表示运行失败 */                                      \
        exit(1); } } while (0)

// warmup：至少 10 次、至少 warmup_ms 毫秒（把笔记本 GPU 的频率拉起来），最多 20000 次
// 计时：iters 次 CUDA event 计时，取中位数
// 定义函数模板，Launch 可以是任意可调用对象（如 Lambda 表达式、函数指针），用来启动待测 kernel
template <typename Launch>
// 基准测试函数：接收核函数启动器 launch、正式计时次数 iters（默认 50）、最少预热时间 warmup_ms（默认 300ms）
// 返回最终测量出的单次核函数执行耗时（单位：毫秒）
float bench_ms(Launch launch, int iters = 50, float warmup_ms = 300.f) {
    // 获取当前单调时钟时间点 t0（steady_clock 不受系统改时间影响，适合算时间差），作为预热起始时刻
    auto t0 = std::chrono::steady_clock::now();
    // 开始预热循环（无固定终止条件，由循环内部 break 控制），i 记录已完成预热的次数（从 0 计起）
    for (int i = 0;; ++i) {
        // 调用传入的 launch，向 GPU 异步发射一次待测 CUDA kernel
        launch();
        // 检查刚才 launch() 发射核函数时是否出现“启动阶段错误”（如线程块配置超限），同时清除错误状态
        CUDA_CHECK(cudaGetLastError());
        // 阻塞 CPU 线程，等待 GPU 把刚发射的任务全部执行完，并检查“执行阶段错误”（如显存越界）
        CUDA_CHECK(cudaDeviceSynchronize());
        // 计算从 t0 到现在流逝的时间，转换为以毫秒（std::milli）为单位的 float 数值
        float ms = std::chrono::duration<float, std::milli>(
                       std::chrono::steady_clock::now() - t0).count();
        // 满足以下任一条件即结束预热：
        // 1. i >= 9（即至少跑了 0~9 共 10 次）且 累计耗时已达到 warmup_ms 毫秒（让 GPU 升频并初始化上下文）
        // 2. i >= 19999（即最多跑 20000 次，防止耗时极短或参数过大导致预热过久）
        if ((i >= 9 && ms >= warmup_ms) || i >= 19999) break;
    }

    // 声明两个 CUDA 事件句柄（beg 表示开始时刻，end 表示结束时刻），用于在 GPU 硬件时间线上精准计时
    cudaEvent_t beg, end;
    // 在驱动/GPU 侧创建开始事件对象
    CUDA_CHECK(cudaEventCreate(&beg));
    // 在驱动/GPU 侧创建结束事件对象
    CUDA_CHECK(cudaEventCreate(&end));
    // 创建长度为 iters 的浮点数组 ts，用来存放每一轮正式测量的执行时间（单位：毫秒）
    std::vector<float> ts(iters);

    // 开始正式计时循环，共测试 iters 次
    for (int i = 0; i < iters; ++i) {
        // 向默认 CUDA 流（Stream 0）插入开始事件：GPU 执行到此位置时会记录时间戳到 beg
        CUDA_CHECK(cudaEventRecord(beg));
        // 向默认 CUDA 流异步发射待测的核函数（紧排在 beg 事件之后执行）
        launch();
        // 向默认 CUDA 流插入结束事件：GPU 执行完上面的 launch() 后会记录时间戳到 end
        CUDA_CHECK(cudaEventRecord(end));
        // 阻塞 CPU，直到 GPU 真正执行到 end 事件为止（确保核函数已跑完且 end 时间戳已就绪）
        CUDA_CHECK(cudaEventSynchronize(end));
        // 计算 GPU 上 beg 到 end 之间经过的时间（单位：毫秒，精度约 0.5 微秒），存入 ts[i]
        CUDA_CHECK(cudaEventElapsedTime(&ts[i], beg, end));
    }

    // 再次检查计时阶段最后是否存在未捕获的 CUDA 错误（如核函数执行期间的异步错误）
    CUDA_CHECK(cudaGetLastError());
    // 销毁开始事件对象，释放相关资源
    CUDA_CHECK(cudaEventDestroy(beg));
    // 销毁结束事件对象，释放相关资源
    CUDA_CHECK(cudaEventDestroy(end));

    // 将测得的 iters 个耗时数据按从小到大排序
    std::sort(ts.begin(), ts.end());
    // 返回排序后的中位数（相比平均值，中位数能有效排除系统/驱动偶发抖动造成的极大异常值）
    return ts[iters / 2];
}