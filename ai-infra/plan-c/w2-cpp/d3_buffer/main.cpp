#include "buffer.h"

#include <cstdio>      // puts
#include <iostream>    // std::cout
#include <utility>     // std::move
#include <vector>      // std::vector

int main() {
    // ---- 实验 1：拷贝构造（Buffer b = a; b 是新对象） ----
    puts("=== exp 1: copy ===");
    {
        Buffer a(1024);                // 调普通 ctor
        Buffer b = a;                  // 这是"拷贝构造"（等价于 Buffer b(a);），不是 operator=！b 是新创建的
        std::cout << "a.size=" << a.size() << " b.size=" << b.size() << "\n";
    }                                  // 离开花括号作用域：b 先析构、a 后析构（后构造的先析构）

    // ---- 实验 2：移动构造后原对象变空壳 ----
    puts("=== exp 2: move ===");
    {
        Buffer a(1024);
        Buffer c = std::move(a);       // std::move(a) 把 a 转成右值 → 选中移动构造（④）而不是拷贝构造
        std::cout << "after move: a.size=" << a.size() << " c.size=" << c.size() << "\n";   // a.size=0, c.size=1024
    }

    // ---- 实验 3a：往 vector 里 push 5 个，不 reserve → 统计拷贝/移动次数 ----
    puts("=== exp 3: vector WITHOUT reserve ===");
    Buffer::copy_count = 0;            // 开始前把静态计数器清零
    Buffer::move_count = 0;
    {
        std::vector<Buffer> v;         // 初始容量 capacity = 0，一块元素内存都没分配
        for (int i = 0; i < 5; ++i) {
            v.push_back(Buffer(16));   // Buffer(16) 是临时对象（右值）→ push_back 触发移动构造把它搬进 vector
        }                              // 中途 vector 容量不够会扩容：分配更大新内存，把旧元素逐个搬到新内存，再析构旧的
    }
    std::cout << "no-reserve: copies=" << Buffer::copy_count << " moves=" << Buffer::move_count << "\n\n";

    // ---- 实验 3b：同样 push 5 个，但先 reserve(5) + 用 emplace_back 原地构造 ----
    puts("=== exp 3b: vector WITH reserve(5) ===");
    Buffer::copy_count = 0;
    Buffer::move_count = 0;
    {
        std::vector<Buffer> v;
        v.reserve(5);                  // 一次性预留能装 5 个元素的容量（不构造任何元素）→ 后面不再扩容
        for (int i = 0; i < 5; ++i) {
            v.emplace_back(16);        // 直接把参数 16 传给 vector 内部位置的构造函数：原地造 5 个对象，连临时对象都省了
        }
    }
    std::cout << "reserve: copies=" << Buffer::copy_count << " moves=" << Buffer::move_count << "\n\n";

    // ---- 实验 4：lambda 三种捕获方式 ----
    puts("=== exp 4: lambda captures ===");
    {
        Buffer x(64);

        auto f1 = [=]() {              // [=] 按值捕获：创建 f1 这一刻，把用到的 x 拷贝一份进 f1（触发一次拷贝构造）
            std::cout << "by value: captured.size=" << x.size() << "\n";   // 这里的 x 是 f1 内部那份拷贝
        };
        auto f2 = [&]() {              // [&] 按引用捕获：不拷贝，f2 里引用的就是外面的 x
            std::cout << "by ref: x.size=" << x.size() << "\n";
        };

        f1();                          // 先调 f1、f2（此时原 x 还没被偷走）
        f2();
        std::cout << "original x.size before move capture: " << x.size() << "\n";   // 64

        auto f3 = [x = std::move(x)]() mutable {
            // [x = std::move(x)] 移动捕获（C++14 起支持的"初始化捕获"语法）：
            // 在【创建 f3 的这一行】就把原 x 的资源移动进 f3 内部那份也叫 x 的成员里
            std::cout << "move capture: captured.size=" << x.size() << "\n";
        };
        // 上面 f3 定义完的瞬间，外面的 x 就已经变成空壳了（还没调用 f3() 就已经被搬走了！）
        f3();
        std::cout << "original x.size after move capture: " << x.size() << "\n";    // 0
    }                                  // 离开作用域，f3 里的那份 Buffer 和外层 x（空壳）各自析构
    return 0;
}