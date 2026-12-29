#pragma once          // 防重复包含（这个头里有类定义，没它会触发 D1 改错③的 redefinition）

#include <cstddef>    // size_t
#include <iostream>   // std::cout：打印日志观察每个特殊成员函数何时被调用

// 一个自己管理动态数组的 Buffer：用来观察 拷贝 / 移动 / 析构 各在什么时机发生
class Buffer {
public:
    explicit Buffer(size_t size);                 // 普通构造函数：分配 size 个 int
    ~Buffer();                                    // ① 析构：释放内存
    Buffer(const Buffer& other);                  // ② 拷贝构造：创建新对象，深拷贝一份数据
    Buffer& operator=(const Buffer& other);       // ③ 拷贝赋值：给已经存在的对象赋新值（如 b = a; 在 b 已定义之后）
    Buffer(Buffer&& other) noexcept;              // ④ 移动构造：把对方的指针"偷"过来（&& 是右值引用）
    Buffer& operator=(Buffer&& other) noexcept;   // ⑤ 移动赋值：对已存在的对象做移动赋值

    // noexcept 的作用：向编译器保证移动过程不抛异常 → std::vector 扩容时才敢用移动构造而不是拷贝构造！
    // （vector 扩容若用拷贝，万一中途抛异常旧数据还在；用 noexcept 移动才安全高效）

    size_t size() const { return size_; }         // 内联小函数：直接定义在类体里，返回当前大小

    static int copy_count;    // 统计拷贝发生了几次（声明；唯一一份定义写在 buffer.cpp 里 —— 呼应 D1 的 ODR）
    static int move_count;    // 统计移动发生了几次

private:
    size_t size_ = 0;         // 成员默认初始值 0（类内初始化）
    int* data_ = nullptr;     // 初始化为 nullptr：被移动走的对象处于"空壳但可析构"的安全状态
};