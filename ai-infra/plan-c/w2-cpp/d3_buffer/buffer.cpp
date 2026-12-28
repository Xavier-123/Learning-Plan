#include "buffer.h"    // 先引自己的头文件

#include <cstring>     // std::memcpy：按字节复制内存

int Buffer::copy_count = 0;    // 静态成员变量必须在某一个 .cpp 文件里定义一次并初始化
int Buffer::move_count = 0;

// 普通构造
Buffer::Buffer(size_t size) : size_(size), data_(new int[size]()) {
    // 初始化列表：size_ 设为 size，data_ 指向新分配的 size 个 int（int[size]() 里的 () 会把数组清零）
    std::cout << "ctor(size=" << size << ")\n";
}

// 析构函数
Buffer::~Buffer() {
    std::cout << "dtor(size=" << size_ << ", data=" << (data_ ? "non-null" : "null") << ")\n";
    delete[] data_;   // delete[] 对 nullptr 是安全的（什么都不做）—— 所以被移动走变成空壳的对象也能正常析构
}

// ② 拷贝构造：创建一个新对象（this 是新对象的地址），自己 new 一块新内存，把对方内容复制过来
Buffer::Buffer(const Buffer& other) : size_(other.size_), data_(new int[other.size_]) {
    ++copy_count;
    std::memcpy(data_, other.data_, size_ * sizeof(int));   // 复制 size_ 个 int 的字节数（别漏乘 sizeof(int)）
    std::cout << "copy ctor(size=" << size_ << ")\n";
}

// ③ 拷贝赋值：给【已经存在】的对象赋值（此时 this->data_ 已经指向一块旧内存）
Buffer& Buffer::operator=(const Buffer& other) {
    ++copy_count;
    if (this != &other) {                    // 防止 a = a 自赋值：否则先释放再复制，数据就没了
        if (size_ != other.size_) {
            delete[] data_;                  // 大小不一样：先释放自己的旧内存
            data_ = new int[other.size_];    // 重新分配一样大的
            size_ = other.size_;
        }
        std::memcpy(data_, other.data_, size_ * sizeof(int));   // 拷内容
    }
    std::cout << "copy assign\n";
    return *this;                            // 返回自身引用，支持 a = b = c 这种链式赋值
}

// ④ 移动构造：不分配新内存，直接把对方的指针拿过来，再把对方置空（这就是"偷"的全部过程）
Buffer::Buffer(Buffer&& other) noexcept : size_(other.size_), data_(other.data_) {
    ++move_count;
    other.size_ = 0;
    other.data_ = nullptr;                   // 关键：对方置 nullptr！否则对方析构时会把这块内存再 delete 一次（双重释放）
    std::cout << "move ctor(size=" << size_ << ")\n";
}

// ⑤ 移动赋值：先把自己原有的内存释放掉（不然自己原来的内存就泄漏了），再去偷对方的指针
Buffer& Buffer::operator=(Buffer&& other) noexcept {
    ++move_count;
    if (this != &other) {
        delete[] data_;                      // 释放旧资源（RAII 类的赋值/移动赋值都要处理旧资源）
        size_ = other.size_;
        data_ = other.data_;
        other.size_ = 0;
        other.data_ = nullptr;
    }
    std::cout << "move assign\n";
    return *this;
}