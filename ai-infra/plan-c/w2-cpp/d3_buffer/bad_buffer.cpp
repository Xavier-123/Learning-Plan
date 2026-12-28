// 故意写错的 Buffer：只写析构和拷贝构造，不写拷贝赋值、不写移动构造/移动赋值
#include <cstddef>    // std::size_t
#include <cstdio>     // puts / fflush

class BadBuffer {
public:
    explicit BadBuffer(std::size_t size) : data_(new int[size]) {
        puts("ctor"); fflush(stdout);                 // fflush(stdout)：立刻把打印刷出来（崩溃时缓冲里的日志不会丢）
    }

    ~BadBuffer() {
        puts("dtor: about to delete[] data_"); fflush(stdout);
        delete[] data_;          // 两个对象里的 data_ 指向同一块内存 → 第一次 delete 后第二次就是 double-free
    }

    BadBuffer(const BadBuffer& other) : data_(other.data_) {   // 浅拷贝：只复制了指针地址，没复制内存！
        puts("shallow copy ctor"); fflush(stdout);
    }
    // 故意没写 operator=，也没写移动构造：
    // C++ 规则：你自己声明了拷贝构造或析构，编译器【不再自动生成】移动构造；但默认拷贝赋值仍可能存在浅拷贝隐患
    // 这里演示的就是最朴素的"拷贝构造浅拷贝指针 → 两个对象析构同一指针"

private:
    int* data_;
};

int main() {
    puts("--- enter inner scope ---"); fflush(stdout);
    {
        BadBuffer a(16);         // a 拥有一块 16 个 int 的堆内存
        BadBuffer b = a;         // b 调浅拷贝构造 → b.data_ == a.data_（同一个地址！）
    }                            // 离开作用域：b 析构释放这块内存，接着 a 析构又释放一次 → double-free！
    puts("--- leave inner scope (看到这行只代表本次没崩，bug 依然发生了) ---"); fflush(stdout);
    return 0;
}