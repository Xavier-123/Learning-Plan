# AI-Infra 推理优化学习路线

结合目前的基础，建议采用「**理论学习 → 源码阅读 → 动手实验 → 性能验收**」的方式，而不是单纯看课程。

整体分为五个阶段：

1. CUDA 编程基础
2. GPU 算子优化
3. 性能分析与建模
4. 推理引擎源码
5. 分布式推理优化

其中前三个阶段是重点，建议投入约 **80%** 的学习精力。

---

> **代码文件命名与运行说明**：文中每个可运行的代码块上方均标注了「文件名」与「运行方式」。所有代码按以下仓库结构组织：
>
> - 第一阶段 → `cuda-learning/`（`01_cpp_basics/ 02_gpu_arch/ 03_cuda_basic/ 04_memory/ 05_advanced/ 06_projects/ common/`）
> - 第二阶段 → `gpu-operator-optimization/`（`01_basic/ 02_gemm/ 03_softmax/ 04_rmsnorm/ 05_attention/ 06_moe/ 07_benchmark/`）
> - 第三阶段 → `performance-analysis/`（`perf_basics/ nsys/ ncu/ profiler/ llm_perf/ qwen_project/`）
> - 第四阶段 → `engine-source-lab/`（`vllm/ scheduler/ kv_cache/ accel/ sglang/ experiments/`）
> - 第五阶段 → `distributed-lab/`（`basics/ collectives/ topo/ pd/`）
>
> 「运行」命令均以对应仓库根目录为工作目录；Windows 下 `nvcc` 产物为 `.exe`；vLLM、SGLang、NCCL、`torchrun`（nccl 后端）相关实验需要 Linux 环境（WSL2 或云 GPU）。
>
> 标注「片段」的代码块只有 kernel 或函数定义，需按 1.6 节的「通用运行模板」补全后运行；标注「并入 xxx」的片段与同节其他片段合并保存为一个文件。


## 第一阶段：CUDA 编程基础（30%）

> 最高优先级 · 建议 2～3 周

**学习目标**：理解 GPU 的执行机制，能够独立编写基础 CUDA Kernel。

### 1.1 C++ 基础：为 CUDA 编程做准备

> 必须掌握

**学习目标**：能够看懂 CUDA C++ 代码，理解指针、内存、函数、模板和编译过程。

可以先通过 Python 与 C++ 的对照建立直觉：

| Python | C++ |
| --- | --- |
| import | `#include`（引入声明或接口） |
| 函数 | 函数 |
| list | `std::vector` |
| dict | `std::map` / `std::unordered_map` |
| None | `nullptr`（指针场景） |
| Python 对象管理 | C++ 对象生命周期与 RAII |
| pip | 包管理工具，C++ 没有完全对应的统一方案 |

CUDA 是基于 C++ 扩展的，因此需要先具备一定的 C++ 阅读和编写能力。

#### 1.1.1 变量、数据类型和运算符

**学习内容**：

- `int`、`float`、`double`、`char`、`bool`
- `const`
- `auto`
- 类型转换
- 算术运算符
- 位运算符
- `sizeof`

##### **实验 **1：基本数据类型和内存布局

> **运行**：`g++ -std=c++20 -O2 01_types.cpp -o 01_types && ./01_types`

```cpp
#include <iostream>
#include <iomanip>
#include <typeinfo>
#include <cstdint>

using namespace std;

int main() {

    // 1. 基本数据类型
    int a = 100;
    float b = 3.14f;
    double c = 3.141592653589793;
    char d = 'A';
    bool e = true;

    cout << "===== Basic Types =====" << endl;

    cout << "int: " << a << endl;
    cout << "float: " << b << endl;
    cout << "double: " << c << endl;
    cout << "char: " << d << endl;
    cout << "bool: " << e << endl;

    // 2. const 常量
    const int N = 1024;

    cout << "\n===== Const =====" << endl;
    cout << "N = " << N << endl;

    // N = 2048; // 编译错误

    // 3. auto 类型推导
    auto x = 10;
    auto y = 3.14f;
    auto z = 3.14159;

    cout << "\n===== Auto =====" << endl;

    cout << "x type: " << typeid(x).name() << endl;
    cout << "y type: " << typeid(y).name() << endl;
    cout << "z type: " << typeid(z).name() << endl;

    // 4. 类型转换
    int i = 10;
    double j = 3.14;

    // 隐式转换
    double result1 = i + j;

    // 显式转换
    int result2 = static_cast<int>(j);

    cout << "\n===== Type Conversion =====" << endl;
    cout << "result1 = " << result1 << endl;
    cout << "result2 = " << result2 << endl;

    // 5. 算术运算符
    int p = 10;
    int q = 3;

    cout << "\n===== Arithmetic =====" << endl;

    cout << "p + q = " << p + q << endl;
    cout << "p - q = " << p - q << endl;
    cout << "p * q = " << p * q << endl;
    cout << "p / q = " << p / q << endl;
    cout << "p % q = " << p % q << endl;

    // 6. 位运算符
    unsigned int m = 5;  // 0101
    unsigned int n = 3;  // 0011

    cout << "\n===== Bitwise =====" << endl;

    cout << "m & n = " << (m & n) << endl;
    cout << "m | n = " << (m | n) << endl;
    cout << "m ^ n = " << (m ^ n) << endl;
    cout << "~m = " << (~m) << endl;
    cout << "m << 1 = " << (m << 1) << endl;
    cout << "m >> 1 = " << (m >> 1) << endl;

    // 7. sizeof
    cout << "\n===== Sizeof =====" << endl;

    cout << "sizeof(int): " << sizeof(int) << endl;
    cout << "sizeof(float): " << sizeof(float) << endl;
    cout << "sizeof(double): " << sizeof(double) << endl;
    cout << "sizeof(char): " << sizeof(char) << endl;
    cout << "sizeof(bool): " << sizeof(bool) << endl;

    int arr[10];

    cout << "sizeof(arr): " << sizeof(arr) << endl;
    cout << "array elements: " << sizeof(arr) / sizeof(arr[0]) << endl;

    return 0;
}
```

##### **实验  2：浮点数精度与二进制表示**

> **运行**：`g++ -std=c++20 -O2 01_float_precision.cpp -o 01_float_precision && ./01_float_precision`

```cpp
#include <iostream>
#include <iomanip>
#include <limits>
#include <cstdint>
#include <cstring>

using namespace std;

int main() {

    // 1. float 和 double 精度
    float f = 1.0f / 3.0f;
    double d = 1.0 / 3.0;

    cout << fixed << setprecision(15);

    cout << "float:  " << f << endl;
    cout << "double: " << d << endl;

    // 2. 浮点数精度范围
    cout << "\n===== Precision =====" << endl;

    cout << "float epsilon: "
         << numeric_limits<float>::epsilon() << endl;

    cout << "double epsilon: "
         << numeric_limits<double>::epsilon() << endl;

    cout << "float max: "
         << numeric_limits<float>::max() << endl;

    cout << "double max: "
         << numeric_limits<double>::max() << endl;

    // 3. 浮点数二进制表示
    float value = 1.0f;

    uint32_t bits;

    memcpy(&bits, &value, sizeof(float));

    cout << "\n===== IEEE754 =====" << endl;

    cout << "float value: " << value << endl;

    cout << "binary: ";

    for (int i = 31; i >= 0; --i) {
        cout << ((bits >> i) & 1);
    }

    cout << endl;

    return 0;
}
```

**重点理解：**

- `float` 通常采用 IEEE 754 binary32，32 位。
- `double` 通常采用 IEEE 754 binary64，64 位。
- 浮点数存在精度损失，不能简单使用 `==` 判断计算结果是否完全相等。
- `float` 通常具有约 7 位十进制有效数字，`double` 通常具有约 15～16 位。
- GPU 中 FP32、FP16、BF16 等数据类型与计算精度优化密切相关。

**验收要求：**

- 能解释 float 和 double 的区别。
- 能解释 `sizeof` 和 `auto`。
- 能独立使用位运算实现简单的二进制操作。
- 能解释为什么浮点数计算存在误差。

#### 1.1.2 函数

**学习内容**：

- 函数定义
- 函数声明
- 参数传递
- 返回值
- 值传递
- 引用传递
- 函数重载
- 默认参数

##### **实验  **1：函数定义、声明与返回值

> **运行**：`g++ -std=c++20 -O2 02_functions.cpp -o 02_functions && ./02_functions`

```cpp
#include <iostream>

using namespace std;

// 1. 函数声明
int add(int a, int b);

double multiply(double a, double b);

void print_message();

int main() {

    // 2. 调用函数
    int result = add(10, 20);

    cout << "add = " << result << endl;

    double value = multiply(2.5, 3.0);

    cout << "multiply = " << value << endl;

    print_message();

    return 0;
}

// 3. 函数定义
int add(int a, int b) {
    return a + b;
}

double multiply(double a, double b) {
    return a * b;
}

void print_message() {
    cout << "Hello C++" << endl;
}
```

##### **实验  2：值传递与引用传递**

> **运行**：`g++ -std=c++20 -O2 02_parameter.cpp -o 02_parameter && ./02_parameter`

```cpp
#include <iostream>

using namespace std;

// 值传递
void modify_value(int x) {
    x = 100;
}

// 引用传递
void modify_reference(int& x) {
    x = 200;
}

// 指针传递
void modify_pointer(int* x) {
    if (x != nullptr) {
        *x = 300;
    }
}

// const 引用传递
void print_value(const int& x) {
    cout << "value = " << x << endl;
}

int main() {

    int a = 10;

    modify_value(a);
    cout << "value: " << a << endl;

    modify_reference(a);
    cout << "reference: " << a << endl;

    modify_pointer(&a);
    cout << "pointer: " << a << endl;

    print_value(a);

    return 0;
}
```

##### **实验  **3：函数重载与默认参数

> **运行**：`g++ -std=c++20 -O2 02_overload.cpp -o 02_overload && ./02_overload`

```cpp
#include <iostream>

using namespace std;

// 1. 函数重载
int add(int a, int b) {
    return a + b;
}

double add(double a, double b) {
    return a + b;
}

int add(int a, int b, int c) {
    return a + b + c;
}

// 2. 默认参数
void print_info(
    const string& name,
    int age = 18,
    const string& city = "Chongqing"
) {
    cout << name << " "
         << age << " "
         << city << endl;
}

int main() {

    cout << add(10, 20) << endl;
    cout << add(1.5, 2.5) << endl;
    cout << add(1, 2, 3) << endl;

    print_info("Tom");

    print_info("Jack", 25);

    print_info("Alice", 30, "Beijing");

    return 0;
}
```

**重点理解**：值传递与引用传递的区别。

CUDA 中经常会传递指针、引用和结构体参数，必须理解参数的传递方式。

#### 1.1.3 指针和引用

> 重点学习

这是 C++ 中最重要的基础之一，也是 CUDA 编程的基础。

**学习内容**：

- 指针变量
- 取地址运算符 `&`
- 解引用运算符 `*`
- 空指针 `nullptr`
- 指针与数组
- 指针与函数
- 引用
- 指针的指针
- `const` 与指针

##### **实验 1：指针基础与内存地址**

> **运行**：`g++ -std=c++17 -O2 03_pointers.cpp -o 03_pointers && ./03_pointers`

```cpp
#include <iostream>

using namespace std;

int main() {

    int a = 100;

    // 1. 指针声明
    int* p = &a;

    // 2. 获取地址
    cout << "a address: " << &a << endl;
    cout << "p value: " << p << endl;

    // 3. 解引用
    cout << "p points to: " << *p << endl;

    // 4. 修改指针指向的对象
    *p = 200;

    cout << "a = " << a << endl;

    // 5. 空指针
    int* ptr = nullptr;

    if (ptr == nullptr) {
        cout << "ptr is null" << endl;
    }

    return 0;
}
```

##### **实验 2：指针与数组**

> **运行**：`g++ -std=c++17 -O2 03_pointer_array.cpp -o 03_pointer_array && ./03_pointer_array`

```cpp
#include <iostream>

using namespace std;

int main() {

    int arr[5] = {10, 20, 30, 40, 50};

    // 数组首元素地址
    int* p = arr;

    cout << "array address: " << arr << endl;
    cout << "pointer address: " << p << endl;

    // 1. 使用数组下标访问
    for (int i = 0; i < 5; i++) {
        cout << arr[i] << " ";
    }

    cout << endl;

    // 2. 使用指针访问
    for (int i = 0; i < 5; i++) {
        cout << *(p + i) << " ";
    }

    cout << endl;

    // 3. 指针运算
    cout << "p: " << p << endl;
    cout << "p + 1: " << p + 1 << endl;

    cout << "address difference: "
         << (p + 1) - p << endl;

    return 0;
}
```

##### **实验 3：指针与函数**

> **运行**：`g++ -std=c++17 -O2 03_pointer_function.cpp -o 03_pointer_function && ./03_pointer_function`

```cpp
#include <iostream>

using namespace std;

// 1. 指针作为函数参数
void modify(int* p) {

    if (p != nullptr) {
        *p = 100;
    }
}

// 2. 返回指针
int* get_element(int* arr, int index) {

    return &arr[index];
}

// 3. 函数指针
int add(int a, int b) {
    return a + b;
}

int multiply(int a, int b) {
    return a * b;
}

int main() {

    int x = 10;

    modify(&x);

    cout << "x = " << x << endl;

    int arr[3] = {10, 20, 30};

    int* p = get_element(arr, 1);

    cout << "*p = " << *p << endl;

    // 函数指针
    int (*func)(int, int) = add;

    cout << func(10, 20) << endl;

    func = multiply;

    cout << func(10, 20) << endl;

    return 0;
}
```

##### **实验 4：引用与指针的区别**

> **运行**：`g++ -std=c++17 -O2 03_reference.cpp -o 03_reference && ./03_reference`

```cpp
#include <iostream>

using namespace std;

int main() {

    int a = 10;
    int b = 20;

    // 1. 引用必须初始化
    int& ref = a;

    ref = 100;

    cout << "a = " << a << endl;

    // 2. 引用不能重新绑定
    ref = b;

    cout << "a = " << a << endl;
    cout << "b = " << b << endl;

    // 这里 ref 仍然引用 a，只是将 b 的值赋给 a。

    // 3. 指针可以改变指向
    int* p = &a;

    p = &b;

    cout << "*p = " << *p << endl;

    return 0;
}
```

##### **实验 5：二级指针**

> **运行**：`g++ -std=c++17 -O2 03_double_pointer.cpp -o 03_double_pointer && ./03_double_pointer`

```cpp
#include <iostream>

using namespace std;

int main() {

    int a = 100;

    // 一级指针
    int* p = &a;

    // 二级指针
    int** pp = &p;

    cout << "a = " << a << endl;

    cout << "*p = " << *p << endl;

    cout << "**pp = " << **pp << endl;

    // 通过二级指针修改数据
    **pp = 200;

    cout << "a = " << a << endl;

    return 0;
}
```

##### **实验 6：const 与指针**

> **运行**：`g++ -std=c++17 -O2 03_const_pointer.cpp -o 03_const_pointer && ./03_const_pointer`

```cpp
#include <iostream>

using namespace std;

int main() {

    int a = 10;
    int b = 20;

    // 1. 指向常量的指针
    const int* p1 = &a;

    // *p1 = 100; // 错误
    p1 = &b;      // 正确

    // 2. 常量指针
    int* const p2 = &a;

    *p2 = 100;    // 正确
    // p2 = &b;   // 错误

    // 3. 指向常量的常量指针
    const int* const p3 = &a;

    // *p3 = 200; // 错误
    // p3 = &b;   // 错误

    // 4. 普通指针
    int* p4 = &a;

    *p4 = 300;
    p4 = &b;

    cout << "a = " << a << endl;
    cout << "b = " << b << endl;

    return 0;
}
```



**必须理解**：

- 指针保存的是地址。
- `*p` 表示访问指针指向的对象。
- `&a` 表示获取变量地址。
- 引用是已有对象的别名。

**为什么重要？**

CUDA Kernel 经常接收设备内存指针：

```cpp
__global__ void add(
    float* A,
    float* B,
    float* C
) {
    // 通过指针访问 GPU 数据
}
```

如果不理解指针，就很难理解 CUDA 数据传输和 Kernel 参数。

#### 1.1.4 数组和 std::vector

**学习内容**：

- 一维数组
- 二维数组
- 数组指针
- 数组与指针的关系
- `std::vector`
- 数组内存连续性
- 下标访问与指针访问

##### **实验 1：一维数组**

> **运行**：`g++ -std=c++20 -O2 04_array_1d.cpp -o 04_array_1d && ./04_array_1d`

```cpp
#include <iostream>

using namespace std;

int main() {

    // 1. 数组定义
    int arr1[5];

    // 2. 数组初始化
    int arr2[5] = {10, 20, 30, 40, 50};

    // 自动推导数组大小
    int arr3[] = {1, 2, 3, 4, 5};

    // 3. 数组遍历
    cout << "===== Array Index =====" << endl;

    for (int i = 0; i < 5; i++) {
        cout << arr2[i] << " ";
    }

    cout << endl;

    // 4. 范围 for 遍历
    for (int value : arr3) {
        cout << value << " ";
    }

    cout << endl;

    // 5. 数组大小
    int size = sizeof(arr2) / sizeof(arr2[0]);

    cout << "array size: " << size << endl;

    // 6. 数组内存地址
    cout << "array address: " << arr2 << endl;
    cout << "first element: " << &arr2[0] << endl;
    cout << "second element: " << &arr2[1] << endl;

    return 0;
}
```

##### **实验 2：二维数组**

> **运行**：`g++ -std=c++20 -O2 04_array_2d.cpp -o 04_array_2d && ./04_array_2d`

```cpp
#include <iostream>

using namespace std;

int main() {

    // 1. 二维数组定义
    int matrix[3][4] = {
        {1, 2, 3, 4},
        {5, 6, 7, 8},
        {9, 10, 11, 12}
    };

    // 2. 二维数组遍历
    for (int i = 0; i < 3; i++) {

        for (int j = 0; j < 4; j++) {

            cout << matrix[i][j] << "\t";
        }

        cout << endl;
    }

    // 3. 二维数组内存连续性
    cout << "\n===== Memory Layout =====" << endl;

    cout << "matrix: " << matrix << endl;

    cout << "&matrix[0][0]: "
         << &matrix[0][0] << endl;

    cout << "&matrix[0][1]: "
         << &matrix[0][1] << endl;

    cout << "&matrix[1][0]: "
         << &matrix[1][0] << endl;

    // 4. 二维数组总大小
    cout << "sizeof(matrix): "
         << sizeof(matrix) << endl;

    return 0;
}
```

##### **实验 3：数组指针**

> **运行**：`g++ -std=c++20 -O2 04_array_pointer.cpp -o 04_array_pointer && ./04_array_pointer`

```cpp
#include <iostream>

using namespace std;

int main() {

    int arr[5] = {10, 20, 30, 40, 50};

    // 1. 普通指针
    int* p = arr;

    // 2. 指向整个数组的指针
    int (*array_ptr)[5] = &arr;

    // 3. 普通指针访问
    cout << "===== Normal Pointer =====" << endl;

    for (int i = 0; i < 5; i++) {
        cout << p[i] << " ";
    }

    cout << endl;

    // 4. 数组指针访问
    cout << "===== Array Pointer =====" << endl;

    for (int i = 0; i < 5; i++) {
        cout << (*array_ptr)[i] << " ";
    }

    cout << endl;

    // 5. 指针类型大小
    cout << "sizeof(p): " << sizeof(p) << endl;
    cout << "sizeof(array_ptr): "
         << sizeof(array_ptr) << endl;

    return 0;
}
```

##### **实验 4：std::vector**

> **运行**：`g++ -std=c++20 -O2 04_vector.cpp -o 04_vector && ./04_vector`

```cpp
#include <iostream>
#include <vector>

using namespace std;

int main() {

    // 1. 创建 vector
    vector<float> data = {1, 2, 3, 4, 5};

    // 2. 获取大小和容量
    cout << "size: " << data.size() << endl;
    cout << "capacity: " << data.capacity() << endl;

    // 3. 添加元素
    data.push_back(6);
    data.emplace_back(7);

    // 4. 删除最后一个元素
    data.pop_back();

    // 5. 下标访问
    cout << "data[0]: " << data[0] << endl;

    // 6. 安全下标访问
    cout << "data.at(1): " << data.at(1) << endl;

    // 7. 首尾元素
    cout << "front: " << data.front() << endl;
    cout << "back: " << data.back() << endl;

    // 8. 遍历 vector
    cout << "\n===== Range For =====" << endl;

    for (float value : data) {
        cout << value << " ";
    }

    cout << endl;

    // 9. 迭代器遍历
    cout << "\n===== Iterator =====" << endl;

    for (auto it = data.begin(); it != data.end(); ++it) {
        cout << *it << " ";
    }

    cout << endl;

    // 10. reserve 预分配容量
    data.reserve(100);

    cout << "capacity after reserve: "
         << data.capacity() << endl;

    // 11. resize 修改元素数量
    data.resize(10, 0.0f);

    cout << "size after resize: "
         << data.size() << endl;

    return 0;
}
```

##### **实验 5：vector 连续内存与指针访问**

> **运行**：`g++ -std=c++20 -O2 04_vector_memory.cpp -o 04_vector_memory && ./04_vector_memory`

```cpp
#include <iostream>
#include <vector>

using namespace std;

int main() {

    vector<float> data = {1, 2, 3, 4, 5};

    // 1. 获取底层连续内存地址
    float* ptr = data.data();

    // 2. 验证连续内存
    for (int i = 0; i < data.size(); i++) {

        cout << "index: " << i
             << " value: " << data[i]
             << " address: " << &data[i]
             << endl;
    }

    // 3. 使用指针访问
    cout << "\n===== Pointer Access =====" << endl;

    for (int i = 0; i < data.size(); i++) {
        cout << ptr[i] << " ";
    }

    cout << endl;

    // 4. 修改底层数据
    ptr[0] = 100;

    cout << "data[0]: " << data[0] << endl;

    // 5. 预留空间
    data.reserve(100);

    // 重新获取指针
    ptr = data.data();

    cout << "new data address: " << ptr << endl;

    return 0;
}
```

**特别注意**：`std::vector` 的元素在正常存储状态下是连续的，`data()` 可以获得首元素地址。

这与 CUDA 中的连续 Tensor 数据访问有直接关系。

#### 1.1.5 动态内存管理

**学习内容**：

- `new` / `delete` / `new[]` / `delete[]`
- `malloc` / `free`
- 栈内存
- 堆内存
- 内存泄漏
- RAII
- 智能指针

##### **实验 1：new、delete、new[]、delete[]**

> **运行**：`g++ -std=c++20 -O2 05_new_delete.cpp -o 05_new_delete && ./05_new_delete`

```cpp
#include <iostream>

using namespace std;

int main() {

    // 1. 动态分配单个整数
    int* p = new int(100);

    cout << "*p = " << *p << endl;

    delete p;

    p = nullptr;

    // 2. 动态分配数组
    int* arr = new int[5];

    for (int i = 0; i < 5; i++) {
        arr[i] = i * 10;
    }

    // 3. 遍历数组
    for (int i = 0; i < 5; i++) {
        cout << arr[i] << " ";
    }

    cout << endl;

    // 4. 释放数组
    delete[] arr;

    arr = nullptr;

    return 0;
}
```

##### **实验 2：malloc 和 free**

> **运行**：`g++ -std=c++20 -O2 05_malloc_free.cpp -o 05_malloc_free && ./05_malloc_free`

```cpp
#include <iostream>
#include <cstdlib>

using namespace std;

int main() {

    // 1. 分配单个整数
    int* p = static_cast<int*>(malloc(sizeof(int)));

    if (p == nullptr) {
        return 1;
    }

    *p = 100;

    cout << "*p = " << *p << endl;

    free(p);

    p = nullptr;

    // 2. 分配数组
    int N = 5;

    float* arr = static_cast<float*>(
        malloc(N * sizeof(float))
    );

    if (arr == nullptr) {
        return 1;
    }

    // 3. 初始化
    for (int i = 0; i < N; i++) {
        arr[i] = static_cast<float>(i);
    }

    // 4. 使用
    for (int i = 0; i < N; i++) {
        cout << arr[i] << " ";
    }

    cout << endl;

    // 5. 释放
    free(arr);

    return 0;
}
```

##### **实验 3：栈内存和堆内存**

> **运行**：`g++ -std=c++20 -O2 05_stack_heap.cpp -o 05_stack_heap && ./05_stack_heap

```cpp
#include <iostream>

using namespace std;

// 全局变量
int global_value = 100;

void test() {

    // 局部变量，自动存储期
    int stack_value = 200;

    // 动态分配
    int* heap_value = new int(300);

    cout << "global: " << global_value << endl;

    cout << "stack: " << stack_value << endl;

    cout << "heap: " << *heap_value << endl;

    delete heap_value;
}

int main() {

    test();

    return 0;
}
```

##### **实验 4：内存泄漏与资源释放**

> **运行**：`g++ -std=c++20 -O2 05_memory_leak.cpp -o 05_memory_leak && ./05_memory_leak

```cpp
#include <iostream>

using namespace std;

// 错误示例：内存泄漏
void memory_leak() {

    int* p = new int[1000];

    p[0] = 100;

    // 函数返回，丢失指针
    // 分配的内存无法正常释放
}

// 正确示例
void memory_release() {

    int* p = new int[1000];

    p[0] = 100;

    delete[] p;

    p = nullptr;
}

int main() {

    memory_leak();

    memory_release();

    return 0;
}
```

##### **实验 5：RAII**

> **运行**：`g++ -std=c++20 -O2 05_raii.cpp -o 05_raii && ./05_raii`

```cpp
#include <iostream>

using namespace std;

class Buffer {

private:
    int* data;
    int size;

public:

    // 构造函数：获取资源
    Buffer(int n) : size(n) {

        data = new int[size];

        cout << "Buffer allocated" << endl;
    }

    // 析构函数：释放资源
    ~Buffer() {

        delete[] data;

        cout << "Buffer released" << endl;
    }

    // 访问数据
    int* get_data() {
        return data;
    }

    int get_size() const {
        return size;
    }
};

int main() {

    {
        Buffer buffer(100);

        buffer.get_data()[0] = 100;

        cout << buffer.get_data()[0] << endl;

    } // 离开作用域，自动调用析构函数

    return 0;
}
```

##### **实验 6：智能指针**

> **运行**：`g++ -std=c++20 -O2 05_smart_pointer.cpp -o 05_smart_pointer && ./05_smart_pointer`

```cpp
#include <iostream>
#include <memory>

using namespace std;

class Tensor {
public:

    Tensor() {
        cout << "Tensor created" << endl;
    }

    ~Tensor() {
        cout << "Tensor destroyed" << endl;
    }

    void info() {
        cout << "Tensor info" << endl;
    }
};

int main() {

    // 1. unique_ptr：独占所有权
    unique_ptr<Tensor> p1 =
        make_unique<Tensor>();

    p1->info();

    // 所有权转移
    unique_ptr<Tensor> p2 = move(p1);

    cout << "p1 is null: " << (p1 == nullptr) << endl;

    // 2. shared_ptr：共享所有权
    shared_ptr<Tensor> s1 =
        make_shared<Tensor>();

    {
        shared_ptr<Tensor> s2 = s1;

        cout << "use_count: "
             << s1.use_count() << endl;

    }

    cout << "use_count: "
         << s1.use_count() << endl;

    // 3. weak_ptr：弱引用
    weak_ptr<Tensor> w1 = s1;

    if (auto locked = w1.lock()) {
        locked->info();
    }

    cout << "shared count: "
         << s1.use_count() << endl;

    return 0;
}
```

##### **实验 7：理解 CPU 内存与 CUDA GPU 内存**

> **运行**：`nvcc -std=c++17 05_memory_compare.cu -o memory_compare`

```cpp
#include <iostream>
#include <cuda_runtime.h>

using namespace std;

int main() {

    int N = 10;

    size_t bytes = N * sizeof(float);

    // 1. CPU 内存
    float* h_data = new float[N];

    for (int i = 0; i < N; i++) {
        h_data[i] = static_cast<float>(i);
    }

    // 2. GPU 设备内存
    float* d_data = nullptr;

    cudaError_t err = cudaMalloc(
        reinterpret_cast<void**>(&d_data),
        bytes
    );

    if (err != cudaSuccess) {
        cerr << cudaGetErrorString(err) << endl;

        delete[] h_data;

        return 1;
    }

    // 3. CPU -> GPU 数据传输
    err = cudaMemcpy(
        d_data,
        h_data,
        bytes,
        cudaMemcpyHostToDevice
    );

    if (err != cudaSuccess) {
        cerr << cudaGetErrorString(err) << endl;

        cudaFree(d_data);
        delete[] h_data;

        return 1;
    }

    // 4. GPU -> CPU 数据传输
    float* h_result = new float[N];

    err = cudaMemcpy(
        h_result,
        d_data,
        bytes,
        cudaMemcpyDeviceToHost
    );

    if (err != cudaSuccess) {
        cerr << cudaGetErrorString(err) << endl;

        delete[] h_result;
        cudaFree(d_data);
        delete[] h_data;

        return 1;
    }

    // 5. 输出结果
    for (int i = 0; i < N; i++) {
        cout << h_result[i] << " ";
    }

    cout << endl;

    // 6. 释放资源
    delete[] h_result;

    cudaFree(d_data);

    delete[] h_data;

    return 0;
}
```



**这里需要特别区分**：

- `new` / `delete`：C++ 对象分配与释放。
- `malloc` / `free`：C 风格原始内存分配与释放。
- `cudaMalloc` / `cudaFree`：GPU 设备内存分配与释放。

这三者不是一回事。

#### 1.1.6 结构体和类

**学习内容**：

- `struct` / `class`
- `public` / `private`
- 构造函数
- 析构函数
- 成员变量
- 成员函数
- 对象生命周期

##### **实验 1：struct 和 class**

> **运行**：`g++ -std=c++20 -O2 06_struct_class.cpp -o 06_struct_class && ./06_struct_class`

```cpp
#include <iostream>

using namespace std;

// 1. struct
struct TensorInfo {

    int rows;
    int cols;

    void print() {

        cout << rows << " x "
             << cols << endl;
    }
};

// 2. class
class Matrix {

private:

    int rows;
    int cols;

public:

    void set_shape(int r, int c) {

        rows = r;
        cols = c;
    }

    void info() {

        cout << rows << " x "
             << cols << endl;
    }
};

int main() {

    // struct 默认 public
    TensorInfo tensor;

    tensor.rows = 128;
    tensor.cols = 256;

    tensor.print();

    // class 默认 private
    Matrix matrix;

    matrix.set_shape(128, 256);

    matrix.info();

    return 0;
}
```

##### **实验 2：构造函数和析构函数**

> **运行**：`g++ -std=c++20 -O2 06_constructor.cpp -o 06_constructor && ./06_constructor`

```cpp
#include <iostream>

using namespace std;

class Tensor {

public:

    int rows;
    int cols;

    // 默认构造函数
    Tensor() {

        rows = 0;
        cols = 0;

        cout << "Default constructor" << endl;
    }

    // 带参数构造函数
    Tensor(int r, int c) {

        rows = r;
        cols = c;

        cout << "Parameterized constructor" << endl;
    }

    // 初始化列表
    Tensor(int r, int c, float value)
        : rows(r), cols(c) {

        cout << "Initializer list constructor" << endl;
    }

    // 析构函数
    ~Tensor() {

        cout << "Destructor: "
             << rows << " x " << cols << endl;
    }

    void info() {

        cout << rows << " x " << cols << endl;
    }
};

int main() {

    {
        Tensor t1;

        Tensor t2(128, 256);

        Tensor t3(512, 512, 0.0f);

        t1.info();
        t2.info();
        t3.info();

    } // 三个对象在离开作用域时析构

    return 0;
}
```

##### **实验 3：成员变量和成员函数**

> **运行**：`g++ -std=c++20 -O2 06_member.cpp -o 06_member && ./06_member`

```cpp
#include <iostream>
#include <vector>

using namespace std;

class Matrix {

private:

    int rows;
    int cols;

    vector<float> data;

public:

    Matrix(int r, int c)
        : rows(r), cols(c), data(r * c, 0.0f) {}

    // 设置元素
    void set(int row, int col, float value) {

        data[row * cols + col] = value;
    }

    // 获取元素
    float get(int row, int col) const {

        return data[row * cols + col];
    }

    // 打印矩阵
    void print() const {

        for (int i = 0; i < rows; i++) {

            for (int j = 0; j < cols; j++) {

                cout << get(i, j) << "\t";
            }

            cout << endl;
        }
    }
};

int main() {

    Matrix matrix(2, 3);

    matrix.set(0, 0, 1.0f);
    matrix.set(0, 1, 2.0f);
    matrix.set(0, 2, 3.0f);

    matrix.set(1, 0, 4.0f);
    matrix.set(1, 1, 5.0f);
    matrix.set(1, 2, 6.0f);

    matrix.print();

    return 0;
}
```

##### **实验 4：对象生命周期**

> **运行**：`g++ -std=c++20 -O2 06_lifecycle.cpp -o 06_lifecycle && ./06_lifecycle`

```cpp
#include <iostream>

using namespace std;

class Resource {

private:
    int id;

public:

    Resource(int value) : id(value) {

        cout << "Create Resource "
             << id << endl;
    }

    ~Resource() {

        cout << "Destroy Resource "
             << id << endl;
    }
};

void test_function() {

    Resource r2(2);

    cout << "Inside function" << endl;
}

int main() {

    cout << "Main start" << endl;

    Resource r1(1);

    {
        Resource r3(3);

        cout << "Inside block" << endl;
    }

    cout << "After block" << endl;

    test_function();

    cout << "Main end" << endl;

    return 0;
}
```

##### **实验 5：模拟 PyTorch Tensor 的基本结构**

> **运行**：`g++ -std=c++20 -O2 06_tensor.cpp -o 06_tensor  && ./06_tensor`

```cpp
#include <iostream>
#include <vector>
#include <numeric>

using namespace std;

class Tensor {

private:

    // Shape
    vector<int> shape;

    // Stride
    vector<int> stride;

    // Data Pointer
    float* data;

    // Data Type
    string dtype;

    int numel;

public:

    Tensor(vector<int> s)
        : shape(s), dtype("float32"), data(nullptr) {

        // 计算元素总数
        numel = 1;

        for (int dim : shape) {
            numel *= dim;
        }

        // 计算连续内存的 stride
        stride.resize(shape.size());

        int current_stride = 1;

        for (int i = shape.size() - 1; i >= 0; i--) {

            stride[i] = current_stride;

            current_stride *= shape[i];
        }

        // 分配数据
        data = new float[numel]();

    }

    ~Tensor() {

        delete[] data;
    }

    float* data_ptr() {

        return data;
    }

    void info() const {

        cout << "dtype: " << dtype << endl;

        cout << "shape: ";

        for (int dim : shape) {
            cout << dim << " ";
        }

        cout << endl;

        cout << "stride: ";

        for (int s : stride) {
            cout << s << " ";
        }

        cout << endl;

        cout << "numel: " << numel << endl;
    }
};

int main() {

    Tensor tensor({2, 3, 4});

    tensor.info();

    return 0;
}
```

**需要理解 Tensor 为什么通常需要保存**：

- Shape
- Data Pointer
- Data Type
- Stride

这也是理解 PyTorch Tensor 和底层 GPU 数据结构的基础。

#### 1.1.7 模板编程

**学习内容**：

- 函数模板
- 类模板
- 模板参数
- 类型推导
- 模板实例化

##### **实验 **1：函数模板**

> **运行**：`g++ -std=c++20 -O2 07_function_template.cpp -o 07_function_template && ./07_function_template`

```cpp
#include <iostream>

using namespace std;

// 1. 函数模板
template <typename T>
T add(T a, T b) {

    return a + b;
}

// 2. 多类型参数模板
template <typename T1, typename T2>
auto multiply(T1 a, T2 b) {

    return a * b;
}

int main() {

    // 3. 显式指定类型
    cout << add<int>(10, 20) << endl;

    cout << add<float>(1.5f, 2.5f) << endl;

    // 4. 自动推导类型
    cout << add(10, 20) << endl;

    cout << add(1.5f, 2.5f) << endl;

    // 5. 多类型参数
    cout << multiply(10, 2.5) << endl;

    return 0;
}
```

##### **实验 2：类模板**

> **运行**：`g++ -std=c++20 -O2 07_class_template.cpp -o 07_class_template && ./07_class_template`

```cpp
#include <iostream>

using namespace std;

template <typename T>
class Tensor {

private:

    T value;

public:

    Tensor(T v) : value(v) {}

    void set(T v) {

        value = v;
    }

    T get() const {

        return value;
    }

    void info() const {

        cout << "value: " << value << endl;
    }
};

int main() {

    Tensor<int> t1(100);

    Tensor<float> t2(3.14f);

    Tensor<double> t3(3.1415926);

    t1.info();

    t2.info();

    t3.info();

    return 0;
}
```

##### **实验 **3：模板参数

> **运行**：`g++ -std=c++20 -O2 07_template_parameters.cpp -o 07_template_parameters && ./07_template_parameters`

```cpp
#include <iostream>

using namespace std;

// 1. 类型模板参数
template <typename T>
void print(T value) {

    cout << value << endl;
}

// 2. 非类型模板参数
template <typename T, int N>
class Array {

private:

    T data[N];

public:

    void set(int index, T value) {

        if (index >= 0 && index < N) {
            data[index] = value;
        }
    }

    T get(int index) const {

        return data[index];
    }

    int size() const {

        return N;
    }
};

// 3. 多个类型参数
template <typename T1, typename T2>
class Pair {

public:

    T1 first;
    T2 second;

    Pair(T1 a, T2 b)
        : first(a), second(b) {}
};

int main() {

    print(100);

    print(3.14f);

    Array<float, 4> arr;

    arr.set(0, 1.0f);
    arr.set(1, 2.0f);

    cout << arr.get(0) << endl;

    cout << "size: " << arr.size() << endl;

    Pair<int, float> p(10, 3.14f);

    cout << p.first << endl;

    cout << p.second << endl;

    return 0;
}
```

##### **实验 4：模板实例化**

> **运行**：`g++ -std=c++20 -O2 07_template_instantiation.cpp -o 07_template_instantiation && ./07_template_instantiation`

```cpp
#include <iostream>

using namespace std;

template <typename T>
T square(T x) {

    return x * x;
}

// 显式实例化
template int square<int>(int);

template float square<float>(float);

int main() {

    // 使用已经显式实例化的模板
    cout << square<int>(10) << endl;

    cout << square<float>(2.5f) << endl;

    // 隐式实例化
    cout << square<double>(3.0) << endl;

    return 0;
}
```

##### **实验 **5：模拟 CUDA Kernel 的模板思想

> **运行**：`g++ -std=c++20 -O2 07_template_kernel.cpp -o 07_template_kernel && ./07_template_kernel`

```cpp
#include <iostream>
#include <vector>

using namespace std;

// 模拟不同数据类型的通用向量加法
template <typename T>
void vector_add(
    const T* A,
    const T* B,
    T* C,
    int N
) {

    for (int i = 0; i < N; i++) {

        C[i] = A[i] + B[i];
    }
}

// 使用编译期常量控制处理块大小
template <typename T, int BLOCK_SIZE>
void vector_add_block(
    const T* A,
    const T* B,
    T* C,
    int N
) {

    for (int block = 0; block < N; block += BLOCK_SIZE) {

        for (int thread = 0; thread < BLOCK_SIZE; thread++) {

            int idx = block + thread;

            if (idx < N) {
                C[idx] = A[idx] + B[idx];
            }
        }
    }
}

int main() {

    const int N = 10;

    vector<float> A(N, 1.0f);
    vector<float> B(N, 2.0f);
    vector<float> C(N, 0.0f);

    // 1. 普通模板
    vector_add<float>(
        A.data(),
        B.data(),
        C.data(),
        N
    );

    // 2. 指定编译期 BLOCK_SIZE
    vector_add_block<float, 4>(
        A.data(),
        B.data(),
        C.data(),
        N
    );

    for (float value : C) {
        cout << value << " ";
    }

    cout << endl;

    return 0;
}
```

**为什么需要学习模板？**

CUDA 和高性能算子库大量使用模板，例如：

- 不同数据类型的 Kernel。
- 不同 Tile Size 的计算。
- 不同矩阵布局的实现。

CUTLASS 就大量使用 C++ 模板技术。

#### 1.1.8 头文件、编译和链接

**学习内容**：

- `#include`
- 头文件 `.h`
- 源文件 `.cpp`
- 声明与定义
- 编译
- 链接
- 静态库
- 动态库
- CMake
- NVCC

##### **实验 1：头文件和源文件拆分**

**项目结构：**

```
08_build/
├── main.cpp
├── math.h
└── math.cpp
```

**文件：math.h**

```c++
#ifndef MATH_H
#define MATH_H

// 函数声明
int add(int a, int b);

int subtract(int a, int b);

float multiply(float a, float b);

#endif
```

**文件：math.cpp**

```cpp
#include "math.h"

// 函数定义
int add(int a, int b) {

    return a + b;
}

int subtract(int a, int b) {

    return a - b;
}

float multiply(float a, float b) {

    return a * b;
}
```

**文件：main.cpp**

```cpp
#include <iostream>

#include "math.h"

using namespace std;

int main() {

    cout << add(10, 20) << endl;

    cout << subtract(20, 10) << endl;

    cout << multiply(2.5f, 3.0f) << endl;

    return 0;
}
```

**编译：**

```bash
g++ -std=c++17 -c main.cpp -o main.o

g++ -std=c++17 -c math.cpp -o math.o

g++ main.o math.o -o app

./app
```

##### **实验 2：理解预处理、编译、汇编和链接**

**1. 预处理**

```
g++ -std=c++17 -E main.cpp -o main.i
```

观察：

```
head -n 30 main.i
```

理解 `#include`、宏展开等预处理行为。

**2. 编译**

```
g++ -std=c++17 -S main.cpp -o main.s
```

生成汇编代码。

**3. 汇编**

```
g++ -std=c++17 -c main.cpp -o main.o
```

生成目标文件。

**4. 链接**

```
g++ main.o math.o -o app
```

生成可执行文件。

**理解完整编译过程**：

```text
main.cpp
   |
   v
预处理
   |
   v
编译
   |
   v
汇编
   |
   v
目标文件 .o
   |
   v
链接
   |
   v
可执行文件
```



##### **实验 3：静态库**

**目标：** 学会将 C++ 功能封装成静态库。

**项目结构：**

```
08_build/
├── static_lib/
│   ├── math.h
│   └── math.cpp
└── main.cpp
```

**首先编译目标文件：**

```
g++ -c static_lib/math.cpp -o math.o
```

**创建静态库：**

```
ar rcs libmath.a math.o
```

**编译主程序并链接：**

```
g++ main.cpp -I static_lib \
    -L . -lmath -o app
```

**运行：**

```
./app
```

**重点理解：**

- 静态库在链接时将需要的目标代码纳入最终程序。
- Linux 下常见静态库后缀是 `.a`。
- `-L` 指定库搜索路径。
- `-lmath` 表示链接 `libmath` 库。
- `-I` 指定头文件搜索路径。

##### **实验 4：动态库**

**目标：** 理解动态库的生成和运行时加载。

**Linux 下操作：**

```
g++ -fPIC -shared math.cpp -o libmath.so
```

**编译主程序：**

```
g++ main.cpp -L . -lmath -o app
```

**运行：**

```
LD_LIBRARY_PATH=. ./app
```

**查看动态库依赖：**

```
ldd app
```

**重点理解：**

- `-fPIC`：生成位置无关代码。
- `-shared`：生成共享库。
- `.so`：Linux 常见动态库格式。
- 动态库通常在程序运行时由动态链接器加载。

Windows 下对应的常见格式为 `.dll`，静态库常见格式为 `.lib`。

##### **实验 5：CMake 项目构建**

**项目结构：**

```
08_build/
├── CMakeLists.txt
├── main.cpp
├── math.h
└── math.cpp
```

**文件：CMakeLists.txt**

```
cmake_minimum_required(VERSION 3.18)

project(CppBuildDemo LANGUAGES CXX)

# 指定 C++ 标准
set(CMAKE_CXX_STANDARD 17)

set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 创建静态库
add_library(math_lib STATIC
    math.cpp
)

# 设置头文件目录
target_include_directories(math_lib
    PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

# 创建可执行文件
add_executable(app
    main.cpp
)

# 链接静态库
target_link_libraries(app
    PRIVATE
    math_lib
)
```

**构建：**

```
cmake -S . -B build

cmake --build build -j
```

**运行：**

```
./build/app
```

Windows 使用 Visual Studio 生成器时，可执行文件可能位于：

```
build/Debug/app.exe
```



##### **实验 6：NVCC 编译 CUDA 程序**

**文件：** `08_cuda_build.cu`

```c++
#include <iostream>
#include <cuda_runtime.h>

using namespace std;

// GPU Kernel
__global__ void vector_add(
    const float* A,
    const float* B,
    float* C,
    int N
) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}

int main() {

    const int N = 1024;

    size_t bytes = N * sizeof(float);

    float *h_A = new float[N];
    float *h_B = new float[N];
    float *h_C = new float[N];

    for (int i = 0; i < N; i++) {
        h_A[i] = 1.0f;
        h_B[i] = 2.0f;
    }

    float *d_A, *d_B, *d_C;

    cudaMalloc(&d_A, bytes);
    cudaMalloc(&d_B, bytes);
    cudaMalloc(&d_C, bytes);

    cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice);

    vector_add<<<(N + 255) / 256, 256>>>(
        d_A, d_B, d_C, N
    );

    cudaError_t err = cudaGetLastError();

    if (err != cudaSuccess) {
        cerr << cudaGetErrorString(err) << endl;
    }

    cudaDeviceSynchronize();

    cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost);

    cout << "C[0] = " << h_C[0] << endl;

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    delete[] h_A;
    delete[] h_B;
    delete[] h_C;

    return 0;
}
```

**编译：**

```
nvcc -std=c++17 08_cuda_build.cu -o cuda_app
```

**运行：**

```
./cuda_app
```

**重点理解：**

| 编译工具 | 作用              |
| -------- | ----------------- |
| g++      | 编译 C++ 程序     |
| nvcc     | CUDA 编译驱动程序 |
| CMake    | 项目构建系统      |
| ar       | 创建静态库        |
| ld       | 链接器            |

##### **实验 7：CMake 构建 CUDA 项目**

**文件：** `08_build/CMakeLists.txt`

```
cmake_minimum_required(VERSION 3.24)

project(CudaBuildDemo LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)

set(CMAKE_CUDA_STANDARD 17)

set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 替换为实际 GPU 支持的计算能力
set(CMAKE_CUDA_ARCHITECTURES 75)

add_executable(cuda_app
    main.cu
)

target_link_libraries(cuda_app
    PRIVATE
    cudart
)
```

这里的 `75` 仅作为示例，需要根据实际 NVIDIA GPU 的 Compute Capability 修改。

**构建：**

```
cmake -S . -B build

cmake --build build -j
```

#### 1.1.9 并发编程基础

**学习内容**：

- `std::thread`
- `std::mutex`
- `std::atomic`
- 线程安全
- Race Condition
- Deadlock
- `std::join`



**实验 1：std::thread 创建线程**

> **运行**：`g++ -std=c++20 -O2 -pthread 09_thread_basic.cpp -o 09_thread_basic && ./09_thread_basic`

```cpp
#include <iostream>
#include <thread>

using namespace std;

// 线程执行函数
void worker(int id) {

    for (int i = 0; i < 5; i++) {

        cout << "Thread "
             << id
             << " iteration "
             << i
             << endl;
    }
}

int main() {

    // 1. 创建线程
    thread t1(worker, 1);

    thread t2(worker, 2);

    // 2. 等待线程执行完成
    t1.join();

    t2.join();

    cout << "All threads finished" << endl;

    return 0;
}
```

**实验 2：std::mutex 互斥锁**

> **运行**：`g++ -std=c++20 -O2 -pthread 09_mutex.cpp -o 09_mutex && ./09_mutex`

```cpp
#include <iostream>
#include <thread>
#include <mutex>

using namespace std;

int counter = 0;

mutex mtx;

// 线程函数
void worker() {

    for (int i = 0; i < 100000; i++) {

        // 加锁
        mtx.lock();

        counter++;

        // 解锁
        mtx.unlock();
    }
}

int main() {

    thread t1(worker);

    thread t2(worker);

    t1.join();

    t2.join();

    cout << "counter = "
         << counter << endl;

    return 0;
}
```

更推荐使用 RAII 风格的锁管理：

```c++
void worker() {

    for (int i = 0; i < 100000; i++) {

        lock_guard<mutex> lock(mtx);

        counter++;
    }
}
```

**实验 3：std::atomic 原子操作**

> **运行**：`g++ -std=c++20 -O2 09_atomic.cpp -o 09_atomic && ./09_atomic`

```c++
#include <iostream>
#include <thread>
#include <atomic>

using namespace std;

// 原子变量
atomic<int> counter(0);

void worker() {

    for (int i = 0; i < 100000; i++) {

        counter.fetch_add(1);
    }
}

int main() {

    thread t1(worker);

    thread t2(worker);

    t1.join();

    t2.join();

    cout << "counter = "
         << counter.load() << endl;

    return 0;
}
```

**实验 4：Race Condition 竞争条件**

> **运行**：`g++ -std=c++20 -O2 09_race_condition.cpp -o 09_race_condition && ./09_race_condition`

```cpp
#include <iostream>
#include <thread>

using namespace std;

int counter = 0;

// 存在竞争条件
void worker() {

    for (int i = 0; i < 100000; i++) {

        counter++;
    }
}

int main() {

    thread t1(worker);

    thread t2(worker);

    t1.join();

    t2.join();

    cout << "counter = "
         << counter << endl;

    return 0;
}
```

理论上期望：

```
200000
```

但由于多个线程同时读写非原子变量，程序存在数据竞争，属于 C++ 未定义行为，结果不能保证。

重点理解：

```
counter++;
```

并不是一个不可分割的操作，可以粗略理解为：

```
读取 counter
    |
    v
加 1
    |
    v
写回 counter
```

多个线程交错执行时可能产生数据竞争。

**实验 5：Deadlock 死锁**

> **运行**：`g++ -std=c++20 -O2 09_deadlock.cpp -o 09_deadlock && ./09_deadlock`

```cpp
#include <iostream>
#include <thread>
#include <mutex>
#include <chrono>

using namespace std;

mutex mutex_a;
mutex mutex_b;

// 线程 1
void worker1() {

    lock_guard<mutex> lock1(mutex_a);

    this_thread::sleep_for(
        chrono::milliseconds(100)
    );

    lock_guard<mutex> lock2(mutex_b);

    cout << "Worker 1 finished" << endl;
}

// 线程 2
void worker2() {

    lock_guard<mutex> lock1(mutex_b);

    this_thread::sleep_for(
        chrono::milliseconds(100)
    );

    lock_guard<mutex> lock2(mutex_a);

    cout << "Worker 2 finished" << endl;
}

int main() {

    thread t1(worker1);

    thread t2(worker2);

    t1.join();

    t2.join();

    return 0;
}
```

注意：这是一个可能死锁的演示程序，不保证每次都触发死锁。如果两个线程分别持有一把锁并等待对方释放，就可能永久阻塞。

解决方法：统一加锁顺序，或者使用 `std::scoped_lock`。

```c++
void worker1() {

    scoped_lock lock(mutex_a, mutex_b);

    cout << "Worker 1 finished" << endl;
}

void worker2() {

    scoped_lock lock(mutex_a, mutex_b);

    cout << "Worker 2 finished" << endl;
}
```

**实验 6：线程安全的数组求和**

> **运行**：`g++ -std=c++20 -O2 09_parallel_sum.cpp -o 09_parallel_sum && ./09_parallel_sum`

```cpp
#include <iostream>
#include <vector>
#include <thread>
#include <mutex>

using namespace std;

long long total_sum = 0;

mutex sum_mutex;

// 每个线程计算一段数据
void partial_sum(
    const vector<int>& data,
    int start,
    int end
) {

    long long local_sum = 0;

    for (int i = start; i < end; i++) {

        local_sum += data[i];
    }

    // 只在汇总时加锁
    {
        lock_guard<mutex> lock(sum_mutex);

        total_sum += local_sum;
    }
}

int main() {

    const int N = 1000000;

    vector<int> data(N, 1);

    const int THREADS = 4;

    vector<thread> workers;

    int chunk = (N + THREADS - 1) / THREADS;

    for (int i = 0; i < THREADS; i++) {

        int start = i * chunk;

        int end = min(start + chunk, N);

        workers.emplace_back(
            partial_sum,
            cref(data),
            start,
            end
        );
    }

    // 等待全部线程
    for (auto& t : workers) {

        t.join();
    }

    cout << "Parallel sum: "
         << total_sum << endl;

    return 0;
}
```

预期输出：

```
Parallel sum: 1000000
```

重点理解：

- 将数组划分为多个数据块。
- 每个线程独立处理自己的数据。
- 最后通过互斥锁汇总结果。
- 减少锁的使用次数，避免每处理一个元素就加锁。



#### 1.1 阶段作业

完成以下任务：

- [ ] 使用 C++ 实现 Vector Add。
- [ ] 使用指针操作数组。
- [ ] 使用 new/delete 管理动态内存。
- [ ] 使用模板实现通用 Add 函数。
- [ ] 创建一个包含头文件和源文件的 CMake 项目。
- [ ] 使用 std::thread 实现多线程数组求和。

**验收标准**：能够不依赖 Python，独立编写和编译简单 C++ 程序，能读懂常见 CUDA C++ 代码。

**实验 1：使用 C++ 实现 Vector Add**

要求：

- 使用 `std::vector` 创建输入数组。
- 使用指针访问底层数据。
- 使用模板实现通用数据类型。
- 使用函数实现向量加法。
- 使用 `std::chrono` 统计执行时间。

> **运行**：`g++ -std=c++20 -O2 vector_add.cpp -o vector_add && ./vector_add`

```c++
#include <iostream>
#include <vector>
#include <chrono>

using namespace std;

template <typename T>
void vector_add(
    const T* A,
    const T* B,
    T* C,
    int N
) {

    for (int i = 0; i < N; i++) {

        C[i] = A[i] + B[i];
    }
}

int main() {

    const int N = 1000000;

    vector<float> A(N, 1.0f);
    vector<float> B(N, 2.0f);
    vector<float> C(N, 0.0f);

    auto start = chrono::high_resolution_clock::now();

    vector_add(
        A.data(),
        B.data(),
        C.data(),
        N
    );

    auto end = chrono::high_resolution_clock::now();

    chrono::duration<double, milli> elapsed = end - start;

    cout << "C[0] = " << C[0] << endl;

    cout << "C[N-1] = " << C[N-1] << endl;

    cout << "Time: " << elapsed.count() << " ms" << endl;

    return 0;
}
```

**实验 2：实现一个简易 Tensor 类**

要求：

- 支持 Shape。
- 支持 Stride。
- 支持 Data Pointer。
- 支持 float 数据类型。
- 支持连续内存分配。
- 支持二维 Tensor 下标访问。
- 使用 RAII 管理内存。

> **运行**：`g++ -std=c++20 -O2 simple_tensor.cpp -o simple_tensor && ./simple_tensor`

```cpp
class Tensor {

public:

    Tensor(int rows, int cols);

    ~Tensor();

    float& at(int row, int col);

    void fill(float value);

    void print() const;

    int numel() const;

    float* data();

};
```

**实验 3：CPU 多线程矩阵加法**

要求：

- 使用二维矩阵。
- 使用连续内存存储。
- 使用 std::thread 创建多个线程。
- 将矩阵划分为多个数据块。
- 每个线程独立计算。
- 不产生数据竞争。
- 统计单线程与多线程执行时间。

> **运行**：`g++ -std=c++20 -O2 parallel_matrix_add.cpp -o parallel_matrix_add && ./parallel_matrix_add`

**实验 4：CMake 工程组织**

将前三个实验整理为一个完整项目：

要求：

- 使用 CMake 构建。
- 将 Tensor 封装为独立模块。
- 能够编译多个源文件。
- 能够链接静态库。
- 能够运行测试程序。

```tex
cpp_project/
├── CMakeLists.txt
├── include/
│   └── tensor.h
├── src/
│   ├── tensor.cpp
│   ├── vector_add.cpp
│   └── main.cpp
└── tests/
    └── test_tensor.cpp
```



### 1.2 GPU 硬件架构

> 必须掌握

**学习目标**：理解 GPU 如何执行 CUDA Kernel，以及为什么 GPU 能够实现大规模并行计算。

#### 1.2.1 GPU 与 CPU 的区别

| 对比 | CPU | GPU |
| --- | --- | --- |
| 设计目标 | 低延迟 | 高吞吐 |
| 核心数量 | 较少 | 大量并行执行单元 |
| 控制逻辑 | 复杂 | 相对简单 |
| 并行方式 | 多核并行 | 大规模线程并行 |
| 适用场景 | 通用计算 | 矩阵、向量等并行计算 |

**需要理解**：为什么大模型推理特别依赖 GPU？

因为 Transformer 中存在大量矩阵乘法、Attention 和向量计算，可以利用 GPU 的大规模并行能力。

#### 1.2.2 SM 架构

**学习内容**：

- Streaming Multiprocessor（SM）
- CUDA Core
- Tensor Core
- Warp Scheduler
- Register File
- Shared Memory
- Load / Store Unit

**重点理解**：一个 GPU 包含多个 SM，每个 SM 负责执行分配到它的线程块。

**注意**：具体 SM 结构、调度器数量和资源配置随 GPU 架构变化，不要把某一代 GPU 的参数当成所有 NVIDIA GPU 的固定配置。

#### 1.2.3 Thread、Warp、Block、Grid

**学习内容**：

- **Thread**：最小执行线程。
- **Warp**：NVIDIA GPU 通常由 32 个线程组成。
- **Block**：由多个 Thread 组成。
- **Grid**：由多个 Block 组成。

**层次关系**：

```text
Grid
 ├── Block 0
 │    ├── Warp 0
 │    └── Warp 1
 │
 ├── Block 1
 │    ├── Warp 0
 │    └── Warp 1
 │
 └── Block 2
      ├── Warp 0
      └── Warp 1
```

#### 1.2.4 Tensor Core

**学习内容**：

- CUDA Core 与 Tensor Core 的区别。
- Matrix Multiply Accumulate。
- MMA。
- WMMA。
- FP16 / BF16 / TF32 / FP8。
- Tensor Core 的数据精度和累加精度。

**重点理解**：为什么 Tensor Core 能显著提升大模型 GEMM 的计算速度？

因为它针对矩阵乘加进行了专门的硬件设计。

#### 1.2.5 GPU 执行与调度机制

**学习内容**：

- Warp Scheduler
- SIMT
- Warp Divergence
- Latency Hiding
- Occupancy
- Register Pressure
- SM Resource Allocation

**重点理解**：

1. GPU 如何隐藏内存访问延迟？
2. 为什么 Warp Divergence 会影响性能？
3. 为什么寄存器使用过多可能降低 Occupancy？
4. 为什么 Block 数量太少可能无法充分利用 GPU？

#### 1.2.6 查看自己 GPU 的硬件信息

先运行：

```bash
nvidia-smi
```

再运行：

```bash
nvidia-smi -q
```

查询 CUDA 设备属性：

> **文件**：`cuda-learning/02_gpu_arch/device_info.cu` ｜ **运行**：`nvcc -arch=native 02_gpu_arch/device_info.cu -o device_info && ./device_info`

```cpp
#include <iostream>
#include <cuda_runtime.h>

int main() {
    int count = 0;

    cudaGetDeviceCount(&count);

    std::cout << "GPU count: "
              << count << std::endl;

    for (int i = 0; i < count; i++) {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, i);

        std::cout << "GPU: " << prop.name << std::endl;
        std::cout << "SM count: "
                  << prop.multiProcessorCount << std::endl;
        std::cout << "Warp size: "
                  << prop.warpSize << std::endl;
        std::cout << "Shared Memory: "
                  << prop.sharedMemPerBlock / 1024
                  << " KB" << std::endl;
        std::cout << "Compute Capability: "
                  << prop.major << "."
                  << prop.minor << std::endl;
    }

    return 0;
}
```

#### 1.2 阶段作业

- [ ] 画出 GPU 的 SM 架构图。
- [ ] 解释 Thread、Warp、Block、Grid 的关系。
- [ ] 解释 CUDA Core 和 Tensor Core 的区别。
- [ ] 理解 SIMT 和 Warp Divergence。
- [ ] 使用 CUDA Runtime 获取 GPU 硬件参数。
- [ ] 解释 Occupancy 与 Register Pressure 的关系。

**验收标准**：能够从硬件角度解释 CUDA Kernel 的执行过程。

### 1.3 CUDA 编程模型

> 必须掌握

**学习目标**：能够独立编写 CUDA Kernel，理解 CPU 如何启动 GPU 计算，以及 GPU 线程如何处理数据。

这是从 C++ 进入 CUDA 编程最重要的一步。

#### 1.3.1 CUDA 程序执行流程

先理解 CUDA 程序的基本执行过程。

一个典型 CUDA 程序包含：

1. CPU 分配内存。
2. CPU 将数据复制到 GPU。
3. CPU 启动 CUDA Kernel。
4. GPU 执行并行计算。
5. 将结果从 GPU 复制回 CPU。
6. 释放 GPU 内存。

**核心 API**：

| API | 作用 |
| --- | --- |
| `cudaMalloc()` | 分配 GPU 内存 |
| `cudaFree()` | 释放 GPU 内存 |
| `cudaMemcpy()` | CPU/GPU 数据复制 |
| `cudaMemset()` | GPU 内存初始化 |
| `cudaDeviceSynchronize()` | 等待 GPU 工作完成 |
| `cudaGetLastError()` | 获取 CUDA 错误状态 |

#### 1.3.2 第一个 CUDA 程序：Hello CUDA

创建 `hello.cu`：

> **文件**：`cuda-learning/03_cuda_basic/hello.cu` ｜ **运行**：`nvcc -arch=native 03_cuda_basic/hello.cu -o hello && ./hello`

```cpp
#include <iostream>
#include <cuda_runtime.h>

// GPU Kernel
__global__ void hello() {
    printf("Hello from GPU! Block=%d Thread=%d\n",
           blockIdx.x, threadIdx.x);
}

int main() {
    // 启动 2 个 Block，每个 Block 4 个线程
    hello<<<2, 4>>>();

    // 等待 GPU 执行完成
    cudaDeviceSynchronize();

    std::cout << "Hello from CPU!" << std::endl;

    return 0;
}
```

编译：

```bash
nvcc hello.cu -o hello
```

运行：

```bash
./hello
```

**预期结果**：GPU 会输出 8 条信息，CPU 输出 1 条信息。

这里需要理解：

```cpp
hello<<<2, 4>>>();
```

这表示：

- Grid 中有 2 个 Block。
- 每个 Block 有 4 个 Thread。
- 总共启动 8 个 GPU Thread。

**注意**：GPU 线程的打印顺序不保证固定。

#### 1.3.3 CUDA 函数修饰符

必须掌握三个关键修饰符：

| 修饰符 | 运行位置 | 调用位置 |
| --- | --- | --- |
| `__host__` | CPU | CPU |
| `__device__` | GPU | GPU |
| `__global__` | GPU | CPU 启动，支持设备端启动的特定场景除外 |

**代码实验**：

> **文件**：`cuda-learning/03_cuda_basic/function_qualifiers.cu` ｜ **运行**：`nvcc -arch=native 03_cuda_basic/function_qualifiers.cu -o qualifiers && ./qualifiers`

```cpp
#include <iostream>
#include <cuda_runtime.h>

// CPU 函数
__host__ void cpu_func() {
    std::cout << "CPU function" << std::endl;
}

// GPU 函数
__device__ int gpu_add(int a, int b) {
    return a + b;
}

// GPU Kernel
__global__ void kernel() {
    int result = gpu_add(10, 20);

    printf("GPU result = %d\n", result);
}

int main() {
    cpu_func();

    kernel<<<1, 1>>>();

    cudaDeviceSynchronize();

    return 0;
}
```

**需要理解**：

- `__host__` 函数运行在 CPU。
- `__device__` 函数运行在 GPU。
- `__global__` 函数是 GPU Kernel 的典型入口。

#### 1.3.4 Thread、Block、Grid 编程

这是 CUDA 编程最重要的知识点。

重点学习以下内置变量：

| 变量 | 含义 |
| --- | --- |
| `threadIdx` | 当前线程在 Block 中的索引 |
| `blockIdx` | 当前 Block 在 Grid 中的索引 |
| `blockDim` | 每个 Block 的线程数量 |
| `gridDim` | Grid 中 Block 的数量 |

计算全局线程索引：

```text
idx = blockIdx.x * blockDim.x + threadIdx.x
```

**代码实验**：每个线程处理一个数组元素。

> **文件**：`cuda-learning/03_cuda_basic/print_index.cu` ｜ **运行**：`nvcc -arch=native 03_cuda_basic/print_index.cu -o print_index && ./print_index`

```cpp
#include <iostream>
#include <cuda_runtime.h>

__global__ void print_index() {

    int idx = blockIdx.x * blockDim.x
            + threadIdx.x;

    printf("Global Thread ID: %d\n", idx);
}

int main() {

    int threads = 4;
    int blocks = 3;

    print_index<<<blocks, threads>>>();

    cudaDeviceSynchronize();

    return 0;
}
```

预期总共执行 12 个线程。

**重点理解**：每个线程通过自己的全局索引，找到自己负责的数据。

#### 1.3.5 实战：CUDA Vector Add

这是第一个真正有意义的 CUDA 计算实验。

任务：

```text
C[i] = A[i] + B[i]
```

**完整代码**：

> **文件**：`cuda-learning/03_cuda_basic/vector_add.cu` ｜ **运行**：`nvcc -arch=native 03_cuda_basic/vector_add.cu -o vector_add && ./vector_add`

```cpp
#include <iostream>
#include <vector>
#include <cuda_runtime.h>

__global__ void vector_add(
    const float* A,
    const float* B,
    float* C,
    int N
) {
    int idx = blockIdx.x * blockDim.x
            + threadIdx.x;

    if (idx < N) {
        C[idx] = A[idx] + B[idx];
    }
}

int main() {

    const int N = 1024;

    std::vector<float> h_A(N, 1.0f);
    std::vector<float> h_B(N, 2.0f);
    std::vector<float> h_C(N);

    float *d_A, *d_B, *d_C;

    // 1. 分配 GPU 内存
    cudaMalloc(&d_A, N * sizeof(float));
    cudaMalloc(&d_B, N * sizeof(float));
    cudaMalloc(&d_C, N * sizeof(float));

    // 2. CPU -> GPU
    cudaMemcpy(d_A, h_A.data(),
               N * sizeof(float),
               cudaMemcpyHostToDevice);

    cudaMemcpy(d_B, h_B.data(),
               N * sizeof(float),
               cudaMemcpyHostToDevice);

    // 3. 启动 Kernel
    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    vector_add<<<blocks, threads>>>(
        d_A, d_B, d_C, N
    );

    // 4. 等待执行
    cudaDeviceSynchronize();

    // 5. GPU -> CPU
    cudaMemcpy(h_C.data(), d_C,
               N * sizeof(float),
               cudaMemcpyDeviceToHost);

    // 6. 验证结果
    std::cout << "C[0] = " << h_C[0] << std::endl;

    // 7. 释放 GPU 内存
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}
```

**预期输出**：

```text
C[0] = 3
```

**需要重点理解**：

- 为什么要分配 GPU 内存？
- 为什么需要 HostToDevice？
- 为什么需要 DeviceToHost？
- 为什么要计算 Block 数量？
- 为什么需要 `if (idx < N)`？

#### 1.3.6 多维线程组织

**学习内容**：

- 一维 Grid / Block
- 二维 Grid / Block
- 三维 Grid / Block
- 二维数组索引映射
- 矩阵行列计算

**实战**：矩阵元素加法。

> **文件**：`cuda-learning/03_cuda_basic/matrix_add.cu`（片段：需自行补齐 GPU 内存分配、Kernel 启动与结果验证） ｜ **运行**：补齐后 `nvcc -arch=native 03_cuda_basic/matrix_add.cu -o matrix_add && ./matrix_add`

```cpp
#include <iostream>
#include <cuda_runtime.h>

__global__ void matrix_add(
    const float* A,
    const float* B,
    float* C,
    int rows,
    int cols
) {
    int col = blockIdx.x * blockDim.x
            + threadIdx.x;

    int row = blockIdx.y * blockDim.y
            + threadIdx.y;

    if (row < rows && col < cols) {

        int idx = row * cols + col;

        C[idx] = A[idx] + B[idx];
    }
}

int main() {

    int rows = 64;
    int cols = 64;

    dim3 threads(16, 16);
    dim3 blocks(
        (cols + threads.x - 1) / threads.x,
        (rows + threads.y - 1) / threads.y
    );

    std::cout << "Grid: "
              << blocks.x << " x "
              << blocks.y << std::endl;

    std::cout << "Block: "
              << threads.x << " x "
              << threads.y << std::endl;

    return 0;
}
```

这里的 `dim3` 用于组织多维 Grid 和 Block。

**建议你自己补齐这个程序的 GPU 内存分配、Kernel 启动和结果验证部分。**

#### 1.3.7 CUDA 同步与原子操作

**学习内容**：

- `__syncthreads()`
- `__syncwarp()`
- `atomicAdd()`
- `atomicMax()`
- `atomicMin()`
- Race Condition
- Block 内同步
- 原子操作与普通读写的区别

**实验**：多个线程累加一个全局计数器。

> **文件**：`cuda-learning/03_cuda_basic/atomic_add.cu` ｜ **运行**：`nvcc -arch=native 03_cuda_basic/atomic_add.cu -o atomic_add && ./atomic_add`（预期输出 2560）

```cpp
#include <iostream>
#include <cuda_runtime.h>

__global__ void counter_kernel(int* counter) {

    atomicAdd(counter, 1);
}

int main() {

    int* d_counter;

    cudaMalloc(&d_counter, sizeof(int));
    cudaMemset(d_counter, 0, sizeof(int));

    int blocks = 10;
    int threads = 256;

    counter_kernel<<<blocks, threads>>>(d_counter);

    cudaDeviceSynchronize();

    int result;

    cudaMemcpy(&result, d_counter,
               sizeof(int),
               cudaMemcpyDeviceToHost);

    std::cout << "Counter = " << result << std::endl;

    cudaFree(d_counter);

    return 0;
}
```

**预期输出**：

```text
Counter = 2560
```

**为什么需要 `atomicAdd()`？**

因为多个线程可能同时修改同一个内存地址。如果使用普通的 `counter[0] += 1`，可能出现竞争条件，导致结果不正确。

#### 1.3.8 CUDA 错误处理

必须养成检查错误的习惯。

**推荐封装**：

> **文件**：`cuda-learning/common/cuda_check.h`（错误检查宏保存为头文件） ｜ **用法**：各 CUDA 程序 `#include "cuda_check.h"` 后用 `CUDA_CHECK(api)` 包裹调用

```cpp
#include <iostream>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " \
                  << cudaGetErrorString(err) \
                  << " at " << __FILE__ \
                  << ":" << __LINE__ \
                  << std::endl; \
        std::exit(EXIT_FAILURE); \
    } \
} while(0)
```

Kernel 启动之后：

```cpp
my_kernel<<<blocks, threads>>>();

CUDA_CHECK(cudaGetLastError());
CUDA_CHECK(cudaDeviceSynchronize());
```

**需要理解**：

- Kernel Launch Error。
- Asynchronous Execution Error。
- Host 端 API 错误。
- 为什么 GPU 错误可能在同步时才被发现。

#### 1.3 阶段作业

- [ ] 编写 Hello CUDA。
- [ ] 理解三个 CUDA 函数修饰符。
- [ ] 理解 Thread / Block / Grid。
- [ ] 编写 Vector Add。
- [ ] 编写 Matrix Add。
- [ ] 实现 Atomic Add。
- [ ] 使用 CUDA_CHECK 检查错误。
- [ ] 使用 Compute Sanitizer 检查内存访问错误。

**验收标准**：不依赖现成 CUDA 示例，能够独立编写一个完整的 CUDA Kernel 程序。

### 1.4 GPU 内存体系

> 最高优先级

**学习目标**：理解 GPU 数据如何存储和访问，掌握显存带宽、缓存、共享内存和访存优化。

这一部分直接决定你后面能否理解 FlashAttention、GEMM、PagedAttention 等技术。

#### 1.4.1 GPU 内存层次结构

| 内存 | 作用 | 访问范围 |
| --- | --- | --- |
| Register | 线程局部数据 | 单个 Thread |
| Local Memory | 线程私有但位于设备内存的溢出等数据 | 单个 Thread |
| Shared Memory | Block 内数据共享 | 同一个 Block |
| L1 Cache | 片上缓存 | SM |
| L2 Cache | GPU 级缓存 | 多个 SM |
| Global Memory | GPU 设备内存 | 整个 GPU |
| Constant Memory | 只读常量数据 | 整个 GPU |

**注意**：Local Memory 虽然名字带有 Local，但它通常驻留在设备内存中，并不等于 Register。

#### 1.4.2 Register 寄存器

**学习内容**：

- Register File
- Register Allocation
- Register Pressure
- Register Spill
- 每线程寄存器数量
- 寄存器与 Occupancy 的关系

**实验**：使用不同数量的局部变量，观察编译器生成的寄存器使用情况。

```bash
nvcc -Xptxas=-v test.cu -o test
```

关注编译器输出中的：

- Used registers
- Stack frame
- Spill stores
- Spill loads

**重点理解**：寄存器资源有限，如果单个线程使用过多寄存器，可能降低一个 SM 能同时驻留的 Warp 数量。

#### 1.4.3 Global Memory

**学习内容**：

- `cudaMalloc`
- `cudaMemcpy`
- Global Memory Load / Store
- HBM
- Memory Bandwidth
- Memory Latency
- Memory Coalescing

**实战**：连续访存与非连续访存。

> **文件**：`cuda-learning/04_memory/coalescing.cu`（片段：需补 main 与 stride=1/2/4/8 计时对比） ｜ **运行**：按 1.6「通用运行模板」补全后编译运行

```cpp
#include <cuda_runtime.h>

__global__ void coalesced(
    float* data,
    float* output,
    int N
) {
    int idx = blockIdx.x * blockDim.x
            + threadIdx.x;

    if (idx < N) {
        output[idx] = data[idx];
    }
}

__global__ void strided(
    float* data,
    float* output,
    int N,
    int stride
) {
    int idx = blockIdx.x * blockDim.x
            + threadIdx.x;

    if (idx < N) {
        output[idx] = data[idx * stride];
    }
}
```

**实验要求**：

1. 使用 stride=1。
2. 使用 stride=2。
3. 使用 stride=4。
4. 使用 stride=8。
5. 对比不同情况下的执行时间。

这里的重点是理解相邻线程访问相邻内存地址时，更容易形成合并访存。

**注意**：实际速度还会受缓存命中、访问模式、数据规模和编译器优化影响。

#### 1.4.4 Shared Memory

**学习内容**：

- Shared Memory 分配
- `__shared__`
- Block 内数据共享
- `__syncthreads()`
- Bank Conflict
- Shared Memory Tiling
- Asynchronous Copy 基础

**实验**：使用 Shared Memory 进行数组反转。

> **文件**：`cuda-learning/04_memory/shared_memory.cu` ｜ **运行**：`nvcc -arch=native 04_memory/shared_memory.cu -o shared_memory && ./shared_memory`（预期输出 255）

```cpp
#include <iostream>
#include <cuda_runtime.h>

__global__ void shared_reverse(
    const float* input,
    float* output
) {
    __shared__ float buffer[256];

    int tid = threadIdx.x;

    buffer[tid] = input[tid];

    __syncthreads();

    output[tid] = buffer[255 - tid];
}

int main() {

    const int N = 256;

    float h_input[N];
    float h_output[N];

    for (int i = 0; i < N; i++) {
        h_input[i] = static_cast<float>(i);
    }

    float *d_input, *d_output;

    cudaMalloc(&d_input, N * sizeof(float));
    cudaMalloc(&d_output, N * sizeof(float));

    cudaMemcpy(d_input, h_input,
               N * sizeof(float),
               cudaMemcpyHostToDevice);

    shared_reverse<<<1, 256>>>(
        d_input, d_output
    );

    cudaDeviceSynchronize();

    cudaMemcpy(h_output, d_output,
               N * sizeof(float),
               cudaMemcpyDeviceToHost);

    std::cout << h_output[0] << std::endl;

    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}
```

**预期输出**：

```text
255
```

**重点理解**：为什么需要 `__syncthreads()`？

因为所有线程必须先完成数据写入，才能开始读取其他线程写入的数据。

#### 1.4.5 Bank Conflict

**学习内容**：

- Shared Memory Banks
- Bank Mapping
- Bank Conflict
- Broadcast
- Padding Optimization

**重点理解**：多个线程访问同一个 Shared Memory Bank 的不同地址时，可能产生 Bank Conflict，导致访问串行化。

**实战**：研究二维数组的行列访问。

> **文件**：并入 `cuda-learning/04_memory/transpose.cu`（对比 tile[32][32] 与 tile[32][33] 的 Bank Conflict）

```cpp
__shared__ float tile[32][32];
```

对比：

```cpp
__shared__ float tile[32][33];
```

理解为什么经典矩阵转置实验会使用额外的一列 Padding 来缓解 Bank Conflict。

#### 1.4.6 L1 / L2 Cache

**学习内容**：

- Cache Line
- Cache Hit
- Cache Miss
- Cache Locality
- Temporal Locality
- Spatial Locality
- L1 Cache
- L2 Cache

**实验**：

1. 重复读取同一数组。
2. 顺序读取数组。
3. 随机读取数组。
4. 对比不同访问方式的耗时。
5. 使用 Nsight Compute 查看缓存指标。

**重点理解**：缓存命中可以减少访问较慢设备内存的需求。

#### 1.4.7 GPU 内存带宽计算

必须掌握：

```text
BW = Data Size / Execution Time
```

例如：一个 Kernel 读取 100MB 数据，写入 100MB 数据，耗时 2ms。

总数据量：

```text
100MB + 100MB = 200MB
```

带宽：

```text
BW = 200MB / 0.002s = 100GB/s
```

**注意**：实际计算时需要明确 MB/GB 的单位口径，并区分理论带宽和实测有效带宽。

#### 1.4.8 GPU 内存管理补充

**建议掌握**：

- Pageable Memory
- Pinned Memory
- Unified Memory
- `cudaMallocHost`
- `cudaHostAlloc`
- `cudaMallocManaged`
- `cudaMemcpyAsync`

**重点理解**：Pinned Memory 为什么更适合异步 Host-Device 数据传输，以及异步传输需要满足哪些条件。

#### 1.4 阶段作业

- [ ] 解释 GPU 内存层次结构。
- [ ] 理解 Register Spill。
- [ ] 实现连续和非连续访存实验。
- [ ] 使用 Shared Memory 完成数组操作。
- [ ] 理解 Bank Conflict。
- [ ] 理解 L1 / L2 Cache。
- [ ] 实测 GPU 显存带宽。
- [ ] 比较 Pinned 和 Pageable Memory。

**验收标准**：能够解释一个 CUDA Kernel 的访存过程，并能从内存访问角度分析性能瓶颈。

### 1.5 CUDA 高级编程

> 重点掌握

**学习目标**：掌握 CUDA 并发执行、异步数据传输、Stream、Event 和 CUDA Graph，为后续大模型推理优化打基础。

这一部分不要求你成为 CUDA 底层专家，但需要理解 GPU 任务如何并发执行，以及如何减少 CPU 与 GPU 之间的调度开销。

#### 1.5.1 CUDA Stream

**学习内容**：

- CUDA Stream 概念
- Default Stream
- Non-blocking Stream
- Stream 创建与销毁
- Stream 中的任务顺序
- 多 Stream 并发执行
- Stream Synchronization
- Stream Priority

**核心 API**：

| API | 作用 |
| --- | --- |
| `cudaStreamCreate()` | 创建 Stream |
| `cudaStreamCreateWithFlags()` | 创建指定属性的 Stream |
| `cudaStreamDestroy()` | 销毁 Stream |
| `cudaStreamSynchronize()` | 等待指定 Stream |
| `cudaStreamWaitEvent()` | 等待 Event |
| `cudaStreamQuery()` | 查询 Stream 是否完成 |

**代码实验**：创建两个 Stream。

> **文件**：`cuda-learning/05_advanced/streams.cu` ｜ **运行**：`nvcc -arch=native 05_advanced/streams.cu -o streams && ./streams`

```cpp
#include <iostream>
#include <cuda_runtime.h>

__global__ void work(int* data, int value) {

    int idx = threadIdx.x;

    data[idx] = value + idx;
}

int main() {

    int *d_A, *d_B;

    cudaMalloc(&d_A, 256 * sizeof(int));
    cudaMalloc(&d_B, 256 * sizeof(int));

    cudaStream_t stream1;
    cudaStream_t stream2;

    cudaStreamCreate(&stream1);
    cudaStreamCreate(&stream2);

    // Stream 1
    work<<<1, 256, 0, stream1>>>(d_A, 100);

    // Stream 2
    work<<<1, 256, 0, stream2>>>(d_B, 200);

    // 等待两个 Stream
    cudaStreamSynchronize(stream1);
    cudaStreamSynchronize(stream2);

    cudaStreamDestroy(stream1);
    cudaStreamDestroy(stream2);

    cudaFree(d_A);
    cudaFree(d_B);

    std::cout << "Done!" << std::endl;

    return 0;
}
```

**重点理解**：

- 同一个 Stream 中的任务按照顺序执行。
- 不同 Stream 中的任务有机会并发执行。
- 不同 Stream 并不意味着一定并发，实际取决于 GPU 资源和任务依赖关系。

#### 1.5.2 CUDA Event

**学习内容**：

- Event 创建
- Event 记录
- Event 同步
- Event 计时
- Stream 间依赖
- GPU 时间测量

**核心 API**：

- `cudaEventCreate()`
- `cudaEventRecord()`
- `cudaEventSynchronize()`
- `cudaEventElapsedTime()`
- `cudaEventDestroy()`

**代码实验**：测量 Kernel 执行时间。

> **文件**：`cuda-learning/05_advanced/events.cu` ｜ **运行**：`nvcc -arch=native 05_advanced/events.cu -o events && ./events`

```cpp
#include <iostream>
#include <cuda_runtime.h>

__global__ void compute(float* data, int N) {

    int idx = blockIdx.x * blockDim.x
            + threadIdx.x;

    if (idx < N) {
        data[idx] *= 2.0f;
    }
}

int main() {

    const int N = 1 << 20;

    float* d_data;

    cudaMalloc(&d_data, N * sizeof(float));

    cudaEvent_t start, stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    compute<<<(N + 255) / 256, 256>>>(d_data, N);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds = 0;

    cudaEventElapsedTime(
        &milliseconds,
        start,
        stop
    );

    std::cout << "Kernel time: "
              << milliseconds << " ms"
              << std::endl;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(d_data);

    return 0;
}
```

**注意**：首次运行可能包含初始化、JIT 或缓存等影响。正式 Benchmark 应先 Warmup，多次运行，并报告统计结果。

#### 1.5.3 异步内存传输

**学习内容**：

- Synchronous Copy
- Asynchronous Copy
- Pinned Memory
- `cudaMemcpyAsync`
- H2D
- D2H
- D2D
- Copy Engine
- Compute / Copy Overlap

**核心 API**：

> **文件**：`cuda-learning/05_advanced/async_copy.cu`（片段：按 1.5.3 实验要求补全 Pageable vs Pinned 对比） ｜ **运行**：补全后编译运行，并用 `nsys profile ./async_copy` 验证重叠

```cpp
cudaMallocHost(&h_data, size);

cudaMemcpyAsync(
    d_data,
    h_data,
    size,
    cudaMemcpyHostToDevice,
    stream
);
```

**实战实验**：

1. 使用 Pageable Memory 进行数据复制。
2. 使用 Pinned Memory 进行数据复制。
3. 使用 `cudaMemcpyAsync()`。
4. 比较传输耗时。
5. 使用 Nsight Systems 查看数据传输和 Kernel 执行时间线。

**注意**：异步 API 不意味着所有传输都能立即异步完成。要实现有效的 CPU/GPU 并行，还要考虑 Host Memory 是否锁页、Stream 依赖和硬件 Copy Engine 能力。

#### 1.5.4 计算与数据传输重叠

这是非常重要的优化技术。

假设有一批数据需要处理。

传统执行方式：

```text
数据传输 → GPU计算 → 数据传输 → GPU计算
```

优化后：

```text
Stream 1：传输 A → 计算 A → 传输 C
Stream 2：        传输 B → 计算 B → 传输 D
```

**学习内容**：

- Double Buffering
- Pipeline
- CUDA Stream
- Asynchronous Copy
- Copy / Compute Overlap
- Event Synchronization

**实验要求**：

将一个大数组拆成多个 Chunk，使用两个 Stream 实现数据传输与计算重叠。

验收时使用 Nsight Systems 确认是否真的出现了时间重叠，而不是只看代码中创建了几个 Stream。

#### 1.5.5 CUDA Graph

> 重点掌握

这是大模型推理优化中非常重要的技术。

**学习内容**：

- Kernel Launch Overhead
- CUDA Graph
- Graph Capture
- Graph Instantiate
- Graph Launch
- Graph Replay
- Graph Update
- 固定内存地址与动态输入
- Graph 与 Stream 的关系

**核心 API**：

| API | 作用 |
| --- | --- |
| `cudaStreamBeginCapture()` | 开始捕获 |
| `cudaStreamEndCapture()` | 结束捕获 |
| `cudaGraphInstantiate()` | 实例化 Graph |
| `cudaGraphLaunch()` | 启动 Graph |
| `cudaGraphDestroy()` | 销毁 Graph |
| `cudaGraphExecDestroy()` | 销毁可执行 Graph |

**代码实验**：捕获并重复执行一个 Kernel。

> **文件**：`cuda-learning/05_advanced/cuda_graph.cu` ｜ **运行**：`nvcc -arch=native 05_advanced/cuda_graph.cu -o cuda_graph && ./cuda_graph`

```cpp
#include <iostream>
#include <cuda_runtime.h>

__global__ void add_one(float* data, int N) {

    int idx = blockIdx.x * blockDim.x
            + threadIdx.x;

    if (idx < N) {
        data[idx] += 1.0f;
    }
}

int main() {

    const int N = 1024;

    float* d_data;

    cudaMalloc(&d_data, N * sizeof(float));

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    // 开始捕获
    cudaStreamBeginCapture(
        stream,
        cudaStreamCaptureModeGlobal
    );

    // 捕获 Kernel
    add_one<<<4, 256, 0, stream>>>(d_data, N);

    // 结束捕获
    cudaGraph_t graph;

    cudaStreamEndCapture(stream, &graph);

    // 创建可执行 Graph
    cudaGraphExec_t graph_exec;

    cudaGraphInstantiate(
        &graph_exec,
        graph,
        nullptr,
        nullptr,
        0
    );

    // 重复执行 Graph
    for (int i = 0; i < 100; i++) {

        cudaGraphLaunch(graph_exec, stream);

    }

    cudaStreamSynchronize(stream);

    // 释放资源
    cudaGraphExecDestroy(graph_exec);
    cudaGraphDestroy(graph);

    cudaStreamDestroy(stream);
    cudaFree(d_data);

    std::cout << "CUDA Graph Done!"
              << std::endl;

    return 0;
}
```

这个例子中，Graph 被捕获一次，然后重复执行 100 次。

**重点理解**：为什么 CUDA Graph 对 LLM Decode 特别有价值？

因为 Decode 阶段每次通常只生成少量 Token，Kernel 数量多、单个 Kernel 执行时间短，CPU 反复提交 Kernel 的开销可能比较明显。

CUDA Graph 可以把一组操作捕获成图，后续重复执行，降低重复提交的开销。

但它并不是对所有推理场景都有明显收益，实际效果需要通过 Profiling 验证。

#### 1.5.6 Warp Shuffle

**学习内容**：

- Warp 内线程通信
- `__shfl_sync()`
- `__shfl_down_sync()`
- `__shfl_xor_sync()`
- Warp Reduction
- Warp 内数据交换

**代码实验**：使用 Warp Shuffle 完成求和。

> **文件**：`cuda-learning/05_advanced/warp_shuffle.cu` ｜ **运行**：`nvcc -arch=native 05_advanced/warp_shuffle.cu -o warp_shuffle && ./warp_shuffle`（预期输出 Sum = 528）

```cpp
#include <iostream>
#include <cuda_runtime.h>

__global__ void warp_sum(float* output) {

    int lane = threadIdx.x % 32;

    float value = static_cast<float>(lane + 1);

    // Warp 内树形归约
    for (int offset = 16;
         offset > 0;
         offset /= 2) {

        value += __shfl_down_sync(
            0xffffffff,
            value,
            offset
        );
    }

    // Lane 0 写出结果
    if (lane == 0) {
        output[0] = value;
    }
}

int main() {

    float* d_output;

    cudaMalloc(&d_output, sizeof(float));

    warp_sum<<<1, 32>>>(d_output);

    float result;

    cudaMemcpy(
        &result,
        d_output,
        sizeof(float),
        cudaMemcpyDeviceToHost
    );

    std::cout << "Sum = " << result << std::endl;

    cudaFree(d_output);

    return 0;
}
```

**预期输出**：

```text
Sum = 528
```

**为什么要学习 Warp Shuffle？**

因为很多 GPU 算子需要在 Warp 内进行归约、数据交换和同步。

例如：

- Softmax。
- LayerNorm。
- RMSNorm。
- Reduction。

#### 1.5.7 Cooperative Groups

这是进阶内容，不需要在第一轮深入掌握。

**学习内容**：

- `cooperative_groups`
- Thread Block Group
- Warp Group
- Grid Group
- Group Synchronization
- Cooperative Kernel Launch

建议先理解概念，后续阅读 CUTLASS 等源码时再深入。

#### 1.5 阶段作业

- [ ] 创建两个 CUDA Stream。
- [ ] 使用 CUDA Event 测量 Kernel 时间。
- [ ] 实现 `cudaMemcpyAsync()`。
- [ ] 实现 Double Buffering。
- [ ] 使用 Nsight Systems 验证计算和传输重叠。
- [ ] 使用 CUDA Graph 捕获 Kernel。
- [ ] 使用 Warp Shuffle 实现 Reduction。
- [ ] 了解 Cooperative Groups。

**验收标准**：能够使用 Stream、Event、CUDA Graph 优化 GPU 任务执行流程，并理解它们对推理性能的影响。

### 1.6 CUDA 综合代码实验

> 必须完成

**学习目标**：将前面 1.1～1.5 的知识组合起来，形成独立开发 CUDA 程序的能力。

这一部分不再以阅读理论为主，而是通过 6 个项目检验学习效果。

**建议把代码统一放到一个 Git 仓库**：

```text
cuda-learning/
│
├── common/
│   ├── cuda_check.h
│   └── kernel_harness.cu
│
├── 01_cpp_basics/
│   ├── pointer.cpp
│   ├── vector.cpp
│   ├── template.cpp
│   └── CMakeLists.txt
│
├── 02_gpu_arch/
│   └── device_info.cu
│
├── 03_cuda_basic/
│   ├── hello.cu
│   ├── vector_add.cu
│   ├── matrix_add.cu
│   └── atomic_add.cu
│
├── 04_memory/
│   ├── coalescing.cu
│   ├── shared_memory.cu
│   ├── transpose.cu
│   └── bandwidth.cu
│
├── 05_advanced/
│   ├── streams.cu
│   ├── events.cu
│   ├── async_copy.cu
│   ├── cuda_graph.cu
│   └── warp_shuffle.cu
│
└── 06_projects/
    ├── vector_add/
    ├── reduction/
    ├── matrix_transpose/
    ├── softmax/
    ├── gemm/
    └── benchmark/
```

#### 通用运行模板（片段代码补全用）

本文档部分代码块只包含 kernel 或函数定义（上文标注为「片段」），需要补上 `main()` 或启动代码才能运行。统一使用以下模板，把片段 kernel 粘贴到标注位置即可。

**`common/cuda_check.h`**（CUDA 错误检查宏，保存为头文件）：

```cpp
#pragma once
#include <iostream>
#include <cstdlib>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA Error: " \
                  << cudaGetErrorString(err) \
                  << " at " << __FILE__ \
                  << ":" << __LINE__ \
                  << std::endl; \
        std::exit(EXIT_FAILURE); \
    } \
} while(0)
```

**`common/kernel_harness.cu`**（片段 kernel 的通用测试模板）：

```cpp
// 用法：把片段中的 __global__ kernel 粘贴到 ① 处，
// 在 ② 处按 kernel 签名补一行启动代码，然后编译运行。
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>
#include "cuda_check.h"

// ① 把片段 kernel 粘贴到这里

int main() {
    const int N = 1 << 20;
    std::vector<float> h(N, 1.0f);

    float *d_in, *d_out;
    CUDA_CHECK(cudaMalloc(&d_in,  N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h.data(), N * sizeof(float),
                          cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks  = (N + threads - 1) / threads;

    // ② 启动你的 kernel，例如：
    // your_kernel<<<blocks, threads>>>(d_in, d_out, N);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_out(N);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * sizeof(float),
                          cudaMemcpyDeviceToHost));
    std::printf("h_out[0] = %f\n", h_out[0]);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    return 0;
}
```

**Triton 片段启动模板**：

```python
import torch
import triton
import triton.language as tl

# ① 把片段中的 @triton.jit kernel 粘贴到这里

# ② 按 kernel 签名写包装函数
def run(x):
    out = torch.empty_like(x)
    n = x.numel()
    your_kernel[(triton.cdiv(n, 1024),)](x, out, n, 1024)
    return out

if __name__ == "__main__":
    x = torch.randn(1024 * 1024, device="cuda")
    print(run(x)[:8])
```

**运行约定**：

- 所有「运行」命令均以各阶段仓库根目录为工作目录。
- Windows 下 `nvcc` 产物为 `.exe`，`./hello` 写成 `hello.exe` 或 `hello` 均可；纯 C++ 用 `g++`（MinGW）或 MSVC `cl /EHsc /O2`。
- vLLM、SGLang、NCCL、`torchrun`（nccl 后端）需要 Linux 环境（WSL2 或云 GPU）；分布式脚本单卡验证时可临时把 `backend="nccl"` 改为 `backend="gloo"` 并去掉 CUDA 依赖。
- 所有片段 kernel 建议用 `CUDA_CHECK` 包裹 API 调用，并在 Kernel 启动后检查 `cudaGetLastError()`。


#### 实验 1：Vector Add

> 基础项目

**目标**：熟练掌握 CUDA Kernel 开发流程。

**要求**：

- CPU 实现 Vector Add。
- GPU 实现 Vector Add。
- 使用不同的 Block Size。
- 比较不同数组规模的执行时间。
- 计算理论数据传输量。

**对比**：

```text
CPU Vector Add
CUDA Vector Add

Block Size = 128
Block Size = 256
Block Size = 512
Block Size = 1024
```

**注意**：必须分别统计 Kernel 时间和包含 H2D、D2H 的完整端到端时间。小规模计算中，CPU 可能反而更快。

#### 实验 2：Matrix Transpose

> 重点项目

**目标**：理解 Global Memory 合并访存与 Shared Memory 优化。

任务：

```text
B[j, i] = A[i, j]
```

**实现三个版本**：

1. Naive Transpose。
2. Shared Memory Transpose。
3. Padding 优化版本。

**参考核心代码**：

> **文件**：`cuda-learning/06_projects/matrix_transpose/transpose.cu`（片段：需补 main 与 Naive 版本对比） ｜ **运行**：按 1.6「通用运行模板」补全后编译运行，再用 `ncu --set full ./transpose` 对比访存指标

```cpp
#define TILE 32

__global__ void transpose(
    const float* A,
    float* B,
    int N
) {
    __shared__ float tile[TILE][TILE + 1];

    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;

    if (x < N && y < N) {
        tile[threadIdx.y][threadIdx.x]
            = A[y * N + x];
    }

    __syncthreads();

    int out_x = blockIdx.y * TILE + threadIdx.x;
    int out_y = blockIdx.x * TILE + threadIdx.y;

    if (out_x < N && out_y < N) {
        B[out_y * N + out_x]
            = tile[threadIdx.x][threadIdx.y];
    }
}
```

这里的 `TILE + 1` 是为了避免特定访问模式下的 Shared Memory Bank Conflict。

**验收**：

- [ ] 结果正确。
- [ ] 理解 Naive 版本的访存问题。
- [ ] 理解 Shared Memory 的作用。
- [ ] 能解释 Padding 的优化原理。
- [ ] 通过 Nsight Compute 对比访存指标。

#### 实验 3：Parallel Reduction

> 重点项目

**目标**：掌握 GPU 并行归约。

任务：

```text
S = Σ A[i]，i = 0 … N-1
```

**学习内容**：

- Sequential Reduction
- Tree Reduction
- Shared Memory Reduction
- Warp Shuffle Reduction
- Atomic Reduction

**参考代码**：

> **文件**：`cuda-learning/06_projects/reduction/reduce.cu`（片段：需补 main；Block 线程数须为 256，output 启动前清零） ｜ **运行**：按 1.6「通用运行模板」补全后编译运行

```cpp
#include <cuda_runtime.h>

__global__ void reduce_sum(
    const float* input,
    float* output,
    int N
) {
    __shared__ float cache[256];

    int tid = threadIdx.x;

    int idx = blockIdx.x * blockDim.x + tid;

    cache[tid] = (idx < N) ? input[idx] : 0.0f;

    __syncthreads();

    for (int stride = blockDim.x / 2;
         stride > 0;
         stride >>= 1) {

        if (tid < stride) {
            cache[tid] += cache[tid + stride];
        }

        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(output, cache[0]);
    }
}
```

**注意**：这是教学版实现，要求每个 Block 的线程数为 256，并且输出需要在 Kernel 启动前清零。

**验收**：

- [ ] 实现正确的并行求和。
- [ ] 理解树形归约。
- [ ] 理解 Shared Memory 同步。
- [ ] 理解 Atomic Add 的作用。
- [ ] 比较不同数组规模下的性能。

#### 实验 4：Softmax

> 大模型相关重点项目

**目标**：通过 Softmax 理解 Transformer 中的核心计算。

数学公式：

```text
Softmax(x_i) = e^{x_i} / Σ_j e^{x_j}
```

实际实现需要使用数值稳定版本：

```text
m   = max_i x_i
y_i = e^{x_i - m} / Σ_j e^{x_j - m}
```

**参考代码**：

> **文件**：`cuda-learning/06_projects/softmax/softmax.cu`（片段：需补 main；单 Block、N≤256） ｜ **运行**：按 1.6「通用运行模板」补全后编译运行

```cpp
#include <cuda_runtime.h>
#include <math.h>

__global__ void softmax(
    const float* input,
    float* output,
    int N
) {
    __shared__ float cache[256];

    int tid = threadIdx.x;

    // 每个线程先加载一个元素
    float x = (tid < N)
        ? input[tid]
        : -INFINITY;

    // 求最大值
    cache[tid] = x;
    __syncthreads();

    for (int stride = 128;
         stride > 0;
         stride >>= 1) {

        if (tid < stride) {
            cache[tid] = fmaxf(
                cache[tid],
                cache[tid + stride]
            );
        }

        __syncthreads();
    }

    float max_value = cache[0];

    // 计算指数
    float e = (tid < N)
        ? expf(x - max_value)
        : 0.0f;

    cache[tid] = e;
    __syncthreads();

    // 求和
    for (int stride = 128;
         stride > 0;
         stride >>= 1) {

        if (tid < stride) {
            cache[tid] += cache[tid + stride];
        }

        __syncthreads();
    }

    float sum = cache[0];

    if (tid < N) {
        output[tid] = e / sum;
    }
}
```

这个版本要求：

- N 不超过 256。
- 使用一个 Block。
- 线程数固定为 256。

后续可以扩展为多行 Softmax，并使用 Warp Shuffle 和向量化访存优化。

**验收**：

- [ ] 实现 Softmax。
- [ ] 理解 Max Reduction。
- [ ] 理解 Sum Reduction。
- [ ] 验证数值稳定性。
- [ ] 与 PyTorch Softmax 比较误差。

#### 实验 5：GEMM 矩阵乘法

> 进阶项目

**目标**：为第二阶段的算子优化做准备。

数学公式：

```text
C[M×N] = A[M×K] × B[K×N]
```

**实现三个版本**：

1. CPU Naive GEMM。
2. CUDA Naive GEMM。
3. CUDA Shared Memory Tiled GEMM。

**参考代码**：基础 CUDA GEMM。

> **文件**：`cuda-learning/06_projects/gemm/gemm_naive.cu`（片段：需补 main 与 GFLOPS 统计） ｜ **运行**：按 1.6「通用运行模板」补全后编译运行

```cpp
#include <cuda_runtime.h>

__global__ void gemm(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K
) {
    int row = blockIdx.y * blockDim.y
            + threadIdx.y;

    int col = blockIdx.x * blockDim.x
            + threadIdx.x;

    if (row < M && col < N) {

        float sum = 0.0f;

        for (int k = 0; k < K; k++) {

            sum += A[row * K + k]
                 * B[k * N + col];
        }

        C[row * N + col] = sum;
    }
}
```

**验收**：

- [ ] 理解 GEMM 计算过程。
- [ ] 理解 CUDA 二维线程索引。
- [ ] 实现 Naive GEMM。
- [ ] 实现 Shared Memory Tiled GEMM。
- [ ] 计算 GFLOPS。
- [ ] 与 CPU 和 cuBLAS 对比。

#### 实验 6：CUDA Stream + CUDA Graph 综合实验

> 综合项目

**目标**：掌握 CUDA 异步执行和任务调度。

**实现**：

1. 使用单 Stream 执行多个 Kernel。
2. 使用多 Stream 执行多个 Kernel。
3. 使用 CUDA Event 统计耗时。
4. 使用 CUDA Graph 捕获 Kernel。
5. 对比三种方案。

**实验对比**：

| 实现 | 需要记录 |
| --- | --- |
| 单 Stream | 总耗时 |
| 多 Stream | 总耗时、并发情况 |
| CUDA Graph | 捕获成本、Replay 耗时 |

**注意**：CUDA Graph 的捕获成本需要单独记录，不能只比较 Graph Replay 和普通 Kernel 单次执行，就得出整体收益结论。

**阶段验收**：能够独立编写 CUDA Kernel，理解 GPU 内存体系、线程调度和基本性能优化原理。

---

## 第二阶段：GPU 算子优化（25%）

> 最高优先级 · 建议 2～3 周

**学习目标**：从能够编写基础 CUDA Kernel，进阶到能够独立实现、优化和分析大模型推理中的核心 GPU 算子。

这一阶段重点不是学习更多 CUDA API，而是掌握一套真正的算子优化能力：

1. 能够根据数学公式实现 GPU 算子。
2. 能够从计算、访存、并行度三个角度分析性能。
3. 能够使用 Shared Memory、Register、Warp、Tensor Core 优化算子。
4. 能够使用 CUDA 和 Triton 实现核心算子。
5. 能够通过 Benchmark 和 Profiling 验证优化效果。

**第二阶段知识结构**：

| 编号 | 学习内容 | 优先级 | 主要编程工具 |
| --- | --- | --- | --- |
| 2.1 | GPU 算子基础 | 最高 | Python、CUDA |
| 2.2 | GEMM / MatMul 优化 | 最高 | CUDA、Triton |
| 2.3 | Softmax 优化 | 最高 | CUDA、Triton |
| 2.4 | RMSNorm / LayerNorm 优化 | 最高 | CUDA、Triton |
| 2.5 | Attention 优化 | 最高 | PyTorch、Triton |
| 2.6 | MoE 算子优化 | 高 | PyTorch、Triton |
| 2.7 | Triton 编程 | 最高 | Triton |
| 2.8 | 综合实战项目 | 最高 | CUDA、Triton、PyTorch |

**建议学习顺序**：

```text
2.1 → 2.2 → 2.3 → 2.4 → 2.7 → 2.5 → 2.6 → 2.8
```

原因是 GEMM、Softmax、RMSNorm 能帮助建立基本的算子优化思维，Triton 则是后续实现和优化 Attention、MoE 等算子的主要工具之一。

### 2.1 GPU 算子基础

> 必须掌握

**学习目标**：能够判断一个 GPU 算子的性能瓶颈，知道应该优化计算量、显存访问还是 Kernel 调度开销。

这一节是后面所有算子优化的理论基础。

#### 2.1.1 FLOPs 与 FLOPS

首先要区分两个概念：

- **FLOPs**：Floating Point Operations，浮点运算次数。
- **FLOPS**：Floating Point Operations Per Second，每秒浮点运算次数。

例如矩阵乘法：

```text
C[M×N] = A[M×K] × B[K×N]
```

每个输出元素需要：

- K 次乘法。
- K-1 次加法。

通常使用乘加算 2 FLOPs 的约定：

```text
FLOPs ≈ 2MNK
```

**代码实验**：计算 GEMM 的 FLOPs。

> **文件**：`gpu-operator-optimization/01_basic/flops.py` ｜ **运行**：`python 01_basic/flops.py`

```python
def calculate_flops(M, N, K):
    return 2 * M * N * K

M = 4096
N = 4096
K = 4096

flops = calculate_flops(M, N, K)

print(f"FLOPs: {flops:.3e}")
print(f"TFLOPs: {flops / 1e12:.3f}")
```

输出：

```text
FLOPs: 1.374e+11
TFLOPs: 0.137
```

再假设 GPU 执行这个矩阵乘法用了 2ms：

> **文件**：并入 `gpu-operator-optimization/01_basic/flops.py` ｜ **运行**：`python 01_basic/flops.py`

```python
execution_time = 0.002

tflops = flops / execution_time / 1e12

print(f"Performance: {tflops:.2f} TFLOPS")
```

**必须掌握**：

- 如何计算 GEMM 的 FLOPs。
- 为什么 FLOPs 越高不代表执行越快。
- FP32、FP16、BF16 的计算吞吐量有什么区别。
- Tensor Core 为什么能提升矩阵计算吞吐。

#### 2.1.2 Arithmetic Intensity（算术强度）

算术强度是 GPU 算子优化最重要的指标之一。

定义：

```text
AI = FLOPs / Memory Bytes
```

表示每从内存中读取或写入一个 Byte，需要完成多少次浮点运算。

例如 Vector Add：

```text
C[i] = A[i] + B[i]
```

每个元素：

- 读取 A：4 Bytes。
- 读取 B：4 Bytes。
- 写入 C：4 Bytes。
- 执行 1 次加法。

因此：

```text
AI = 1 / 12 ≈ 0.083
```

这是典型的低算术强度算子。

**代码实验**：计算不同算子的算术强度。

> **文件**：`gpu-operator-optimization/01_basic/arithmetic_intensity.py` ｜ **运行**：`python 01_basic/arithmetic_intensity.py`

```python
def arithmetic_intensity(flops, memory_bytes):
    return flops / memory_bytes

# FP32 Vector Add
N = 1024 * 1024

vector_flops = N
vector_bytes = N * 4 * 3

# FP32 GEMM
M = N = K = 1024

gemm_flops = 2 * M * N * K

gemm_bytes = (
    M * K * 4 +
    K * N * 4 +
    M * N * 4
)

print("Vector Add AI:",
      arithmetic_intensity(vector_flops, vector_bytes))

print("GEMM AI:",
      arithmetic_intensity(gemm_flops, gemm_bytes))
```

**需要理解**：

- Vector Add 为什么容易受到显存带宽限制？
- GEMM 为什么能够充分利用 Tensor Core？
- 为什么小矩阵 GEMM 可能无法发挥 GPU 的计算能力？

#### 2.1.3 Memory Bandwidth

显存带宽表示 GPU 每秒能够从显存读取或写入多少数据。

计算公式：

```text
BW = Memory Bytes / Time
```

**代码实验**：

> **文件**：`gpu-operator-optimization/01_basic/bandwidth.py` ｜ **运行**：`python 01_basic/bandwidth.py`（分别测 1M/16M/64M）

```python
import torch

N = 64 * 1024 * 1024

a = torch.randn(N, device="cuda")
b = torch.randn(N, device="cuda")

torch.cuda.synchronize()

start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)

start.record()

c = a + b

end.record()
torch.cuda.synchronize()

ms = start.elapsed_time(end)

memory_bytes = N * 4 * 3

bandwidth = memory_bytes / (ms / 1000) / 1e9

print(f"Time: {ms:.3f} ms")
print(f"Bandwidth: {bandwidth:.2f} GB/s")
```

**实验要求**：

1. 分别测试 1M、16M、64M 元素。
2. 记录执行时间。
3. 计算有效显存带宽。
4. 与 GPU 的理论显存带宽进行比较。

**注意**：这个实验统计的是算子估算的数据读写量，不一定等于实际 HBM 流量，因为缓存可能影响真实流量。

#### 2.1.4 Compute Bound 与 Memory Bound

这是算子性能分析必须掌握的两个概念。

**Compute Bound：计算受限**

特点：

- GPU 计算单元已经比较充分地工作。
- 显存带宽还有余量。
- 继续减少访存不一定有明显收益。

优化方向：

- 使用 Tensor Core。
- 提高矩阵计算并行度。
- 使用更合适的数据精度。
- 优化 Tile Size。
- 提高计算单元利用率。

**Memory Bound：访存受限**

特点：

- 数据搬运消耗了大量时间。
- 计算单元可能在等待数据。
- 增加计算单元数量不一定有效。

优化方向：

- 减少 Global Memory 访问。
- 使用 Shared Memory。
- 提高 Memory Coalescing。
- 使用 Kernel Fusion。
- 提高数据复用率。

**代码实验**：对比两个不同类型的算子。

> **文件**：`gpu-operator-optimization/01_basic/bound_compare.py` ｜ **运行**：`python 01_basic/bound_compare.py`，再用 `ncu --set full python 01_basic/bound_compare.py` 判断瓶颈

```python
import torch

N = 64 * 1024 * 1024

a = torch.randn(N, device="cuda")
b = torch.randn(N, device="cuda")

# Memory-bound 候选算子
def memory_bound():
    return a + b

# Compute-heavy 候选算子
def compute_heavy():
    x = a
    for _ in range(100):
        x = x * 1.0001 + b * 0.0001
    return x
```

分别测试两个算子的耗时，并使用 Nsight Compute 分析：

- DRAM Throughput。
- SM Throughput。
- Tensor Core 使用情况。
- Memory Pipeline。
- Kernel 执行时间。

**不要仅凭 GPU Utilization 判断算子属于哪种瓶颈。**

#### 2.1.5 Kernel Launch Overhead

GPU Kernel 的启动需要 CPU 侧进行调度。

当 Kernel 很小时，启动开销可能占据执行时间的大部分。

例如：

> **文件**：并入 `gpu-operator-optimization/01_basic/launch_overhead.py`（下面两个片段合并保存）

```python
import torch

x = torch.randn(1024, device="cuda")

def small_kernel():
    y = x + 1
    return y
```

假设需要执行 100 次：

> **文件**：并入 `gpu-operator-optimization/01_basic/launch_overhead.py` ｜ **运行**：`python 01_basic/launch_overhead.py`

```python
def run_many():
    for _ in range(100):
        y = x + 1

    return y
```

对比：

> **文件**：并入 `gpu-operator-optimization/01_basic/launch_overhead.py` ｜ **运行**：`python 01_basic/launch_overhead.py`

```python
def run_fused():
    y = x + 100
    return y
```

虽然这两个程序不具备完全相同的浮点运算路径，但可以用来初步理解操作合并减少调度次数的效果。

后续需要进一步使用 CUDA Kernel 实现真正等价的计算，比较：

- 多 Kernel 版本。
- 融合 Kernel 版本。
- CUDA Graph 版本。

#### 2.1.6 Tiling / Blocking

Tiling 是 GPU 算子优化最核心的思想之一。

例如矩阵乘法：

```text
C = A × B
```

不直接一次性处理整个矩阵，而是将矩阵划分成小块。

例如：

```text
A: M × K
B: K × N
C: M × N

Tile_M = 32
Tile_N = 32
Tile_K = 32
```

每次只加载：

```text
A_tile: 32 × 32
B_tile: 32 × 32
```

在 Shared Memory 中重复使用数据，减少 Global Memory 访问。

**需要掌握**：

- Tile Size。
- Block Size。
- Data Reuse。
- Shared Memory Tiling。
- Register Blocking。
- Tile Size 对 Occupancy 的影响。

#### 2.1.7 Operator Fusion

算子融合是大模型推理优化的重要技术。

例如：

```python
y = x + residual
z = torch.nn.functional.relu(y)
```

可能产生两个独立 Kernel：

```text
Kernel 1：Add
Kernel 2：ReLU
```

融合后：

```text
Kernel 1：Add + ReLU
```

**代码实验**：

先使用 PyTorch 实现：

> **文件**：并入 `gpu-operator-optimization/01_basic/operator_fusion.py`（PyTorch 基线，与下文 Triton kernel 合并保存）

```python
def unfused(x, residual):
    y = x + residual
    return torch.relu(y)
```

再使用 Triton 实现融合版本：

> **文件**：`gpu-operator-optimization/01_basic/operator_fusion.py`（Triton 片段：需按 1.6「通用运行模板」补启动包装） ｜ **运行**：`python 01_basic/operator_fusion.py`

```python
import torch
import triton
import triton.language as tl

@triton.jit
def add_relu_kernel(
    X, R, Y,
    N: tl.constexpr,
    BLOCK: tl.constexpr
):
    pid = tl.program_id(0)

    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N

    x = tl.load(X + offsets, mask, 0)
    r = tl.load(R + offsets, mask, 0)

    y = tl.maximum(x + r, 0.0)

    tl.store(Y + offsets, y, mask)
```

**需要对比**：

- Kernel 数量。
- 显存读写量。
- 执行时间。
- 数值一致性。

#### 2.1.8 Roofline Model

> 本节最重要

Roofline Model 用来估算 GPU 算子的理论性能上限。

公式：

```text
Performance = min(PeakCompute, AI × PeakBW)
```

其中：

- PeakCompute：GPU 峰值计算能力。
- AI：算术强度。
- PeakBW：GPU 峰值显存带宽。

**代码实验**：自己实现 Roofline 计算器。

> **文件**：`gpu-operator-optimization/01_basic/roofline.py` ｜ **运行**：`python 01_basic/roofline.py`（示例参数，替换为自己 GPU 的峰值规格）

```python
def roofline(ai, peak_tflops, peak_bw):
    memory_limit = ai * peak_bw

    performance = min(
        peak_tflops,
        memory_limit
    )

    bottleneck = (
        "Compute Bound"
        if peak_tflops <= memory_limit
        else "Memory Bound"
    )

    return performance, bottleneck

peak_tflops = 100
peak_bw = 3000

for ai in [0.1, 1, 10, 50, 100]:
    perf, bottleneck = roofline(
        ai,
        peak_tflops,
        peak_bw
    )

    print(ai, perf, bottleneck)
```

**注意**：这里使用的是示例硬件参数，不代表你自己的 GPU 的实际峰值性能，请替换为你所用 GPU 的规格。

#### 2.1 验收标准

- 能够计算 FLOPs、FLOPS、Arithmetic Intensity。
- 能够计算有效显存带宽。
- 能够判断算子是 Compute Bound 还是 Memory Bound。
- 能够解释 Tiling 和 Operator Fusion 的作用。
- 能够独立实现 Roofline 计算器。
- 能够根据 Roofline 判断一个算子的主要优化方向。

### 2.2 GEMM / MatMul 优化

> 最高优先级

**学习目标**：掌握 GPU 上矩阵乘法的优化方法，理解 Tensor Core、Shared Memory、Register Blocking 和 CUTLASS。

GEMM 是 Transformer 中最重要的算子之一。

例如：

- Attention 中的 QKV 投影。
- FFN 中的矩阵乘法。
- Output Projection。
- MoE Expert Linear。

#### 2.2.1 矩阵乘法数学原理

核心公式：

```text
C[M×N] = A[M×K] × B[K×N]
```

展开：

```text
C[i][j] = Σ (A[i][k] × B[k][j])，k = 0 … K-1
```

**代码实验**：CPU 实现 GEMM。

> **文件**：`gpu-operator-optimization/02_gemm/cpu_gemm.py` ｜ **运行**：`python 02_gemm/cpu_gemm.py`

```python
import torch

M, N, K = 128, 128, 128

A = torch.randn(M, K)
B = torch.randn(K, N)

C = torch.zeros(M, N)

for i in range(M):
    for j in range(N):
        for k in range(K):
            C[i, j] += A[i, k] * B[k, j]

print(torch.allclose(C, A @ B, atol=1e-4))
```

**需要理解**：

- M、N、K 分别代表什么。
- 为什么计算量是 2MNK。
- 矩阵存储方式 Row Major 和 Column Major。
- 为什么矩阵乘法适合 GPU 并行计算。

#### 2.2.2 Naive GEMM

最基础的 CUDA 实现：

> **文件**：`gpu-operator-optimization/02_gemm/naive_gemm.cu`（片段：需补 main） ｜ **运行**：按 1.6「通用运行模板」补全后编译运行

```cpp
__global__ void naive_gemm(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K
) {
    int row = blockIdx.y * blockDim.y
            + threadIdx.y;

    int col = blockIdx.x * blockDim.x
            + threadIdx.x;

    if (row < M && col < N) {

        float sum = 0.0f;

        for (int k = 0; k < K; k++) {
            sum += A[row * K + k]
                 * B[k * N + col];
        }

        C[row * N + col] = sum;
    }
}
```

每个线程负责一个输出元素。

**需要研究的问题**：

1. 每个线程需要读取多少次 A？
2. 每个线程需要读取多少次 B？
3. 为什么存在重复访存？
4. 为什么不能充分利用 Shared Memory？
5. 为什么这个版本通常远不如高性能 GEMM？

#### 2.2.3 Shared Memory Tiled GEMM

这是 GEMM 优化的第一步。

核心思想：将 A 和 B 分块加载到 Shared Memory。

> **文件**：`gpu-operator-optimization/02_gemm/tiled_gemm.cu`（片段：需补 main；TILE=16） ｜ **运行**：按 1.6「通用运行模板」补全后编译运行

```cpp
#define TILE 16

__global__ void tiled_gemm(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K
) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    float sum = 0.0f;

    for (int t = 0; t < (K + TILE - 1) / TILE; t++) {

        int a_col = t * TILE + threadIdx.x;
        int b_row = t * TILE + threadIdx.y;

        As[threadIdx.y][threadIdx.x] =
            (row < M && a_col < K)
            ? A[row * K + a_col]
            : 0.0f;

        Bs[threadIdx.y][threadIdx.x] =
            (b_row < K && col < N)
            ? B[b_row * N + col]
            : 0.0f;

        __syncthreads();

        for (int k = 0; k < TILE; k++) {
            sum += As[threadIdx.y][k]
                 * Bs[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}
```

**重点理解**：

- 为什么需要两个 Shared Memory 数组？
- 为什么需要两次 `__syncthreads()`？
- 为什么能够减少 Global Memory 访问？
- Tile Size 为什么会影响性能？

#### 2.2.4 Register Blocking

进一步优化：不是每个线程只计算一个输出元素，而是让一个线程计算多个输出元素。

例如一个线程计算：

```text
C[0,0]
C[0,1]
C[1,0]
C[1,1]
```

通过 Register 保存中间计算结果。

**学习内容**：

- Register Blocking。
- Thread Tile。
- Accumulator。
- Register Pressure。
- Register Spill。
- Occupancy。

**实验任务**：实现两个版本。

```text
版本 A：每个线程计算 1 个输出元素。
版本 B：每个线程计算 4 个输出元素。
```

**比较**：

- 执行时间。
- 寄存器使用量。
- Occupancy。
- Spill 情况。

#### 2.2.5 Memory Coalescing

研究 Warp 内相邻线程访问的内存地址。

例如：

```cpp
int row = blockIdx.y * blockDim.y + threadIdx.y;
int col = blockIdx.x * blockDim.x + threadIdx.x;

float value = A[row * N + col];
```

相邻线程沿着连续列访问，可以更容易实现合并访存。

**重点掌握**：

- Global Memory Coalescing。
- Stride。
- 内存对齐。
- Vectorized Load。
- Vectorized Store。

#### 2.2.6 Tensor Core

> 必须掌握

Tensor Core 是 NVIDIA GPU 专门用于矩阵乘加的计算单元。

**重点学习**：

- CUDA Core 和 Tensor Core 的区别。
- MMA（Matrix Multiply Accumulate）。
- WMMA。
- Warp-level Matrix Multiply。
- FP16。
- BF16。
- TF32。
- FP8。
- Accumulator Precision。

核心操作：

```text
D = A × B + C
```

需要理解 Tensor Core 为什么能够比普通 CUDA Core 更高效地执行矩阵乘法。

**实验**：使用 PyTorch 调用 Tensor Core 路径。

> **文件**：`gpu-operator-optimization/02_gemm/pytorch_matmul.py`（与下文 BF16 片段合并保存） ｜ **运行**：`python 02_gemm/pytorch_matmul.py`

```python
import torch

torch.backends.cuda.matmul.allow_tf32 = True

A = torch.randn(
    2048, 2048,
    device="cuda",
    dtype=torch.float16
)

B = torch.randn(
    2048, 2048,
    device="cuda",
    dtype=torch.float16
)

C = A @ B

torch.cuda.synchronize()

print(C.shape)
```

再使用：

> **文件**：并入 `gpu-operator-optimization/02_gemm/pytorch_matmul.py` ｜ **运行**：`python 02_gemm/pytorch_matmul.py`

```python
A = A.to(torch.bfloat16)
B = B.to(torch.bfloat16)

C = A @ B
```

比较 FP16、BF16 和 FP32 的：

- 运行时间。
- 数值误差。
- 显存占用。
- 实际计算吞吐。

#### 2.2.7 FP16 / BF16 / FP8

必须理解不同精度的数据表示。

| 精度 | 特点 | 主要关注点 |
| --- | --- | --- |
| FP32 | 精度较高 | 通用计算 |
| TF32 | NVIDIA Tensor Core 计算模式 | 精度与性能折中 |
| FP16 | 半精度浮点 | 动态范围较小 |
| BF16 | 较宽指数范围 | 适合大模型 |
| FP8 | 更低精度 | 需要量化与缩放管理 |

**实验**：

> **文件**：`gpu-operator-optimization/02_gemm/dtype_compare.py` ｜ **运行**：`python 02_gemm/dtype_compare.py`

```python
import torch

x = torch.randn(1024, 1024, device="cuda")

for dtype in [
    torch.float32,
    torch.float16,
    torch.bfloat16
]:
    a = x.to(dtype)

    result = a @ a.T

    print(dtype, result.dtype)
```

**注意**：FP8 需要进一步了解硬件架构、CUDA 版本以及框架对 FP8 GEMM 的支持情况，不能仅仅通过修改 dtype 就认为已经实现高性能 FP8 计算。

#### 2.2.8 CUTLASS 基础

CUTLASS 官方仓库：NVIDIA CUTLASS GitHub。

**重点阅读**：

```text
include/cutlass/
include/cutlass/gemm/
include/cutlass/arch/
include/cutlass/layout/
examples/
```

**重点掌握**：

- GEMM API。
- Threadblock Tile。
- Warp Tile。
- Instruction Tile。
- Epilogue。
- Tensor Core MMA。
- Pipeline。

建议先运行 CUTLASS 提供的 GEMM 示例，再修改 Tile 配置，观察性能变化。

#### 2.2 阶段实验

| 实验 | 实现方式 |
| --- | --- |
| 实验 1 | CPU Naive GEMM |
| 实验 2 | CUDA Naive GEMM |
| 实验 3 | CUDA Shared Memory GEMM |
| 实验 4 | Register Blocking GEMM |
| 实验 5 | PyTorch/cuBLAS GEMM |
| 实验 6 | CUTLASS GEMM |

**验收标准**：

- 能够独立编写 Naive GEMM。
- 能够独立编写 Shared Memory Tiled GEMM。
- 理解 Register Blocking。
- 理解 Tensor Core 的计算原理。
- 能够比较 FP16、BF16、FP32。
- 能够计算 GFLOPS / TFLOPS。
- 能够使用 Nsight Compute 分析 GEMM。

### 2.3 Softmax 优化

> 最高优先级

**学习目标**：能够独立实现 GPU Softmax，掌握 Warp Reduction、Block Reduction、Online Softmax 和 Kernel Fusion。

Softmax 是 Transformer Attention 的核心算子。

#### 2.3.1 Softmax 数学原理

公式：

```text
Softmax(x_i) = e^{x_i} / Σ_j e^{x_j}
```

实际工程中必须使用数值稳定版本：

```text
m   = max_i(x_i)
y_i = e^{x_i - m} / Σ_j e^{x_j - m}
```

**为什么需要减去最大值？**

避免指数运算溢出。

**Python 实验**：

> **文件**：`gpu-operator-optimization/03_softmax/pytorch_softmax.py` ｜ **运行**：`python 03_softmax/pytorch_softmax.py`

```python
import torch

x = torch.tensor(
    [1000.0, 1001.0, 1002.0]
)

# 不稳定版本
y1 = torch.exp(x) / torch.exp(x).sum()

# 稳定版本
m = x.max()

e = torch.exp(x - m)

y2 = e / e.sum()

print(y1)
print(y2)
```

#### 2.3.2 Max Reduction

Softmax 第一步是求最大值。

```text
m = max(x_0, x_1, …, x_{N-1})
```

**学习**：

- Sequential Reduction。
- Warp Reduction。
- Block Reduction。
- Shared Memory Reduction。
- Warp Shuffle。

**CUDA 实验**：

> **文件**：`gpu-operator-optimization/03_softmax/max_reduce.cu`（片段：需补 main） ｜ **运行**：按 1.6「通用运行模板」补全后编译运行

```cpp
__global__ void max_reduce(
    const float* input,
    float* output
) {
    __shared__ float cache[256];

    int tid = threadIdx.x;

    cache[tid] = input[tid];

    __syncthreads();

    for (int stride = 128;
         stride > 0;
         stride >>= 1) {

        if (tid < stride) {
            cache[tid] = fmaxf(
                cache[tid],
                cache[tid + stride]
            );
        }

        __syncthreads();
    }

    if (tid == 0) {
        output[0] = cache[0];
    }
}
```

#### 2.3.3 Sum Reduction

Softmax 第二步是求指数之和。

```text
s = Σ_i e^{x_i - m}
```

**实验要求**：

1. 使用 Shared Memory 实现 Sum Reduction。
2. 使用 Warp Shuffle 实现 Sum Reduction。
3. 比较执行耗时。
4. 分析不同数组长度的影响。

#### 2.3.4 Warp Reduction 与 Block Reduction

必须理解两种不同的归约方式。

**Warp Reduction**：在一个 Warp 内完成数据交换和求和。

> **文件**：`gpu-operator-optimization/03_softmax/warp_reduction.cuh`（片段：保存为头文件，供 Softmax/RMSNorm 复用）

```cpp
__device__ float warp_sum(float value) {

    for (int offset = 16;
         offset > 0;
         offset >>= 1) {

        value += __shfl_down_sync(
            0xffffffff,
            value,
            offset
        );
    }

    return value;
}
```

**Block Reduction**：多个 Warp 共同完成一个 Block 的归约。

典型实现：

```text
Thread 局部求和
       |
       v
Warp 内 Reduction
       |
       v
每个 Warp 输出一个结果
       |
       v
Shared Memory
       |
       v
Warp 0 再次 Reduction
       |
       v
Block 最终结果
```

**注意**：上面的 `warp_sum` 示例假设完整 Warp 参与计算，实际工程中需要正确处理参与掩码和不完整 Warp。

#### 2.3.5 CUDA Softmax 实现

先完成一个简单版本：

> **文件**：`gpu-operator-optimization/03_softmax/cuda_softmax.cu`（片段：需补 main；单 Block、N≤256） ｜ **运行**：按 1.6「通用运行模板」补全后编译运行

```cpp
#include <cuda_runtime.h>
#include <math.h>

__global__ void softmax(
    const float* input,
    float* output,
    int N
) {
    __shared__ float cache[256];

    int tid = threadIdx.x;

    float x = tid < N
        ? input[tid]
        : -INFINITY;

    cache[tid] = x;

    __syncthreads();

    // Max Reduction
    for (int stride = 128;
         stride > 0;
         stride >>= 1) {

        if (tid < stride) {
            cache[tid] = fmaxf(
                cache[tid],
                cache[tid + stride]
            );
        }

        __syncthreads();
    }

    float max_value = cache[0];

    float e = tid < N
        ? expf(x - max_value)
        : 0.0f;

    cache[tid] = e;

    __syncthreads();

    // Sum Reduction
    for (int stride = 128;
         stride > 0;
         stride >>= 1) {

        if (tid < stride) {
            cache[tid] += cache[tid + stride];
        }

        __syncthreads();
    }

    float sum = cache[0];

    if (tid < N) {
        output[tid] = e / sum;
    }
}
```

这是教学版本，要求一个 Block、256 个线程，N 不超过 256。后续需要扩展到任意长度、多行矩阵以及不同数据类型。

#### 2.3.6 Online Softmax

这是 FlashAttention 的核心基础。

传统 Softmax：

```text
读取全部数据
   ↓
计算最大值
   ↓
计算指数
   ↓
计算指数和
   ↓
计算输出
```

Online Softmax 则可以在分块读取数据时，动态维护最大值和归一化因子。

维护两个变量：

- `m`：当前最大值。
- `l`：当前指数和。

当加入一个新数据块时：

```text
m' = max(m, m_b)
l' = e^{m - m'} × l + e^{m_b - m'} × l_b
```

其中：

```text
l_b = Σ_{x ∈ block} e^{x - m_b}
```

**Python 实验**：

> **文件**：`gpu-operator-optimization/03_softmax/online_softmax.py` ｜ **运行**：`python 03_softmax/online_softmax.py`（与 torch.logsumexp 对比）

```python
import torch

def online_softmax(x, block_size=128):
    m = torch.tensor(
        float("-inf"),
        device=x.device
    )

    l = torch.tensor(
        0.0,
        device=x.device
    )

    for block in x.split(block_size):
        mb = block.max()

        lb = torch.exp(block - mb).sum()

        new_m = torch.maximum(m, mb)

        l = (
            torch.exp(m - new_m) * l
            + torch.exp(mb - new_m) * lb
        )

        m = new_m

    return m + torch.log(l)

x = torch.randn(4096, device="cuda")

print(online_softmax(x))
print(torch.logsumexp(x, dim=0))
```

这里计算的是 LogSumExp，而不是直接输出完整 Softmax。下一步需要把分块归一化因子用于输出计算。

#### 2.3.7 Softmax Fusion

研究以下融合方式：

```text
Scale + Mask + Softmax
```

以及：

```text
Attention Score + Mask + Softmax
```

目标是减少：

- Kernel Launch。
- 中间 Tensor。
- Global Memory 读写。

#### 2.3 验收标准

- 能够解释 Softmax 的数学原理。
- 能够实现数值稳定的 CUDA Softmax。
- 能够实现 Warp Reduction。
- 能够实现 Block Reduction。
- 理解 Online Softmax。
- 能够对比 CUDA、PyTorch、Triton Softmax。
- 能够解释 Softmax 在 FlashAttention 中的作用。

### 2.4 RMSNorm / LayerNorm 优化

> 最高优先级

**学习目标**：掌握 Transformer 中归一化算子的数学原理，能够使用 CUDA / Triton 实现 RMSNorm、LayerNorm，并进行算子融合。

这两个算子在大模型每一层中都会频繁出现。

#### 2.4.1 LayerNorm 数学原理

LayerNorm 的计算过程：

第一步：计算均值。

```text
μ = (1/N) × Σ_{i=1..N} x_i
```

第二步：计算方差。

```text
σ² = (1/N) × Σ_{i=1..N} (x_i - μ)²
```

第三步：归一化。

```text
x̂_i = (x_i - μ) / √(σ² + ε)
```

第四步：缩放和偏移。

```text
y_i = γ_i × x̂_i + β_i
```

其中：

- γ：可学习的缩放参数。
- β：可学习的偏移参数。
- ε：防止除零。

**Python 实验**：手动实现 LayerNorm。

> **文件**：`gpu-operator-optimization/04_rmsnorm/pytorch_layernorm.py` ｜ **运行**：`python 04_rmsnorm/pytorch_layernorm.py`

```python
import torch

def my_layer_norm(x, gamma, beta, eps=1e-5):

    mean = x.mean(dim=-1, keepdim=True)

    var = x.var(
        dim=-1,
        keepdim=True,
        unbiased=False
    )

    x_norm = (x - mean) / torch.sqrt(var + eps)

    return x_norm * gamma + beta

x = torch.randn(32, 4096, device="cuda")

gamma = torch.ones(4096, device="cuda")
beta = torch.zeros(4096, device="cuda")

y = my_layer_norm(x, gamma, beta)

ref = torch.nn.functional.layer_norm(
    x,
    (4096,),
    gamma,
    beta
)

print("Max Error:", (y - ref).abs().max().item())
```

**需要理解**：

- 为什么需要 Mean？
- 为什么需要 Variance？
- 为什么需要 Epsilon？
- 为什么 Gamma 和 Beta 是可学习参数？
- 为什么归一化维度通常是 Hidden Size？

#### 2.4.2 RMSNorm 数学原理

RMSNorm 是大模型中非常常见的归一化方式。

公式：

```text
RMS(x) = √( (1/N) × Σ_i x_i² + ε )
```

归一化：

```text
y_i = x_i / RMS(x) × γ_i
```

与 LayerNorm 相比，RMSNorm 不需要计算均值，也不需要计算方差。

**Python 实验**：

> **文件**：`gpu-operator-optimization/04_rmsnorm/pytorch_rmsnorm.py` ｜ **运行**：`python 04_rmsnorm/pytorch_rmsnorm.py`

```python
import torch

def my_rms_norm(x, weight, eps=1e-6):

    rms = torch.sqrt(
        x.pow(2).mean(
            dim=-1,
            keepdim=True
        ) + eps
    )

    return x / rms * weight

x = torch.randn(32, 4096, device="cuda")

weight = torch.ones(4096, device="cuda")

y = my_rms_norm(x, weight)

print(y.shape)
```

**需要理解**：

- RMSNorm 和 LayerNorm 的计算区别。
- RMSNorm 为什么减少了计算量。
- 为什么 RMSNorm 适合大模型。
- FP16/BF16 输入时为什么需要考虑 FP32 累加。

#### 2.4.3 Reduction 优化

RMSNorm 的核心计算：

```text
s = Σ_i x_i²
r = 1 / √(s/N + ε)
```

这是一个典型的 Reduction 操作。

**学习**：

- Thread 局部累加。
- Warp Reduction。
- Block Reduction。
- Shared Memory。
- Warp Shuffle。
- FP32 Accumulation。

**CUDA 代码实验**：实现 RMSNorm 核心 Reduction。

> **文件**：`gpu-operator-optimization/04_rmsnorm/cuda_rmsnorm.cu`（片段：需补 main；N=256 单 Block） ｜ **运行**：按 1.6「通用运行模板」补全后编译运行

```cpp
__global__ void rms_norm(
    const float* X,
    const float* W,
    float* Y,
    int N
) {
    __shared__ float cache[256];

    int tid = threadIdx.x;

    float value = X[tid];

    float square = value * value;

    cache[tid] = square;

    __syncthreads();

    for (int stride = 128;
         stride > 0;
         stride >>= 1) {

        if (tid < stride) {
            cache[tid] += cache[tid + stride];
        }

        __syncthreads();
    }

    float mean_square = cache[0] / N;

    float inv_rms = rsqrtf(mean_square + 1e-6f);

    Y[tid] = value * inv_rms * W[tid];
}
```

这是一个简化教学版本，假设 N=256，使用一个 Block。

需要进一步实现任意 Hidden Size、多行输入和 FP16/BF16 数据类型。

#### 2.4.4 Warp Shuffle

研究如何使用 `__shfl_down_sync()` 代替部分 Shared Memory Reduction。

**实验**：实现两个版本。

```text
版本 A：Shared Memory Reduction
版本 B：Warp Shuffle Reduction
```

**对比**：

- Kernel 执行时间。
- Shared Memory 使用量。
- 同步次数。
- 寄存器使用量。

#### 2.4.5 向量化访存

**学习**：

- `float2` / `float4`
- `Half2`
- Vectorized Load
- Vectorized Store
- Memory Alignment

例如：

> **文件**：并入 `gpu-operator-optimization/04_rmsnorm/cuda_rmsnorm.cu` 的向量化版本（注意对齐与尾部处理）

```cpp
float4 value =
    reinterpret_cast<const float4*>(input)[idx];
```

一次加载四个 FP32 元素。

**需要注意**：

- 地址必须满足对应的对齐要求。
- 数据长度需要处理尾部。
- 向量化不一定总能提升性能，需要实测。

#### 2.4.6 Kernel Fusion

这是本节最重要的优化内容。

例如 Transformer 中：

```text
Residual Add
     ↓
RMSNorm
     ↓
Linear
```

可以尝试：

```text
Residual Add + RMSNorm
```

**PyTorch 基础版本**：

> **文件**：`gpu-operator-optimization/04_rmsnorm/fused_rmsnorm.py`（PyTorch 基线） ｜ **运行**：`python 04_rmsnorm/fused_rmsnorm.py`

```python
def residual_rmsnorm(x, residual, weight, eps=1e-6):

    x = x + residual

    rms = torch.rsqrt(
        x.pow(2).mean(
            dim=-1,
            keepdim=True
        ) + eps
    )

    return x * rms * weight
```

目标是将：

```text
Add Kernel
RMSNorm Kernel
```

合并为：

```text
Add + RMSNorm Kernel
```

#### 2.4 验收标准

- 能够独立实现 RMSNorm。
- 能够独立实现 LayerNorm。
- 能够实现 Warp Reduction。
- 理解向量化访存。
- 能够实现 Residual Add + RMSNorm 融合。
- 能够比较融合前后的 Kernel 数量、访存量和耗时。

### 2.5 Attention 优化

> 最高优先级

**学习目标**：理解 Transformer Attention 的计算过程，掌握 FlashAttention、Online Softmax、Tiling、KV Cache 和 PagedAttention 的基本原理。

这是整个 GPU 算子优化阶段最重要的业务相关内容。

#### 2.5.1 Self-Attention

首先理解标准 Attention：

```text
Attention(Q, K, V) = Softmax( QK^T / √d_k ) × V
```

其中：

- Q：Query。
- K：Key。
- V：Value。
- `d_k`：Key 的维度。

计算过程：

```text
Q × K^T
   ↓
Scale
   ↓
Mask
   ↓
Softmax
   ↓
× V
   ↓
Output
```

**Python 实验**：手动实现 Attention。

> **文件**：`gpu-operator-optimization/05_attention/naive_attention.py`（下文 Causal Mask 片段并入此文件） ｜ **运行**：`python 05_attention/naive_attention.py`

```python
import torch
import math

B = 2
H = 8
S = 128
D = 64

Q = torch.randn(B, H, S, D, device="cuda")
K = torch.randn(B, H, S, D, device="cuda")
V = torch.randn(B, H, S, D, device="cuda")

scores = Q @ K.transpose(-2, -1)

scores = scores / math.sqrt(D)

probs = torch.softmax(scores, dim=-1)

output = probs @ V

print(output.shape)
```

输出：

```text
[2, 8, 128, 64]
```

**需要理解**：

- QK 转置矩阵乘法。
- Scaling 的作用。
- Softmax 的作用。
- Attention Score 矩阵的形状。
- Attention 为什么消耗大量显存。

#### 2.5.2 MHA / MQA / GQA

必须掌握三种 Attention 结构：

- **MHA**：Q、K、V 头数相同。
- **MQA**：多个 Q 头共享 KV。
- **GQA**：多个 Q 头共享一组 KV。

| 结构 | Q Heads | KV Heads |
| --- | --- | --- |
| MHA | 32 | 32 |
| MQA | 32 | 1 |
| GQA | 32 | 8 |

**重点理解**：

- 为什么 GQA 可以降低 KV Cache 显存占用？
- 为什么 MQA 可以减少 Decode 阶段 KV 读取量？
- GQA 如何将 Query Head 映射到 KV Head？
- 为什么不同 Attention 结构会影响推理性能？

**代码实验**：

> **文件**：`gpu-operator-optimization/05_attention/gqa_attention.py` ｜ **运行**：`python 05_attention/gqa_attention.py`

```python
import torch

def attention(q, k, v):

    scores = q @ k.transpose(-2, -1)

    scores = scores / (q.shape[-1] ** 0.5)

    probs = torch.softmax(scores, dim=-1)

    return probs @ v

B = 2
S = 128
D = 64

# GQA: 8 个 Query Heads，2 个 KV Heads
q = torch.randn(B, 8, S, D, device="cuda")

k = torch.randn(B, 2, S, D, device="cuda")
v = torch.randn(B, 2, S, D, device="cuda")

# 每 4 个 Query Heads 共用一个 KV Head
k = k.repeat_interleave(4, dim=1)
v = v.repeat_interleave(4, dim=1)

out = attention(q, k, v)

print(out.shape)
```

这是为了理解 GQA 的简单实现，实际高性能实现应该避免无必要的 KV 复制。

#### 2.5.3 Causal Mask

Decoder-only LLM 通常采用因果 Attention。

当前位置只能访问自己和之前的 Token。

例如：

```text
1  0  0  0
1  1  0  0
1  1  1  0
1  1  1  1
```

**代码**：

> **文件**：并入 `gpu-operator-optimization/05_attention/naive_attention.py` ｜ **运行**：`python 05_attention/naive_attention.py`

```python
S = 128

mask = torch.triu(
    torch.ones(S, S, device="cuda"),
    diagonal=1
).bool()

scores = scores.masked_fill(
    mask,
    float("-inf")
)
```

**重点理解**：

- 为什么不能看到未来 Token？
- Causal Mask 如何影响 Attention？
- 如何在 Kernel 中融合 Mask？
- 为什么不一定需要实际生成完整 Mask Tensor？

#### 2.5.4 FlashAttention

> 重点掌握

普通 Attention 的问题：

```text
QK^T
  ↓
生成完整 Attention Score
  ↓
Softmax
  ↓
生成 Attention Probability
  ↓
乘 V
```

中间会产生较大的矩阵。

FlashAttention 的核心思想：通过分块计算和 Online Softmax，避免将完整 Attention 中间矩阵反复写入 HBM。

**重点学习**：

- Tiling。
- Online Softmax。
- Blockwise Attention。
- SRAM / Shared Memory。
- IO-Awareness。
- 减少 HBM 访问。

**建议阅读论文**：

- FlashAttention
- FlashAttention-2
- FlashAttention-3

**重点回答**：

1. FlashAttention 为什么不需要保存完整的 Attention Score？
2. Online Softmax 如何维护归一化因子？
3. 为什么 Tiling 可以降低 HBM 访问？
4. FlashAttention 为什么没有改变 Attention 的数学结果？
5. FlashAttention-2 相比第一代主要优化了什么？
6. FlashAttention-3 如何利用 Hopper 架构的异步执行能力？

#### 2.5.5 Tiled Attention

先自己实现一个分块 Attention。

**学习思路**：

```text
输入 Q、K、V
      |
      v
将 Q 切分为 Query Block
      |
      v
将 K、V 切分为 KV Block
      |
      v
计算 QK^T
      |
      v
更新 Online Softmax
      |
      v
更新输出累加器
      |
      v
处理下一个 KV Block
      |
      v
输出最终 Attention
```

**代码实验**：PyTorch 分块 Attention 原型。

> **文件**：`gpu-operator-optimization/05_attention/tiled_attention.py` ｜ **运行**：`python 05_attention/tiled_attention.py`

```python
import torch
import math

def tiled_attention(q, k, v, block_size=128):

    B, H, S, D = q.shape

    outputs = []

    for start in range(0, S, block_size):

        end = min(start + block_size, S)

        q_block = q[:, :, start:end, :]

        scores = (
            q_block @ k.transpose(-2, -1)
        ) / math.sqrt(D)

        probs = torch.softmax(scores, dim=-1)

        out = probs @ v

        outputs.append(out)

    return torch.cat(outputs, dim=2)
```

这个版本只是对 Query 维度分块，并没有实现 FlashAttention 的 KV 分块和 Online Softmax。下一步应将 KV 维度也分块，并维护每个 Query Block 的在线归一化状态。

#### 2.5.6 KV Cache

**学习内容**：

- KV Cache 的数据结构。
- KV Cache 的显存占用计算。
- MHA / MQA / GQA 对 KV Cache 的影响。
- Prefill 阶段如何建立 KV Cache。
- Decode 阶段如何追加 KV Cache。
- KV Cache 读取带宽。

**代码实验**：计算 KV Cache 大小。

> **文件**：`gpu-operator-optimization/05_attention/kv_cache_size.py` ｜ **运行**：`python 05_attention/kv_cache_size.py`

```python
def kv_cache_size(
    batch,
    seq_len,
    num_layers,
    num_kv_heads,
    head_dim,
    bytes_per_element=2
):
    return (
        2 *
        batch *
        seq_len *
        num_layers *
        num_kv_heads *
        head_dim *
        bytes_per_element
    )

size = kv_cache_size(
    batch=8,
    seq_len=8192,
    num_layers=32,
    num_kv_heads=8,
    head_dim=128
)

print("KV Cache GB:", size / 1024**3)
```

**重点理解**：

- 为什么 Decode 阶段需要不断读取 KV Cache？
- 为什么长上下文会增加显存压力？
- 为什么 KV Cache 会影响并发请求数量？
- 为什么 GQA 可以节省 KV Cache？

#### 2.5.7 PagedAttention

**重点学习**：

- KV Cache Block。
- Logical Block。
- Physical Block。
- Block Table。
- Block Allocation。
- Block Sharing。
- Memory Fragmentation。

**建议阅读**：*Efficient Memory Management for Large Language Model Serving with PagedAttention*（vLLM 论文）。

**代码实验**：模拟 Block Table。

> **文件**：`gpu-operator-optimization/05_attention/block_table.py` ｜ **运行**：`python 05_attention/block_table.py`

```python
BLOCK_SIZE = 16

def get_block_table(seq_len):

    num_blocks = (
        seq_len + BLOCK_SIZE - 1
    ) // BLOCK_SIZE

    return list(range(num_blocks))

for seq_len in [10, 16, 20, 32, 50]:

    table = get_block_table(seq_len)

    print(seq_len, table)
```

**进一步扩展**：

- 多个请求共享 Block Pool。
- 请求结束后释放 Block。
- 动态追加 Token。
- 统计内部碎片。

#### 2.5 验收标准

- 能够独立实现标准 Attention。
- 理解 MHA、MQA、GQA。
- 理解 Causal Mask。
- 理解 FlashAttention 的核心算法。
- 理解 Online Softmax 与 Tiling。
- 能够计算 KV Cache 占用。
- 理解 PagedAttention 的 Block Table。
- 能够分析 Prefill 和 Decode 的算子差异。

### 2.6 MoE 算子优化

> 高优先级

**学习目标**：理解 MoE 的计算流程，掌握 Router、TopK、Token Dispatch、Expert GEMM 和 Grouped GEMM。

MoE 是当前很多大模型采用的重要架构。

例如：

- Qwen 系列 MoE 模型。
- DeepSeek 系列 MoE 模型。
- Mixtral 系列 MoE 模型。

MoE 的主要挑战是：专家计算具有动态路由特征，Token 分布不均匀，容易造成 GPU 计算资源利用率不高。

#### 2.6.1 MoE 基础原理

普通 Dense FFN：

```text
Token
  |
  v
Linear 1
  |
  v
Activation
  |
  v
Linear 2
  |
  v
Output
```

MoE FFN：

```text
             Token
               |
               v
             Router
               |
               v
              TopK
               |
       +-------+-------+
       |       |       |
       v       v       v
    Expert 1 Expert 2 Expert 3
       |       |       |
       +-------+-------+
               |
               v
          Weighted Sum
               |
               v
             Output
```

**重点理解**：

- Dense FFN。
- Sparse MoE。
- Router。
- Expert。
- TopK。
- Routing Weight。
- Expert Capacity。

#### 2.6.2 Router

Router 的作用是为每个 Token 选择专家。

公式：

```text
G(x) = Softmax(x × W_g)
```

其中：

- x：输入 Token。
- `W_g`：Router 权重。
- G(x)：专家分配概率。

**Python 实验**：

> **文件**：`gpu-operator-optimization/06_moe/router.py` ｜ **运行**：`python 06_moe/router.py`

```python
import torch

num_tokens = 16
hidden_size = 128
num_experts = 8

x = torch.randn(
    num_tokens,
    hidden_size
)

router = torch.nn.Linear(
    hidden_size,
    num_experts
)

logits = router(x)

probs = torch.softmax(logits, dim=-1)

print(probs.shape)
```

#### 2.6.3 TopK

选择概率最大的 K 个专家。

> **文件**：`gpu-operator-optimization/06_moe/topk.py`（片段：可与 router.py 合并） ｜ **运行**：`python 06_moe/topk.py`

```python
topk_values, topk_indices = torch.topk(
    probs,
    k=2,
    dim=-1
)

print(topk_indices)
print(topk_values)
```

**重点理解**：

- 为什么使用 TopK？
- TopK 如何影响稀疏计算？
- TopK 对 Token 分布有什么影响？
- 如何处理路由权重？

#### 2.6.4 Token Dispatch

这是 MoE 优化的关键步骤。

不同 Token 会被分配到不同 Expert。

例如：

```text
Token 0 → Expert 1
Token 1 → Expert 2
Token 2 → Expert 1
Token 3 → Expert 3
Token 4 → Expert 2
```

需要将 Token 按照 Expert 分组：

```text
Expert 1:
Token 0
Token 2

Expert 2:
Token 1
Token 4

Expert 3:
Token 3
```

**代码实验**：

> **文件**：`gpu-operator-optimization/06_moe/dispatch.py` ｜ **运行**：`python 06_moe/dispatch.py`

```python
import torch

topk_indices = torch.tensor([
    [0, 1],
    [2, 0],
    [1, 2],
    [0, 2]
])

num_experts = 3

for expert_id in range(num_experts):

    token_ids, topk_slots = torch.where(
        topk_indices == expert_id
    )

    print(
        "Expert:",
        expert_id,
        "Tokens:",
        token_ids.tolist(),
        "Slots:",
        topk_slots.tolist()
    )
```

这里 `topk_slots` 表示该 Token 对应的 TopK 槽位。

**进一步学习**：

- Token Permutation。
- Token Sorting。
- Gather / Scatter。
- Expert Offsets。
- Padding。
- Capacity Factor。

#### 2.6.5 Expert GEMM

每个 Expert 都需要执行 FFN。

例如：

```text
Y = Activation(X × W_1) × W_2
```

但不同 Expert 的 Token 数量不一样。

这就会出现不规则矩阵计算。

例如：

```text
Expert 1: 100 Tokens
Expert 2: 20 Tokens
Expert 3: 5 Tokens
Expert 4: 200 Tokens
```

如果每个 Expert 单独启动 GEMM：

```text
GEMM 1
GEMM 2
GEMM 3
GEMM 4
```

会产生大量小规模 Kernel。

#### 2.6.6 Grouped GEMM

Grouped GEMM 可以将多个不同尺寸的矩阵乘法组织起来统一调度。

**学习内容**：

- Grouped GEMM。
- Batched GEMM。
- Expert Parallel。
- Variable Matrix Shapes。
- Tile Scheduling。
- Load Balancing。

**重点理解**：为什么 MoE 不能简单地把所有 Expert 当成一个普通的大 GEMM？

因为：

- 不同 Expert 的输入 Token 数量不同。
- 不同 Expert 使用不同的权重矩阵。
- Token 路由存在动态性。
- 需要处理不规则矩阵和负载不均衡。

#### 2.6.7 Expert Load Balancing

**学习**：

- Expert Load Imbalance。
- Auxiliary Loss。
- Token Drop。
- Capacity Factor。
- Expert Parallel。
- Dispatch / Combine。

**代码实验**：统计 Expert 负载。

> **文件**：`gpu-operator-optimization/06_moe/load_balance.py` ｜ **运行**：`python 06_moe/load_balance.py`

```python
import torch

num_tokens = 4096
num_experts = 8
top_k = 2

indices = torch.randint(
    0,
    num_experts,
    (num_tokens, top_k)
)

counts = torch.bincount(
    indices.reshape(-1),
    minlength=num_experts
)

print("Expert Token Counts:", counts)

print("Max Load:", counts.max().item())
print("Min Load:", counts.min().item())
```

接着尝试构造不均衡路由，观察 Expert Token 数量分布。

#### 2.6.8 AllToAll

如果 Expert 分布在不同 GPU 上，就需要进行跨 GPU Token 交换。

**重点学习**：

- AllToAll。
- Expert Parallel。
- Token Dispatch。
- Token Combine。
- 通信与计算重叠。

这里先理解 AllToAll 的数据流，具体分布式通信优化在第五阶段深入学习。

#### 2.6 验收标准

- 能够实现 Router 和 TopK。
- 能够完成 Token Dispatch。
- 理解 Expert GEMM。
- 理解 Grouped GEMM。
- 能够统计 Expert 负载分布。
- 理解 MoE 中不规则矩阵造成的 GPU 利用率问题。
- 能够解释 Expert Parallel 和 AllToAll 的作用。

### 2.7 Triton 编程

> 最高优先级

**学习目标**：能够使用 Triton 独立实现常见 GPU 算子，并掌握 Tile、Layout、num_warps、Pipeline 等优化方法。

建议把 Triton 作为这一阶段的重点编程工具。

原因：

1. 相比直接写 CUDA，Triton 更容易快速开发算子。
2. 能够使用 Python 表达 GPU 并行计算。
3. 不需要手动管理所有 CUDA 线程细节。
4. 在大模型算子开发中具有很强的实用价值。

**官方资料**：Triton 官方文档、Triton 官方教程、Triton GitHub 仓库。

#### 2.7.1 Triton 基础语法

**必须掌握**：

| 语法 | 作用 |
| --- | --- |
| `@triton.jit` | 定义 Triton Kernel |
| `tl.arange` | 创建索引 |
| `tl.load` | 加载数据 |
| `tl.store` | 写入数据 |
| `tl.program_id` | 获取 Program ID |
| `tl.constexpr` | 编译期常量 |
| `tl.sum` | Reduction 求和 |
| `tl.max` | Reduction 最大值 |
| `tl.dot` | 矩阵乘法 |

Triton 的执行模型与 CUDA 不完全相同。

可以先建立以下直觉：

```text
CUDA:
Thread → Warp → Block → Grid

Triton:
Program → Tile → Tensor Operations
```

#### 2.7.2 Triton Vector Add

第一个实验：

> **文件**：`gpu-operator-optimization/01_basic/triton_vector_add.py` ｜ **运行**：`python 01_basic/triton_vector_add.py`

```python
import torch
import triton
import triton.language as tl

@triton.jit
def vector_add_kernel(
    A, B, C,
    N: tl.constexpr,
    BLOCK: tl.constexpr
):

    pid = tl.program_id(0)

    offsets = pid * BLOCK + tl.arange(0, BLOCK)

    mask = offsets < N

    a = tl.load(A + offsets, mask, 0)
    b = tl.load(B + offsets, mask, 0)

    c = a + b

    tl.store(C + offsets, c, mask)

def vector_add(a, b):

    n = a.numel()

    output = torch.empty_like(a)

    grid = (
        triton.cdiv(n, 1024),
    )

    vector_add_kernel[grid](
        a, b, output,
        n,
        1024
    )

    return output

a = torch.randn(1024 * 1024, device="cuda")
b = torch.randn_like(a)

c = vector_add(a, b)

print(torch.allclose(c, a + b))
```

**重点理解**：

- `@triton.jit`。
- `tl.program_id`。
- `tl.arange`。
- `tl.load`。
- `tl.store`。
- Mask。
- Grid。

#### 2.7.3 Triton Softmax

这是非常重要的实验。

> **文件**：`gpu-operator-optimization/03_softmax/triton_softmax.py`（与下文包装函数合并保存）

```python
import torch
import triton
import triton.language as tl

@triton.jit
def softmax_kernel(
    X, Y,
    N: tl.constexpr,
    BLOCK: tl.constexpr
):

    row = tl.program_id(0)

    offsets = tl.arange(0, BLOCK)

    x = tl.load(
        X + row * N + offsets,
        offsets < N,
        float("-inf")
    )

    m = tl.max(x, axis=0)

    e = tl.exp(x - m)

    s = tl.sum(e, axis=0)

    y = e / s

    tl.store(
        Y + row * N + offsets,
        y,
        offsets < N
    )
```

包装函数：

> **文件**：并入 `gpu-operator-optimization/03_softmax/triton_softmax.py` ｜ **运行**：`python 03_softmax/triton_softmax.py`（补 __main__ 测试并与 PyTorch 对比）

```python
def triton_softmax(x):

    rows, cols = x.shape

    output = torch.empty_like(x)

    block = triton.next_power_of_2(cols)

    softmax_kernel[(rows,)](
        x,
        output,
        cols,
        block
    )

    return output
```

**注意**：这个教学版本假设每行可以由一个 Program 处理，BLOCK 不能超过当前 GPU 和 Triton Kernel 所允许的合理资源范围。超长序列需要进一步分块优化。

**实验**：

- 对比 PyTorch Softmax。
- 对比 CUDA Softmax。
- 对比 Triton Softmax。
- 测试不同 Hidden Size。
- 检查数值误差。

#### 2.7.4 Triton RMSNorm

**实验代码**：

> **文件**：`gpu-operator-optimization/04_rmsnorm/triton_rmsnorm.py`（与下文包装函数合并保存）

```python
@triton.jit
def rmsnorm_kernel(
    X, W, Y,
    N: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr
):

    row = tl.program_id(0)

    offsets = tl.arange(0, BLOCK)

    x = tl.load(
        X + row * N + offsets,
        offsets < N,
        0.0
    )

    w = tl.load(
        W + offsets,
        offsets < N,
        0.0
    )

    square = x * x

    mean_square = tl.sum(
        square,
        axis=0
    ) / N

    inv_rms = tl.rsqrt(mean_square + EPS)

    y = x * inv_rms * w

    tl.store(
        Y + row * N + offsets,
        y,
        offsets < N
    )
```

包装函数：

> **文件**：并入 `gpu-operator-optimization/04_rmsnorm/triton_rmsnorm.py` ｜ **运行**：`python 04_rmsnorm/triton_rmsnorm.py`

```python
def triton_rmsnorm(x, weight, eps=1e-6):

    rows, cols = x.shape

    output = torch.empty_like(x)

    block = triton.next_power_of_2(cols)

    rmsnorm_kernel[(rows,)](
        x,
        weight,
        output,
        cols,
        eps,
        block
    )

    return output
```

**重点理解**：

- 为什么一个 Program 处理一行？
- 为什么需要 Reduction？
- 为什么要使用 `tl.rsqrt`？
- 如何支持 BF16？
- 如何处理更大的 Hidden Size？

#### 2.7.5 Triton GEMM

这是 Triton 最重要的进阶实验之一。

**核心代码**：

> **文件**：`gpu-operator-optimization/02_gemm/triton_gemm.py`（片段：需补启动 grid 与 num_warps/num_stages 配置） ｜ **运行**：补全后 `python 02_gemm/triton_gemm.py`

```python
@triton.jit
def matmul_kernel(
    A, B, C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,

    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr
):

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    acc = tl.full(
        (BM, BN),
        0.0,
        dtype=tl.float32
    )

    for k in range(tl.cdiv(K, BK)):

        k_offsets = k * BK + offs_k

        a = tl.load(
            A + offs_m[:, None] * K
              + k_offsets[None, :],

            (offs_m[:, None] < M) &
            (k_offsets[None, :] < K),

            0.0
        )

        b = tl.load(
            B + k_offsets[:, None] * N
              + offs_n[None, :],

            (k_offsets[:, None] < K) &
            (offs_n[None, :] < N),

            0.0
        )

        acc += tl.dot(a, b)

    c_ptr = (
        C + offs_m[:, None] * N
          + offs_n[None, :]
    )

    mask = (
        (offs_m[:, None] < M) &
        (offs_n[None, :] < N)
    )

    tl.store(c_ptr, acc, mask)
```

这是一个教学版结构。后续需要完善启动配置、数据类型、累加精度及不规则矩阵测试，并与 cuBLAS 比较。

**重点理解**：

- BM、BN、BK。
- Tile Size。
- `tl.dot`。
- FP32 Accumulator。
- `num_warps`。
- `num_stages`。
- Tensor Core 路径。

#### 2.7.6 Triton Attention

先理解 Attention 的基本实现，再尝试 Tiled Attention。

**建议按这个顺序**：

```text
1. Triton Vector Add
2. Triton Softmax
3. Triton RMSNorm
4. Triton GEMM
5. Triton Attention
```

Attention 建议优先阅读官方 Fused Attention 教程和相关实现。

**重点研究**：

- Q/K/V 的分块加载。
- Online Softmax。
- Attention 输出累加。
- Causal Mask。
- `num_warps`。
- `num_stages`。

#### 2.7.7 Triton Layout

这是阅读高性能 Triton Kernel 源码必须掌握的内容。

**学习**：

- Blocked Layout。
- Slice Layout。
- Layout Conversion。
- Thread Distribution。
- Warp Distribution。
- Data Layout。

**重点理解**：一个 Tensor 中的元素，究竟由哪个 Warp、哪个线程负责？

建议阅读：Blocked Layout 官方 API 文档。

#### 2.7.8 num_warps / num_stages

**必须掌握**：

- **num_warps**：控制一个 Triton Program 使用的 Warp 数量。
- **num_stages**：用于控制软件流水线阶段，帮助优化数据加载与计算的重叠。

**实验**：

> **文件**：并入 `gpu-operator-optimization/02_gemm/triton_gemm.py`（num_warps/num_stages 调参实验）

```python
for num_warps in [4, 8]:

    # 对同一个 Triton Kernel
    # 分别调整 num_warps

    pass
```

进一步测试：

```text
num_warps = 4
num_warps = 8

num_stages = 2
num_stages = 3
num_stages = 4
```

记录性能变化，并结合 Nsight Compute 分析原因。

**注意**：并不是 num_warps 越多、num_stages 越大越好，过多资源占用可能降低性能。

#### 2.7.9 Triton 源码阅读

建议按以下顺序：

```text
1. Vector Add
2. Fused Softmax
3. Matrix Multiplication
4. Fused Attention
```

#### 2.7 验收标准

- 能够独立编写 Triton Vector Add。
- 能够独立编写 Triton Softmax。
- 能够独立编写 Triton RMSNorm。
- 能够实现基础 Triton GEMM。
- 理解 Triton Layout。
- 理解 num_warps、num_stages。
- 能够阅读官方 Fused Attention 教程。
- 能够通过修改 Tile 配置优化算子。

### 2.8 第二阶段综合实战项目

> 必须完成

**学习目标**：将前面 2.1～2.7 学到的知识组合起来，完成四个具有实际工程价值的 GPU 算子项目。

**建议建立一个独立 Git 仓库**：

```text
gpu-operator-optimization/
│
├── 01_basic/
│   ├── roofline.py
│   ├── benchmark.py
│   └── operator_fusion.py
│
├── 02_gemm/
│   ├── cpu_gemm.py
│   ├── naive_gemm.cu
│   ├── tiled_gemm.cu
│   ├── triton_gemm.py
│   └── cutlass_gemm/
│
├── 03_softmax/
│   ├── pytorch_softmax.py
│   ├── cuda_softmax.cu
│   └── triton_softmax.py
│
├── 04_rmsnorm/
│   ├── pytorch_rmsnorm.py
│   ├── cuda_rmsnorm.cu
│   ├── triton_rmsnorm.py
│   └── fused_rmsnorm.py
│
├── 05_attention/
│   ├── naive_attention.py
│   ├── tiled_attention.py
│   └── flash_attention.py
│
├── 06_moe/
│   ├── router.py
│   ├── topk.py
│   ├── dispatch.py
│   └── grouped_gemm.py
│
├── 07_benchmark/
│   ├── correctness.py
│   ├── performance.py
│   └── report.py
│
└── README.md
```

#### 项目一：高性能 GEMM

> 必须完成

**项目目标**：从零实现 GPU 矩阵乘法，并逐步优化到使用 Tensor Core 的版本。

**实现以下五个版本**：

| 版本 | 实现方式 | 目的 |
| --- | --- | --- |
| V1 | CPU Naive GEMM | 理解数学计算 |
| V2 | CUDA Naive GEMM | 理解 GPU 并行 |
| V3 | CUDA Tiled GEMM | 理解 Shared Memory |
| V4 | Triton GEMM | 理解 Tile 和 Tensor Core |
| V5 | cuBLAS / CUTLASS | 对比工业级实现 |

**测试矩阵规模**：

> **文件**：并入 `gpu-operator-optimization/07_benchmark/performance.py`（GEMM 测试规模）

```python
shapes = [
    (128, 128, 128),
    (512, 512, 512),
    (1024, 1024, 1024),
    (2048, 2048, 2048),
    (4096, 4096, 4096),
]
```

**性能记录**：

> **文件**：并入 `gpu-operator-optimization/07_benchmark/performance.py`（结果记录结构）

```python
results = {
    "shape": [],
    "implementation": [],
    "latency_ms": [],
    "tflops": [],
    "max_error": []
}
```

**计算 TFLOPS**：

```text
TFLOPS = 2MNK / (Time × 10^12)
```

**必须完成的优化实验**：

- [ ] 调整 BM、BN、BK。
- [ ] 调整 num_warps。
- [ ] 调整 num_stages。
- [ ] 比较 FP32、FP16、BF16。
- [ ] 分析 Tensor Core 使用情况。
- [ ] 使用 Nsight Compute 分析瓶颈。
- [ ] 与 cuBLAS 比较。

**最终交付**：一份 GEMM 性能优化报告，说明每次优化的原理、性能变化和瓶颈。

#### 项目二：高性能 Softmax

> 必须完成

**项目目标**：实现数值稳定、高性能 Softmax。

**实现**：

```text
V1：PyTorch Softmax
V2：CUDA Softmax
V3：Triton Softmax
V4：Warp Reduction 优化
V5：Softmax Fusion
```

**测试不同 Hidden Size**：

> **文件**：并入 `gpu-operator-optimization/07_benchmark/performance.py`（Softmax 测试规模）

```python
shapes = [
    (32, 768),
    (32, 2048),
    (32, 4096),
    (32, 8192),
    (32, 16384),
]
```

**重点研究**：

1. Max Reduction。
2. Sum Reduction。
3. Warp Shuffle。
4. Shared Memory。
5. Vectorized Load。
6. Kernel Fusion。

**验收**：

- [ ] 数值结果与 PyTorch 一致。
- [ ] 能够处理不同输入规模。
- [ ] 能够分析不同 Hidden Size 的性能。
- [ ] 能够解释 Warp Reduction 的作用。
- [ ] 能够比较 CUDA 和 Triton。

#### 项目三：RMSNorm 融合优化

> 必须完成

**项目目标**：实现高性能 RMSNorm，并完成 Residual Add + RMSNorm 融合。

**实现**：

```text
V1：PyTorch RMSNorm
V2：CUDA RMSNorm
V3：Triton RMSNorm
V4：Residual Add + RMSNorm
V5：FP16 / BF16 优化
```

**测试**：

> **文件**：并入 `gpu-operator-optimization/07_benchmark/performance.py`（RMSNorm 测试规模）

```python
hidden_sizes = [
    768,
    1024,
    2048,
    4096,
    8192,
]
```

**重点研究**：

- Reduction。
- Vectorized Load。
- FP32 Accumulation。
- Kernel Fusion。
- Register Pressure。
- Memory Coalescing。

**验收**：

- [ ] 实现正确的 RMSNorm。
- [ ] 实现 Residual Add + RMSNorm。
- [ ] 支持 FP16 / BF16 输入。
- [ ] 验证数值误差。
- [ ] 比较融合前后的 Kernel 数量。
- [ ] 比较融合前后的显存访问和执行时间。

#### 项目四：Attention 优化

> 必须完成

**项目目标**：理解 FlashAttention 的核心思想，完成从普通 Attention 到分块 Attention 的实现。

**实现**：

```text
V1：PyTorch Naive Attention
V2：CUDA / Triton 基础 Attention
V3：Tiled Attention
V4：Online Softmax Attention
V5：PyTorch SDPA / FlashAttention 对比
```

**测试不同序列长度**：

> **文件**：并入 `gpu-operator-optimization/07_benchmark/performance.py`（Attention 测试规模）

```python
seq_lengths = [
    128,
    512,
    1024,
    2048,
    4096,
]
```

**重点研究**：

- Attention Score。
- Causal Mask。
- Online Softmax。
- Tiling。
- Shared Memory。
- KV Cache。
- Prefill / Decode。

**对比**：

| 指标 | Naive Attention | Tiled Attention | FlashAttention |
| --- | --- | --- | --- |
| 完整 Score 矩阵 | 通常物化 | 避免完整物化 | 避免完整物化 |
| 中间显存占用 | 高 | 较低 | 较低 |
| Online Softmax | 不一定 | 可实现 | 核心机制 |
| HBM 访问优化 | 较弱 | 有优化 | 核心优化方向 |

**验收**：

- [ ] 能够独立实现普通 Attention。
- [ ] 理解 Tiled Attention。
- [ ] 理解 Online Softmax。
- [ ] 理解 FlashAttention。
- [ ] 能够比较不同序列长度下的性能。
- [ ] 能够解释 Prefill 和 Decode 的性能差异。

#### 2.8.1 统一 Benchmark 测试框架

四个项目必须使用统一的性能测试方法。

**建议使用**：

- PyTorch CUDA Event。
- Triton Benchmark。
- Nsight Systems。
- Nsight Compute。

**统一 Benchmark 代码**：

> **文件**：`gpu-operator-optimization/07_benchmark/benchmark.py`（统一 Benchmark 函数，供各算子脚本 import）

```python
import torch

def benchmark(fn, warmup=20, repeat=100):

    for _ in range(warmup):
        fn()

    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    times = []

    for _ in range(repeat):

        start.record()

        fn()

        end.record()

        end.synchronize()

        times.append(start.elapsed_time(end))

    times = sorted(times)

    return {
        "mean_ms": sum(times) / len(times),
        "median_ms": times[len(times) // 2],
        "min_ms": times[0],
        "max_ms": times[-1]
    }
```

**注意**：

- 测试前进行 Warmup。
- 确保 GPU 执行完成。
- 固定输入形状和数据类型。
- 避免其他程序占用 GPU。
- 分开统计 Kernel 时间和端到端时间。
- 多次运行，报告中位数及波动情况。
- 正确性测试不能只依赖性能测试。

#### 2.8.2 性能优化报告

每个项目都需要输出一份报告。

**建议采用以下格式**：

| 项目 | 内容 |
| --- | --- |
| 算子名称 | GEMM / Softmax / RMSNorm / Attention |
| 输入规模 | Shape、Dtype |
| 基准实现 | PyTorch / CUDA |
| 优化实现 | Triton / CUDA |
| 优化方法 | Tiling / Fusion / Reduction |
| 优化前耗时 | 实测数据 |
| 优化后耗时 | 实测数据 |
| 加速比 | Baseline / Optimized |
| 性能瓶颈 | Compute / Memory / Launch |
| 优化结论 | 哪种方法有效，为什么 |

加速比：

```text
Speedup = T_baseline / T_optimized
```

**注意**：不要预先设定必须达到多少倍加速。不同 GPU、数据形状和数据精度下，优化空间差异很大。

**阶段验收**：能够使用 Triton 编写核心算子，理解 CUDA 算子优化过程，并能分析优化前后的性能变化。

---

## 第三阶段：性能分析与建模（25%）

> 最高优先级 · 建议 1～2 周

**学习目标**：掌握 GPU 性能分析方法，能够使用 Nsight Systems、Nsight Compute、PyTorch Profiler 对大模型推理进行端到端性能诊断，建立性能模型，识别计算、访存、调度、同步和通信瓶颈，并通过实验验证优化效果。

这一阶段对高级 AI Infra 工程师尤其重要，因为实际工作中，很多性能问题并不是算子本身的问题，而是**调度、访存、同步或通信**造成的。

本阶段按照以下六个模块学习：

| 模块 | 学习内容 | 优先级 |
| --- | --- | --- |
| 3.1 | GPU 性能基础理论与性能建模 | 最高 |
| 3.2 | Nsight Systems 系统级性能分析 | 最高 |
| 3.3 | Nsight Compute Kernel 级性能分析 | 最高 |
| 3.4 | PyTorch Profiler 算子级性能分析 | 高 |
| 3.5 | 大模型推理性能分析 | 最高 |
| 3.6 | Qwen 推理性能诊断与优化实战 | 最高 |

**建议采用统一的学习方式**：

1. 编写代码，构造一个可控的性能问题。
2. 运行程序，采集性能数据。
3. 使用 Profiling 工具分析。
4. 根据指标判断瓶颈。
5. 修改代码或参数。
6. 重新测试，验证优化是否有效。

### 3.1 GPU 性能基础理论与性能建模

**学习目标**：能够从数学角度估算 GPU Kernel 的理论性能上限，并判断计算、显存带宽、访存延迟和 GPU 资源利用率分别对性能产生什么影响。

#### 3.1.1 FLOPs 与 FLOPS

首先要区分两个概念：

- **FLOPs**（Floating Point Operations）：浮点运算次数，表示计算量。
- **FLOPS**（Floating Point Operations Per Second）：每秒浮点运算次数，表示计算能力。

例如，一个矩阵乘法：

```text
C[M×N] = A[M×K] × B[K×N]
```

其计算量约为：

```text
FLOPs = 2MNK
```

这里一次乘法和一次加法通常计为两个 FLOPs。

**代码实验**：计算 GEMM 的 FLOPs。

```python
def calculate_flops(M, N, K):
    return 2 * M * N * K

M, N, K = 4096, 4096, 4096

flops = calculate_flops(M, N, K)

print(f"FLOPs: {flops:,}")
print(f"TFLOPs: {flops / 1e12:.3f}")
```

**需要进一步掌握**：

- FP32、FP16、BF16、FP8 的计算吞吐量差异。
- Tensor Core 与 CUDA Core 的区别。
- 理论峰值算力与实际算力的区别。
- TFLOPS 与实际 Kernel 执行时间之间的关系。

**验收标准**：给定一个 GEMM 的 M、N、K，能够计算 FLOPs，并根据执行时间计算实际 TFLOPS。

#### 3.1.2 Memory Bandwidth

显存带宽决定 GPU 每秒能够从显存读取或写入多少数据。

基本公式：

```text
Bandwidth = Data Size / Time
```

例如，读取 8GB 数据耗时 4ms：

```text
BW = 8GB / 0.004s = 2000GB/s
```

**注意区分**：

- 理论显存带宽。
- 实际 DRAM 带宽。
- L2 Cache 带宽。
- PCIe 传输带宽。
- GPU 内部 Shared Memory 带宽。

**代码实验**：测量 GPU 显存读写带宽。

> **文件**：`performance-analysis/perf_basics/bandwidth_copy.py` ｜ **运行**：`python perf_basics/bandwidth_copy.py`

```python
import torch
import time

assert torch.cuda.is_available()

device = "cuda"
size = 256 * 1024 * 1024  # 256M float32

x = torch.randn(size, device=device)
y = torch.empty_like(x)

# 预热
for _ in range(10):
    y.copy_(x)

torch.cuda.synchronize()

start = time.perf_counter()

for _ in range(100):
    y.copy_(x)

torch.cuda.synchronize()
elapsed = time.perf_counter() - start

# 每次读取和写入各一次
total_bytes = 2 * x.numel() * x.element_size() * 100

bandwidth = total_bytes / elapsed / 1e9

print(f"Elapsed: {elapsed:.4f}s")
print(f"Effective BW: {bandwidth:.2f} GB/s")
```

**注意**：这个实验测量的是 PyTorch copy 操作的有效带宽，可能受到缓存、实际数据规模和运行时开销影响，不等同于硬件 DRAM 峰值带宽。

#### 3.1.3 Arithmetic Intensity（算术强度）

这是 Roofline Model 的核心指标。

```text
AI = FLOPs / Memory Traffic (Bytes)
```

表示每从显存读取或写入一个 Byte，能够执行多少次浮点运算。

例如：

- GEMM：通常具有较高算术强度。
- Softmax：通常具有较低算术强度。
- RMSNorm：通常具有较低算术强度。
- Decode 阶段的矩阵向量计算：通常容易受权重读取带宽限制。

**代码实验**：比较 GEMM 和 Elementwise 的算术强度。

> **文件**：`performance-analysis/perf_basics/arithmetic_intensity.py` ｜ **运行**：`python perf_basics/arithmetic_intensity.py`

```python
def gemm_ai(M, N, K, dtype_bytes=2):
    flops = 2 * M * N * K

    # A、B、C 各访问一次的简化估算
    traffic = (
        M * K + K * N + M * N
    ) * dtype_bytes

    return flops / traffic


def elementwise_ai(numel, dtype_bytes=4):
    # x、y 输入，z 输出：z = x + y
    flops = numel
    traffic = numel * dtype_bytes * 3

    return flops / traffic


print("GEMM AI:", gemm_ai(4096, 4096, 4096))
print("Elementwise AI:", elementwise_ai(10000000))
```

**注意**：这里是理论数据流估算，没有考虑缓存命中、重复访存和中间结果复用。

**验收标准**：能够解释为什么 GEMM 通常偏计算受限，而 Softmax、RMSNorm 等算子更容易受访存限制。

#### 3.1.4 Compute Bound 与 Memory Bound

需要掌握三种常见瓶颈。

| 类型 | 特征 | 优化方向 |
| --- | --- | --- |
| Compute Bound | 计算单元吞吐接近上限 | Tensor Core、算子优化 |
| Memory Bound | 显存带宽接近上限 | 减少访存、融合算子 |
| Latency Bound | 等待内存或依赖链延迟 | 增加并行度、优化调度 |

**特别需要区分**：Memory Bound 不等于 Memory Latency Bound。

例如：

- 带宽受限：GPU 已经持续大量读取显存，DRAM 吞吐接近峰值。
- 延迟受限：内存请求数量不足，Warp 经常等待数据返回，显存带宽却没有跑满。

**代码实验**：构造计算密集型和访存密集型任务。

> **文件**：`performance-analysis/perf_basics/bound_benchmark.py` ｜ **运行**：`python perf_basics/bound_benchmark.py`，再用 Nsight Compute 判断瓶颈类型

```python
import torch
import time

def benchmark(fn, warmup=10, repeat=50):
    for _ in range(warmup):
        fn()

    torch.cuda.synchronize()

    start = time.perf_counter()

    for _ in range(repeat):
        fn()

    torch.cuda.synchronize()

    return (time.perf_counter() - start) / repeat

N = 8192

# 计算密集型
a = torch.randn(N, N, device="cuda", dtype=torch.float16)
b = torch.randn(N, N, device="cuda", dtype=torch.float16)

def compute_bound():
    return torch.mm(a, b)

# 访存密集型
x = torch.randn(100_000_000, device="cuda")
y = torch.empty_like(x)

def memory_bound():
    y.copy_(x)

print("GEMM:", benchmark(compute_bound))
print("Copy:", benchmark(memory_bound))
```

运行后，使用 Nsight Compute 进一步判断两者的瓶颈类型，而不是只根据耗时进行判断。

#### 3.1.5 Roofline Model

Roofline Model 用于估算算子的理论性能上限。

核心公式：

```text
Performance = min(PeakCompute, AI × BW)
```

其中：

- PeakCompute：GPU 理论计算峰值。
- AI：算术强度。
- BW：显存带宽。

例如，假设 GPU：

- FP16 理论算力：1000 TFLOPS。
- 显存带宽：3 TB/s。
- Kernel 算术强度：100 FLOPs/Byte。

那么：

```text
P = min(1000, 100 × 3) = 300 TFLOPS
```

说明该 Kernel 在这个简化模型下受显存带宽约束。

**代码实验**：编写 Roofline 计算器。

> **文件**：`performance-analysis/perf_basics/roofline.py` ｜ **运行**：`python perf_basics/roofline.py`（示例参数，替换为自己 GPU 规格）

```python
def roofline(ai, peak_tflops, bandwidth_tbps):
    memory_limit = ai * bandwidth_tbps

    actual_limit = min(
        peak_tflops,
        memory_limit
    )

    bottleneck = (
        "Compute Bound"
        if peak_tflops <= memory_limit
        else "Memory Bound"
    )

    return actual_limit, bottleneck

peak = 1000
bandwidth = 3

for ai in [1, 10, 100, 500, 1000]:
    performance, bottleneck = roofline(
        ai, peak, bandwidth
    )

    print(
        f"AI={ai:4d}, "
        f"Performance={performance:7.1f} TFLOPS, "
        f"{bottleneck}"
    )
```

**进一步学习**：

1. 如何计算 Roofline 的拐点。
2. 不同精度下的 Roofline。
3. Tensor Core Roofline。
4. 多级 Roofline（L1、L2、DRAM）。
5. 实际性能与理论上限的差距。

#### 3.1.6 Occupancy

Occupancy 表示 SM 上活跃 Warp 数量与硬件最大支持 Warp 数量的比例。

```text
Occupancy = Active Warps / Maximum Warps
```

**影响 Occupancy 的因素**：

- Register 使用量。
- Shared Memory 使用量。
- 每个 Block 的线程数量。
- SM 最大线程数量。
- SM 寄存器容量。

**重点理解**：Occupancy 越高不一定性能越好。

例如，增加每个线程的寄存器使用量可能降低 Occupancy，但也可能减少数据访问、提升计算效率。

**代码实验**：使用 Nsight Compute 分析不同 Block Size 对 Occupancy 的影响。

> **文件**：`performance-analysis/perf_basics/occupancy.cu`（片段：需补 main 与三种 Block Size 启动） ｜ **运行**：补全后 `nvcc -arch=native perf_basics/occupancy.cu -o occupancy && ncu --set full ./occupancy`

```cpp
#include <cuda_runtime.h>

__global__ void compute_kernel(float* x, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n) {
        float v = x[idx];

        #pragma unroll 4
        for (int i = 0; i < 100; i++) {
            v = v * 1.0001f + 0.0001f;
        }

        x[idx] = v;
    }
}
```

分别使用：

> **文件**：并入 `performance-analysis/perf_basics/occupancy.cu`（三种 Block Size 启动对比）

```cpp
compute_kernel<<<grid, 128>>>(x, n);
compute_kernel<<<grid, 256>>>(x, n);
compute_kernel<<<grid, 512>>>(x, n);
```

比较：

- Achieved Occupancy。
- Registers Per Thread。
- SM Throughput。
- Kernel Duration。

#### 3.1.7 Amdahl's Law

Amdahl 定律用于分析局部优化对整体性能的影响。

```text
Speedup = 1 / ((1 - P) + P / S)
```

其中：

- P：可以优化的程序占比。
- S：局部优化倍数。

例如，某推理过程：

- 70% 时间用于 GPU Kernel。
- 30% 时间用于 CPU 调度。
- GPU Kernel 加速 2 倍。

那么：

```text
Speedup = 1 / (0.3 + 0.7/2) ≈ 1.54
```

即使 GPU Kernel 加速 2 倍，整体也只加速约 1.54 倍。

**代码实验**：

> **文件**：`performance-analysis/perf_basics/amdahl.py` ｜ **运行**：`python perf_basics/amdahl.py`

```python
def amdahl(p, speedup):
    return 1 / ((1 - p) + p / speedup)

for p in [0.3, 0.5, 0.7, 0.9]:
    print(
        f"Optimizable={p:.0%}, "
        f"2x speedup -> {amdahl(p, 2):.3f}x"
    )
```

#### 3.1 最终验收

能够独立完成以下任务：

- 计算 GEMM 的 FLOPs。
- 测量 GPU 实际显存带宽。
- 计算算术强度。
- 使用 Roofline 判断理论性能上限。
- 解释 Compute Bound、Memory Bound、Latency Bound。
- 解释 Occupancy 与 Register Pressure 的关系。
- 使用 Amdahl 定律分析整体优化收益。

### 3.2 Nsight Systems：系统级性能分析

**学习目标**：能够通过 GPU 时间线分析 CPU、GPU、CUDA Runtime、CUDA Kernel、数据传输和 NCCL 通信之间的关系，找到端到端推理过程中的性能瓶颈。

Nsight Systems（简称 nsys）主要回答：

- GPU 为什么没有持续工作？
- CPU 是否成为性能瓶颈？
- Kernel Launch 是否过于频繁？
- CUDA Stream 是否真正实现并行？
- GPU 是否在等待 CPU 或通信？
- H2D、D2H 数据传输是否造成阻塞？

#### 3.2.1 安装与基本使用

先确认 Nsight Systems 是否安装：

```bash
nsys --version
```

如果没有安装，在 NVIDIA CUDA Toolkit 对应版本的官方工具包中安装 Nsight Systems。

**建议先学习以下命令**：

```bash
# 基础性能采集
nsys profile -o profile ./app

# 采集 CUDA API 和 GPU 活动
nsys profile \
    --trace=cuda,nvtx,osrt \
    -o cuda_profile \
    python benchmark.py

# 查看统计信息
nsys stats cuda_profile.nsys-rep

# 导出 SQLite
nsys export \
    --type=sqlite \
    --output=profile.sqlite \
    cuda_profile.nsys-rep
```

输出文件可以使用 Nsight Systems GUI 打开，重点观察 GPU 时间线。

#### 3.2.2 CPU / GPU 时间线分析

首先理解一次 CUDA 程序的执行流程：

```text
Python / C++ CPU
      |
      | 调用 CUDA API
      v
CUDA Runtime
      |
      | 提交 Kernel
      v
GPU Command Queue
      |
      v
GPU 执行 Kernel
      |
      v
执行完成
```

**需要重点学习**：

| 模块 | 观察内容 | 可能的问题 |
| --- | --- | --- |
| CPU Thread | CPU 执行时间 | CPU 调度过慢 |
| CUDA API | CUDA API 耗时 | API 调用开销 |
| GPU Kernel | Kernel 执行时间 | 算子耗时过长 |
| CUDA Stream | Stream 执行情况 | 串行执行 |
| CUDA Memcpy | 数据传输时间 | PCIe 传输瓶颈 |
| Synchronization | 同步时间 | CPU 等待 GPU |
| GPU Idle | GPU 空闲时间 | 任务提交不足 |

**代码实验**：构造 CPU-GPU 执行间隙。

> **文件**：`performance-analysis/nsys/cpu_gpu_gap.py` ｜ **运行**：`nsys profile --trace=cuda,osrt -o cpu_gpu_gap python nsys/cpu_gpu_gap.py`

```python
import torch
import time

x = torch.randn(4096, 4096, device="cuda")

for i in range(100):
    # CPU 计算
    time.sleep(0.01)

    # GPU 计算
    y = torch.mm(x, x)

torch.cuda.synchronize()
```

使用 nsys 采集：

```bash
nsys profile \
    --trace=cuda,osrt \
    -o cpu_gpu_gap \
    python test.py
```

打开报告，重点观察：

1. CPU 是否存在明显空闲间隔。
2. GPU Kernel 是否连续执行。
3. CPU 提交任务和 GPU 执行之间是否存在间隙。
4. GPU 是否在等待 CPU 提交下一批任务。

**实验目的**：理解 GPU 利用率低不一定是 GPU 算力不足，也可能是 CPU 供给不足。

#### 3.2.3 Kernel Launch Overhead

每次启动 CUDA Kernel 都需要 CPU 侧进行调度和提交。

当 Kernel 本身执行时间很短时，Launch Overhead 可能成为主要开销。

例如：

```text
Kernel A：5 μs
Kernel B：5 μs
Kernel C：5 μs
Kernel D：5 μs

总执行时间：20 μs + 多次 Launch 开销
```

如果能够将多个 Kernel 融合：

```text
Fused Kernel：12 μs + 一次 Launch 开销
```

就可能获得明显收益。

**代码实验**：比较大量小算子与融合计算的执行开销。

> **文件**：`performance-analysis/nsys/launch_overhead.py` ｜ **运行**：`python nsys/launch_overhead.py`，再用 nsys 观察 Kernel 间隔

```python
import torch
import time

x = torch.randn(1024, 1024, device="cuda")
y = torch.randn_like(x)

def many_kernels():
    a = x + y
    b = a * 2
    c = b + 1
    d = c * 3
    return d

def fewer_kernels():
    return (x + y) * 6 + 3

def benchmark(fn, repeat=100):
    for _ in range(10):
        fn()

    torch.cuda.synchronize()
    start = time.perf_counter()

    for _ in range(repeat):
        fn()

    torch.cuda.synchronize()

    return (time.perf_counter() - start) / repeat

print("Many kernels:", benchmark(many_kernels))
print("Fewer kernels:", benchmark(fewer_kernels))
```

**注意**：PyTorch 可能自动进行部分融合，实际 Kernel 数量需要以 Profiler 为准。

**进一步学习**：

- CUDA Kernel Launch。
- CUDA Graph。
- Kernel Fusion。
- CPU-GPU Pipeline。
- CUDA API Overhead。

#### 3.2.4 CUDA Stream 分析

CUDA Stream 是 GPU 上的异步任务队列。

不同 Stream 可以在满足依赖关系和硬件资源条件时并行执行。

**需要掌握**：

- Default Stream。
- Non-blocking Stream。
- Stream Synchronization。
- Event Synchronization。
- Stream Wait Event。
- Copy-Compute Overlap。

**代码实验**：比较串行执行与多 Stream 执行。

> **文件**：`performance-analysis/nsys/stream_overlap.py` ｜ **运行**：`python nsys/stream_overlap.py`，再用 nsys 观察双 Stream 是否重叠

```python
import torch
import time

device = "cuda"

x = torch.randn(8192, 8192, device=device)
y = torch.randn_like(x)

stream1 = torch.cuda.Stream()
stream2 = torch.cuda.Stream()

# 串行
def serial():
    a = torch.mm(x, y)
    b = torch.mm(x, y)
    return a, b

# 两个 Stream
def parallel():
    with torch.cuda.stream(stream1):
        a = torch.mm(x, y)

    with torch.cuda.stream(stream2):
        b = torch.mm(x, y)

    torch.cuda.synchronize()
    return a, b

def benchmark(fn):
    start = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return time.perf_counter() - start

print("Serial:", benchmark(serial))
print("Parallel:", benchmark(parallel))
```

**注意**：这里的两个 GEMM 都可能占用大量 GPU 资源，因此双 Stream 不保证更快。实验重点是通过 nsys 观察实际重叠程度。

**重点观察**：

- 两个 Stream 是否重叠。
- 是否存在资源竞争。
- GPU 是否能够同时执行两个 Kernel。
- 并行执行是否真正缩短总耗时。

#### 3.2.5 CPU-GPU 数据传输分析

**学习以下概念**：

| 概念 | 作用 |
| --- | --- |
| H2D | Host 到 Device |
| D2H | Device 到 Host |
| Pinned Memory | 页锁定主机内存 |
| Pageable Memory | 普通主机内存 |
| Async Copy | 异步数据传输 |
| PCIe | CPU-GPU 数据通道 |

**代码实验**：比较 Pageable 与 Pinned Memory。

> **文件**：`performance-analysis/nsys/pinned_transfer.py` ｜ **运行**：`python nsys/pinned_transfer.py`

```python
import torch
import time

size = 64 * 1024 * 1024

src_pageable = torch.randn(size)
src_pinned = torch.randn(size, pin_memory=True)

dst = torch.empty(size, device="cuda")

def transfer(src):
    torch.cuda.synchronize()

    start = time.perf_counter()

    for _ in range(20):
        dst.copy_(src, non_blocking=True)

    torch.cuda.synchronize()

    return time.perf_counter() - start

print("Pageable:", transfer(src_pageable))
print("Pinned:", transfer(src_pinned))
```

**重点理解**：

- 为什么 Pinned Memory 有助于异步传输？
- 为什么 Pageable Memory 可能涉及额外的主机内存复制？
- 为什么异步传输不代表数据立即可用？
- 如何通过 CUDA Event 建立依赖？

#### 3.2.6 NVTX 标记

NVTX 用于给程序增加语义标记，方便在 Nsight Systems 中识别不同阶段。

安装：

```bash
pip install nvtx
```

**代码**：

> **文件**：`performance-analysis/nsys/nvtx_demo.py`（先 `pip install nvtx`） ｜ **运行**：`nsys profile --trace=cuda,nvtx python nsys/nvtx_demo.py`

```python
import torch
import nvtx

x = torch.randn(4096, 4096, device="cuda")

with nvtx.annotate("Prefill", color="blue"):
    q = torch.mm(x, x)

with nvtx.annotate("Decode", color="green"):
    for _ in range(10):
        q = torch.mm(q, x)

torch.cuda.synchronize()
```

在时间线中可以直接看到 Prefill 和 Decode 对应的执行区域。

**进一步学习**：

- `nvtx.annotate`。
- NVTX Range。
- NVTX Push / Pop。
- 不同请求的阶段标记。
- Python、C++ 与 CUDA 的关联分析。

#### 3.2.7 NCCL 通信分析

虽然 NCCL 属于分布式通信领域，但 Nsight Systems 可以帮助观察通信与计算之间的关系。

**需要学习**：

- ncclAllReduce。
- ncclAllGather。
- ncclReduceScatter。
- ncclSend / ncclRecv。
- Communication Overlap。
- Communication Wait。

**重点观察**：

```text
GPU 计算
   |
   v
NCCL 通信
   |
   v
等待通信完成
   |
   v
继续计算
```

如果通信和计算完全串行，说明可能存在通信暴露开销。

#### 3.2 最终验收

独立完成一个 CUDA 程序的 nsys 性能分析，并能够回答：

1. CPU 和 GPU 各自耗时多少？
2. GPU 空闲时间有多少？
3. Kernel Launch 是否存在明显开销？
4. 数据传输是否阻塞计算？
5. Stream 是否实现有效重叠？
6. 是否存在不必要的同步？
7. 是否存在 NCCL 通信等待？

### 3.3 Nsight Compute：Kernel 级性能分析

**学习目标**：能够深入单个 CUDA Kernel，分析 SM、Tensor Core、DRAM、Cache、Warp、Register 等硬件指标，判断算子究竟受什么限制。

它与 Nsight Systems 的区别：

- **Nsight Systems**：看整个系统的执行时间线。
- **Nsight Compute**：深入分析单个 CUDA Kernel。

Nsight Compute（简称 ncu）主要回答：

- 为什么这个 Kernel 执行时间很长？
- GPU 计算单元是否充分利用？
- 显存带宽是否跑满？
- Tensor Core 是否真正工作？
- Warp 为什么会等待？
- 是否存在寄存器溢出？
- 如何根据硬件指标优化 Kernel？

重点是理解指标含义，不是记住所有指标名称。

#### 3.3.1 安装与基本使用

检查：

```bash
ncu --version
```

**基本命令**：

```bash
# 最基本的 Kernel 分析
ncu ./app

# 完整分析
ncu --set full ./app

# 指定 Kernel
ncu --kernel-name regex:gemm ./app

# 输出 CSV
ncu --csv ./app > result.csv

# 指定分析指标
ncu --metrics \
sm__throughput.avg.pct_of_peak_sustained_elapsed,\
dram__throughput.avg.pct_of_peak_sustained_elapsed \
./app
```

实际指标名称可能因 GPU 架构和 Nsight Compute 版本而不同，可以通过以下命令查询：

```bash
ncu --query-metrics
```

#### 3.3.2 Kernel Duration

首先分析 Kernel 执行时间。

**需要掌握**：

- Kernel Duration。
- Average Duration。
- Minimum Duration。
- Maximum Duration。
- Kernel Launch Count。

**代码实验**：编写一个矩阵乘法程序。

> **文件**：`performance-analysis/ncu/gemm_ncu.py` ｜ **运行**：`ncu --set basic --target-processes all python ncu/gemm_ncu.py`

```python
import torch

N = 4096

a = torch.randn(N, N, device="cuda")
b = torch.randn(N, N, device="cuda")

for _ in range(10):
    c = torch.mm(a, b)

torch.cuda.synchronize()

print(c.shape)
```

使用 Nsight Compute 分析 PyTorch 产生的 GEMM Kernel：

```bash
ncu --set basic \
    --target-processes all \
    python gemm.py
```

观察：

- Kernel Duration。
- Kernel 名称。
- Grid Size。
- Block Size。
- 执行次数。

**注意**：首次分析 PyTorch 时可能需要处理子进程、Kernel 过滤和 CUDA Graph 等情况。

#### 3.3.3 SM Throughput

SM 是 GPU 的核心执行单元。

**需要掌握**：

- SM Utilization。
- SM Throughput。
- Active Warps。
- Eligible Warps。
- Issue Slots。
- Warp Scheduler。

**重点理解**：SM Throughput 高不等于所有计算单元都被充分利用。

例如：

- CUDA Core 活跃，但 Tensor Core 没有充分利用。
- SM 工作时间长，但大量时间在等待内存。
- 只有部分 SM 在执行任务。

需要结合其他指标判断。

#### 3.3.4 DRAM Throughput

**学习**：

- DRAM Throughput。
- DRAM Read Bytes。
- DRAM Write Bytes。
- Memory Throughput。
- L2 Cache Hit Rate。
- L1 Cache Hit Rate。

**重点理解**：

如果：

```text
DRAM Throughput 接近硬件可持续带宽
SM Compute Throughput 较低
```

那么可能存在显存带宽瓶颈。

但如果 DRAM Throughput 很低，也不能直接认定算子不受访存限制，还需要检查 Memory Dependency、Warp Stall 等指标。

#### 3.3.5 Warp Stall 分析

这是 Nsight Compute 中非常重要的内容。

Warp Stall 表示 Warp 暂时无法执行的原因。

**需要重点学习**：

| Stall 类型 | 含义 | 可能原因 |
| --- | --- | --- |
| Long Scoreboard | 等待长延迟内存依赖 | Global Memory 访问 |
| Short Scoreboard | 等待短延迟依赖 | Shared Memory 等 |
| Math Pipe Throttle | 数学执行管线资源受限 | 计算管线压力 |
| LG Throttle | Load/Global 指令发射受限 | 内存指令压力 |
| MIO Throttle | MIO 资源受限 | 特定内存操作压力 |
| Barrier | 等待线程同步 | 同步开销 |
| Not Selected | Warp 未被调度器选中 | 其他 Warp 获得执行机会 |

**注意**：Stall 指标之间存在架构相关性，不应该仅根据某一个 Stall 百分比决定优化方向。

**实验要求**：对比以下两个 Kernel。

- 大量 Global Memory 读取。
- 大量计算操作。

使用 ncu 的 Warp State Statistics，观察 Stall 原因的差异。

#### 3.3.6 Register Usage 与 Occupancy

**重点学习**：

- Registers Per Thread。
- Registers Per Block。
- Register Pressure。
- Register Spilling。
- Local Memory。
- Achieved Occupancy。

**需要理解**：当一个 Kernel 使用过多寄存器时，可能出现：

1. 每个 SM 能够驻留的 Warp 数量减少。
2. Occupancy 降低。
3. 寄存器溢出到 Local Memory。
4. 产生额外的显存访问。

**实验**：分别修改 CUDA Kernel 的寄存器使用量。

> **文件**：`performance-analysis/ncu/register_test.cu`（片段：需补 main） ｜ **运行**：补全后 `nvcc -Xptxas=-v ncu/register_test.cu -o register_test && ./register_test`

```cpp
__global__ void register_test(float* out) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;

    float a[4];
    float b[4];

    #pragma unroll
    for (int i = 0; i < 4; i++) {
        a[i] = idx * 0.1f + i;
        b[i] = a[i] * 2.0f;
    }

    out[idx] = b[0] + b[1] + b[2] + b[3];
}
```

尝试增加局部数组规模和计算量，观察：

- Registers Per Thread。
- Local Memory。
- Occupancy。
- Kernel Duration。

**注意**：编译器可能优化掉部分局部变量，因此要以实际编译结果和 Profiling 数据为准。

#### 3.3.7 Tensor Core 利用率

大模型推理中，GEMM 通常是核心计算操作。

**需要掌握**：

- Tensor Core。
- HMMA。
- MMA。
- FP16。
- BF16。
- FP8。
- Tensor Core Throughput。

**实验**：比较不同精度的 GEMM。

> **文件**：`performance-analysis/ncu/dtype_tflops.py` ｜ **运行**：`python ncu/dtype_tflops.py`，再用 ncu 观察 Tensor Pipe 吞吐

```python
import torch
import time

N = 4096

def benchmark(dtype):
    a = torch.randn(N, N, device="cuda", dtype=dtype)
    b = torch.randn(N, N, device="cuda", dtype=dtype)

    for _ in range(10):
        torch.mm(a, b)

    torch.cuda.synchronize()
    start = time.perf_counter()

    for _ in range(50):
        torch.mm(a, b)

    torch.cuda.synchronize()

    elapsed = (time.perf_counter() - start) / 50

    flops = 2 * N**3
    tflops = flops / elapsed / 1e12

    return elapsed, tflops

for dtype in [torch.float16, torch.bfloat16]:
    t, perf = benchmark(dtype)
    print(dtype, t, perf, "TFLOPS")
```

然后使用 ncu 分析：

- Tensor Core 指令执行情况。
- Tensor Pipe Throughput。
- SM Throughput。
- Memory Throughput。

**注意**：实际 Tensor Core 性能还受到矩阵形状、数据类型、对齐和硬件支持影响。

#### 3.3.8 Memory Workload Analysis

**重点掌握**：

- Global Memory Access。
- Memory Coalescing。
- Memory Transaction。
- L1 / L2 Cache。
- Shared Memory Bank Conflict。
- Memory Replay。
- Register Spill。

建议回顾第二阶段的 GEMM、Softmax、RMSNorm、Attention 实验，使用 ncu 分析它们的内存访问情况。

#### 3.3.9 Nsight Compute 性能分析完整流程

建议形成固定工作流：

```text
1. 确认 Kernel 名称
       |
       v
2. 测量 Kernel Duration
       |
       v
3. 查看 Compute / Memory Throughput
       |
       v
4. 查看 Occupancy / Register
       |
       v
5. 查看 Warp Stall
       |
       v
6. 查看 Memory Workload
       |
       v
7. 判断瓶颈类型
       |
       v
8. 修改 Kernel
       |
       v
9. 重新 Profiling
```

#### 3.3 最终验收

至少分析三个 Kernel：

1. GEMM。
2. Softmax。
3. RMSNorm。

每个 Kernel 输出一份分析记录：

| 分析项目 | 需要回答的问题 |
| --- | --- |
| Duration | 执行时间是多少？ |
| SM | 计算单元利用情况如何？ |
| DRAM | 显存带宽是否充分利用？ |
| Tensor Core | 是否充分利用 Tensor Core？ |
| Occupancy | 活跃 Warp 数量如何？ |
| Register | 是否存在寄存器压力？ |
| Warp Stall | 主要等待原因是什么？ |
| 优化方案 | 应该从什么方向优化？ |

### 3.4 PyTorch Profiler：算子级性能分析

**学习目标**：能够分析 PyTorch 模型执行过程中的 CPU、CUDA、算子调用、内存分配和 Python 调度开销，并将 PyTorch 算子与底层 CUDA Kernel 对应起来。

#### 3.4.1 PyTorch Profiler 基础

安装：

```bash
pip install torch
```

**核心 API**：

```text
torch.profiler.profile
torch.profiler.record_function
torch.profiler.schedule
torch.profiler.tensorboard_trace_handler
```

**重点掌握**：

- CPU Activity。
- CUDA Activity。
- Operator Time。
- Self CPU Time。
- CPU Total Time。
- Self CUDA Time。
- CUDA Total Time。
- Memory Profiling。
- Stack Trace。
- Tensor Shape。

#### 3.4.2 CPU Activity 与 CUDA Activity

**CPU Activity 主要分析**：

- Python 执行时间。
- PyTorch 调度时间。
- CPU 算子时间。
- CUDA API 调用时间。

**CUDA Activity 主要分析**：

- CUDA Kernel 执行时间。
- GPU 数据传输时间。
- GPU 算子执行情况。

**代码实验**：同时采集 CPU 和 CUDA Activity。

> **文件**：`performance-analysis/profiler/profiler_basic.py` ｜ **运行**：`python profiler/profiler_basic.py`

```python
import torch
from torch.profiler import (
    profile,
    ProfilerActivity
)

device = "cuda"

a = torch.randn(4096, 4096, device=device)
b = torch.randn(4096, 4096, device=device)

with profile(
    activities=[
        ProfilerActivity.CPU,
        ProfilerActivity.CUDA
    ],
    record_shapes=True,
    profile_memory=True
) as prof:

    for _ in range(10):
        c = torch.mm(a, b)

torch.cuda.synchronize()

print(
    prof.key_averages().table(
        sort_by="self_cuda_time_total",
        row_limit=20
    )
)
```

**重点观察**：

- CPU 时间。
- CUDA 时间。
- GEMM 算子执行时间。
- CUDA Kernel 数量。
- 是否出现额外的内存操作。

#### 3.4.3 Self CPU Time 与 CPU Total Time

这是必须掌握的概念。

假设：

```text
Operator A
    |
    |-- Operator B
    |
    |-- Operator C
```

假设：

- A 自身耗时 2ms。
- B 耗时 3ms。
- C 耗时 5ms。

那么：

```text
A Self CPU Time = 2ms
A CPU Total Time = 10ms
```

- **Self CPU Time**：当前算子自身的 CPU 耗时。
- **CPU Total Time**：当前算子及其子调用的 CPU 耗时。

**注意**：CPU Total Time 是 CPU 侧统计，不等于 GPU Kernel 的实际执行时间。

#### 3.4.4 Self CUDA Time 与 CUDA Total Time

同样需要理解：

- **Self CUDA Time**：当前算子直接关联的 CUDA 活动耗时。
- **CUDA Total Time**：当前算子及其子调用关联的 CUDA 活动耗时。

需要注意 CUDA 异步执行的特点：CPU 提交 CUDA Kernel 后，通常不会等待 GPU 完成。

因此：

```python
start = time.time()

y = torch.mm(a, b)

print(time.time() - start)
```

得到的时间不能代表真实 GPU 执行时间。

应该使用 `torch.cuda.synchronize()` 或者 CUDA Event 进行测量。

**实验**：比较同步前后的计时。

> **文件**：`performance-analysis/profiler/sync_timing.py` ｜ **运行**：`python profiler/sync_timing.py`

```python
import torch
import time

a = torch.randn(4096, 4096, device="cuda")
b = torch.randn(4096, 4096, device="cuda")

torch.cuda.synchronize()

start = time.perf_counter()
c = torch.mm(a, b)
cpu_elapsed = time.perf_counter() - start

torch.cuda.synchronize()

print("CPU submission time:", cpu_elapsed)

start = time.perf_counter()
c = torch.mm(a, b)
torch.cuda.synchronize()
gpu_elapsed = time.perf_counter() - start

print("Synchronized time:", gpu_elapsed)
```

#### 3.4.5 Operator Time 与 CUDA Kernel Time

必须理解这两个层级：

```text
PyTorch Operator
       |
       v
ATen Operator
       |
       v
CUDA Kernel
       |
       v
GPU Hardware Execution
```

例如：

```python
y = torch.nn.functional.softmax(x, dim=-1)
```

一个 PyTorch Softmax 算子可能调用一个或多个底层 CUDA Kernel。

因此：

- PyTorch Operator Time 不一定等于 Kernel Duration。
- 一个 Operator 可能对应多个 Kernel。
- 多个 Operator 也可能通过融合只产生一个 Kernel。
- CPU 侧的算子调用时间和 GPU 执行时间需要分开分析。

#### 3.4.6 Memory Profiling

**重点学习**：

- CPU Memory。
- CUDA Memory。
- Memory Allocation。
- Memory Deallocation。
- Tensor Allocation。
- Peak Memory。
- Memory Fragmentation。

**代码实验**：分析模型算子的显存使用。

> **文件**：`performance-analysis/profiler/memory_profile.py` ｜ **运行**：`python profiler/memory_profile.py`

```python
import torch
from torch.profiler import profile, ProfilerActivity

x = torch.randn(8192, 8192, device="cuda")

torch.cuda.reset_peak_memory_stats()

with profile(
    activities=[
        ProfilerActivity.CPU,
        ProfilerActivity.CUDA
    ],
    profile_memory=True,
    record_shapes=True
) as prof:

    y = x @ x
    z = torch.nn.functional.relu(y)

torch.cuda.synchronize()

print(
    prof.key_averages().table(
        sort_by="self_cuda_memory_usage",
        row_limit=20
    )
)

print(
    "Peak Memory:",
    torch.cuda.max_memory_allocated() / 1024**3,
    "GB"
)
```

**进一步学习**：

- 为什么频繁创建 Tensor 会产生开销？
- 为什么中间 Tensor 可能增加显存压力？
- 如何通过 In-place 操作减少显存占用？
- 如何通过 Kernel Fusion 减少中间结果？

**注意**：In-place 操作可能影响自动求导和张量别名关系，不能无条件使用。

#### 3.4.7 Tensor Shape 与 Stack Trace

开启：

```python
record_shapes=True
with_stack=True
```

**作用**：

- 记录每个算子的输入形状。
- 追踪算子调用栈。
- 找到耗时最高的 Python 代码位置。
- 分析不同 Batch Size、Sequence Length 对性能的影响。

例如，可能发现：

```text
aten::linear
    Input Shape: [32, 4096]
    Calls: 100

aten::softmax
    Input Shape: [32, 4096]
    Calls: 100

aten::matmul
    Input Shape: [32, 4096]
    Calls: 100
```

通过 Shape 可以进一步判断：

- 是否存在大量小矩阵计算。
- 是否有不合理的循环调用。
- 是否存在不必要的 Tensor 转换。
- 是否适合进行算子融合。

#### 3.4.8 Chrome Trace 导出

**代码实验**：

> **文件**：`performance-analysis/profiler/chrome_trace.py` ｜ **运行**：`python profiler/chrome_trace.py`，trace.json 用 Perfetto 打开

```python
import torch
from torch.profiler import profile, ProfilerActivity

x = torch.randn(2048, 2048, device="cuda")

with profile(
    activities=[
        ProfilerActivity.CPU,
        ProfilerActivity.CUDA
    ],
    record_shapes=True,
    with_stack=True
) as prof:

    for _ in range(10):
        y = x @ x

torch.cuda.synchronize()

prof.export_chrome_trace("trace.json")
```

导出后使用 Perfetto 打开：Perfetto Trace Viewer。

**重点观察**：

- CPU 线程执行情况。
- CUDA Kernel 时间线。
- 算子之间的调用关系。
- CPU 与 GPU 执行间隙。
- 算子执行顺序。

#### 3.4 最终验收

能够对一个 PyTorch 模型完成完整 Profiling，并回答：

1. 哪些算子最耗时？
2. 哪些算子调用次数最多？
3. Self CPU Time 和 CPU Total Time 有什么区别？
4. PyTorch 算子和 CUDA Kernel 如何对应？
5. 是否存在大量小 Kernel？
6. 是否存在不必要的 Tensor 分配？
7. 是否存在 Python 调度开销？
8. 是否存在 GPU 执行空隙？

### 3.5 大模型推理性能分析

**学习目标**：掌握 LLM 推理的核心性能指标，能够分别分析 Prefill 和 Decode 阶段的性能瓶颈，并建立延迟、吞吐量、显存和并发之间的关系。

这是本阶段最重要的模块。

#### 3.5.1 LLM 推理核心指标

**必须掌握以下指标**：

| 指标 | 英文 | 含义 |
| --- | --- | --- |
| TTFT | Time To First Token | 首 Token 延迟 |
| TPOT | Time Per Output Token | 每个输出 Token 的平均耗时 |
| ITL | Inter-Token Latency | 相邻 Token 的时间间隔 |
| Throughput | Token Throughput | Token 吞吐量 |
| Request Throughput | Request Throughput | 请求吞吐量 |
| Queue Time | Queueing Time | 请求排队时间 |
| GPU Utilization | GPU Utilization | GPU 利用率 |
| KV Cache Usage | KV Cache Usage | KV Cache 使用情况 |
| Goodput | Goodput | 满足 SLO 的有效吞吐量 |

其中：

```text
TPOT = (T_last - T_first) / (N_output - 1)
```

这是常见的首 Token 之后平均生成时间定义，具体 Benchmark 工具可能采用略有差异的统计口径。

ITL 是逐 Token 的时间间隔，通常需要看 P50、P90、P99，而不只是平均值。

#### 3.5.2 TTFT 分析

TTFT 包括：

```text
请求到达
   |
   v
排队等待
   |
   v
Tokenizer
   |
   v
调度
   |
   v
Prefill
   |
   v
首 Token 生成
   |
   v
返回用户
```

因此：

```text
TTFT = T_Queue + T_Preprocess + T_Prefill + T_FirstDecode + T_Return
```

实际统计边界取决于服务端和客户端的测量位置。

**影响 TTFT 的因素**：

- 输入 Token 数量。
- Prompt 长度。
- Batch Size。
- Prefill 计算能力。
- Attention 性能。
- Chunked Prefill。
- 请求排队时间。
- Tokenizer 耗时。
- KV Cache 分配。

**代码实验**：估算 Prefill 计算量。

假设 Transformer 模型有 L 层，隐藏维度为 H，输入长度为 S。

忽略一些偏置和归一化操作，Prefill 的主要计算量可以近似写成：

```text
F_prefill ≈ L × (24SH² + 4S²H)
```

这里假设标准 Dense Transformer，且 QKV、Attention Output 和 FFN 采用常见结构；实际数值取决于模型结构、GQA、FFN 类型等。

> **文件**：`performance-analysis/llm_perf/prefill_flops.py` ｜ **运行**：`python llm_perf/prefill_flops.py`（扫 512/2048/4096/8192）

```python
def estimate_prefill_flops(
    layers,
    seq_len,
    hidden_size
):
    L = layers
    S = seq_len
    H = hidden_size

    return L * (
        24 * S * H**2
        + 4 * S**2 * H
    )

flops = estimate_prefill_flops(
    layers=32,
    seq_len=4096,
    hidden_size=4096
)

print("Prefill FLOPs:", flops)
print("PFLOPs:", flops / 1e15)
```

**实验要求**：比较输入长度 512、2048、4096、8192 对 Prefill 计算量的影响。

#### 3.5.3 TPOT / ITL 分析

Decode 阶段每次通常生成一个 Token，需要重复执行模型前向计算。

**Decode 的主要开销**：

- 权重读取。
- KV Cache 读取。
- GEMV / GEMM。
- Attention。
- Kernel Launch。
- 调度。
- Sampling。

对于很多模型，在小 Batch Decode 下，权重读取可能成为重要瓶颈。

**代码实验**：模拟 Decode 阶段的权重读取。

> **文件**：`performance-analysis/llm_perf/decode_step.py`（下文 Batch Size 扫描片段并入） ｜ **运行**：`python llm_perf/decode_step.py`

```python
import torch
import time

# 模拟一个线性层的权重读取
H = 8192

weight = torch.randn(
    H, H,
    device="cuda",
    dtype=torch.float16
)

x = torch.randn(
    1, H,
    device="cuda",
    dtype=torch.float16
)

def decode_step():
    return torch.nn.functional.linear(x, weight)

# 预热
for _ in range(10):
    decode_step()

torch.cuda.synchronize()

start = time.perf_counter()

steps = 100

for _ in range(steps):
    y = decode_step()

torch.cuda.synchronize()

elapsed = time.perf_counter() - start

print("Average Step:", elapsed / steps * 1000, "ms")
```

**扩展实验**：改变 Batch Size。

> **文件**：并入 `并入 `performance-analysis/llm_perf/decode_step.py` ｜ **运行**：`python llm_perf/decode_step.py`

```python
for batch_size in [1, 2, 4, 8, 16, 32]:
    x = torch.randn(
        batch_size, H,
        device="cuda",
        dtype=torch.float16
    )

    # 测试每个 Batch Size 的执行时间
```

**重点观察**：

- Batch Size 增大后吞吐量如何变化。
- 单请求延迟是否增加。
- GPU 计算利用率是否提高。
- 权重读取能否被多个请求复用。

#### 3.5.4 Prefill 与 Decode 的性能差异

必须理解两者的计算特征。

| 阶段 | 计算特征 |
| --- | --- |
| **Prefill 阶段**（通常偏计算密集） | 一次处理大量输入 Token；大矩阵乘法占比较高；Attention 计算量较大；更容易利用 Tensor Core；长上下文会带来较大的计算和显存压力 |
| **Decode 阶段**（通常偏访存敏感） | 每次生成少量 Token；反复读取模型权重；读取历史 KV Cache；小 Batch 时计算并行度不足；更容易受到显存带宽和调度开销影响 |

但这不是绝对规律。大 Batch Decode、不同模型结构和不同 Attention 实现都可能改变瓶颈。

#### 3.5.5 KV Cache 性能分析

**必须掌握**：

- KV Cache Memory。
- KV Cache Block。
- KV Cache Usage。
- KV Cache Fragmentation。
- KV Cache Hit Rate。
- Prefix Caching。
- KV Cache Eviction。
- KV Cache Offloading。

KV Cache 显存估算公式：

```text
M_KV = 2 × L × B × S × H_kv × D × Bytes
```

其中：

- 2：Key 和 Value。
- L：Transformer 层数。
- B：Batch Size。
- S：缓存 Token 数。
- `H_kv`：KV Head 数。
- D：每个 Head 的维度。
- Bytes：每个元素的字节数。

**代码实验**：KV Cache 显存计算器。

> **文件**：`performance-analysis/llm_perf/kv_cache_memory.py` ｜ **运行**：`python llm_perf/kv_cache_memory.py`

```python
def kv_cache_memory(
    layers,
    batch_size,
    seq_len,
    num_kv_heads,
    head_dim,
    dtype_bytes=2
):
    total_bytes = (
        2
        * layers
        * batch_size
        * seq_len
        * num_kv_heads
        * head_dim
        * dtype_bytes
    )

    return total_bytes

memory = kv_cache_memory(
    layers=32,
    batch_size=32,
    seq_len=8192,
    num_kv_heads=8,
    head_dim=128,
    dtype_bytes=2
)

print("KV Cache GB:", memory / 1024**3)
```

**进一步实验**：

1. 修改 Batch Size。
2. 修改 Context Length。
3. 修改 KV Head 数量。
4. 比较 MHA、MQA、GQA 的 KV Cache 显存。
5. 估算最大并发请求数量。

#### 3.5.6 Continuous Batching 性能分析

**学习**：

- Static Batching。
- Dynamic Batching。
- Continuous Batching。
- Request Admission。
- Request Scheduling。
- Batch Formation。
- Request Preemption。

**重点理解**：

传统 Static Batching：

```text
Request A ──────── 完成
Request B ───────────── 完成
Request C ───── 完成
                   |
                   v
              Batch 结束
```

Continuous Batching：

```text
Request A ───── 完成
Request B ───────────── 完成
Request C ───── 完成
     |             |
新请求进入       新请求进入
     |             |
     v             v
持续动态调度和执行
```

**需要理解**：

- 为什么 Continuous Batching 能提高 GPU 利用率？
- 为什么它会影响 TPOT？
- 长短请求混合时有什么问题？
- KV Cache 不足时如何调度？
- 为什么增加 Batch Size 不一定提高 Goodput？

#### 3.5.7 Chunked Prefill 性能分析

Chunked Prefill 将长 Prompt 切分为多个 Chunk 处理。

**重点学习**：

- Chunk Size。
- Prefill / Decode 调度。
- 长短请求混合。
- TTFT。
- TPOT。
- GPU 资源竞争。

**实验**：使用 vLLM 对比。

基础配置：

```bash
vllm serve Qwen/Qwen3-8B \
    --max-model-len 8192
```

与开启 Chunked Prefill 的配置：

```bash
vllm serve Qwen/Qwen3-8B \
    --max-model-len 8192 \
    --enable-chunked-prefill \
    --max-num-batched-tokens 2048
```

**注意**：具体参数支持情况和默认值应以实际安装的 vLLM 版本为准。

**构造混合请求**：

| 请求 | 输入长度 | 输出长度 |
| --- | --- | --- |
| A | 512 | 128 |
| B | 4096 | 128 |
| C | 8192 | 128 |
| D | 512 | 512 |
| E | 4096 | 512 |

**分别比较**：

- TTFT。
- TPOT。
- P99 ITL。
- Throughput。
- GPU Utilization。

#### 3.5.8 Goodput 分析

Goodput 是满足延迟服务等级要求的有效吞吐量。

例如：系统处理了 1000 个请求，但其中 200 个请求违反延迟 SLO，那么有效请求数只有 800 个。

```text
Goodput = 满足 SLO 的有效请求数 / 单位时间
```

**需要理解**：

- 为什么最大 Throughput 不一定意味着最大 Goodput？
- 为什么 P99 延迟比平均延迟更重要？
- 如何定义 TTFT SLO？
- 如何定义 TPOT SLO？
- 如何根据业务目标进行吞吐量调优？

#### 3.5 最终验收

能够分析一个 LLM 推理服务：

1. 解释 TTFT、TPOT、ITL 的区别。
2. 分析 Prefill 和 Decode 的性能差异。
3. 估算 Prefill 计算量。
4. 估算 KV Cache 显存。
5. 分析 Batch Size 对吞吐和延迟的影响。
6. 分析 Continuous Batching 的收益与代价。
7. 分析 Chunked Prefill 对长短请求混合场景的影响。
8. 解释 Throughput 和 Goodput 的区别。

### 3.6 实战项目：Qwen 大模型推理性能诊断与优化

> 本阶段核心项目

**项目名称**：Qwen 大模型推理性能诊断与优化

**技术栈**：

- 模型：Qwen3-8B（也可以使用其他可用的 Qwen 模型）
- 推理框架：vLLM
- 算子分析：Nsight Compute
- 系统分析：Nsight Systems
- 算子分析：PyTorch Profiler
- 性能测试：vLLM Benchmark
- 数据处理：Python、Pandas、Matplotlib

**项目目标**：完整经历一次 AI Infra 性能优化流程。

```text
部署模型
   |
   v
构造 Benchmark
   |
   v
采集性能指标
   |
   v
Nsight Systems 分析
   |
   v
找到性能热点
   |
   v
Nsight Compute 分析
   |
   v
判断瓶颈类型
   |
   v
制定优化方案
   |
   v
修改参数 / 代码
   |
   v
重新测试
   |
   v
生成性能优化报告
```

#### 3.6.1 实验环境准备

**建议使用以下环境**：

| 配置 | 推荐 |
| --- | --- |
| GPU | RTX 5060 Laptop 或云端 NVIDIA GPU |
| CUDA | 与 PyTorch、驱动兼容的版本 |
| Python | 3.10～3.12 |
| PyTorch | 与 CUDA 版本匹配 |
| vLLM | 选择支持当前 GPU 的版本 |
| Nsight Systems | 与驱动兼容 |
| Nsight Compute | 与 GPU 架构兼容 |

**注意**：RTX 5060 Laptop 显存可能不足以完整运行部分模型配置，建议优先使用云端 GPU，或者选择更小的模型。

**安装**：

```bash
pip install vllm
pip install pandas matplotlib
pip install nvtx
```

**验证**：

> **文件**：`performance-analysis/qwen_project/check_env.py` ｜ **运行**：`python qwen_project/check_env.py`

```python
import torch

print("CUDA:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
print("Capability:", torch.cuda.get_device_capability(0))
print("Memory:", torch.cuda.get_device_properties(0).total_memory / 1024**3)
```

#### 3.6.2 部署 Qwen 模型

**启动服务**：

```bash
vllm serve Qwen/Qwen3-8B \
    --host 0.0.0.0 \
    --port 8000 \
    --dtype half \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.85
```

具体参数需要根据 GPU 显存、模型支持情况和 vLLM 版本调整。

**验证服务**：

```bash
curl http://localhost:8000/v1/models
```

**发送请求**：

> **文件**：`performance-analysis/qwen_project/client.py`（先 `pip install openai`） ｜ **运行**：vLLM 服务启动后 `python qwen_project/client.py`

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY"
)

response = client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=[
        {
            "role": "user",
            "content": "解释一下 GPU Memory Bound。"
        }
    ],
    max_tokens=256,
    temperature=0
)

print(response.choices[0].message.content)
```

**需要理解**：

- 模型加载耗时。
- GPU 权重显存占用。
- KV Cache 初始化。
- 最大上下文长度。
- 最大并发请求数。
- GPU Memory Utilization。

#### 3.6.3 构造标准 Benchmark

不要只发送几条请求就判断模型性能。

**必须建立固定测试集**。

**建议设计以下实验**：

| 实验 | 输入 Token | 输出 Token | 并发数 |
| --- | --- | --- | --- |
| A | 512 | 128 | 1 |
| B | 2048 | 128 | 1 |
| C | 4096 | 128 | 1 |
| D | 512 | 128 | 8 |
| E | 512 | 128 | 32 |
| F | 2048 | 512 | 8 |
| G | 4096 | 512 | 16 |

使用 vLLM 自带的 Benchmark 工具。

例如：

```bash
vllm bench serve \
    --backend openai \
    --model Qwen/Qwen3-8B \
    --base-url http://localhost:8000 \
    --dataset-name random \
    --random-input-len 2048 \
    --random-output-len 128 \
    --num-prompts 100 \
    --max-concurrency 8
```

不同版本的参数可能有差异，使用以下命令确认当前版本支持的参数：

```bash
vllm bench serve --help
```

**每组实验需要记录**：

- TTFT。
- TPOT。
- ITL。
- Request Throughput。
- Output Token Throughput。
- P50 TTFT。
- P99 TTFT。
- P50 TPOT。
- P99 TPOT。

#### 3.6.4 编写性能数据分析脚本

将每次 Benchmark 的结果整理为 CSV：

```text
experiment,input_len,output_len,concurrency,ttft_ms,tpot_ms,throughput
A,512,128,1,120,25,40
B,2048,128,1,220,26,38
C,4096,128,1,400,27,37
D,512,128,8,150,15,500
E,512,128,32,300,18,1500
```

以上数据仅用于演示数据处理，不代表实际测试结果。

**编写分析脚本**：

> **文件**：`performance-analysis/qwen_project/analyze_results.py` ｜ **运行**：整理 benchmark.csv 后 `python qwen_project/analyze_results.py`

```python
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("benchmark.csv")

print(df.describe())

# 输入长度与 TTFT
plt.figure()
plt.plot(
    df["input_len"],
    df["ttft_ms"],
    marker="o"
)
plt.xlabel("Input Tokens")
plt.ylabel("TTFT (ms)")
plt.title("Input Length vs TTFT")
plt.grid()
plt.savefig("ttft.png")

# 并发数与吞吐量
plt.figure()
plt.plot(
    df["concurrency"],
    df["throughput"],
    marker="o"
)
plt.xlabel("Concurrency")
plt.ylabel("Throughput")
plt.title("Concurrency vs Throughput")
plt.grid()
plt.savefig("throughput.png")

# 并发数与 TPOT
plt.figure()
plt.plot(
    df["concurrency"],
    df["tpot_ms"],
    marker="o"
)
plt.xlabel("Concurrency")
plt.ylabel("TPOT (ms)")
plt.title("Concurrency vs TPOT")
plt.grid()
plt.savefig("tpot.png")
```

**重点分析**：

1. 输入长度增加，TTFT 如何变化？
2. 并发数增加，吞吐量如何变化？
3. 并发数增加，TPOT 是否恶化？
4. 是否存在吞吐量拐点？
5. 是否存在延迟 SLO 被突破的情况？

#### 3.6.5 使用 Nsight Systems 分析完整推理过程

这是整个项目的关键步骤。

**使用**：

```bash
nsys profile \
    --trace=cuda,nvtx,osrt \
    --sample=none \
    -o qwen_inference \
    python client.py
```

这里的 `client.py` 是向已经启动的 vLLM 服务发送请求的客户端。

**需要注意**：这种方式主要采集客户端进程，不能保证自动采集远端服务进程的 GPU Kernel。对于本机服务，需要对服务进程本身进行 Profiling；对于远程服务，需要在服务所在机器上采集。

**重点分析**：

| 分析内容 | 需要找到的问题 |
| --- | --- |
| CPU Timeline | CPU 调度是否过慢 |
| GPU Timeline | GPU 是否存在空闲 |
| Kernel Timeline | 哪些 Kernel 最耗时 |
| CUDA API | 是否存在大量 API 调用 |
| CUDA Stream | 是否存在执行阻塞 |
| Memcpy | 是否存在大量数据传输 |
| Synchronization | 是否存在同步等待 |
| NCCL | 是否存在通信等待 |

建议为服务端不同阶段增加 NVTX 标记，区分：

```text
Request Admission
      |
      v
Scheduler
      |
      v
Prefill
      |
      v
Decode
      |
      v
Sampling
      |
      v
Response
```

**阶段验收**：输出一张 Nsight Systems 时间线截图，并标注出至少三个值得分析的性能问题。

#### 3.6.6 找出耗时最高的 CUDA Kernel

使用 Nsight Systems 先找出热点 Kernel。

例如，可能观察到：

```text
Kernel Name                  Duration
------------------------------------------------
GEMM                         120 us
FlashAttention                80 us
RMSNorm                       15 us
Softmax                       10 us
Sampling                       5 us
```

这里是示意数据。

**筛选耗时最高的 Kernel，记录**：

- Kernel 名称。
- 调用次数。
- 平均耗时。
- 总耗时。
- 对应的模型算子。
- 所属阶段（Prefill / Decode）。

然后使用 Nsight Compute 深入分析：

```bash
ncu \
    --set basic \
    --target-processes all \
    -o qwen_kernel \
    python server_or_kernel_test.py
```

实际分析线上服务时，也可以对服务进程进行 Attach 或使用支持的进程采集方式。

**注意**：不要直接对整个高并发服务执行 `--set full`，全面采集可能带来很大的运行开销，甚至影响服务稳定性。优先使用轻量指标筛选，再针对单个 Kernel 深入分析。

#### 3.6.7 判断性能瓶颈

**建立统一的诊断表**：

| 现象 | 可能瓶颈 | 优化方向 |
| --- | --- | --- |
| SM Throughput 高 | 计算资源受限 | Tensor Core、算子优化 |
| DRAM Throughput 高 | 显存带宽受限 | 减少访存、算子融合 |
| Occupancy 低 | GPU 并行度不足 | 调整 Block、减少资源占用 |
| Long Scoreboard 高 | 内存依赖等待 | 优化访存和数据复用 |
| Kernel 数量过多 | Launch 开销 | Kernel Fusion、CUDA Graph |
| GPU 经常空闲 | CPU 调度或任务供给不足 | 优化 Scheduler |
| NCCL 等待明显 | 通信暴露 | 通信与计算重叠 |
| KV Cache 使用率高 | KV Cache 容量不足 | 调整并发、缓存管理 |

**这里需要特别强调：不能仅凭单个指标判断瓶颈。**

例如：

- GPU Utilization 低，不一定意味着 CPU 瓶颈。
- Occupancy 低，不一定意味着 Kernel 性能差。
- DRAM Throughput 低，不一定意味着没有访存瓶颈。
- SM Throughput 高，不一定意味着 Tensor Core 利用充分。

需要综合 Kernel Duration、Warp Stall、Memory Throughput、Occupancy 和时间线进行判断。

#### 3.6.8 制定优化方案

根据前面的诊断结果，选择对应的优化方案。

建议完成以下四组实验。

**实验一：CUDA Graph 优化**

目标：降低 CPU Kernel Launch 开销。

对比：

```text
CUDA Graph 关闭
CUDA Graph 开启
```

重点观察：

- TTFT。
- TPOT。
- GPU Kernel 数量。
- CPU 调度耗时。
- GPU 空闲间隙。

**实验二：Chunked Prefill 优化**

目标：改善长短请求混合场景。

对比：

```text
Chunked Prefill 关闭
Chunked Prefill 开启
```

重点观察：

- 长请求 TTFT。
- 短请求 TTFT。
- P99 TPOT。
- 整体吞吐量。

**实验三：Continuous Batching 优化**

目标：提高 GPU 利用率和整体吞吐量。

改变：

```text
max_num_seqs = 8
max_num_seqs = 16
max_num_seqs = 32
max_num_seqs = 64
```

具体支持范围取决于硬件显存和 vLLM 版本。

重点观察：

- 最大并发。
- GPU Utilization。
- KV Cache Usage。
- TPOT。
- Goodput。

**实验四：Attention 算子优化**

目标：理解不同 Attention Backend 对性能的影响。

重点学习：

- FlashAttention。
- FlashInfer。
- Triton Attention。
- PagedAttention。

首先分析当前推理框架使用的 Attention Backend，再选择支持的替代实现进行对照。

不要在不确认硬件和模型兼容性的情况下强制指定 Backend。

#### 3.6.9 输出性能优化报告

最终需要形成一份工程化报告。

**建议采用以下结构**：

**《Qwen 大模型推理性能诊断与优化报告》**

1. **实验环境**：GPU、GPU 显存、CUDA、PyTorch、vLLM、模型、推理精度。
2. **Benchmark 测试方案**：输入长度、输出长度、并发数量、请求数量、测试轮数、预热次数。
3. **Baseline 性能数据**：

| 指标 | 优化前 |
| --- | --- |
| TTFT P50 | |
| TTFT P99 | |
| TPOT P50 | |
| TPOT P99 | |
| Request Throughput | |
| Output Token Throughput | |
| GPU Utilization | |
| KV Cache Usage | |

4. **性能瓶颈分析**：

- 4.1 Nsight Systems：CPU 调度耗时、GPU 空闲时间、Kernel Launch 开销、H2D / D2H 开销、Stream 执行情况。
- 4.2 Nsight Compute：热点 Kernel、Kernel Duration、SM Throughput、DRAM Throughput、Occupancy、Register Usage、Warp Stall。
- 4.3 PyTorch Profiler：Top 10 耗时算子、Self CPU Time、Self CUDA Time、算子调用次数、显存分配情况。

5. **优化方案**：

| 优化项 | 优化原理 | 实施方式 |
| --- | --- | --- |
| 优化一 | | |
| 优化二 | | |
| 优化三 | | |

6. **优化结果**：

| 指标 | 优化前 | 优化后 | 变化 |
| --- | --- | --- | --- |
| TTFT P50 | | | |
| TTFT P99 | | | |
| TPOT P50 | | | |
| TPOT P99 | | | |
| Output Throughput | | | |
| Goodput | | | |

7. **结论**：核心性能瓶颈、最有效的优化措施、优化收益、仍然存在的问题、后续优化方向。

**注意**：所有结果必须来自实际测试，不要为了报告完整而填写虚构的优化收益。

**阶段验收**：不仅能使用 Profiling 工具，还能根据数据解释性能瓶颈，并提出有针对性的优化方案。

---

## 第四阶段：推理引擎源码（15%）

> 重要优先级 · 建议 2～3 周

**阶段目标**：从会使用 vLLM、SGLang 部署模型，提升到能够阅读推理引擎源码、理解调度与 KV Cache 管理机制，并能修改核心模块、验证优化效果。

本阶段以 vLLM 为主线，SGLang 为对比学习对象。

**建议学习顺序**：

1. 4.1：vLLM 整体架构与请求生命周期
2. 4.2：Scheduler 调度机制
3. 4.3：PagedAttention 与 KV Cache
4. 4.4：推理加速技术
5. 4.5：SGLang 核心架构
6. 4.6：推理引擎源码实战

### 4.1 vLLM 整体架构

**学习目标**：能够从 HTTP 请求入口一直追踪到 GPU Kernel 执行，再到 Token 返回，理解各个模块的职责和调用关系。

#### 4.1.1 理解 vLLM 整体架构

首先需要理解以下核心模块。

| 模块 | 核心职责 | 必须掌握的内容 |
| --- | --- | --- |
| API Server | 对外提供服务 | HTTP、OpenAI API、流式输出 |
| AsyncLLM | 异步推理入口 | 请求提交、异步调度 |
| Engine Core | 推理引擎核心 | 请求管理、调度与执行协调 |
| Scheduler | 请求调度 | Prefill、Decode、批次管理 |
| Model Runner | 模型执行 | 模型 Forward、Batch 构造 |
| Worker | GPU 执行单元 | GPU 初始化、模型加载 |
| Executor | 执行协调 | 单卡、多卡执行 |
| KV Cache Manager | KV Cache 管理 | Block 分配、释放、复用 |
| Attention Backend | Attention 计算 | FlashAttention、FlashInfer 等 |
| Sampling | Token 采样 | TopK、TopP、Temperature |

**注意**：不同 vLLM 版本的模块划分存在变化。学习时必须固定一个代码版本，不能把不同版本的架构混在一起。

#### 4.1.2 搭建 vLLM 源码阅读环境

建议固定一个 vLLM 版本，例如选择一个稳定的 v0.10.x 版本作为源码学习基线。

先获取源码：

```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm

# 查看版本
git checkout v0.10.2

# 查看源码目录
tree -L 2 vllm/
```

重点关注以下目录：

```text
vllm/
├── entrypoints/
│   └── openai/
├── v1/
│   ├── engine/
│   ├── core/
│   ├── worker/
│   └── executor/
├── model_executor/
│   ├── models/
│   ├── layers/
│   └── sampling_metadata.py
├── attention/
├── v1/attention/
└── config.py
```

**说明**：以上是阅读时需要重点寻找的模块方向，实际文件路径和类名应以 checkout 后的代码为准。

#### 4.1.3 研究一次请求的完整生命周期

需要完整理解以下执行链路：

```text
Client Request
  OpenAI-compatible HTTP 请求
      ↓
API Server
  请求校验、Tokenizer、流式响应
      ↓
Engine Core / AsyncLLM
  请求提交、异步执行与结果管理
      ↓
Scheduler
  选择本轮执行的请求、Token 数量和调度阶段
      ↓
KV Cache Manager
  申请、管理、复用 KV Cache Blocks
      ↓
Model Runner / Worker
  准备输入、执行模型 Forward
      ↓
Attention Backend / GPU Kernels
  Attention、GEMM、RMSNorm 等 GPU 算子
      ↓
Sampler
  采样下一个 Token
      ↓
Token Output
  Detokenize、流式返回客户端
```

**注意**：这是一张逻辑流程图，不代表所有 vLLM 版本内部都采用完全相同的同步调用顺序。尤其是异步调度、执行和输出处理可能并行进行。

#### 4.1.4 源码阅读任务

按以下顺序阅读，不要一开始就通读整个仓库。

| 阅读对象 | 重点研究问题 |
| --- | --- |
| OpenAI API Server | 请求如何进入推理引擎？ |
| AsyncLLM | 如何提交和管理异步请求？ |
| Engine Core | 谁负责协调 Scheduler 和 Executor？ |
| Scheduler | 如何构造 SchedulerOutput？ |
| Model Runner | 如何把调度结果转换为模型输入？ |
| Worker | 如何加载模型和执行计算？ |
| Sampling | 如何从 Logits 得到 Token？ |

可以使用以下命令搜索关键类：

```bash
# 搜索 Scheduler
grep -R "class Scheduler" -n vllm/

# 搜索 Model Runner
grep -R "class GPUModelRunner" -n vllm/

# 搜索 AsyncLLM
grep -R "class AsyncLLM" -n vllm/

# 搜索 KV Cache Manager
grep -R "class KVCacheManager" -n vllm/
```

#### 4.1.5 代码实验：追踪一次推理请求

使用 vLLM 启动模型：

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
    --host 0.0.0.0 \
    --port 8000 \
    --max-model-len 4096
```

发送请求：

> **文件**：`engine-source-lab/vllm/stream_client.py` ｜ **运行**：vLLM 服务启动后 `python vllm/stream_client.py`

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY"
)

response = client.chat.completions.create(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    messages=[
        {"role": "user", "content": "解释一下 Transformer"}
    ],
    max_tokens=128,
    stream=True
)

for chunk in response:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

进一步在源码中添加日志：

> **用法**：将打印语句添加到 vLLM 源码对应位置（变量名以当前版本为准），追踪请求生命周期

```python
print("request_id:", request_id)
print("prompt_token_ids:", prompt_token_ids)
print("scheduled_token_count:", scheduled_token_count)
```

具体变量名根据当前版本的实现调整。

**实验要求**：

1. 记录请求进入 API Server 的位置。
2. 找到请求进入 Engine Core 的位置。
3. 找到 Scheduler 处理请求的位置。
4. 找到 Model Runner 执行 Forward 的位置。
5. 找到 Sampling 生成 Token 的位置。
6. 找到 Token 返回客户端的位置。

#### 4.1.6 阶段验收

你必须能够独立回答：

- vLLM 的 API Server 和 Engine Core 分别负责什么？
- Scheduler 为什么不直接执行 GPU Kernel？
- Model Runner 和 Worker 有什么区别？
- Executor 的作用是什么？
- KV Cache Manager 在什么时候分配显存？
- Attention Backend 如何选择？
- 一个 Token 从模型输出到客户端，需要经过哪些模块？

**最终产出**：一张自己绘制的 vLLM 源码架构图，以及一份完整请求生命周期源码调用链。

### 4.2 Scheduler 调度机制

**学习目标**：理解推理引擎如何管理请求队列、组织动态 Batch、调度 Prefill 和 Decode，以及如何在显存不足时进行请求抢占。

这是推理引擎中最值得深入阅读的模块之一。

#### 4.2.1 理解 Scheduler 的核心职责

首先理解 Scheduler 每轮迭代需要解决的问题：

1. 当前有哪些等待执行的请求？
2. 哪些请求应该进入本轮 Batch？
3. 每个请求本轮需要计算多少 Token？
4. KV Cache 是否有足够的 Block？
5. 是执行 Prefill 还是 Decode？
6. 是否需要抢占正在运行的请求？
7. 如何兼顾 TTFT 和 TPOT？

可以将 Scheduler 理解成 GPU 推理资源的调度器。

它并不直接执行模型计算，而是决定本轮应该让哪些请求参与计算，以及需要准备哪些执行数据。

#### 4.2.2 学习 Request 生命周期

首先掌握请求状态变化。

典型状态包括：

| 状态 | 含义 |
| --- | --- |
| WAITING | 等待调度 |
| RUNNING | 正在执行 |
| PREEMPTED | 被抢占，等待重新调度 |
| FINISHED | 请求完成 |

不同版本可能使用不同的状态枚举和状态转换逻辑，需要结合源码确认。

**建议自己使用 Python 实现一个简化版请求管理器**：

> **文件**：`engine-source-lab/scheduler/request_manager.py` ｜ **运行**：`python scheduler/request_manager.py`

```python
from enum import Enum
from dataclasses import dataclass

class RequestStatus(Enum):
    WAITING = 0
    RUNNING = 1
    PREEMPTED = 2
    FINISHED = 3

@dataclass
class Request:
    request_id: str
    prompt_tokens: int
    generated_tokens: int = 0
    max_tokens: int = 128
    status: RequestStatus = RequestStatus.WAITING

class RequestManager:

    def __init__(self):
        self.waiting = []
        self.running = []

    def add_request(self, request):
        self.waiting.append(request)

    def schedule(self, max_batch_size):
        selected = self.waiting[:max_batch_size]

        for req in selected:
            req.status = RequestStatus.RUNNING

        self.waiting = self.waiting[max_batch_size:]
        self.running.extend(selected)

        return selected

    def finish(self, request):
        request.status = RequestStatus.FINISHED
        self.running.remove(request)

manager = RequestManager()

for i in range(5):
    manager.add_request(
        Request(f"req-{i}", prompt_tokens=100)
    )

batch = manager.schedule(2)

for req in batch:
    print(req.request_id, req.status)
```

**进一步实验**：

- 添加请求优先级。
- 添加请求最大等待时间。
- 添加请求超时机制。
- 添加抢占与恢复机制。
- 记录每个请求的等待时间。

目的不是复刻 vLLM，而是先理解请求调度的数据结构和状态变化。

#### 4.2.3 FCFS 与 Priority Scheduling

重点理解两种基础调度算法。

**FCFS（First Come First Served）**：按照请求进入队列的时间顺序执行。

> **文件**：`engine-source-lab/scheduler/fcfs_scheduler.py` ｜ **运行**：`python scheduler/fcfs_scheduler.py`

```python
class FCFSScheduler:

    def __init__(self):
        self.queue = []

    def add(self, request):
        self.queue.append(request)

    def schedule(self, batch_size):
        batch = self.queue[:batch_size]
        self.queue = self.queue[batch_size:]
        return batch
```

**需要分析**：

- 为什么 FCFS 实现简单？
- 长请求为什么可能影响短请求？
- 请求到达顺序是否等于最优执行顺序？

**Priority Scheduling**：按照请求优先级调度。

> **文件**：`engine-source-lab/scheduler/priority_scheduler.py` ｜ **运行**：`python scheduler/priority_scheduler.py`

```python
import heapq

class PriorityScheduler:

    def __init__(self):
        self.queue = []
        self.counter = 0

    def add(self, priority, request):
        heapq.heappush(
            self.queue,
            (priority, self.counter, request)
        )
        self.counter += 1

    def schedule(self, batch_size):
        batch = []

        for _ in range(min(batch_size, len(self.queue))):
            batch.append(heapq.heappop(self.queue)[2])

        return batch
```

**重点研究**：

- 高优先级请求如何插队？
- 如何避免低优先级请求长期饥饿？
- 优先级调度如何影响整体吞吐量？

#### 4.2.4 Continuous Batching

这是必须掌握的核心技术。

**传统 Static Batching**：

- 多个请求组成固定 Batch。
- 请求需要等待整个 Batch 执行结束。
- 某个请求提前结束，计算资源可能无法及时被其他请求利用。

**Continuous Batching**：

- 每轮 Decode 迭代都可以重新调整 Batch。
- 完成的请求退出。
- 新请求可以进入。
- 不同请求可以拥有不同生成长度。

**用代码模拟**：

> **文件**：`engine-source-lab/scheduler/continuous_batching.py`（下文实验数据片段并入） ｜ **运行**：`python scheduler/continuous_batching.py`

```python
class ContinuousBatching:

    def __init__(self, max_batch_size):
        self.max_batch_size = max_batch_size
        self.running = []
        self.waiting = []

    def add_request(self, request):
        self.waiting.append(request)

    def step(self):
        # 移除已完成请求
        self.running = [
            r for r in self.running
            if r["remaining"] > 0
        ]

        # 填充空闲位置
        while (
            len(self.running) < self.max_batch_size
            and self.waiting
        ):
            self.running.append(
                self.waiting.pop(0)
            )

        # 模拟每个请求生成一个 Token
        for req in self.running:
            req["remaining"] -= 1

        return self.running
```

**实验数据**：

> **文件**：并入 `engine-source-lab/scheduler/continuous_batching.py` ｜ **运行**：`python scheduler/continuous_batching.py`

```python
requests = [
    {"id": "A", "remaining": 2},
    {"id": "B", "remaining": 5},
    {"id": "C", "remaining": 3},
    {"id": "D", "remaining": 4},
]
```

修改代码，分别模拟 Static Batching 和 Continuous Batching。

**记录**：

- 每轮活跃请求数量。
- GPU Batch Size。
- 请求完成时间。
- 平均请求等待时间。
- 总 Token 吞吐量。

**注意**：这个实验只模拟调度，不代表真实 GPU 性能。真实性能需要通过 vLLM Benchmark 验证。

#### 4.2.5 Prefill 和 Decode 调度

必须深入理解两个阶段的工作负载差异。

| 阶段 | 工作负载特征 |
| --- | --- |
| **Prefill**（计算密集型倾向） | 一次处理 Prompt；大规模矩阵计算；计算并写入 KV Cache；长上下文占用较多计算资源 |
| **Decode**（访存密集型倾向） | 每轮生成 Token；读取历史 KV Cache；逐步追加 KV；对 TPOT 比较敏感 |

**重点学习**：

- Prefill Scheduling。
- Decode Scheduling。
- Mixed Batch。
- Chunked Prefill。
- Max Num Batched Tokens。
- Max Num Seqs。

**代码实验**：模拟 Prefill 与 Decode 混合调度。

> **文件**：`engine-source-lab/scheduler/prefill_decode_schedule.py` ｜ **运行**：`python scheduler/prefill_decode_schedule.py`

```python
requests = [
    {"id": "A", "stage": "prefill", "tokens": 1024},
    {"id": "B", "stage": "decode", "tokens": 1},
    {"id": "C", "stage": "prefill", "tokens": 512},
    {"id": "D", "stage": "decode", "tokens": 1},
]

def schedule(requests, max_tokens):
    selected = []
    used_tokens = 0

    for req in requests:
        if used_tokens + req["tokens"] <= max_tokens:
            selected.append(req)
            used_tokens += req["tokens"]

    return selected
```

**进一步修改**：

- Decode 请求设置更高的调度优先级。
- 限制 Prefill 最大 Token 数。
- 引入 Chunked Prefill。
- 比较不同策略对短请求 TTFT 和长请求 TPOT 的影响。

#### 4.2.6 Chunked Prefill

理解为什么需要 Chunked Prefill。

例如一个请求包含 8192 个 Prompt Tokens：

传统方式可能一次处理整个 Prompt。

Chunked Prefill 可以把它分成多个 Chunk：

> **文件**：`engine-source-lab/scheduler/chunked_prefill.py` ｜ **运行**：`python scheduler/chunked_prefill.py`

```python
def split_prompt(total_tokens, chunk_size):
    chunks = []

    for start in range(0, total_tokens, chunk_size):
        end = min(start + chunk_size, total_tokens)
        chunks.append((start, end))

    return chunks

chunks = split_prompt(
    total_tokens=8192,
    chunk_size=1024
)

print(chunks)
```

输出：

```text
[
 (0, 1024),
 (1024, 2048),
 (2048, 3072),
 ...
 (7168, 8192)
]
```

**必须理解**：

1. 为什么长 Prefill 会影响 Decode？
2. Chunked Prefill 如何减少单轮计算量？
3. Chunk Size 如何影响调度效率？
4. Chunk Size 过小会带来什么开销？
5. 如何平衡 TTFT、TPOT 和整体 Throughput？

#### 4.2.7 Preemption 与请求抢占

**学习**：

- 为什么需要 Preemption？
- GPU KV Cache 不足时怎么办？
- 被抢占的请求如何恢复？
- Recompute 与 Swap 有什么区别？
- 抢占对 TTFT 和吞吐量有什么影响？

**自己实现一个简化版抢占逻辑**：

> **文件**：`engine-source-lab/scheduler/preemption.py`（片段：按 4.2.7 要求扩展优先级/长度抢占） ｜ **运行**：`python scheduler/preemption.py`

```python
def allocate_blocks(request, free_blocks):
    if free_blocks >= request["required_blocks"]:
        request["status"] = "RUNNING"
        return free_blocks - request["required_blocks"]

    return None

def preempt(request):
    request["status"] = "PREEMPTED"
    request["cached_blocks"] = 0
```

**进一步实现**：

- 按请求优先级抢占。
- 按请求长度抢占。
- 按剩余生成 Token 数抢占。
- 被抢占请求重新进入等待队列。

**注意**：这里是教学模型。vLLM 不同版本的抢占和恢复策略可能不同，不应把这个简化实现当作真实源码。

#### 4.2.8 vLLM 源码阅读

**重点寻找以下实现**：

| 源码对象 | 阅读重点 |
| --- | --- |
| vllm/v1/core/sched/ | Scheduler 核心逻辑 |
| scheduler.py | 请求调度 |
| vllm/v1/core/sched/output.py | 调度结果结构 |
| vllm/v1/request.py | 请求数据结构 |
| vllm/config.py | 调度参数配置 |

推荐使用：

```bash
grep -R "class Scheduler" -n vllm/v1/
grep -R "def schedule" -n vllm/v1/core/
grep -R "PREEMPTED" -n vllm/
grep -R "chunked_prefill" -n vllm/
```

路径和命名以实际 checkout 的版本为准。

#### 4.2.9 阶段验收

你需要能够回答：

1. Continuous Batching 和 Static Batching 的区别？
2. 为什么 Prefill 和 Decode 的调度需求不同？
3. Chunked Prefill 解决了什么问题？
4. KV Cache 不足时 Scheduler 如何处理？
5. Preemption 和 Recompute 有什么区别？
6. 如何设计一个兼顾 TTFT 和 TPOT 的调度策略？
7. 如何避免长请求影响短请求？

**最终产出**：一个简化版 Continuous Batching Scheduler，以及一份 vLLM Scheduler 源码分析文档。

### 4.3 PagedAttention 和 KV Cache

**学习目标**：理解 KV Cache 的内存布局、Block 管理和分配释放机制，能够分析 KV Cache 对显存占用及并发能力的影响。

这是整个推理引擎源码阶段最重要的模块之一。

#### 4.3.1 理解 KV Cache 的数学原理

首先理解 Transformer Attention：

```text
Q = X × W_Q
K = X × W_K
V = X × W_V
```

Attention：

```text
Attention(Q, K, V) = Softmax( QK^T / √d_k ) × V
```

在自回归生成过程中，每生成一个 Token，都需要使用之前 Token 的 K、V。

如果每次都重新计算历史 Token 的 K、V，计算成本会非常高。

因此使用 KV Cache 保存历史结果。

**学习以下概念**：

- Key Cache。
- Value Cache。
- KV Cache Shape。
- Batch Dimension。
- Sequence Dimension。
- Head Dimension。
- GQA / MQA 对 KV Cache 的影响。
- KV Cache 显存占用。

#### 4.3.2 使用 Python 计算 KV Cache 显存

必须掌握 KV Cache 显存估算。

常见公式：

```text
M_KV = 2 × L × B × S × H_kv × D × Bytes
```

其中：

- `L`：Transformer 层数。
- `B`：Batch Size。
- `S`：Sequence Length。
- `H_kv`：KV Head 数量。
- `D`：每个 Head 的维度。
- Bytes：每个元素占用的字节数。
- 2：分别表示 K 和 V。

**编写计算器**：

> **文件**：`engine-source-lab/kv_cache/kv_cache_calc.py` ｜ **运行**：`python kv_cache/kv_cache_calc.py`

```python
def calculate_kv_cache(
    layers,
    batch_size,
    seq_len,
    kv_heads,
    head_dim,
    bytes_per_element=2
):
    total_bytes = (
        2
        * layers
        * batch_size
        * seq_len
        * kv_heads
        * head_dim
        * bytes_per_element
    )

    return total_bytes / 1024**3

memory = calculate_kv_cache(
    layers=32,
    batch_size=8,
    seq_len=8192,
    kv_heads=8,
    head_dim=128,
    bytes_per_element=2
)

print(f"KV Cache: {memory:.2f} GB")
```

**进一步实验**：

- 对比 MHA 和 GQA。
- 对比 FP16 和 FP8 KV Cache。
- 对比不同上下文长度。
- 对比不同 Batch Size。
- 估算单卡最大并发请求数量。

**注意**：这是不考虑对齐、元数据和框架额外开销的理论估算。实际 KV Cache 容量需要以推理引擎配置和显存分配结果为准。

#### 4.3.3 传统 KV Cache 为什么存在问题？

假设有三个请求：

```text
Request A: 1000 Tokens
Request B: 2000 Tokens
Request C: 3000 Tokens
```

传统连续存储方式：

```text
连续 KV Cache 分配示意
Request A
Request B
Request C
```

每个请求需要连续的存储空间；示意中省略了实际 Token 数量。

**存在的问题**：

- 不同请求长度不同。
- 需要预留未来生成 Token 的空间。
- 预留空间可能长期无法利用。
- 请求结束后可能产生显存碎片。
- 动态扩容和迁移成本较高。

**需要区分**：

- **内部碎片**：分配块中未被实际使用的空间。
- **外部碎片**：空闲空间分散，难以满足连续分配。

#### 4.3.4 PagedAttention 核心原理

PagedAttention 的核心思路：将 KV Cache 分成固定大小的 Block，不再要求整个请求使用连续的显存空间。

**涉及以下概念**：

| 概念 | 作用 |
| --- | --- |
| Logical Block | 逻辑块 |
| Physical Block | 实际物理存储块 |
| Block Table | 逻辑块到物理块的映射 |
| Block Size | 每个 Block 容纳的 Token 数 |
| Free Block | 空闲 Block |
| Block Allocation | Block 分配 |
| Block Release | Block 释放 |

例如：

```text
Request A:
Logical Block 0 -> Physical Block 3
Logical Block 1 -> Physical Block 8
Logical Block 2 -> Physical Block 1

Request B:
Logical Block 0 -> Physical Block 5
Logical Block 1 -> Physical Block 2
```

逻辑连续，但物理上不要求连续。

#### 4.3.5 使用 Python 实现 Block Manager

这是本节最重要的代码实验。

**第一步**：实现物理 Block 管理。

> **文件**：`engine-source-lab/kv_cache/block_manager.py` ｜ **运行**：`python kv_cache/block_manager.py`

```python
class BlockManager:

    def __init__(self, total_blocks):
        self.free_blocks = list(range(total_blocks))
        self.used_blocks = {}

    def allocate(self, request_id):
        if not self.free_blocks:
            return None

        block = self.free_blocks.pop(0)

        self.used_blocks.setdefault(
            request_id, []
        ).append(block)

        return block

    def release(self, request_id):
        blocks = self.used_blocks.pop(
            request_id, []
        )

        self.free_blocks.extend(blocks)

    def show(self):
        print("Free:", self.free_blocks)
        print("Used:", self.used_blocks)

manager = BlockManager(total_blocks=10)

manager.allocate("A")
manager.allocate("A")
manager.allocate("B")

manager.show()

manager.release("A")

manager.show()
```

**第二步**：实现 Logical Block 到 Physical Block 的映射。

> **文件**：`engine-source-lab/kv_cache/paged_kv_cache.py` ｜ **运行**：`python kv_cache/paged_kv_cache.py`

```python
class PagedKVCache:

    def __init__(self, block_size, manager):
        self.block_size = block_size
        self.manager = manager
        self.block_tables = {}

    def append_token(self, request_id, token_count):
        logical_block = token_count // self.block_size

        table = self.block_tables.setdefault(
            request_id, []
        )

        if logical_block >= len(table):
            physical_block = self.manager.allocate(
                request_id
            )

            if physical_block is None:
                raise RuntimeError("KV Cache exhausted")

            table.append(physical_block)

        return table[logical_block]

    def release(self, request_id):
        self.block_tables.pop(request_id, None)
        self.manager.release(request_id)

manager = BlockManager(20)

cache = PagedKVCache(
    block_size=16,
    manager=manager
)

for token_count in range(50):
    cache.append_token("A", token_count)

print(cache.block_tables)
```

**思考**：

- 为什么第 16 个 Token 会触发新 Block 分配？
- 为什么第 32 个 Token 又需要分配？
- 请求结束后如何释放所有 Block？
- 多个请求能否共享同一个 Physical Block？

**第三步**：增加引用计数。

> **文件**：`engine-source-lab/kv_cache/shared_block_manager.py` ｜ **运行**：`python kv_cache/shared_block_manager.py`

```python
class SharedBlockManager:

    def __init__(self, total_blocks):
        self.free_blocks = list(range(total_blocks))
        self.ref_count = {}

    def allocate(self):
        if not self.free_blocks:
            return None

        block = self.free_blocks.pop()
        self.ref_count[block] = 1

        return block

    def retain(self, block):
        self.ref_count[block] += 1

    def release(self, block):
        self.ref_count[block] -= 1

        if self.ref_count[block] == 0:
            del self.ref_count[block]
            self.free_blocks.append(block)
```

这部分为后续理解 Prefix Caching 做准备。

#### 4.3.6 Prefix Caching

理解一个问题：假设多个用户使用相同的 System Prompt：

```text
System Prompt:
你是一个专业的金融分析助手...
```

如果每次都重新计算相同前缀的 KV Cache，会产生大量重复计算。

**Prefix Caching 的思路是**：

- 对已计算的前缀建立索引。
- 新请求匹配已有前缀。
- 命中时复用对应 KV Cache。
- 只计算新增部分。

**重点学习**：

- Prefix Hash。
- Block Hash。
- Prefix Matching。
- KV Block Reference Count。
- Prefix Cache Hit Rate。
- Cache Eviction。
- Cache Reuse。

**自己实现一个简化版前缀缓存**：

> **文件**：`engine-source-lab/kv_cache/prefix_cache.py` ｜ **运行**：`python kv_cache/prefix_cache.py`

```python
import hashlib

def hash_tokens(tokens):
    content = ",".join(map(str, tokens))
    return hashlib.sha256(
        content.encode()
    ).hexdigest()

class PrefixCache:

    def __init__(self):
        self.cache = {}

    def put(self, tokens, kv_data):
        key = hash_tokens(tokens)
        self.cache[key] = kv_data

    def get(self, tokens):
        key = hash_tokens(tokens)
        return self.cache.get(key)

cache = PrefixCache()

cache.put(
    [101, 102, 103, 104],
    "KV_BLOCK_1"
)

print(cache.get([101, 102, 103, 104]))
```

**注意**：这里仅演示精确前缀的缓存索引，真实 vLLM Prefix Caching 涉及按 Block 计算哈希、父 Block 哈希、额外标识以及引用计数等机制，不能简单等同于整段 Token 的 SHA256。

#### 4.3.7 KV Cache Eviction

必须理解缓存空间不足时的处理策略。

**学习**：

- LRU。
- Reference Count。
- Prefix Cache Eviction。
- Free Block 管理。
- Cache Reuse。
- Cache Recompute。

**自己实现 LRU**：

> **文件**：`engine-source-lab/kv_cache/lru_cache.py` ｜ **运行**：`python kv_cache/lru_cache.py`

```python
from collections import OrderedDict

class LRUCache:

    def __init__(self, capacity):
        self.capacity = capacity
        self.cache = OrderedDict()

    def get(self, key):
        if key not in self.cache:
            return None

        self.cache.move_to_end(key)
        return self.cache[key]

    def put(self, key, value):
        if key in self.cache:
            self.cache.move_to_end(key)

        self.cache[key] = value

        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
```

**重点思考**：

- 为什么不能直接释放正在使用的 KV Block？
- 引用计数为零意味着什么？
- 被释放的 Prefix Cache 如何重新计算？
- LRU 是否适合所有推理场景？

#### 4.3.8 KV Cache Offloading

**进一步理解**：

- GPU KV Cache。
- CPU KV Cache。
- SSD KV Cache。
- Remote KV Cache。
- KV Cache Transfer。
- Pinned Memory。
- Async Copy。

**代码实验**：模拟 GPU 与 CPU 之间的 KV Cache 迁移。

> **文件**：`engine-source-lab/kv_cache/kv_offload.py` ｜ **运行**：`python kv_cache/kv_offload.py`

```python
import torch

gpu_cache = torch.randn(
    1024, 1024,
    device="cuda"
)

cpu_cache = torch.empty(
    1024, 1024,
    pin_memory=True
)

# GPU -> CPU
cpu_cache.copy_(
    gpu_cache,
    non_blocking=True
)

torch.cuda.synchronize()

# CPU -> GPU
restored = cpu_cache.to(
    "cuda",
    non_blocking=True
)

torch.cuda.synchronize()

print(torch.allclose(gpu_cache, restored))
```

**进一步学习**：

- 为什么 Pinned Memory 有助于异步传输？
- 传输 KV Cache 需要多少带宽？
- 什么时候值得将 KV Cache 从 GPU 移到 CPU？
- 什么时候迁移成本可能超过重新计算成本？

#### 4.3.9 vLLM 源码阅读

**重点关注**：

```text
vllm/v1/core/kv_cache_manager.py
vllm/v1/core/block_pool.py
vllm/v1/core/kv_cache_utils.py
vllm/v1/attention/
```

**建议搜索**：

```bash
grep -R "class KVCacheManager" -n vllm/
grep -R "class BlockPool" -n vllm/
grep -R "class BlockTable" -n vllm/
grep -R "allocate_slots" -n vllm/
grep -R "free" -n vllm/v1/core/
```

**重点追踪以下调用**：

```text
Scheduler
   ↓
KVCacheManager.allocate_slots()
   ↓
BlockPool.allocate_blocks()
   ↓
更新 Request Block Table
   ↓
Model Runner 获取 Block Table
   ↓
Attention Kernel 读取 KV Cache
```

具体调用链需要通过当前版本源码验证。

#### 4.3.10 阶段验收

必须能够：

1. 独立计算不同模型的 KV Cache 显存。
2. 解释 PagedAttention 的工作原理。
3. 使用 Python 实现 Block Manager。
4. 实现 Logical Block 到 Physical Block 的映射。
5. 理解 Prefix Caching 的实现逻辑。
6. 解释 KV Cache 如何影响最大并发请求数。
7. 解释 KV Cache 不足时的资源回收策略。

**最终产出**：一个支持 Block 分配、释放、映射和引用计数的简化版 KV Cache Manager。

### 4.4 推理加速技术

**学习目标**：理解主流推理加速技术的原理、适用场景、源码位置，以及它们对 TTFT、TPOT、Throughput 和显存的影响。

本节不要求你重新实现所有技术，但要求能够使用代码实验，并能解释推理引擎如何调用这些技术。

#### 4.4.1 Continuous Batching

前面已经实现了基础版本，本节重点研究真实推理引擎中的动态批处理。

**重点学习**：

- Iteration-level Scheduling。
- Dynamic Batch Formation。
- Request Admission。
- Batch Composition。
- Sequence Length Management。
- Batch Size 对吞吐量的影响。

**代码实验**：使用 vLLM 启动模型。

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
    --max-num-seqs 16 \
    --max-num-batched-tokens 4096
```

分别测试：

```text
# 小并发
--max-num-seqs 4

# 中等并发
--max-num-seqs 16

# 高并发
--max-num-seqs 32
```

**记录**：

| 指标 | 观察目标 |
| --- | --- |
| TTFT | 并发增加后的变化 |
| TPOT | 单 Token 生成延迟 |
| Output Throughput | 输出 Token 吞吐量 |
| Request Throughput | 请求吞吐量 |
| GPU Memory | 显存变化 |
| Queue Time | 排队时间 |

**注意**：不同硬件和模型的最佳 Batch Size 不一样，不能预设并发越高吞吐一定越好。

#### 4.4.2 Chunked Prefill

**深入学习**：

- Prefill Chunk Size。
- Token Budget。
- Decode 优先级。
- Prefill 与 Decode 混合执行。
- 长上下文调度。
- 长短请求混合场景。

**代码实验**：

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
    --enable-chunked-prefill \
    --max-num-batched-tokens 2048
```

再调整 Token Budget：

```text
--max-num-batched-tokens 512
--max-num-batched-tokens 1024
--max-num-batched-tokens 2048
--max-num-batched-tokens 4096
```

**测试长短请求混合负载**：

> **文件**：并入 `engine-source-lab/experiments/mixed_requests.py`（长短混合请求列表）

```python
requests = [
    {"prompt_len": 256, "output_len": 128},
    {"prompt_len": 4096, "output_len": 128},
    {"prompt_len": 8192, "output_len": 128},
    {"prompt_len": 512, "output_len": 64},
]
```

**分析**：

- 短请求 TTFT 是否改善？
- 长请求完成时间是否增加？
- TPOT 是否更加稳定？
- 整体吞吐量是否提升？

#### 4.4.3 Prefix Caching

**学习**：

- Automatic Prefix Caching。
- Prefix Hash。
- Cache Hit。
- Cache Miss。
- Shared System Prompt。
- KV Block Reuse。

**代码实验**：

```bash
# 开启 Prefix Caching
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
    --enable-prefix-caching
```

**设计两组测试**：

- A 组：每个请求使用不同 Prompt。
- B 组：每个请求共享相同 System Prompt，只改变 User Prompt。

**记录**：

- TTFT。
- Prefill Token 数。
- Cache Hit 情况。
- GPU Memory。
- Output Throughput。

**重点回答**：为什么 Prefix Caching 对多轮对话、金融知识问答、Agent 场景特别有价值？

#### 4.4.4 CUDA Graph

**重点学习**：

- CUDA Graph Capture。
- Graph Replay。
- Kernel Launch Overhead。
- Static Shape。
- Dynamic Shape。
- Graph Memory Pool。
- Graph Capture 限制。
- Batch Size 与 Graph Shape。

**先写一个简单实验**：

> **文件**：`engine-source-lab/accel/cuda_graph_pytorch.py` ｜ **运行**：`python accel/cuda_graph_pytorch.py`

```python
import torch
import time

device = "cuda"

x = torch.randn(4096, 4096, device=device)
y = torch.randn(4096, 4096, device=device)

# 预热
for _ in range(10):
    z = x @ y

torch.cuda.synchronize()

# 普通执行
start = time.perf_counter()

for _ in range(100):
    z = x @ y

torch.cuda.synchronize()

normal_time = time.perf_counter() - start

# Graph Capture
graph = torch.cuda.CUDAGraph()

with torch.cuda.graph(graph):
    z = x @ y

# Graph Replay
torch.cuda.synchronize()
start = time.perf_counter()

for _ in range(100):
    graph.replay()

torch.cuda.synchronize()

graph_time = time.perf_counter() - start

print("Normal:", normal_time)
print("Graph:", graph_time)
```

**实验要求**：

- 比较普通执行与 Graph Replay。
- 比较不同计算规模。
- 理解为什么小 Kernel 更容易受到 Launch Overhead 影响。
- 理解为什么 CUDA Graph 对动态 Shape 有约束。

**注意**：这是单算子级教学实验，实际性能取决于工作负载、图捕获方式和硬件。

#### 4.4.5 Speculative Decoding

这是必须理解的前沿推理优化技术。

**核心思路**：

- Draft Model 先预测多个 Token。
- Target Model 一次验证多个候选 Token。
- 接受符合目标模型采样规则的 Token。
- 减少 Target Model 的逐 Token 解码次数。

**学习**：

- Draft Model。
- Target Model。
- Draft Tokens。
- Verification。
- Acceptance Rate。
- Rejection Sampling。
- Expected Accepted Tokens。
- Speculative Decoding Overhead。

**先使用 Python 模拟验证过程**：

> **文件**：`engine-source-lab/accel/speculative_verify.py` ｜ **运行**：`python accel/speculative_verify.py`

```python
def verify(draft_tokens, target_tokens):
    accepted = []

    for draft, target in zip(
        draft_tokens,
        target_tokens
    ):
        if draft == target:
            accepted.append(draft)
        else:
            break

    return accepted

draft = [10, 20, 30, 40, 50]
target = [10, 20, 30, 99, 60]

accepted = verify(draft, target)

print("Accepted:", accepted)
print("Accepted count:", len(accepted))
```

这只是贪心预测结果匹配的简化模拟。真实 Speculative Decoding 需要考虑目标分布与 Draft 分布之间的概率校正，不能只做 Token 相等判断。

**进一步学习**：

- Greedy Speculative Decoding。
- Stochastic Speculative Decoding。
- N-gram Speculative Decoding。
- EAGLE。
- MTP。
- Acceptance Length。

**实验**：在 vLLM 中选择当前版本和模型支持的 Speculative Decoding 方法，分别测试：

- 不开启投机解码。
- 开启 Draft Model。
- 改变 Draft Token 数量。
- 比较 Acceptance Rate。
- 比较 TPOT 和吞吐量。

**重点理解**：投机解码并不保证所有场景加速。Draft 计算成本、验证成本和接受率共同决定收益。

#### 4.4.6 MTP（Multi-Token Prediction）

**学习**：

- 多 Token 预测头。
- MTP Training。
- MTP Inference。
- Token Verification。
- MTP 与 Speculative Decoding 的关系。
- 模型结构对 MTP 的支持。

**重点理解**：MTP 是模型训练和结构层面的多 Token 预测能力；推理阶段可以利用它进行多 Token 预测与验证，但并不是所有具备 MTP 结构的模型和推理框架组合都能直接启用。

**代码学习**：先模拟多 Token 候选生成。

> **文件**：`engine-source-lab/accel/mtp_candidates.py`（片段：model 为占位示意） ｜ **运行**：`python accel/mtp_candidates.py`

```python
def generate_candidates(model, input_ids, steps=4):
    candidates = []

    for _ in range(steps):
        next_token = model(input_ids)
        candidates.append(next_token)
        input_ids.append(next_token)

    return candidates
```

再研究模型输出的多个预测头如何参与验证。

需要区分模型训练时的辅助预测目标和推理时实际采用的验证算法。

#### 4.4.7 FlashAttention

**重点学习**：

- Attention IO Complexity。
- Tiling。
- Online Softmax。
- SRAM。
- HBM。
- Recomputation。
- FlashAttention-2。
- FlashAttention-3。
- Attention Backend。

**代码实验**：使用 PyTorch SDPA 和 FlashAttention 做对比。

> **文件**：`gpu-operator-optimization/05_attention/flash_attention.py` ｜ **运行**：`python 05_attention/flash_attention.py`（对比不同 seq_len / head_dim / dtype）

```python
import torch
import torch.nn.functional as F

batch = 2
heads = 8
seq_len = 2048
head_dim = 64

q = torch.randn(
    batch, heads, seq_len, head_dim,
    device="cuda",
    dtype=torch.float16
)

k = torch.randn_like(q)
v = torch.randn_like(q)

# PyTorch SDPA
out = F.scaled_dot_product_attention(
    q, k, v,
    is_causal=True
)

print(out.shape)
```

进一步使用 FlashAttention 项目提供的接口，比较：

- 不同序列长度。
- 不同 Head Dimension。
- 不同精度。
- 不同 Batch Size。
- 显存占用。
- 执行时间。

**重点理解**：FlashAttention 主要优化 Attention 的数据搬运和中间结果存储，不是简单减少 Attention 的数学计算量。

#### 4.4.8 Quantization

**重点学习**：

| 技术 | 学习内容 |
| --- | --- |
| FP16 | 半精度浮点 |
| BF16 | Brain Float |
| FP8 | 低精度浮点 |
| INT8 | 8 位整数 |
| INT4 | 4 位整数 |
| GPTQ | 权重量化 |
| AWQ | 激活感知权重量化 |
| SmoothQuant | 激活与权重平滑量化 |
| W8A8 | 权重和激活 INT8 |
| W4A16 | INT4 权重、FP16 激活 |

**重点理解**：

- Weight-only Quantization。
- Weight-Activation Quantization。
- Calibration。
- Quantization Error。
- Group Size。
- Zero Point。
- Scale。
- Kernel Support。

**代码实验**：使用 Hugging Face 模型量化工具，完成一个小模型的 INT8 或 INT4 量化实验。

需要记录：

- 模型权重大小。
- 显存占用。
- 推理速度。
- 输出质量。
- 不同 Batch Size 下的性能。

不能只比较模型文件大小，必须比较实际推理效果。

#### 4.4.9 Disaggregated Prefill / Decode

**重点学习**：

- Prefill Worker。
- Decode Worker。
- KV Cache Transfer。
- Remote KV Cache。
- KV Connector。
- RDMA。
- Resource Pooling。
- PD Scheduler。
- Load Balancing。

**必须理解**：为什么要把 Prefill 和 Decode 分离？

因为两者的计算特征不同：

- Prefill 更偏向大规模并行计算。
- Decode 更关注每 Token 延迟和 KV Cache 读取。

**代码实验**：先建立传输成本估算器。

> **文件**：`engine-source-lab/accel/transfer_time.py` ｜ **运行**：`python accel/transfer_time.py`

```python
def transfer_time(
    kv_size_gb,
    bandwidth_gbps
):
    # GB / (GB/s)
    bandwidth_gbs = bandwidth_gbps

    return kv_size_gb / bandwidth_gbs

kv_size = 8
bandwidth = 25

print(
    "Transfer time:",
    transfer_time(kv_size, bandwidth),
    "seconds"
)
```

**注意**：这里的带宽单位按 GB/s 处理。实际网络传输还需要考虑协议开销、并发、拓扑、拥塞和同步成本。

**进一步回答**：

- KV Cache 传输量如何估算？
- 传输开销什么时候可能抵消 Prefill/Decode 分离的收益？
- 如何决定 Prefill 与 Decode GPU 数量？
- 如何保证 KV Cache 在跨节点传输后能够正确映射？

#### 4.4.10 阶段验收

必须能够：

1. 解释 Continuous Batching。
2. 使用 vLLM 测试 Chunked Prefill。
3. 使用 vLLM 测试 Prefix Caching。
4. 解释 CUDA Graph 的适用场景。
5. 解释 Speculative Decoding 的验证流程。
6. 理解 MTP 与 Speculative Decoding 的区别。
7. 解释 FlashAttention 的 IO 优化原理。
8. 对比不同量化方案。
9. 解释 Prefill/Decode 分离的架构和代价。

**最终产出**：一份推理加速技术实验报告，至少包含四项真实推理性能对比。

### 4.5 SGLang 核心架构

**学习目标**：理解 SGLang 的整体推理架构，掌握 RadixAttention、Radix Tree、Prefix Cache 和 Runtime 的实现机制，并能够与 vLLM 进行架构对比。

这一节不建议像 vLLM 一样逐个模块深入，而是重点研究 SGLang 的特色设计。

#### 4.5.1 搭建 SGLang 源码环境

获取源码：

```bash
git clone https://github.com/sgl-project/sglang.git

cd sglang

# 查看项目结构
tree -L 3 python/sglang/
```

重点关注：

```text
python/sglang/
├── srt/
│   ├── entrypoints/
│   ├── managers/
│   ├── server_args.py
│   ├── server.py
│   ├── layers/
│   ├── mem_cache/
│   ├── model_executor/
│   └── sampling/
```

实际目录可能随着版本变化，建议固定一个 Release Tag。

#### 4.5.2 理解 SGLang 整体架构

**重点理解以下模块**：

| 模块 | 核心职责 |
| --- | --- |
| Tokenizer Manager | 接收请求、Tokenization |
| Scheduler | 请求调度 |
| Detokenizer | Token 转文本 |
| Runtime | 模型执行环境 |
| Model Executor | 模型计算 |
| RadixAttention | 前缀 KV Cache 管理与复用 |
| Radix Tree | 前缀索引结构 |
| FlashInfer | 高性能 GPU 算子 |
| Sampling | Token 采样 |

**需要重点理解一次请求的执行过程**：

```text
Client
  ↓
HTTP Server
  ↓
Tokenizer Manager
  ↓
Scheduler
  ↓
Radix Tree 查询
  ↓
KV Cache 分配 / 复用
  ↓
Model Executor
  ↓
Attention Backend
  ↓
Sampling
  ↓
Detokenizer
  ↓
Client
```

**重点回答**：

- Tokenizer Manager 为什么需要独立？
- Scheduler 如何管理请求？
- Radix Tree 如何查找前缀？
- Runtime 如何执行模型？
- Detokenizer 如何实现流式返回？

#### 4.5.3 Radix Tree 数据结构

这是 SGLang 最值得深入研究的模块。

首先理解 Radix Tree。

普通 Trie：

```text
         root
          |
          A
          |
          B
          |
          C
```

Radix Tree：

```text
         root
          |
         ABC
```

Radix Tree 将连续的公共路径压缩为一个节点，降低树结构中的节点数量。

在 LLM 推理场景中，可以用 Token 序列构建前缀树。

例如：

```text
Request A:
[10, 20, 30, 40, 50]

Request B:
[10, 20, 30, 60, 70]

Request C:
[10, 20, 80, 90]
```

共享前缀：

```text
            [10, 20]
             /    \
          [30]    [80, 90]
           / \
       [40,50] [60,70]
```

**重点理解**：

- Prefix Matching。
- Longest Common Prefix。
- Node Splitting。
- Edge Compression。
- Node Insertion。
- Node Eviction。
- KV Cache Association。

#### 4.5.4 使用 Python 实现 Radix Tree

**第一步**：实现最长公共前缀。

> **文件**：`engine-source-lab/sglang/longest_common_prefix.py` ｜ **运行**：`python sglang/longest_common_prefix.py`

```python
def longest_common_prefix(a, b):

    length = min(len(a), len(b))
    i = 0

    while i < length and a[i] == b[i]:
        i += 1

    return a[:i]

a = [10, 20, 30, 40]
b = [10, 20, 30, 50]

print(longest_common_prefix(a, b))
```

**第二步**：实现简单的前缀树。

> **文件**：`engine-source-lab/sglang/trie.py` ｜ **运行**：`python sglang/trie.py`

```python
class TrieNode:

    def __init__(self):
        self.children = {}
        self.is_end = False

class Trie:

    def __init__(self):
        self.root = TrieNode()

    def insert(self, tokens):
        node = self.root

        for token in tokens:
            if token not in node.children:
                node.children[token] = TrieNode()

            node = node.children[token]

        node.is_end = True

    def search_prefix(self, tokens):
        node = self.root
        matched = 0

        for token in tokens:
            if token not in node.children:
                break

            node = node.children[token]
            matched += 1

        return matched

tree = Trie()

tree.insert([10, 20, 30, 40])
tree.insert([10, 20, 30, 50])

print(tree.search_prefix([10, 20, 30, 60]))
```

**第三步**：实现 Radix Tree。

要求：

- 一个节点可以保存多个 Token。
- 新请求插入时计算最长公共前缀。
- 公共前缀匹配后拆分节点。
- 支持前缀查询。
- 支持节点删除。

建议将这部分作为一个独立小项目，不要直接复制现成 Radix Tree 实现。

#### 4.5.5 RadixAttention

理解 RadixAttention 的核心：它将 Radix Tree 与 KV Cache 管理结合起来。

新请求进入时：

1. 将 Prompt Token 转换成序列。
2. 在 Radix Tree 中寻找最长匹配前缀。
3. 找到已经计算好的 KV Cache。
4. 复用已有 KV Cache。
5. 仅计算未命中的 Token。
6. 将新产生的 KV Cache 插入树中。

**需要注意**：RadixAttention 不是一种全新的 Attention 数学公式，而是 SGLang 将前缀索引、KV Cache 复用和 Attention 执行相结合的设计。

**代码实验**：自己实现一个简化版 Radix Cache。

> **文件**：`engine-source-lab/sglang/radix_cache.py`（依赖上文 longest_common_prefix） ｜ **运行**：`python sglang/radix_cache.py`

```python
class RadixCache:

    def __init__(self):
        self.cache = {}

    def insert(self, tokens, kv_data):
        key = tuple(tokens)
        self.cache[key] = kv_data

    def match(self, tokens):

        best_match = []
        best_value = None

        for key, value in self.cache.items():

            common = longest_common_prefix(
                list(key),
                tokens
            )

            if len(common) > len(best_match):
                best_match = common
                best_value = value

        return best_match, best_value

cache = RadixCache()

cache.insert(
    [10, 20, 30, 40],
    "KV_DATA_A"
)

cache.insert(
    [10, 20, 50],
    "KV_DATA_B"
)

print(cache.match([10, 20, 30, 60]))
```

**进一步实现**：

- 节点分裂。
- 前缀删除。
- KV Cache 引用计数。
- LRU Eviction。
- 不同请求共享 KV Cache。

**注意**：上述代码是概念验证，不等同于 SGLang 的真实 Radix Cache 实现。

#### 4.5.6 SGLang Scheduler

**重点学习**：

- Request Queue。
- Prefill Scheduling。
- Decode Scheduling。
- Continuous Batching。
- Chunked Prefill。
- Request Admission。
- KV Cache Allocation。
- Preemption。

**源码重点**：

```bash
grep -R "class Scheduler" -n python/sglang/srt/

grep -R "schedule" -n python/sglang/srt/managers/

grep -R "Prefill" -n python/sglang/srt/managers/
```

**实验**：使用不同并发量测试 SGLang。

**重点记录**：

- TTFT。
- TPOT。
- Output Throughput。
- GPU Memory。
- Queue Time。

进一步分析 Scheduler 对长短请求混合负载的影响。

#### 4.5.7 FlashInfer

FlashInfer 是需要重点认识的推理算子库。

**学习**：

- Paged KV Cache。
- Attention Decode。
- Attention Prefill。
- Batch Prefill。
- Batch Decode。
- Ragged Tensor。
- KV Cache Layout。
- CUDA Kernel。
- JIT Kernel。
- Kernel Dispatch。

先理解 Paged KV Cache Attention 的输入：

```python
# 概念示意，不是 FlashInfer 的实际调用接口

query = ...
key_cache = ...
value_cache = ...

block_tables = ...
seq_lens = ...

output = paged_attention(
    query,
    key_cache,
    value_cache,
    block_tables,
    seq_lens
)
```

**重点理解**：

- 为什么 Attention 需要 Block Table？
- 为什么不同请求的 KV Cache 长度不同？
- 如何利用 Paged KV Cache 进行 Batch Decode？
- FlashInfer 如何针对不同形状选择 Kernel？

进一步阅读 FlashInfer 官方仓库中的 Python API、JIT 模块和 CUDA Kernel 实现。

#### 4.5.8 Speculative Decoding 与 Disaggregated Serving

SGLang 还需要研究两个方向。

**Speculative Decoding**

重点学习：

- Draft Model。
- Target Model。
- EAGLE。
- Speculative Sampling。
- Token Verification。
- Acceptance Rate。

**Disaggregated Serving**

重点学习：

- Prefill Worker。
- Decode Worker。
- KV Cache Transfer。
- Scheduler。
- Remote KV Cache。
- 网络传输。
- GPU 资源池化。

研究重点不是记忆技术名称，而是理解 SGLang 如何将这些能力集成到推理 Runtime 中。

#### 4.5.9 vLLM 与 SGLang 架构对比

这一部分建议制作自己的技术对比表。

| 对比维度 | vLLM | SGLang |
| --- | --- | --- |
| 核心特色 | PagedAttention、KV Block 管理 | RadixAttention、Radix Cache |
| 前缀复用 | Automatic Prefix Caching | Radix Tree 前缀复用 |
| 请求调度 | Scheduler | Scheduler |
| 批处理 | Continuous Batching | Continuous Batching |
| Attention 算子 | 多种 Attention Backend | FlashInfer 等后端 |
| 推理加速 | CUDA Graph、投机解码等 | CUDA Graph、投机解码等 |
| 适用研究方向 | 通用 LLM Serving | 前缀复用、结构化推理等 |

**重点理解**：PagedAttention 和 RadixAttention 并不是同一层面的直接竞争关系。

- PagedAttention 重点解决 KV Cache 的分页式存储和访问问题。
- RadixAttention 重点解决基于前缀树的 KV Cache 组织和复用问题。
- 两者都涉及 KV Cache 管理，也都需要高效的 Attention Kernel。

#### 4.5.10 阶段验收

必须能够：

1. 画出 SGLang 整体架构图。
2. 解释 Tokenizer Manager 和 Scheduler 的职责。
3. 使用 Python 实现 Trie。
4. 使用 Python 实现简化版 Radix Tree。
5. 解释 RadixAttention 的工作机制。
6. 理解 FlashInfer 的作用。
7. 解释 vLLM 与 SGLang 的架构差异。
8. 能够定位 SGLang 中 Scheduler 和 Radix Cache 的核心源码。

**最终产出**：一个简化版 Radix Cache，以及一份 vLLM 与 SGLang 的架构对比报告。

### 4.6 第四阶段动手实验

**学习目标**：将前面学习的推理引擎架构、调度、KV Cache 和推理加速技术串联起来，完成至少一个具有实际工程价值的推理优化项目。

建议不要将所有实验分散完成，而是围绕一个完整项目展开。

#### 4.6.1 实验环境准备

**建议硬件**：

| 配置 | 建议 |
| --- | --- |
| GPU | RTX 4090 / A100 / H100 |
| 显存 | 24GB 以上，越大越好 |
| CPU | 8 核以上 |
| 内存 | 32GB 以上 |
| Python | 3.10～3.12，按框架要求选择 |
| PyTorch | 与 CUDA 版本匹配 |
| 推理框架 | vLLM、SGLang |

你的 RTX 5060 Laptop 可以用于学习 Python 调度器、Radix Tree、KV Cache 显存计算和部分小模型实验；但在正式运行完整推理引擎、Profiling 和多种推理加速实验时，建议租用云 GPU。

**安装**：

```bash
pip install vllm

pip install sglang
```

实际安装时建议分别创建独立环境，避免两个框架的 PyTorch、CUDA 和依赖版本相互冲突。

#### 4.6.2 实验一：修改 vLLM 调度策略

> 必做

**实验目标**：理解 Scheduler 的决策逻辑，并尝试修改调度策略。

**第一步**：找到 Scheduler。

```bash
grep -R "class Scheduler" -n vllm/v1/
```

**第二步**：研究调度过程。

重点追踪：

```text
schedule()
   ↓
检查等待请求
   ↓
检查运行请求
   ↓
KV Cache 资源检查
   ↓
选择本轮执行请求
   ↓
生成 SchedulerOutput
```

**第三步**：尝试修改调度行为。

例如：

- 修改长短请求的优先级。
- 限制单轮 Prefill Token 数。
- 修改请求进入 Batch 的规则。
- 调整请求抢占策略。

**第四步**：对比优化前后性能。

| 指标 | 原始策略 | 修改策略 |
| --- | --- | --- |
| TTFT | 实测 | 实测 |
| TPOT | 实测 | 实测 |
| Output Throughput | 实测 | 实测 |
| Request Throughput | 实测 | 实测 |
| P95 Latency | 实测 | 实测 |

**注意**：不能仅凭修改 Scheduler 的代码就认为性能一定提升。必须保证功能正确，并使用相同请求分布、并发度和硬件配置进行对比。

#### 4.6.3 实验二：分析 KV Cache 分配和释放

> 必做

**实验目标**：从源码层面掌握 KV Cache 生命周期。

**第一步**：运行 vLLM。

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.8
```

**第二步**：构造多个不同长度的请求。

> **文件**：`engine-source-lab/experiments/kv_requests.py` ｜ **运行**：vLLM 服务启动后 `python experiments/kv_requests.py`

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY"
)

prompts = [
    "你好。" * 20,
    "介绍一下 Transformer。" * 100,
    "详细介绍大模型推理优化。" * 300,
]

for prompt in prompts:
    response = client.completions.create(
        model="Qwen/Qwen2.5-1.5B-Instruct",
        prompt=prompt,
        max_tokens=128
    )

    print(response.usage)
```

**第三步**：在源码中添加日志。

重点观察：

> **用法**：将打印语句添加到 vLLM 源码 KV Cache 分配处（变量名以当前版本为准），观察 Block 生命周期

```python
print("request_id:", request_id)
print("num_computed_tokens:", num_computed_tokens)
print("block_ids:", block_ids)
```

变量名以实际源码为准。

**第四步**：观察请求结束后的 Block 释放。

**重点研究**：

- 哪些 Block 被释放？
- Prefix Cache 中哪些 Block 可以继续复用？
- 引用计数如何变化？
- 显存是否真正立即归还给 CUDA？

最终绘制一张 KV Cache 生命周期图。

#### 4.6.4 实验三：不同 Batch Size 下的吞吐测试

> 必做

**实验目标**：理解 Batch Size 对推理性能的影响。

使用 vLLM Benchmark 工具。

例如：

```bash
vllm bench serve \
    --backend openai \
    --base-url http://localhost:8000 \
    --dataset-name random \
    --random-input-len 512 \
    --random-output-len 128 \
    --num-prompts 200 \
    --request-rate inf
```

**在不同并发度下测试**：

```text
Concurrency = 1
Concurrency = 2
Concurrency = 4
Concurrency = 8
Concurrency = 16
Concurrency = 32
```

如果当前版本的 Benchmark 参数不支持直接指定并发数，可使用支持该参数的请求压测工具控制并发，并确保每组测试的总请求数一致。

**记录**：

| 并发量 | TTFT | TPOT | Output Throughput | GPU Memory |
| --- | --- | --- | --- | --- |
| 1 | 实测 | 实测 | 实测 | 实测 |
| 2 | 实测 | 实测 | 实测 | 实测 |
| 4 | 实测 | 实测 | 实测 | 实测 |
| 8 | 实测 | 实测 | 实测 | 实测 |
| 16 | 实测 | 实测 | 实测 | 实测 |
| 32 | 实测 | 实测 | 实测 | 实测 |

**最终分析**：

- 最佳吞吐量出现在什么并发度？
- 并发继续增加时为什么可能出现性能下降？
- 显存是否成为限制因素？
- TPOT 是否随着 Batch Size 增大而恶化？

#### 4.6.5 实验四：Prefix Caching 性能测试

> 必做

**实验目标**：验证前缀缓存是否能够减少重复 Prefill 计算。

**启动**：

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
    --enable-prefix-caching
```

**构造两组请求**：

第一组：没有公共前缀。

> **文件**：并入 `engine-source-lab/experiments/prefix_prompts.py`（无公共前缀组）

```python
prompts = [
    "介绍人工智能的发展历史。",
    "介绍新能源汽车的发展历史。",
    "介绍金融科技的发展历史。",
]
```

第二组：具有公共前缀。

> **文件**：并入 `engine-source-lab/experiments/prefix_prompts.py`（共享 System Prompt 组） ｜ **运行**：配合实验四，两组分别压测对比 TTFT

```python
system_prompt = """
你是一个专业的金融分析助手。
请根据金融知识回答问题。
回答必须准确、严谨。
"""

prompts = [
    system_prompt + "解释什么是 ROE。",
    system_prompt + "解释什么是 PE。",
    system_prompt + "解释什么是 PB。",
]
```

需要保证公共前缀的 Token ID 序列确实一致。

**实验要求**：

- 测试关闭 Prefix Caching。
- 测试开启 Prefix Caching。
- 观察 Cache Hit。
- 对比 TTFT。
- 对比 Prefill 时间。
- 观察显存变化。

**最终回答**：为什么金融 Agent、企业知识问答、长 System Prompt 场景特别适合使用 Prefix Caching？

#### 4.6.6 实验五：Chunked Prefill 对混合请求的影响

> 必做

**实验目标**：研究长短请求混合时，Chunked Prefill 对调度公平性和延迟的影响。

**设计请求**：

> **文件**：`engine-source-lab/experiments/mixed_requests.py`（与 4.4.2 请求列表合并） ｜ **运行**：`python experiments/mixed_requests.py`

```python
requests = [
    {"input": 256, "output": 128},
    {"input": 512, "output": 128},
    {"input": 4096, "output": 128},
    {"input": 8192, "output": 128},
]
```

**测试两种配置**：

```bash
# 第一组：关闭 Chunked Prefill
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
    --max-model-len 16384

# 第二组：开启 Chunked Prefill
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
    --enable-chunked-prefill \
    --max-num-batched-tokens 2048 \
    --max-model-len 16384
```

**注意**：需要使用独立进程进行两组实验，保证没有其他变量干扰。

**重点观察**：

- 短请求 TTFT。
- 长请求 TTFT。
- TPOT。
- P95 Latency。
- Output Throughput。
- GPU 利用率。

**最终回答**：Chunked Prefill 是否一定提高吞吐量？它对长短请求混合场景有什么价值？

#### 4.6.7 实验六：Speculative Decoding 加速测试

> 必做

**实验目标**：理解投机解码的实际加速收益。

建议选择当前 vLLM 版本明确支持的 Draft Model 或其他投机解码方法。

**实验流程**：

```text
加载 Target Model
      ↓
正常推理 Benchmark
      ↓
启用 Speculative Decoding
      ↓
加载 Draft Model
      ↓
再次 Benchmark
      ↓
统计 Acceptance Rate
      ↓
比较 TPOT 和 Throughput
```

**测试维度**：

| 参数 | 测试内容 |
| --- | --- |
| Draft Model | 小模型与目标模型的匹配程度 |
| Draft Tokens | 每轮预测 Token 数 |
| Acceptance Rate | 接受率 |
| TPOT | 单 Token 延迟 |
| Throughput | 输出吞吐量 |
| GPU Memory | 额外显存开销 |

**需要理解**：为什么 Draft Model 的预测速度很快，也不代表最终推理一定加速？

因为投机解码还需要考虑目标模型验证、拒绝采样、额外 Kernel 和显存开销。

#### 4.6.8 实验七：vLLM 与 SGLang 性能对比

> 进阶必做

**实验目标**：对比两个推理引擎在不同负载下的性能表现。

**建议使用相同**：

- GPU。
- 模型权重。
- 数据集。
- 输入长度。
- 输出长度。
- 并发度。
- 量化精度。
- Benchmark 参数。

**分别测试**：

| 场景 | 主要观察指标 |
| --- | --- |
| 普通问答 | TTFT、TPOT |
| 高并发 | Output Throughput |
| 长上下文 | Prefill Latency |
| 相同 System Prompt | Prefix Cache 命中效果 |
| 长短请求混合 | P95 Latency |
| 多轮对话 | KV Cache 复用效果 |

最终产出一份性能对比报告。

**注意**：不要预设哪个框架一定更快。结果取决于模型、硬件、后端、版本和工作负载。

#### 4.6.9 综合项目：高性能 LLM 推理引擎优化

> 核心项目

最终建议把本阶段所有知识整合成一个项目。

**项目名称**：基于 vLLM 的高性能大模型推理引擎优化与性能诊断系统

**技术栈**：

- Python
- PyTorch
- CUDA
- vLLM
- SGLang
- FlashAttention
- FlashInfer
- Nsight Systems
- Nsight Compute
- Prometheus
- Grafana

**项目架构**：

| 层 | 内容 |
| --- | --- |
| Benchmark / API Client | 请求生成、并发压测、数据集管理 |
| Inference Engine | vLLM / SGLang |
| Scheduler | 动态批处理、Prefill/Decode |
| KV Cache | Block、Prefix、Eviction |
| Attention Backend | FlashAttention、FlashInfer |
| Sampling | 采样与投机解码 |
| Performance Monitoring | TTFT、TPOT、Throughput、显存、GPU 利用率 |
| Optimization & Profiling | Nsight Systems、Nsight Compute、性能诊断报告 |

**项目需要完成**：

1. 部署一个 Qwen 小模型。
2. 分析 vLLM 核心架构。
3. 追踪一次请求的完整生命周期。
4. 分析 Scheduler 调度过程。
5. 分析 KV Cache 分配和释放。
6. 实现简化版 Block Manager。
7. 测试 Continuous Batching。
8. 测试 Prefix Caching。
9. 测试 Chunked Prefill。
10. 测试 Speculative Decoding。
11. 对比 vLLM 与 SGLang。
12. 输出性能优化报告。

#### 第四阶段最终验收标准

建议按照以下标准判断是否真正掌握，而不是以看完源码或运行过命令作为完成标准。

| 能力模块 | 验收要求 | 优先级 |
| --- | --- | --- |
| vLLM 架构 | 能独立画出架构图、追踪请求生命周期 | 必须 |
| Scheduler | 能解释并修改调度策略 | 必须 |
| PagedAttention | 能实现 Block Manager，理解源码 | 必须 |
| Prefix Caching | 能解释缓存复用和引用计数 | 必须 |
| Continuous Batching | 能分析动态 Batch 的性能影响 | 必须 |
| Chunked Prefill | 能分析长短请求混合调度 | 必须 |
| Speculative Decoding | 能解释验证机制并完成实验 | 必须 |
| CUDA Graph | 能理解并测试 Graph Replay | 必须 |
| FlashAttention | 能解释 IO 优化原理 | 必须 |
| SGLang | 能理解 RadixAttention 和 Radix Tree | 必须 |
| FlashInfer | 理解其 Attention Kernel 实现 | 进阶 |
| PD 分离 | 理解 KV Cache 跨设备传输 | 进阶 |

**阶段验收**：能够画出 vLLM 的核心架构图，解释请求生命周期，定位关键源码模块，并完成至少一项推理引擎参数或代码级优化。

---

## 第五阶段：分布式推理优化（5%）

> 重要优先级 · 建议 2～3 周

**学习目标**：掌握多 GPU、多节点大模型推理的核心技术，能够通过代码实现分布式并行、集合通信和 KV Cache 跨节点传输，并分析通信与计算之间的性能关系。

**本阶段建议采用以下技术栈**：

| 技术方向 | 推荐技术 |
| --- | --- |
| 分布式计算 | PyTorch Distributed |
| GPU 通信 | NCCL |
| 分布式推理 | vLLM |
| MoE 分布式推理 | vLLM / SGLang |
| GPU 拓扑分析 | nvidia-smi / NCCL Tests |
| RDMA 通信 | CUDA + NCCL + InfiniBand |
| 性能分析 | Nsight Systems |

**建议学习顺序**：

1. 先使用 PyTorch 实现分布式通信。
2. 再理解 TP、PP、DP、EP 的代码实现。
3. 然后分析 GPU 互联和 NCCL 通信性能。
4. 最后研究 Prefill / Decode 分离及 KV Cache 跨节点传输。

### 5.1 分布式并行策略

**学习目标**：能够理解不同并行策略的原理，使用 PyTorch Distributed 实现基础分布式计算，并理解 vLLM 中不同并行策略的实现方式。

#### 5.1.1 分布式基础知识

首先掌握分布式计算中的基本概念。

| 知识点 | 具体学习内容 | 掌握要求 |
| --- | --- | --- |
| Process | 进程模型 | 必须 |
| Rank | 进程编号 | 必须 |
| World Size | 总进程数 | 必须 |
| Local Rank | 节点内进程编号 | 必须 |
| Process Group | 进程通信组 | 必须 |
| Backend | NCCL / Gloo | 必须 |
| Distributed Launch | torchrun | 必须 |
| Barrier | 进程同步 | 必须 |
| Distributed Environment | 分布式环境变量 | 必须 |

**重点理解**：

- 一个 GPU 通常对应一个独立的分布式进程。
- Rank 表示进程在全局通信组中的编号。
- Local Rank 表示进程在当前节点中的编号。
- World Size 表示整个分布式任务的进程总数。
- Process Group 用于定义参与特定通信的进程集合。

**常用环境变量**：

```text
MASTER_ADDR=127.0.0.1
MASTER_PORT=29500
WORLD_SIZE=2
RANK=0
LOCAL_RANK=0
```

#### 5.1.2 PyTorch Distributed 编程

**重点学习**：

- `torch.distributed.init_process_group()`
- `torch.distributed.destroy_process_group()`
- `torch.distributed.get_rank()`
- `torch.distributed.get_world_size()`
- `torch.distributed.barrier()`
- `torch.distributed.new_group()`
- `torchrun`

**实验 1**：实现多 GPU 分布式初始化。

> **文件**：`distributed-lab/basics/distributed_init.py` ｜ **运行**：`torchrun --nproc_per_node=2 basics/distributed_init.py`（nccl 需 Linux；单卡可临时改用 gloo/CPU）

```python
# distributed_init.py

import os
import torch
import torch.distributed as dist

dist.init_process_group(backend="nccl")

local_rank = int(os.environ["LOCAL_RANK"])

torch.cuda.set_device(local_rank)

rank = dist.get_rank()
world_size = dist.get_world_size()

print(
    f"Rank={rank}, "
    f"World Size={world_size}, "
    f"GPU={local_rank}"
)

dist.barrier()

dist.destroy_process_group()
```

运行：

```bash
torchrun \
    --nproc_per_node=2 \
    distributed_init.py
```

**验收**：

- 成功启动两个 GPU 进程。
- 每个进程正确绑定不同 GPU。
- 能够正确获取 Rank 和 World Size。
- 能够实现进程同步。

**实验 2**：实现分布式张量计算。

> **文件**：`distributed-lab/basics/all_reduce_demo.py` ｜ **运行**：`torchrun --nproc_per_node=2 basics/all_reduce_demo.py`（预期各 Rank 输出 3.0）

```python
import torch
import torch.distributed as dist

dist.init_process_group("nccl")

rank = dist.get_rank()
world_size = dist.get_world_size()

device = torch.device(f"cuda:{rank}")

x = torch.tensor(
    [float(rank + 1)],
    device=device
)

dist.all_reduce(
    x,
    op=dist.ReduceOp.SUM
)

print(f"Rank {rank}: {x.item()}")

dist.destroy_process_group()
```

**预期结果**：

```text
Rank 0: 3.0
Rank 1: 3.0
```

**进一步实验**：

- 修改 GPU 数量。
- 修改输入张量大小。
- 修改 ReduceOp。
- 比较不同数据规模下的通信耗时。

#### 5.1.3 Tensor Parallel（TP）

> 必须掌握

TP 是大模型推理中非常重要的并行方式。

核心原理：将模型中的矩阵计算切分到多个 GPU 上执行。

**重点学习**：

1. Column Parallel Linear。
2. Row Parallel Linear。
3. Attention Head Sharding。
4. QKV Projection Sharding。
5. MLP Sharding。
6. Tensor AllReduce。
7. Tensor AllGather。
8. Tensor ReduceScatter。

**（1）Column Parallel Linear**

假设：

```text
Y = X × W
```

其中 `W ∈ R^{K×N}`。

TP=2 时，将权重按照列切分：

```text
W = [W0, W1]
```

两个 GPU 分别计算：

```text
Y0 = X × W0
Y1 = X × W1
```

最后：

```text
Y = [Y0, Y1]
```

两个 GPU 的计算结果可以直接拼接，不需要对结果进行求和。

**代码实验**：

> **文件**：`distributed-lab/basics/column_parallel_sim.py`（单卡模拟） ｜ **运行**：`python basics/column_parallel_sim.py`

```python
import torch

K, N = 1024, 2048

X = torch.randn(32, K, device="cuda")

W = torch.randn(K, N, device="cuda")

# 模拟 TP=2
W0, W1 = W.chunk(2, dim=1)

Y0 = X @ W0
Y1 = X @ W1

Y = torch.cat([Y0, Y1], dim=1)

Y_ref = X @ W

print(torch.allclose(Y, Y_ref, atol=1e-4))
```

**（2）Row Parallel Linear**

将权重按照行切分：

```text
    ┌ W0 ┐
W = │    │
    └ W1 ┘
```

输入也按照对应维度切分：

```text
X = [X0, X1]
```

分别计算：

```text
Y0 = X0 × W0
Y1 = X1 × W1
```

最后：

```text
Y = Y0 + Y1
```

这里通常需要 AllReduce 或 ReduceScatter 等通信操作，具体取决于后续计算如何消费结果。

**代码实验**：

> **文件**：`distributed-lab/basics/row_parallel_sim.py`（单卡模拟） ｜ **运行**：`python basics/row_parallel_sim.py`

```python
import torch

device = "cuda"

X = torch.randn(32, 1024, device=device)
W = torch.randn(1024, 2048, device=device)

X0, X1 = X.chunk(2, dim=1)
W0, W1 = W.chunk(2, dim=0)

Y0 = X0 @ W0
Y1 = X1 @ W1

Y = Y0 + Y1

Y_ref = X @ W

print(torch.allclose(Y, Y_ref, atol=1e-4))
```

**（3）真正的多 GPU TP**

将上面的矩阵切分实验改造成两个独立进程：

- Rank 0 保存 W0。
- Rank 1 保存 W1。
- 两个 GPU 分别计算局部结果。
- 使用 `dist.all_reduce()` 聚合结果。
- 对比单 GPU 计算结果。

**进一步研究**：

- 为什么 Attention 的 Head 可以切分？
- 为什么 MLP 通常采用 Column + Row 的组合？
- TP 为什么会产生通信开销？
- TP 为什么更适合 GPU 之间具有高速互联的环境？

#### 5.1.4 Pipeline Parallel（PP）

核心原理：将模型不同层分配到不同 GPU，形成流水线。

例如一个 32 层模型：

```text
GPU 0                GPU 1
Layer 0~15           Layer 16~31
    │                     ▲
    ▼                     │
  Hidden States ──────────┘
```

**重点学习**：

- Layer Partition。
- Pipeline Stage。
- Micro Batch。
- Pipeline Bubble。
- Send / Recv。
- Pipeline Schedule。
- 1F1B Schedule。
- Interleaved Pipeline。

**实验 1**：使用 PyTorch 实现 Pipeline 通信。

> **文件**：`distributed-lab/basics/pipeline_send_recv.py` ｜ **运行**：`torchrun --nproc_per_node=2 basics/pipeline_send_recv.py`

```python
import torch
import torch.distributed as dist

dist.init_process_group("nccl")

rank = dist.get_rank()

device = torch.device(f"cuda:{rank}")

if rank == 0:
    x = torch.randn(8, 1024, device=device)

    dist.send(x, dst=1)

else:
    x = torch.empty(8, 1024, device=device)

    dist.recv(x, src=0)

    print("Received:", x.shape)

dist.destroy_process_group()
```

**实验 2**：在 GPU 0 上实现 Linear + ReLU，在 GPU 1 上实现 Linear，使用 Send / Recv 传输中间激活值。

**进一步研究**：

- Pipeline 为什么需要 Micro Batch？
- Pipeline Bubble 如何产生？
- 为什么增加 Pipeline Stage 不一定提高吞吐？
- 如何通过 1F1B 降低激活显存占用？
- Prefill 和 Decode 阶段使用 PP 有什么区别？

#### 5.1.5 Data Parallel（DP）

核心原理：每个 GPU 都持有模型副本，处理不同请求。

**重点学习**：

- Data Parallel。
- Replicated Model。
- Request Routing。
- Load Balancing。
- Independent Batching。
- DP Attention。
- DP Replicate。
- DP Sharding。

**注意区分**：

- 训练 DP：不同 GPU 处理不同数据，通常需要梯度同步。
- 推理 DP：不同 GPU 副本独立处理请求，通常不需要梯度同步。

**实验**：模拟推理 DP。

> **文件**：`distributed-lab/basics/dp_inference.py` ｜ **运行**：`torchrun --nproc_per_node=2 basics/dp_inference.py`

```python
import torch
import torch.distributed as dist

dist.init_process_group("nccl")

rank = dist.get_rank()

device = torch.device(f"cuda:{rank}")

# 每个 GPU 保存一份完整模型
model = torch.nn.Linear(1024, 1024).to(device)

# 每个进程处理自己的请求
x = torch.randn(16, 1024, device=device)

with torch.no_grad():
    y = model(x)

print(rank, y.shape)

dist.destroy_process_group()
```

**进一步实验**：

- 每个 GPU 独立接收请求。
- 模拟不同 GPU 的请求数量。
- 比较均匀负载与不均匀负载。
- 分析 DP 对请求吞吐量的影响。

#### 5.1.6 Expert Parallel（EP）

> MoE 必须掌握

核心原理：将 MoE 模型中的不同 Expert 分布到不同 GPU。

例如：

```text
              Router
                │
        ┌───────┼───────┐
        ▼       ▼       ▼
      Token A Token B Token C
        │       │       │
        ▼       ▼       ▼
      Expert0 Expert1 Expert2
        │       │       │
        └───────┼───────┘
                ▼
             Combine
```

**重点学习**：

- Router。
- TopK Routing。
- Expert Sharding。
- Token Dispatch。
- Token Permutation。
- AllToAll。
- Expert Computation。
- Token Combine。
- Expert Load Balancing。
- Grouped GEMM。

**实验 1**：模拟 Expert 分配。

> **文件**：`distributed-lab/basics/expert_routing.py`（单卡模拟） ｜ **运行**：`python basics/expert_routing.py`

```python
import torch

tokens = torch.randn(16, 128)

# 模拟 Router 输出
router_scores = torch.randn(16, 4)

topk_values, topk_indices = torch.topk(
    router_scores,
    k=2,
    dim=-1
)

print("Expert IDs:")
print(topk_indices)

# 统计 Expert 接收的 Token 数量
for expert_id in range(4):
    count = (topk_indices == expert_id).sum()
    print(expert_id, count.item())
```

**实验 2**：模拟 Expert 分发。

将 Token 按 Expert ID 分组，然后分别执行不同 Expert 的 Linear 层。

**进一步研究**：

- 为什么 MoE 需要 EP？
- Expert 负载不均衡会造成什么问题？
- 为什么 EP 需要 AllToAll？
- 如何减少 Token Dispatch 的通信开销？
- Grouped GEMM 如何提高 Expert 计算效率？

#### 5.1.7 Context Parallel（CP）

> 了解即可，重点关注长上下文推理。

**学习**：

- Sequence Sharding。
- Context Partition。
- Ring Attention。
- Distributed KV Cache。
- Attention Communication。
- Long Context Inference。

理解将长序列拆分到不同 GPU 后，如何进行跨 GPU Attention 计算。

#### 5.1.8 综合实验：对比不同并行策略

建议使用两个以上 GPU，构建一个小型 Transformer 模型。

**分别实现**：

| 实验 | 并行方式 | 观察重点 |
| --- | --- | --- |
| 1 | TP=2 | 通信开销 |
| 2 | PP=2 | 流水线效率 |
| 3 | DP=2 | 请求吞吐量 |
| 4 | EP=2 | Token 分发效率 |
| 5 | TP=2 + DP=2 | 混合并行 |

**记录**：

- GPU 显存使用量。
- GPU 利用率。
- 单请求延迟。
- 请求吞吐量。
- Token 吞吐量。
- 通信耗时。

**源码阅读**：

建议进一步阅读：

- PyTorch Distributed：`torch/distributed/distributed_c10d.py`
- PyTorch Distributed：`torch/distributed/`
- vLLM：`vllm/distributed/`
- vLLM：`vllm/model_executor/layers/linear.py`
- vLLM：`vllm/distributed/parallel_state.py`

具体文件路径需要以所使用的 vLLM 版本为准。

**阶段验收**：

- 能独立使用 PyTorch Distributed 编写多 GPU 程序。
- 能解释 TP、PP、DP、EP 的区别。
- 能实现基础 TP 和 PP。
- 能解释 AllReduce、AllGather、AllToAll 在不同并行策略中的作用。
- 能够根据模型结构选择合适的并行策略。

### 5.2 集合通信

**学习目标**：掌握分布式推理中的集合通信原理，能够使用 NCCL 和 PyTorch Distributed 实现通信，并分析通信性能瓶颈。

#### 5.2.1 集合通信基础

首先理解集合通信与点对点通信的区别。

| 类型 | 通信方式 | 典型用途 |
| --- | --- | --- |
| AllReduce | 全部进程参与规约并获得结果 | TP 结果聚合 |
| AllGather | 全部进程收集数据 | 张量拼接 |
| ReduceScatter | 规约后分片 | 分布式计算 |
| AllToAll | 进程之间交换数据块 | MoE EP |
| Broadcast | 一个进程向其他进程广播 | 参数同步 |
| Send / Recv | 两个进程之间通信 | PP |

#### 5.2.2 AllReduce

核心原理：所有 GPU 对数据进行规约，最终每个 GPU 都获得相同结果。

例如：

```text
GPU 0: [1, 2, 3]
GPU 1: [4, 5, 6]

        AllReduce SUM
              │
              ▼

GPU 0: [5, 7, 9]
GPU 1: [5, 7, 9]
```

**学习**：

- Reduce Operation。
- Ring AllReduce。
- Tree AllReduce。
- ReduceScatter + AllGather。
- Communication Latency。
- Communication Bandwidth。

**实验**：

> **文件**：`distributed-lab/collectives/all_reduce.py` ｜ **运行**：`torchrun --nproc_per_node=2 collectives/all_reduce.py`

```python
import torch
import torch.distributed as dist

dist.init_process_group("nccl")

rank = dist.get_rank()

x = torch.full(
    (1024,),
    rank + 1.0,
    device=f"cuda:{rank}"
)

dist.all_reduce(
    x,
    op=dist.ReduceOp.SUM
)

print(rank, x[0].item())

dist.destroy_process_group()
```

**预期**：

```text
Rank 0: 3.0
Rank 1: 3.0
```

**进一步实验**：

- 修改 Tensor Size。
- 修改 GPU 数量。
- 对比 SUM、MAX、MIN。
- 统计不同数据量下的通信延迟。

#### 5.2.3 AllGather

核心原理：将不同 GPU 上的数据收集到所有 GPU。

```text
GPU 0: [1, 2]
GPU 1: [3, 4]

        AllGather
            │
            ▼

GPU 0: [1, 2, 3, 4]
GPU 1: [1, 2, 3, 4]
```

**代码**：

> **文件**：`distributed-lab/collectives/all_gather.py` ｜ **运行**：`torchrun --nproc_per_node=2 collectives/all_gather.py`

```python
import torch
import torch.distributed as dist

dist.init_process_group("nccl")

rank = dist.get_rank()
world_size = dist.get_world_size()

x = torch.full(
    (4,),
    rank + 1.0,
    device=f"cuda:{rank}"
)

outputs = [
    torch.empty_like(x)
    for _ in range(world_size)
]

dist.all_gather(outputs, x)

result = torch.cat(outputs)

print(rank, result)

dist.destroy_process_group()
```

**进一步实验**：

- 修改 GPU 数量。
- 修改数据大小。
- 测量通信时间。
- 对比 AllGather 与 AllReduce。

#### 5.2.4 ReduceScatter

核心原理：先对所有 GPU 的数据进行规约，再将结果切分到不同 GPU。

```text
GPU 0: [1, 2, 3, 4]
GPU 1: [5, 6, 7, 8]

       ReduceScatter SUM
                │
                ▼

GPU 0: [6, 8]
GPU 1: [10, 12]
```

**代码**：

> **文件**：`distributed-lab/collectives/reduce_scatter.py` ｜ **运行**：`torchrun --nproc_per_node=2 collectives/reduce_scatter.py`

```python
import torch
import torch.distributed as dist

dist.init_process_group("nccl")

rank = dist.get_rank()

x = torch.tensor(
    [1, 2, 3, 4],
    device=f"cuda:{rank}",
    dtype=torch.float32
)

if rank == 1:
    x += 4

output = torch.empty(
    2,
    device=f"cuda:{rank}"
)

dist.reduce_scatter_tensor(output, x)

print(rank, output)

dist.destroy_process_group()
```

#### 5.2.5 AllToAll

> MoE 重点

核心原理：每个 GPU 都向其他 GPU 发送不同的数据块。

例如：

```text
        GPU 0       GPU 1
          │           │
          ├──────────►│
          │◄──────────┤
          │           │
        GPU 0       GPU 1
```

**重点学习**：

- Split Sizes。
- Token Dispatch。
- Expert Routing。
- AllToAllv。
- Variable Tensor Size。
- Communication Imbalance。

**代码**：

> **文件**：`distributed-lab/collectives/all_to_all.py` ｜ **运行**：`torchrun --nproc_per_node=2 collectives/all_to_all.py`

```python
import torch
import torch.distributed as dist

dist.init_process_group("nccl")

rank = dist.get_rank()
world_size = dist.get_world_size()

x = torch.full(
    (world_size, 4),
    rank + 1.0,
    device=f"cuda:{rank}"
)

output = torch.empty_like(x)

dist.all_to_all_single(output, x)

print(rank, output)

dist.destroy_process_group()
```

**实验要求**：

- 将 Token 分配到不同 GPU。
- 通过 AllToAll 交换 Token。
- 在目标 GPU 上执行 Expert。
- 再次交换结果。
- 恢复 Token 的原始顺序。

#### 5.2.6 Broadcast 和 Send / Recv

**学习**：

- `dist.broadcast()`
- `dist.send()`
- `dist.recv()`
- `dist.isend()`
- `dist.irecv()`
- `dist.batch_isend_irecv()`

**重点理解**：

- 同步通信与异步通信。
- 通信阻塞。
- 通信完成事件。
- 计算与通信重叠。

**实验**：使用非阻塞通信传输 Tensor，同时在 GPU 上执行其他计算，比较同步和异步方式的总耗时。

#### 5.2.7 Ring AllReduce

必须理解 Ring AllReduce 的实现过程。

假设有 4 张 GPU：

```text
GPU0 → GPU1 → GPU2 → GPU3
 ↑                       ↓
 └───────────────────────┘
```

主要分为两个阶段：

1. ReduceScatter：完成数据分片规约。
2. AllGather：将规约后的分片传播到所有 GPU。

对于每个 GPU 的数据量为 N、GPU 数量为 P 的理想 Ring AllReduce：

```text
T ≈ 2(P-1) × α + 2 × ((P-1)/P) × N × β
```

其中：

- `α`：通信启动延迟。
- `β`：单位数据传输时间。
- `N`：单 GPU 输入数据量。
- `P`：GPU 数量。

**实验**：

- 使用 2、4、8 张 GPU。
- 测试不同 Tensor Size。
- 记录通信延迟。
- 计算有效通信带宽。
- 与 NCCL 实际结果进行比较。

#### 5.2.8 通信性能建模

**重点掌握**：

通信时间模型：

```text
T_comm = α + S / B
```

其中：

- `S`：通信数据量。
- `B`：有效通信带宽。
- `α`：通信启动延迟。

实际通信通常还受到拓扑、拥塞、协议选择、同步等待等因素影响。

**重点学习**：

- Latency-bound Communication。
- Bandwidth-bound Communication。
- Message Size。
- Network Contention。
- Communication Overlap。
- Communication Efficiency。

**实验**：编写一个 NCCL 通信 Benchmark。

> **文件**：`distributed-lab/collectives/nccl_bench.py` ｜ **运行**：`torchrun --nproc_per_node=2 collectives/nccl_bench.py`（正式测试加 warmup 并报 P50/P95）

```python
import torch
import torch.distributed as dist
import time

dist.init_process_group("nccl")

rank = dist.get_rank()

for size in [1024, 1024*1024, 16*1024*1024]:

    x = torch.randn(
        size,
        device=f"cuda:{rank}"
    )

    dist.barrier()

    torch.cuda.synchronize()
    start = time.perf_counter()

    for _ in range(100):
        dist.all_reduce(x)

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    if rank == 0:
        print(
            size,
            "Average Time:",
            elapsed / 100
        )

dist.destroy_process_group()
```

**注意**：正式 Benchmark 应增加 Warmup，分别记录 P50、P95，并区分单次调用延迟和稳态吞吐。

#### 5.2.9 源码阅读

**重点阅读**：

- PyTorch：`torch/distributed/distributed_c10d.py`
- PyTorch：`torch/distributed/`
- NCCL：`src/collectives.cc`
- NCCL：`src/graph/`
- NCCL：`src/transport/`

**建议重点理解**：

- NCCL 如何选择 Ring / Tree 算法。
- NCCL 如何发现 GPU 拓扑。
- NCCL 如何选择通信通道。
- NCCL 如何执行 GPU 间通信。
- NCCL 如何实现通信与计算重叠。

**阶段验收**：

- 能够使用 PyTorch Distributed 实现六种基础通信操作。
- 能解释 Ring AllReduce 的执行过程。
- 能使用 NCCL Tests 测量通信带宽。
- 能分析小消息延迟和大消息带宽瓶颈。
- 能判断通信是否成为 TP 或 EP 的性能瓶颈。

### 5.3 GPU 互联与通信技术

**学习目标**：理解多 GPU 服务器内部和跨节点的通信链路，能够分析 GPU 拓扑、通信带宽及 RDMA 对分布式推理性能的影响。

#### 5.3.1 PCIe

首先学习 PCIe 的基本架构。

**重点内容**：

- PCIe Root Complex。
- PCIe Switch。
- PCIe Lane。
- PCIe x8 / x16。
- PCIe Gen4 / Gen5。
- PCIe Bandwidth。
- PCIe Latency。
- NUMA Affinity。

**重点理解**：

- GPU 与 CPU 如何通过 PCIe 通信。
- GPU 与 GPU 如何通过 PCIe P2P 通信。
- PCIe Switch 的作用。
- PCIe 带宽如何影响 KV Cache 传输。
- PCIe 拓扑如何影响多 GPU 通信。

**实验**：

```bash
nvidia-smi topo -m
```

**观察**：

- GPU 之间的连接关系。
- GPU 与 CPU NUMA 节点的关系。
- 是否存在 NVLink。
- 是否需要经过 PCIe Switch。

#### 5.3.2 NVLink

**重点学习**：

- NVLink Architecture。
- NVLink Bandwidth。
- NVLink Topology。
- NVLink P2P。
- NVLink Switch。
- NVLink Generation。
- GPU Direct Communication。

**重点理解**：

1. NVLink 与 PCIe 的区别。
2. NVLink 为什么适合 TP？
3. NVLink 如何提升 GPU 间通信效率？
4. NVLink 如何影响 AllReduce 性能？
5. NVLink Switch 如何实现多 GPU 互联？

**实验**：

```bash
nvidia-smi topo -m

nvidia-smi nvlink -s

nvidia-smi nvlink -c
```

**注意**：具体命令支持情况与 GPU 型号、驱动版本有关。

#### 5.3.3 NVSwitch

**重点学习**：

- NVSwitch Architecture。
- NVLink Switch Fabric。
- All-to-All GPU Connectivity。
- Multi-GPU Bandwidth。
- GPU Fabric。
- Switch Topology。

理解 NVSwitch 的核心价值：传统 GPU 互联可能存在链路数量和拓扑限制，而 NVSwitch 提供交换式互联，使多个 GPU 能够通过高速 Fabric 进行通信。

**重点研究**：

- 为什么 8 GPU 服务器需要 NVSwitch？
- NVSwitch 对 TP 有什么帮助？
- NVSwitch 与 PCIe Switch 有什么区别？
- NVSwitch 是否意味着所有通信都没有瓶颈？

#### 5.3.4 InfiniBand

**重点学习**：

- InfiniBand Architecture。
- HCA。
- InfiniBand Switch。
- Link Bandwidth。
- Link Latency。
- Subnet Manager。
- RDMA。
- GPUDirect RDMA。

**重点理解**：InfiniBand 主要解决多节点之间的高速网络通信问题。

**实验**：

```bash
ibstat

ibv_devinfo

ibnetdiscover

iblinkinfo
```

如果没有 InfiniBand 环境，先了解命令输出和网络拓扑即可。

#### 5.3.5 RoCE

**重点学习**：

- RoCE v1。
- RoCE v2。
- RDMA over Ethernet。
- PFC。
- ECN。
- DCQCN。
- Lossless Ethernet。
- Congestion Control。

**理解**：

- RoCE 如何基于以太网实现 RDMA？
- PFC 为什么用于控制丢包？
- ECN 如何进行拥塞反馈？
- RoCE 为什么需要关注网络配置？
- InfiniBand 和 RoCE 如何选择？

建议重点掌握 RoCE v2。

#### 5.3.6 RDMA

> 必须掌握

RDMA 是分布式 AI Infra 中的重要技术。

核心原理：允许一台机器直接访问另一台机器的注册内存，减少远端 CPU 参与数据搬运的开销。

**重点学习**：

| 知识点 | 学习内容 |
| --- | --- |
| RDMA | 远程直接内存访问 |
| QP | Queue Pair |
| CQ | Completion Queue |
| MR | Memory Region |
| PD | Protection Domain |
| WR | Work Request |
| WQE | Work Queue Element |
| CQE | Completion Queue Element |
| RC | Reliable Connection |
| UC | Unreliable Connection |
| UD | Unreliable Datagram |

**重点理解 RDMA 的基本执行流程**：

```text
应用程序
   ↓
注册内存 MR
   ↓
创建 QP
   ↓
提交 Work Request
   ↓
RNIC 执行 RDMA 操作
   ↓
远端内存读写
   ↓
Completion Queue
   ↓
应用程序获取完成状态
```

**重点学习三种操作**：

- RDMA Write。
- RDMA Read。
- Send / Receive。

**实验 1**：运行 RDMA Benchmark。

安装 perftest 后：

```bash
# 服务端
ib_write_bw

# 客户端
ib_write_bw <server_ip>
```

其他测试：

```bash
ib_read_bw

ib_send_bw

ib_write_lat

ib_read_lat
```

**重点观察**：

- 单向带宽。
- 双向带宽。
- 单次传输延迟。
- 不同 Message Size 的表现。

**实验 2**：使用 rdma-core 编写简单程序。

重点学习：

```cpp
#include <infiniband/verbs.h>
```

**需要理解的 API**：

- `ibv_get_device_list()`
- `ibv_open_device()`
- `ibv_alloc_pd()`
- `ibv_reg_mr()`
- `ibv_create_cq()`
- `ibv_create_qp()`
- `ibv_post_send()`
- `ibv_poll_cq()`

不要求一开始就完整实现生产级 RDMA 通信程序，但要能够读懂基础 RDMA Write 示例。

#### 5.3.7 GPUDirect RDMA

这是 AI Infra 推理优化需要重点学习的技术。

传统通信：

```text
GPU 0
  ↓
CPU 内存
  ↓
NIC
  ↓
网络
  ↓
NIC
  ↓
CPU 内存
  ↓
GPU 1
```

GPUDirect RDMA：

```text
GPU 0
  ↓
NIC
  ↓
网络
  ↓
NIC
  ↓
GPU 1
```

**重点学习**：

- GPU Memory Registration。
- PCIe P2P。
- NIC-GPU Direct Access。
- CUDA Memory。
- RDMA Buffer。
- GPUDirect RDMA Compatibility。

**重点理解**：

- GPUDirect RDMA 如何减少 CPU 内存中转？
- 为什么 GPU 与 NIC 的 PCIe 拓扑很重要？
- GPUDirect RDMA 是否意味着数据不经过网络？
- 哪些情况下仍然需要 CPU 参与？

**实验**：使用支持 GPUDirect RDMA 的环境：

1. 测试普通 RDMA Host Memory 通信。
2. 测试 GPU Buffer 通信。
3. 对比两种通信路径。
4. 通过 Nsight Systems 观察数据传输。
5. 分析 CPU 参与程度及端到端耗时。

#### 5.3.8 NCCL 通信拓扑

**重点学习**：

- NCCL Topology Detection。
- GPU Ring。
- PCIe Tree。
- NVLink Graph。
- Network Transport。
- Ring / Tree Algorithm。
- Channel。
- P2P Transport。
- SHM Transport。
- NET Transport。

**常用调试环境变量**：

```bash
export NCCL_DEBUG=INFO

export NCCL_DEBUG_SUBSYS=INIT,GRAPH,NET

export NCCL_TOPO_DUMP_FILE=/tmp/nccl_topo.xml
```

**重点研究**：

- NCCL 如何判断 GPU 之间是否能够 P2P？
- NCCL 如何选择 NVLink 和 PCIe？
- NCCL 如何选择网络通信路径？
- GPU 拓扑不合理为什么会降低 TP 性能？

#### 5.3.9 NUMA

**重点学习**：

- NUMA Architecture。
- CPU Socket。
- NUMA Node。
- CPU Affinity。
- Memory Affinity。
- PCIe Root Complex。
- GPU NUMA Affinity。

**实验**：

```bash
numactl --hardware

nvidia-smi topo -m

lscpu
```

**进一步实验**：使用 numactl 绑定 CPU 和内存节点，比较不同 NUMA 绑定下的数据传输性能。

#### 5.3.10 综合实验：GPU 通信链路性能测试

**建立一个通信性能测试矩阵**：

| 通信链路 | 测试内容 |
| --- | --- |
| GPU → GPU | PCIe P2P |
| GPU → GPU | NVLink P2P |
| GPU → GPU | NVSwitch |
| GPU → CPU → GPU | Host Staging |
| GPU → NIC → GPU | GPUDirect RDMA |
| CPU → NIC → CPU | 普通 RDMA |

**每种通信方式记录**：

- 带宽。
- 延迟。
- CPU 使用率。
- GPU 使用率。
- 通信数据量。
- 通信是否存在额外内存拷贝。

**阶段验收**：

- 能够解释 PCIe、NVLink、NVSwitch 的区别。
- 能够解释 InfiniBand 和 RoCE 的区别。
- 理解 RDMA 的执行流程。
- 能够解释 GPUDirect RDMA 的工作原理。
- 能够使用 NCCL Tests 和 RDMA Perftest 进行基础性能测试。
- 能够根据 GPU 拓扑分析通信瓶颈。

### 5.4 Prefill / Decode 分离

> 高级推理优化重点

**学习目标**：理解 Prefill 和 Decode 的计算特征，掌握 PD Disaggregation 架构、KV Cache 跨节点传输以及资源调度机制。

这是当前大模型推理系统中非常重要的架构方向。

#### 5.4.1 Prefill 与 Decode 的计算差异

首先理解两个阶段的计算特点。

| 维度 | Prefill | Decode |
| --- | --- | --- |
| 输入 | Prompt | 上一个 Token |
| 计算 | 批量处理 Prompt | 逐 Token 生成 |
| 计算特征 | 偏计算密集 | 通常偏显存带宽受限 |
| GEMM | 大矩阵计算 | 小批量矩阵计算 |
| Attention | 处理 Prompt 序列 | 读取历史 KV Cache |
| 主要瓶颈 | 算力、长上下文计算 | 权重及 KV Cache 读取 |
| 优化重点 | FlashAttention、Chunked Prefill | Continuous Batching、KV Cache 优化 |

**重点学习**：

- Prefill FLOPs 估算。
- Decode FLOPs 估算。
- Prefill Arithmetic Intensity。
- Decode Arithmetic Intensity。
- TTFT。
- TPOT。
- ITL。
- Batch Size。
- KV Cache Bandwidth。

**实验 1**：分别测试 Prefill 和 Decode。

使用 vLLM 部署一个 Qwen 模型。

**设计不同输入长度和输出长度**：

| 场景 | Prompt 长度 | Output 长度 |
| --- | --- | --- |
| A | 512 | 128 |
| B | 2048 | 128 |
| C | 8192 | 128 |
| D | 512 | 1024 |
| E | 8192 | 1024 |

**记录**：

- TTFT。
- TPOT。
- Throughput。
- GPU Memory。
- GPU Utilization。

重点观察输入长度和输出长度变化对推理性能的影响。

#### 5.4.2 PD Disaggregation 架构

核心思想：将 Prefill 和 Decode 分别部署在不同 GPU 资源池中。

传统架构：

```text
             Request
                │
                ▼
          GPU Worker
                │
         ┌──────┴──────┐
         ▼             ▼
      Prefill        Decode
         │             │
         └──────┬──────┘
                ▼
             Response
```

PD 分离架构：

```text
             Request
                │
                ▼
          Scheduler
                │
                ▼
        Prefill GPU Pool
                │
           KV Cache
                │
         RDMA Transfer
                │
                ▼
         Decode GPU Pool
                │
                ▼
          Token Generation
                │
                ▼
             Response
```

**重点学习**：

- Disaggregated Serving。
- Prefill Worker。
- Decode Worker。
- KV Cache Transfer。
- PD Scheduler。
- Resource Pooling。
- Request Routing。
- Load Balancing。

**重点回答**：

1. 为什么 Prefill 和 Decode 需要分离？
2. 为什么两种阶段对 GPU 资源的需求不同？
3. PD 分离如何减少不同请求之间的干扰？
4. KV Cache 传输为什么成为关键问题？
5. 什么情况下 PD 分离反而会降低性能？

#### 5.4.3 KV Cache 跨节点传输

这是 PD 分离中最重要的技术问题。

**重点学习**：

- KV Cache Layout。
- KV Cache Serialization。
- KV Cache Transfer。
- KV Cache Connector。
- GPU Memory Buffer。
- RDMA Transfer。
- KV Cache Metadata。
- Block Mapping。
- Transfer Completion。
- Memory Lifetime Management。

**需要理解 KV Cache 的数据结构**：

```text
KVCache = K(1..L) + V(1..L)
```

其中：

- `L`：Transformer 层数。
- K：Key Cache。
- V：Value Cache。

以标准 MHA/GQA 为例，KV Cache 的显存大小近似为：

```text
M_KV = 2 × L × B × S × H_KV × D × Bytes
```

其中：

- `B`：请求 Batch Size。
- `S`：序列长度。
- `H_KV`：KV Head 数量。
- `D`：Head Dimension。
- Bytes：每个元素占用的字节数。

**实验 1**：实现 KV Cache 显存计算器。

```python
def calculate_kv_cache(
    layers,
    batch_size,
    seq_len,
    num_kv_heads,
    head_dim,
    bytes_per_element=2
):
    memory = (
        2
        * layers
        * batch_size
        * seq_len
        * num_kv_heads
        * head_dim
        * bytes_per_element
    )

    return memory / 1024**3

memory = calculate_kv_cache(
    layers=32,
    batch_size=8,
    seq_len=8192,
    num_kv_heads=8,
    head_dim=128
)

print(f"KV Cache: {memory:.2f} GB")
```

**实验 2**：模拟 KV Cache 传输。

先使用两张 GPU：

- GPU 0 创建 KV Cache。
- GPU 1 创建接收 Buffer。
- 通过 `dist.send()` / `dist.recv()` 传输。
- 比较传输前后的 Tensor。
- 测量传输时间。

> **文件**：`distributed-lab/pd/kv_transfer.py` ｜ **运行**：`torchrun --nproc_per_node=2 pd/kv_transfer.py`

```python
import torch
import torch.distributed as dist
import time

dist.init_process_group("nccl")

rank = dist.get_rank()

device = torch.device(f"cuda:{rank}")

if rank == 0:
    kv = torch.randn(
        2, 32, 8, 1024, 128,
        device=device,
        dtype=torch.float16
    )

    torch.cuda.synchronize()
    start = time.perf_counter()

    dist.send(kv, dst=1)

    torch.cuda.synchronize()
    print("Transfer time:", time.perf_counter() - start)

else:
    kv = torch.empty(
        2, 32, 8, 1024, 128,
        device=device,
        dtype=torch.float16
    )

    dist.recv(kv, src=0)

    print("Received:", kv.shape)

dist.destroy_process_group()
```

这只是基础传输实验，实际 PD 系统还需要处理异步传输、KV Block 映射、内存注册和生命周期管理。

#### 5.4.4 KV Cache Connector

重点研究推理框架中的 KV Cache 连接器。

**学习**：

- KV Cache Connector。
- Producer / Consumer。
- KV Cache Metadata。
- Block ID Mapping。
- Async Transfer。
- Transfer Notification。
- Memory Registration。
- Cache Ownership。

**建议关注**：

- vLLM KV Connector。
- NIXL。
- Mooncake Transfer Engine。
- LMCache。
- NVIDIA Dynamo。

重点理解它们在 KV Cache 传输、存储、调度和复用中的职责区别。

**代码实验**：实现一个简单 KV Cache Connector 接口。

> **文件**：`distributed-lab/pd/kv_connector.py`（接口定义：按 5.4.4 实现本地 GPU 版本）

```python
class KVConnector:

    def send_kv(self, request_id, kv_cache):
        raise NotImplementedError

    def receive_kv(self, request_id):
        raise NotImplementedError

    def check_transfer(self, request_id):
        raise NotImplementedError

    def release(self, request_id):
        raise NotImplementedError
```

**实现一个本地 GPU 版本**：

1. 发送 KV Cache。
2. 保存 Request ID。
3. 接收 KV Cache。
4. 检查传输状态。
5. 释放 KV Cache。

然后再理解如何将传输后端替换成 RDMA。

#### 5.4.5 PD 分离调度策略

**重点学习**：

- Prefill Queue。
- Decode Queue。
- Prefill Admission Control。
- Decode Admission Control。
- KV Cache Transfer Scheduling。
- GPU Resource Allocation。
- Request Routing。
- Load Balancing。

**需要掌握的调度问题**：

**问题 1：Prefill 资源如何分配？**

考虑：

- Prompt 长度。
- Prefill GPU 利用率。
- TTFT 目标。
- Chunked Prefill。

**问题 2：Decode 资源如何分配？**

考虑：

- 活跃请求数。
- KV Cache 占用。
- TPOT 目标。
- GPU 显存剩余空间。

**问题 3：如何选择 Prefill / Decode GPU 数量？**

考虑：

- Prompt / Output 长度分布。
- Prefill 与 Decode 的算力需求。
- KV Cache 传输带宽。
- GPU 成本。
- Goodput。

**实验**：编写一个简单的 PD Scheduler。

> **文件**：`distributed-lab/pd/pd_scheduler.py` ｜ **运行**：`python pd/pd_scheduler.py`

```python
class PDScheduler:

    def __init__(self, prefill_workers, decode_workers):
        self.prefill_workers = prefill_workers
        self.decode_workers = decode_workers

    def select_prefill_worker(self, request):
        return min(
            self.prefill_workers,
            key=lambda x: x["load"]
        )

    def select_decode_worker(self, request):
        return min(
            self.decode_workers,
            key=lambda x: x["load"]
        )

    def schedule(self, request):
        prefill = self.select_prefill_worker(request)

        decode = self.select_decode_worker(request)

        return {
            "prefill": prefill["id"],
            "decode": decode["id"]
        }
```

**进一步完善**：

- 使用 Prompt Token 数量作为 Prefill 负载指标。
- 使用活跃序列数及 KV Cache 占用作为 Decode 负载指标。
- 增加 GPU 显存约束。
- 增加 KV Cache 传输时间估算。
- 增加 TTFT / TPOT 目标。

#### 5.4.6 PD 分离性能建模

重点理解 KV Cache 传输是否会抵消 PD 分离带来的收益。

假设：

```text
T_transfer = M_KV / B_effective + T_setup
```

其中：

- `M_KV`：需要传输的 KV Cache 大小。
- `B_effective`：有效网络带宽。
- `T_setup`：连接建立、同步和调度等额外开销。

进一步分析：

```text
T_PD = T_prefill + T_transfer + T_decode + T_queue
```

实际系统中，部分阶段可能重叠，因此这个公式是串行估算模型，不代表所有系统的真实执行时间。

**实验**：编写一个 PD 分离收益分析程序。

输入：

- Prompt Token 数。
- Output Token 数。
- KV Cache 大小。
- Prefill GPU 数量。
- Decode GPU 数量。
- KV Cache 传输带宽。

输出：

- KV Cache 传输耗时。
- PD 分离端到端延迟估算。
- 与非分离方案的性能对比。
- 不同资源比例下的吞吐估算。

#### 5.4.7 源码阅读

**建议重点阅读**：

| 项目 | 重点研究内容 |
| --- | --- |
| vLLM | KV Connector |
| vLLM | KV Cache Transfer |
| SGLang | PD Disaggregation |
| Mooncake | Transfer Engine |
| LMCache | KV Cache 存储与复用 |
| NVIDIA Dynamo | 分布式推理调度 |
| NIXL | 高性能数据传输 |

**重点追踪一条完整链路**：

```text
Request
   ↓
Prefill Scheduler
   ↓
Prefill Worker
   ↓
KV Cache Allocation
   ↓
KV Cache Transfer
   ↓
Decode Worker
   ↓
KV Cache Loading
   ↓
Decode Execution
```

**阶段验收**：

- 能够解释 Prefill 和 Decode 的计算特征。
- 能够计算 KV Cache 显存占用。
- 能够实现 GPU 间 KV Cache 基础传输。
- 能够解释 RDMA 在 PD 分离中的作用。
- 能够设计简单的 PD Scheduler。
- 能够分析 PD 分离的性能收益和额外开销。

### 5.5 第五阶段综合实战项目

**项目名称**：多 GPU 大模型分布式推理性能优化系统

> 最终综合项目

**项目目标**：从单 GPU 推理扩展到多 GPU 分布式推理，掌握模型并行、集合通信、GPU 互联及 PD 分离的完整技术链路。

**建议采用**：

- PyTorch Distributed。
- NCCL。
- vLLM。
- Qwen 模型。
- Nsight Systems。
- NVIDIA NCCL Tests。

如果当前只有一张 RTX 5060 Laptop，也可以先完成代码模拟、单卡实验和理论验证；真正的多 GPU 通信实验需要租用支持对应 CUDA、驱动及 NCCL 的多 GPU 环境。

#### 5.5.1 项目一：TP 分布式推理

**目标**：实现多 GPU Tensor Parallel 推理。

**实验步骤**：

1. 准备一个小型 Transformer 模型。
2. 将 Linear 层切分到两个 GPU。
3. 使用 AllReduce 聚合结果。
4. 验证 TP 输出与单 GPU 输出一致。
5. 使用 vLLM 部署 Qwen 模型。
6. 设置 `tensor_parallel_size=2`。
7. 对比 TP=1 和 TP=2 的性能。

**vLLM 示例**：

```bash
vllm serve Qwen/Qwen3-8B \
    --tensor-parallel-size 2
```

**记录**：

| 指标 | TP=1 | TP=2 |
| --- | --- | --- |
| TTFT | 测量 | 测量 |
| TPOT | 测量 | 测量 |
| Throughput | 测量 | 测量 |
| GPU Memory | 测量 | 测量 |
| GPU Utilization | 测量 | 测量 |

**重点分析**：

- TP 是否提高吞吐量？
- TP 是否降低单请求延迟？
- TP 通信开销有多大？
- PCIe 和 NVLink 对 TP 有什么影响？

**注意**：TP=1 与 TP=2 应使用相同模型、请求分布和测试配置，避免因批处理或显存配置变化造成误判。

#### 5.5.2 项目二：NCCL 通信性能测试

**目标**：掌握多 GPU 通信 Benchmark。

**实验步骤**：

1. 安装 NCCL Tests。
2. 编译 all_reduce_perf。
3. 测试不同 GPU 数量。
4. 测试不同数据量。
5. 对比 Ring / Tree 通信表现。
6. 使用 Nsight Systems 观察通信过程。

**命令**：

```bash
./build/all_reduce_perf \
    -b 8 \
    -e 1G \
    -f 2 \
    -g 2
```

**进一步测试**：

```bash
./build/all_gather_perf \
    -b 8 \
    -e 1G \
    -f 2 \
    -g 2
```

```bash
./build/reduce_scatter_perf \
    -b 8 \
    -e 1G \
    -f 2 \
    -g 2
```

**最终输出**：

- 不同数据量的通信延迟。
- 有效通信带宽。
- GPU 数量对通信性能的影响。
- 通信拓扑对性能的影响。

#### 5.5.3 项目三：分布式推理性能分析

**目标**：使用 Profiling 工具定位分布式推理瓶颈。

**实验步骤**：

1. 部署 TP=2 的 Qwen 模型。
2. 使用固定请求集进行 Benchmark。
3. 使用 Nsight Systems 收集 Trace。
4. 分析 GPU 计算时间。
5. 分析 NCCL 通信时间。
6. 分析通信等待时间。
7. 分析 CPU 调度和 GPU 空闲时间。

**重点关注**：

```text
CPU Scheduling
       ↓
Kernel Launch
       ↓
GPU Compute
       ↓
NCCL Communication
       ↓
Synchronization
       ↓
Next Layer
```

**需要回答**：

- GPU 计算是否被通信阻塞？
- 通信是否与计算重叠？
- 是否存在 GPU 等待 CPU 的情况？
- 是否存在通信链路带宽不足？
- 增加 TP 数量是否带来实际收益？

#### 5.5.4 项目四：PD 分离原型

**目标**：实现 Prefill / Decode 分离的基本架构。

先不要求直接修改 vLLM 底层代码，可以先实现一个简化版本。

**架构**：

```text
                 Client
                    │
                    ▼
                Scheduler
                    │
             ┌──────┴──────┐
             ▼             ▼
        Prefill Pool   Decode Pool
             │             ▲
             ▼             │
          KV Cache ────────┘
             │
       Transfer Engine
             │
          RDMA / NCCL
```

**实施步骤**：

1. 创建 Prefill Worker。
2. 创建 Decode Worker。
3. 实现 Scheduler。
4. 在 Prefill 阶段生成 KV Cache。
5. 传输 KV Cache。
6. Decode Worker 接收 KV Cache。
7. 继续生成 Token。
8. 记录 TTFT、TPOT 和传输耗时。

第一版使用 PyTorch Distributed 进行 GPU 间传输。

第二版再研究使用 NIXL、Mooncake 等传输组件。

#### 5.5.5 项目五：分布式推理优化报告

最终整理一份技术报告。

**报告名称**：多 GPU 大模型推理性能优化实践

**建议包含以下章节**：

| 章节 | 内容 |
| --- | --- |
| 1. 系统架构 | 多 GPU 推理架构 |
| 2. 模型并行 | TP / PP / DP / EP |
| 3. 集合通信 | AllReduce / AllGather / AllToAll |
| 4. GPU 互联 | PCIe / NVLink / RDMA |
| 5. 推理优化 | Prefill / Decode |
| 6. KV Cache | 跨 GPU / 跨节点传输 |
| 7. 性能分析 | Nsight Systems / NCCL |
| 8. 优化结果 | 延迟 / 吞吐 / 显存 |
| 9. 问题分析 | 通信瓶颈 / 负载不均 |
| 10. 架构演进 | PD 分离 / 资源池化 |

#### 5.5.6 最终能力验收

完成第五阶段后，应达到以下能力：

| 能力 | 验收要求 | 优先级 |
| --- | --- | --- |
| PyTorch Distributed | 独立编写分布式程序 | 必须 |
| Tensor Parallel | 理解并实现基础 TP | 必须 |
| Pipeline Parallel | 理解流水线执行 | 必须 |
| Data Parallel | 理解推理副本调度 | 必须 |
| Expert Parallel | 理解 MoE Token Dispatch | 必须 |
| 集合通信 | 实现六种基础通信 | 必须 |
| NCCL | 能够运行通信 Benchmark | 必须 |
| GPU 互联 | 理解 PCIe / NVLink / NVSwitch | 必须 |
| RDMA | 理解基本执行流程 | 必须 |
| GPUDirect RDMA | 理解数据传输路径 | 进阶 |
| PD 分离 | 能够设计分离式推理架构 | 必须 |
| KV Cache Transfer | 能够实现基础传输 | 必须 |
| 分布式 Profiling | 能够分析通信瓶颈 | 必须 |

**阶段验收**：能够设计多 GPU 推理架构，解释通信开销，分析并行策略对性能的影响。
