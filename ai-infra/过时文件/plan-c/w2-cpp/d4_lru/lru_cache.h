#pragma once   // 防重复包含：这个头里有类定义，包含两次没 guard 会报 redefinition（D1 改错③）

#include <cstddef>        // std::size_t
#include <list>           // std::list：双向链表，splice 挪动节点时不使迭代器失效
#include <string>         // std::string
#include <unordered_map>  // std::unordered_map：哈希表，平均 O(1) 查找
#include <vector>         // std::vector：keys_in_order() 的返回值

class LRUCache {
public:
    // explicit 防止隐式转换（不让 LRUCache c = 16; 这种写法悄悄通过编译）
    explicit LRUCache(size_t capacity);

    // 命中：把值写进 out（通过引用参数传出，省掉拷贝返回值的开销），返回 true，并把该节点移到表头
    bool get(int key, std::string& out);

    // 写入：key 已存在就改值并移到最前；不存在就插入表头；超容量时淘汰表尾
    void put(int key, const std::string& value);

    // 当前存了多少个 key；末尾 const 表示这个成员函数不修改对象内部状态
    size_t size() const;

    // 调试/测试辅助：按"最近使用 → 最久未用"的顺序返回所有 key
    std::vector<int> keys_in_order() const;

private:
    // using 起类型别名：链表节点存 (key, value) 一对
    // 节点里存 key 是必须的：淘汰表尾时，我们要拿 key 去 map 里把对应的索引删掉！
    using Item = std::pair<int, std::string>;

    size_t capacity_;   // 最大容量，构造时给定

    // 双向链表：表头(front) = 最近使用，表尾(back) = 最久未用
    std::list<Item> items_;

    // 哈希表：key -> 该 key 在 items_ 里的迭代器
    // 存迭代器的好处：拿到它就能直接 splice（剪切到表头）或 erase（删除），一步到位 O(1)，不用遍历链表
    std::unordered_map<int, std::list<Item>::iterator> index_;
};