#include "lru_cache.h"

LRUCache::LRUCache(size_t capacity) : capacity_(capacity) {
    // 初始化列表给 capacity_ 赋值；items_ 和 index_ 默认构造就是空容器
}

bool LRUCache::get(int key, std::string& out) {
    auto it = index_.find(key);          // O(1) 查哈希表；auto 让编译器自动推出 it 的类型（unordered_map 的迭代器）
    if (it == index_.end()) {            // end() 是"尾后"哨兵位置，返回 end() 表示没找到
        return false;                    // 未命中：不改链表顺序、不改 out（调用方看到 false 就不该用 out）
    }
    // 命中：
    // items_.splice(目标位置, 源链表, 要移动的迭代器) —— 把节点从原位置"摘下来"接到目标位置
    // 全程只改几个 next/prev 指针，不拷贝 value、不重新分配内存，时间 O(1)；而且其他迭代器都不失效
    // it->second 是 map 里存的 value（即链表迭代器），所以把它传给 splice
    items_.splice(items_.begin(), items_, it->second);
    out = it->second->second;            // 链表迭代器像指针：it->second 是链表迭代器，再 ->second 是节点里的 value（pair 的第二个元素）
    return true;
}

void LRUCache::put(int key, const std::string& value) {
    auto it = index_.find(key);          // 先看看这个 key 在不在
    if (it != index_.end()) {
        // 情况 A：key 已存在
        it->second->second = value;                          // 更新链表节点里的 value（map 存的是迭代器，节点内存没变，迭代器依然有效）
        items_.splice(items_.begin(), items_, it->second);   // 移到表头（刷新为最近使用）
        return;                                              // 直接返回：size 不变，也不会触发淘汰
    }

    // 情况 B：key 不存在 → 作为新节点插到表头，并登记进 map
    items_.emplace_front(key, value);    // emplace_front 在链表头部原地构造 pair(key, value)
    index_[key] = items_.begin();        // items_.begin() 此刻指向刚插入的新节点；把它存进 map[key]

    // 检查容量：如果超过 capacity_，淘汰表尾（最久未使用的那个）
    if (items_.size() > capacity_) {
        int old_key = items_.back().first;   // 先把表尾节点的 key 存到局部变量（下一步 pop_back 后 back() 就失效了）
        items_.pop_back();                   // 删除链表尾节点（list 的迭代器在删别的节点时不受影响，所以 map 里其他 key 的迭代器都还有效）
        index_.erase(old_key);               // 把表尾对应的 key 也从哈希表里删掉（别忘了这一步，否则 map 里留野迭代器）
    }
}

size_t LRUCache::size() const {
    return items_.size();
}

std::vector<int> LRUCache::keys_in_order() const {
    std::vector<int> keys;
    keys.reserve(items_.size());         // 预留空间，避免 push_back 反复扩容（正好用上 D3 的 reserve）
    for (const auto& item : items_) {    // 范围 for：按链表从头到尾顺序遍历，const auto& 只读引用不拷贝 string
        keys.push_back(item.first);      // 只收集 key（item.first），放进 vector 里
    }
    return keys;
}