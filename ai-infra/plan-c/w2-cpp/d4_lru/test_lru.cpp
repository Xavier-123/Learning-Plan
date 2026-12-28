#include "lru_cache.h"

#include <cassert>    // assert：条件不成立就中止程序并打印失败行号（不引 gtest，零额外工具）
#include <cstdio>     // puts
#include <random>     // std::mt19937：伪随机数发生器（固定种子 = 每次跑出完全相同的操作序列，方便复现）
#include <string>     // std::string / std::to_string
#include <utility>    // std::pair
#include <vector>     // naive 版用的 vector

// ---------- case 1：容量 1 的边界 ----------
void case1_capacity_one() {
    LRUCache c(1);
    c.put(1, "a");
    c.put(2, "b");                       // 容量只有 1，put 2 应把 1 淘汰
    std::string out;                     // 用来接收 get 取出的值
    assert(!c.get(1, out));              // 断言：get(1) 应该返回 false
    assert(c.get(2, out) && out == "b"); // 断言：get(2) 返回 true 且值为 "b"
    assert(c.size() == 1);               // 断言：大小为 1
}

// ---------- case 2：重复 put 同一个 key → 更新值、刷新顺序、size 不变 ----------
void case2_put_existing() {
    LRUCache c(2);
    c.put(1, "a"); c.put(2, "b");
    c.put(1, "aa");                      // 重复 put 1：值应变为 "aa"，1 变成最近使用
    assert(c.size() == 2);               // size 不能变成 3，也不能少

    c.put(3, "c");                       // 此时最久未用的是 2 → 应该淘汰 2，而不是刚刷新过的 1
    std::string out;
    assert(!c.get(2, out));
    assert(c.get(1, out) && out == "aa");
    assert(c.get(3, out) && out == "c");
}

// ---------- case 3：淘汰顺序（最容易写错：put 之后接 get 刷新） ----------
void case3_eviction_order() {
    LRUCache c(2);
    std::string out;
    c.put(1, "a"); c.put(2, "b"); c.put(3, "c");   // 依次 put 1、2、3 → 超容量淘汰 1
    assert(!c.get(1, out));              // 确认 1 已被淘汰
    assert(c.get(2, out));               // get(2) 把 2 刷新成最近使用 → 3 变成最久未用
    c.put(4, "d");                       // 再 put 4，应该淘汰 3 而不是 2
    assert(!c.get(3, out));
    assert(c.get(2, out) && out == "b");
    assert(c.get(4, out) && out == "d");
}

// ---------- case 4：get 不存在的 key 返回 false，且不改变顺序 ----------
void case4_get_missing_keeps_order() {
    LRUCache c(2);
    std::string out;
    c.put(1, "a"); c.put(2, "b");        // 链表顺序：2 在前（最近），1 在后（最久）
    assert(!c.get(99, out));             // get(99) 不存在，返回 false
    c.put(3, "c");                       // 如果 get(99) 错误地改变了顺序，这里淘汰的就会不是 1
    assert(!c.get(1, out));              // 正确行为：1 一直没被动过，所以它被 3 挤掉了
    assert(c.get(2, out) && out == "b");
}

// ---------- case 5 的对照组：naive 版本（std::vector + 线性扫描，O(n) 但逻辑直白） ----------
struct NaiveLRU {
    size_t cap;                                // 容量上限
    std::vector<std::pair<int, std::string>> v; // v[0] 放最前面 = 最近使用，往后越来越久未用

    explicit NaiveLRU(size_t capacity) : cap(capacity) {}

    bool get(int key, std::string& out) {
        for (size_t i = 0; i < v.size(); ++i) {     // 从头开始一个个找
            if (v[i].first == key) {
                out = v[i].second;
                auto item = v[i];                   // 先把这一对拷出来（下一步 erase 后元素会前移）
                v.erase(v.begin() + i);             // 从原位置删掉
                v.insert(v.begin(), item);          // 插到 v[0] 表头（模拟"刷新为最近使用"）
                return true;
            }
        }
        return false;
    }

    void put(int key, const std::string& value) {
        for (size_t i = 0; i < v.size(); ++i) {
            if (v[i].first == key) {                // 已存在：改值 + 挪到最前
                v[i].second = value;
                auto item = v[i];
                v.erase(v.begin() + i);
                v.insert(v.begin(), item);
                return;
            }
        }
        v.insert(v.begin(), {key, value});          // 不存在：插到 v[0]
        if (v.size() > cap) v.pop_back();           // 超容量：pop_back 删最后（最久未用）
    }

    std::vector<int> keys() const {                 // 返回当前顺序的所有 key（供逐元素比较）
        std::vector<int> ks;
        for (const auto& p : v) ks.push_back(p.first);
        return ks;
    }
};

// 对拍（fuzz testing）：同一个随机操作流同时喂给 fast（我们的 LRUCache）和 slow（NaiveLRU），每一步比对两者
void fuzz(size_t capacity, int steps, unsigned seed) {
    LRUCache fast(capacity);
    NaiveLRU slow(capacity);

    std::mt19937 rng(seed);                     // 固定随机种子：bug 复现时跑一次同样的 seed 就能重现
    std::uniform_int_distribution<int> key_dist(0, 63);   // key 只从 0..63 里取 —— 范围故意小，让 key 频繁撞车！
                                                         // （如果 key 都在 0~1000000 里随机，大多数 put 都是新 key，测不到更新/顺序分支）
    std::uniform_int_distribution<int> op_dist(0, 99);     // 0..99 均匀分布，取 <40 当 get（40% 读、60% 写）
    std::uniform_int_distribution<int> val_dist(0, 9999);  // 随机 value 数值

    for (int step = 0; step < steps; ++step) {
        int key = key_dist(rng);
        std::string val = "v" + std::to_string(val_dist(rng));   // 先生成一个随机字符串，两边喂同一个值

        if (op_dist(rng) < 40) {                // 40% 概率做 get
            std::string f_out, s_out;
            bool f = fast.get(key, f_out);
            bool s = slow.get(key, s_out);
            assert(f == s);                     // 比对 1：命中与否必须一致
            if (f) assert(f_out == s_out);      // 比对 2：如果命中，取出的值必须一致
        } else {                                // 60% 概率做 put
            fast.put(key, val);
            slow.put(key, val);
        }
        assert(fast.size() == slow.v.size());   // 比对 3：每一步之后 size 必须一致
        assert(fast.keys_in_order() == slow.keys());   // 比对 4：内部链表顺序完全一致（std::vector 重载了 == 逐元素比较）
    }
}

int main() {
    case1_capacity_one();
    case2_put_existing();
    case3_eviction_order();
    case4_get_missing_keeps_order();
    puts("case 1-4 all passed");     // 前面 4 个 case 的任何一条 assert 失败，程序在那就中止了，不会走到这里

    fuzz(1, 100000, 20261225u);      // 容量 1 跑 10 万次随机操作（专测满容量立刻淘汰）
    fuzz(4, 100000, 20261226u);      // 容量 4 跑 10 万次
    fuzz(16, 100000, 20261227u);     // 容量 16 跑 10 万次
    puts("fuzz passed: capacity 1/4/16, 100000 ops each");   // 合计 30 万步对拍全过
    return 0;
}