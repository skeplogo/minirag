"""
warmup.py —— 5 个热身题：确认你的 Python 手感

【怎么用】

    1. 每个题下面有 "TODO"，把 `return None` 换成你的代码
    2. 保存后运行：  python src/warmup.py
    3. 看输出：PASS 就是对了，FAIL 就是还没写对
    4. 全过 = 语法没问题，可以开始改真实代码

【为什么先做这个】

    读懂代码和写代码是两件事。这 5 题覆盖了改项目时最常用的语法：
    函数定义、列表、列表推导式、字典遍历、f-string。

    卡在哪题，就只补那一题的知识 —— 不用系统学一整本书。
"""


# ============================================================
# 第 1 题：函数 + 返回值
# ============================================================
def add(a, b):
    """返回 a + b 的结果。

    输入：add(3, 5)
    期望：8
    """
    # TODO: 改成 return a + b
    return a + b


# ============================================================
# 第 2 题：列表长度
# ============================================================
def count_items(items):
    """返回列表里有多少个元素。

    输入：count_items(['a', 'b', 'c'])
    期望：3

    提示：Python 有内置函数 len()，直接用它
    """
    # TODO: 改成 return len(items)
    return len(items)


# ============================================================
# 第 3 题：列表推导式
# ============================================================
def double_all(nums):
    """返回一个新列表，每个元素是原来的 2 倍。

    输入：double_all([1, 2, 3])
    期望：[2, 4, 6]

    提示：列表推导式的格式是
          [ 对每个元素做的事  for 元素 in 列表 ]
    例：把每个数加 1 → [x + 1 for x in nums]
    """
    # TODO: 用列表推导式，一行写完
    return [x*2 for x in nums]


# ============================================================
# 第 4 题：字典遍历 + 累加
# ============================================================
def sum_values(d):
    """返回字典里所有 value 的和。

    输入：sum_values({'a': 1, 'b': 2, 'c': 3})
    期望：6

    提示：字典的 .items() 能同时拿到键和值
          for 键, 值 in d.items():
    然后在循环里把 值 累加到 total。
    """
    total = 0
    # TODO: 在这里写 for 循环，把每个 value 加到 total
    # （提示：把下面的 pass 换成你的 for 循环）
    for x,y in d.items():
        total+=y
    return total


# ============================================================
# 第 5 题：f-string 拼字符串
# ============================================================
def report(name, score):
    """返回字符串 "小明 考了 95 分"。

    输入：report("小明", 95)
    期望："小明 考了 95 分"

    提示：f-string 的写法是在引号前加 f，变量用 {} 包起来
          f"{变量1} 中间文字 {变量2}"
    注意空格：名字后面一个空格，"考了"后面一个空格，"分"前面一个空格
    """
    # TODO: 改成 return f"..."
    return f"{name} 考了 {score} 分"


# ============================================================
# 自测代码（这一部分不用改）
# ============================================================
def main():
    tests = [
        (1, "函数 + 返回值", lambda: add(3, 5), 8),
        (2, "列表长度", lambda: count_items(['a', 'b', 'c']), 3),
        (3, "列表推导式", lambda: double_all([1, 2, 3]), [2, 4, 6]),
        (4, "字典遍历", lambda: sum_values({'a': 1, 'b': 2, 'c': 3}), 6),
        (5, "f-string", lambda: report("小明", 95), "小明 考了 95 分"),
    ]

    passed = 0
    failed = []

    print("=" * 62)
    print("  热身题自测")
    print("=" * 62)

    for n, name, fn, want in tests:
        try:
            got = fn()
            if got == want:
                print(f"  [PASS] 第{n}题 {name}")
                passed += 1
            else:
                print(f"  [FAIL] 第{n}题 {name}")
                print(f"         得到：{got!r}")
                print(f"         期望：{want!r}")
                failed.append(n)
        except Exception as e:
            print(f"  [ERROR] 第{n}题 {name}")
            print(f"         {type(e).__name__}: {e}")
            failed.append(n)

    print("-" * 62)
    print(f"  通过 {passed}/5")

    if failed:
        print()
        print(f"  还要改的题：{failed}")
        print()
        print("  【提示：只指方向，不给答案】")
        hints = {
            1: "第1题：函数要把结果交给调用方 —— 用哪个关键字？（不是 print）",
            2: "第2题：Python 有个内置函数专门求长度，三个字母",
            3: "第3题：列表推导式的骨架是 [ 表达式 for 变量 in 列表 ]",
            4: "第4题：字典的 .items() 能同时给键和值，for 里写两个变量接住它",
            5: "第5题：f-string 在引号前加 f，变量放进大括号里",
        }
        for n in failed:
            print("   " + hints.get(n, ""))
        print()
        print("  还是不会？告诉我第几题，我讲那一个语法点。")
    else:
        print()
        print("  全部通过！语法没问题，可以开始改真实代码了。")

    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
