# Python 补齐指南（只学这个项目用到的）

你说了：**"只会语法，没写过完整程序（没写过类/文件/第三方库）"**。

这份指南解决的就是这个差距。但**不要先学完再做项目** —— 那是经典陷阱，
两个月后你还在做练习题，没有项目。正确做法是**边做边补，缺什么学什么**。

---

## 先跑起来（5 分钟）

```powershell
cd minirag
python src\main.py --eval
python src\main.py --ask "什么是内存泄漏"
```

**零依赖**，不用 `pip install` 任何东西。看到输出就说明环境没问题。

然后按下面的顺序读代码。每个知识点都标注了"在哪个文件的哪一段"。

---

## 1. 模块和 import

```python
# retrieval.py 的开头
from collections import Counter
import math
import re
from typing import Dict, List, Tuple
```

| 写法 | 含义 |
|---|---|
| `import math` | 引入整个模块，用的时候写 `math.sqrt(x)` |
| `from collections import Counter` | 只引入 `Counter`，用的时候直接写 `Counter()` |
| `from typing import List` | 类型提示，**不影响运行**，只是给人看的 |

**和 C++ 的区别**：Python 没有头文件，没有 `#include`，没有编译。
`import` 是在**运行时**执行的，模块第一次被 import 时整个文件会被执行一遍。

**注意 retrieval.py 底部这段：**

```python
if __name__ == "__main__":
    ...
```

它保证"直接运行这个文件"时下面的代码才执行；被别的文件 `import` 时不执行。
**每个 .py 文件都该有这个保护。**

> 📖 读：`retrieval.py` 开头和第 300 行以后

---

## 2. 类：`class`、`__init__`、`self`

```python
class TfidfRetriever:
    def __init__(self) -> None:          # 构造函数
        self.chunks = []                  # 成员变量（注意 self.）
        self.chunk_vectors = []

    def index(self, chunks):              # 成员函数（方法）
        self.chunks = list(chunks)        # 改成员变量必须写 self.
```

**和 C++ 最大的区别：每个方法第一个参数必须是 `self`。**

```cpp
// C++：成员函数不用显式传 this
class Foo {
  void bar() { x_ = 1; }
};
```
```python
# Python：self 是显式参数，调用时不用传（解释器自动传）
class Foo:
    def bar(self):
        self.x = 1        # 不能只写 x = 1！那会创建一个局部变量
```

**`self` 就是 C++ 的 `this`，只是 Python 要求你显式写出来。**

**注意 `__init__` 两边是两个下划线**（dunder = double underscore）。
Python 有几十个这种"魔法方法"：`__init__`（构造）、`__len__`（len()）、
`__str__`（print 时的显示）等。

> 📖 读：`retrieval.py` 的 `class TfidfRetriever`
> 📖 读：`answering.py` 的 `class Answerer`（接口）/ `ExtractiveAnswerer`（实现）

---

## 3. 文件读写：`with` 语句

```python
# chunking.py
def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()
```

| 部分 | 含义 |
|---|---|
| `open(path, "r", ...)` | 打开文件，`"r"` 是只读（`"w"` 是写，`"a"` 是追加） |
| `encoding="utf-8"` | **必须写**，否则 Windows 上中文会乱码 |
| `as f` | 把文件对象绑定到 `f` |
| `with` | 代码块结束时**自动关闭文件**，即使中途出错也会关 |

**为什么用 `with` 而不手动 `f.close()`？**
如果 `f.read()` 抛异常，手动 close 那行就不会执行，文件句柄泄漏了。
`with` 保证无论如何都会关。这叫**上下文管理器**。

```python
# 不用 with 的写法（容易漏掉 close）
f = open(path, encoding="utf-8")
text = f.read()
f.close()          # 如果 read() 抛异常，这行永远执行不到
```

**和 C++ 对比**：C++ 要用 RAII（构造函数开文件、析构函数关文件）来达到同样效果。
Python 的 `with` 就是语法层面的 RAII。

> 📖 读：`chunking.py` 的 `read_text`
> 📖 练习：写个函数，统计一个 txt 文件有多少行

---

## 4. 异常处理：`try` / `except` / `raise`

```python
# main.py
try:
    if args.eval:
        return do_eval(args)
    if args.ask:
        return do_ask(args)
except (ValueError, FileNotFoundError) as e:
    print(f"出错了：{e}", file=sys.stderr)
    return 1
```

```python
# chunking.py：主动抛异常
if size <= 0:
    raise ValueError("size 必须大于 0")
```

| 关键字 | 作用 | 对应 C++ |
|---|---|---|
| `try` | 尝试执行 | `try` |
| `except X as e` | 捕获 X 类型的异常 | `catch (X& e)` |
| `raise ValueError("...")` | 抛出异常 | `throw std::invalid_argument("...")` |

**和 C++ 的一个重要区别：Python 的异常很便宜，用它做正常控制流是常见做法。**
C++ 里异常有性能开销，所以常用错误码；Python 里 `try/except` 到处都是。

**最后一个重点：Python 没有"编译期检查"。** 拼错变量名、传错参数个数，
都要**运行到那一行**才会发现。所以你一定要多跑、多测。

> 📖 读：`chunking.py` 底部的自测（故意传错参数看会不会报错）
> 📖 读：`main.py` 的 `main()` 函数

---

## 5. 列表、字典、计数器

```python
# 列表：有序，可改
chunks = []
chunks.append("第一段")
chunks.extend(["第二段", "第三段"])     # 一次加多个
first = chunks[0]
last = chunks[-1]                      # 负数下标从末尾数！
sliced = chunks[1:3]                   # 切片：下标 1 到 2（含头不含尾）

# 字典：键值对，查找 O(1)
idf = {"内存": 3.2, "泄漏": 4.1}
idf["数据"] = 2.8
value = idf.get("不存在", 0.0)          # 取不到就给默认值，不报错

# 计数器：专门用来数数
from collections import Counter
tf = Counter(["内存", "泄漏", "内存"])
print(tf["内存"])                       # 2
print(tf.most_common(2))               # [('内存', 2), ('泄漏', 1)]
```

**`dict.get(key, default)` 是必须记住的写法**，它比 `if key in d:` 更简洁也更安全。

**列表推导式**（掌握了会让代码短很多）：

```python
# 普通写法
result = []
for word in words:
    if len(word) > 1:
        result.append(word)

# 推导式
result = [word for word in words if len(word) > 1]
```

> 📖 读：`retrieval.py` 的 `index()` 方法（大量用到 Counter 和字典推导式）
> 📖 读：`chunking.py` 的 `clean_text`（列表推导式）

---

## 6. 字符串和 f-string

```python
name = "世界"
count = 42

# f-string：字符串前面加 f，{} 里可以写任意表达式
print(f"你好，{name}！count = {count}")
print(f"比例：{0.7326:.1%}")            # 73.3%   （格式化百分比）
print(f"保留两位：{3.14159:.2f}")        # 3.14
print(f"对齐：{'abc':<10}|")             # abc       |  （左对齐补到 10 宽）
```

**f-string 是 Python 最常用的功能之一，一定要熟练。** 这个项目里到处都在用
（尤其 `main.py` 里打印评测表格那段）。

**常用字符串方法：**

```python
s = "  Hello World  "
s.strip()          # 去掉首尾空白
s.lower()          # 转小写
s.split()          # 按空白切分 → ['Hello', 'World']
"a,b,c".split(",") # 按逗号切分 → ['a', 'b', 'c']
",".join(["a","b"])# 拼起来 → 'a,b'
"abc".startswith("ab")   # True
```

> 📖 读：`main.py` 打印评测表格的那几行 `f"  {strategy:<10} {size:>5}  ..."`

---

## 7. 命令行参数：argparse

```python
# main.py
import argparse

parser = argparse.ArgumentParser(description="minirag")
parser.add_argument("--data", default="data", help="文档目录")
parser.add_argument("--ask", default="", help="要问的问题")
parser.add_argument("--eval", action="store_true", help="跑评测")
parser.add_argument("--top-k", type=int, default=3, help="召回几段")
args = parser.parse_args()

print(args.data)     # 字符串
print(args.eval)     # 布尔（--eval 出现就是 True）
print(args.top_k)    # 注意：命令行写 --top-k，变量名是 args.top_k（横线变下划线）
```

**这是写 CLI 工具的标准方式。** 它会自动生成 `--help` 输出。

> 📖 读：`main.py` 的 `main()` 函数

---

## 8. 虚拟环境和 pip（阶段 2 才会用到）

```powershell
# 创建虚拟环境（每个项目一个，避免依赖冲突）
python -m venv .venv

# 激活
.\.venv\Scripts\Activate.ps1

# 装包
pip install requests

# 退出
deactivate
```

**为什么需要虚拟环境？** 如果你在系统 Python 里装了 A 项目的包，
它可能和 B 项目需要的版本冲突。虚拟环境给每个项目一套独立的包。

**把 `pip freeze > requirements.txt` 生成的依赖清单一起提交到 GitHub**，
别人才能复现你的环境。

**这个项目现在不用装任何包** —— 阶段 2 接 API 时才会用到。

---

## 9. 调试技巧

```python
# 最简单粗暴：打印
print(f"调试：chunks 有 {len(chunks)} 段")
print(f"调试：第一个向量前 3 项 = {list(vector.items())[:3]}")

# 断言：如果条件不成立就抛异常，用来检查"这里本该成立"
assert len(chunks) > 0, "切分结果不能为空"
assert size > overlap, "overlap 必须小于 size"

# 交互式调试（在代码里插这一行，运行到这里会停下来进交互模式）
breakpoint()
```

**`breakpoint()` 是 Python 3.7+ 的内置函数**，比 `print` 强大得多：
停下来之后你可以查看所有变量的值、单步执行。
这个项目里我没用它是为了保持代码干净，但你调试时值得试试。

---

## 10. 一个真实的教训：我踩过的一个 Python 坑

**Python 的默认参数只会在函数定义时求值一次**，这会导致意外的共享状态：

```python
# 错误示范
def add_item(item, items=[]):     # 这个 [] 只创建一次！
    items.append(item)
    return items

print(add_item(1))    # [1]
print(add_item(2))    # [1, 2]   ← 不是 [2]！列表被共享了
```

```python
# 正确写法
def add_item(item, items=None):
    if items is None:
        items = []
    items.append(item)
    return items
```

**这类 bug 很隐蔽**，因为第一次调用一切正常。
记住规则：**默认参数不要用可变对象（list / dict / set）。**

---

## 学习顺序建议（2 周）

| 天 | 做什么 |
|---|---|
| Day 1 | 跑通 `python src\main.py --eval`，看懂输出。读本文档第 1-3 节 |
| Day 2 | 读 `chunking.py` 全文（它最短），做底部自测。改改默认参数看结果怎么变 |
| Day 3-4 | 读 `retrieval.py` 的 `tokenize` 和 `index`，理解 TF-IDF。第 4-5 节 |
| Day 5 | 读 `retrieval.py` 的 `search`、`_cosine`。第 6 节 |
| Day 6-7 | 读 `answering.py`，理解两阶段检索。第 7 节 |
| Day 8-9 | 读 `main.py`，看懂评测逻辑 |
| Day 10 | 自己动手：给 `data/` 加一篇你自己的文档，跑 `--eval` 看数字变化 |
| Day 11-12 | **动手练习**（见下） |
| Day 13-14 | 进入阶段 2：申请 API key，加 `EmbeddingRetriever` |

---

## 动手练习（做完这几个，Python 就算过关）

按难度排序：

1. **改一个参数**：把 `chunk_by_chars` 的默认 `overlap` 从 40 改成 0，
   跑 `--eval`，看 hit@1 怎么变。**解释为什么。**
2. **加一个数据文件**：自己写一篇 500 字的技术笔记放进 `data/`，
   跑 `--eval` 看数字。想想为什么变好或变差。
3. **写一个新函数**：在 `chunking.py` 里加 `chunk_by_sentences(text, n)`，
   按"每 n 句话一段"切分，然后在 `main.py` 的 `--strategy` 里加上它。
4. **加一个新指标**：在 `evaluate()` 里加 `hit@5`。
5. **实现一个接口**：写一个 `RandomRetriever`（随机返回 top_k 段），
   跑 `--eval`，看看 hit@1 是多少。**这是你的基线** ——
   任何检索器都必须明显超过它才有意义。
6. **修一个已知局限**：先跑 `python tools\synonym_probe.py` 看基线
   （hit@1 = 60.7%，hit@3 = 100%，掉出前 5 名 0 次）。
   **注意它的问题是"排序不稳"，不是"找不到"** —— 每次都能召回，
   只是排名在 1~3 之间跳。试着改进排序：把 BM25 混进来做加权，
   或者对召回的段落再做一次精排（这就是 recall-then-rerank）。

**练习 5 特别重要**：搭任何系统之前先有一个"随机基线"，
否则你不知道自己的效果到底是好还是差。这是工程思维，不只是写代码。

---

## 卡住了怎么办

把**具体的报错信息**或**具体那句话**发给我，说清你卡在哪一步。

不要只说"报错了"——说"运行 `python src\main.py --ask "xxx"` 报了
`KeyError: 'chunks'`，我猜是没先调 index()"，我就能精准回答。
