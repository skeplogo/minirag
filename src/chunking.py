"""
chunking.py —— 文档切分

【为什么需要切分？】

LLM 一次能处理的文本有长度上限，而且把整本书塞进去也不现实。所以要把长文档
切成一段一段（chunk），检索时只把最相关的几段交给 LLM。

【为什么切分策略很重要？】

切分是 RAG 里最容易被忽视、但影响最大的一步：

  * 切得太碎 → 一段话被拆开，语义不完整，检索到的片段读不懂
  * 切得太大 → 一段里混了好几个主题，检索时"沾一点边"就被召回，噪音大
  * 完全不重叠 → 关键信息正好落在切口上，两边都不完整

所以这个文件提供了两种切分方式，后面会用实验数据对比它们的效果。
"""

from typing import List


def read_text(path: str) -> str:
    """读一个文本文件，返回内容。

    【Python 知识点】with 语句
        with open(...) as f: 会在代码块结束时自动关闭文件。
        不用手写 f.close()，即使中途出错也会关。这叫"上下文管理器"。
    """
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def clean_text(text: str) -> str:
    """做一点基础清洗：统一换行、去掉行首行尾空白、丢掉空行。"""
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]  # 丢掉空行
    return "\n".join(lines)


def chunk_by_chars(text: str, size: int = 200, overlap: int = 40) -> List[str]:
    """按固定字数切分，相邻块之间保留 overlap 个字的重复。

    这是最简单、也是最常用的切分方式。

    【参数含义】
        size    —— 每段最多多少字
        overlap —— 相邻段重复多少字。为什么要有它？
                   如果关键句子正好横跨切口，不重叠的话两段都不完整；
                   重叠一段就能保证它至少在某一段里是完整的。

    【Python 知识点】
        range(start, stop, step) 生成一个序列。
        切片 s[a:b] 取下标 a 到 b-1 的字符（含头不含尾）。
    """
    if size <= 0:
        raise ValueError("size 必须大于 0")
    if overlap < 0:
        raise ValueError("overlap 不能是负数")
    if overlap >= size:
        raise ValueError("overlap 必须小于 size，否则会无限循环")

    chunks: List[str] = []
    start = 0
    step = size - overlap  # 每次前进这么多

    while start < len(text):
        piece = text[start:start + size]
        if piece.strip():  # 跳过纯空白的块
            chunks.append(piece)
        start += step

    return chunks


def chunk_by_paragraphs(text: str, max_chars: int = 400) -> List[str]:
    """按自然段切分；如果某段太长，再用 chunk_by_chars 切开。

    好处是"尊重原文的语义边界" —— 一段话本来就讲一个意思，
    按段落切出来的块语义更完整。坏处是块的长度不均匀。

    面试时这是个可以展开讲的点：**切分粒度和语义完整性是矛盾的。**
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks: List[str] = []
    for para in paragraphs:
        if len(para) <= max_chars:
            chunks.append(para)
        else:
            # 太长的段落再按字数硬切
            chunks.extend(chunk_by_chars(para, size=max_chars, overlap=max_chars // 8))
    return chunks


# ---------------------------------------------------------------------------
# 自己测一下
# ---------------------------------------------------------------------------
# 用 `python src/chunking.py` 直接运行这个文件时，下面的代码会执行。
# 这叫 __main__ 保护：被别的文件 import 时不会执行。
if __name__ == "__main__":
    demo = "第一句话。第二句话。第三句话。第四句话。第五句话。第六句话。"
    print("原文：", demo)
    print("长度：", len(demo), "字")
    print()

    print("按 12 字切分，重叠 4 字：")
    for i, c in enumerate(chunk_by_chars(demo, size=12, overlap=4)):
        print(f"  [{i}] {c!r}")
    print()

    print("不重叠会怎样（overlap=0）：")
    for i, c in enumerate(chunk_by_chars(demo, size=12, overlap=0)):
        print(f"  [{i}] {c!r}")
    print()

    print("故意传错的参数会不会报错：")
    for bad in [(0, 0), (10, 10), (10, -1)]:
        try:
            chunk_by_chars(demo, size=bad[0], overlap=bad[1])
            print(f"  size={bad[0]} overlap={bad[1]} → 没报错（这不对！）")
        except ValueError as e:
            print(f"  size={bad[0]} overlap={bad[1]} → 正确报错：{e}")
