"""
synonym_probe.py —— 量化"换个说法会不会排错"这个缺陷

【为什么需要这个工具】

README 里有一条已知局限："用词频匹配，换个说法可能排不准"。
但"可能排不准"是个模糊的说法 —— **说不清有多不准，就没法证明改进有效**。

这个工具把它变成数字：准备 7 组**同一个意思的不同问法**（每组 4 种），
看检索能不能把同一个目标段落排到第一。

有了这个基线，接上真 embedding 之后就能回答：
    "同义问法的 hit@1 从 60.7% 提升到 XX%"

**这才叫"解决问题"，而不是"换了个技术"。**

【为什么每组 4 种问法】

因为要测的是"对说法的敏感度"。同一个意思用 4 种说法问，
如果排名在 1 和 3 之间乱跳，说明系统对措辞很敏感 ——
这就是词面匹配的固有缺陷。

用法：
    python tools/synonym_probe.py                  # 测 TF-IDF（默认）
    python tools/synonym_probe.py --retriever embedding   # 测 embedding（需 key）
    python tools/synonym_probe.py --size 200       # 换切分大小
"""

import argparse
import os
import sys

# 让脚本能从任意目录运行
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from chunking import chunk_by_chars, clean_text, read_text  # noqa: E402
from console import setup as setup_console  # noqa: E402
from retrieval import EmbeddingRetriever, TfidfRetriever  # noqa: E402


# ---------------------------------------------------------------------------
# 测试用例
# ---------------------------------------------------------------------------
# 每一项是 (组名, 目标段落的特征词, [4 种问法])
#
# 特征词用来定位"正确答案是哪一段" —— 在语料里找到包含它的段落下标。
# 用特征词而不是写死下标，是因为改切分大小后下标会变。
CASES = [
    ('hash-collision', '链地址法',
     ['哈希表怎么解决冲突', '哈希冲突怎么处理',
      '键撞在一起了怎么办', '两个键映射到同一个位置']),
    ('array-vs-list', '链表虽然理论复杂度',
     ['链表和数组哪个快', '数组和链表有什么区别',
      '什么时候该用链表', '动态数组和链表性能对比']),
    ('amortized', '摊还',
     ['动态数组为什么要扩容', '为什么扩容要翻倍',
      'vector 扩容为什么是两倍', '每次加一个位置不行吗']),
    ('rag-hallucination', '减少幻觉',
     ['RAG 为什么能减少幻觉', '检索增强生成有什么好处',
      '怎么让模型不乱编', 'RAG 能消除幻觉吗']),
    ('embedding', '嵌入向量',
     ['什么是余弦相似度', '怎么算两个向量像不像',
      'embedding 是什么', '向量相似度怎么计算']),
    ('chunking', '切分是 RAG',
     ['切分大小怎么选', '文档切多碎合适',
      '分段太细会有什么问题', 'chunk 大小的影响']),
    ('token', 'token 是模型处理文本',
     ['token 是什么', '为什么按 token 计费',
      '模型怎么处理文本', '一个汉字算几个 token']),
]


def build_corpus(size):
    chunks = []
    data_dir = os.path.join(ROOT, 'data')
    for name in sorted(os.listdir(data_dir)):
        if not name.endswith('.txt'):
            continue
        text = clean_text(read_text(os.path.join(data_dir, name)))
        chunks.extend(chunk_by_chars(text, size=size, overlap=size // 5))
    return chunks


def main():
    parser = argparse.ArgumentParser(description='同义问法鲁棒性测试')
    parser.add_argument('--retriever', default='tfidf',
                        choices=['tfidf', 'embedding'])
    parser.add_argument('--size', type=int, default=400, help='切分大小')
    parser.add_argument('--top-k', type=int, default=5, help='看前几名')
    args = parser.parse_args()

    chunks = build_corpus(args.size)
    if args.retriever == 'embedding':
        retriever = EmbeddingRetriever()
    else:
        retriever = TfidfRetriever()
    retriever.index(chunks)

    print(f'语料: {len(chunks)} 段  检索器: {args.retriever}  '
          f'切分大小: {args.size}')
    print()

    total = 0
    hit1 = 0
    hit3 = 0
    out_of_topk = 0
    rows = []

    for name, marker, queries in CASES:
        target = None
        for i, c in enumerate(chunks):
            if marker in c:
                target = i
                break
        if target is None:
            rows.append((name, None, []))
            continue

        ranks = []
        for q in queries:
            results = retriever.search(q, top_k=args.top_k)
            rank = None
            for pos, (_score, idx, _text) in enumerate(results, 1):
                if idx == target:
                    rank = pos
                    break
            total += 1
            if rank == 1:
                hit1 += 1
            if rank is not None and rank <= 3:
                hit3 += 1
            if rank is None:
                out_of_topk += 1
            ranks.append(rank if rank is not None else 0)
        rows.append((name, target, ranks))

    # 注意：这里不能用 f-string 混 .format()。
    # f-string 里的 {} 会被当成"要插值的表达式"，于是 .format 的占位符
    # 就变成了语法错误。两者只能选一个。
    header = ('CASE'.ljust(20) + 'TGT'.rjust(5)
              + f'   RANK PER PHRASING (0 = 掉出前 {args.top_k} 名)')
    print(header)
    print('-' * len(header))
    for name, target, ranks in rows:
        if target is None:
            print(f'{name:<20}{"?":>5}   目标段落没找到（特征词不存在，检查语料）')
            continue
        spread = max(ranks) - min(ranks) if ranks else 0
        cells = '  '.join(str(r) for r in ranks)
        flag = '  <-- 摆动大' if spread >= 2 else ''
        print(f'{name:<20}{target:>5}   {cells}{flag}')
    print('-' * len(header))
    print()
    if total:
        print(f'hit@1 = {hit1}/{total} = {hit1/total:.1%}')
        print(f'hit@3 = {hit3}/{total} = {hit3/total:.1%}')
        print(f'掉出前 {args.top_k} 名 = {out_of_topk}/{total} = {out_of_topk/total:.1%}')
        print()
        print('怎么读这组数字：')
        print('  hit@1 高   -> 不管怎么问都能排第一，说明对措辞不敏感')
        print('  hit@3 高   -> 至少能召回，只是排得不够靠前')
        print('  掉出前N=0  -> 从来不会"找不到"，问题不是召回而是排序')
        print()
        print('  注意：这组数字是**基线**。接上真 embedding 后再跑一次，')
        print('       对比才有意义。如果提升很小，那说明在这个小语料上')
        print('       词面匹配已经够用 —— 这本身也是诚实且有用的结论。')
    return 0


if __name__ == '__main__':
    setup_console()
    sys.exit(main())
