"""
hybrid.py —— 混合检索：TF-IDF + embedding，用 RRF 融合

【为什么需要它】

    TF-IDF   擅长字面匹配（"内存泄漏"能精确命中）
    embedding 擅长语义匹配（"内存泄露"也能命中）

    两者各有优势，而且它们的"弱项"不重叠 —— 所以融合起来通常比单用更好。

【为什么用 RRF 而不是"分数相加"】

    TF-IDF 的分数普遍偏低（0.05 ~ 0.4），embedding 普遍偏高（0.6 ~ 0.95）。
    直接相加的话 embedding 会完全主导，TF-IDF 的意见被淹没。

    RRF（Reciprocal Rank Fusion，倒数排名融合）不看分数，只看名次：

        某个段落的得分 = Σ 1 / (k + 它在第 i 个检索器里的排名)

    k 通常取 60。加了 k 之后，第 1 名和第 2 名的差距被"压平"了，
    于是"两个榜都排前面"比"单方面排第一"更有优势 —— 这正是我们要的。

【接口】

    和 TfidfRetriever / EmbeddingRetriever 完全一样：
        index(chunks) / search(query, top_k)
    所以可以直接替换，调用方代码一行不用改。

【怎么测】

    python src\hybrid.py "列表切片怎么用"
    （需要 config_local.py 里配好 API key，因为 embedding 要调 API）
"""

import os
import sys
from typing import List, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from console import setup as setup_console  # noqa: E402
from retrieval import EmbeddingRetriever, TfidfRetriever  # noqa: E402


class HybridRetriever:
    """把 TF-IDF 和 embedding 的检索结果用 RRF 融合起来。"""

    def __init__(self, k: int = 60, candidate_pool: int = 20) -> None:
        """
        k              —— RRF 公式里的常数，默认 60（论文经验值）
        candidate_pool —— 每个检索器各取多少个候选来融合
                          （要比最终 top_k 大，否则融合没有意义）
        """
        self.tfidf = TfidfRetriever()
        self.embed = EmbeddingRetriever()
        self.k = k
        self.candidate_pool = candidate_pool
        self.chunks: List[str] = []

    # ---------------------------------------------------------------- 建索引
    def index(self, chunks: List[str]) -> None:
        """两个检索器分别建索引。"""
        self.chunks = list(chunks)
        self.tfidf.index(chunks)
        self.embed.index(chunks)

    # ---------------------------------------------------------------- 检索
    def search(self, query: str, top_k: int = 3) -> List[Tuple[float, int, str]]:
        """混合检索：返回 [(RRF分数, 段落下标, 段落原文), ...]，按分数降序。"""
        if not self.chunks:
            raise ValueError("还没建索引，先调用 index()")

        # ① 两个检索器各查一遍（各取 candidate_pool 个候选）
        tfidf_results = self.tfidf.search(query, top_k=self.candidate_pool)
        embed_results = self.embed.search(query, top_k=self.candidate_pool)

        # ② 算 RRF 分数
        #    每个检索器里，排名第 rank 的段落得 1 / (k + rank) 分。
        #    同一段落在两个检索器里都出现，分数累加。
        scores = {}

        for rank, (score ,idx, text) in enumerate(tfidf_results,1):
            scores[idx]= scores.get(idx, 0.0) + 1.0 / (self.k + rank)
        for rank, (score, idx, text) in enumerate(embed_results, 1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (self.k + rank)  
          # TODO 1：遍历 tfidf_results，把每个段落的下标当作 scores 的键，累加分数 
        #   提示：for rank, (_score, idx, _text) in enumerate(tfidf_results, 1):
        #             scores[idx] = scores.get(idx, 0.0) + 1.0 / (self.k + rank)
        #
        #   注意 `scores.get(idx, 0.0)` —— 如果这个下标还没出现过，就当 0.0 开始累加。

        # TODO 2：同样处理 embed_results（代码和 TODO 1 几乎一样，只是遍历的列表不同）

        # ③ 排序，取前 top_k，并转成标准的 (分数, 下标, 原文) 格式
        #   提示：ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        #         return [(score, idx, self.chunks[idx]) for idx, score in ranked[:top_k]]
        #
        #   注意解包顺序：scores.items() 给的是 (下标, 分数)，所以写 `for idx, score`。

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [(score, idx, self.chunks[idx]) for idx, score in ranked[:top_k]]


# ---------------------------------------------------------------------------
# 命令行自测：对比三种检索器
# ---------------------------------------------------------------------------

def main(argv):
    setup_console()

    if len(argv) < 2:
        print('用法：python src\\hybrid.py "你的问题"')
        return 1

    query = argv[1]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(root, "data")

    print(f"载入文档：{data_dir}")
    from chunking import chunk_by_paragraphs, clean_text, read_text

    chunks = []
    for name in sorted(os.listdir(data_dir)):
        if name.endswith(".txt"):
            text = clean_text(read_text(os.path.join(data_dir, name)))
            chunks.extend(chunk_by_paragraphs(text, max_chars=100))
    print(f"切成 {len(chunks)} 段")
    print()

    print("=" * 70)
    print(f"  问题：{query}")
    print("=" * 70)

    # TF-IDF
    print("\n【TF-IDF】")
    tfidf = TfidfRetriever()
    tfidf.index(chunks)
    for score, idx, text in tfidf.search(query, top_k=3):
        print(f"  {score:.4f}  {text[:60]}...")

    # 混合
    print("\n【混合（RRF 融合）】")
    hybrid = HybridRetriever()
    hybrid.index(chunks)
    for score, idx, text in hybrid.search(query, top_k=3):
        print(f"  {score:.6f}  {text[:60]}...")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
