"""
retrieval.py —— 检索：从一堆段落里找出和问题最相关的几段

【这是整个 RAG 的核心，也是最值得讲的部分。】

整体思路分三步：

  1. 把每段文本变成一个"向量"（一串数字），让"意思相近"的文本在这个
     数字空间里也"靠得近"
  2. 把用户的提问也变成向量
  3. 算提问向量和每段向量的相似度，取最相似的 top_k 段

【本文件用零依赖的方式实现第 1 步】

真实的 embedding 是用神经网络模型算的（比如 BGE、text-embedding-3）。
但为了让你**不装任何库就能跑通**，这里先用一个经典方法：**TF-IDF**。

它不需要模型，纯算词频。效果不如神经 embedding，但对于"从几篇文档里找相关段落"
这种任务已经能用，而且**它的原理你完全能讲清**。

【关键设计：接口和实现分开】

Retriever 是"接口"（抽象基类），TfidfRetriever 是"实现"。
后面接真模型时，只要再写一个 EmbeddingRetriever，
其余代码一行都不用改。这叫"面向接口编程"。

【面试价值】
能讲清 TF-IDF 是什么、为什么中文不能按空格切词、什么是余弦相似度、
为什么向量检索要用近似算法（HNSW/IVF）—— 这些都能从这个文件展开。
"""

from collections import Counter
import math
import re
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# 停用词：必须丢掉那些"到处都是、但毫无信息量"的词
# ---------------------------------------------------------------------------
#
# 【为什么必须做这一步？我踩过一个很典型的坑】
#
# 问 "token 是什么" 时，系统给出的答案是
# "为什么不是每次只加一个位置？" —— 完全不相关。
#
# 原因：那句话里有「什」「么」「是」「什么」四个词和问题重合，
# 而真正正确的 "token 是模型处理文本的最小单位" 只有 "token" 一个词重合。
# 按"命中词数"算，错误答案反而赢了。
#
# **问题出在疑问词被当成了内容词。** "什么是……" 里的"什么"和"是"
# 是提问的句式，不是要检索的内容。用户真正想问的是 "token"。
#
# 而且 TF-IDF 的 IDF 本该自动压低这些词的权重 —— 但它只有在
# **语料足够大**时才准。我们这里只有几十个句子，"什么"恰好只出现过一两次，
# IDF 反而很高。**小语料下 IDF 统计不可靠，必须靠显式停用词兜底。**
#
# 这也是标准信息检索流程里一定要有"去停用词"这一步的原因。
# 中文常见停用词表有几百到上千个（哈工大停用词表等），
# 这里只挑了和本项目最相关的，够用。

# 单字停用词：这些字几乎只起语法作用，不含信息
_STOP_CHARS = set(
    "的 了 是 在 和 与 及 或 有 我 你 他 她 它 这 那 不 也 就 都 而 但 很 "
    "会 能 要 上 下 中 个 们 之 其 为 以 到 从 对 说 被 把 让 给 又 还 只 "
    "更 最 可 该 等 各 每 些 么 呢 吗 吧 啊 什 怎 如 何 哪 谁 因 所 但 "
    "着 过 太 再 才 已 将 或 且 则 于 由 并 却 仍".split()
)

# 多字停用词：疑问句式、指代、连接词
_STOP_WORDS = set(
    "什么 怎么 为什么 如何 哪些 哪个 哪里 是否 可以 我们 你们 他们 它们 "
    "这个 那个 这些 那些 因为 所以 但是 而且 如果 就是 不是 已经 一个 "
    "没有 自己 时候 这样 那样 还是 或者 以及 通过 进行 需要 应该 能够 "
    "关于 对于 由于 然后 因此 不过 只是 一些 一样 不同 的话 来说 而言 "
    "一定 必须 主要 基本 非常 特别 可以 什么".split()
)


def _is_stopword(token: str) -> bool:
    if len(token) == 1:
        return token in _STOP_CHARS
    return token in _STOP_WORDS


# ---------------------------------------------------------------------------
# 分词：把一句话变成一串"词"
# ---------------------------------------------------------------------------

def tokenize(text: str) -> List[str]:
    """把文本切成词，并丢掉停用词。

    【中文为什么麻烦？】
    英文单词之间有空格，split() 就能切开。
    中文没有空格，"今天天气很好"到底该切成"今天/天气/很好"还是
    "今/天/天/气/很/好"？这就需要"分词"，而分词本身是个难题，
    通常要用 jieba 之类的库。

    【本文件的做法：不引入库，用字符级切分】

      * 英文和数字：按非字母数字字符切开，并转小写
      * 中文：每个字算一个词（unigram），同时把相邻两个字也当一个词（bigram）
      * 最后统一过一遍停用词表

    bigram 很关键：单看"银"和"行"两个字没有意义，但"银行"这个 bigram 有。
    加上 bigram 之后，检索效果会明显变好。

    【面试时怎么说】
    "生产系统会用 jieba 分词或 BPE 子词切分，并配一张停用词表；
    为了零依赖我用了字符级 unigram + bigram 近似，效果差一些但能跑通全流程。"
    这样回答既诚实又显示你知道正确做法。
    """
    text = text.lower()
    tokens: List[str] = []

    # 连续的英文/数字算一个词
    for word in re.findall(r"[a-z0-9]+", text):
        tokens.append(word)

    # 中文：先取出所有汉字，再同时生成 unigram 和 bigram
    chinese = re.findall(r"[\u4e00-\u9fff]", text)
    tokens.extend(chinese)
    for i in range(len(chinese) - 1):
        tokens.append(chinese[i] + chinese[i + 1])

    # 去掉停用词 —— 这一步看着简单，但直接决定了检索质量
    return [t for t in tokens if not _is_stopword(t)]


# ---------------------------------------------------------------------------
# TF-IDF：给每个词算一个"重要程度"权重
# ---------------------------------------------------------------------------
#
# 【TF】Term Frequency，词频：一个词在这段文本里出现几次
#      出现越多，说明这段文本越是在讲它。
#
#      ⚠️ 这里有个真实的坑，我踩过：
#
#      一开始我用的是最常见的写法 TF = 出现次数 / 这段的总词数。
#      结果检索"什么是内存泄漏"时，正确答案"……几乎不会出现内存泄漏……"
#      输给了一句不相关的短句"为什么不是每次只加一个位置？"。
#
#      原因：长句子被自己的长度稀释了。
#        "什么" 在 25 词的短句里 → TF = 1/25 = 0.040
#        "内存" 在 120 词的长句里 → TF = 1/120 = 0.008
#      差了 5 倍。于是"内存泄漏"这种稀有关键词的优势，被句子长度抹掉了。
#
#      正确写法是 **TF = 1 + log(出现次数)**。它只跟出现次数有关，
#      不跟句子长度有关。为什么不需要再除以长度？因为最后算的是
#      **余弦相似度**，而余弦本身就会把向量归一化 —— 长度的影响已经在
#      那一步处理掉了，再除一次就是重复惩罚。
#
#      这也是 TF-IDF 的标准写法（sublinear TF scaling）。教训是：
#      **不要盲目套用一个"常见公式"，要想清楚每一部分到底在补偿什么。**
#
# 【IDF】Inverse Document Frequency，逆文档频率。
#      如果一个词在**所有**段落里都出现（比如"的""是"），
#      它就没有区分度 —— 谁都有它。所以它的权重应该低。
#      IDF = log(总段落数 / 包含该词的段落数)
#      包含它的段落越少 → 分母越小 → IDF 越大 → 权重越高。
#
# 【TF-IDF 权重】两者相乘。既在这段里常出现、又在别处少见的词，最有区分度。
#
# 【向量】把每段文本表示成"词 → 权重"的字典，就是一个稀疏向量。
#      没有出现的词权重是 0（我们不存，省空间）—— 这就是"稀疏"的含义。


def _tf_weight(count: int) -> float:
    """把"出现次数"转成 TF 权重。用 1 + log(次数)，不除以文本长度。"""
    return 1.0 + math.log(count)


class TfidfRetriever:
    """基于 TF-IDF 的检索器。零依赖，纯 Python。"""

    def __init__(self) -> None:
        self.chunks: List[str] = []
        self.chunk_vectors: List[Dict[str, float]] = []
        self.idf: Dict[str, float] = {}
        self.chunk_norms: List[float] = []

    # ---- 建索引 ----
    def index(self, chunks: List[str]) -> None:
        """把所有段落"吃"进去，预先算好每段的向量。

        为什么要预先算？因为检索会被调用很多次，而建索引只做一次。
        这是典型的"用空间和预处理时间换查询速度"。
        """
        self.chunks = list(chunks)
        if not self.chunks:
            raise ValueError("没有可索引的段落")

        # 第一步：统计每个词出现在多少个段落里（用于算 IDF）
        doc_freq: Counter = Counter()
        tokenized: List[List[str]] = []
        for chunk in self.chunks:
            toks = tokenize(chunk)
            tokenized.append(toks)
            for word in set(toks):  # set 去重：同一段里出现多次只算一次
                doc_freq[word] += 1

        # 第二步：算每个词的 IDF
        n_docs = len(self.chunks)
        self.idf = {
            word: math.log((n_docs + 1) / (freq + 1)) + 1.0  # 加 1 平滑，避免除零
            for word, freq in doc_freq.items()
        }

        # 第三步：算每段的 TF-IDF 向量
        self.chunk_vectors = []
        self.chunk_norms = []
        for toks in tokenized:
            tf = Counter(toks)
            vector = {
                word: _tf_weight(count) * self.idf.get(word, 1.0)
                for word, count in tf.items()
            }
            self.chunk_vectors.append(vector)
            self.chunk_norms.append(_norm(vector))

    # ---- 查询 ----
    def search(self, query: str, top_k: int = 3) -> List[Tuple[float, int, str]]:
        """返回 [(相似度, 段落下标, 段落内容), ...]，按相似度从高到低。

        【Python 知识点】返回多个值
            Python 里没有"元组类型"的负担，直接 return a, b, c 就是返回一个元组。
            调用方可以 `score, idx, text = result` 这样一次拆开（解包）。
        """
        if not self.chunks:
            raise ValueError("还没建索引，先调用 index()")

        query_vector = self._to_vector(tokenize(query))
        query_norm = _norm(query_vector)
        if query_norm == 0:
            return []

        scored: List[Tuple[float, int, str]] = []
        for i, vec in enumerate(self.chunk_vectors):
            score = _cosine(query_vector, vec, query_norm, self.chunk_norms[i])
            scored.append((score, i, self.chunks[i]))

        # 按相似度降序排序
        # 【Python 知识点】sorted + key + lambda
        #   key 指定"按什么排序"，lambda 是个匿名函数。
        #   reverse=True 表示从大到小。
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[:top_k]

    def _to_vector(self, tokens: List[str]) -> Dict[str, float]:
        """把一串词变成 TF-IDF 向量。

        ⚠️ 这里的 TF 算法必须和 index() 里**完全一致**，否则查询向量和
        文档向量不在同一个"尺度"上，相似度就失去意义了。
        这是很常见的一类 bug：改了一处忘了改另一处。
        """
        if not tokens:
            return {}
        tf = Counter(tokens)
        return {
            word: _tf_weight(count) * self.idf.get(word, 0.0)
            for word, count in tf.items()
        }


# ---------------------------------------------------------------------------
# 向量运算：余弦相似度
# ---------------------------------------------------------------------------
#
# 【为什么用余弦而不是欧氏距离？】
#
# 余弦相似度衡量的是两个向量的**方向**是否一致，而不管长度。
# 这对文本很重要：一段长文本和一段短文本讲同一件事，
# 它们的词频向量长度差很多，但方向接近 → 余弦相似度依然很高。
# 用欧氏距离的话，长文本会被判成"不相似"，这就错了。
#
# 公式：cos(a, b) = (a · b) / (|a| * |b|)
#   a · b  是点积：对应位置相乘再求和
#   |a|    是模长：sqrt(各分量平方和)


def _dot(a: Dict[str, float], b: Dict[str, float]) -> float:
    """点积。只遍历较短的字典，效率更高（稀疏向量的常见优化）。"""
    if len(a) > len(b):
        a, b = b, a
    return sum(value * b.get(word, 0.0) for word, value in a.items())


def _norm(vec: Dict[str, float]) -> float:
    """向量模长。"""
    return math.sqrt(sum(value * value for value in vec.values()))


def _cosine(a: Dict[str, float], b: Dict[str, float],
            a_norm: float, b_norm: float) -> float:
    if a_norm == 0 or b_norm == 0:
        return 0.0
    return _dot(a, b) / (a_norm * b_norm)


# ---------------------------------------------------------------------------
# 第二种检索器：神经 embedding（阶段 2）
# ---------------------------------------------------------------------------
#
# 【它和 TF-IDF 的根本区别】
#
#   TF-IDF       比的是"字面上有没有相同的词"
#   embedding    比的是"意思像不像"
#
# 所以 TF-IDF 有个天生的毛病：问"内存泄露"找不到"内存泄漏"（差一个字），
# 问"怎么让程序跑得更快"找不到"性能优化"（一个词都不重合）。
# embedding 能处理这些，因为它是模型学出来的语义表示。
#
# 【为什么两者都要留着？】
#
# 因为它们各有优劣，而且**用数据对比它们的效果本身就是项目亮点**：
#
#   TF-IDF       优点：零依赖、极快、可解释（能说出是哪个词匹配上了）
#                缺点：无法处理同义词
#   embedding    优点：语义匹配
#                缺点：要调 API（有成本、有延迟），可解释性差
#
# 生产系统的常见做法是**两者都用**（混合检索），再把结果融合排序。
# 那就是阶段 4 要做的。


class EmbeddingRetriever:
    """用神经 embedding 做检索。接口和 TfidfRetriever 完全一样。

    【"接口一样"为什么重要？】
    因为调用方（main.py）不需要知道用的是哪一种。
    加这个类的时候，main.py 里只多了一个 if，其他代码一行没改。
    这就是面向接口编程的实际价值 —— 不是理论，是"改需求时少改代码"。

    【为什么不用 numpy？】
    因为要维持零依赖。而且这里的规模（几十到几千段、几百维）
    纯 Python 完全够用。真实系统才会用 numpy/FAISS 做矩阵运算。
    面试时这是个好话题：**"什么时候该上 numpy？"**
    答案是数据量大到 Python 循环成为瓶颈时 —— 而不是一上来就上。
    """

    def __init__(self, client=None, batch_size: int = 16) -> None:
        if client is None:
            from llm_client import LlmClient
            client = LlmClient()   # 没配 key 会抛 ConfigError
        self.client = client
        self.batch_size = batch_size
        self.chunks: List[str] = []
        self.vectors: List[List[float]] = []
        self.norms: List[float] = []

    def index(self, chunks: List[str]) -> None:
        """把所有段落转成向量。

        【为什么要分批？】
        一次性把 1000 段全发给 API，可能超过服务商的单次上限，
        也容易超时。分批（batch）是调用外部 API 的标准做法。

        【为什么要显示进度？】
        因为建索引要发网络请求，慢的话用户会以为程序卡死了。
        显示进度是最基本的体验设计。
        """
        self.chunks = list(chunks)
        if not self.chunks:
            raise ValueError("没有可索引的段落")

        self.vectors = []
        total = len(self.chunks)
        for start in range(0, total, self.batch_size):
            batch = self.chunks[start:start + self.batch_size]
            vecs = self.client.embed(batch)
            if len(vecs) != len(batch):
                raise RuntimeError(
                    f"返回的向量条数不对：发了 {len(batch)} 条，"
                    f"收到 {len(vecs)} 条"
                )
            self.vectors.extend(vecs)
            done = min(start + self.batch_size, total)
            print(f"    向量化进度 {done}/{total}", end="\r", flush=True)

        if total > self.batch_size:
            print()  # 进度行结束后换行

        self.norms = [_norm_list(v) for v in self.vectors]

    def search(self, query: str, top_k: int = 3) -> List[Tuple[float, int, str]]:
        if not self.chunks:
            raise ValueError("还没建索引，先调用 index()")

        q_vec = self.client.embed([query])[0]
        q_norm = _norm_list(q_vec)
        if q_norm == 0:
            return []

        scored: List[Tuple[float, int, str]] = []
        for i, vec in enumerate(self.vectors):
            score = _cosine_list(q_vec, vec, q_norm, self.norms[i])
            scored.append((score, i, self.chunks[i]))

        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[:top_k]


def _dot_list(a: List[float], b: List[float]) -> float:
    """稠密向量的点积。和稀疏版不同，这里必须遍历所有维度。"""
    return sum(x * y for x, y in zip(a, b))


def _norm_list(vec: List[float]) -> float:
    return math.sqrt(sum(x * x for x in vec))


def _cosine_list(a: List[float], b: List[float],
                 a_norm: float, b_norm: float) -> float:
    if a_norm == 0 or b_norm == 0:
        return 0.0
    return _dot_list(a, b) / (a_norm * b_norm)


# ---------------------------------------------------------------------------
# 自己测一下： python src/retrieval.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== 分词演示 ===")
    for text in ["我喜欢吃苹果", "I love Python 3.12", "银行的利息"]:
        print(f"  {text!r} → {tokenize(text)}")
    print("  注意 '银行' 和 '行的' 都被切成了 bigram，这就是为什么要加 bigram")
    print()

    corpus = [
        "Python 是一种解释型语言，代码简洁，适合做数据处理和人工智能应用。",
        "C++ 是编译型语言，运行速度快，但需要手动管理内存，容易出错。",
        "向量检索的核心是把文本转成向量，然后用余弦相似度找最接近的段落。",
        "今天天气很好，适合出门散步，公园里的花都开了。",
        "内存泄漏是指程序申请了内存却忘记释放，时间长了会把内存耗尽。",
    ]

    print("=== 建索引并检索 ===")
    r = TfidfRetriever()
    r.index(corpus)
    print(f"  索引了 {len(corpus)} 段，词表大小 {len(r.idf)}")
    print()

    for query in ["什么语言适合做人工智能", "内存泄漏是什么", "怎么找相似的文本"]:
        print(f"  提问：{query}")
        for score, idx, text in r.search(query, top_k=2):
            print(f"    {score:.4f}  [{idx}] {text}")
        print()
