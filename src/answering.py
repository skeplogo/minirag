"""
answering.py —— 用检索到的段落回答问题

【RAG 的第二步：生成】

拿到最相关的几段之后，有两种做法：

  1. **抽取式**（extractive）：直接从原文里挑出最相关的句子返回。
     优点：不需要模型、不会有幻觉（因为每个字都来自原文）
     缺点：读起来生硬，不能综合多段信息

  2. **生成式**（abstractive）：把段落和问题一起交给 LLM，让它组织语言回答。
     优点：回答自然、能综合多段
     缺点：需要 API/模型，而且可能"幻觉"（编造原文里没有的内容）

本文件两个都实现了：
  * ExtractiveAnswerer —— 零依赖，现在就能跑
  * LlmAnswerer        —— 留好接口，等你申请到 API key 再启用

【面试价值】
"为什么 RAG 能减少幻觉？"的标准答案就在这里：
因为生成时把原文片段放进了 prompt，模型是在**给定材料**上做阅读理解，
而不是凭记忆瞎编。但要诚实补一句：**RAG 只能减少幻觉，不能消除** ——
模型仍可能错误地综合或过度推断。
"""

from typing import List, Tuple


class Answerer:
    """回答器的接口。

    【Python 知识点】抽象基类
        这里故意不写 __init__，也不强制子类必须实现 —— Python 没有
        C++ 那样的纯虚函数强制机制。真实项目里可以用 abc 模块：
            from abc import ABC, abstractmethod
        但对小项目来说，靠命名约定（子类都实现 answer）就够了。
        Python 的哲学是"我们都是成年人"，不强行拦你。
    """

    def answer(self, question: str, contexts: List[str]) -> str:
        raise NotImplementedError("子类必须实现 answer()")


def split_sentences(text: str) -> List[str]:
    """把一段文字切成句子。

    中文句子用 。！？ 分界。这里用正则一次切开，并丢掉空串。

    【Python 知识点】re.split 和"保留分隔符"
        普通 split 会把分隔符丢掉。这里用括号把分隔符包起来，
        Python 的 re.split 就会**保留**它，于是标点不会丢。
    """
    import re

    parts = re.split(r"([。！？!?])", text)
    sentences: List[str] = []
    # parts 是 ["句子1", "。", "句子2", "。", ...] 这样交替的
    for i in range(0, len(parts) - 1, 2):
        sentence = (parts[i] + parts[i + 1]).strip()
        if sentence:
            sentences.append(sentence)
    return sentences


class ExtractiveAnswerer(Answerer):
    """零依赖的抽取式回答：从检索到的段落里挑最相关的句子。

    【关键设计：两阶段检索】

    第一阶段（retrieval.py）已经找出了最相关的**段落**。
    第二阶段在这里：在这些段落**内部**再找最相关的**句子**。

    这个"粗粒度召回 → 细粒度精选"的模式在工业界叫 **recall then rerank**，
    是检索系统的标准架构。搜索引擎也是这么干的：
    先用倒排索引快速召回几千条，再用复杂模型精细排序取前十条。

    【为什么不能用"单字重叠"打分？】

    我第一版就是这么写的：数一句话里有几个字出现在问题中，
    再用 overlap / sqrt(长度) 打分。结果出了个真 bug。

    问"什么是内存泄漏"时，它选出的答案是"为什么不是每次只加一个位置？"。
    因为这句话里有"什""么""是"三个字和问题重合（得分 0.53），
    而真正正确的句子"……几乎不会出现内存泄漏……"虽然命中了
    "内存泄漏"这个关键短语，但只按单字算重合（得分 0.52），
    输给了前者。

    **根本原因：单字打分看不出"内存泄漏"是一个整体，
    而"是""么"这种高频虚字被赋予了和实词一样的权重。**

    正确做法是直接复用 TF-IDF：让它同时考虑
      * 词的重要性（IDF 高的词才有区分度）
      * 中文的 bigram（"内存""泄漏""内存泄漏"都是一个整体单位）

    于是"内存/泄漏"这些稀有 bigram 权重高，"是/么"权重低，
    正确答案自然排到第一。**同一个 bug 让我把两处代码统一到了一套打分逻辑上。**
    """

    # 太短的句子没有信息量（比如"是的。"），过滤掉
    MIN_SENTENCE_CHARS = 8

    def answer(self, question: str, contexts: List[str]) -> str:
        if not contexts:
            return "没有找到相关材料，无法回答这个问题。"

        # 把所有召回段落拆成句子，组成第二阶段的候选集
        sentences: List[str] = []
        for context in contexts:
            for sentence in split_sentences(context):
                if len(sentence) >= self.MIN_SENTENCE_CHARS:
                    sentences.append(sentence)

        if not sentences:
            return "没有找到相关材料，无法回答这个问题。"

        # 复用第一阶段的检索器，只是把粒度从"段落"换成"句子"
        # 注意：这里是延迟导入，避免 retrieval 和 answering 互相 import 时出问题
        from retrieval import TfidfRetriever

        retriever = TfidfRetriever()
        retriever.index(sentences)
        results = retriever.search(question, top_k=1)

        if not results:
            return "没有找到相关材料，无法回答这个问题。"

        best_score, _idx, best_sentence = results[0]

        lines = [f"答案（摘自材料）：{best_sentence}", "",
                 f"（该句与问题的相关度：{best_score:.3f}）", "", "参考材料："]
        for i, context in enumerate(contexts, 1):
            preview = context[:60].replace("\n", " ")
            lines.append(f"  [{i}] {preview}...")
        return "\n".join(lines)


SYSTEM_PROMPT = (
    "你是一个严谨的知识库问答助手。你的回答必须完全基于用户提供的材料。"
    "如果材料里没有足够的信息，你要直接说明，绝不编造。"
)


class LlmAnswerer(Answerer):
    """生成式回答：把检索到的段落拼进 prompt，交给大模型。

    用法（先照 config.example.py 配好 key）：

        answerer = LlmAnswerer()
        print(answerer.answer("什么是内存泄漏", contexts))

    没有 key 也能测 —— 用本地模拟服务器：

        python tools/mock_llm_server.py                    # 终端 1
        set MINIRAG_PROVIDER=custom                        # 终端 2
        set MINIRAG_BASE_URL=http://127.0.0.1:8899/v1
        set MINIRAG_API_KEY=test-key
        set MINIRAG_CHAT_MODEL=mock-model

    【为什么要把上下文放进 prompt？】
    因为这样模型是在"给定材料"上做阅读理解，而不是凭记忆回答。
    这就是 RAG 减少幻觉的原理。

    【Prompt 的写法很讲究，三个关键点】

      1. 明确角色和任务（"只根据下面提供的材料回答问题"）
      2. **明确允许说"不知道"** —— 这是最重要的一条！
         如果不写，模型面对材料里没有的问题时也会硬编一个答案，
         因为它被训练成"总要给出回答"。
      3. 要求给出依据（"说明结论来自哪一段材料"）——
         这样输出更容易核查，也方便你反查检索质量。

    【为什么 temperature 要调低？】
    见 llm_client.py。问答要的是准确，不是创意。
    温度调高会让同一个问题每次答案都不一样 —— 在问答场景里这是缺点。
    """

    def __init__(self, client=None, temperature: float = 0.2) -> None:
        # 延迟导入，这样不用 LLM 的时候完全不碰配置和网络
        if client is None:
            from llm_client import LlmClient
            client = LlmClient()      # 配置不对会在这里抛 ConfigError
        self.client = client
        self.temperature = temperature
        self.last_prompt = ""         # 存下来方便调试和展示

    def answer(self, question: str, contexts: List[str]) -> str:
        self.last_prompt = self._build_prompt(question, contexts)
        return self.client.chat(
            self.last_prompt,
            system=SYSTEM_PROMPT,
            temperature=self.temperature,
        )

    @staticmethod
    def _build_prompt(question: str, contexts: List[str]) -> str:
        """把材料和问题拼成 prompt。

        写成 staticmethod 是为了不用构造客户端也能看 prompt 长什么样 ——
        调试 prompt 的时候很有用。
        """
        material = "\n\n".join(
            f"[材料 {i}]\n{c}" for i, c in enumerate(contexts, 1)
        )
        return (
            "请**只根据下面提供的材料**回答问题。\n"
            "如果材料里没有足够的信息回答这个问题，就直接说"
            "「根据提供的材料无法回答」，不要编造。\n"
            "回答时请简要说明你是根据哪一段材料得出的结论。\n\n"
            f"=== 材料开始 ===\n{material}\n=== 材料结束 ===\n\n"
            f"问题：{question}\n"
            "回答："
        )


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    contexts = [
        "内存泄漏是指程序申请了内存却忘记释放。时间长了会把可用内存耗尽，"
        "最终导致程序崩溃。避免方法是配对使用 new/delete，"
        "或者用智能指针自动管理。",
        "Python 有垃圾回收机制，所以一般不用担心内存泄漏。"
        "但在 C++ 里必须手动管理内存，这是它最容易出错的地方。",
    ]

    print("=== 抽取式回答（不需要 API）===")
    a = ExtractiveAnswerer()
    for q in ["什么是内存泄漏", "为什么 C++ 容易出错"]:
        print(f"\n提问：{q}")
        print(a.answer(q, contexts))
    print()

    print("=== 生成式回答：先看 prompt 长什么样 ===")
    print("（不用构造客户端，因为 _build_prompt 是 staticmethod）")
    print("-" * 60)
    print(LlmAnswerer._build_prompt("什么是内存泄漏", contexts))
    print("-" * 60)
    print()
    print("想真的调用大模型，先配好 key（config_local.py），")
    print("或者启动本地模拟服务器：python tools/mock_llm_server.py")
