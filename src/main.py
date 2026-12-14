"""
main.py —— 把切分、检索、回答串起来，并提供评测功能

用法：

    # 提问
    python src/main.py --ask "什么是内存泄漏"

    # 跑评测：对比不同切分大小的检索命中率
    python src/main.py --eval

    # 看每个模块的自测
    python src/chunking.py
    python src/retrieval.py
    python src/answering.py

【这个文件的重点在 --eval】

"我做了个 RAG 问答系统" 这句话没有任何说服力，因为人人都会调 API。
真正有说服力的是：**"我测出切分大小从 800 字降到 200 字时，
检索命中率 hit@1 从 42% 提到 71%"**。

所以 --eval 会自动生成测试集并算命中率。

【自动标注怎么做？】

人工标注几百条问答对太慢。这里用一个技巧：
**拿每一段文档的第一句话当问题，正确答案就是这一段自己。**
于是测试集可以自动生成，几百条几秒钟就有了。

这个技巧当然不完美（第一句话可能不具代表性），
但它足以**相对地**比较不同切分策略的优劣 —— 而比较正是我们的目的。

面试时如果被问"你怎么评测检索质量"，这就是一个好答案：
诚实说明方法的局限，同时说明它在做相对比较时是有效的。
"""

import argparse
import os
import sys
import time
from typing import Dict, List, Tuple

# 让"python src/main.py"也能 import 同目录的模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from answering import ExtractiveAnswerer, LlmAnswerer, split_sentences  # noqa: E402
from chunking import chunk_by_chars, chunk_by_paragraphs, clean_text, read_text  # noqa: E402
from llm_client import ConfigError  # noqa: E402
from retrieval import EmbeddingRetriever, TfidfRetriever  # noqa: E402


# ---------------------------------------------------------------------------
# 载入语料
# ---------------------------------------------------------------------------

def load_documents(data_dir: str) -> List[Tuple[str, str]]:
    """读取目录下所有 .txt，返回 [(文件名, 内容), ...]。

    【Python 知识点】os.listdir / os.path.join
        os.path.join 会按当前系统自动选对分隔符（Windows 是 \\，Linux 是 /），
        所以比自己拼 "dir/file" 更安全。
    """
    docs: List[Tuple[str, str]] = []
    if not os.path.isdir(data_dir):
        raise ValueError(f"目录不存在：{data_dir}")

    for name in sorted(os.listdir(data_dir)):
        if not name.endswith(".txt"):
            continue
        path = os.path.join(data_dir, name)
        docs.append((name, clean_text(read_text(path))))

    if not docs:
        raise ValueError(f"{data_dir} 里没有找到 .txt 文件")
    return docs


def build_chunks(docs: List[Tuple[str, str]], size: int, strategy: str,with_meta=False):
    """把所有文档切成段落。

    【Python 知识点】列表推导式 / 累加
        chunks = [] 然后 for ... append(...) 是最直白的写法。
        熟悉之后可以用推导式写得紧凑，但初学阶段别追求紧凑，追求能读懂。
    """
    chunks: List[str] = []
    metas: List[dict] =[] 
    for name, text in docs:
        if strategy == "chars":
            pieces = chunk_by_chars(text, size=size, overlap=size // 5)   # 先拿到
        elif strategy == "paragraph":
            pieces = chunk_by_paragraphs(text, max_chars=size)
        else:
            raise ValueError(f"未知的切分策略：{strategy}")

# 然后：把 pieces 加进 chunks，同时给每段记一条 meta
        for i, piece in enumerate(pieces):
            chunks.append(piece)
            metas.append({"source": name, "idx": i})
    if with_meta:     
        return chunks, metas
    return chunks  

def make_retriever(kind: str, chunks: List[str]):
    """按名字造一个检索器并建好索引。

    【这就是"面向接口编程"的具体好处】

    调用方只写 make_retriever("tfidf", chunks) 或 ("embedding", chunks)，
    完全不用关心内部是词频统计还是神经网络。加第三种检索器时，
    只要在这里多一个分支，其他代码一行都不用改。
    """
    if kind == "embedding":
        retriever = EmbeddingRetriever()
    elif kind == "tfidf":
        retriever = TfidfRetriever()
    else:
        raise ValueError(f"未知的检索器：{kind}")
    retriever.index(chunks)
    return retriever


# ---------------------------------------------------------------------------
# 提问
# ---------------------------------------------------------------------------

def do_ask(args) -> int:
    docs = load_documents(args.data)
    chunks ,chunk_metas= build_chunks(docs, args.size, args.strategy,with_meta=True)

    print(f"载入了 {len(docs)} 篇文档，切成 {len(chunks)} 段 "
          f"（策略={args.strategy}, 大小={args.size}）")
    print(f"检索器：{args.retriever}")
    print()

    retriever = make_retriever(args.retriever, chunks)

    start = time.time()
    results = retriever.search(args.ask, top_k=args.top_k)
    elapsed_ms = (time.time() - start) * 1000

    print(f"提问：{args.ask}")
    print(f"检索耗时：{elapsed_ms:.1f} ms")
    print()
    print("召回的段落：")
    for rank, (score, idx, text) in enumerate(results, 1):
        preview = text[:70].replace("\n", " ")
        meta=chunk_metas[idx]
        print(f"  {rank}. 相似度={score:.4f}  {meta['source']} 第{meta['idx']+1}段  {preview}...")
    print()

    contexts = [text for _score, _idx, text in results]

    # 选回答器。两种实现的接口完全一样，所以除了这一处 if，
    # 调用方代码没有任何区别 —— 这就是"面向接口编程"的价值。
    if args.answerer == "llm":
        print("调用大模型生成回答中（可能要几秒）...")
        print()
        answerer = LlmAnswerer()
        if args.show_prompt:
            print("=" * 66)
            print("实际发给模型的 prompt：")
            print("=" * 66)
            print(LlmAnswerer._build_prompt(args.ask, contexts))
            print("=" * 66)
            print()
        print(answerer.answer(args.ask, contexts))
    else:
        answerer = ExtractiveAnswerer()
        print(answerer.answer(args.ask, contexts))
    return 0


# ---------------------------------------------------------------------------
# 评测：这是整个项目的"数据来源"
# ---------------------------------------------------------------------------

def evaluate(chunks: List[str], top_k: int,
             retriever_kind: str = "tfidf",
             retriever=None) -> Dict[str, float]:
    """自动生成测试集并算命中率。

    【指标说明】
        hit@1 —— 检索排名第 1 的结果就是正确答案的比例
        hit@3 —— 正确答案出现在前 3 名里的比例
        MRR   —— 正确答案排名的倒数的平均值（排第 1 得 1 分，第 2 得 0.5 分...）

    为什么用 hit@k 而不是准确率？
    因为检索的目标是"把相关材料放进候选"，不是"只返回唯一正确答案"。
    只要正确的那段出现在前 3 名里，后面交给 LLM 就能答对。
    """
    if retriever is None:
        retriever = make_retriever(retriever_kind, chunks)

    hit1 = 0
    hit3 = 0
    reciprocal_rank_sum = 0.0
    total = 0
    skipped = 0

    for target_idx, chunk in enumerate(chunks):
        sentences = split_sentences(chunk)
        if not sentences:
            skipped += 1
            continue

        # 用这段的第一句话当问题
        query = sentences[0]
        # 问题太短的（比如"嗯。"）没有区分度，跳过
        if len(query) < 6:
            skipped += 1
            continue

        results = retriever.search(query, top_k=max(top_k, 10))
        total += 1

        rank = None
        for position, (_score, idx, _text) in enumerate(results, 1):
            if idx == target_idx:
                rank = position
                break

        if rank == 1:
            hit1 += 1
        if rank is not None and rank <= 3:
            hit3 += 1
        if rank is not None:
            reciprocal_rank_sum += 1.0 / rank

    if total == 0:
        return {"n": 0, "hit@1": 0.0, "hit@3": 0.0, "mrr": 0.0}

    return {
        "n": total,
        "skipped": skipped,
        "hit@1": hit1 / total,
        "hit@3": hit3 / total,
        "mrr": reciprocal_rank_sum / total,
    }


def do_eval(args) -> int:
    docs = load_documents(args.data)
    print(f"载入了 {len(docs)} 篇文档")
    print()
    print("=" * 74)
    print("  切分策略    大小   段数    hit@1    hit@3     MRR    建索引耗时")
    print("=" * 74)

    rows = []
    for strategy in ("chars", "paragraph"):
        for size in (100, 200, 400, 800):
            chunks = build_chunks(docs, size, strategy)

            start = time.time()
            metrics = evaluate(chunks, top_k=args.top_k,
                               retriever_kind=args.retriever)
            build_ms = (time.time() - start) * 1000

            print(f"  {strategy:<10} {size:>5}  {len(chunks):>5}   "
                  f"{metrics['hit@1']:>6.1%}   {metrics['hit@3']:>6.1%}   "
                  f"{metrics['mrr']:>5.3f}   {build_ms:>8.0f} ms")
            rows.append((strategy, size, len(chunks), metrics))

    print("=" * 74)
    print()

    # 找出最好的组合 —— 这就是可以写进简历的结论
    best = max(rows, key=lambda r: r[3]["hit@1"])
    worst = min(rows, key=lambda r: r[3]["hit@1"])
    print("结论：")
    print(f"  最佳组合：策略={best[0]}, 大小={best[1]}  →  "
          f"hit@1={best[3]['hit@1']:.1%}, hit@3={best[3]['hit@3']:.1%}")
    print(f"  最差组合：策略={worst[0]}, 大小={worst[1]}  →  "
          f"hit@1={worst[3]['hit@1']:.1%}")
    if worst[3]["hit@1"] > 0:
        improvement = best[3]["hit@1"] / worst[3]["hit@1"] - 1
        print(f"  最佳比最差提升：{improvement:.0%}")
    print()
    print("  注意：这台机器上的绝对数字没有普遍意义（语料太小），")
    print("        有意义的是**不同策略之间的相对差异**。")
    return 0


# ---------------------------------------------------------------------------
# 阶段 2 的核心实验：TF-IDF vs 神经 embedding
# ---------------------------------------------------------------------------

def do_compare(args) -> int:
    """对比两种检索器的效果。

    【为什么不跟 --eval 一样跑 8 种切分配置？】
    因为 embedding 要调 API，每多跑一种配置就多一倍调用量（和时间/费用）。
    所以这里固定一种切分配置，只对比"检索器"这一个变量。

    **这是做对照实验的基本原则：一次只改一个变量。**
    如果同时改切分大小又改检索器，你就不知道效果变化是谁带来的。
    """
    docs = load_documents(args.data)
    chunks = build_chunks(docs, args.size, args.strategy)

    print(f"载入了 {len(docs)} 篇文档，切成 {len(chunks)} 段 "
          f"（策略={args.strategy}, 大小={args.size}）")
    print(f"候选句子数（评测用）：约 {sum(len(split_sentences(c)) for c in chunks)}")
    print()

    results = {}
    errors = {}

    for kind in ("tfidf", "embedding"):
        print(f"--- 正在评测 {kind} ---")
        try:
            start = time.time()
            retriever = make_retriever(kind, chunks)
            build_sec = time.time() - start

            start = time.time()
            metrics = evaluate(chunks, args.top_k, retriever=retriever)
            eval_sec = time.time() - start

            results[kind] = (metrics, build_sec, eval_sec)
            print(f"    建索引 {build_sec:.1f}s，评测 {eval_sec:.1f}s，"
                  f"hit@1={metrics['hit@1']:.1%}")
        except Exception as e:            # noqa: BLE001
            # 故意宽泛捕获：embedding 可能因为没配 key、网络不通、
            # 服务商不支持而失败，但 TF-IDF 的结果仍然有价值，不该中断
            errors[kind] = str(e)
            print(f"    失败：{str(e).splitlines()[0]}")
        print()

    if not results:
        print("两种检索器都没能跑起来。", file=sys.stderr)
        return 3

    print("=" * 70)
    print("  检索器对比结果")
    print("=" * 70)
    print(f"  {'检索器':<12} {'hit@1':>8} {'hit@3':>8} {'MRR':>8} "
          f"{'建索引':>10}")
    print("-" * 70)
    for kind, (metrics, build_sec, _eval_sec) in results.items():
        print(f"  {kind:<12} {metrics['hit@1']:>7.1%} {metrics['hit@3']:>8.1%} "
              f"{metrics['mrr']:>8.3f} {build_sec:>8.1f}s")
    print("=" * 70)

    for kind, msg in errors.items():
        print(f"\n{kind} 没能运行，原因：\n{msg}")

    if len(results) == 2:
        a = results["tfidf"][0]["hit@1"]
        b = results["embedding"][0]["hit@1"]
        print()
        if abs(a - b) < 0.02:
            print(f"结论：两者 hit@1 差异只有 {abs(a-b):.1%}，**基本持平**。")
            print("      注意：持平本身就是一个有价值的结论 ——")
            print("      说明在这个语料上词面匹配已经够用，")
            print("      上 embedding 的额外成本（API 调用、延迟）未必划算。")
        elif b > a:
            print(f"结论：embedding 更好，hit@1 提升 {(b-a):.1%}。")
            print("      可以进一步分析：提升来自哪些问题？（提示：多半是那些")
            print("      '换了说法'的问题，也就是 TF-IDF 天生处理不了的）")
        else:
            print(f"结论：TF-IDF 反而更好（高 {(a-b):.1%}）。")
            print("      这通常说明语料太小、或 embedding 模型和语料领域不匹配。")
            print("      **诚实报告这个结果比硬凑一个提升更有说服力。**")
    return 0


# ---------------------------------------------------------------------------
# 版本对比：同一问题分别查新旧版文档，标出差异
# ---------------------------------------------------------------------------

def do_compare_versions(args) -> int:
    """把同一个问题分别拿到各版本里检索，再对齐文件比对差异。

    用法：
        run.cmd --compare-versions "列表的 sort 怎么用"

    和 do_compare 的区别：
        do_compare        —— 固定一份语料，换【检索器】比效果
        do_compare_versions —— 固定检索器，换【文档版本】比内容

    前者回答"哪种检索更好"，后者回答"这个知识点两版有什么不同"。
    """
    from versioning import VersionedRetriever   # 延迟导入：不用版本功能时不加载

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    vr = VersionedRetriever(size=args.size, strategy=args.strategy)

    specs = [s.strip() for s in args.version_dirs.split(",") if s.strip()]
    if not specs:
        raise ValueError("--version-dirs 不能为空")

    print(f"切分配置：策略={args.strategy}, 大小={args.size}")
    loaded = 0
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"版本配置格式应为 版本=目录，收到：{spec!r}")
        version, sub = spec.split("=", 1)
        version, sub = version.strip(), sub.strip()
        path = os.path.join(root, sub)
        try:
            info = vr.add_version(version, path)
        except (ValueError, FileNotFoundError) as e:
            print(f"  跳过 {version}（{sub}）：{e}")
            continue
        loaded += 1
        print(f"  载入 {info['version']}: {info['files']} 篇 → {info['chunks']} 段")

    if loaded < 2:
        print()
        print("至少需要两个版本才能对比。检查 --version-dirs 里的目录是否存在。")
        return 1

    print()
    print(f"提问：{args.compare_versions}")
    print("=" * 74)

    report = vr.compare(args.compare_versions, top_k=args.top_k)

    for version, items in report["versions"].items():
        print(f"\n【{version} 的最相关段落】")
        for i, it in enumerate(items, 1):
            preview = it["text"][:70].replace("\n", " ")
            print(f"  {i}. 相似度={it['score']:.4f}  {it['source']} 第{it['chunk_idx']}段")
            print(f"     {preview}...")

    print()
    print("=" * 74)
    diff = report["diff"]

    if not diff["changed"]:
        print("结论：两版检索到的内容【一致】，没有版本差异。")
        return 0

    if diff.get("aligned_on"):
        print(f"对齐文件：{diff['aligned_on']}")
    if diff.get("ratio") is not None:
        print(f"全文差异度：{diff['ratio']:.1%}（差异行 / 文件总行数）")
    if diff.get("note"):
        print(f"[注意] {diff['note']}")

    if diff["lines"]:
        print("-" * 74)
        for ln in diff["lines"]:
            print(ln[:110])
        print("-" * 74)
        print()
        print("提示：'-' 开头是旧版删掉的内容，'+' 开头是新版新增的内容。")

    return 0


# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="minirag —— 一个零依赖的 RAG 问答系统"
    )
    parser.add_argument("--data", default="data",
                        help="文档目录，默认 data/")
    parser.add_argument("--ask", default="",
                        help="要问的问题")
    parser.add_argument("--eval", action="store_true",
                        help="跑评测，对比不同切分策略的检索命中率")
    parser.add_argument("--size", type=int, default=200,
                        help="切分大小（字数），默认 200")
    parser.add_argument("--strategy", default="chars",
                        choices=["chars", "paragraph"],
                        help="切分策略，默认 chars")
    parser.add_argument("--retriever", default="tfidf",
                        choices=["tfidf", "embedding"],
                        help="检索器：tfidf 词频（默认，零依赖）；"
                             "embedding 神经向量（需要配置 API key）")
    parser.add_argument("--compare", action="store_true",
                        help="对比 tfidf 和 embedding 的检索效果（阶段 2 实验）")
    parser.add_argument("--compare-versions", default="",
                        help="版本对比：把这个问题分别拿到各版本文档里检索并标出差异")
    parser.add_argument("--version-dirs", default="3.11=data_311,3.15=data",
                        help="版本与目录的映射，默认 3.11=data_311,3.15=data")
    parser.add_argument("--top-k", type=int, default=3,
                        help="召回几段，默认 3")
    parser.add_argument("--answerer", default="extractive",
                        choices=["extractive", "llm"],
                        help="extractive 抽取式（默认，不需要 key）；"
                             "llm 大模型生成式（需要配置 API key）")
    parser.add_argument("--show-prompt", action="store_true",
                        help="用 llm 回答器时，把发给模型的 prompt 也打印出来")
    args = parser.parse_args()

    try:
        if args.compare_versions:
            return do_compare_versions(args)
        if args.compare:
            return do_compare(args)
        if args.eval:
            return do_eval(args)
        if args.ask:
            return do_ask(args)
        parser.print_help()
        print("\n提示：先试一下  run.cmd")
        return 0
    except (ValueError, FileNotFoundError) as e:
        sys.stdout.flush()   # 先把正常输出刷出去，否则错误会跑到它前面
        print(f"出错了：{e}", file=sys.stderr)
        return 1
    except ConfigError as e:
        # 配置问题（比如没填 API key）单独处理，给更清楚的指引
        sys.stdout.flush()
        print("配置有问题：", file=sys.stderr)
        print(str(e), file=sys.stderr)
        return 2
    except RuntimeError as e:
        # 网络/接口错误。llm_client 里已经把它们翻译成人话了
        sys.stdout.flush()
        print("调用失败：", file=sys.stderr)
        print(str(e), file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
