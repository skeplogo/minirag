"""
versioning.py —— 版本感知的知识库：同一问题分别查新旧版文档，标出差异

【为什么需要这个模块】

普通的 RAG 只回答"文档里说了什么"。但在真实的设备/软件手册场景里，
用户更关心的是"**新旧版本之间改了什么**"：

    - 这个参数在新版里还支持吗？
    - 这条操作在新版里过时了吗？
    - 同一个问题，两版的答案冲突吗？

这些问题的答案不是"召回一段相似文本"能给出的，需要**按版本组织语料**，
再对同一问题做**跨版本比对**。

【核心设计】

1. 每个版本单独建一个 TfidfRetriever（互不干扰）
2. 每个片段记录来源：(版本, 文件名, 段内序号) —— 这就是"知识溯源"
3. compare() 对同一问题分别检索各版本，再用 difflib 找出文本差异

【和现有模块的关系】

    chunking.py   提供切分
    retrieval.py  提供 TF-IDF 检索
    versioning.py 只是把"版本"这个维度加上去

不动 retrieval.py 一行，符合"面向接口"的设计。

用法：

    python src/versioning.py "列表的 sort 怎么用"

    # 或在代码里
    vr = VersionedRetriever()
    vr.add_version("3.11", "data_311")
    vr.add_version("3.15", "data")
    vr.compare("列表的 sort 怎么用")
"""

import difflib
import os
import sys

# 让"python src/versioning.py"也能 import 同目录的模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chunking import chunk_by_chars, chunk_by_paragraphs, clean_text, read_text  # noqa: E402
from console import setup as setup_console  # noqa: E402
from retrieval import TfidfRetriever, tokenize  # noqa: E402


class VersionedRetriever:
    """带版本标签的检索器。

    每个版本内部是一个独立的 TfidfRetriever，所以：
      * 版本之间不会互相污染 IDF 统计
      * 可以单独检索某个版本
      * 可以做跨版本对比
    """

    def __init__(self, size: int = 100, strategy: str = "paragraph") -> None:
        """
        size     —— 每段最多多少字
        strategy —— "paragraph"（按自然段）或 "chars"（按字数硬切）

        默认用 paragraph + 100，因为之前的评测显示这个组合 hit@1 最高。
        """
        self.size = size
        self.strategy = strategy
        self.retrievers = {}   # version -> TfidfRetriever
        self.metas = {}        # version -> List[dict]，与 chunks 同下标
        self.docs = {}         # version -> {文件名: 全文}，做全文 diff 用

    # ---------------------------------------------------------------- 加载
    def add_version(self, version: str, data_dir: str) -> dict:
        """把某个版本的文档目录加载进来并建索引。

        返回统计信息：{"version":..., "files":..., "chunks":...}
        """
        if not os.path.isdir(data_dir):
            raise ValueError(f"目录不存在：{data_dir}")

        chunks = []
        metas = []
        files = 0
        raw_docs = {}

        for name in sorted(os.listdir(data_dir)):
            if not name.endswith(".txt"):
                continue
            files += 1
            text = clean_text(read_text(os.path.join(data_dir, name)))
            raw_docs[name] = text

            if self.strategy == "paragraph":
                pieces = chunk_by_paragraphs(text, max_chars=self.size)
            elif self.strategy == "chars":
                pieces = chunk_by_chars(text, size=self.size,
                                        overlap=max(1, self.size // 5))
            else:
                raise ValueError(f"未知的切分策略：{self.strategy}")

            for i, piece in enumerate(pieces):
                if not piece.strip():
                    continue
                chunks.append(piece)
                # 这三个字段就是"知识溯源"：能答出"来自哪个版本、哪个文件、第几段"
                metas.append({
                    "version": version,
                    "source": name,
                    "chunk_idx": i,
                })

        if not chunks:
            raise ValueError(f"{data_dir} 里没有切出任何段落")

        retriever = TfidfRetriever()
        retriever.index(chunks)
        self.retrievers[version] = retriever
        self.metas[version] = metas
        self.docs[version] = raw_docs

        return {"version": version, "files": files, "chunks": len(chunks)}

    # ---------------------------------------------------------------- 检索
    def search(self, query: str, version: str, top_k: int = 3) -> list:
        """只在指定版本里检索。

        返回：[{"score":..., "version":..., "source":..., "chunk_idx":..., "text":...}]
        """
        if version not in self.retrievers:
            raise ValueError(f"没有加载版本 {version!r}，可选：{list(self.retrievers)}")

        raw = self.retrievers[version].search(query, top_k=top_k)
        out = []
        for score, idx, text in raw:
            meta = self.metas[version][idx]
            out.append({
                "score": score,
                "version": meta["version"],
                "source": meta["source"],
                "chunk_idx": meta["chunk_idx"],
                "text": text,
            })
        return out

    # ---------------------------------------------------------------- 对比
    def compare(self, query: str, top_k: int = 5) -> dict:
        """同一问题在每个版本各检索一次，再对【命中的同一个文件】做全文差异比对。

        为什么要"按文件全文比"，而不是"拿两版检索到的段落比"？
            段落与段落的直接 diff 会被切分错位污染 —— 同一句话在两版里可能
            落在第 9 段和第 10 段，比出来全是"删了一行又加了一行"的噪音，
            看不出真正的语义差异。
            正确做法：先用检索确定"这个知识点在哪个文件里"，再拿该文件在新旧
            两版的全文做 diff，最后用查询关键词过滤出相关的那几行差异。
        """
        versions = list(self.retrievers)
        result = {
            "query": query,
            "versions": {},
            "diff": {"changed": False, "lines": []},
        }

        for v in versions:
            result["versions"][v] = self.search(query, v, top_k=top_k)

        if len(versions) < 2:
            return result

        a, b = versions[0], versions[1]

        # 每个版本里，按文件取"该文件下最相关的那一段"（列表已按分数降序）
        best_a, best_b = {}, {}
        for item in result["versions"][a]:
            best_a.setdefault(item["source"], item)
        for item in result["versions"][b]:
            best_b.setdefault(item["source"], item)

        common = [f for f in best_a if f in best_b]
        if not common:
            result["diff"] = {
                "changed": True,
                "ratio": 1.0,
                "note": "两版命中了不同文件，无法直接对齐比较",
                "lines": [],
            }
            return result

        source = common[0]
        result["diff"]["aligned_on"] = source

        # 关键：不是拿"两版检索到的不同段落"比（那样比出来的全是切分错位的噪音），
        # 而是拿【同一个文件的全文】比，再用查询关键词过滤出相关差异。
        full_a = self.docs[a].get(source, "")
        full_b = self.docs[b].get(source, "")
        if full_a == full_b:
            return result

        all_lines = list(difflib.unified_diff(
            full_a.splitlines(), full_b.splitlines(),
            fromfile=a, tofile=b, lineterm="", n=1,
        ))

        # 用查询词做过滤：只保留提到这些词的差异行
        keywords = [w for w in tokenize(query) if len(w) >= 2]
        if keywords:
            body = [ln for ln in all_lines if not ln.startswith(("---", "+++"))]
            picked_idx = set()
            for i, ln in enumerate(body):
                if not ln.strip():
                    continue
                if any(k in ln for k in keywords):
                    # 带上前后各一行做上下文（用下标去重，避免同一行被多次加入）
                    for j in (i - 1, i, i + 1):
                        if 0 <= j < len(body) and body[j].strip():
                            picked_idx.add(j)
            lines = [body[i] for i in sorted(picked_idx)]
        else:
            lines = [ln for ln in all_lines if not ln.startswith(("---", "+++"))]

        total_lines = max(len(full_a.splitlines()), len(full_b.splitlines()), 1)
        changed = sum(1 for ln in all_lines
                      if ln.startswith(("-", "+")) and not ln.startswith(("---", "+++")))
        result["diff"]["changed"] = True
        result["diff"]["ratio"] = round(changed / total_lines, 4)
        result["diff"]["lines"] = lines[:40]
        return result


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------

def main(argv):
    setup_console()

    if len(argv) < 2:
        print('用法：python src\\versioning.py "你的问题"')
        print('例：  python src\\versioning.py "列表的 sort 怎么用"')
        return 1

    query = argv[1]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    vr = VersionedRetriever(size=100, strategy="paragraph")
    for version, sub in (("3.11", "data_311"), ("3.15", "data")):
        info = vr.add_version(version, os.path.join(root, sub))
        print(f"载入 {version}: {info['files']} 篇 → {info['chunks']} 段")

    print()
    print(f"提问：{query}")
    print("=" * 70)

    report = vr.compare(query, top_k=2)

    for version, items in report["versions"].items():
        print(f"\n【{version} 的最相关段落】")
        for i, it in enumerate(items, 1):
            preview = it["text"][:80].replace("\n", " ")
            print(f"  {i}. 相似度={it['score']:.4f}  "
                  f"{it['source']} 第{it['chunk_idx']}段")
            print(f"     {preview}...")

    print()
    print("=" * 70)
    diff = report["diff"]
    if not diff["changed"]:
        print("结论：两版检索到的内容【一致】。")
    else:
        if diff.get("aligned_on"):
            print(f"对齐文件：{diff['aligned_on']}")
        if diff.get("ratio") is not None:
            print(f"全文差异度：{diff['ratio']:.1%}"
                  f"（差异行数 / 文件总行数）")
        if diff.get("note"):
            print(f"[注意] {diff['note']}")
        if diff["lines"]:
            print("-" * 70)
            for ln in diff["lines"]:
                if ln.startswith(("---", "+++")):
                    continue
                print(ln[:110])
            print("-" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
