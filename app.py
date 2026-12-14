"""
app.py —— 用 FastAPI 把 minirag 包成 Web 服务

【怎么启动】

    方式 1（推荐）：
        pip install fastapi uvicorn
        uvicorn app:app --reload

    方式 2：
        python app.py

    然后打开浏览器：
        http://127.0.0.1:8000/docs      ← 交互式界面（有输入框和按钮）
        http://127.0.0.1:8000/health    ← 健康检查

【为什么单独一个文件，不改 src/】

    核心逻辑（切分 / 检索 / 回答）和"怎么对外提供服务"是两件事。
    app.py 只做三件事：
        ① 接收 HTTP 请求
        ② 调用 src/ 里的函数
        ③ 把结果转成 JSON 返回

    src/ 里一行都不用改 —— 这就是"核心逻辑与入口解耦"的实际价值。

【为什么用 FastAPI 而不是手写 HTTP】

    项目原则是"算法手写、框架用现成的"。
    分词、TF-IDF、余弦这些是项目的核心，必须自己写才能讲清原理；
    但 HTTP 服务器不是这个项目要解决的问题，重造只会浪费时间且更容易出错。

【一个性能优化：索引用缓存】

    每次请求都重新读文档、切分、建索引，要 500ms 以上。
    所以第一次请求时建好索引放进 _CACHE，后续请求直接复用。
    代价是文档改了要重启服务 —— 对个人项目来说这个取舍是合理的。
"""

import os
import sys
import time
from typing import Dict, List, Optional, Tuple

# 把 src/ 加进搜索路径，这样能 import 项目里的模块
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "src"))

from fastapi import FastAPI, HTTPException           # noqa: E402
from fastapi.responses import RedirectResponse       # noqa: E402
from pydantic import BaseModel, Field                # noqa: E402

from answering import ExtractiveAnswerer, LlmAnswerer  # noqa: E402
from llm_client import ConfigError                     # noqa: E402
from main import build_chunks, load_documents, make_retriever  # noqa: E402

# 文档目录（可用环境变量覆盖）
DATA_DIR = os.environ.get("MINIRAG_DATA", os.path.join(BASE_DIR, "data"))


# ---------------------------------------------------------------------------
# 请求 / 响应的数据结构
#
# 为什么要用 Pydantic 模型？
#   ① FastAPI 会据此自动校验（question 少了会返回 422，不用自己写 if 判断）
#   ② /docs 页面会据此自动生成表单和示例
# ---------------------------------------------------------------------------

class AskRequest(BaseModel):
    question: str = Field(..., description="要问的问题", min_length=1)
    top_k: int = Field(3, ge=1, le=10, description="召回几段材料")
    answerer: str = Field(
        "extractive",
        description="extractive（原文挑句）/ llm（大模型生成）/ both（两种都要，方便对比）",
    )
    strategy: str = Field("paragraph", description="paragraph 或 chars")
    size: int = Field(100, ge=20, le=2000, description="每段最多多少字")


class SourceItem(BaseModel):
    score: float = Field(..., description="相似度，0~1")
    source: str = Field(..., description="来自哪个文件")
    chunk_idx: int = Field(..., description="在该文件里的第几段（从 0 开始）")
    preview: str = Field(..., description="段落开头 80 字")


class AskResponse(BaseModel):
    question: str
    answer: str = Field(..., description="主答案（both 模式下优先取抽取式）")
    answer_extractive: Optional[str] = Field(
        None, description="抽取式答案：从原文挑出的一句话，绝不编造"
    )
    answer_llm: Optional[str] = Field(
        None, description="大模型答案：基于材料组织语言，可能更自然"
    )
    sources: List[SourceItem]
    elapsed_ms: float


# ---------------------------------------------------------------------------
# 索引缓存：只建一次，后续复用
# ---------------------------------------------------------------------------

_CACHE: Dict[Tuple[str, int], tuple] = {}


def get_index(strategy: str, size: int):
    """按 (策略, 大小) 缓存索引。第一次调用会读文档、切分、建索引。"""
    key = (strategy, size)
    if key not in _CACHE:
        docs = load_documents(DATA_DIR)
        chunks, metas = build_chunks(docs, size, strategy, with_meta=True)
        retriever = make_retriever("tfidf", chunks)
        _CACHE[key] = (chunks, metas, retriever)
    return _CACHE[key]


# ---------------------------------------------------------------------------
# 应用
# ---------------------------------------------------------------------------

app = FastAPI(
    title="minirag",
    description="一个零依赖实现核心算法的 RAG 知识库问答系统",
    version="1.0.0",
)


@app.get("/", include_in_schema=False)
def root():
    """访问根路径时自动跳到交互式文档。"""
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    """健康检查：确认服务活着、能看到文档。"""
    try:
        docs = load_documents(DATA_DIR)
        return {"status": "ok", "documents": len(docs), "data_dir": DATA_DIR}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """提问（POST）：检索相关段落 → 生成回答 → 返回答案和来源。

    推荐用这个，因为参数可以用 JSON 传，结构清晰。
    """
    return _do_ask(
        question=req.question,
        top_k=req.top_k,
        answerer_kind=req.answerer,
        strategy=req.strategy,
        size=req.size,
    )


@app.get("/ask", response_model=AskResponse)
def ask_get(
    question: str,
    top_k: int = 3,
    answerer: str = "both",
    strategy: str = "paragraph",
    size: int = 100,
):
    """提问（GET）：方便直接在浏览器地址栏里测。

    用法（把问题换成你的）：
        http://127.0.0.1:8000/ask?question=列表切片怎么用

    也可以指定参数：
        http://127.0.0.1:8000/ask?question=列表切片怎么用&answerer=both&top_k=5
    """
    return _do_ask(
        question=question,
        top_k=top_k,
        answerer_kind=answerer,
        strategy=strategy,
        size=size,
    )


def _do_ask(question: str, top_k: int, answerer_kind: str,
            strategy: str, size: int) -> AskResponse:
    """POST 和 GET 共用的实际逻辑。"""
    start = time.time()

    # ① 拿到（或建好）索引
    try:
        chunks, metas, retriever = get_index(strategy, size)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # ② 检索
    results = retriever.search(question, top_k=top_k)
    if not results:
        return AskResponse(
            question=question,
            answer="没有找到相关材料，无法回答这个问题。",
            answer_extractive="没有找到相关材料，无法回答这个问题。",
            sources=[],
            elapsed_ms=round((time.time() - start) * 1000, 1),
        )

    # ③ 组装来源（带上文件名和段号 —— 和 CLI 版的"引用溯源"一致）
    sources = []
    for score, idx, text in results:
        meta = metas[idx]
        sources.append(SourceItem(
            score=round(score, 4),
            source=meta["source"],
            chunk_idx=meta["idx"],
            preview=text[:80].replace("\n", " "),
        ))

    # ④ 生成回答
    #
    # 支持三种模式：
    #   extractive —— 只跑抽取式（快、免费、不编造）
    #   llm        —— 只跑大模型（自然，但慢、要 API）
    #   both       —— 两个都跑，方便对比。这是演示"两种方案差异"最直观的方式。
    #
    # both 模式下如果大模型失败（没配 key / 网络问题），
    # 不让整个请求失败，而是把错误写进 answer_llm —— 至少抽取式的结果还能看。
    contexts = [text for _score, _idx, text in results]
    answer_extractive = None
    answer_llm = None

    if answerer_kind in ("extractive", "both"):
        answer_extractive = ExtractiveAnswerer().answer(question, contexts)

    if answerer_kind in ("llm", "both"):
        try:
            answer_llm = LlmAnswerer().answer(question, contexts)
        except ConfigError as e:
            if answerer_kind == "llm":
                raise HTTPException(
                    status_code=503,
                    detail=f"大模型不可用（配置问题）：{e}\n可以先试试 answerer=extractive",
                )
            answer_llm = f"[大模型不可用] {e}"
        except RuntimeError as e:
            if answerer_kind == "llm":
                raise HTTPException(status_code=502, detail=f"调用失败：{e}")
            answer_llm = f"[调用失败] {e}"

    return AskResponse(
        question=question,
        answer=answer_extractive or answer_llm or "",
        answer_extractive=answer_extractive,
        answer_llm=answer_llm,
        sources=sources,
        elapsed_ms=round((time.time() - start) * 1000, 1),
    )


@app.get("/stats")
def stats():
    """看看当前缓存了哪些索引。"""
    return {
        "cached_indexes": [
            {"strategy": s, "size": n, "chunks": len(v[0])}
            for (s, n), v in _CACHE.items()
        ]
    }


# ---------------------------------------------------------------------------
# 直接运行入口
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        import uvicorn
    except ImportError:
        print("缺少依赖。先执行：")
        print("    pip install fastapi uvicorn")
        sys.exit(1)

    print("=" * 60)
    print("  minirag Web 服务")
    print("=" * 60)
    print(f"  文档目录：{DATA_DIR}")
    print("  打开浏览器访问：")
    print("      http://127.0.0.1:8000/docs     ← 交互式界面")
    print("      http://127.0.0.1:8000/health   ← 健康检查")
    print("=" * 60)
    print()
    uvicorn.run(app, host="127.0.0.1", port=8000)
