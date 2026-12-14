"""
mock_llm_server.py —— 本地模拟大模型 API，用来测试而不花钱

【为什么需要这个？】

调真实 API 有三个麻烦：
  1. 要花钱（或有免费额度限制）
  2. 要联网，网络不稳就会失败
  3. 结果不确定 —— 同一个问题每次回答都不一样，没法写自动化测试

所以工程上的标准做法是：**写一个假的服务器，让它返回固定格式的响应**。
这样就能验证：
  * 请求发出去对不对（URL、请求头、JSON 格式）
  * 返回解析对不对
  * 出错处理对不对

**这是"可测试性"问题的典型解法**，而且它本身就是个能写进简历的工程实践：
"我用本地 mock server 测试了外部 API 集成，不依赖真实服务和网络。"

【怎么用】

  终端 1：  python tools/mock_llm_server.py
  终端 2：  set MINIRAG_BASE_URL=http://127.0.0.1:8899/v1
            set MINIRAG_API_KEY=test-key
            python src/main.py --ask "什么是内存泄漏" --answerer llm

想换端口：  python tools/mock_llm_server.py 9000

【它模拟了什么】

  POST /v1/chat/completions   对话 —— 把问到的内容原样"念"回去，并带上 [模拟回答] 标记
  POST /v1/embeddings         向量 —— 用字符哈希造一个确定性的假向量

⚠️ 注意：假 embedding **没有语义**（"猫"和"小猫"不会靠近），
   所以它只能验证流程通不通，不能用来评估检索效果。
   要真实效果必须用真模型。这个区别一定要跟面试官讲清楚。
"""

import hashlib
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

DEFAULT_PORT = 8899
EMBED_DIM = 256  # 假向量的维度，取小一点让日志好看


def fake_embedding(text: str) -> list:
    """用字符哈希造一个确定性的假向量。

    【为什么要"确定性"？】
    同样的输入必须得到同样的输出，否则检索结果每次都变，没法测。

    【怎么做？】
    对文本的每个字符算哈希，用哈希值决定"往哪个维度加多少"。
    这是标准的 hashing trick（特征哈希），真实系统里也用它来
    把高维稀疏特征压到固定维度。
    """
    vec = [0.0] * EMBED_DIM
    for i, ch in enumerate(text):
        h = int(hashlib.md5(ch.encode("utf-8")).hexdigest(), 16)
        dim = h % EMBED_DIM
        sign = 1.0 if (h >> 8) % 2 == 0 else -1.0
        vec[dim] += sign
    # 归一化，让余弦相似度不被长度影响
    norm = sum(v * v for v in vec) ** 0.5
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


class MockHandler(BaseHTTPRequestHandler):
    server_version = "MockLLM/1.0"

    # ---- 让日志好看一点 ----
    def log_message(self, fmt, *args):
        sys.stderr.write(f"  [mock] {fmt % args}\n")

    # ---- 工具方法 ----
    def _read_json(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8"))

    def _send_json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status, message, code=None):
        """按 OpenAI 的错误格式返回，这样客户端的错误处理也能被测到。"""
        self._send_json(
            {"error": {"message": message, "type": "mock_error",
                       "code": code or status}},
            status=status,
        )

    # ---- 只接受 POST ----
    def do_POST(self):
        auth = self.headers.get("Authorization", "")
        path = self.path.rstrip("/")
        print(f"\n  [mock] {self.path}")
        print(f"  [mock] Authorization: {auth or '(无)'}")

        # 模拟鉴权失败，方便测试客户端的 401 错误提示
        if "bad-key" in auth:
            self._send_error_json(401, "Invalid API key (mock)", "invalid_api_key")
            return

        try:
            payload = self._read_json()
        except json.JSONDecodeError as e:
            self._send_error_json(400, f"请求体不是合法 JSON: {e}")
            return

        print(f"  [mock] 收到模型名: {payload.get('model')!r}")

        if path.endswith("/chat/completions"):
            self._handle_chat(payload)
        elif path.endswith("/embeddings"):
            self._handle_embeddings(payload)
        else:
            self._send_error_json(404, f"没有这个接口: {self.path}")

    def _handle_chat(self, payload):
        messages = payload.get("messages", [])
        user_text = ""
        for m in messages:
            if m.get("role") == "user":
                user_text = m.get("content", "")

        # 把 prompt 里的内容摘出来，做成一个"看起来像回答"的文本。
        # 这样在终端里一眼就能看出：
        #   * prompt 里确实带了检索到的材料（说明 RAG 串起来了）
        #   * 回答确实是这个"模型"生成的（说明解析没问题）
        material_lines = []
        in_material = False
        for line in user_text.splitlines():
            if "材料开始" in line:
                in_material = True
                continue
            if "材料结束" in line:
                in_material = False
                continue
            stripped = line.strip()
            if not in_material or not stripped:
                continue
            # 跳过 "[材料 N]" 这种小标题，只留正文，这样预览才有信息量
            if stripped.startswith("[材料") and stripped.endswith("]"):
                continue
            material_lines.append(stripped)

        question = ""
        for line in user_text.splitlines():
            if line.startswith("问题："):
                question = line[3:].strip()

        if material_lines:
            preview = material_lines[0][:80]
            answer = (
                f"[模拟回答] 关于「{question}」，根据检索到的第 1 段材料："
                f"{preview}...（这是本地模拟服务器生成的，不是真模型）"
            )
        else:
            answer = (
                f"[模拟回答] prompt 里没有找到「材料」段落，"
                f"说明 RAG 的检索结果没传进来。收到的问题：{question or user_text[:50]}"
            )

        print(f"  [mock] prompt 里带了 {len(material_lines)} 行材料，"
              f"问题={question!r}")

        self._send_json({
            "id": "mock-chatcmpl-0001",
            "object": "chat.completion",
            "created": 0,
            "model": payload.get("model", "mock"),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": answer},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": len(user_text), "completion_tokens": len(answer),
                      "total_tokens": len(user_text) + len(answer)},
        })

    def _handle_embeddings(self, payload):
        inputs = payload.get("input", [])
        if isinstance(inputs, str):
            inputs = [inputs]

        data = [
            {"object": "embedding", "index": i, "embedding": fake_embedding(text)}
            for i, text in enumerate(inputs)
        ]
        print(f"  [mock] 为 {len(inputs)} 条文本生成了 {EMBED_DIM} 维假向量")
        print("  [mock] 注意：假向量没有语义，只用于验证流程")

        self._send_json({
            "object": "list",
            "data": data,
            "model": payload.get("model", "mock"),
            "usage": {"prompt_tokens": sum(len(t) for t in inputs),
                      "total_tokens": sum(len(t) for t in inputs)},
        })


def main() -> int:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PORT
    server = HTTPServer(("127.0.0.1", port), MockHandler)

    print("=" * 66)
    print("  本地模拟大模型 API")
    print("=" * 66)
    print(f"  地址：http://127.0.0.1:{port}/v1")
    print()
    print("  另开一个终端，这样配置：")
    print(f"    set MINIRAG_BASE_URL=http://127.0.0.1:{port}/v1")
    print( "    set MINIRAG_API_KEY=test-key")
    print( "    set MINIRAG_PROVIDER=custom")
    print( "    set MINIRAG_CHAT_MODEL=mock-model")
    print( "    set MINIRAG_EMBED_MODEL=mock-embed")
    print()
    print("  然后运行：")
    print( "    python src/main.py --ask \"什么是内存泄漏\" --answerer llm")
    print()
    print("  按 Ctrl+C 停止")
    print("=" * 66)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  已停止。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
