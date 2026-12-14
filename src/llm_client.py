"""
llm_client.py —— 调用大模型 API 的客户端

【为什么用 urllib 而不是 requests？】

`requests` 是 Python 里最好用的 HTTP 库，但它要 pip install。
而 Python 标准库自带的 `urllib.request` 完全能发一个 JSON POST 请求 ——
就几十行的事。所以这个项目**依然零依赖**，你连装包都不用。

真实项目里当然用 requests（或 httpx），但这里想说明一个道理：
**很多"必须装库"的事情，标准库其实能做。** 装库之前先想一下值不值。

【为什么所有服务商都长得差不多？】

因为 OpenAI 的接口格式事实上成了行业标准，国内的智谱、DeepSeek、
通义千问都提供了"兼容 OpenAI"的接口。所以只要按一种格式写，
换个 base_url 就能切换服务商。这也是"接口标准化"的好处。

【这个文件的核心职责】

  1. 管理配置（从 config_local.py 读 key，环境变量可以覆盖）
  2. 把"聊天"和"算 embedding"两个操作封装成两个方法
  3. 把网络错误翻译成人能看懂的中文提示

第 3 点特别重要：如果 key 填错了，urllib 会抛一个
`HTTPError: HTTP Error 401: Unauthorized`，新手看到这个完全不知道
该干什么。所以下面把常见的错误码都翻译了一遍。
"""

import json
import os
import sys
import urllib.error
import urllib.request
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# 各服务商的默认配置
# ---------------------------------------------------------------------------
#
# embedding 为 None 表示该服务商不提供 embedding 接口。
# 比如 DeepSeek 只有对话模型，没有 embedding，那检索部分就还得用 TF-IDF。
PROVIDERS: Dict[str, Dict[str, Optional[str]]] = {
    "zhipu": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "chat_model": "glm-4-flash",       # 目前免费
        "embed_model": "embedding-3",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "chat_model": "deepseek-chat",
        "embed_model": None,               # DeepSeek 没有 embedding 接口
    },
    "dashscope": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "chat_model": "qwen-turbo",
        "embed_model": "text-embedding-v3",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "chat_model": "gpt-4o-mini",
        "embed_model": "text-embedding-3-small",
    },
    "ollama": {
        # 本地模型：不需要 key、不需要联网、完全免费
        "base_url": "http://localhost:11434/v1",
        "chat_model": "qwen2.5:7b",
        "embed_model": "nomic-embed-text",
    },
    "custom": {
        "base_url": "",
        "chat_model": "",
        "embed_model": "",
    },
}


class ConfigError(Exception):
    """配置有问题（比如没填 key），和网络错误区分开，便于给出不同提示。"""


def _project_root() -> str:
    """返回项目根目录（也就是 config_local.py 所在的那一层）。

    __file__ 是 .../minirag/src/llm_client.py
    取两次 dirname 就得到 .../minirag
    """
    here = os.path.dirname(os.path.abspath(__file__))   # .../minirag/src
    return os.path.dirname(here)                        # .../minirag


def load_config():
    """读取配置。优先级：环境变量 > config_local.py > 默认值。

    为什么环境变量优先级最高？
    这样在 CI/CD、Docker、或者临时测试时可以不改文件就覆盖配置。
    这是十二要素应用（12-factor app）的标准做法。

    【这里有一个真实踩过的坑，值得记住】

    最初我写的是直接 `import config_local`，本机测着完全正常。
    但换到 `python src/main.py` 这种方式运行就失效了 —— key 明明填了，
    程序却说"还没配置 API key"。

    根因：**Python 会把 sys.path[0] 设成"脚本所在目录"，而不是当前工作目录。**
        python src/main.py       ->  sys.path[0] = .../minirag/src
        python -c "..."          ->  sys.path[0] = ''（当前目录）
    而 config_local.py 在项目根目录 .../minirag/，不在 src/ 里。
    所以 `import config_local` 找不到它，抛 ImportError，
    被下面的 except 吞掉，key 就悄悄变成空字符串了。

    **这个 bug 最阴险的地方是它不报错**：程序继续跑，只是说"没配 key"，
    让你以为是 key 本身有问题，白白去重新申请。

    修法：在 import 之前，显式把项目根目录加进 sys.path。
    """
    provider = os.environ.get("MINIRAG_PROVIDER", "")
    api_key = os.environ.get("MINIRAG_API_KEY", "")
    base_url = os.environ.get("MINIRAG_BASE_URL", "")
    chat_model = os.environ.get("MINIRAG_CHAT_MODEL", "")
    embed_model = os.environ.get("MINIRAG_EMBED_MODEL", "")
    timeout = 0

    # 关键：把项目根目录加进搜索路径，否则 import config_local 会失败
    root = _project_root()
    if root not in sys.path:
        sys.path.insert(0, root)

    # 从 config_local.py 读（如果存在）
    try:
        import config_local  # type: ignore
        provider = provider or getattr(config_local, "PROVIDER", "")
        api_key = api_key or getattr(config_local, "API_KEY", "")
        base_url = base_url or getattr(config_local, "BASE_URL", "")
        chat_model = chat_model or getattr(config_local, "CHAT_MODEL", "")
        embed_model = embed_model or getattr(config_local, "EMBED_MODEL", "")
        timeout = getattr(config_local, "TIMEOUT", 60)
    except ImportError:
        # 没有 config_local.py 也能跑 —— 只是不能用需要 key 的功能
        pass
    except Exception as e:                # noqa: BLE001
        # 文件存在但有语法错误时，给出明确提示，而不是悄悄忽略
        raise ConfigError(
            f"config_local.py 存在但读不了：{e}\n"
            "  常见原因：引号没配对、漏了逗号、用了中文标点。\n"
            f"  文件位置：{os.path.join(root, 'config_local.py')}"
        ) from e

    provider = provider or "zhipu"
    if provider not in PROVIDERS:
        raise ConfigError(
            f"未知的服务商 {provider!r}。可选：{', '.join(PROVIDERS)}"
        )

    preset = PROVIDERS[provider]
    return {
        "provider": provider,
        "api_key": api_key,
        "base_url": base_url or preset["base_url"],
        "chat_model": chat_model or preset["chat_model"],
        "embed_model": embed_model or preset["embed_model"],
        "timeout": timeout or 60,
    }


class LlmClient:
    """调用大模型 API。只要服务商兼容 OpenAI 格式，这个类就不用改。"""

    def __init__(self, config=None) -> None:
        cfg = config or load_config()
        self.provider = cfg["provider"]
        self.api_key = cfg["api_key"]
        self.base_url = cfg["base_url"].rstrip("/")
        self.chat_model = cfg["chat_model"]
        self.embed_model = cfg["embed_model"]
        self.timeout = cfg["timeout"]

        # ollama 是本地服务，不需要 key
        if not self.api_key and self.provider != "ollama":
            raise ConfigError(
                "还没配置 API key。\n"
                "  做法：\n"
                "    1. copy config.example.py config_local.py\n"
                "    2. 用编辑器打开 config_local.py，把 API_KEY 填上\n"
                "  如果你不想申请 key，也可以用本地的 ollama（免费）：\n"
                "    把 config_local.py 里的 PROVIDER 改成 \"ollama\""
            )

        if not self.base_url:
            raise ConfigError(
                f"服务商 {self.provider!r} 需要填 BASE_URL（见 config_local.py）"
            )

    # -----------------------------------------------------------------------
    # 对话
    # -----------------------------------------------------------------------

    def chat(self, prompt: str, system: str = "",
             temperature: float = 0.2, max_tokens: int = 800) -> str:
        """发一句话给模型，返回它生成的文本。

        【参数怎么选？】

        temperature（温度）控制随机性：
            0.0  → 每次答案几乎一样，最稳定
            0.2  → 用于问答（本项目）—— 要的是准确，不是创意
            0.8+ → 用于写故事、头脑风暴

        问答应答准确的事实，所以温度要低。**temperature 设成 1.0 会让
        RAG 系统变得不可靠**，这是很多人忽略的一点。

        max_tokens 限制回答长度，防止模型啰嗦一大段（也防止你多花钱）。
        """
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.chat_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        data = self._post("/chat/completions", payload)

        # OpenAI 格式的返回：choices[0].message.content
        try:
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as e:
            raise RuntimeError(
                f"返回格式看不懂，可能是服务商改版了。\n"
                f"原始返回：{json.dumps(data, ensure_ascii=False)[:400]}"
            ) from e

    # -----------------------------------------------------------------------
    # 文本向量化（embedding）
    # -----------------------------------------------------------------------

    def embed(self, texts: List[str]) -> List[List[float]]:
        """把一批文本转成向量。用于阶段 2 的神经检索。

        【为什么一次传一批而不是一条条传？】
        网络往返（round trip）才是瓶颈。一次传 20 条只花一次网络时间，
        比传 20 次快得多。这叫"批处理"，是调用外部 API 的标准优化。
        但也不能一次传太多 —— 大多数服务商有单次条数上限。
        """
        if not self.embed_model:
            raise ConfigError(
                f"服务商 {self.provider!r} 没有提供 embedding 接口。\n"
                "  检索部分请继续用 TF-IDF，或者换一个服务商\n"
                "  （推荐 zhipu / dashscope / ollama，它们都有 embedding）。"
            )

        payload = {"model": self.embed_model, "input": texts}
        data = self._post("/embeddings", payload)

        try:
            # 注意：服务商不保证按顺序返回，所以要用 index 字段排回去
            items = sorted(data["data"], key=lambda item: item["index"])
            return [item["embedding"] for item in items]
        except (KeyError, TypeError) as e:
            raise RuntimeError(
                f"embedding 返回格式看不懂。\n"
                f"原始返回：{json.dumps(data, ensure_ascii=False)[:400]}"
            ) from e

    # -----------------------------------------------------------------------
    # 底层：发一个 JSON POST 请求
    # -----------------------------------------------------------------------

    def _post(self, path: str, payload: dict) -> dict:
        """发请求并把各种网络错误翻译成人话。"""
        url = self.base_url + path
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        # ollama 本地服务不需要 Authorization 头
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        request = urllib.request.Request(url, data=body, headers=headers,
                                         method="POST")

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))

        # ---- 下面都是把错误翻译成人能看懂的提示 ----
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass

            hints = {
                401: "API key 不对或已失效。检查 config_local.py 里的 API_KEY。",
                402: "账户余额不足。去服务商后台充值。",
                403: "没有权限访问这个模型。可能该模型需要实名认证或付费。",
                404: f"接口地址不对（{url}）。检查 BASE_URL 和模型名。",
                429: "请求太频繁，被限流了。等几秒再试，或降低调用频率。",
                500: "服务商内部错误。通常等一会儿再试就好。",
                503: "服务商暂时不可用（可能在维护）。稍后再试。",
            }
            hint = hints.get(e.code, "未知的 HTTP 错误。")
            raise RuntimeError(
                f"调用 {self.provider} 失败：HTTP {e.code}\n"
                f"  {hint}\n"
                f"  请求地址：{url}\n"
                f"  服务商返回：{detail}"
            ) from e

        except urllib.error.URLError as e:
            raise RuntimeError(
                f"连不上 {self.provider}（{url}）。\n"
                f"  可能原因：\n"
                f"    1. 网络不通 / 需要代理\n"
                f"    2. 如果你用的是 ollama，确认它正在运行（命令行执行 ollama serve）\n"
                f"  底层错误：{e.reason}"
            ) from e

        except TimeoutError as e:
            raise RuntimeError(
                f"请求超时（超过 {self.timeout} 秒）。\n"
                f"  模型可能在生成很长的内容。可以调大 config_local.py 里的 TIMEOUT，\n"
                f"  或者调小 max_tokens。"
            ) from e


# ---------------------------------------------------------------------------
# 自测：python src/llm_client.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== 当前配置 ===")
    try:
        cfg = load_config()
        print(f"  服务商   : {cfg['provider']}")
        print(f"  接口地址 : {cfg['base_url']}")
        print(f"  对话模型 : {cfg['chat_model']}")
        print(f"  向量模型 : {cfg['embed_model'] or '（该服务商没有）'}")
        key = cfg["api_key"]
        # 只显示头尾，避免把完整密钥打印到屏幕上（截图发出去就泄漏了）
        if not key:
            masked = "（未填）"
        elif len(key) <= 8:
            masked = key[0] + "*" * (len(key) - 1)
        else:
            masked = f"{key[:4]}...{key[-4:]}"
        print(f"  API key  : {masked}")
        print()

        if not key and cfg["provider"] != "ollama":
            print("还没填 API key，下面无法真正调用。")
            print("想看真实的请求过程，可以启动本地模拟服务器：")
            print("    python tools/mock_llm_server.py")
            print("然后另开一个终端：")
            print("    set MINIRAG_BASE_URL=http://127.0.0.1:8899/v1")
            print("    set MINIRAG_API_KEY=test-key")
            print("    python src/llm_client.py")
        else:
            print("=== 试一次真实调用 ===")
            client = LlmClient(cfg)
            answer = client.chat("用一句话解释什么是内存泄漏。")
            print(f"  模型回答：{answer}")
    except ConfigError as e:
        print(f"配置有问题：\n{e}")
