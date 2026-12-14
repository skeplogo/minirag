"""
console.py —— 让输出在任何终端/重定向下都不会崩

【要解决什么问题】

Python 输出时会用"当前环境的编码"把字符串转成字节。Windows 中文环境下
这个编码默认是 GBK（代码页 936）。

问题是 GBK 装不下所有字符：
    →  (U+2192)  能装
    ⚠️ (U+26A0)  装不下
    ✅ (U+2705)  装不下

一旦要打印 GBK 装不下的字符，Python 就抛 UnicodeEncodeError，程序直接崩。

【什么时候会遇到】

    python tools/synonym_probe.py > out.txt      # 重定向到文件
    python tools/synonym_probe.py | more         # 管道

重定向时 Python 拿不到"这是个终端"，就用默认编码（GBK），于是崩。
**在终端里直接跑反而不崩** —— 所以这个 bug 特别隐蔽：
你本机测着好好的，一重定向就挂。

【修法】

把 stdout/stderr 的 error handler 从默认的 "strict"（遇到编不了就抛异常）
改成 "replace"（编不了就输出一个 ? 然后继续）。

注意**不是**改成 UTF-8：那样在 GBK 终端里会变成乱码。
保留终端原本的编码，只是不再因为个别字符崩掉。

这个修法在 Python 3.7+ 可用（reconfigure 是那时加的）。
更老的版本会抛 AttributeError，被我们吞掉，行为退回原样。
"""

import sys


def setup() -> None:
    """在每个可运行脚本的开头调用一次。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            # 老版本 Python 或特殊的流对象 —— 忽略即可，不影响功能
            pass
