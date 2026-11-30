"""多格式文档加载器。

安全边界：本模块刻意不做目录白名单——它是通用文件读取组件，不该知道部署
策略。限制由调用方在入口处强制：API 层用 base.path_policy.assert_path_allowed
配合 ingest.allowed_roots 校验后，把解析好的真实路径传进来。直接调用本模块的
离线脚本同样应当自行限定范围。
"""

from __future__ import annotations

import json
import os
import typing

from base.exceptions import DocumentLoadError

_MAX_SCAN_DEPTH = 12

# PDF 换页标记：切分器靠它还原每个 chunk 来自第几页。改动前需同步
# chunker._PAGE_PATTERN，否则页码会静默丢失。
PAGE_MARKER = "\f"


class DocumentLoader:
    """支持多种格式的文档加载器。"""

    def __init__(self, allowed_extensions: typing.Iterable[str] | None = None) -> None:
        self._extensions = [ext.lower().lstrip(".") for ext in (allowed_extensions or [])]

    @property
    def allowed_extensions(self) -> list[str]:
        return list(self._extensions)

    def scan(
        self,
        root: str | os.PathLike[str],
        pattern: str = "**/*",
    ) -> list[str]:
        """在 root 下发现匹配扩展名的文件。

        深度限制通过清空 dirs 实现真正阻断，而非 continue 跳过。
        pattern 为预留参数，当前按扩展名过滤，不使用 pattern。
        """
        base = os.path.abspath(root)
        if not os.path.exists(base):
            raise DocumentLoadError(f"输入路径不存在: {base}")
        if os.path.isfile(base):
            return [base] if self._matches(base) else []

        results: list[str] = []
        for directory, dirs, files in os.walk(base, followlinks=False):
            depth = directory[len(base) :].count(os.sep)
            if depth >= _MAX_SCAN_DEPTH:
                dirs.clear()
                continue
            for filename in files:
                full = os.path.join(directory, filename)
                if self._matches(full):
                    results.append(full)
        results.sort()
        return results

    def load(self, path: str | os.PathLike[str]) -> tuple[str, dict[str, typing.Any]]:
        """加载文件文本与基础元数据。"""
        absolute = os.path.abspath(path)
        if not os.path.isfile(absolute):
            raise DocumentLoadError(f"文件不存在: {absolute}")

        extension = os.path.splitext(absolute)[1].lower().lstrip(".")
        if self._extensions and extension not in self._extensions:
            raise DocumentLoadError(f"不支持的文件扩展名: .{extension}", details={"path": absolute})

        loader = _LOADERS.get(extension, _load_text)
        text, extra = loader(absolute)
        if not text.strip():
            raise DocumentLoadError("文档规范化后为空。", details={"path": absolute})

        # 核心字段由系统生成，业务元数据不得覆盖
        metadata = {"bytes_size": os.path.getsize(absolute), "extension": extension}
        for key, value in extra.items():
            metadata.setdefault(key, value)
        return text, metadata

    def _matches(self, path: str) -> bool:
        if not self._extensions:
            return True
        return os.path.splitext(path)[1].lower().lstrip(".") in self._extensions


def _load_text(path: str) -> tuple[str, dict[str, typing.Any]]:
    for encoding in ("utf-8", "utf-8-sig", "gb18030", "gbk"):
        try:
            with open(path, encoding=encoding) as stream:
                return stream.read(), {}
        except UnicodeDecodeError:
            continue
        except OSError as exc:
            raise DocumentLoadError(f"文件读取失败: {exc}", details={"path": path}) from exc
    raise DocumentLoadError("无法用 utf-8/gb18030/gbk 解码文件。", details={"path": path})


def _load_json(path: str) -> tuple[str, dict[str, typing.Any]]:
    try:
        with open(path, encoding="utf-8") as stream:
            data = json.load(stream)
    except json.JSONDecodeError as exc:
        raise DocumentLoadError(f"JSON 解析失败: {exc}", details={"path": path}) from exc
    except OSError as exc:
        raise DocumentLoadError(f"文件读取失败: {exc}", details={"path": path}) from exc
    if isinstance(data, dict):
        text = data.get("content") or data.get("text")
        extra = {k: v for k, v in data.items() if k not in {"content", "text"}}
        if isinstance(text, str) and text.strip():
            return text, extra
        return json.dumps(data, ensure_ascii=False, indent=2), {}
    if isinstance(data, list):
        return "\n".join(json.dumps(item, ensure_ascii=False) if isinstance(item, dict) else str(item) for item in data), {}
    return json.dumps(data, ensure_ascii=False), {}


def _load_jsonl(path: str) -> tuple[str, dict[str, typing.Any]]:
    """逐行解析 JSONL。

    每行必须是一个独立的 JSON 值。与 _load_json 不同，这里**不做**"单对象
    取 content/text 字段"的兼容：JSONL 的每一行都是一条独立记录，把整行
    重新序列化成 JSON 才能保证字段不丢、且和摄入时的原文一一对应。

    解析失败行号会原样带进 DocumentLoadError.details，便于定位坏行。
    """
    items: list[str] = []
    try:
        with open(path, encoding="utf-8") as stream:
            for lineno, line in enumerate(stream, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise DocumentLoadError(
                        f"JSONL 第 {lineno} 行解析失败: {exc}",
                        details={"path": path, "line": lineno},
                    ) from exc
                items.append(
                    json.dumps(value, ensure_ascii=False)
                    if isinstance(value, (dict, list))
                    else str(value)
                )
    except OSError as exc:
        raise DocumentLoadError(f"文件读取失败: {exc}", details={"path": path}) from exc
    if not items:
        raise DocumentLoadError("JSONL 文件为空。", details={"path": path})
    return "\n".join(items), {"lines": len(items), "format": "jsonl"}


def _load_markdown(path: str) -> tuple[str, dict[str, typing.Any]]:
    text, _ = _load_text(path)
    return text, {"format": "markdown"}


def _load_pdf(path: str) -> tuple[str, dict[str, typing.Any]]:
    """解析 PDF，并把页码随文本一并交给切分器。

    页与页之间用换页标记连接（含 1-based 页码），切分器识别该标记后会把
    页码写进对应 chunk。没有这一步，PDF 每页都会混进同一个 chunk、引用里
    的"第N页"永远是空——用户无法回到原文核对。

    整页无文字（扫描件 / 纯图页）不阻断：保留空串占位以维持页码对齐，
    最终是否为空由 load() 的统一空文档检查决定。
    """
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentLoadError("PDF 解析需要 pypdf。请安装或转换为文本后重试。", details={"path": path}) from exc

    try:
        reader = PdfReader(path)
        page_texts = [(page.extract_text() or "") for page in reader.pages]
    except Exception as exc:
        # pypdf 对损坏 / 加密 PDF 会抛出多种自有异常，统一映射为领域异常，
        # 避免泄漏库内部类型给调用方。
        raise DocumentLoadError(f"PDF 解析失败: {exc}", details={"path": path}) from exc

    if not page_texts:
        raise DocumentLoadError("PDF 不含任何页面。", details={"path": path})

    labeled = [
        f"{PAGE_MARKER} {number} {PAGE_MARKER}\n{text}".strip()
        for number, text in enumerate(page_texts, start=1)
        if text.strip()
    ]
    if not labeled:
        # 有页但一页文字都没抽出来（典型是扫描件），让 load() 的空检查给出结论，
        # 但把原因说清楚，否则用户只会看到"文档规范化后为空"而不知道该去 OCR。
        raise DocumentLoadError(
            "PDF 未能提取到任何文本（可能是扫描件或纯图片 PDF，需先 OCR）。",
            details={"path": path, "pages": len(page_texts)},
        )
    return "\n\n".join(labeled), {"pages": len(page_texts), "format": "pdf", "paged": True}


def _load_docx(path: str) -> tuple[str, dict[str, typing.Any]]:
    try:
        from docx import Document
    except ImportError as exc:
        raise DocumentLoadError("DOCX 解析需要 python-docx。请安装或转换为文本后重试。", details={"path": path}) from exc

    document = Document(path)
    paragraphs = [p.text for p in document.paragraphs]
    return "\n\n".join(paragraphs), {"paragraphs": len(paragraphs)}


_LOADERS: dict[str, typing.Callable[[str], tuple[str, dict[str, typing.Any]]]] = {
    "txt": _load_text,
    "text": _load_text,
    "md": _load_markdown,
    "markdown": _load_markdown,
    "json": _load_json,
    "jsonl": _load_jsonl,
    "pdf": _load_pdf,
    "docx": _load_docx,
}


__all__ = ["DocumentLoader", "PAGE_MARKER"]
