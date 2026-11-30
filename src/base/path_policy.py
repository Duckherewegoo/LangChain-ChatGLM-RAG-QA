"""文件路径白名单策略。

/v1/ingest 的 body.path 完全由客户端控制。仅靠 Bearer token 只能证明
"调用方有权调用接口"，不能证明"它有权读取这台机器上的任意文件"——
令牌一旦泄露，攻击者就能用 /v1/ingest 把任意可读文件读进知识库，再通过
问答接口把内容套出来。因此路径校验必须由服务端强制，不能留给部署层自觉。

本模块只做一件事：判断某个路径是否落在允许的根目录之内。判定前先
realpath，符号链接在解析之后才参与比较，所以"白名单内放一个指向 /etc 的
软链"也不能逃出去。
"""

from __future__ import annotations

import os
import typing

from base.exceptions import ValidationError

__all__ = ["assert_path_allowed", "is_path_allowed", "resolve_allowed_roots"]


def resolve_allowed_roots(roots: typing.Iterable[str] | None) -> tuple[str, ...]:
    """把配置中的根目录规范化为绝对路径元组。

    不存在的根目录会被忽略而不是报错：配置项里留一个尚未创建的目录是常见
    情况，启动期就崩掉反而更难排查；真正拒绝访问发生在 assert_path_allowed。
    """
    if not roots:
        return ()
    resolved: list[str] = []
    for root in roots:
        if not isinstance(root, str) or not root.strip():
            continue
        candidate = os.path.realpath(os.path.expanduser(root.strip()))
        if os.path.isdir(candidate) and candidate not in resolved:
            resolved.append(candidate)
    return tuple(resolved)


def is_path_allowed(path: str | os.PathLike[str], roots: typing.Iterable[str] | None) -> bool:
    """路径是否落在白名单之内；白名单为空表示不限制。"""
    allowed = resolve_allowed_roots(roots)
    if not allowed:
        return True
    target = os.path.realpath(os.path.expanduser(str(path)))
    return any(target == root or target.startswith(root.rstrip(os.sep) + os.sep) for root in allowed)


def assert_path_allowed(path: str | os.PathLike[str], roots: typing.Iterable[str] | None) -> str:
    """校验路径，返回解析后的真实路径；不通过则抛 ValidationError。

    错误信息只说明"不在白名单内"，不回显白名单内容——避免把服务器目录
    结构泄露给未授权的调用方。
    """
    raw = str(path)
    if not raw.strip():
        raise ValidationError("path 不能为空。", details={"rule": "path_required"})

    allowed = resolve_allowed_roots(roots)
    if not allowed:
        return os.path.realpath(os.path.expanduser(raw))

    target = os.path.realpath(os.path.expanduser(raw))
    if any(target == root or target.startswith(root.rstrip(os.sep) + os.sep) for root in allowed):
        return target

    raise ValidationError(
        "path 不在允许的根目录之内。",
        details={"rule": "path_not_allowed", "path": raw},
    )
