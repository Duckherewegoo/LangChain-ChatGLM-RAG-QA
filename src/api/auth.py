import typing

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

_bearer = HTTPBearer(auto_error=False)

_BearerDep = typing.Annotated[
    HTTPAuthorizationCredentials | None, Depends(_bearer)
]


async def require_auth(
    request: Request,
    credentials: _BearerDep,
) -> None:
    """写操作鉴权：请求头必须携带 Authorization: Bearer <token>。

    token 从当前 app 的 container.settings 读取，而非全局 load_settings()：
    测试通过 create_app(Container(settings)) 注入自定义 settings 时，
    鉴权必须读到注入值，否则测试覆盖不生效。
    """
    expected = request.app.state.container.settings.api.auth_token
    if not expected:
        return  # 未配置 token 时不启用鉴权
    if credentials is None or credentials.credentials != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing token",
            headers={"WWW-Authenticate": "Bearer"},
        )
