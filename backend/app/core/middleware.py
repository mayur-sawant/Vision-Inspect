"""ASGI middleware enforcing a hard request-body limit.

Unlike a Content-Length check alone, this also counts the bytes of chunked
uploads as they stream in, so a client cannot exhaust memory by omitting the
header. Combined with in-memory multipart spooling (see main.py), uploads are
never written to disk and memory use per request stays bounded.
"""

from __future__ import annotations

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send


class _BodyTooLarge(Exception):
    pass


class BodySizeLimitMiddleware:
    def __init__(self, app: ASGIApp, max_bytes: int, limit_mb: float) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.limit_mb = limit_mb

    def _response(self) -> JSONResponse:
        return JSONResponse(status_code=413, content={
            "error": "payload_too_large",
            "message": f"Request exceeds the {self.limit_mb:g} MB upload limit.",
            "details": {},
        })

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        length = dict(scope.get("headers") or []).get(b"content-length")
        if length is not None and length.isdigit() and int(length) > self.max_bytes:
            await self._response()(scope, receive, send)
            return

        received = 0
        exceeded = False

        async def limited_receive() -> Message:
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    exceeded = True
                    raise _BodyTooLarge
            return message

        async def guarded_send(message: Message) -> None:
            if not exceeded:  # drop whatever the app tried to send after the limit tripped
                await send(message)

        try:
            await self.app(scope, limited_receive, guarded_send)
        except _BodyTooLarge:
            pass
        except Exception:
            if not exceeded:
                raise
        if exceeded:
            await self._response()(scope, receive, send)
