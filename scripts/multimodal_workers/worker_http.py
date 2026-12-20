# SPDX-License-Identifier: Apache-2.0
"""Common, bounded, memory-only request path for the two private workers."""
import asyncio
from ipaddress import ip_address, ip_network
import os
from threading import BoundedSemaphore

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

MIB = 1024 * 1024


class Rejected(Exception):
    """Only constant, public error descriptions go here."""

    def __init__(self, status, message):
        self.status, self.message = status, message


async def read_body(request, maximum):
    if request.headers.get("content-encoding", "identity") != "identity":
        raise Rejected(415, "Compressed envelopes are unsupported")
    length = request.headers.get("content-length")
    if length is not None:
        if not length.isascii() or not length.isdigit() or len(length) > 12:
            raise Rejected(400, "Invalid body length")
        if int(length) > maximum:
            raise Rejected(413, "Request too large")
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > maximum:
            raise Rejected(413, "Request too large")
        data.extend(chunk)
    if not data or (length is not None and int(length) != len(data)):
        raise Rejected(400, "Incomplete request")
    return bytes(data)


def worker(path, limit, readiness, process):
    """One in-flight media request per process, including parsing and decoding."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    gate = BoundedSemaphore(1)
    # The launcher disables proxy headers. Never trust an X-Forwarded-For value.
    network = os.getenv("OPENDEAF_WORKER_CLIENT_CIDR")
    allowed = ip_network(network) if network else None

    @app.middleware("http")
    async def private(request: Request, call_next):
        if allowed:
            try:
                peer = ip_address(request.client.host) if request.client else None
            except ValueError:
                peer = None
            if not peer or not (peer.is_loopback or peer in allowed):
                return JSONResponse({"error": "Forbidden"}, 403, headers={"Cache-Control": "no-store"})
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/health")
    def health():
        try:
            backend, ready = readiness()
            return JSONResponse({"status": "ok" if ready else "unavailable", "backend": backend,
                                 "ready": ready}, status_code=200 if ready else 503)
        except Exception:
            return JSONResponse({"status": "unavailable", "ready": False}, 503)

    @app.post(path)
    async def handle(request: Request):
        try:
            if not gate.acquire(blocking=False):
                raise Rejected(429, "Worker busy")
            try:
                data = await asyncio.wait_for(read_body(request, limit), timeout=30)
                result = await run_in_threadpool(process, request.headers.get("content-type", ""), data)
                return JSONResponse(result)
            finally:
                gate.release()
        except Rejected as exc:
            return JSONResponse({"error": {"message": exc.message}}, exc.status)
        except TimeoutError:
            return JSONResponse({"error": {"message": "Request timed out"}}, 408)
        except Exception:
            # Validation details, decoder messages, exception repr and model
            # output can all contain sensitive media. Do not log or echo them.
            return JSONResponse({"error": {"message": "Local processing failed"}}, 502)

    return app
