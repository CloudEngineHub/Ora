"""A custom router shares the native app and cannot replace its routes."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from fastapi import APIRouter, FastAPI
from sglang.srt.entrypoints.custom_router import install_custom_http_router


def test_custom_router_receives_native_process_objects(monkeypatch):
    app, manager, args = FastAPI(), object(), object()
    router = APIRouter(prefix="/model")
    router.add_api_route("/episode", lambda: {"ready": True}, methods=["POST"])
    received = []

    def factory(**kwargs):
        received.append(kwargs)
        return router

    with monkeypatch.context() as registration:
        registration.setattr(
            "sglang.srt.entrypoints.custom_router.importlib.import_module",
            lambda name: SimpleNamespace(create=factory),
        )
        install_custom_http_router(app, "model_router.create", tokenizer_manager=manager, server_args=args)
    assert received == [{"tokenizer_manager": manager, "server_args": args}]

    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://native") as client:
            response = await client.post("/model/episode")
            assert response.status_code == 200
            assert response.json() == {"ready": True}

    asyncio.run(request())


@pytest.mark.parametrize("router", [object(), APIRouter()])
def test_custom_router_requires_explicit_prefix(monkeypatch, router):
    monkeypatch.setattr(
        "sglang.srt.entrypoints.custom_router.importlib.import_module",
        lambda name: SimpleNamespace(create=lambda **kwargs: router),
    )
    with pytest.raises(ValueError, match="prefixed APIRouter"):
        install_custom_http_router(FastAPI(), "model_router.create", tokenizer_manager=object(), server_args=object())


def test_custom_router_cannot_shadow_native_method(monkeypatch):
    app = FastAPI()
    app.add_api_route("/model/generate", lambda: None, methods=["POST"])
    router = APIRouter(prefix="/model")
    router.add_api_route("/generate", lambda: None, methods=["POST"])
    monkeypatch.setattr(
        "sglang.srt.entrypoints.custom_router.importlib.import_module",
        lambda name: SimpleNamespace(create=lambda **kwargs: router),
    )
    with pytest.raises(ValueError, match="shadows POST /model/generate"):
        install_custom_http_router(app, "model_router.create", tokenizer_manager=object(), server_args=object())
