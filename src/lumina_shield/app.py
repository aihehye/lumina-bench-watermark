"""Loopback-only studio and image processing endpoints."""

import asyncio
from contextlib import asynccontextmanager
from importlib.resources import files
from io import BytesIO
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .bench import attack_json, attack_suite, sample_image
from .packaging import BORDER
from .protect import MAX_UPLOAD, Options, protect, read_image
from .provenance import verify
from .watermark import ENGINES, extract


def create_app(registry: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(studio):
        studio.state.processing = asyncio.Semaphore(1)
        yield

    studio = FastAPI(title="Lumina Shield", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    studio.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    @studio.middleware("http")
    async def require_local_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        if request.method == "POST" and origin:
            try:
                parsed = urlsplit(origin)
                valid = parsed.scheme == request.url.scheme and parsed.netloc == request.headers.get("host")
            except ValueError:
                valid = False
            if not valid:
                return JSONResponse({"detail": "Open Lumina Shield directly in your browser."}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    async def upload_data(upload: UploadFile) -> bytes:
        data = await upload.read(MAX_UPLOAD + 1)
        if len(data) > MAX_UPLOAD:
            raise HTTPException(413, "Choose an image under 32 MiB.")
        return data

    async def process(function, *args):
        try:
            async with studio.state.processing:
                return await run_in_threadpool(function, *args)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        except (OSError, RuntimeError) as error:
            raise HTTPException(500, str(error)) from error

    @studio.get("/", response_class=HTMLResponse)
    def index():
        return files("lumina_shield").joinpath("static", "index.html").read_text(encoding="utf-8")

    @studio.get("/api/sample")
    def sample():
        stream = BytesIO()
        sample_image().save(stream, format="PNG")
        return Response(stream.getvalue(), media_type="image/png")

    @studio.post("/api/protect")
    async def protect_file(
        image: Annotated[UploadFile, File()],
        creator: Annotated[str, Form()] = "LuminaBench",
        preset: Annotated[str, Form()] = "balanced",
        pattern: Annotated[str, Form()] = "wave",
        engine: Annotated[str, Form()] = "classical",
        stamp: Annotated[bool, Form()] = True,
        ink: Annotated[bool, Form()] = True,
        x_lock: Annotated[bool, Form()] = True,
        border_poison: Annotated[bool, Form()] = False,
        anti_ai: Annotated[str, Form()] = "fast",
    ):
        options = Options(creator, preset, engine, stamp, ink, x_lock, border_poison, anti_ai, pattern=pattern)
        result = await process(protect, await upload_data(image), options, registry)
        return Response(result.packaged.png, media_type="image/png", headers={
            "Content-Disposition": 'attachment; filename="lumina-protected.png"',
            "X-Asset-Id": result.asset_id, "X-PNG-Bytes": str(result.packaged.size_bytes),
            "X-Over-5MB": str(result.packaged.exceeds_5mb).lower(), "X-Border-Pixels": str(BORDER if border_poison else 0),
        })

    @studio.post("/api/verify")
    async def verify_file(image: Annotated[UploadFile, File()], engine: Annotated[str | None, Form()] = None):
        if engine is not None and engine not in ENGINES:
            raise HTTPException(400, "Choose a supported stamp engine.")

        def check(data):
            return verify(read_image(data), data, registry, engine).to_dict()

        return await process(check, await upload_data(image))

    @studio.post("/api/attack")
    async def attack_file(
        image: Annotated[UploadFile, File()],
        asset_id: Annotated[str | None, Form()] = None,
        engine: Annotated[str, Form()] = "classical",
    ):
        if engine not in ENGINES:
            raise HTTPException(400, "Choose a supported stamp engine.")

        def test(data):
            source = read_image(data)
            baseline = extract(source, engine) if asset_id is None else None
            identifier = asset_id or (baseline.asset_id if baseline else None)
            return {"asset_id": identifier, "results": attack_json(attack_suite(source, identifier, engine=engine, quick=True))}

        return await process(test, await upload_data(image))

    return studio


app = create_app()
