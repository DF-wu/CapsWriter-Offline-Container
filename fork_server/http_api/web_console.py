"""Serve the built operator console on the HTTP API's origin."""
from pathlib import Path
import sys

from fastapi.responses import FileResponse, Response
from starlette.staticfiles import StaticFiles


PAGE_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "microphone=(self), camera=(), geolocation=()",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; "
        "img-src 'self' data: blob:; media-src 'self' blob:; connect-src 'self' http: https:; "
        "object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
    ),
}
PROGRAM_ROOT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[2]
WEB_DIST = PROGRAM_ROOT / "client" / "web" / "dist"


def mount_web_console(app, directory: Path | None = None) -> None:
    web = directory if directory is not None else WEB_DIST
    if not (web / "index.html").is_file() or not (web / "assets").is_dir():
        return

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(web / "index.html", headers=PAGE_HEADERS)

    @app.get("/config.js", include_in_schema=False)
    async def client_config():
        return Response(
            'window.__CAPSWRITER_WEB_CONFIG__ = {baseUrl: window.location.origin};\n',
            media_type="application/javascript",
            headers=PAGE_HEADERS,
        )

    @app.get("/favicon.svg", include_in_schema=False)
    async def favicon():
        return FileResponse(web / "favicon.svg", headers=PAGE_HEADERS)

    app.mount("/assets", StaticFiles(directory=web / "assets"), name="console-assets")
