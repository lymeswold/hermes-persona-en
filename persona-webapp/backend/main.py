"""FastAPI backend for hermes-persona web configurator."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Portable: follow HERMES_HOME (the same env var Hermes itself honours),
# or override with HERMES_PERSONA_DIR if the plugin lives elsewhere.
HERMES_HOME = Path(os.environ.get("HERMES_HOME", Path.home() / ".hermes"))
PLUGIN_DIR = Path(
    os.environ.get(
        "HERMES_PERSONA_DIR", HERMES_HOME / "plugins" / "hermes-persona"
    )
)
CONFIG_PATH = PLUGIN_DIR / "persona-config.json"

app = FastAPI(title="hermes-persona configurator")


@app.get("/api/config")
def get_config() -> JSONResponse:
    if not CONFIG_PATH.is_file():
        raise HTTPException(status_code=404, detail="persona-config.json not found")
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        return JSONResponse(data)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {exc}")


@app.post("/api/config")
def save_config(payload: dict[str, Any]) -> JSONResponse:
    try:
        raw = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
        CONFIG_PATH.write_text(raw, encoding="utf-8")
        return JSONResponse({"ok": True, "path": str(CONFIG_PATH)})
    except OSError as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/restart")
def restart_gateway() -> JSONResponse:
    try:
        proc = subprocess.run(
            ["hermes", "gateway", "restart"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        return JSONResponse(
            {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
            }
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# Serve frontend
FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
