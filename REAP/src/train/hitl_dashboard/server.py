"""
FastAPI + WebSocket server for the HITL training dashboard.

Three WebSocket endpoints stream data from DashboardStateHub to the browser:
    /ws/bev         — binary JPEG frames (BEV view)
    /ws/status      — JSON training status + episode history
    /ws/correction  — bi-directional correction interaction
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import threading
from typing import Set

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.websockets import WebSocketState

from src.train.hitl_dashboard.state_hub import hub

_STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")

app = FastAPI(title="HITL Dashboard")


# ------------------------------------------------------------------
#  Static file serving
# ------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index():
    return FileResponse(os.path.join(_STATIC_DIR, "index.html"))


@app.get("/api/slot_picker_payload")
async def api_slot_picker_payload():
    """HITL 训练前车选：返回各场景 BEV 图（base64）与车位多边形。"""
    p = hub.get_slot_picker_payload()
    if p is None:
        return JSONResponse({"active": False, "scenes": []})
    return JSONResponse({"active": True, **p})


@app.post("/api/slot_picker_confirm")
async def api_slot_picker_confirm(body: dict):
    """确认可训练车位列表 ``[[scene_id, slot_index], ...]``，唤醒阻塞中的训练主线程。"""
    slots = body.get("slots")
    scene_pngs = body.get("scene_pngs")
    if not isinstance(slots, list):
        raise HTTPException(status_code=400, detail="invalid body")
    p = hub.get_slot_picker_payload()
    if p is None:
        raise HTTPException(status_code=400, detail="车选未激活或已结束")
    ok, msg, _val = hub.submit_slot_picker_result(slots, p)
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    save_dir = hub.get_slot_picker_save_dir()
    if save_dir and isinstance(scene_pngs, list):
        for item in scene_pngs:
            if not isinstance(item, dict):
                continue
            sid = item.get("scene_id")
            b64 = item.get("png_b64")
            if b64 is None or sid is None:
                continue
            try:
                raw = base64.b64decode(str(b64))
                fn = os.path.join(save_dir, f"slot_picker_scene_{int(sid)}.png")
                with open(fn, "wb") as f:
                    f.write(raw)
            except (ValueError, OSError) as ex:
                print(f"[HITL Dashboard] 保存车选图失败 scene_id={sid}: {ex}")
    return {"ok": True}


# ------------------------------------------------------------------
#  WebSocket: BEV frame stream
# ------------------------------------------------------------------

_bev_clients: Set[WebSocket] = set()


@app.websocket("/ws/bev")
async def ws_bev(ws: WebSocket):
    await ws.accept()
    _bev_clients.add(ws)
    last_seq = -1
    try:
        while True:
            jpeg, seq = hub.get_frame_jpeg()
            if seq != last_seq and jpeg:
                await ws.send_bytes(jpeg)
                last_seq = seq
            await asyncio.sleep(0.066)  # ~15 fps cap
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        _bev_clients.discard(ws)


# ------------------------------------------------------------------
#  WebSocket: training status + episode history
# ------------------------------------------------------------------

@app.websocket("/ws/status")
async def ws_status(ws: WebSocket):
    await ws.accept()

    async def _sender():
        try:
            while True:
                payload = {
                    "status": hub.get_status(),
                    "history": hub.get_episode_history(),
                }
                await ws.send_text(json.dumps(payload, default=str))
                await asyncio.sleep(0.5)
        except (WebSocketDisconnect, RuntimeError, asyncio.CancelledError):
            pass

    async def _receiver():
        try:
            while True:
                msg = await ws.receive_text()
                data = json.loads(msg)
                if data.get("type") == "set_caps":
                    hub.set_caps(
                        speed_ratio=float(data.get("speed_ratio", 1.0)),
                        steer_ratio=float(data.get("steer_ratio", 1.0)),
                    )
        except (WebSocketDisconnect, RuntimeError, asyncio.CancelledError):
            pass

    sender = asyncio.create_task(_sender())
    receiver = asyncio.create_task(_receiver())
    done, pending = await asyncio.wait(
        [sender, receiver], return_when=asyncio.FIRST_COMPLETED
    )
    for t in pending:
        t.cancel()


# ------------------------------------------------------------------
#  WebSocket: correction interaction (bi-directional)
# ------------------------------------------------------------------

@app.websocket("/ws/correction")
async def ws_correction(ws: WebSocket):
    await ws.accept()

    async def _sender():
        try:
            while True:
                req = hub.pop_correction_request()
                if req:
                    await ws.send_text(json.dumps({"type": "correction_request", **req}))
                await asyncio.sleep(0.25)
        except (WebSocketDisconnect, RuntimeError, asyncio.CancelledError):
            pass

    async def _receiver():
        try:
            while True:
                msg = await ws.receive_text()
                data = json.loads(msg)
                choice = data.get("choice", "")
                if choice in ("r", "d"):
                    hub.set_correction_choice(choice)
        except (WebSocketDisconnect, RuntimeError, asyncio.CancelledError):
            pass

    sender = asyncio.create_task(_sender())
    receiver = asyncio.create_task(_receiver())
    done, pending = await asyncio.wait(
        [sender, receiver], return_when=asyncio.FIRST_COMPLETED
    )
    for t in pending:
        t.cancel()


# ------------------------------------------------------------------
#  Start as daemon thread
# ------------------------------------------------------------------

def start_dashboard(host: str = "0.0.0.0", port: int = 8765):
    """Launch the uvicorn server in a background daemon thread."""
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)

    def _run():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        loop.run_until_complete(server.serve())

    t = threading.Thread(target=_run, daemon=True, name="hitl-dashboard")
    t.start()
    print(f"[HITL Dashboard] Web UI available at http://localhost:{port}")
    return t
