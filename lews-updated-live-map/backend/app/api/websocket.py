"""
WebSocket fan-out for live alerts and status.

This is a SERVER -> CLIENT broadcast channel. The endpoint used to echo whatever
any client sent to every other client, unauthenticated, which let anyone inject
fabricated landslide alerts into every connected dashboard. Client messages are
now limited to a small control vocabulary (ping / subscribe) and are never
rebroadcast.
"""
import asyncio
import json
import logging
from typing import Any, Dict, Set

from fastapi import WebSocket

logger = logging.getLogger(__name__)

MAX_CONNECTIONS = 500
MAX_CLIENT_MESSAGE_BYTES = 4096


class WebSocketManager:
    def __init__(self):
        # A set, not a list: `remove()` on a list is O(n) and the old code could
        # double-remove the same socket.
        self.active_connections: Set[WebSocket] = set()
        self._lock = asyncio.Lock()

    @property
    def count(self) -> int:
        return len(self.active_connections)

    async def connect(self, websocket: WebSocket) -> bool:
        if len(self.active_connections) >= MAX_CONNECTIONS:
            logger.warning("WebSocket refused — connection limit reached")
            await websocket.close(code=1013)     # try again later
            return False
        await websocket.accept()
        async with self._lock:
            self.active_connections.add(websocket)
        logger.info(f"WebSocket connected. Total: {self.count}")
        return True

    async def disconnect(self, websocket: WebSocket):
        async with self._lock:
            self.active_connections.discard(websocket)
        logger.info(f"WebSocket disconnected. Total: {self.count}")

    async def broadcast_json(self, payload: Dict[str, Any]):
        """
        Send to every live client and DROP the ones that fail.

        The previous implementation logged the failure and kept the dead socket
        in the list forever, so every later broadcast retried it and the list
        grew without bound.
        """
        message = json.dumps(payload, default=str)
        async with self._lock:
            targets = list(self.active_connections)
        if not targets:
            return

        results = await asyncio.gather(
            *(self._send(ws, message) for ws in targets), return_exceptions=True
        )
        dead = [ws for ws, ok in zip(targets, results) if ok is not True]
        if dead:
            async with self._lock:
                for ws in dead:
                    self.active_connections.discard(ws)
            logger.info(f"Pruned {len(dead)} dead WebSocket(s). Total: {self.count}")

    @staticmethod
    async def _send(ws: WebSocket, message: str):
        try:
            await ws.send_text(message)
            return True
        except Exception as e:  # noqa: BLE001
            logger.debug(f"WebSocket send failed: {e}")
            return e

    async def broadcast(self, message: str):
        """Backwards-compatible text broadcast (wraps the payload)."""
        await self.broadcast_json({"type": "message", "data": message})


websocket_manager = WebSocketManager()
