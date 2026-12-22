"""Request-reply для входа: HR присылает кадры, сервис отвечает user_id.

Subject: remo.face.v1.login.recognize
Ответ — конверт shared-nats: { "ok": true, "data": { recognized, user_id, matched_frames } }.
Кадры в журнал не пишутся и на диск не сохраняются.
"""

import asyncio
import json

from app.api.login_recognize import recognize_images
from app.core.config import get_settings
from app.core.database import async_session_factory

SUBJECT = "remo.face.v1.login.recognize"
QUEUE = "face-recognition"


def _reply(recognized: bool, user_id: str | None, matched_frames: int) -> bytes:
    return json.dumps(
        {
            "ok": True,
            "data": {
                "recognized": recognized,
                "user_id": user_id,
                "matched_frames": matched_frames,
            },
        }
    ).encode()


def _failure() -> bytes:
    return json.dumps(
        {
            "ok": False,
            "error": {"code": "INTERNAL_ERROR", "message": "recognition failed"},
        }
    ).encode()


async def _handle(msg) -> None:
    try:
        payload = json.loads(msg.data.decode())
        images = payload.get("images_base64")
        if not isinstance(images, list) or not images or len(images) > 6:
            await msg.respond(
                json.dumps(
                    {
                        "ok": False,
                        "error": {"code": "VALIDATION_ERROR", "message": "images_base64"},
                    }
                ).encode()
            )
            return
        async with async_session_factory() as db:
            result = await recognize_images([str(item) for item in images], db)
        await msg.respond(_reply(result.recognized, result.user_id, result.matched_frames))
    except Exception as error:
        print(f"[FaceLogin] recognize failed: {error}", flush=True)
        try:
            await msg.respond(_failure())
        except Exception:
            pass


async def serve_login_requests():
    """Слушает NATS, пока задача не отменена. Без NATS_URL ничего не делает."""
    settings = get_settings()
    if not settings.NATS_URL:
        print("[FaceLogin] NATS_URL is empty, request-reply disabled", flush=True)
        return

    try:
        import nats

        nc = await nats.connect(settings.NATS_URL, name="face-recognition")
    except Exception as error:
        print(f"[FaceLogin] NATS connect failed: {error}", flush=True)
        return
    await nc.subscribe(SUBJECT, queue=QUEUE, cb=_handle)
    print(f"[FaceLogin] listening {SUBJECT}", flush=True)
    try:
        await asyncio.Event().wait()
    finally:
        await nc.drain()
