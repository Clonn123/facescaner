"""Распознавание для входа в приложение.

Тот же детектор, anti-spoof и поиск embedding, что у двери,
но без camera_url и без POST /door-access/open-door.
Кадры не сохраняются.
"""

import base64
import hmac
from collections import Counter

import cv2
import numpy as np
from fastapi import APIRouter, Depends, Header, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.recognize import get_face_recognizer
from app.core.config import get_settings
from app.core.database import get_db
from app.models.schemas import LoginRecognizeRequest, LoginRecognizeResponse
from app.services.cache import get_candidates
from app.services.model_singletons import get_anti_spoof, get_detector
from app.services.storage import StorageService

router = APIRouter(prefix="/recognize", tags=["Recognition"])
settings = get_settings()

# Несколько кадров должны сойтись на одном человеке. Один кадр — достаточно одного совпадения.
MIN_AGREEING_FRAMES = 2


def api_key_ok(provided: str | None) -> bool:
    expected = settings.HR_API_KEY.encode()
    got = (provided or "").encode()
    if not expected or not got or len(expected) != len(got):
        return False
    return hmac.compare_digest(expected, got)


def decode_jpeg(raw: str) -> np.ndarray | None:
    payload = raw.split(",", 1)[1] if "," in raw else raw
    try:
        image_data = base64.b64decode(payload, validate=False)
    except Exception:
        return None
    frame = cv2.imdecode(np.frombuffer(image_data, np.uint8), cv2.IMREAD_COLOR)
    return frame


def choose_user(votes: Counter, frame_count: int) -> str | None:
    if not votes:
        return None
    ranked = votes.most_common()
    user_id, count = ranked[0]
    if frame_count == 1:
        return user_id if count >= 1 else None
    if count < MIN_AGREEING_FRAMES:
        return None
    if len(ranked) > 1 and ranked[1][1] == count:
        return None
    return user_id


async def recognize_images(images: list[str], db: AsyncSession) -> LoginRecognizeResponse:
    """Сверка кадров. Фото не сохраняются, дверь не открывается."""
    detector = get_detector()
    recognizer = get_face_recognizer(detector)
    anti_spoof = get_anti_spoof()
    candidates = await get_candidates(db)
    votes: Counter = Counter()

    for raw in images:
        image = decode_jpeg(raw)
        if image is None:
            continue
        faces = detector.detect_faces(image)
        if not faces:
            continue
        face_info = faces[0]
        x1, y1, x2, y2 = map(int, face_info["bbox"])
        liveness = anti_spoof.predict_from_bbox(image, (x1, y1, x2, y2))
        if not liveness["is_real"]:
            continue
        embedding = recognizer.generate_embedding(image, face_info)
        if embedding is None or not candidates:
            continue
        match = recognizer.find_best_match(embedding, candidates)
        if match:
            votes[match[0]] += 1

    user_id = choose_user(votes, len(images))
    if user_id is None:
        return LoginRecognizeResponse(
            recognized=False,
            matched_frames=0,
            frames=len(images),
        )

    storage = StorageService(db)
    user = await storage.get_user(user_id)
    if user is None:
        return LoginRecognizeResponse(
            recognized=False,
            matched_frames=votes[user_id],
            frames=len(images),
        )

    await storage.update_auth_info(user_id, device="gg-app")
    return LoginRecognizeResponse(
        recognized=True,
        user_id=user_id,
        matched_frames=votes[user_id],
        frames=len(images),
    )


@router.post("/login", response_model=LoginRecognizeResponse)
async def recognize_for_login(
    request: LoginRecognizeRequest,
    hr_api_key: str | None = Header(default=None, alias="hr-api-key"),
    db: AsyncSession = Depends(get_db),
):
    """Несколько кадров → user_id сотрудника. Дверь не открывается."""
    if not settings.HR_API_KEY:
        raise HTTPException(status_code=503, detail="Face login is not configured")
    if not api_key_ok(hr_api_key):
        raise HTTPException(status_code=401, detail="Invalid API key")
    return await recognize_images(request.images_base64, db)
