from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import asyncio
import sys

from app.core.config import get_settings
from app.core.database import init_db, close_db
from app.api import users, recognize, liveness, camera, login_recognize
from app.models.schemas import HealthResponse

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Управление жизненным циклом приложения."""
    print("Initializing Face Recognition Service...", flush=True)
    await init_db()
    print("Database initialized", flush=True)
    
    # Прогрев моделей: загружаем сразу, чтобы первый запрос не ждал
    try:
        from app.services.model_singletons import warmup
        warmup()
    except Exception as e:
        print(f"  Model loading error: {e}", flush=True)
    
    # Кеш дверей и кандидатов: загружаем + запускаем фоновое обновление
    cache_task = None
    try:
        from app.services.cache import refresh_door_cache, refresh_candidates_cache, start_cache_refresh_loop
        from app.core.database import async_session_factory
        async with async_session_factory() as db:
            await refresh_door_cache(db)
            await refresh_candidates_cache(db)
        cache_task = asyncio.create_task(start_cache_refresh_loop())
        print("Cache started (doors + candidates)", flush=True)
    except Exception as e:
        print(f"Cache init error: {e}", flush=True)

    # Camera workers: подключение к RTSP камерам
    camera_tasks = []
    if settings.CAMERAS_ENABLED:
        try:
            from app.services.camera_worker import CameraWorker
            from app.core.database import async_session_factory
            from sqlalchemy import select
            from app.models.database_models import DoorAccessDoor

            async with async_session_factory() as db:
                stmt = select(DoorAccessDoor).where(DoorAccessDoor.is_active == True)
                result = await db.execute(stmt)
                doors = result.scalars().all()

            for door in doors:
                if door.related_camera and door.related_camera != "local":
                    worker = CameraWorker(
                        door_id=door.id,
                        door_name=door.name or str(door.id),
                        camera_url=door.related_camera,
                    )
                    camera_tasks.append(asyncio.create_task(worker.run()))
                    print(f"  Camera worker started: {door.name} ({door.related_camera})", flush=True)

            print(f"Started {len(camera_tasks)} camera workers", flush=True)
        except Exception as e:
            print(f"Camera workers init error: {e}", flush=True)

    nats_task = None
    try:
        from app.services.nats_login import serve_login_requests
        nats_task = asyncio.create_task(serve_login_requests())
    except Exception as e:
        print(f"Face login NATS init error: {e}", flush=True)

    print("Service ready", flush=True)
    yield

    if nats_task:
        nats_task.cancel()
    for task in camera_tasks:
        task.cancel()
    if cache_task:
        cache_task.cancel()
    await close_db()
    print("Face Recognition Service stopped")


app = FastAPI(
    title="Face Recognition Service",
    description="Сервис распознавания лиц для HR-модуля",
    version="1.0.0",
    lifespan=lifespan
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Подключение маршрутов
app.include_router(users.router, prefix="/api/v1")
app.include_router(recognize.router, prefix="/api/v1")
app.include_router(login_recognize.router, prefix="/api/v1")
app.include_router(liveness.router, prefix="/api/v1")
app.include_router(camera.router)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Проверка работоспособности сервиса."""
    from app.services.model_singletons import get_detector, get_anti_spoof
    
    detector = get_detector()
    anti_spoof = get_anti_spoof()
    
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        face_detector=detector.get_model_info(),
        database="connected",
        model_info={
            "detector": detector.get_model_info(),
            "anti_spoof": anti_spoof.get_model_info()
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=True
    )
