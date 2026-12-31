
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from app.api.analyses import router as analyses_router
from app.core.config import settings
from app.database.session import engine
from app.api.datasets import router as datasets_router
from app.api.cleaning import router as cleaning_router
from app.api.models import router as model_training_router
from app.api.models import models_router

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Enterprise Data Quality and Intelligence Platform"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in settings.CORS_ORIGINS.split(",")
        if origin.strip()
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(
    analyses_router,
    prefix=settings.API_V1_PREFIX
)
app.include_router(
    cleaning_router,
    prefix=settings.API_V1_PREFIX
)

app.include_router(
    datasets_router,
    prefix=settings.API_V1_PREFIX
)

app.include_router(
    model_training_router,
    prefix=settings.API_V1_PREFIX
)

app.include_router(
    models_router,
    prefix=settings.API_V1_PREFIX
)


@app.get("/")
def root():
    return {
        "application": settings.APP_NAME,
        "message": "DataPulse backend is running",
        "version": settings.APP_VERSION
    }


@app.get(f"{settings.API_V1_PREFIX}/health")
def health_check():
    return {
        "status": "healthy",
        "service": "datapulse-backend",
        "environment": settings.APP_ENV
    }


@app.get(f"{settings.API_V1_PREFIX}/health/database")
def database_health_check():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        return {
            "status": "connected",
            "database": "PostgreSQL",
            "message": "Database connection successful"
        }

    except SQLAlchemyError:
        raise HTTPException(
            status_code=503,
            detail="Database connection failed"
        )
