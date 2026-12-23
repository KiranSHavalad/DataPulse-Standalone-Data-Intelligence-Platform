
from fastapi import FastAPI, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import settings
from app.database.session import engine
from app.api.datasets import router as datasets_router


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Enterprise Data Quality and Intelligence Platform"
)


app.include_router(
    datasets_router,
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
