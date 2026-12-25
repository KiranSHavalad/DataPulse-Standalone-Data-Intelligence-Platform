
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.database.session import get_db
from app.models.dataset import Dataset
from app.models.analysis_run import AnalysisRun
from app.services.analysis_service import AnalysisService

from app.schemas.profiling import (
    AnalysisResponse,
    # AnalysisHistoryItem,
    AnalysisHistoryResponse,
    AnalysisDetailResponse,
)


router = APIRouter(tags=["Analysis"])


@router.post(
    "/datasets/{dataset_id}/analyze",
    response_model=AnalysisResponse,
)
def analyze_dataset(
    dataset_id: uuid.UUID,
    db: Session = Depends(get_db),
):

    dataset = db.get(Dataset, dataset_id)

    if not dataset:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found"
        )

    try:
        result = AnalysisService.analyze_dataset(
            db,
            dataset_id
        )

        return {
            "analysis_id": result["analysis_id"],
            "dataset_id": result["dataset_id"],
            "status": result["status"],
            "duration_ms": result["duration_ms"],
            "dataset_summary": result["dataset_summary"],
            "column_profiles": result["column_profiles"],
            "quality_issues": result["quality_issues"],
            "total_quality_issues": result["total_quality_issues"],
            "ml_result": result.get("ml_result"),
            "risk_result": result.get("risk_result"),
            "recommendations": result.get("recommendations", []),
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Dataset analysis failed: {str(exc)}"
        )


@router.get(
    "/datasets/{dataset_id}/analyses",
    response_model=AnalysisHistoryResponse,
)
def get_analysis_history(
    dataset_id: uuid.UUID,
    skip: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
):

    dataset = db.get(Dataset, dataset_id)

    if not dataset:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found"
        )

    total = db.scalar(
        select(func.count())
        .select_from(AnalysisRun)
        .where(AnalysisRun.dataset_id == dataset_id)
    )

    statement = (
        select(AnalysisRun)
        .where(AnalysisRun.dataset_id == dataset_id)
        .order_by(AnalysisRun.created_at.desc())
        .offset(skip)
        .limit(limit)
    )

    items = db.scalars(statement).all()

    return {
        "total": total or 0,
        "items": items,
    }


@router.get(
    "/analyses/{analysis_id}",
    response_model=AnalysisDetailResponse,
)
def get_analysis_detail(
    analysis_id: uuid.UUID,
    db: Session = Depends(get_db),
):

    statement = (
        select(AnalysisRun)
        .options(selectinload(AnalysisRun.quality_results))
        .where(AnalysisRun.id == analysis_id)
    )

    analysis = db.scalar(statement)

    if not analysis:
        raise HTTPException(
            status_code=404,
            detail="Analysis not found"
        )

    return {
        "id": analysis.id,
        "dataset_id": analysis.dataset_id,
        "status": analysis.status,
        "rows_scanned": analysis.rows_scanned,
        "duration_ms": analysis.duration_ms,
        "error_message": analysis.error_message,
        "profile_data": analysis.profile_data,
        "quality_issues": [
            result.details
            for result in analysis.quality_results
        ],
        "created_at": analysis.created_at,
        "completed_at": analysis.completed_at,
        "risk_result": analysis.risk_data,
        "ml_predictions": [
            {
                "model_name": item.model_name,
                "model_version": item.model_version,
                "prediction_type": item.prediction_type,
                "prediction_score": float(item.prediction_score),
                "label": item.label,
                "explanation": item.explanation,
            }
            for item in analysis.ml_predictions
        ],
        "recommendations": analysis.recommendations or [],
    }
