from app.database.session import SessionLocal
from app.models.dataset import Dataset
from app.services.analysis_service import AnalysisService


def test_complete_dataset_analysis():

    db = SessionLocal()

    try:
        dataset = db.query(Dataset).first()

        assert dataset is not None, "Upload a dataset first"

        result = AnalysisService.analyze_dataset(
            db,
            dataset.id
        )

        print("\nANALYSIS RESULT")
        print(result)

        assert result["status"] == "completed"
        assert result["dataset_summary"]["total_rows"] > 0
        assert result["total_quality_issues"] >= 0

    finally:
        db.close()