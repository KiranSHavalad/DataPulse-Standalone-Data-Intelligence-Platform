from pathlib import Path

from app.services.profiling_service import ProfilingService
from app.services.quality_service import QualityService


def test_quality_detection():

    dataset_path = next(
        Path("uploads/datasets").glob("*.csv")
    )

    df = ProfilingService.load_dataset(str(dataset_path))

    issues = QualityService.check_quality(df)

    print("\nDETECTED QUALITY ISSUES")

    for issue in issues:
        print(issue)

    assert isinstance(issues, list)
    assert any(
        issue["issue"] == "Missing values"
        for issue in issues
    )