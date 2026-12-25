
import pandas as pd

from app.services.quality_service import QualityService


class CleaningValidationService:

    @staticmethod
    def validate_cleaning(
        original_df: pd.DataFrame,
        cleaned_df: pd.DataFrame
    ) -> dict:

        # Run existing quality checks on both datasets
        before_issues = QualityService.check_quality(original_df)
        after_issues = QualityService.check_quality(cleaned_df)

        def build_issue_map(issues):
            issue_map = {}

            for item in issues:
                key = (
                    item.get("column_name"),
                    item["issue"]
                )

                issue_map[key] = (
                    issue_map.get(key, 0) + item["count"]
                )

            return issue_map

        before_map = build_issue_map(before_issues)
        after_map = build_issue_map(after_issues)

        all_keys = set(before_map) | set(after_map)

        resolved_issues = []
        remaining_issues = []
        introduced_issues = []

        for key in all_keys:
            column_name, issue_name = key

            before_count = before_map.get(key, 0)
            after_count = after_map.get(key, 0)

            comparison = {
                "column_name": column_name,
                "issue": issue_name,
                "before": before_count,
                "after": after_count
            }

            if before_count > after_count:
                comparison["resolved_count"] = (
                    before_count - after_count
                )
                resolved_issues.append(comparison)

            elif after_count > before_count:
                comparison["introduced_count"] = (
                    after_count - before_count
                )
                introduced_issues.append(comparison)

            else:
                remaining_issues.append(comparison)

        total_before = sum(before_map.values())
        total_after = sum(after_map.values())

        improvement_percentage = (
            round(
                ((total_before - total_after) / total_before) * 100,
                2
            )
            if total_before > 0
            else 0.0
        )

        return {
            "original_rows": len(original_df),
            "cleaned_rows": len(cleaned_df),
            "issues_before": before_issues,
            "issues_after": after_issues,
            "total_issue_instances_before": total_before,
            "total_issue_instances_after": total_after,
            "resolved_issues": resolved_issues,
            "remaining_issues": remaining_issues,
            "introduced_issues": introduced_issues,
            "quality_improvement_percentage": improvement_percentage
        }
