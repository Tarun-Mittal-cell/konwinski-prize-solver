import logging
import json
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    instance_id: str
    status: str  # "success", "fail", "skip"
    patch_content: Optional[str] = None
    test_outputs: Optional[Dict[str, str]] = None
    error_message: Optional[str] = None
    reasoning_trace: Optional[str] = None

    @property
    def passed(self) -> bool:
        return self.status == "success"


def calculate_score(n_correct: int, n_wrong: int, n_skipped: int) -> float:
    """Calculate the official Konwinski Prize competition score.

    Formula: score = (a - b - c/10000) / (a + b + c)
    where a = correct, b = wrong, c = skipped.
    """
    incorrect_score = -1
    skip_score = -(10 ** -4)
    total = n_correct + n_wrong + n_skipped
    if n_correct == 0:
        return incorrect_score
    return (n_correct + n_wrong * incorrect_score + n_skipped * skip_score) / total


class SWEBenchValidator:
    """Validates solutions and creates Kaggle submission files."""

    def __init__(
        self,
        submission_dir: str = "submission",
        workspace_dir: str = "data/workspace",
    ):
        self.submission_dir = Path(submission_dir)
        self.workspace_dir = Path(workspace_dir)
        self.results: List[ValidationResult] = []
        self.setup_directories()

    def setup_directories(self) -> None:
        """Create necessary directories"""
        dirs = [
            self.submission_dir,
            self.submission_dir / "predictions",
            self.submission_dir / "trajs",
            self.submission_dir / "logs",
            self.workspace_dir,
        ]
        for directory in dirs:
            directory.mkdir(parents=True, exist_ok=True)
        logger.info("Created directories")

    def validate_solution(
        self,
        instance_id: str,
        patch_content: Optional[str],
        reasoning: str,
    ) -> ValidationResult:
        """Record a solution result.

        Note: Actual SWE-bench evaluation is done by Kaggle's evaluation API.
        This method stores the result for later submission.
        """
        try:
            if not patch_content:
                result = ValidationResult(
                    instance_id=instance_id,
                    status="skip",
                    reasoning_trace=reasoning,
                )
            else:
                self._save_reasoning_trace(instance_id, reasoning)
                result = ValidationResult(
                    instance_id=instance_id,
                    status="success",
                    patch_content=patch_content,
                    reasoning_trace=reasoning,
                )

            self.results.append(result)
            return result

        except Exception as e:
            logger.error(f"Validation failed for {instance_id}: {str(e)}")
            result = ValidationResult(
                instance_id=instance_id,
                status="fail",
                error_message=str(e),
                reasoning_trace=reasoning,
            )
            self.results.append(result)
            return result

    def _save_reasoning_trace(self, instance_id: str, reasoning: str) -> None:
        """Save reasoning trace"""
        try:
            trace_path = self.submission_dir / "trajs" / f"{instance_id}.md"
            with open(trace_path, "w") as f:
                f.write(reasoning)
        except Exception as e:
            logger.error(f"Failed to save reasoning: {str(e)}")

    def get_score(self) -> float:
        """Calculate competition score from stored results"""
        a = sum(1 for r in self.results if r.status == "success")
        b = sum(1 for r in self.results if r.status == "fail")
        c = sum(1 for r in self.results if r.status == "skip")
        return calculate_score(a, b, c)

    def save_predictions(self, results: Optional[List[ValidationResult]] = None) -> None:
        """Save predictions in the format expected by the competition"""
        results = results or self.results
        predictions = {}
        for r in results:
            predictions[r.instance_id] = {
                "model_patch": r.patch_content if r.patch_content else "",
                "model_name_or_path": "CodeLlamaFixer",
            }

        with open(self.submission_dir / "predictions.json", "w") as f:
            json.dump(predictions, f, indent=2)

        logger.info(f"Saved {len(predictions)} predictions")

    def save_submission(self) -> None:
        """Save complete Kaggle submission files"""
        try:
            self.save_predictions()

            score = self.get_score()
            with open(self.submission_dir / "score.json", "w") as f:
                json.dump({"score": score}, f, indent=2)

            logger.info(f"Saved submission (score: {score:.4f})")

        except Exception as e:
            logger.error(f"Failed to save submission: {str(e)}")
            raise

    def create_metadata(
        self,
        name: str = "CodeLlamaFixer",
        is_open_source: bool = True,
        site_url: str = "",
    ) -> None:
        """Create submission metadata"""
        metadata = {
            "name": name,
            "is_open_source": is_open_source,
            "site_url": site_url,
        }
        with open(self.submission_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        logger.info("Saved metadata")


def main():
    """Test validator"""
    validator = SWEBenchValidator()

    result = validator.validate_solution(
        instance_id="test-1",
        patch_content="Example patch",
        reasoning="Test reasoning",
    )

    validator.save_submission()
    print(f"Score: {validator.get_score():.4f}")


if __name__ == "__main__":
    main()
