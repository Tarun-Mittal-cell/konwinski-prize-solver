import os
import logging
from pathlib import Path
from typing import Optional, List
import json
import traceback
from agent import GithubIssueAgent, Issue, Solution
from validator import SWEBenchValidator, ValidationResult

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class SWEBenchRunner:
    """Main runner class integrating agent and validator"""

    def __init__(
        self,
        model_name: str = "codellama/CodeLlama-13b-Instruct-hf",
        workspace_dir: str = "data/workspace",
        submission_name: str = "CodeLlamaFixer",
        use_api: bool = False,
        api_model: str = "gpt-4o-mini",
    ):
        self.model_name = model_name
        self.workspace_dir = Path(workspace_dir)
        self.submission_name = submission_name
        self.use_api = use_api
        self.api_model = api_model

        self.agent: Optional[GithubIssueAgent] = None
        self.validator: Optional[SWEBenchValidator] = None
        self.results: List[ValidationResult] = []

    def setup(self) -> None:
        """Initialize all components"""
        try:
            logger.info("Setting up runner...")

            os.makedirs(self.workspace_dir, exist_ok=True)

            self.agent = GithubIssueAgent(
                model_name=self.model_name,
                use_api=self.use_api,
                api_model=self.api_model,
            )
            self.agent.setup()

            self.validator = SWEBenchValidator(
                workspace_dir=str(self.workspace_dir)
            )

            logger.info("Setup complete")

        except Exception as e:
            logger.error(f"Setup failed: {str(e)}")
            logger.error(traceback.format_exc())
            raise

    def process_dataset(
        self,
        split: str = "test",
        max_issues: Optional[int] = None,
    ) -> None:
        """Process entire dataset"""
        try:
            issues = self.agent.load_dataset(split)
            if max_issues:
                issues = issues[:max_issues]

            logger.info(f"Processing {len(issues)} issues")

            for idx, issue in enumerate(issues):
                logger.info(f"Processing issue {idx+1}/{len(issues)}: {issue.instance_id}")
                try:
                    self._process_single_issue(issue)
                except Exception as e:
                    logger.error(f"Failed to process issue {issue.instance_id}: {str(e)}")
                    continue

            self._save_results()

        except Exception as e:
            logger.error(f"Dataset processing failed: {str(e)}")
            logger.error(traceback.format_exc())
            raise

    def _process_single_issue(self, issue: Issue) -> None:
        """Process a single issue"""
        try:
            solution = self.agent.generate_fix(issue)

            if not solution:
                logger.info(f"No solution generated for {issue.instance_id}")
                result = self.validator.validate_solution(
                    instance_id=issue.instance_id,
                    patch_content=None,
                    reasoning="No solution generated",
                )
                self.results.append(result)
                return

            reasoning = self._create_reasoning_trace(issue, solution)

            result = self.validator.validate_solution(
                instance_id=issue.instance_id,
                patch_content=solution.model_patch,
                reasoning=reasoning,
            )

            self.results.append(result)

            status = "PASSED" if result.passed else "FAILED"
            logger.info(f"Issue {issue.instance_id}: {status}")

        except Exception as e:
            logger.error(f"Issue processing failed: {str(e)}")
            logger.error(traceback.format_exc())

    def _create_reasoning_trace(self, issue: Issue, solution: Solution) -> str:
        """Create detailed reasoning trace"""
        try:
            trace = [
                "# Solution Reasoning Trace",
                "",
                "## Issue Analysis",
                f"- Repository: {issue.repo}",
                f"- Instance ID: {issue.instance_id}",
                f"- Version: {issue.version}",
                "",
                "## Problem Statement",
                issue.problem_statement[:500],
                "",
                "## Proposed Patch",
                "```diff",
                solution.model_patch,
                "```",
                "",
                "## Confidence Analysis",
                f"- Overall confidence: {solution.confidence:.2f}",
            ]

            return "\n".join(trace)

        except Exception as e:
            logger.error(f"Reasoning trace creation failed: {str(e)}")
            return "Failed to generate reasoning trace"

    def _save_results(self) -> None:
        """Save all results and create submission"""
        try:
            self.validator.save_predictions(self.results)

            self.validator.create_metadata(
                name=self.submission_name,
                is_open_source=True,
                site_url="https://github.com/Tarun-Mittal-cell/konwinski-prize-solver",
            )

            total = len(self.results)
            passed = sum(1 for r in self.results if r.passed)

            summary = {
                "total_issues": total,
                "passed": passed,
                "success_rate": passed / total if total > 0 else 0,
                "score": self.validator.get_score(),
            }

            with open(self.workspace_dir / "summary.json", "w") as f:
                json.dump(summary, f, indent=2)

            logger.info(f"Results saved. Success rate: {summary['success_rate']:.2%}")
            logger.info(f"Competition score: {summary['score']:.4f}")

        except Exception as e:
            logger.error(f"Failed to save results: {str(e)}")
            logger.error(traceback.format_exc())


def main():
    """Run the full pipeline"""
    try:
        runner = SWEBenchRunner(
            use_api=True,
            api_model="gpt-4o-mini",
        )
        runner.setup()

        runner.process_dataset(
            split="dev",
            max_issues=5,
        )

    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}")
        logger.error(traceback.format_exc())


if __name__ == "__main__":
    main()
