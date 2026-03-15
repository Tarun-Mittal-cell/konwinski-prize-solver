from typing import Dict, List, Optional
import logging
import os
import re
import json
import traceback
from dataclasses import dataclass
from datasets import load_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@dataclass
class Issue:
    """GitHub issue representation matching SWE-bench dataset schema"""
    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    hints_text: str
    created_at: str
    version: str
    fail_to_pass: List[str]
    pass_to_pass: List[str]
    environment_setup_commit: str
    # Only available in the train set (ground truth)
    patch: Optional[str] = None
    test_patch: Optional[str] = None


@dataclass
class Solution:
    """Proposed fix for an issue"""
    instance_id: str
    model_patch: str  # The unified diff patch
    model_name_or_path: str = "CodeLlamaFixer"
    confidence: float = 0.0


class GithubIssueAgent:
    """Agent for fixing GitHub issues from SWE-bench"""

    def __init__(
        self,
        model_name: str = "codellama/CodeLlama-13b-Instruct-hf",
        use_api: bool = False,
        api_model: str = "gpt-4o-mini",
    ):
        self.model_name = model_name
        self.use_api = use_api
        self.api_model = api_model
        self.max_length = 4096
        self.temperature = 0.2
        self.top_p = 0.95
        self.model = None
        self.tokenizer = None
        self.total_processed = 0
        self.successful_fixes = 0

    def setup(self) -> None:
        """Initialize models and resources"""
        if self.use_api:
            logger.info(f"Using API model: {self.api_model}")
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError("OPENAI_API_KEY environment variable not set")
            return

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            logger.info(f"Loading local model {self.model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, trust_remote_code=True
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name, device_map="auto",
                torch_dtype=torch.float16, trust_remote_code=True
            )
            logger.info("Model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load model: {str(e)}")
            logger.error(traceback.format_exc())
            raise RuntimeError("Model initialization failed")

    def load_dataset(self, split: str = "test") -> List[Issue]:
        """Load SWE-bench dataset with correct column names"""
        try:
            logger.info(f"Loading SWE-bench {split} split")
            data = load_dataset("princeton-nlp/SWE-bench", split=split)

            issues = []
            for item in data:
                issue = Issue(
                    instance_id=item["instance_id"],
                    repo=item["repo"],
                    base_commit=item["base_commit"],
                    problem_statement=item["problem_statement"],
                    hints_text=item.get("hints_text", ""),
                    created_at=item.get("created_at", ""),
                    version=item.get("version", ""),
                    fail_to_pass=(
                        json.loads(item["FAIL_TO_PASS"])
                        if isinstance(item["FAIL_TO_PASS"], str)
                        else item["FAIL_TO_PASS"]
                    ),
                    pass_to_pass=(
                        json.loads(item["PASS_TO_PASS"])
                        if isinstance(item["PASS_TO_PASS"], str)
                        else item["PASS_TO_PASS"]
                    ),
                    environment_setup_commit=item.get("environment_setup_commit", ""),
                    patch=item.get("patch", None),
                    test_patch=item.get("test_patch", None),
                )
                issues.append(issue)

            logger.info(f"Loaded {len(issues)} issues")
            return issues
        except Exception as e:
            logger.error(f"Dataset loading failed: {str(e)}")
            logger.error(traceback.format_exc())
            raise RuntimeError("Dataset loading failed")

    def should_attempt_fix(self, issue: Issue) -> bool:
        """Determine if we should attempt to fix this issue"""
        try:
            if len(issue.problem_statement) < 50:
                logger.debug(f"Skipping {issue.instance_id}: Problem statement too short")
                return False
            if not issue.fail_to_pass:
                logger.debug(f"Skipping {issue.instance_id}: No failing tests")
                return False
            return True
        except Exception as e:
            logger.error(f"Error in should_attempt_fix: {str(e)}")
            return False

    def generate_fix(self, issue: Issue) -> Optional[Solution]:
        """Generate a fix for the given issue"""
        try:
            self.total_processed += 1
            if not self.should_attempt_fix(issue):
                return None

            prompt = self._create_prompt(issue)

            if self.use_api:
                response = self._generate_via_api(prompt)
            else:
                response = self._generate_via_local_model(prompt)

            if not response:
                return None

            patch = self._extract_patch(response)
            if not patch:
                logger.info(f"Could not extract patch for {issue.instance_id}")
                return None

            solution = Solution(
                instance_id=issue.instance_id,
                model_patch=patch,
                confidence=self._calculate_confidence(patch, issue),
            )
            self.successful_fixes += 1
            return solution
        except Exception as e:
            logger.error(f"Error generating fix for {issue.instance_id}: {str(e)}")
            logger.error(traceback.format_exc())
            return None

    def _create_prompt(self, issue: Issue) -> str:
        """Create detailed prompt for the model"""
        problem = issue.problem_statement[:3000]
        hints = ""
        if issue.hints_text:
            hints = f"\nHints/Discussion:\n{issue.hints_text[:1000]}\n"
        fail_tests = "\n".join(issue.fail_to_pass[:5])

        return f"""You are a software engineer fixing a bug in an open-source Python project.

Repository: {issue.repo}
Version: {issue.version}

## Problem Description
{problem}
{hints}
## Failing Tests
{fail_tests}

## Instructions
Generate a minimal unified diff patch that fixes this issue.
The patch should:
1. Only modify the necessary files
2. Be a valid unified diff format
3. Fix the root cause, not just the symptoms
4. Not modify any test files

Output your patch inside <patch> and </patch> tags in unified diff format.
Example:
<patch>
diff --git a/module/file.py b/module/file.py
--- a/module/file.py
+++ b/module/file.py
@@ -10,7 +10,7 @@
 existing line
-old line
+new line
 existing line
</patch>
"""

    def _generate_via_api(self, prompt: str) -> Optional[str]:
        """Generate solution using OpenAI-compatible API"""
        try:
            from openai import OpenAI
            client = OpenAI()
            response = client.chat.completions.create(
                model=self.api_model,
                messages=[
                    {"role": "system", "content": "You are an expert software engineer. Generate minimal, correct unified diff patches to fix bugs."},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                max_tokens=self.max_length,
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"API call failed: {str(e)}")
            return None

    def _generate_via_local_model(self, prompt: str) -> Optional[str]:
        """Generate solution using local HuggingFace model"""
        try:
            import torch
            inputs = self.tokenizer(
                prompt, return_tensors="pt", truncation=True, max_length=self.max_length
            ).to(self.model.device)
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs, max_new_tokens=self.max_length,
                    temperature=self.temperature, top_p=self.top_p,
                    num_return_sequences=1,
                    pad_token_id=self.tokenizer.eos_token_id,
                    do_sample=True,
                )
            return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        except Exception as e:
            logger.error(f"Error in local model generation: {str(e)}")
            return None

    def _extract_patch(self, response: str) -> Optional[str]:
        """Extract unified diff patch from model response"""
        try:
            if "<patch>" in response and "</patch>" in response:
                patch = response.split("<patch>")[1].split("</patch>")[0].strip()
                if patch and "diff --git" in patch:
                    return patch

            diff_pattern = r"```diff\n(.*?)```"
            matches = re.findall(diff_pattern, response, re.DOTALL)
            if matches:
                patch = matches[0].strip()
                if "diff --git" in patch:
                    return patch

            if "diff --git" in response:
                lines = response.split("\n")
                patch_lines = []
                in_diff = False
                for line in lines:
                    if line.startswith("diff --git"):
                        in_diff = True
                    if in_diff:
                        patch_lines.append(line)
                if patch_lines:
                    return "\n".join(patch_lines).strip()

            return None
        except Exception as e:
            logger.error(f"Error extracting patch: {str(e)}")
            return None

    def _calculate_confidence(self, patch: str, issue: Issue) -> float:
        """Calculate confidence score for the solution"""
        try:
            score = 1.0
            patch_lines = patch.split("\n")
            if len(patch_lines) > 100:
                score *= 0.5
            elif len(patch_lines) > 50:
                score *= 0.7
            file_count = patch.count("diff --git")
            if file_count > 3:
                score *= 0.5
            elif file_count > 1:
                score *= 0.8
            if "/test" in patch or "tests/" in patch:
                score *= 0.3
            return score
        except Exception as e:
            logger.error(f"Error calculating confidence: {str(e)}")
            return 0.0

    def save_statistics(self, path: str) -> None:
        """Save agent statistics to file"""
        try:
            stats = {
                "total_processed": self.total_processed,
                "successful_fixes": self.successful_fixes,
                "success_rate": self.successful_fixes / max(1, self.total_processed)
            }
            with open(path, "w") as f:
                json.dump(stats, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving statistics: {str(e)}")


def main():
    """Example usage with API"""
    try:
        agent = GithubIssueAgent(use_api=True, api_model="gpt-4o-mini")
        agent.setup()
        issues = agent.load_dataset("dev")
        for issue in issues[:3]:
            solution = agent.generate_fix(issue)
            if solution:
                logger.info(f"Generated patch for {issue.instance_id}")
                logger.info(f"Confidence: {solution.confidence:.2f}")
            else:
                logger.info(f"Skipped/failed: {issue.instance_id}")
        agent.save_statistics("agent_stats.json")
    except Exception as e:
        logger.error(f"Main execution failed: {str(e)}")
        logger.error(traceback.format_exc())


if __name__ == "__main__":
    main()
