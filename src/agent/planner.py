"""Task planning and decomposition for the clinical abstraction agent."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TaskType(str, Enum):
    """Types of tasks the agent can perform."""
    EXTRACTION = "extraction"
    GAP_ANALYSIS = "gap_analysis"
    RETRIEVAL = "retrieval"
    TOOL_INVOCATION = "tool_invocation"
    VALIDATION = "validation"
    CORRECTION = "correction"


class TaskStatus(str, Enum):
    """Status of a task."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class TaskStep:
    """A single step in the task plan."""

    step_id: str
    task_type: TaskType
    description: str
    target_fields: list[str] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    result: Any = None
    error: str | None = None
    retry_count: int = 0
    max_retries: int = 3

    def mark_completed(self, result: Any = None) -> None:
        """Mark this step as completed."""
        self.status = TaskStatus.COMPLETED
        self.result = result

    def mark_failed(self, error: str) -> None:
        """Mark this step as failed."""
        self.status = TaskStatus.FAILED
        self.error = error

    def can_retry(self) -> bool:
        """Check if this step can be retried."""
        return self.retry_count < self.max_retries

    def increment_retry(self) -> None:
        """Increment the retry counter."""
        self.retry_count += 1


@dataclass
class TaskPlan:
    """Complete task plan for clinical abstraction."""

    plan_id: str
    steps: list[TaskStep] = field(default_factory=list)
    current_step_index: int = 0
    is_complete: bool = False
    extracted_data: dict[str, Any] = field(default_factory=dict)
    missing_fields: list[str] = field(default_factory=list)
    retrieval_queries: list[str] = field(default_factory=list)

    def add_step(self, step: TaskStep) -> None:
        """Add a step to the plan."""
        self.steps.append(step)

    def get_current_step(self) -> TaskStep | None:
        """Get the current step to execute."""
        if self.current_step_index < len(self.steps):
            return self.steps[self.current_step_index]
        return None

    def advance(self) -> bool:
        """Advance to the next step. Returns True if there's a next step."""
        self.current_step_index += 1
        if self.current_step_index >= len(self.steps):
            self.is_complete = True
            return False
        return True

    def get_pending_steps(self) -> list[TaskStep]:
        """Get all pending steps."""
        return [s for s in self.steps if s.status == TaskStatus.PENDING]

    def get_completed_steps(self) -> list[TaskStep]:
        """Get all completed steps."""
        return [s for s in self.steps if s.status == TaskStatus.COMPLETED]

    def get_failed_steps(self) -> list[TaskStep]:
        """Get all failed steps."""
        return [s for s in self.steps if s.status == TaskStatus.FAILED]

    def can_execute_step(self, step: TaskStep) -> bool:
        """Check if a step's dependencies are satisfied."""
        if not step.dependencies:
            return True

        completed_ids = {s.step_id for s in self.get_completed_steps()}
        return all(dep in completed_ids for dep in step.dependencies)


class AgentPlanner:
    """Plans and decomposes clinical abstraction tasks."""

    # Standard schema sections that need to be extracted
    SCHEMA_SECTIONS = [
        "demographics",
        "diagnoses",
        "medications",
        "allergies",
        "procedures",
        "lab_results",
        "vital_signs",
        "medical_history",
        "assessment_plan",
    ]

    def __init__(self):
        """Initialize the agent planner."""
        self._step_counter = 0

    def _generate_step_id(self) -> str:
        """Generate a unique step ID."""
        self._step_counter += 1
        return f"step_{self._step_counter:04d}"

    def create_initial_plan(self, clinical_note: str) -> TaskPlan:
        """
        Create an initial task plan for processing a clinical note.

        Args:
            clinical_note: The raw clinical note text

        Returns:
            TaskPlan with steps for extraction, gap analysis, and validation
        """
        import uuid

        plan = TaskPlan(plan_id=str(uuid.uuid4()))

        # Step 1: Initial extraction for each section
        extraction_step = TaskStep(
            step_id=self._generate_step_id(),
            task_type=TaskType.EXTRACTION,
            description="Extract all clinical information from the note",
            target_fields=self.SCHEMA_SECTIONS.copy(),
        )
        plan.add_step(extraction_step)

        # Step 2: Gap analysis
        gap_step = TaskStep(
            step_id=self._generate_step_id(),
            task_type=TaskType.GAP_ANALYSIS,
            description="Identify missing or incomplete fields",
            dependencies=[extraction_step.step_id],
        )
        plan.add_step(gap_step)

        # Step 3: Retrieval planning (if needed)
        retrieval_step = TaskStep(
            step_id=self._generate_step_id(),
            task_type=TaskType.RETRIEVAL,
            description="Retrieve missing information from document store",
            dependencies=[gap_step.step_id],
        )
        plan.add_step(retrieval_step)

        # Step 4: Tool invocation for normalization
        tool_step = TaskStep(
            step_id=self._generate_step_id(),
            task_type=TaskType.TOOL_INVOCATION,
            description="Normalize dates, units, and medical codes",
            dependencies=[retrieval_step.step_id],
        )
        plan.add_step(tool_step)

        # Step 5: Validation
        validation_step = TaskStep(
            step_id=self._generate_step_id(),
            task_type=TaskType.VALIDATION,
            description="Validate against JSON schema and check consistency",
            dependencies=[tool_step.step_id],
        )
        plan.add_step(validation_step)

        return plan

    def create_correction_plan(
        self,
        validation_errors: list[str],
        original_plan: TaskPlan
    ) -> TaskPlan:
        """
        Create a correction plan based on validation errors.

        Args:
            validation_errors: List of validation error messages
            original_plan: The original plan that produced errors

        Returns:
            New TaskPlan with correction steps
        """
        import uuid

        plan = TaskPlan(plan_id=str(uuid.uuid4()))
        plan.extracted_data = original_plan.extracted_data.copy()

        # Add correction step for each error type
        for i, error in enumerate(validation_errors):
            correction_step = TaskStep(
                step_id=self._generate_step_id(),
                task_type=TaskType.CORRECTION,
                description=f"Correct error: {error}",
            )
            plan.add_step(correction_step)

        # Add re-validation step
        validation_step = TaskStep(
            step_id=self._generate_step_id(),
            task_type=TaskType.VALIDATION,
            description="Re-validate corrected data",
            dependencies=[s.step_id for s in plan.steps],
        )
        plan.add_step(validation_step)

        return plan

    def update_plan_with_gaps(
        self,
        plan: TaskPlan,
        missing_fields: list[str],
        retrieval_possible: dict[str, bool]
    ) -> None:
        """
        Update plan with retrieval steps for missing fields.

        Args:
            plan: The current task plan
            missing_fields: List of missing field names
            retrieval_possible: Dict indicating if retrieval is possible for each field
        """
        plan.missing_fields = missing_fields

        # Find the retrieval step
        retrieval_step = None
        for step in plan.steps:
            if step.task_type == TaskType.RETRIEVAL:
                retrieval_step = step
                break

        if retrieval_step:
            # Update retrieval step with fields that can be retrieved
            retrieval_step.target_fields = [
                f for f in missing_fields if retrieval_possible.get(f, False)
            ]

            # Generate retrieval queries
            plan.retrieval_queries = [
                self._generate_retrieval_query(f) for f in retrieval_step.target_fields
            ]

    def _generate_retrieval_query(self, field_name: str) -> str:
        """Generate a semantic search query for a missing field."""
        query_templates = {
            "demographics.age": "patient age date of birth years old",
            "demographics.gender": "patient sex gender male female",
            "diagnoses": "diagnosis condition disease assessment impression",
            "medications": "medication prescription drug therapy treatment",
            "allergies": "allergy allergic reaction sensitivity adverse",
            "procedures": "procedure surgery operation intervention",
            "lab_results": "laboratory lab test result value",
            "vital_signs": "vital signs blood pressure heart rate temperature",
            "medical_history": "past medical history PMH surgical history",
            "assessment_plan": "assessment plan follow up disposition",
        }

        # Get the base field name (e.g., "demographics" from "demographics.age")
        base_field = field_name.split(".")[0]

        return query_templates.get(field_name, query_templates.get(base_field, field_name))

    def get_plan_summary(self, plan: TaskPlan) -> str:
        """Get a human-readable summary of the plan."""
        lines = [f"Task Plan: {plan.plan_id}", "=" * 40]

        for i, step in enumerate(plan.steps):
            status_icon = {
                TaskStatus.PENDING: "⏳",
                TaskStatus.IN_PROGRESS: "🔄",
                TaskStatus.COMPLETED: "✅",
                TaskStatus.FAILED: "❌",
                TaskStatus.SKIPPED: "⏭️",
            }.get(step.status, "?")

            lines.append(f"{i+1}. [{status_icon}] {step.description}")

            if step.target_fields:
                lines.append(f"   Target fields: {', '.join(step.target_fields)}")

            if step.error:
                lines.append(f"   Error: {step.error}")

        lines.append("=" * 40)
        lines.append(f"Progress: {len(plan.get_completed_steps())}/{len(plan.steps)} steps")

        return "\n".join(lines)
