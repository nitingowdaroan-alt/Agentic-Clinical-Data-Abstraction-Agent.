"""Workflow orchestration for the clinical abstraction agent."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from .planner import TaskPlan, TaskStep, TaskStatus, TaskType


class WorkflowState(str, Enum):
    """Current state of the agent workflow."""
    INITIALIZING = "initializing"
    PLANNING = "planning"
    EXTRACTING = "extracting"
    ANALYZING_GAPS = "analyzing_gaps"
    RETRIEVING = "retrieving"
    PROCESSING_TOOLS = "processing_tools"
    VALIDATING = "validating"
    CORRECTING = "correcting"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class WorkflowContext:
    """Context information passed through the workflow."""

    clinical_note: str
    current_plan: TaskPlan | None = None
    extracted_data: dict[str, Any] = field(default_factory=dict)
    retrieved_documents: list[dict[str, Any]] = field(default_factory=list)
    validation_errors: list[str] = field(default_factory=list)
    validation_warnings: list[str] = field(default_factory=list)
    correction_attempts: int = 0
    max_correction_attempts: int = 3
    confidence_scores: dict[str, float] = field(default_factory=dict)
    document_citations: list[str] = field(default_factory=list)


@dataclass
class WorkflowResult:
    """Result of workflow execution."""

    success: bool
    final_output: dict[str, Any] | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    execution_log: list[str] = field(default_factory=list)
    steps_executed: int = 0
    retrieval_count: int = 0


class AgentWorkflow:
    """Orchestrates the multi-step agentic workflow for clinical abstraction."""

    def __init__(
        self,
        extraction_handler: Callable | None = None,
        gap_analyzer: Callable | None = None,
        retriever: Callable | None = None,
        tool_processor: Callable | None = None,
        validator: Callable | None = None,
    ):
        """
        Initialize the workflow with handlers for each step.

        Args:
            extraction_handler: Function to extract clinical data
            gap_analyzer: Function to analyze missing information
            retriever: Function to retrieve documents via RAG
            tool_processor: Function to process with tools
            validator: Function to validate output
        """
        self.extraction_handler = extraction_handler
        self.gap_analyzer = gap_analyzer
        self.retriever = retriever
        self.tool_processor = tool_processor
        self.validator = validator

        self.state = WorkflowState.INITIALIZING
        self.context: WorkflowContext | None = None
        self.execution_log: list[str] = []

    def _log(self, message: str) -> None:
        """Add a message to the execution log."""
        self.execution_log.append(f"[{self.state.value}] {message}")

    def _transition_state(self, new_state: WorkflowState) -> None:
        """Transition to a new workflow state."""
        old_state = self.state
        self.state = new_state
        self._log(f"State transition: {old_state.value} -> {new_state.value}")

    async def execute(self, clinical_note: str) -> WorkflowResult:
        """
        Execute the complete clinical abstraction workflow.

        Args:
            clinical_note: The raw clinical note to process

        Returns:
            WorkflowResult with the final output or errors
        """
        self.context = WorkflowContext(clinical_note=clinical_note)
        self.execution_log = []
        result = WorkflowResult(success=False)

        try:
            # Phase 1: Planning
            self._transition_state(WorkflowState.PLANNING)
            await self._execute_planning()

            # Phase 2: Extraction
            self._transition_state(WorkflowState.EXTRACTING)
            await self._execute_extraction()

            # Phase 3: Gap Analysis
            self._transition_state(WorkflowState.ANALYZING_GAPS)
            await self._execute_gap_analysis()

            # Phase 4: Retrieval (if needed)
            if self.context.current_plan and self.context.current_plan.retrieval_queries:
                self._transition_state(WorkflowState.RETRIEVING)
                await self._execute_retrieval()

            # Phase 5: Tool Processing
            self._transition_state(WorkflowState.PROCESSING_TOOLS)
            await self._execute_tool_processing()

            # Phase 6: Validation Loop
            self._transition_state(WorkflowState.VALIDATING)
            validation_passed = await self._execute_validation_loop()

            if validation_passed:
                self._transition_state(WorkflowState.COMPLETED)
                result.success = True
                result.final_output = self.context.extracted_data
            else:
                self._transition_state(WorkflowState.FAILED)
                result.errors = self.context.validation_errors

            result.warnings = self.context.validation_warnings
            result.execution_log = self.execution_log
            result.steps_executed = (
                len(self.context.current_plan.get_completed_steps())
                if self.context.current_plan
                else 0
            )
            result.retrieval_count = len(self.context.retrieved_documents)

        except Exception as e:
            self._transition_state(WorkflowState.FAILED)
            result.errors.append(f"Workflow execution failed: {str(e)}")
            result.execution_log = self.execution_log

        return result

    async def _execute_planning(self) -> None:
        """Execute the planning phase."""
        from .planner import AgentPlanner

        planner = AgentPlanner()
        self.context.current_plan = planner.create_initial_plan(
            self.context.clinical_note
        )
        self._log(f"Created plan with {len(self.context.current_plan.steps)} steps")

    async def _execute_extraction(self) -> None:
        """Execute the extraction phase."""
        if not self.context.current_plan:
            raise ValueError("No plan available for extraction")

        # Find and execute extraction step
        for step in self.context.current_plan.steps:
            if step.task_type == TaskType.EXTRACTION:
                step.status = TaskStatus.IN_PROGRESS

                try:
                    if self.extraction_handler:
                        result = await self.extraction_handler(
                            self.context.clinical_note,
                            step.target_fields
                        )
                        self.context.extracted_data.update(result)
                        step.mark_completed(result)
                        self._log(f"Extraction completed for {len(step.target_fields)} fields")
                    else:
                        step.mark_completed({})
                        self._log("No extraction handler configured, skipping extraction")
                except Exception as e:
                    step.mark_failed(str(e))
                    self._log(f"Extraction failed: {str(e)}")
                    raise

    async def _execute_gap_analysis(self) -> None:
        """Execute the gap analysis phase."""
        if not self.context.current_plan:
            raise ValueError("No plan available for gap analysis")

        # Find and execute gap analysis step
        for step in self.context.current_plan.steps:
            if step.task_type == TaskType.GAP_ANALYSIS:
                step.status = TaskStatus.IN_PROGRESS

                try:
                    if self.gap_analyzer:
                        missing_fields, retrieval_possible = await self.gap_analyzer(
                            self.context.extracted_data
                        )

                        from .planner import AgentPlanner
                        planner = AgentPlanner()
                        planner.update_plan_with_gaps(
                            self.context.current_plan,
                            missing_fields,
                            retrieval_possible
                        )

                        step.mark_completed({
                            "missing_fields": missing_fields,
                            "retrieval_possible": retrieval_possible
                        })
                        self._log(f"Gap analysis found {len(missing_fields)} missing fields")
                    else:
                        step.mark_completed({})
                        self._log("No gap analyzer configured, skipping gap analysis")
                except Exception as e:
                    step.mark_failed(str(e))
                    self._log(f"Gap analysis failed: {str(e)}")
                    raise

    async def _execute_retrieval(self) -> None:
        """Execute the retrieval phase."""
        if not self.context.current_plan:
            raise ValueError("No plan available for retrieval")

        # Find and execute retrieval step
        for step in self.context.current_plan.steps:
            if step.task_type == TaskType.RETRIEVAL:
                step.status = TaskStatus.IN_PROGRESS

                try:
                    if self.retriever:
                        for query in self.context.current_plan.retrieval_queries:
                            docs = await self.retriever(query)
                            self.context.retrieved_documents.extend(docs)
                            self.context.document_citations.extend(
                                [d.get("id", "unknown") for d in docs]
                            )

                        step.mark_completed({
                            "documents_retrieved": len(self.context.retrieved_documents)
                        })
                        self._log(
                            f"Retrieved {len(self.context.retrieved_documents)} documents"
                        )
                    else:
                        step.mark_completed({})
                        self._log("No retriever configured, skipping retrieval")
                except Exception as e:
                    step.mark_failed(str(e))
                    self._log(f"Retrieval failed: {str(e)}")
                    # Don't raise - retrieval failures shouldn't stop the workflow

    async def _execute_tool_processing(self) -> None:
        """Execute the tool processing phase."""
        if not self.context.current_plan:
            raise ValueError("No plan available for tool processing")

        # Find and execute tool processing step
        for step in self.context.current_plan.steps:
            if step.task_type == TaskType.TOOL_INVOCATION:
                step.status = TaskStatus.IN_PROGRESS

                try:
                    if self.tool_processor:
                        processed_data = await self.tool_processor(
                            self.context.extracted_data,
                            self.context.retrieved_documents
                        )
                        self.context.extracted_data.update(processed_data)
                        step.mark_completed(processed_data)
                        self._log("Tool processing completed")
                    else:
                        step.mark_completed({})
                        self._log("No tool processor configured, skipping tool processing")
                except Exception as e:
                    step.mark_failed(str(e))
                    self._log(f"Tool processing failed: {str(e)}")
                    # Don't raise - tool failures shouldn't stop the workflow

    async def _execute_validation_loop(self) -> bool:
        """
        Execute the validation loop with correction attempts.

        Returns:
            True if validation passed, False otherwise
        """
        if not self.context.current_plan:
            raise ValueError("No plan available for validation")

        while self.context.correction_attempts < self.context.max_correction_attempts:
            # Find and execute validation step
            for step in self.context.current_plan.steps:
                if (
                    step.task_type == TaskType.VALIDATION
                    and step.status != TaskStatus.COMPLETED
                ):
                    step.status = TaskStatus.IN_PROGRESS

                    try:
                        if self.validator:
                            validation_result = await self.validator(
                                self.context.extracted_data
                            )

                            if validation_result.get("is_valid", False):
                                step.mark_completed(validation_result)
                                self._log("Validation passed")
                                return True
                            else:
                                self.context.validation_errors = validation_result.get(
                                    "errors", []
                                )
                                self.context.validation_warnings = validation_result.get(
                                    "warnings", []
                                )

                                self._log(
                                    f"Validation failed with {len(self.context.validation_errors)} errors"
                                )

                                # Attempt correction
                                self._transition_state(WorkflowState.CORRECTING)
                                self.context.correction_attempts += 1

                                # Mark validation as needing re-run
                                step.status = TaskStatus.PENDING
                        else:
                            step.mark_completed({"is_valid": True})
                            self._log("No validator configured, assuming valid")
                            return True

                    except Exception as e:
                        step.mark_failed(str(e))
                        self._log(f"Validation failed: {str(e)}")
                        return False

        self._log(
            f"Validation failed after {self.context.correction_attempts} correction attempts"
        )
        return False

    def get_state(self) -> WorkflowState:
        """Get the current workflow state."""
        return self.state

    def get_context(self) -> WorkflowContext | None:
        """Get the current workflow context."""
        return self.context

    def get_execution_log(self) -> list[str]:
        """Get the execution log."""
        return self.execution_log
