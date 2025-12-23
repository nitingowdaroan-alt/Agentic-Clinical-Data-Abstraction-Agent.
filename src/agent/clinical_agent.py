"""Main Clinical Abstraction Agent implementation."""

import json
import logging
from typing import Any

from ..extraction import ClinicalExtractor
from ..memory import AgentMemory
from ..rag import DocumentRetriever
from ..schemas import ClinicalSummary, SchemaValidator, ValidationResult
from ..tools import ToolRegistry
from .planner import AgentPlanner, TaskPlan
from .workflow import AgentWorkflow, WorkflowResult, WorkflowState


logger = logging.getLogger(__name__)


class ClinicalAbstractionAgent:
    """
    Agentic Clinical Data Abstraction Agent.

    Autonomously processes unstructured clinical notes into validated,
    structured clinical summaries using multi-step reasoning, RAG,
    tool invocation, and schema validation.
    """

    def __init__(
        self,
        llm: Any | None = None,
        retriever: DocumentRetriever | None = None,
        memory: AgentMemory | None = None,
        tools: ToolRegistry | None = None,
        config: dict[str, Any] | None = None,
    ):
        """
        Initialize the Clinical Abstraction Agent.

        Args:
            llm: Language model for extraction and reasoning
            retriever: Document retriever for RAG
            memory: Agent memory for context tracking
            tools: Tool registry for specialized operations
            config: Additional configuration options
        """
        self.llm = llm
        self.retriever = retriever or DocumentRetriever()
        self.memory = memory or AgentMemory()
        self.tools = tools or ToolRegistry()
        self.config = config or {}

        self.planner = AgentPlanner()
        self.extractor = ClinicalExtractor(llm=llm)
        self.validator = SchemaValidator()

        # Configuration
        self.max_retrieval_attempts = self.config.get("max_retrieval_attempts", 3)
        self.confidence_threshold = self.config.get("confidence_threshold", 0.85)
        self.max_validation_retries = self.config.get("max_validation_retries", 3)

        # Initialize workflow with handlers
        self.workflow = AgentWorkflow(
            extraction_handler=self._handle_extraction,
            gap_analyzer=self._handle_gap_analysis,
            retriever=self._handle_retrieval,
            tool_processor=self._handle_tool_processing,
            validator=self._handle_validation,
        )

    async def process(self, clinical_note: str) -> dict[str, Any]:
        """
        Process a clinical note and return a structured clinical summary.

        This is the main entry point for the agent. It orchestrates the
        complete workflow from raw text to validated JSON output.

        Args:
            clinical_note: Raw unstructured clinical note text

        Returns:
            Validated clinical summary as a dictionary

        Raises:
            ValueError: If processing fails and cannot be recovered
        """
        logger.info("Starting clinical note processing")

        # Clear previous session memory
        self.memory.clear_session()

        # Store the input note in memory
        self.memory.store_document("input_note", clinical_note)

        # Execute the workflow
        result = await self.workflow.execute(clinical_note)

        if result.success and result.final_output:
            # Add metadata
            result.final_output["source_documents"] = list(
                set(self.memory.get_document_citations())
            )
            result.final_output["extraction_confidence"] = self._calculate_confidence(
                result.final_output
            )

            logger.info("Clinical note processing completed successfully")
            return result.final_output
        else:
            logger.error(f"Processing failed: {result.errors}")
            # Return partial data with explicit missing fields
            return self._create_partial_output(result)

    async def process_batch(
        self,
        clinical_notes: list[str],
        parallel: bool = False
    ) -> list[dict[str, Any]]:
        """
        Process multiple clinical notes.

        Args:
            clinical_notes: List of clinical note texts
            parallel: Whether to process in parallel

        Returns:
            List of clinical summaries
        """
        import asyncio

        if parallel:
            tasks = [self.process(note) for note in clinical_notes]
            return await asyncio.gather(*tasks, return_exceptions=True)
        else:
            results = []
            for note in clinical_notes:
                result = await self.process(note)
                results.append(result)
            return results

    async def _handle_extraction(
        self,
        clinical_note: str,
        target_fields: list[str]
    ) -> dict[str, Any]:
        """Handle the extraction phase of the workflow."""
        logger.debug(f"Extracting fields: {target_fields}")

        # Use the clinical extractor
        extracted = await self.extractor.extract(clinical_note)

        # Store extracted entities in memory
        for field, value in extracted.items():
            if value is not None:
                self.memory.store_entity(field, value)

        return extracted

    async def _handle_gap_analysis(
        self,
        extracted_data: dict[str, Any]
    ) -> tuple[list[str], dict[str, bool]]:
        """Handle the gap analysis phase of the workflow."""
        logger.debug("Analyzing gaps in extracted data")

        missing_fields = []
        retrieval_possible = {}

        # Check each required section
        schema_fields = [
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

        for field in schema_fields:
            field_data = extracted_data.get(field)

            if field_data is None:
                missing_fields.append(field)
                retrieval_possible[field] = True
            elif isinstance(field_data, dict):
                # Check for empty nested fields
                if not any(v is not None for v in field_data.values()):
                    missing_fields.append(field)
                    retrieval_possible[field] = True
            elif isinstance(field_data, list) and len(field_data) == 0:
                # Empty list is acceptable if there's truly no data
                # Check if we should try retrieval based on note content
                retrieval_possible[field] = self.retriever is not None

        # Check demographics specifically
        demographics = extracted_data.get("demographics", {})
        if isinstance(demographics, dict):
            if demographics.get("age") is None and demographics.get("date_of_birth") is None:
                missing_fields.append("demographics.age")
                retrieval_possible["demographics.age"] = True
            if demographics.get("gender") is None:
                missing_fields.append("demographics.gender")
                retrieval_possible["demographics.gender"] = True

        # Store gap analysis in memory
        self.memory.store_entity("missing_fields", missing_fields)

        return missing_fields, retrieval_possible

    async def _handle_retrieval(self, query: str) -> list[dict[str, Any]]:
        """Handle document retrieval for missing information."""
        logger.debug(f"Retrieving documents for query: {query}")

        if self.retriever is None:
            return []

        # Check if we've already retrieved for this query
        if self.memory.has_retrieved(query):
            return self.memory.get_retrieved(query)

        # Perform retrieval
        documents = await self.retriever.retrieve(
            query,
            top_k=self.config.get("retrieval_top_k", 5)
        )

        # Store in memory
        self.memory.store_retrieved(query, documents)

        # Add document citations
        for doc in documents:
            if "id" in doc:
                self.memory.add_document_citation(doc["id"])

        return documents

    async def _handle_tool_processing(
        self,
        extracted_data: dict[str, Any],
        retrieved_documents: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Handle tool processing for normalization and enrichment."""
        logger.debug("Processing with tools")

        processed_data = extracted_data.copy()

        # Normalize dates
        if "date_normalizer" in self.tools:
            processed_data = await self.tools.call(
                "date_normalizer",
                processed_data
            )

        # Convert units
        if "unit_converter" in self.tools:
            processed_data = await self.tools.call(
                "unit_converter",
                processed_data
            )

        # Map medical codes
        if "medical_code_mapper" in self.tools:
            processed_data = await self.tools.call(
                "medical_code_mapper",
                processed_data
            )

        # Deduplicate entries
        if "deduplicator" in self.tools:
            processed_data = await self.tools.call(
                "deduplicator",
                processed_data
            )

        # Merge retrieved information
        if retrieved_documents:
            processed_data = self._merge_retrieved_data(
                processed_data,
                retrieved_documents
            )

        return processed_data

    async def _handle_validation(
        self,
        extracted_data: dict[str, Any]
    ) -> dict[str, Any]:
        """Handle validation of the extracted data."""
        logger.debug("Validating extracted data")

        result = self.validator.validate(extracted_data)

        return {
            "is_valid": result.is_valid,
            "errors": result.errors,
            "warnings": result.warnings,
            "corrected_data": result.corrected_data,
        }

    def _merge_retrieved_data(
        self,
        extracted_data: dict[str, Any],
        retrieved_documents: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Merge retrieved document data into the extracted data."""
        merged = extracted_data.copy()

        for doc in retrieved_documents:
            doc_content = doc.get("content", {})
            if not isinstance(doc_content, dict):
                continue

            # Merge only fields that are missing
            for field, value in doc_content.items():
                if field in merged:
                    existing = merged[field]
                    if existing is None:
                        merged[field] = value
                    elif isinstance(existing, list) and isinstance(value, list):
                        # Merge lists, avoiding duplicates
                        for item in value:
                            if item not in existing:
                                existing.append(item)
                    elif isinstance(existing, dict) and isinstance(value, dict):
                        # Merge nested dicts
                        for k, v in value.items():
                            if k not in existing or existing[k] is None:
                                existing[k] = v

        return merged

    def _calculate_confidence(self, data: dict[str, Any]) -> float:
        """Calculate overall extraction confidence score."""
        # Count non-null fields
        total_fields = 0
        populated_fields = 0

        def count_fields(obj: Any, prefix: str = "") -> None:
            nonlocal total_fields, populated_fields

            if isinstance(obj, dict):
                for key, value in obj.items():
                    count_fields(value, f"{prefix}.{key}")
            elif isinstance(obj, list):
                total_fields += 1
                if len(obj) > 0:
                    populated_fields += 1
            else:
                total_fields += 1
                if obj is not None:
                    populated_fields += 1

        count_fields(data)

        if total_fields == 0:
            return 0.0

        return populated_fields / total_fields

    def _create_partial_output(self, result: WorkflowResult) -> dict[str, Any]:
        """Create a partial output when full processing fails."""
        partial = ClinicalSummary(
            missing_fields=list(set(
                self.memory.get_entity("missing_fields") or []
            )),
            data_quality_flags=result.errors,
        )

        # Add any data that was extracted
        if self.workflow.context and self.workflow.context.extracted_data:
            for key, value in self.workflow.context.extracted_data.items():
                if hasattr(partial, key):
                    setattr(partial, key, value)

        return partial.model_dump(mode="json")

    def get_workflow_state(self) -> WorkflowState:
        """Get the current workflow state."""
        return self.workflow.get_state()

    def get_execution_log(self) -> list[str]:
        """Get the workflow execution log."""
        return self.workflow.get_execution_log()

    def validate_output(self, output: dict[str, Any]) -> ValidationResult:
        """Validate an output against the clinical schema."""
        return self.validator.validate(output)

    def to_json(self, data: dict[str, Any], indent: int = 2) -> str:
        """Convert clinical summary to JSON string."""
        return json.dumps(data, indent=indent, default=str)

    def get_schema(self) -> str:
        """Get the JSON schema for clinical summaries."""
        return self.validator.get_schema_json()
