"""Document retriever for RAG-based clinical data augmentation."""

import logging
from typing import Any

from .document_store import DocumentStore

logger = logging.getLogger(__name__)


class DocumentRetriever:
    """
    Retrieves relevant clinical documents for augmenting extraction.
    Uses semantic search with optional metadata filtering.
    """

    def __init__(
        self,
        document_store: DocumentStore | None = None,
        embedding_model: str = "all-MiniLM-L6-v2",
        top_k: int = 5,
        score_threshold: float = 0.5,
        config: dict[str, Any] | None = None,
    ):
        """
        Initialize the document retriever.

        Args:
            document_store: DocumentStore instance
            embedding_model: Name of the sentence-transformers model
            top_k: Default number of documents to retrieve
            score_threshold: Minimum similarity score threshold
            config: Additional configuration
        """
        self.document_store = document_store or DocumentStore()
        self.embedding_model = embedding_model
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.config = config or {}

        self._encoder = None

    def _get_encoder(self):
        """Lazy initialization of the sentence encoder."""
        if self._encoder is None:
            try:
                from sentence_transformers import SentenceTransformer

                self._encoder = SentenceTransformer(self.embedding_model)
            except ImportError:
                logger.warning(
                    "sentence-transformers not installed, "
                    "using fallback keyword search"
                )
                self._encoder = None

        return self._encoder

    async def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        patient_id: str | None = None,
        document_types: list[str] | None = None,
        date_range: tuple[str, str] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve relevant documents for a query.

        Args:
            query: Semantic search query
            top_k: Number of documents to retrieve
            patient_id: Optional patient ID filter
            document_types: Optional list of document types to include
            date_range: Optional (start_date, end_date) tuple

        Returns:
            List of relevant documents with content and metadata
        """
        top_k = top_k or self.top_k

        # Build metadata filter
        filter_metadata = self._build_filter(
            patient_id, document_types, date_range
        )

        # Perform search
        results = self.document_store.search(
            query=query,
            top_k=top_k * 2,  # Over-fetch for filtering
            filter_metadata=filter_metadata,
        )

        # Post-process and filter results
        filtered_results = []
        for doc in results:
            # Apply score threshold
            score = 1 - doc.get("distance", 0) if doc.get("distance") else doc.get("score", 0.5)
            if score >= self.score_threshold:
                doc["relevance_score"] = score
                filtered_results.append(doc)

        # Sort by relevance and limit
        filtered_results.sort(
            key=lambda x: x.get("relevance_score", 0),
            reverse=True
        )

        logger.debug(
            f"Retrieved {len(filtered_results[:top_k])} documents for query: {query[:50]}..."
        )

        return filtered_results[:top_k]

    async def retrieve_for_fields(
        self,
        missing_fields: list[str],
        patient_id: str | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """
        Retrieve documents for specific missing fields.

        Args:
            missing_fields: List of missing field names
            patient_id: Optional patient ID filter

        Returns:
            Dict mapping field names to retrieved documents
        """
        results = {}

        for field in missing_fields:
            query = self._field_to_query(field)
            docs = await self.retrieve(
                query=query,
                patient_id=patient_id,
                top_k=3,
            )
            results[field] = docs

        return results

    def _field_to_query(self, field: str) -> str:
        """Convert a field name to a semantic search query."""
        query_templates = {
            "demographics.age": "patient age years old date of birth",
            "demographics.gender": "patient gender sex male female",
            "demographics.date_of_birth": "date of birth DOB birthday",
            "diagnoses": "diagnosis diagnoses condition disease problem assessment",
            "medications": "medication medications drug prescription therapy treatment",
            "allergies": "allergy allergies allergic reaction sensitivity adverse",
            "procedures": "procedure surgery operation intervention",
            "lab_results": "laboratory lab test result value panel",
            "vital_signs": "vital signs blood pressure heart rate temperature pulse",
            "medical_history.past_medical_history": (
                "past medical history PMH medical conditions"
            ),
            "medical_history.past_surgical_history": (
                "past surgical history PSH surgery operations"
            ),
            "medical_history.family_history": "family history hereditary genetic",
            "medical_history.social_history": "social history occupation smoking alcohol",
            "assessment_plan": "assessment plan clinical impression treatment",
        }

        # Check exact match
        if field in query_templates:
            return query_templates[field]

        # Check base field (e.g., "diagnoses" for "diagnoses[0].name")
        base_field = field.split("[")[0].split(".")[0]
        if base_field in query_templates:
            return query_templates[base_field]

        # Default: convert field name to query
        return field.replace(".", " ").replace("_", " ")

    def _build_filter(
        self,
        patient_id: str | None,
        document_types: list[str] | None,
        date_range: tuple[str, str] | None,
    ) -> dict[str, Any] | None:
        """Build metadata filter for ChromaDB query."""
        filters = []

        if patient_id:
            filters.append({"patient_id": {"$eq": patient_id}})

        if document_types:
            filters.append({"document_type": {"$in": document_types}})

        if date_range:
            start_date, end_date = date_range
            filters.append({"document_date": {"$gte": start_date}})
            filters.append({"document_date": {"$lte": end_date}})

        if not filters:
            return None

        if len(filters) == 1:
            return filters[0]

        return {"$and": filters}

    def add_document(
        self,
        content: str,
        patient_id: str | None = None,
        document_type: str | None = None,
        document_date: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """
        Add a clinical document to the store.

        Args:
            content: Document text content
            patient_id: Patient identifier
            document_type: Type of document (progress_note, lab_report, etc.)
            document_date: Date of the document
            metadata: Additional metadata

        Returns:
            Document ID
        """
        doc_metadata = metadata or {}
        if patient_id:
            doc_metadata["patient_id"] = patient_id
        if document_type:
            doc_metadata["document_type"] = document_type
        if document_date:
            doc_metadata["document_date"] = document_date

        return self.document_store.add_document(
            content=content,
            metadata=doc_metadata,
        )

    def load_documents_from_directory(
        self,
        directory: str,
        patient_id: str | None = None,
    ) -> int:
        """
        Load documents from a directory.

        Args:
            directory: Path to directory containing text files
            patient_id: Optional patient ID to assign to all documents

        Returns:
            Number of documents loaded
        """
        import os

        count = 0
        for filename in os.listdir(directory):
            filepath = os.path.join(directory, filename)
            if os.path.isfile(filepath):
                with open(filepath, "r") as f:
                    content = f.read()

                # Infer document type from filename
                doc_type = None
                if "progress" in filename.lower():
                    doc_type = "progress_note"
                elif "lab" in filename.lower():
                    doc_type = "lab_report"
                elif "discharge" in filename.lower():
                    doc_type = "discharge_summary"
                elif "history" in filename.lower():
                    doc_type = "history_physical"

                self.add_document(
                    content=content,
                    patient_id=patient_id,
                    document_type=doc_type,
                    metadata={"source_file": filename},
                )
                count += 1

        logger.info(f"Loaded {count} documents from {directory}")
        return count

    async def get_context_for_extraction(
        self,
        clinical_note: str,
        patient_id: str | None = None,
    ) -> str:
        """
        Get additional context for extraction from related documents.

        Args:
            clinical_note: The primary clinical note being processed
            patient_id: Optional patient ID for filtering

        Returns:
            Concatenated context from relevant documents
        """
        # Use the clinical note itself as query to find related documents
        related_docs = await self.retrieve(
            query=clinical_note[:500],  # Use first 500 chars as query
            patient_id=patient_id,
            top_k=3,
        )

        if not related_docs:
            return ""

        context_parts = []
        for i, doc in enumerate(related_docs):
            doc_type = doc.get("metadata", {}).get("document_type", "document")
            context_parts.append(
                f"--- Related {doc_type} {i+1} ---\n{doc['content']}"
            )

        return "\n\n".join(context_parts)
