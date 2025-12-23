"""Agent memory management for tracking context and avoiding redundant operations."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class MemoryEntry:
    """A single memory entry."""
    key: str
    value: Any
    entry_type: str
    timestamp: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)


class AgentMemory:
    """
    Manages short-term memory for the clinical abstraction agent.

    Tracks:
    - Retrieved documents
    - Resolved entities
    - Previously validated fields
    - Document citations
    """

    def __init__(self, max_entries: int = 1000):
        """
        Initialize agent memory.

        Args:
            max_entries: Maximum number of entries to store
        """
        self.max_entries = max_entries

        # Storage for different memory types
        self._documents: dict[str, str] = {}
        self._entities: dict[str, Any] = {}
        self._retrieved: dict[str, list[dict[str, Any]]] = {}
        self._validated: dict[str, bool] = {}
        self._citations: list[str] = []
        self._conversation: list[dict[str, str]] = []
        self._entries: list[MemoryEntry] = []

    def store_document(self, doc_id: str, content: str) -> None:
        """
        Store a document in memory.

        Args:
            doc_id: Document identifier
            content: Document content
        """
        self._documents[doc_id] = content
        self._add_entry(doc_id, content, "document")

    def get_document(self, doc_id: str) -> str | None:
        """Get a stored document."""
        return self._documents.get(doc_id)

    def store_entity(self, entity_name: str, value: Any) -> None:
        """
        Store a resolved entity.

        Args:
            entity_name: Entity name/field path
            value: Entity value
        """
        self._entities[entity_name] = value
        self._add_entry(entity_name, value, "entity")

    def get_entity(self, entity_name: str) -> Any:
        """Get a stored entity."""
        return self._entities.get(entity_name)

    def get_all_entities(self) -> dict[str, Any]:
        """Get all stored entities."""
        return self._entities.copy()

    def store_retrieved(
        self,
        query: str,
        documents: list[dict[str, Any]]
    ) -> None:
        """
        Store retrieved documents for a query.

        Args:
            query: The retrieval query
            documents: Retrieved documents
        """
        self._retrieved[query] = documents
        self._add_entry(query, documents, "retrieval")

    def get_retrieved(self, query: str) -> list[dict[str, Any]]:
        """Get retrieved documents for a query."""
        return self._retrieved.get(query, [])

    def has_retrieved(self, query: str) -> bool:
        """Check if a query has already been executed."""
        return query in self._retrieved

    def mark_validated(self, field_path: str, is_valid: bool) -> None:
        """
        Mark a field as validated.

        Args:
            field_path: Field path (e.g., "diagnoses[0].name")
            is_valid: Validation result
        """
        self._validated[field_path] = is_valid
        self._add_entry(field_path, is_valid, "validation")

    def is_validated(self, field_path: str) -> bool | None:
        """Check if a field has been validated."""
        return self._validated.get(field_path)

    def get_validated_fields(self) -> dict[str, bool]:
        """Get all validated fields."""
        return self._validated.copy()

    def add_document_citation(self, doc_id: str) -> None:
        """Add a document citation."""
        if doc_id not in self._citations:
            self._citations.append(doc_id)

    def get_document_citations(self) -> list[str]:
        """Get all document citations."""
        return self._citations.copy()

    def add_conversation_turn(
        self,
        role: str,
        content: str
    ) -> None:
        """
        Add a conversation turn.

        Args:
            role: 'user' or 'assistant'
            content: Message content
        """
        self._conversation.append({
            "role": role,
            "content": content,
            "timestamp": datetime.utcnow().isoformat(),
        })

    def get_conversation_history(
        self,
        limit: int | None = None
    ) -> list[dict[str, str]]:
        """Get conversation history."""
        if limit:
            return self._conversation[-limit:]
        return self._conversation.copy()

    def _add_entry(
        self,
        key: str,
        value: Any,
        entry_type: str
    ) -> None:
        """Add a generic memory entry."""
        entry = MemoryEntry(
            key=key,
            value=value,
            entry_type=entry_type,
        )
        self._entries.append(entry)

        # Enforce max entries
        if len(self._entries) > self.max_entries:
            self._entries = self._entries[-self.max_entries:]

    def get_entries_by_type(self, entry_type: str) -> list[MemoryEntry]:
        """Get all entries of a specific type."""
        return [e for e in self._entries if e.entry_type == entry_type]

    def get_recent_entries(self, count: int = 10) -> list[MemoryEntry]:
        """Get the most recent entries."""
        return self._entries[-count:]

    def clear_session(self) -> None:
        """Clear session-specific memory but keep persistent data."""
        self._documents.clear()
        self._entities.clear()
        self._retrieved.clear()
        self._validated.clear()
        self._citations.clear()
        self._entries.clear()
        # Keep conversation history

    def clear_all(self) -> None:
        """Clear all memory."""
        self._documents.clear()
        self._entities.clear()
        self._retrieved.clear()
        self._validated.clear()
        self._citations.clear()
        self._conversation.clear()
        self._entries.clear()

    def get_summary(self) -> dict[str, Any]:
        """Get a summary of memory contents."""
        return {
            "documents": len(self._documents),
            "entities": len(self._entities),
            "retrieved_queries": len(self._retrieved),
            "validated_fields": len(self._validated),
            "citations": len(self._citations),
            "conversation_turns": len(self._conversation),
            "total_entries": len(self._entries),
        }

    def search_entities(self, pattern: str) -> dict[str, Any]:
        """
        Search entities by key pattern.

        Args:
            pattern: Key pattern to match

        Returns:
            Matching entities
        """
        import re
        regex = re.compile(pattern, re.IGNORECASE)
        return {
            k: v for k, v in self._entities.items()
            if regex.search(k)
        }

    def get_context_for_extraction(self) -> dict[str, Any]:
        """
        Get relevant context for extraction.

        Returns:
            Context dictionary for LLM
        """
        return {
            "previous_entities": self.get_all_entities(),
            "citations": self.get_document_citations(),
            "validated_fields": self.get_validated_fields(),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize memory to dictionary."""
        return {
            "documents": self._documents,
            "entities": self._entities,
            "retrieved": self._retrieved,
            "validated": self._validated,
            "citations": self._citations,
            "conversation": self._conversation,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AgentMemory":
        """Deserialize memory from dictionary."""
        memory = cls()
        memory._documents = data.get("documents", {})
        memory._entities = data.get("entities", {})
        memory._retrieved = data.get("retrieved", {})
        memory._validated = data.get("validated", {})
        memory._citations = data.get("citations", [])
        memory._conversation = data.get("conversation", [])
        return memory
