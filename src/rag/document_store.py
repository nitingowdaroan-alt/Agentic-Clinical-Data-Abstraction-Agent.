"""Document store for clinical documents using ChromaDB."""

import json
import logging
import uuid
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)


class DocumentStore:
    """
    Vector store for clinical documents using ChromaDB.
    Supports semantic search and metadata filtering.
    """

    def __init__(
        self,
        collection_name: str = "clinical_documents",
        persist_directory: str | None = None,
        embedding_function: Any | None = None,
    ):
        """
        Initialize the document store.

        Args:
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory to persist the database
            embedding_function: Custom embedding function
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self._client = None
        self._collection = None
        self._embedding_function = embedding_function

    def _get_client(self):
        """Lazy initialization of ChromaDB client."""
        if self._client is None:
            try:
                import chromadb
                from chromadb.config import Settings

                if self.persist_directory:
                    self._client = chromadb.PersistentClient(
                        path=self.persist_directory,
                        settings=Settings(anonymized_telemetry=False),
                    )
                else:
                    self._client = chromadb.Client(
                        Settings(anonymized_telemetry=False)
                    )
            except ImportError:
                logger.warning("ChromaDB not installed, using in-memory store")
                self._client = InMemoryDocumentStore()

        return self._client

    def _get_collection(self):
        """Get or create the document collection."""
        if self._collection is None:
            client = self._get_client()

            if isinstance(client, InMemoryDocumentStore):
                self._collection = client
            else:
                self._collection = client.get_or_create_collection(
                    name=self.collection_name,
                    embedding_function=self._embedding_function,
                    metadata={"hnsw:space": "cosine"},
                )

        return self._collection

    def add_document(
        self,
        content: str,
        metadata: dict[str, Any] | None = None,
        document_id: str | None = None,
    ) -> str:
        """
        Add a document to the store.

        Args:
            content: Document text content
            metadata: Optional metadata dict
            document_id: Optional document ID (generated if not provided)

        Returns:
            Document ID
        """
        collection = self._get_collection()

        if document_id is None:
            document_id = str(uuid.uuid4())

        metadata = metadata or {}
        metadata["created_at"] = datetime.utcnow().isoformat()

        if isinstance(collection, InMemoryDocumentStore):
            collection.add(document_id, content, metadata)
        else:
            collection.add(
                documents=[content],
                metadatas=[metadata],
                ids=[document_id],
            )

        logger.debug(f"Added document {document_id}")
        return document_id

    def add_documents(
        self,
        documents: list[dict[str, Any]],
    ) -> list[str]:
        """
        Add multiple documents to the store.

        Args:
            documents: List of dicts with 'content', optional 'metadata' and 'id'

        Returns:
            List of document IDs
        """
        ids = []
        for doc in documents:
            doc_id = self.add_document(
                content=doc["content"],
                metadata=doc.get("metadata"),
                document_id=doc.get("id"),
            )
            ids.append(doc_id)
        return ids

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Search for documents similar to the query.

        Args:
            query: Search query
            top_k: Number of results to return
            filter_metadata: Optional metadata filter

        Returns:
            List of matching documents with scores
        """
        collection = self._get_collection()

        if isinstance(collection, InMemoryDocumentStore):
            return collection.search(query, top_k)

        results = collection.query(
            query_texts=[query],
            n_results=top_k,
            where=filter_metadata,
        )

        documents = []
        if results and results.get("documents"):
            for i, doc in enumerate(results["documents"][0]):
                documents.append({
                    "id": results["ids"][0][i] if results.get("ids") else None,
                    "content": doc,
                    "metadata": (
                        results["metadatas"][0][i] if results.get("metadatas") else {}
                    ),
                    "distance": (
                        results["distances"][0][i] if results.get("distances") else None
                    ),
                })

        return documents

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        """
        Get a document by ID.

        Args:
            document_id: Document ID

        Returns:
            Document dict or None
        """
        collection = self._get_collection()

        if isinstance(collection, InMemoryDocumentStore):
            return collection.get(document_id)

        results = collection.get(ids=[document_id])

        if results and results.get("documents"):
            return {
                "id": document_id,
                "content": results["documents"][0],
                "metadata": results["metadatas"][0] if results.get("metadatas") else {},
            }

        return None

    def delete_document(self, document_id: str) -> bool:
        """
        Delete a document by ID.

        Args:
            document_id: Document ID

        Returns:
            True if deleted, False otherwise
        """
        collection = self._get_collection()

        if isinstance(collection, InMemoryDocumentStore):
            return collection.delete(document_id)

        try:
            collection.delete(ids=[document_id])
            return True
        except Exception as e:
            logger.error(f"Failed to delete document {document_id}: {e}")
            return False

    def count(self) -> int:
        """Get the number of documents in the store."""
        collection = self._get_collection()

        if isinstance(collection, InMemoryDocumentStore):
            return collection.count()

        return collection.count()

    def clear(self) -> None:
        """Clear all documents from the store."""
        client = self._get_client()

        if isinstance(client, InMemoryDocumentStore):
            client.clear()
        else:
            try:
                client.delete_collection(self.collection_name)
                self._collection = None
            except Exception:
                pass


class InMemoryDocumentStore:
    """Simple in-memory document store fallback."""

    def __init__(self):
        self._documents: dict[str, dict[str, Any]] = {}

    def add(self, doc_id: str, content: str, metadata: dict[str, Any]) -> None:
        self._documents[doc_id] = {
            "content": content,
            "metadata": metadata,
        }

    def get(self, doc_id: str) -> dict[str, Any] | None:
        doc = self._documents.get(doc_id)
        if doc:
            return {"id": doc_id, **doc}
        return None

    def delete(self, doc_id: str) -> bool:
        if doc_id in self._documents:
            del self._documents[doc_id]
            return True
        return False

    def search(self, query: str, top_k: int) -> list[dict[str, Any]]:
        """Simple keyword search fallback."""
        results = []
        query_lower = query.lower()
        query_words = set(query_lower.split())

        for doc_id, doc in self._documents.items():
            content_lower = doc["content"].lower()
            # Simple scoring based on word overlap
            content_words = set(content_lower.split())
            overlap = len(query_words & content_words)
            if overlap > 0:
                results.append({
                    "id": doc_id,
                    "content": doc["content"],
                    "metadata": doc["metadata"],
                    "score": overlap / len(query_words),
                })

        # Sort by score descending
        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def count(self) -> int:
        return len(self._documents)

    def clear(self) -> None:
        self._documents.clear()
