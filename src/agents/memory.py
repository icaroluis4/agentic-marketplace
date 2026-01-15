"""
Memory system using ChromaDB for semantic retrieval.

Implements a vector-based memory system where agents can store and retrieve
memories based on semantic similarity, without hardcoded importance scores.
"""

import hashlib
from datetime import datetime
from typing import Optional

import chromadb
from chromadb.config import Settings
from pydantic import BaseModel, Field


class Memory(BaseModel):
    """A single memory entry."""
    
    id: str
    agent_id: str
    content: str
    memory_type: str = "observation"  # observation, transaction, negotiation, reflection
    step_created: int = 0
    timestamp: datetime = Field(default_factory=datetime.now)
    metadata: dict = Field(default_factory=dict)


class AgentMemory:
    """
    ChromaDB-based memory system for agents.
    
    Uses pure semantic similarity for retrieval - no hardcoded importance scores.
    Memories are retrieved based on context relevance, not pre-determined weights.
    """
    
    def __init__(
        self,
        agent_id: str,
        agent_name: str,
        persist_directory: Optional[str] = None,
    ):
        """
        Initialize memory for an agent.
        
        Args:
            agent_id: Unique identifier for the agent
            agent_name: Human-readable name (for logging)
            persist_directory: Optional path to persist ChromaDB data
        """
        self.agent_id = agent_id
        self.agent_name = agent_name
        
        # Initialize ChromaDB client
        if persist_directory:
            self.client = chromadb.PersistentClient(
                path=persist_directory,
                settings=Settings(anonymized_telemetry=False)
            )
        else:
            self.client = chromadb.Client(
                settings=Settings(anonymized_telemetry=False)
            )
        
        # Create or get collection for this agent
        # Each agent has their own collection for isolation
        self.collection = self.client.get_or_create_collection(
            name=f"agent_{agent_id}_memories",
            metadata={"agent_name": agent_name}
        )
    
    def _generate_id(self, content: str) -> str:
        """Generate a unique ID for a memory based on content hash."""
        hash_input = f"{self.agent_id}:{content}:{datetime.now().isoformat()}"
        return hashlib.sha256(hash_input.encode()).hexdigest()[:16]
    
    def add(
        self,
        content: str,
        memory_type: str = "observation",
        step: int = 0,
        metadata: Optional[dict] = None,
    ) -> str:
        """
        Add a new memory.
        
        Args:
            content: The memory content (will be embedded for retrieval)
            memory_type: Type of memory (observation, transaction, negotiation, reflection)
            step: Simulation step when memory was created
            metadata: Additional metadata (counterparty, product, price, etc.)
        
        Returns:
            The generated memory ID
        """
        memory_id = self._generate_id(content)
        
        # Build metadata for filtering
        doc_metadata = {
            "agent_id": self.agent_id,
            "memory_type": memory_type,
            "step_created": step,
            "timestamp": datetime.now().isoformat(),
        }
        
        if metadata:
            # Flatten metadata for ChromaDB (only supports primitive types)
            for key, value in metadata.items():
                if isinstance(value, (str, int, float, bool)):
                    doc_metadata[key] = value
        
        # Add to ChromaDB - embedding is generated automatically
        self.collection.add(
            documents=[content],
            metadatas=[doc_metadata],
            ids=[memory_id]
        )
        
        return memory_id
    
    def add_batch(self, memories: list[dict]) -> list[str]:
        """
        Add multiple memories at once (more efficient than individual adds).
        
        Args:
            memories: List of dicts with keys: content, memory_type, step, metadata
        
        Returns:
            List of generated memory IDs
        """
        if not memories:
            return []
        
        ids = []
        documents = []
        metadatas = []
        
        for mem in memories:
            content = mem.get("content", "")
            memory_id = self._generate_id(content)
            ids.append(memory_id)
            documents.append(content)
            
            doc_metadata = {
                "agent_id": self.agent_id,
                "memory_type": mem.get("memory_type", "observation"),
                "step_created": mem.get("step", 0),
                "timestamp": datetime.now().isoformat(),
            }
            
            if mem.get("metadata"):
                for key, value in mem["metadata"].items():
                    if isinstance(value, (str, int, float, bool)):
                        doc_metadata[key] = value
            
            metadatas.append(doc_metadata)
        
        self.collection.add(
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )
        
        return ids
    
    def retrieve(
        self,
        query: str,
        n_results: int = 5,
        memory_type: Optional[str] = None,
        min_step: Optional[int] = None,
    ) -> list[dict]:
        """
        Retrieve memories based on semantic similarity to query.
        
        No importance scores or recency decay - pure semantic similarity.
        The context (query) determines what's relevant, not pre-set weights.
        
        Args:
            query: The query to search for (will be embedded)
            n_results: Maximum number of results to return
            memory_type: Optional filter by memory type
            min_step: Optional filter to only get memories from this step onwards
        
        Returns:
            List of memory dicts with content, metadata, and similarity score
        """
        # Build filter
        where_filter = None
        if memory_type or min_step is not None:
            conditions = []
            if memory_type:
                conditions.append({"memory_type": memory_type})
            if min_step is not None:
                conditions.append({"step_created": {"$gte": min_step}})
            
            if len(conditions) == 1:
                where_filter = conditions[0]
            else:
                where_filter = {"$and": conditions}
        
        # Query ChromaDB
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )
        
        # Format results
        memories = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                # ChromaDB returns L2 distance, convert to similarity score
                # Lower distance = higher similarity
                distance = results["distances"][0][i] if results["distances"] else 0
                similarity = 1 / (1 + distance)  # Convert to 0-1 range
                
                memories.append({
                    "content": doc,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "similarity": similarity,
                    "id": results["ids"][0][i] if results["ids"] else None,
                })
        
        return memories
    
    def retrieve_recent(self, n_results: int = 10) -> list[dict]:
        """
        Retrieve most recent memories (by step).
        
        Args:
            n_results: Maximum number of results
        
        Returns:
            List of recent memories
        """
        # Get all memories and sort by step (ChromaDB doesn't support ORDER BY)
        all_memories = self.collection.get(
            include=["documents", "metadatas"]
        )
        
        if not all_memories["documents"]:
            return []
        
        # Combine and sort
        memories = []
        for i, doc in enumerate(all_memories["documents"]):
            metadata = all_memories["metadatas"][i] if all_memories["metadatas"] else {}
            memories.append({
                "content": doc,
                "metadata": metadata,
                "id": all_memories["ids"][i],
                "step": metadata.get("step_created", 0)
            })
        
        # Sort by step descending
        memories.sort(key=lambda x: x["step"], reverse=True)
        
        return memories[:n_results]
    
    def retrieve_by_type(self, memory_type: str, n_results: int = 10) -> list[dict]:
        """
        Retrieve memories of a specific type.
        
        Args:
            memory_type: Type to filter by
            n_results: Maximum number of results
        
        Returns:
            List of memories of that type
        """
        results = self.collection.get(
            where={"memory_type": memory_type},
            include=["documents", "metadatas"],
            limit=n_results
        )
        
        memories = []
        if results["documents"]:
            for i, doc in enumerate(results["documents"]):
                memories.append({
                    "content": doc,
                    "metadata": results["metadatas"][i] if results["metadatas"] else {},
                    "id": results["ids"][i],
                })
        
        return memories
    
    def get_transaction_history(self) -> list[dict]:
        """Get all transaction memories for this agent."""
        return self.retrieve_by_type("transaction", n_results=100)
    
    def get_negotiation_memories(self, counterparty: Optional[str] = None) -> list[dict]:
        """
        Get negotiation memories, optionally filtered by counterparty.
        
        Args:
            counterparty: Optional name to filter by
        
        Returns:
            List of negotiation memories
        """
        where_filter = {"memory_type": "negotiation"}
        if counterparty:
            where_filter = {
                "$and": [
                    {"memory_type": "negotiation"},
                    {"counterparty": counterparty}
                ]
            }
        
        results = self.collection.get(
            where=where_filter,
            include=["documents", "metadatas"],
            limit=50
        )
        
        memories = []
        if results["documents"]:
            for i, doc in enumerate(results["documents"]):
                memories.append({
                    "content": doc,
                    "metadata": results["metadatas"][i] if results["metadatas"] else {},
                    "id": results["ids"][i],
                })
        
        return memories
    
    def count(self) -> int:
        """Return total number of memories."""
        return self.collection.count()
    
    def clear(self):
        """Clear all memories (useful for testing)."""
        # Delete and recreate collection
        self.client.delete_collection(f"agent_{self.agent_id}_memories")
        self.collection = self.client.get_or_create_collection(
            name=f"agent_{self.agent_id}_memories",
            metadata={"agent_name": self.agent_name}
        )
    
    def __repr__(self) -> str:
        return f"<AgentMemory agent={self.agent_name} memories={self.count()}>"


def create_memory_from_transaction(
    transaction: dict,
    agent_id: str,
    role: str,  # "buyer" or "seller"
) -> dict:
    """
    Create a memory entry from a transaction.
    
    Args:
        transaction: Transaction data
        agent_id: ID of the agent creating the memory
        role: Whether agent was buyer or seller
    
    Returns:
        Memory dict ready for add()
    """
    if role == "seller":
        content = (
            f"Sold {transaction.get('product')} to {transaction.get('buyer_name')} "
            f"for ${transaction.get('final_price'):.2f}. "
            f"Original price was ${transaction.get('original_asking_price'):.2f}."
        )
        counterparty = transaction.get("buyer_name")
    else:
        content = (
            f"Bought {transaction.get('product')} from {transaction.get('seller_name')} "
            f"for ${transaction.get('final_price'):.2f}. "
            f"Asking price was ${transaction.get('original_asking_price'):.2f}."
        )
        counterparty = transaction.get("seller_name")
    
    return {
        "content": content,
        "memory_type": "transaction",
        "step": transaction.get("step", 0),
        "metadata": {
            "counterparty": counterparty,
            "product": transaction.get("product"),
            "final_price": transaction.get("final_price"),
            "original_price": transaction.get("original_asking_price"),
            "role": role,
        }
    }


def create_memory_from_negotiation(
    negotiation: dict,
    agent_id: str,
    role: str,
    outcome: str,  # "accepted", "rejected", "ongoing"
    step: int = 0,
) -> dict:
    """
    Create a memory entry from a negotiation event.
    
    Args:
        negotiation: Negotiation data
        agent_id: ID of the agent
        role: "buyer" or "seller"
        outcome: Result of the negotiation
        step: Current simulation step
    
    Returns:
        Memory dict ready for add()
    """
    counterparty = negotiation.get("seller_name") if role == "buyer" else negotiation.get("buyer_name")
    product = negotiation.get("product")
    
    if outcome == "accepted":
        content = f"Negociação com {counterparty} por {product} foi bem-sucedida."
    elif outcome == "rejected":
        content = f"Negociação com {counterparty} por {product} não deu certo."
    else:
        content = f"Estou negociando {product} com {counterparty}."
    
    return {
        "content": content,
        "memory_type": "negotiation",
        "step": step,
        "metadata": {
            "counterparty": counterparty,
            "product": product,
            "outcome": outcome,
            "role": role,
        }
    }
