"""
Base Agent class using LangGraph for orchestration.

This module defines the core agent structure that will be used by all marketplace agents.
Agents make decisions based on their personality (narrative) without hardcoded rules.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from ..config import get_settings
from .memory import AgentMemory


class AgentIdentity(BaseModel):
    """Agent identity based on narrative personality."""
    
    age: int
    innate: str  # Core traits (e.g., "cautious, methodical, patient")
    learned: str  # Knowledge and experience
    currently: str  # Current goals and state
    lifestyle: str = ""  # Behavioral patterns


class EconomicState(BaseModel):
    """Agent's economic state (facts, not behavioral rules)."""
    
    balance: float = 0.0
    inventory: list[dict[str, Any]] = Field(default_factory=list)
    wishlist: list[dict[str, Any]] = Field(default_factory=list)


class AgentConfig(BaseModel):
    """Full agent configuration loaded from YAML."""
    
    id: str
    name: str
    first_name: str
    last_name: str
    identity: AgentIdentity
    economic_state: EconomicState
    bootstrap_memories: list[str] = Field(default_factory=list)
    capabilities: dict[str, Any] = Field(default_factory=lambda: {
        "can_buy": True,
        "can_sell": True,
        "can_produce": []
    })


@dataclass
class AgentState:
    """Runtime state of an agent during simulation."""
    
    config: AgentConfig
    scratch: dict[str, Any] = field(default_factory=dict)  # Short-term memory
    current_step: int = 0
    total_sales_count: int = 0  # Track number of products sold (for warehouse access)
    
    @property
    def balance(self) -> float:
        return self.config.economic_state.balance
    
    @balance.setter
    def balance(self, value: float):
        self.config.economic_state.balance = value
    
    @property
    def inventory(self) -> list[dict]:
        return self.config.economic_state.inventory
    
    @property
    def name(self) -> str:
        return self.config.name
    
    def has_warehouse_access(self) -> bool:
        """Check if agent has access to the warehouse (sold at least 1 product)."""
        return self.total_sales_count >= 1


class BaseAgent:
    """
    Base agent class for marketplace simulation.
    
    Uses LangGraph for orchestration and Gemini for decision-making.
    Decisions are based on narrative personality, not hardcoded rules.
    """
    
    def __init__(self, config: AgentConfig, memory_persist_dir: Optional[str] = None):
        """Initialize agent with configuration."""
        self.config = config
        self.state = AgentState(config=config)
        
        # Initialize LLM (Groq is prioritized if APIKEY_GROQ is set)
        settings = get_settings()
        
        if settings.llm.use_groq:
            self.llm = ChatGroq(
                model=settings.llm.groq_model_name,
                api_key=settings.llm.groq_api_key,
                temperature=settings.llm.temperature,
                max_tokens=settings.llm.max_tokens,
            )
        else:
            self.llm = ChatGoogleGenerativeAI(
                model=settings.llm.model_name,
                google_api_key=settings.llm.google_api_key,
                temperature=settings.llm.temperature,
                max_tokens=settings.llm.max_tokens,
            )
        
        # Initialize ChromaDB memory
        self.memory = AgentMemory(
            agent_id=config.id,
            agent_name=config.name,
            persist_directory=memory_persist_dir,
        )
    
    def initialize_memories(self, bootstrap_memories: list[str]):
        """
        Load bootstrap memories into ChromaDB.
        
        Called after agent creation to seed initial memories.
        """
        if not bootstrap_memories:
            return
        
        memories_to_add = [
            {
                "content": memory,
                "memory_type": "bootstrap",
                "step": 0,
                "metadata": {"source": "initial_knowledge"}
            }
            for memory in bootstrap_memories
        ]
        
        self.memory.add_batch(memories_to_add)
    
    def retrieve_relevant_memories(self, context: str, n_results: int = 5, log_retrieval: bool = True) -> list[str]:
        """
        Retrieve memories relevant to the current context.
        
        Args:
            context: The current situation/query
            n_results: How many memories to retrieve
            log_retrieval: Whether to log retrieved memories (for evidence/debugging)
        
        Returns:
            List of memory contents (strings)
        """
        memories = self.memory.retrieve(context, n_results=n_results)
        
        # Log retrieved memories as evidence of memory system usage
        if log_retrieval and memories:
            self._log_memory_retrieval(context, memories)
        
        return [m["content"] for m in memories]
    
    def _log_memory_retrieval(self, context: str, memories: list[dict]):
        """
        Log retrieved memories for evidence/debugging.
        
        This provides clear evidence that memories are being consulted
        and influencing agent decisions.
        """
        import logging
        logger = logging.getLogger("generative_marketplace")
        
        logger.info("")
        logger.info(f"[MEMORY] Agent '{self.config.name}' retrieved {len(memories)} memories")
        logger.info(f"[MEMORY] Query context: '{context[:100]}...'" if len(context) > 100 else f"[MEMORY] Query context: '{context}'")
        
        for i, mem in enumerate(memories, 1):
            similarity = mem.get('similarity', 0)
            content = mem['content']
            mem_type = mem.get('metadata', {}).get('memory_type', 'unknown')
            step = mem.get('metadata', {}).get('step_created', '?')
            
            # Truncate long memories for readability
            display_content = content[:80] + "..." if len(content) > 80 else content
            
            logger.info(f"[MEMORY]   {i}. [{mem_type}@step{step}] (sim: {similarity:.2f}) \"{display_content}\"")
        
        logger.info("")
    
    def add_memory(
        self,
        content: str,
        memory_type: str = "observation",
        step: int = 0,
        metadata: Optional[dict] = None,
    ):
        """Add a new memory to the agent's memory system."""
        self.memory.add(content, memory_type, step, metadata)
    
    @classmethod
    def from_yaml(cls, yaml_path: str, memory_persist_dir: Optional[str] = None) -> "BaseAgent":
        """Load agent from YAML configuration file."""
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        
        # Parse agent section
        agent_data = data.get("agent", {})
        identity_data = data.get("identity", {})
        economic_data = data.get("economic_state", {})
        
        # Build config
        config = AgentConfig(
            id=agent_data.get("id", "unknown"),
            name=agent_data.get("name", "Unknown Agent"),
            first_name=agent_data.get("first_name", "Unknown"),
            last_name=agent_data.get("last_name", "Agent"),
            identity=AgentIdentity(**identity_data),
            economic_state=EconomicState(**economic_data),
            bootstrap_memories=data.get("bootstrap_memories", []),
            capabilities=data.get("capabilities", {
                "can_buy": True,
                "can_sell": True,
                "can_produce": []
            })
        )
        
        # Create agent with memory
        agent = cls(config, memory_persist_dir=memory_persist_dir)
        
        # Initialize bootstrap memories
        if config.bootstrap_memories:
            agent.initialize_memories(config.bootstrap_memories)
        
        return agent
    
    def get_system_prompt(self) -> str:
        """Generate system prompt from agent's identity."""
        identity = self.config.identity
        
        return f"""You are {self.config.name}, a participant in an economic marketplace simulation.

CORE TRAITS: {identity.innate}

BACKGROUND:
{identity.learned}

CURRENT SITUATION:
{identity.currently}

LIFESTYLE: {identity.lifestyle}

ECONOMIC STATE:
- Balance: ${self.state.balance:.2f}
- Inventory: {self._format_inventory()}

You make decisions based on your personality and experience. There are no fixed rules about margins, discounts, or negotiation limits - you decide what makes sense for YOU in each situation.

Always respond in character as {self.config.first_name}."""
    
    def _format_inventory(self) -> str:
        """Format inventory for prompt."""
        if not self.state.inventory:
            return "Empty"
        
        items = []
        for item in self.state.inventory:
            product = item.get("product", "Unknown")
            qty = item.get("quantity", 0)
            cost = item.get("unit_cost", 0)
            items.append(f"{product} (qty: {qty}, cost: ${cost:.2f})")
        
        return ", ".join(items)
    
    def update_scratch(self, key: str, value: Any):
        """Update short-term memory (scratch)."""
        self.state.scratch[key] = value
    
    def get_scratch(self, key: str, default: Any = None) -> Any:
        """Get value from short-term memory."""
        return self.state.scratch.get(key, default)
    
    def clear_scratch(self):
        """Clear short-term memory."""
        self.state.scratch = {}
    
    def __repr__(self) -> str:
        return f"<Agent {self.config.name} (balance: ${self.state.balance:.2f})>"
