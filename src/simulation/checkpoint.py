"""
Checkpoint system for simulation state persistence.

Saves complete simulation state to JSON for portability and reproducibility.
Includes agent states, marketplace data, memories, and simulation progress.
"""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from rich.console import Console

if TYPE_CHECKING:
    from ..agents.base import BaseAgent
    from .graph import SimulationState


console = Console()


def get_checkpoint_interval() -> int:
    """Get checkpoint interval from settings (MARKETPLACE_CHECKPOINT_INTERVAL)."""
    from ..config import get_settings
    return get_settings().marketplace.checkpoint_interval


def _serialize_agent(agent: "BaseAgent") -> dict:
    """Serialize agent state including memories."""
    # Get all memories from ChromaDB
    all_memories = agent.memory.collection.get(
        include=["documents", "metadatas"]
    )
    
    memories = []
    if all_memories["documents"]:
        for i, doc in enumerate(all_memories["documents"]):
            meta = all_memories["metadatas"][i] if all_memories["metadatas"] else {}
            memories.append({
                "content": doc,
                "memory_type": meta.get("memory_type", "observation"),
                "step_created": meta.get("step_created", 0),
                "metadata": {k: v for k, v in meta.items() 
                           if k not in ["agent_id", "memory_type", "step_created", "timestamp"]}
            })
    
    return {
        "agent_id": agent.config.id,
        "name": agent.config.name,
        "balance": agent.state.balance,
        "inventory": agent.state.inventory,
        "total_sales_count": agent.state.total_sales_count,
        "memories": memories,
    }


def _serialize_marketplace(marketplace) -> dict:
    """Serialize marketplace state."""
    return {
        "current_step": marketplace.current_step,
        "listings": {
            lid: listing.model_dump(mode="json") 
            for lid, listing in marketplace.listings.items()
        },
        "negotiations": {
            nid: neg.model_dump(mode="json") 
            for nid, neg in marketplace.negotiations.items()
        },
        "completed_transactions": [
            tx.model_dump(mode="json") 
            for tx in marketplace.completed_transactions
        ],
        "agent_balances": marketplace.agent_balances,
    }


def _serialize_warehouse(warehouse) -> dict:
    """Serialize warehouse state."""
    return {
        "name": warehouse.name,
        "restock_interval": warehouse.restock_interval,
        "last_restock_step": warehouse.last_restock_step,
        "catalog": {
            product: item.model_dump(mode="json")
            for product, item in warehouse.catalog.items()
        }
    }


def _serialize_want_ads_board(board) -> dict:
    """Serialize want ads board state."""
    return {
        "ads": {
            aid: ad.model_dump(mode="json")
            for aid, ad in board.ads.items()
        },
        "ads_by_buyer": board.ads_by_buyer,
    }


def save_checkpoint(
    state: "SimulationState",
    checkpoint_dir: str = None,
    filename: Optional[str] = None,
) -> str:
    """
    Save complete simulation state to JSON.
    
    Args:
        state: Current simulation state
        checkpoint_dir: Directory to save checkpoints
        filename: Optional custom filename (default: step_{N}.json)
    
    Returns:
        Path to saved checkpoint file
    """
    from ..config import get_settings
    if checkpoint_dir is None:
        checkpoint_dir = get_settings().marketplace.checkpoints_dir
    
    checkpoint_path = Path(checkpoint_dir)
    checkpoint_path.mkdir(parents=True, exist_ok=True)
    
    current_step = state["current_step"]
    
    # Build checkpoint data
    checkpoint = {
        "meta": {
            "version": "1.0",
            "created_at": datetime.now().isoformat(),
            "current_step": current_step,
            "max_steps": state["max_steps"],
            "total_agents": len(state["agents"]),
        },
        "simulation": {
            "current_step": current_step,
            "max_steps": state["max_steps"],
            "agent_order": state["agent_order"],
            "agent_index": state["agent_index"],
            "done": state.get("done", False),
        },
        "marketplace": _serialize_marketplace(state["marketplace"]),
        "warehouse": _serialize_warehouse(state["warehouse"]) if state.get("warehouse") else None,
        "want_ads_board": _serialize_want_ads_board(state["want_ads_board"]) if state.get("want_ads_board") else None,
        "agents": {
            agent_id: _serialize_agent(agent)
            for agent_id, agent in state["agents"].items()
        },
        "step_log": state.get("step_log", []),
    }
    
    # Determine filename
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"step_{current_step:04d}_{timestamp}.json"
    
    filepath = checkpoint_path / filename
    
    # Save with pretty printing for readability
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(checkpoint, f, indent=2, ensure_ascii=False, default=str)
    
    console.print(f"[dim]💾 Checkpoint saved: {filepath}[/dim]")
    
    return str(filepath)


def save_final_checkpoint(
    state: "SimulationState",
    checkpoint_dir: str = None,
) -> str:
    """
    Save final checkpoint at end of simulation.
    
    Args:
        state: Final simulation state
        checkpoint_dir: Directory to save checkpoints
    
    Returns:
        Path to saved checkpoint file
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"final_{timestamp}.json"
    return save_checkpoint(state, checkpoint_dir, filename)


def load_checkpoint(filepath: str) -> dict:
    """
    Load checkpoint from JSON file.
    
    Args:
        filepath: Path to checkpoint JSON file
    
    Returns:
        Checkpoint data dictionary
    """
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    console.print(f"[green]✓ Loaded checkpoint: {filepath}[/green]")
    console.print(f"  Step: {data['meta']['current_step']}/{data['meta']['max_steps']}")
    console.print(f"  Agents: {data['meta']['total_agents']}")
    console.print(f"  Created: {data['meta']['created_at']}")
    
    return data


def restore_agent_from_checkpoint(agent: "BaseAgent", agent_data: dict):
    """
    Restore agent state from checkpoint data.
    
    Args:
        agent: Agent instance to restore
        agent_data: Agent data from checkpoint
    """
    # Restore economic state
    agent.state.balance = agent_data["balance"]
    agent.state.config.economic_state.balance = agent_data["balance"]
    agent.state.config.economic_state.inventory = agent_data["inventory"]
    agent.state.total_sales_count = agent_data["total_sales_count"]
    
    # Clear existing memories and restore from checkpoint
    agent.memory.clear()
    
    # Re-add memories
    for mem in agent_data["memories"]:
        agent.memory.add(
            content=mem["content"],
            memory_type=mem["memory_type"],
            step=mem["step_created"],
            metadata=mem.get("metadata", {}),
        )
    
    console.print(f"  ✓ Restored {agent.config.name}: ${agent.state.balance:.2f}, {len(agent_data['memories'])} memories")


def restore_marketplace_from_checkpoint(marketplace, checkpoint_data: dict):
    """
    Restore marketplace state from checkpoint.
    
    Args:
        marketplace: MarketplaceState instance
        checkpoint_data: Marketplace data from checkpoint
    """
    from ..marketplace.models import (
        Listing, ListingStatus, 
        Negotiation, NegotiationStatus, NegotiationRound,
        Transaction, TransactionStatus
    )
    
    mp_data = checkpoint_data["marketplace"]
    
    marketplace.current_step = mp_data["current_step"]
    marketplace.agent_balances = mp_data["agent_balances"]
    
    # Restore listings
    marketplace.listings = {}
    for lid, ldata in mp_data["listings"].items():
        ldata["status"] = ListingStatus(ldata["status"])
        marketplace.listings[lid] = Listing(**ldata)
    
    # Restore negotiations
    marketplace.negotiations = {}
    for nid, ndata in mp_data["negotiations"].items():
        ndata["status"] = NegotiationStatus(ndata["status"])
        ndata["rounds"] = [NegotiationRound(**r) for r in ndata["rounds"]]
        marketplace.negotiations[nid] = Negotiation(**ndata)
    
    # Restore transactions
    marketplace.completed_transactions = []
    for tdata in mp_data["completed_transactions"]:
        tdata["status"] = TransactionStatus(tdata["status"])
        marketplace.completed_transactions.append(Transaction(**tdata))
    
    console.print(f"  ✓ Restored marketplace: {len(marketplace.listings)} listings, {len(marketplace.completed_transactions)} transactions")


def restore_warehouse_from_checkpoint(warehouse, checkpoint_data: dict):
    """
    Restore warehouse state from checkpoint.
    
    Args:
        warehouse: Warehouse instance
        checkpoint_data: Warehouse data from checkpoint
    """
    from ..marketplace.models import WarehouseItem
    
    wh_data = checkpoint_data["warehouse"]
    if not wh_data:
        return
    
    warehouse.name = wh_data["name"]
    warehouse.restock_interval = wh_data["restock_interval"]
    warehouse.last_restock_step = wh_data["last_restock_step"]
    
    warehouse.catalog = {}
    for product, item_data in wh_data["catalog"].items():
        warehouse.catalog[product] = WarehouseItem(**item_data)
    
    console.print(f"  ✓ Restored warehouse: {len(warehouse.catalog)} products")


def restore_want_ads_from_checkpoint(board, checkpoint_data: dict):
    """
    Restore want ads board from checkpoint.
    
    Args:
        board: WantAdsBoard instance
        checkpoint_data: Want ads data from checkpoint
    """
    from ..marketplace.models import WantAd
    
    wa_data = checkpoint_data["want_ads_board"]
    if not wa_data:
        return
    
    board.ads = {}
    for aid, ad_data in wa_data["ads"].items():
        board.ads[aid] = WantAd(**ad_data)
    
    board.ads_by_buyer = wa_data["ads_by_buyer"]
    
    console.print(f"  ✓ Restored want ads: {len(board.ads)} active ads")


def should_save_checkpoint(current_step: int) -> bool:
    """
    Determine if a checkpoint should be saved at this step.
    
    Args:
        current_step: Current simulation step
    
    Returns:
        True if checkpoint should be saved
    """
    interval = get_checkpoint_interval()
    return current_step > 0 and current_step % interval == 0


def list_checkpoints(checkpoint_dir: str = None) -> list[dict]:
    """
    List available checkpoints.
    
    Args:
        checkpoint_dir: Directory containing checkpoints (default: from config)
    
    Returns:
        List of checkpoint info dictionaries
    """
    from ..config import get_settings
    if checkpoint_dir is None:
        checkpoint_dir = get_settings().marketplace.checkpoints_dir
    
    checkpoint_path = Path(checkpoint_dir)
    
    if not checkpoint_path.exists():
        return []
    
    checkpoints = []
    for filepath in sorted(checkpoint_path.glob("*.json")):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            checkpoints.append({
                "filepath": str(filepath),
                "filename": filepath.name,
                "step": data["meta"]["current_step"],
                "max_steps": data["meta"]["max_steps"],
                "created_at": data["meta"]["created_at"],
                "agents": data["meta"]["total_agents"],
            })
        except Exception:
            continue
    
    return checkpoints
