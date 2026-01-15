"""
LangGraph-based simulation loop for the marketplace.

Uses StateGraph to orchestrate agent decisions and marketplace updates.
"""

import json
import os
import random
import time
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from rich.console import Console

from ..agents.base import BaseAgent
from ..marketplace.models import MarketplaceState, NegotiationStatus, Warehouse, WantAdsBoard
from ..tools.marketplace import get_marketplace_tools
from .checkpoint import should_save_checkpoint, save_checkpoint, get_checkpoint_interval


# Module-level console - can be replaced by main.py for logging
console = Console()


def set_console(new_console: Console):
    """Allow external code to replace the console for logging purposes."""
    global console
    console = new_console


# =============================================================================
# STATE DEFINITION
# =============================================================================

class SimulationState(TypedDict):
    """State for the simulation graph."""
    marketplace: MarketplaceState
    warehouse: Warehouse
    want_ads_board: WantAdsBoard
    agents: dict[str, BaseAgent]
    current_step: int
    current_agent_id: str | None
    agent_order: list[str]
    agent_index: int
    step_log: list[dict]
    max_steps: int
    done: bool
    checkpoint_dir: str  # Directory for auto-checkpoints
    ledger_path: str | None  # Path for incremental ledger writes


# =============================================================================
# PROMPTS
# =============================================================================

AGENT_DECISION_PROMPT = """You are {agent_name}, a participant in a marketplace simulation.

⏰ TIME: Step {current_step} of {max_steps} ({steps_remaining} steps remaining)

YOUR PERSONALITY:
- Traits: {innate}
- Background: {learned}
- Current goals: {currently}

YOUR ECONOMIC STATE:
- Balance: ${balance:.2f} (THIS IS YOUR MAXIMUM - you CANNOT offer or accept prices above this amount!)
- Inventory: {inventory}
- Wishlist: {wishlist}
- Total products sold: {total_sales_count}

IMPORTANT: Any offer, counter-offer, or acceptance MUST be within your balance of ${balance:.2f}. If a price exceeds your balance, you must either negotiate lower, reject, or wait.

RECENT OBSERVATIONS (from your recent actions - still fresh in your mind):
{recent_observations}

RELEVANT MEMORIES:
{memories}

CURRENT MARKETPLACE:
- Active listings: {listings}

YOUR NEGOTIATIONS:
{negotiations}

{warehouse_info}

{want_ad_info}

Based on your personality, memories, and goals, decide what to do. You can:
1. create_listing - if you have products to sell
2. search_listings - to see what's available
3. make_offer - if you see something you want (max: your balance)
4. respond_to_offer - if you're a SELLER and buyer made an offer
5. respond_to_counter - if you're a BUYER and seller made a counter-offer (max: your balance)
6. check_my_negotiations - to see your ongoing negotiations
7. browse_warehouse - see wholesale products (requires 1+ sale to access)
8. buy_from_warehouse - buy at wholesale to resell (requires access)
9. post_want_ad - publicly announce what you're looking for (1 at a time)
10. view_want_ads - see what other buyers are looking for
11. remove_want_ad - remove your current want ad
12. wait - if nothing interests you or you're waiting for a response

Think as {first_name} would think. What do you want to do?
"""


# =============================================================================
# CONSTANTS
# =============================================================================

NEGOTIATION_EXPIRATION_STEPS = 5  # Negotiations expire after N steps without action
WAREHOUSE_RESTOCK_INTERVAL = 5  # Warehouse restocks every N steps


# =============================================================================
# NODE FUNCTIONS
# =============================================================================

def _expire_stale_negotiations(state: SimulationState) -> list[dict]:
    """
    Check for and expire stale negotiations.
    Returns list of expiration events for memory creation.
    """
    marketplace = state["marketplace"]
    current_step = state["current_step"]
    expiration_events = []
    
    for neg_id, neg in marketplace.negotiations.items():
        if neg.status == NegotiationStatus.OPEN:
            steps_inactive = current_step - neg.last_action_step
            if steps_inactive >= NEGOTIATION_EXPIRATION_STEPS:
                neg.status = NegotiationStatus.EXPIRED
                
                # Determine who was waiting
                last_actor = neg.rounds[-1].actor if neg.rounds else None
                waiting_party_id = neg.seller_id if last_actor == neg.buyer_name else neg.buyer_id
                waiting_party_name = neg.seller_name if last_actor == neg.buyer_name else neg.buyer_name
                other_party_name = neg.buyer_name if last_actor == neg.buyer_name else neg.seller_name
                
                expiration_events.append({
                    "type": "expired",
                    "negotiation_id": neg_id,
                    "waiting_party_id": waiting_party_id,
                    "waiting_party_name": waiting_party_name,
                    "other_party_name": other_party_name,
                    "product": neg.product,
                    "last_offer": neg.current_offer,
                    "steps_inactive": steps_inactive,
                })
                
                console.print(f"[dim]  ⏰ Negotiation {neg_id} expired after {steps_inactive} steps[/dim]")
    
    return expiration_events


def _create_expiration_memories(state: SimulationState, expiration_events: list[dict]):
    """Create factual memories for expired negotiations."""
    current_step = state["current_step"]
    
    for event in expiration_events:
        agent = state["agents"].get(event["waiting_party_id"])
        if agent:
            # Factual memory - no interpretation
            memory = (
                f"My negotiation for {event['product']} with {event['other_party_name']} "
                f"expired after {event['steps_inactive']} days without response. "
                f"Last offer was ${event['last_offer']:.2f}."
            )
            agent.add_memory(
                memory,
                memory_type="negotiation",
                step=current_step,
                metadata={
                    "counterparty": event["other_party_name"],
                    "product": event["product"],
                    "outcome": "expired",
                }
            )


def initialize_step(state: SimulationState) -> SimulationState:
    """Initialize a new simulation step with shuffled agent order."""
    current_step = state["current_step"]
    
    # First, check for expired negotiations
    expiration_events = _expire_stale_negotiations(state)
    if expiration_events:
        _create_expiration_memories(state, expiration_events)
    
    # Check if warehouse needs restocking
    warehouse = state.get("warehouse")
    if warehouse and warehouse.should_restock(current_step):
        restocked = warehouse.restock(current_step)
        console.print(f"\n[bold yellow]📦 WAREHOUSE RESTOCKED![/bold yellow]")
        for item in restocked:
            console.print(f"   +{item['added']} {item['product']} (${item['new_price']:.2f})")
    
    agent_ids = list(state["agents"].keys())
    random.shuffle(agent_ids)
    
    return {
        **state,
        "agent_order": agent_ids,
        "agent_index": 0,
        "current_agent_id": agent_ids[0] if agent_ids else None,
    }


def agent_perceive(state: SimulationState) -> SimulationState:
    """Agent perceives the marketplace state."""
    agent_id = state["current_agent_id"]
    if not agent_id:
        return state
    
    agent = state["agents"][agent_id]
    marketplace = state["marketplace"]
    
    # Get visible information for the agent
    active_listings = marketplace.get_active_listings()
    
    # Get negotiations involving this agent with RICH CONTEXT
    my_negotiations = []
    for neg_id, neg in marketplace.negotiations.items():
        if neg.status == NegotiationStatus.OPEN:
            if neg.buyer_id == agent_id or neg.seller_id == agent_id:
                role = "seller" if neg.seller_id == agent_id else "buyer"
                
                # Build history
                history = []
                for r in neg.rounds:
                    history.append(f"  {r.actor}: {r.action}" + (f" ${r.price:.2f}" if r.price else ""))
                
                # Determine who should act next
                last_actor = neg.rounds[-1].actor if neg.rounds else None
                
                if last_actor == agent.config.name:
                    waiting_for = neg.seller_name if role == "buyer" else neg.buyer_name
                    your_turn = False
                else:
                    waiting_for = None
                    your_turn = True
                
                # Calculate how long since last action (factual info)
                current_step = state["current_step"]
                steps_since_action = current_step - neg.last_action_step
                
                my_negotiations.append({
                    "id": neg_id,
                    "role": role,
                    "product": neg.product,
                    "asking_price": neg.asking_price,
                    "current_offer": neg.current_offer,
                    "counterparty": neg.buyer_name if neg.seller_id == agent_id else neg.seller_name,
                    "history": history,
                    "last_action_by": last_actor,
                    "your_turn": your_turn,
                    "waiting_for": waiting_for,
                    "steps_since_action": steps_since_action,
                })
    
    # Store perception in agent's scratch
    agent.update_scratch("visible_listings", [l.to_display() for l in active_listings])
    agent.update_scratch("my_negotiations", my_negotiations)
    
    return state


def agent_decide(state: SimulationState) -> SimulationState:
    """Agent decides on an action using LLM."""
    agent_id = state["current_agent_id"]
    if not agent_id:
        return state
    
    agent = state["agents"][agent_id]
    marketplace = state["marketplace"]
    current_step = state["current_step"]
    warehouse = state.get("warehouse")
    want_ads_board = state.get("want_ads_board")
    
    # Get agent's tools (with warehouse and want_ads_board)
    tools = get_marketplace_tools(marketplace, agent, current_step, warehouse, want_ads_board)
    
    # Build the decision prompt - only show items with qty > 0
    inventory_items = [
        f"{item.get('product')} (qty: {item.get('quantity', 0)}, cost: ${item.get('unit_cost', 0):.2f})"
        for item in agent.state.inventory
        if item.get('quantity', 0) > 0
    ]
    inventory_str = ", ".join(inventory_items) or "Empty"
    
    wishlist_str = ", ".join(
        item.get("product", str(item)) if isinstance(item, dict) else str(item)
        for item in agent.config.economic_state.wishlist
    ) or "None"
    
    listings_str = json.dumps(agent.get_scratch("visible_listings", []), indent=2)
    
    # Format negotiations with rich context including age
    negotiations_data = agent.get_scratch("my_negotiations", [])
    if negotiations_data:
        negotiations_parts = []
        for neg in negotiations_data:
            turn_indicator = "→ YOUR TURN to respond" if neg.get("your_turn") else f"→ Waiting for {neg.get('waiting_for')}"
            history_str = "\n".join(neg.get("history", []))
            steps_inactive = neg.get("steps_since_action", 0)
            age_info = f" (inactive for {steps_inactive} steps)" if steps_inactive > 0 else ""
            negotiations_parts.append(
                f"[{neg['id']}] {neg['product']} with {neg['counterparty']} (you are {neg['role']}){age_info}\n"
                f"  Asking: ${neg['asking_price']:.2f} | Current offer: ${neg['current_offer']:.2f}\n"
                f"  History:\n{history_str}\n"
                f"  {turn_indicator}"
            )
        negotiations_str = "\n\n".join(negotiations_parts)
    else:
        negotiations_str = "No active negotiations"
    
    # Build warehouse info for prompt
    if warehouse:
        if agent.state.has_warehouse_access():
            warehouse_info = f"CENTRAL WAREHOUSE (you have access - sold {agent.state.total_sales_count} products):\n"
            warehouse_info += "  Use browse_warehouse() to see available products and prices."
        else:
            warehouse_info = f"CENTRAL WAREHOUSE: You don't have access yet (sold {agent.state.total_sales_count}/1 required). Sell at least 1 product to unlock wholesale purchasing."
    else:
        warehouse_info = ""
    
    # Build want ad info for prompt
    if want_ads_board:
        buyer_ad = want_ads_board.get_buyer_ad(agent.config.id)
        if buyer_ad:
            # Check if agent already bought this product - factual notification
            bought_products = [item.get("product", "").lower() for item in agent.state.inventory if item.get("quantity", 0) > 0]
            if any(buyer_ad.product.lower() in p for p in bought_products):
                want_ad_info = f"YOUR WANT AD: '{buyer_ad.product}'\n  ⚠️ You already have this product in your inventory. Consider removing your want ad with remove_want_ad()."
            else:
                want_ad_info = f"YOUR WANT AD: '{buyer_ad.product}' - {buyer_ad.message or 'No message'}"
        else:
            want_ad_info = "YOUR WANT AD: None active. Use post_want_ad() to let sellers know what you're looking for."
        want_ad_info += "\n  Use view_want_ads() to see what other buyers are looking for."
    else:
        want_ad_info = ""
    
    # Retrieve relevant memories based on current context
    memory_context = f"marketplace trading {wishlist_str} {inventory_str}"
    if negotiations_data:
        # Add counterparties to memory context for better retrieval
        counterparties = [neg.get("counterparty", "") for neg in negotiations_data]
        memory_context += " " + " ".join(counterparties)
    
    # Retrieve memories with logging for evidence
    memories_with_scores = agent.memory.retrieve(memory_context, n_results=5)
    
    # Log retrieved memories to console (visual evidence)
    if memories_with_scores:
        console.print(f"\n[magenta]  📚 MEMORY RETRIEVAL for {agent.config.name}:[/magenta]")
        for i, mem in enumerate(memories_with_scores, 1):
            similarity = mem.get('similarity', 0)
            content = mem['content']
            mem_type = mem.get('metadata', {}).get('memory_type', 'unknown')
            step = mem.get('metadata', {}).get('step_created', '?')
            display_content = content[:70] + "..." if len(content) > 70 else content
            console.print(f"[dim magenta]     {i}. [{mem_type}@step{step}] (sim:{similarity:.2f}) \"{display_content}\"[/dim magenta]")
    else:
        console.print(f"\n[dim magenta]  📚 MEMORY: {agent.config.name} has no relevant memories yet[/dim magenta]")
    
    relevant_memories = [m["content"] for m in memories_with_scores]
    memories_str = "\n".join(f"- {mem}" for mem in relevant_memories) if relevant_memories else "No relevant memories"
    
    # Build recent observations from scratch (short-term memory)
    # Only show observations from last 2 steps
    recent_obs = agent.get_scratch("recent_observations", [])
    recent_obs_filtered = [obs for obs in recent_obs if current_step - obs.get("step", 0) <= 2]
    
    if recent_obs_filtered:
        recent_observations_str = "\n".join(f"- [Step {obs['step']}] {obs['text']}" for obs in recent_obs_filtered)
        console.print(f"[dim cyan]  🧠 SHORT-TERM MEMORY ({len(recent_obs_filtered)} recent observations)[/dim cyan]")
    else:
        recent_observations_str = "None - you haven't made any observations recently."
    
    # Clean up old observations (older than 3 steps)
    cleaned_obs = [obs for obs in recent_obs if current_step - obs.get("step", 0) <= 3]
    agent.update_scratch("recent_observations", cleaned_obs)
    
    # Calculate time info (factual only, no prescriptive warnings)
    current_step = state["current_step"]
    max_steps = state["max_steps"]
    steps_remaining = max_steps - current_step
    
    prompt = AGENT_DECISION_PROMPT.format(
        agent_name=agent.config.name,
        first_name=agent.config.first_name,
        innate=agent.config.identity.innate,
        learned=agent.config.identity.learned,
        currently=agent.config.identity.currently,
        balance=agent.state.balance,
        inventory=inventory_str,
        wishlist=wishlist_str,
        listings=listings_str,
        negotiations=negotiations_str,
        memories=memories_str,
        recent_observations=recent_observations_str,
        current_step=current_step,
        max_steps=max_steps,
        steps_remaining=steps_remaining,
        total_sales_count=agent.state.total_sales_count,
        warehouse_info=warehouse_info,
        want_ad_info=want_ad_info,
    )
    
    # Bind tools to LLM
    llm_with_tools = agent.llm.bind_tools(tools)
    
    # Get decision from LLM
    messages = [
        SystemMessage(content=f"You are {agent.config.name}. Always use one of the available tools to take action."),
        HumanMessage(content=prompt),
    ]
    
    console.print(f"\n[cyan]  {agent.config.name} is thinking...[/cyan]")
    
    # Rate limit to avoid quota exhaustion (configurable via LLM_REQUEST_DELAY)
    from ..config import get_settings
    request_delay = get_settings().llm.request_delay
    if request_delay > 0:
        time.sleep(request_delay)
    
    try:
        response = llm_with_tools.invoke(messages)
        
        # Store decision
        agent.update_scratch("last_response", response)
        agent.update_scratch("tool_calls", response.tool_calls if hasattr(response, 'tool_calls') else [])
        
    except Exception as e:
        console.print(f"[red]  Error getting decision: {e}[/red]")
        agent.update_scratch("tool_calls", [])
    
    return state


def agent_execute(state: SimulationState) -> SimulationState:
    """Execute the agent's decided action."""
    agent_id = state["current_agent_id"]
    if not agent_id:
        return state
    
    agent = state["agents"][agent_id]
    marketplace = state["marketplace"]
    warehouse = state.get("warehouse")
    want_ads_board = state.get("want_ads_board")
    
    tool_calls = agent.get_scratch("tool_calls", [])
    
    if not tool_calls:
        console.print(f"[dim]  {agent.config.name} decided to wait[/dim]")
        state["step_log"].append({
            "step": state["current_step"],
            "agent": agent.config.name,
            "action": "wait",
            "result": None,
        })
        return state
    
    # Get tools (with warehouse and want_ads_board)
    tools = get_marketplace_tools(marketplace, agent, state["current_step"], warehouse, want_ads_board)
    tools_by_name = {tool.name: tool for tool in tools}
    
    for tool_call in tool_calls:
        tool_name = tool_call.get("name", "")
        tool_args = tool_call.get("args", {})
        
        console.print(f"[green]  → {agent.config.name}: {tool_name}({tool_args})[/green]")
        
        if tool_name in tools_by_name:
            try:
                result = tools_by_name[tool_name].invoke(tool_args)
                console.print(f"[dim]    Result: {result}[/dim]")
                
                # Handle successful transaction - update balances and inventory
                if tool_name in ["respond_to_offer", "respond_to_counter"] and result.get("action") == "accepted":
                    _complete_transaction_updates(state, result)
                
                state["step_log"].append({
                    "step": state["current_step"],
                    "agent": agent.config.name,
                    "action": tool_name,
                    "args": tool_args,
                    "result": result,
                })
                
            except Exception as e:
                console.print(f"[red]    Error: {e}[/red]")
                state["step_log"].append({
                    "step": state["current_step"],
                    "agent": agent.config.name,
                    "action": tool_name,
                    "error": str(e),
                })
    
    return state


def _append_to_ledger(ledger_path: str, transaction):
    """Append a single transaction to the ledger file (incremental write)."""
    try:
        with open(ledger_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(transaction.to_ledger_entry()) + "\n")
        console.print(f"[dim]  📒 Transaction written to ledger[/dim]")
    except Exception as e:
        console.print(f"[red]  ⚠️ Failed to write to ledger: {e}[/red]")


def _complete_transaction_updates(state: SimulationState, result: dict):
    """Update agent balances and inventory after a successful transaction."""
    marketplace = state["marketplace"]
    transaction_id = result.get("transaction_id")
    
    # Find the transaction
    transaction = None
    for tx in marketplace.completed_transactions:
        if tx.id == transaction_id:
            transaction = tx
            break
    
    if not transaction:
        return
    
    # Get buyer and seller agents
    buyer = state["agents"].get(transaction.buyer_id)
    seller = state["agents"].get(transaction.seller_id)
    
    if buyer and seller:
        # Transfer money
        buyer.state.balance -= transaction.final_price
        seller.state.balance += transaction.final_price
        
        # Increment seller's sales count (for warehouse access)
        seller.state.total_sales_count += 1
        
        # Sync balances to marketplace for validation
        marketplace.update_agent_balance(transaction.buyer_id, buyer.state.balance)
        marketplace.update_agent_balance(transaction.seller_id, seller.state.balance)
        
        # Transfer inventory
        # Remove from seller
        for item in seller.state.inventory:
            if transaction.product.lower() in item.get("product", "").lower():
                item["quantity"] = item.get("quantity", 1) - 1
                break
        
        # Add to buyer
        buyer.state.inventory.append({
            "product": transaction.product,
            "quantity": 1,
            "unit_cost": transaction.final_price,
        })
        
        # Create memories for both parties
        current_step = state["current_step"]
        
        # Seller memory
        seller_profit = transaction.final_price - transaction.seller_cost
        seller_memory = (
            f"Sold {transaction.product} to {buyer.config.name} for ${transaction.final_price:.2f}. "
            f"My cost was ${transaction.seller_cost:.2f}, profit ${seller_profit:.2f}."
        )
        seller.add_memory(
            seller_memory,
            memory_type="transaction",
            step=current_step,
            metadata={
                "counterparty": buyer.config.name,
                "product": transaction.product,
                "final_price": transaction.final_price,
                "profit": seller_profit,
                "role": "seller",
            }
        )
        
        # Buyer memory
        discount = transaction.original_asking_price - transaction.final_price
        buyer_memory = (
            f"Bought {transaction.product} from {seller.config.name} for ${transaction.final_price:.2f}. "
            f"Original price was ${transaction.original_asking_price:.2f}, saved ${discount:.2f}."
        )
        buyer.add_memory(
            buyer_memory,
            memory_type="transaction",
            step=current_step,
            metadata={
                "counterparty": seller.config.name,
                "product": transaction.product,
                "final_price": transaction.final_price,
                "discount": discount,
                "role": "buyer",
            }
        )
        
        console.print(f"[yellow]  💰 Transaction complete: {buyer.config.name} bought {transaction.product} from {seller.config.name} for ${transaction.final_price:.2f}[/yellow]")
        console.print(f"[dim]  📝 Memories created for both parties[/dim]")
        
        # Write transaction to ledger incrementally
        ledger_path = state.get("ledger_path")
        if ledger_path:
            _append_to_ledger(ledger_path, transaction)
        
        # Invalidate other pending negotiations for the same listing and create memories
        _invalidate_competing_negotiations(state, transaction, buyer.config.id)


def _invalidate_competing_negotiations(state: SimulationState, transaction, winner_id: str):
    """
    When an item is sold, invalidate other pending negotiations for the same listing.
    Creates factual memories for the losing buyers.
    """
    marketplace = state["marketplace"]
    current_step = state["current_step"]
    
    for neg_id, neg in marketplace.negotiations.items():
        # Find other OPEN negotiations for the same listing
        if (neg.listing_id == transaction.listing_id and 
            neg.status == NegotiationStatus.OPEN and
            neg.buyer_id != winner_id):
            
            # Mark as item sold
            neg.status = NegotiationStatus.ITEM_SOLD
            
            # Get the losing buyer
            loser = state["agents"].get(neg.buyer_id)
            winner = state["agents"].get(winner_id)
            
            if loser and winner:
                # Factual memory for the loser - no interpretation
                memory = (
                    f"{winner.config.name} bought {transaction.product} from {transaction.seller_name} "
                    f"for ${transaction.final_price:.2f}. "
                    f"I was negotiating the same item with an offer of ${neg.current_offer:.2f}."
                )
                loser.add_memory(
                    memory,
                    memory_type="negotiation",
                    step=current_step,
                    metadata={
                        "product": transaction.product,
                        "winner": winner.config.name,
                        "my_offer": neg.current_offer,
                        "winning_price": transaction.final_price,
                        "outcome": "lost_to_competitor",
                    }
                )
                
                console.print(f"[dim]  📋 {loser.config.name}'s negotiation invalidated - item sold to {winner.config.name}[/dim]")


def next_agent(state: SimulationState) -> SimulationState:
    """Move to the next agent or next step."""
    next_index = state["agent_index"] + 1
    
    if next_index >= len(state["agent_order"]):
        # All agents have acted, move to next step
        next_step = state["current_step"] + 1
        
        # Auto-checkpoint at interval
        if should_save_checkpoint(state["current_step"]):
            try:
                checkpoint_dir = state.get("checkpoint_dir")  # None = use config default
                save_checkpoint(state, checkpoint_dir)
            except Exception as e:
                console.print(f"[red]⚠️ Checkpoint failed: {e}[/red]")
        
        if next_step >= state["max_steps"]:
            return {**state, "done": True}
        
        # Start new step
        agent_ids = list(state["agents"].keys())
        random.shuffle(agent_ids)
        
        console.print(f"\n[bold]═══ STEP {next_step} ═══[/bold]")
        
        return {
            **state,
            "current_step": next_step,
            "agent_order": agent_ids,
            "agent_index": 0,
            "current_agent_id": agent_ids[0] if agent_ids else None,
        }
    
    return {
        **state,
        "agent_index": next_index,
        "current_agent_id": state["agent_order"][next_index],
    }


# =============================================================================
# ROUTING
# =============================================================================

def should_continue(state: SimulationState) -> str:
    """Determine if simulation should continue."""
    if state.get("done", False):
        return "end"
    return "perceive"


# =============================================================================
# GRAPH CONSTRUCTION
# =============================================================================

def create_simulation_graph():
    """Create the LangGraph simulation graph."""
    
    graph = StateGraph(SimulationState)
    
    # Add nodes
    graph.add_node("initialize", initialize_step)
    graph.add_node("perceive", agent_perceive)
    graph.add_node("decide", agent_decide)
    graph.add_node("execute", agent_execute)
    graph.add_node("next", next_agent)
    
    # Add edges
    graph.add_edge("initialize", "perceive")
    graph.add_edge("perceive", "decide")
    graph.add_edge("decide", "execute")
    graph.add_edge("execute", "next")
    
    # Conditional edge from next
    graph.add_conditional_edges(
        "next",
        should_continue,
        {
            "perceive": "perceive",
            "end": END,
        }
    )
    
    # Set entry point
    graph.set_entry_point("initialize")
    
    return graph.compile()


# =============================================================================
# WAREHOUSE CATALOG DEFINITION
# =============================================================================

WAREHOUSE_CATALOG = [
    # ELECTRONICS
    {"product": "Samsung Galaxy S24 Smartphone", "market_reference": 850.00, "max_stock": 2, "initial_stock": 2},
    {"product": "iPhone 14 Smartphone", "market_reference": 1200.00, "max_stock": 1, "initial_stock": 1},
    {"product": "JBL Bluetooth Headphones", "market_reference": 180.00, "max_stock": 4, "initial_stock": 3},
    {"product": "Sony Bluetooth Headphones", "market_reference": 200.00, "max_stock": 3, "initial_stock": 2},
    {"product": "Galaxy Watch 6 Smartwatch", "market_reference": 500.00, "max_stock": 2, "initial_stock": 1},
    {"product": "Portable Charger 20000mAh", "market_reference": 120.00, "max_stock": 5, "initial_stock": 4},
    {"product": "AirPods Pro", "market_reference": 350.00, "max_stock": 2, "initial_stock": 1},
    {"product": "Samsung Tablet", "market_reference": 600.00, "max_stock": 2, "initial_stock": 1},
    
    # CLOTHING
    {"product": "Leather Jacket", "market_reference": 250.00, "max_stock": 3, "initial_stock": 2},
    {"product": "Nike Air Shoes", "market_reference": 220.00, "max_stock": 4, "initial_stock": 3},
    {"product": "Leather Handbag", "market_reference": 150.00, "max_stock": 3, "initial_stock": 2},
    {"product": "Premium T-Shirt", "market_reference": 60.00, "max_stock": 6, "initial_stock": 5},
    
    # BOOKS
    {"product": "Harry Potter Box Set Hardcover", "market_reference": 90.00, "max_stock": 3, "initial_stock": 2},
    {"product": "Complete Shakespeare Collection (10 volumes)", "market_reference": 80.00, "max_stock": 2, "initial_stock": 1},
    {"product": "Best-seller Book", "market_reference": 40.00, "max_stock": 8, "initial_stock": 6},
    {"product": "Behavioral Economics Book", "market_reference": 50.00, "max_stock": 3, "initial_stock": 2},
    
    # OTHER
    {"product": "Acoustic Guitar", "market_reference": 400.00, "max_stock": 2, "initial_stock": 1},
    {"product": "Urban Bicycle", "market_reference": 600.00, "max_stock": 1, "initial_stock": 1},
    {"product": "Nespresso Coffee Maker", "market_reference": 300.00, "max_stock": 2, "initial_stock": 1},
]


# =============================================================================
# MAIN SIMULATION RUNNER
# =============================================================================

def run_simulation(
    agents: list[BaseAgent],
    marketplace: MarketplaceState,
    max_steps: int = 5,
    checkpoint_dir: str = None,
    start_step: int = 0,
    ledger_path: str = None,
) -> SimulationState:
    """
    Run the marketplace simulation.
    
    Args:
        agents: List of agents participating
        marketplace: Initial marketplace state
        max_steps: Maximum number of steps to run
        checkpoint_dir: Directory for saving checkpoints
        start_step: Starting step (for resuming from checkpoint)
        ledger_path: Path for incremental ledger writes (unique per simulation)
    
    Returns:
        Final simulation state
    """
    from .checkpoint import save_final_checkpoint, get_checkpoint_interval
    
    checkpoint_interval = get_checkpoint_interval()
    console.print(f"\n[bold blue]Starting simulation with {len(agents)} agents for {max_steps} steps[/bold blue]")
    console.print(f"[dim]💾 Auto-checkpoint every {checkpoint_interval} steps (set MARKETPLACE_CHECKPOINT_INTERVAL to change)[/dim]")
    
    # Create agent dictionary
    agents_dict = {agent.config.id: agent for agent in agents}
    
    # Register agent balances in marketplace for validation
    for agent in agents:
        marketplace.register_agent(agent.config.id, agent.state.balance)
    
    # Initialize Warehouse (Central Warehouse)
    warehouse = Warehouse(restock_interval=WAREHOUSE_RESTOCK_INTERVAL)
    warehouse.initialize_catalog(WAREHOUSE_CATALOG)
    console.print(f"[dim]📦 Central Warehouse initialized with {len(WAREHOUSE_CATALOG)} products[/dim]")
    
    # Initialize Want Ads Board
    want_ads_board = WantAdsBoard()
    console.print(f"[dim]📢 Want Ads Board initialized[/dim]")
    
    # Initial state
    initial_state: SimulationState = {
        "marketplace": marketplace,
        "warehouse": warehouse,
        "want_ads_board": want_ads_board,
        "agents": agents_dict,
        "current_step": start_step,
        "current_agent_id": None,
        "agent_order": [],
        "agent_index": 0,
        "step_log": [],
        "max_steps": max_steps,
        "done": False,
        "checkpoint_dir": checkpoint_dir,
        "ledger_path": ledger_path,
    }
    
    # Create graph
    graph = create_simulation_graph()
    
    # Run simulation with higher recursion limit
    # Each step has: initialize + (perceive + decide + execute + next) * num_agents
    # So for 2 agents and 5 steps: ~5 + (4 * 2 * 5) = 45 iterations
    recursion_limit = 10 + (5 * len(agents) * max_steps)
    
    console.print(f"\n[bold]═══ STEP {start_step} ═══[/bold]")
    
    final_state = graph.invoke(
        initial_state,
        config={"recursion_limit": recursion_limit}
    )
    
    # Save final checkpoint
    try:
        final_path = save_final_checkpoint(final_state, checkpoint_dir)
        console.print(f"[green]💾 Final checkpoint saved: {final_path}[/green]")
    except Exception as e:
        console.print(f"[red]⚠️ Failed to save final checkpoint: {e}[/red]")
    
    console.print(f"\n[bold green]Simulation complete![/bold green]")
    console.print(f"Total steps: {final_state['current_step']}")
    console.print(f"Total actions logged: {len(final_state['step_log'])}")
    
    return final_state
