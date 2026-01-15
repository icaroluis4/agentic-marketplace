"""
Main entry point for the Multi-Agent Marketplace Simulation.

This script runs the marketplace simulation with autonomous agents.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .agents.base import BaseAgent
from .config import get_settings
from .marketplace.models import MarketplaceState, Listing
from .simulation import run_simulation as run_sim
from .simulation.graph import set_console as set_graph_console


console = Console()


import io
from rich.console import Console as RichConsole


# Global file handle for incremental log writing
_log_file_handle = None


class TeeConsole(RichConsole):
    """
    Console that writes to both terminal and file incrementally.
    Terminal output has colors, file output is plain text.
    """
    
    def __init__(self, log_file=None, **kwargs):
        super().__init__(**kwargs)
        self._log_file = log_file
    
    def print(self, *args, **kwargs):
        # Print to terminal with colors (normal behavior)
        super().print(*args, **kwargs)
        
        # Also write to file without ANSI codes
        if self._log_file:
            # Capture output as plain text
            string_io = io.StringIO()
            temp_console = RichConsole(file=string_io, force_terminal=False, no_color=True, width=120)
            temp_console.print(*args, **kwargs)
            plain_text = string_io.getvalue()
            
            # Write incrementally to file
            self._log_file.write(plain_text)
            self._log_file.flush()


def setup_logging(save_log: bool, log_dir: Path) -> tuple[Console, Path | None]:
    """
    Setup console with optional incremental file logging.
    
    Args:
        save_log: Whether to save output to file
        log_dir: Directory to save log files
    
    Returns:
        Tuple of (console, log_path or None)
    """
    global _log_file_handle
    
    if not save_log:
        return Console(), None
    
    # Create log directory
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate timestamped filename
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"simulation_{timestamp}.txt"
    
    # Open file for incremental writing
    _log_file_handle = open(log_path, "w", encoding="utf-8")
    
    # Create TeeConsole that writes to both terminal and file
    log_console = TeeConsole(log_file=_log_file_handle)
    
    return log_console, log_path


def save_log_file(console: Console, log_path: Path):
    """Finalize and close the log file."""
    global _log_file_handle
    if _log_file_handle:
        _log_file_handle.flush()
        _log_file_handle.close()
        _log_file_handle = None
        print(f"\n📄 Log saved to: {log_path}")


def load_agents(config_dir: Path, memory_dir: Path = None) -> list[BaseAgent]:
    """Load all agents from YAML configuration files."""
    agents = []
    
    # Create memory directory if specified
    if memory_dir:
        memory_dir.mkdir(parents=True, exist_ok=True)
    
    for yaml_file in config_dir.glob("*.yaml"):
        # Skip template/default files
        if yaml_file.name.startswith("DEFAULT"):
            continue
        
        try:
            # Pass memory directory for persistence
            memory_persist = str(memory_dir) if memory_dir else None
            agent = BaseAgent.from_yaml(str(yaml_file), memory_persist_dir=memory_persist)
            agents.append(agent)
            memory_count = agent.memory.count()
            console.print(f"  ✓ Loaded agent: {agent.config.name} ({memory_count} memories)")
        except Exception as e:
            console.print(f"  ✗ Failed to load {yaml_file.name}: {e}", style="red")
    
    return agents


def display_marketplace_state(marketplace: MarketplaceState, agents: list[BaseAgent]):
    """Display current marketplace state."""
    # Agents table
    agents_table = Table(title="Agents")
    agents_table.add_column("Name", style="cyan")
    agents_table.add_column("Balance", justify="right", style="green")
    agents_table.add_column("Inventory", style="yellow")
    
    for agent in agents:
        inv_str = ", ".join(
            f"{item['product']} ({item['quantity']})" 
            for item in agent.state.inventory
        ) or "Empty"
        agents_table.add_row(
            agent.config.name,
            f"${agent.state.balance:.2f}",
            inv_str
        )
    
    console.print(agents_table)
    
    # Listings table
    if marketplace.listings:
        listings_table = Table(title="Active Listings")
        listings_table.add_column("ID", style="dim")
        listings_table.add_column("Product", style="cyan")
        listings_table.add_column("Price", justify="right", style="green")
        listings_table.add_column("Seller", style="yellow")
        
        for listing in marketplace.get_active_listings():
            listings_table.add_row(
                listing.id,
                listing.product,
                f"${listing.asking_price:.2f}",
                listing.seller_name
            )
        
        console.print(listings_table)


def resume_from_checkpoint(checkpoint_file: str, agents: list, max_steps: int, ledger_path: str = None) -> dict:
    """
    Resume simulation from a checkpoint file.
    
    Args:
        checkpoint_file: Path to checkpoint JSON
        agents: List of loaded agents
        max_steps: Maximum steps to run
        ledger_path: Path for incremental ledger writes
    
    Returns:
        Final simulation state
    """
    from .simulation.checkpoint import (
        load_checkpoint,
        restore_agent_from_checkpoint,
        restore_marketplace_from_checkpoint,
        restore_warehouse_from_checkpoint,
        restore_want_ads_from_checkpoint,
    )
    from .marketplace.models import Warehouse, WantAdsBoard
    
    console.print(f"\n[bold yellow]Resuming from checkpoint: {checkpoint_file}[/bold yellow]")
    
    # Load checkpoint data
    checkpoint_data = load_checkpoint(checkpoint_file)
    
    # Create fresh marketplace and restore state
    marketplace = MarketplaceState()
    restore_marketplace_from_checkpoint(marketplace, checkpoint_data)
    
    # Restore agents
    console.print("\n[bold]Restoring agents...[/bold]")
    for agent in agents:
        agent_data = checkpoint_data["agents"].get(agent.config.id)
        if agent_data:
            restore_agent_from_checkpoint(agent, agent_data)
        else:
            console.print(f"  ⚠️ No checkpoint data for {agent.config.name}")
    
    # Get start step from checkpoint
    start_step = checkpoint_data["simulation"]["current_step"]
    
    console.print(f"\n[green]✓ Checkpoint restored. Resuming from step {start_step}[/green]")
    
    # Run simulation from checkpoint
    final_state = run_sim(
        agents=agents,
        marketplace=marketplace,
        max_steps=max_steps,
        start_step=start_step,
        ledger_path=ledger_path,
    )
    
    return final_state


def run_simulation():
    """Run the marketplace simulation."""
    global console  # Allow reassignment for logging
    settings = get_settings()
    
    # Parse command line arguments first (to check --save-log)
    parser = argparse.ArgumentParser(description="Run marketplace simulation")
    parser.add_argument("--steps", type=int, default=5, help="Number of simulation steps")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint file (JSON)")
    parser.add_argument("--list-checkpoints", action="store_true", help="List available checkpoints")
    parser.add_argument("--save-log", action="store_true", help="Save terminal output to timestamped .txt file")
    parser.add_argument("--log-dir", type=str, default=None, help="Directory for log files (default: from config)")
    args, _ = parser.parse_known_args()
    
    # Setup logging - use config path if not specified
    log_dir = Path(args.log_dir) if args.log_dir else Path(settings.marketplace.logs_dir)
    console, log_path = setup_logging(args.save_log, log_dir)
    
    # Also update graph.py's console for logging
    set_graph_console(console)
    
    console.print(Panel.fit(
        "[bold blue]Multi-Agent Marketplace Simulation[/bold blue]\n"
        "Autonomous agents trading in a simulated economy",
        border_style="blue"
    ))
    args, _ = parser.parse_known_args()
    
    # List checkpoints if requested
    if args.list_checkpoints:
        from .simulation.checkpoint import list_checkpoints
        checkpoints = list_checkpoints()
        if not checkpoints:
            console.print("[yellow]No checkpoints found in data/checkpoints/[/yellow]")
        else:
            console.print(f"\n[bold]Available checkpoints ({len(checkpoints)}):[/bold]")
            for cp in checkpoints:
                console.print(f"  • {cp['filename']} - Step {cp['step']}/{cp['max_steps']} ({cp['agents']} agents)")
        return
    
    # Load configuration
    config_dir = Path(settings.marketplace.agents_config_dir)
    
    # Memory persistence directory (None = in-memory only for now)
    # TODO: Fix ChromaDB persistence issues
    memory_dir = None  # Path(settings.marketplace.data_dir) / "memories"
    
    console.print("\n[bold]Loading agents...[/bold]")
    agents = load_agents(config_dir, memory_dir)
    
    if not agents:
        console.print("[red]No agents loaded! Please create agent YAML files in config/agents/[/red]")
        console.print(f"Config directory: {config_dir}")
        sys.exit(1)
    
    console.print(f"\n[green]Loaded {len(agents)} agents[/green]")
    
    # Create unique ledger path for this simulation (with timestamp like logs)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ledger_dir = Path(settings.marketplace.data_dir) / "ledgers"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = ledger_dir / f"ledger_{timestamp}.jsonl"
    console.print(f"[dim]📒 Ledger: {ledger_path}[/dim]")
    
    # Resume from checkpoint or start fresh
    if args.resume:
        final_state = resume_from_checkpoint(args.resume, agents, args.steps, str(ledger_path))
    else:
        # Initialize marketplace
        marketplace = MarketplaceState()
        
        # Display initial state
        console.print("\n[bold]Initial State:[/bold]")
        display_marketplace_state(marketplace, agents)
        
        # Run the simulation
        console.print(f"\n[bold]Running simulation for {args.steps} steps...[/bold]")
        
        final_state = run_sim(
            agents=agents,
            marketplace=marketplace,
            max_steps=args.steps,
            ledger_path=str(ledger_path),
        )
    
    # Display final state
    console.print("\n[bold]Final State:[/bold]")
    display_marketplace_state(final_state["marketplace"], list(final_state["agents"].values()))
    
    # Show transactions summary
    completed = final_state["marketplace"].completed_transactions
    if completed:
        console.print(f"\n[bold green]Completed {len(completed)} transaction(s):[/bold green]")
        for tx in completed:
            console.print(f"  • {tx.buyer_name} bought {tx.product} from {tx.seller_name} for ${tx.final_price:.2f}")
    
    console.print(f"\n[dim]📒 Ledger saved incrementally to: {ledger_path}[/dim]")
    
    # Save log file if requested
    if log_path:
        save_log_file(console, log_path)


if __name__ == "__main__":
    run_simulation()
