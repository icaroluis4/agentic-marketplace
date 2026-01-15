# Multi-Agent Marketplace Simulation

A marketplace simulation where autonomous AI agents buy, sell, and negotiate with emergent economic behaviors.

## Overview

This project implements a multi-agent system where 10 agents with distinct personalities participate in a simulated marketplace. Agents make autonomous decisions based on their personality traits, memories of past interactions, and current market conditions.

**Key Features:**
- Emergent pricing through individual agent decisions (no global price rules)
- Semantic memory retrieval using ChromaDB
- Real-time negotiation between agents
- Wholesale warehouse system with access requirements
- Public want ads for buyer demand visibility
- Checkpoint system for simulation reproducibility

## Architecture

```
+------------------+     +-----------------+     +------------------+
|   Agent Layer    |     | Marketplace     |     |   Memory Layer   |
|                  |     |                 |     |                  |
| - Personality    |<--->| - Listings      |<--->| - ChromaDB       |
| - State/Balance  |     | - Negotiations  |     | - Semantic Search|
| - Inventory      |     | - Transactions  |     | - Short-term     |
| - Decision Logic |     | - Warehouse     |     |   Scratch        |
+--------+---------+     +--------+--------+     +------------------+
         |                        |
         v                        v
+------------------+     +-----------------+
|   Tools Layer    |     |   Persistence   |
|                  |     |                 |
| - create_listing |     | - Ledger (JSONL)|
| - make_offer     |     | - Checkpoints   |
| - respond_offer  |     | - Logs          |
| - browse_warehouse|    |                 |
| - post_want_ad   |     |                 |
+------------------+     +-----------------+
         |
         v
+------------------+
|   LLM Provider   |
| (Groq / Gemini)  |
+------------------+
```

**Simulation Flow:**
1. Each step, agents are shuffled and act in sequence
2. Agent retrieves relevant memories via semantic search
3. LLM decides action based on personality + context + memories
4. Tool executes action, updates marketplace state
5. Memories are created from significant events

## Project Structure

```
generative_marketplace/
|-- README.md
|-- Dockerfile
|-- .env.example
|-- .gitignore
|
|-- config/
|   +-- agents/                  # 10 YAML agent configurations
|       |-- christopher_simple.yaml
|       |-- david_trader.yaml
|       |-- emma_economic.yaml
|       |-- ...
|
|-- data/
|   |-- ledger.jsonl             # Transaction history
|   |-- checkpoints/             # Simulation snapshots
|   |-- logs/                    # Simulation output logs
|   +-- memories/                # ChromaDB persistence
|
+-- src/
    |-- main.py                  # Entry point
    |-- config.py                # Settings management
    |-- requirements.txt
    |
    |-- agents/
    |   |-- base.py              # BaseAgent class
    |   |-- memory.py            # ChromaDB memory system
    |   +-- prompts.py           # Agent prompt templates
    |
    |-- marketplace/
    |   +-- models.py            # Listing, Negotiation, Transaction
    |
    |-- simulation/
    |   |-- graph.py             # LangGraph orchestration
    |   +-- checkpoint.py        # Save/restore state
    |
    +-- tools/
        +-- marketplace.py       # Agent tools (10 tools)
```

## Tech Stack

| Component | Technology |
|-----------|------------|
| Orchestration | LangGraph |
| LLM | Groq (llama-3.3-70b) / Google Gemini |
| Memory | ChromaDB |
| Data Validation | Pydantic |
| Configuration | YAML + python-dotenv |
| Output | Rich (terminal formatting) |

## Setup

**Requirements:** Python 3.11+

```bash
# Clone and enter directory
git clone <repository-url>
cd generative_marketplace

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r src/requirements.txt

# Configure API key
cp .env.example .env
# Edit .env and add your GROQ_API_KEY or GOOGLE_API_KEY
```

**.env configuration:**
```
LLM_GROQ_API_KEY=your_groq_api_key
# or
LLM_GOOGLE_API_KEY=your_google_api_key
```

## Running the Simulation

```bash
# Basic run (5 steps)
python -m src.main

# Extended run with logging
python -m src.main --steps 20 --save-log

# List available checkpoints
python -m src.main --list-checkpoints

# Resume from checkpoint
python -m src.main --resume data/checkpoints/checkpoint_step_10.json

# Resume and continue for 15 more steps
python -m src.main --resume data/checkpoints/checkpoint_step_10.json --steps 15
```

**Checkpoint Types:**
- **`step_*.json`**: Intermediate checkpoints saved during simulation (e.g., `step_0005_*.json` = stopped at step 5)
- **`final_*.json`**: Final checkpoints saved when simulation completes (e.g., `final_*.json` = completed run)

**Resume behavior:**
- If you don't specify `--steps`, the default is **5 steps**
- `--resume final_*.json` → Resume from final state and run 5 more steps
- `--resume step_0005_*.json --steps 15` → Resume from step 5 and run 15 more steps (reaching step 20)

**CLI Options:**
| Flag | Description |
|------|-------------|
| `--steps N` | Number of simulation steps (default: 5) |
| `--save-log` | Save output to timestamped log file |
| `--resume FILE` | Resume from checkpoint JSON |
| `--list-checkpoints` | List available checkpoints |

## Agents

10 agents with distinct personalities and trading strategies:

| Agent | Profile | Starting Balance |
|-------|---------|------------------|
| Christopher Brown | Tech seller, quality-focused | $500 |
| David Scott | Day trader, quick profits | $1500 |
| Emma Miller | Budget buyer, aggressive negotiator | $300 |
| James Wilson | Wealthy buyer, values time over money | $5000 |
| Jennifer Hayes | Practical consumer, researches before buying | $1000 |
| Margaret Stone | Collector, pays premium for rare items | $3000 |
| Michael Thompson | Clothing seller, flexible on price | $800 |
| Rachel Johnson | Balanced buyer, fair price seeker | $1200 |
| Richard Graham | Book seller, discounts for students | $400 |
| Victoria Anderson | Speculator, buys to resell | $2000 |

## Design Philosophy

This simulation prioritizes **emergent behavior** over hardcoded rules:

- **No fixed agent types** - Any agent can buy or sell based on context
- **No global price rules** - Prices emerge from individual decisions
- **No importance scores in memories** - Pure semantic similarity retrieval
- **Factual information only** - System provides data, agents interpret


## Output

**Transaction Ledger** (`data/ledger.jsonl`):
```json
{
  "transaction_id": "abc123",
  "timestamp": "2026-01-14T15:30:00",
  "step": 12,
  "buyer": {"id": "emma_economic", "name": "Emma Miller"},
  "seller": {"id": "michael_clothing", "name": "Michael Thompson"},
  "product": "Leather Jacket",
  "final_price": 120.00,
  "original_price": 150.00,
  "discount_percent": 20.0
}
```

**Simulation Logs** show agent reasoning, memory retrieval, and tool calls for each step.

## Evaluation Criteria Addressed

### 1. Correctness & Functionality
- Complete end-to-end simulation with buy/sell/negotiate cycles
- Transaction ledger tracks all completed sales
- Checkpoint system enables reproducible runs

### 2. Architecture & Code Quality
- Clear module separation: agents, marketplace, simulation, tools
- Pydantic models for data validation
- Configuration externalized to YAML and .env

### 3. Autonomy & Agent Behavior
- 10 agents with distinct personalities defined in YAML
- Memory-based decision making (not scripted)
- Emergent negotiation patterns

### 4. Observability & Documentation
- Rich terminal output with step-by-step agent actions
- Memory retrieval visibility in logs
- `--save-log` flag for persistent logs
- Checkpoint snapshots for debugging

## Design Decisions

This section documents key architectural decisions that support **emergent behavior** while providing realistic market mechanics.

### Dual Memory System (Long-term + Short-term)

Inspired by human cognition, agents have two memory layers:

| Memory Type | Storage | Duration | Purpose |
|-------------|---------|----------|---------|
| **Long-term** | ChromaDB | Permanent | Past transactions, learned lessons, relationship history |
| **Short-term (Scratch)** | In-memory | 2-3 steps | Recent observations from browsing warehouse/want ads |

**Why?** Without short-term memory, agents would forget what they just observed:
```
Step 4: David browses warehouse → sees Headphones at $113
Step 5: David acts → has NO memory of warehouse prices
```

The scratch memory solves this by keeping recent observations fresh in the agent's context, while avoiding pollution of the long-term semantic memory with transient data.

### Wholesale Warehouse System

A central warehouse provides wholesale inventory to **qualified sellers only**:

| Aspect | Design Choice |
|--------|---------------|
| **Access Requirement** | Must have sold ≥1 product |
| **Pricing** | 10-50% below market (random margin) |
| **Restocking** | Every 5 simulation steps |
| **Purchase Limit** | Unlimited (agent decides) |

**Why access gates?** Creates a natural progression:
1. New agents must first sell from initial inventory
2. Successful sellers unlock wholesale access
3. This creates competitive advantage for active traders

**Emergent behavior enabled:**
- Agents strategize to unlock warehouse access
- Price arbitrage opportunities emerge naturally
- Market supply depends on agent activity, not global rules

### Public Want Ads (Demand Visibility)

Buyers can post **want ads** announcing what they're looking for:

| Aspect | Design Choice |
|--------|---------------|
| **Limit** | 1 active want ad per agent |
| **Budget Visibility** | Hidden (only product + message shown) |
| **Expiration** | Manual removal by agent |
| **Purpose** | Signal demand to potential sellers |

**Why no budget visibility?** Preserves negotiation dynamics, sellers see demand exists but must discover price through offers.

**Expected economic cycle:**
```
Buyer posts want ad → Seller sees demand → Seller sources from warehouse
→ Seller creates listing → Negotiation → Transaction
→ Seller gains warehouse access → Cycle continues
```

### What Was Deliberately Avoided

Following the [Generative Agents](https://github.com/joonspk-research/generative_agents) philosophy:

|  Avoided |  Used Instead |
|-----------|-----------------|
| Fixed agent types (`type: "seller"`) | Fluid roles from personality narratives |
| Numeric decision params (`max_discount: 10%`) | Natural language personality traits |
| Importance scores in memories | Pure semantic similarity retrieval |
| Global supply/demand price rules | Individual agent pricing decisions |
| Prescriptive prompts ("you should...") | Factual context ("market shows...") |

**Core principle:** The system provides **facts**, agents **interpret**. This ensures behaviors emerge from LLM reasoning, not hardcoded rules.

---

F

## References

- [Generative Agents: Interactive Simulacra of Human Behavior](https://github.com/joonspk-research/generative_agents)
- [Agent Laboratory](https://agentlaboratory.github.io/)
- [LangGraph Documentation](https://langchain-ai.github.io/langgraph/)

