"""
Prompt templates for marketplace agents.

These prompts guide agent decisions WITHOUT hardcoded rules.
The LLM interprets the agent's personality to make decisions.
"""

# =============================================================================
# NEGOTIATION PROMPTS
# =============================================================================

DECIDE_TO_BUY_PROMPT = """
You are browsing the marketplace and see this listing:

LISTING:
- Product: {product_name}
- Price: ${price:.2f}
- Seller: {seller_name}
- Description: {description}

YOUR RELEVANT MEMORIES:
{retrieved_memories}

YOUR CURRENT SITUATION:
- Balance: ${balance:.2f}
- Current needs: {needs}

Based on your personality and the information above, decide:
1. Do you want to buy this product? (yes/no)
2. If yes, would you pay the asking price or make a lower offer?
3. What's your reasoning?

Respond in JSON format:
{{
    "decision": "buy" | "offer" | "pass",
    "offer_price": <number if making offer, null otherwise>,
    "reasoning": "<your thought process as {agent_name}>"
}}
"""

RESPOND_TO_OFFER_PROMPT = """
You received an offer for your product:

YOUR LISTING:
- Product: {product_name}
- Your asking price: ${asking_price:.2f}
- Your cost: ${unit_cost:.2f}

OFFER RECEIVED:
- Buyer: {buyer_name}
- Offer: ${offer_price:.2f}
- Message: {buyer_message}

YOUR RELEVANT MEMORIES:
{retrieved_memories}

NEGOTIATION HISTORY:
{negotiation_history}

YOUR CURRENT SITUATION:
- Balance: ${balance:.2f}
- How long this product has been listed: {days_listed} steps

Based on your personality and the information above, decide:
1. Accept the offer as-is?
2. Reject completely?
3. Counter-offer with a different price?

Respond in JSON format:
{{
    "decision": "accept" | "reject" | "counter",
    "counter_price": <number if countering, null otherwise>,
    "message": "<what you say to the buyer>",
    "reasoning": "<your thought process as {agent_name}>"
}}
"""

COUNTER_OFFER_RESPONSE_PROMPT = """
The seller responded to your offer:

PRODUCT: {product_name}
YOUR ORIGINAL OFFER: ${your_offer:.2f}
SELLER'S RESPONSE: {seller_decision}
{counter_info}

SELLER'S MESSAGE: {seller_message}

YOUR RELEVANT MEMORIES:
{retrieved_memories}

NEGOTIATION HISTORY:
{negotiation_history}

YOUR CURRENT SITUATION:
- Balance: ${balance:.2f}
- How much you wanted this product: {desire_level}

Based on your personality, decide:
1. Accept the counter-offer?
2. Make a new counter-offer?
3. Walk away from this deal?

Respond in JSON format:
{{
    "decision": "accept" | "counter" | "walk_away",
    "counter_price": <number if countering, null otherwise>,
    "message": "<what you say to the seller>",
    "reasoning": "<your thought process as {agent_name}>"
}}
"""

# =============================================================================
# LISTING PROMPTS
# =============================================================================

CREATE_LISTING_PROMPT = """
You want to sell a product from your inventory.

PRODUCT TO SELL:
- Name: {product_name}
- Your cost: ${unit_cost:.2f}
- Quantity available: {quantity}

YOUR RELEVANT MEMORIES:
{retrieved_memories}

CURRENT MARKET (similar products):
{market_context}

YOUR CURRENT SITUATION:
- Balance: ${balance:.2f}
- Urgency to sell: {urgency}

Based on your personality and market knowledge, decide:
1. What price to list this product for?
2. How would you describe it to attract buyers?

Respond in JSON format:
{{
    "asking_price": <number>,
    "description": "<product description>",
    "reasoning": "<your thought process as {agent_name}>"
}}
"""

# =============================================================================
# REFLECTION PROMPTS
# =============================================================================

POST_TRANSACTION_REFLECTION_PROMPT = """
A transaction just completed:

TRANSACTION:
- Type: {transaction_type}
- Product: {product_name}
- Price: ${final_price:.2f}
- Other party: {other_party}
- Your role: {your_role}

{profit_loss_info}

Reflect on this transaction. What did you learn? How does this affect your future decisions?

Write a brief reflection (1-2 sentences) that will be stored in your memory.
"""

MARKET_OBSERVATION_PROMPT = """
You're observing the marketplace activity:

CURRENT LISTINGS:
{active_listings}

RECENT TRANSACTIONS:
{recent_transactions}

YOUR RELEVANT MEMORIES:
{retrieved_memories}

Based on what you see, what observations would you note for future reference?
Write 1-2 brief observations about market conditions, prices, or opportunities.
"""

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def format_negotiation_history(history: list[dict]) -> str:
    """Format negotiation history for prompts."""
    if not history:
        return "This is the first interaction."
    
    lines = []
    for i, entry in enumerate(history, 1):
        actor = entry.get("actor", "Unknown")
        action = entry.get("action", "unknown")
        price = entry.get("price")
        message = entry.get("message", "")
        
        price_str = f" at ${price:.2f}" if price else ""
        lines.append(f"Round {i}: {actor} {action}{price_str}")
        if message:
            lines.append(f"  → \"{message}\"")
    
    return "\n".join(lines)


def format_market_context(listings: list[dict]) -> str:
    """Format market listings for context."""
    if not listings:
        return "No similar products currently listed."
    
    lines = []
    for listing in listings:
        product = listing.get("product", "Unknown")
        price = listing.get("price", 0)
        seller = listing.get("seller", "Unknown")
        lines.append(f"- {product}: ${price:.2f} (by {seller})")
    
    return "\n".join(lines)
