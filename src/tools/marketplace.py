"""
Marketplace tools for agents.

These tools allow agents to interact with the marketplace.
"""

from typing import Optional
from langchain_core.tools import tool


def get_marketplace_tools(marketplace, agent, current_step: int = 0, warehouse=None, want_ads_board=None):
    """
    Create tools bound to a specific marketplace and agent context.
    
    Tools are created as closures to capture marketplace and agent state.
    
    Args:
        marketplace: The marketplace state
        agent: The agent using these tools
        current_step: Current simulation step (for tracking negotiation activity)
        warehouse: The warehouse (Central Warehouse) for wholesale purchases
        want_ads_board: The public want ads board
    """
    
    @tool
    def search_listings(product: Optional[str] = None) -> list[dict]:
        """
        Search for active listings in the marketplace.
        
        Args:
            product: Optional product name to filter by (partial match)
        
        Returns:
            List of listings with public information (id, seller, product, price)
        """
        listings = marketplace.get_active_listings(category=product)
        results = [listing.to_display() for listing in listings]
        
        # Save to short-term memory (scratch) for context retention
        if results:
            observations = agent.get_scratch("recent_observations", [])
            obs_text = f"Searched listings" + (f" for '{product}'" if product else "") + ": "
            obs_text += ", ".join([f"{r['product']} by {r['seller']} at ${r['price']:.2f}" for r in results[:3]])
            if len(results) > 3:
                obs_text += f" (+{len(results)-3} more)"
            observations.append({"step": current_step, "text": obs_text})
            agent.update_scratch("recent_observations", observations[-10:])  # Keep last 10
        
        return results
    
    @tool
    def create_listing(product: str, price: float, description: str = "") -> dict:
        """
        Create a new listing to sell a product.
        
        Args:
            product: Name of the product to sell
            price: Asking price in $
            description: Optional description
        
        Returns:
            Confirmation with listing ID
        """
        from ..marketplace.models import Listing
        
        # Check if agent has the product in inventory
        inventory = agent.state.inventory
        product_in_inv = None
        for item in inventory:
            if product.lower() in item.get("product", "").lower():
                product_in_inv = item
                break
        
        if not product_in_inv:
            return {"error": f"You don't have {product} in your inventory"}
        
        if product_in_inv.get("quantity", 0) < 1:
            return {"error": f"You don't have enough {product} to sell"}
        
        listing = Listing(
            seller_id=agent.config.id,
            seller_name=agent.config.name,
            product=product_in_inv.get("product", product),
            description=description,
            asking_price=price,
            unit_cost=product_in_inv.get("unit_cost", 0),
        )
        
        listing_id = marketplace.add_listing(listing)
        return {
            "success": True,
            "listing_id": listing_id,
            "product": listing.product,
            "price": price,
        }
    
    @tool
    def make_offer(listing_id: str, offer_price: float, message: str = "") -> dict:
        """
        Make an offer on a listing to start negotiation.
        
        Args:
            listing_id: ID of the listing to make offer on
            offer_price: Your offer price in $
            message: Optional message to the seller
        
        Returns:
            Negotiation status
        """
        listing = marketplace.get_listing(listing_id)
        if not listing:
            return {"error": f"Listing {listing_id} not found"}
        
        if listing.seller_id == agent.config.id:
            return {"error": "You cannot make an offer on your own listing"}
        
        if agent.state.balance < offer_price:
            return {"error": f"Insufficient balance. You have ${agent.state.balance:.2f}"}
        
        negotiation = marketplace.start_negotiation(
            listing_id=listing_id,
            buyer_id=agent.config.id,
            buyer_name=agent.config.name,
            initial_offer=offer_price,
        )
        
        return {
            "success": True,
            "negotiation_id": negotiation.id,
            "listing_id": listing_id,
            "seller": listing.seller_name,
            "asking_price": listing.asking_price,
            "your_offer": offer_price,
            "status": "pending_seller_response",
        }
    
    @tool
    def respond_to_offer(negotiation_id: str, action: str, counter_price: Optional[float] = None, message: str = "") -> dict:
        """
        Respond to an offer on your listing.
        
        Args:
            negotiation_id: ID of the negotiation
            action: One of 'accept', 'reject', or 'counter'
            counter_price: Required if action is 'counter'
            message: Optional message to the buyer
        
        Returns:
            Result of the response
        """
        negotiation = marketplace.negotiations.get(negotiation_id)
        if not negotiation:
            return {"error": f"Negotiation {negotiation_id} not found"}
        
        if negotiation.seller_id != agent.config.id:
            return {"error": "This negotiation is not for your listing"}
        
        if negotiation.status != "open" and getattr(negotiation.status, 'value', negotiation.status) != "open":
            return {"error": f"Negotiation is {negotiation.status}, cannot respond"}
        
        # Check if it's seller's turn (last action was by buyer)
        if negotiation.rounds:
            last_actor = negotiation.rounds[-1].actor
            if last_actor == agent.config.name and action != "reject":
                return {"error": f"Waiting for {negotiation.buyer_name} to respond. You already made the last move."}
        
        if action == "accept":
            final_price = negotiation.current_offer
            
            # Validate buyer has sufficient balance
            buyer_balance = marketplace.get_agent_balance(negotiation.buyer_id)
            if buyer_balance is not None and buyer_balance < final_price:
                return {"error": f"Cannot accept: buyer {negotiation.buyer_name} has insufficient balance (${buyer_balance:.2f} < ${final_price:.2f})"}
            
            transaction = marketplace.complete_transaction(negotiation, final_price)
            negotiation.add_round(agent.config.name, "accept", final_price, step=current_step)
            
            return {
                "success": True,
                "action": "accepted",
                "transaction_id": transaction.id,
                "final_price": final_price,
                "product": negotiation.product,
            }
        
        elif action == "reject":
            negotiation.status = "rejected"
            negotiation.add_round(agent.config.name, "reject", message=message, step=current_step)
            return {
                "success": True,
                "action": "rejected",
                "negotiation_id": negotiation_id,
            }
        
        elif action == "counter":
            if counter_price is None:
                return {"error": "counter_price is required for counter action"}
            
            negotiation.add_round(agent.config.name, "counter", counter_price, message, step=current_step)
            return {
                "success": True,
                "action": "counter",
                "negotiation_id": negotiation_id,
                "counter_price": counter_price,
                "status": "pending_buyer_response",
            }
        
        return {"error": f"Invalid action: {action}. Use 'accept', 'reject', or 'counter'"}
    
    @tool
    def check_my_negotiations() -> list[dict]:
        """
        Check all negotiations involving you (as buyer or seller).
        
        Returns:
            List of active negotiations with their current status and full history
        """
        my_negotiations = []
        for neg_id, neg in marketplace.negotiations.items():
            if neg.buyer_id == agent.config.id or neg.seller_id == agent.config.id:
                role = "buyer" if neg.buyer_id == agent.config.id else "seller"
                
                # Build history with clear attribution
                history = []
                for r in neg.rounds:
                    history.append({
                        "actor": r.actor,
                        "action": r.action,
                        "price": r.price,
                        "message": r.message or None,
                    })
                
                # Determine who should act next
                last_actor = neg.rounds[-1].actor if neg.rounds else None
                last_action = neg.rounds[-1].action if neg.rounds else None
                
                if last_action in ["accept", "reject"]:
                    waiting_for = None  # Negotiation ended
                elif last_actor == agent.config.name:
                    waiting_for = neg.seller_name if role == "buyer" else neg.buyer_name
                else:
                    waiting_for = "you"
                
                my_negotiations.append({
                    "negotiation_id": neg_id,
                    "role": role,
                    "product": neg.product,
                    "asking_price": neg.asking_price,
                    "current_offer": neg.current_offer,
                    "status": neg.status.value if hasattr(neg.status, 'value') else neg.status,
                    "counterparty": neg.seller_name if role == "buyer" else neg.buyer_name,
                    "history": history,
                    "last_action_by": last_actor,
                    "waiting_for": waiting_for,
                })
        
        # Save to short-term memory (scratch) for context retention
        if my_negotiations:
            observations = agent.get_scratch("recent_observations", [])
            
            # Summarize pending negotiations (where it's your turn)
            pending = [n for n in my_negotiations if n["waiting_for"] == "you" and n["status"] == "open"]
            waiting = [n for n in my_negotiations if n["waiting_for"] != "you" and n["waiting_for"] is not None and n["status"] == "open"]
            
            obs_parts = []
            if pending:
                pending_str = ", ".join([f"{n['product']} with {n['counterparty']} (${n['current_offer']:.2f})" for n in pending[:3]])
                obs_parts.append(f"PENDING YOUR RESPONSE: {pending_str}")
            if waiting:
                waiting_str = ", ".join([f"{n['product']} with {n['counterparty']}" for n in waiting[:3]])
                obs_parts.append(f"Waiting for response: {waiting_str}")
            
            if obs_parts:
                obs_text = "Checked negotiations - " + "; ".join(obs_parts)
                observations.append({"step": current_step, "text": obs_text})
                agent.update_scratch("recent_observations", observations[-10:])
        
        return my_negotiations
    
    @tool
    def respond_to_counter(negotiation_id: str, action: str, counter_price: Optional[float] = None, message: str = "") -> dict:
        """
        Respond to a seller's counter-offer (for buyers).
        
        Args:
            negotiation_id: ID of the negotiation
            action: One of 'accept', 'reject', or 'counter'
            counter_price: Required if action is 'counter'
            message: Optional message to the seller
        
        Returns:
            Result of the response
        """
        negotiation = marketplace.negotiations.get(negotiation_id)
        if not negotiation:
            return {"error": f"Negotiation {negotiation_id} not found"}
        
        if negotiation.buyer_id != agent.config.id:
            return {"error": "You are not the buyer in this negotiation"}
        
        if negotiation.status != "open" and negotiation.status.value != "open":
            return {"error": f"Negotiation is {negotiation.status}, cannot respond"}
        
        if action == "accept":
            # Complete the transaction
            final_price = negotiation.current_offer
            
            if agent.state.balance < final_price:
                return {"error": f"Insufficient balance. You have ${agent.state.balance:.2f}, need ${final_price:.2f}"}
            
            transaction = marketplace.complete_transaction(negotiation, final_price)
            negotiation.add_round(agent.config.name, "accept", final_price, message, step=current_step)
            
            return {
                "success": True,
                "action": "accepted",
                "transaction_id": transaction.id,
                "final_price": final_price,
                "product": negotiation.product,
                "role": "buyer",
            }
        
        elif action == "reject":
            negotiation.status = "rejected"
            negotiation.add_round(agent.config.name, "reject", message=message, step=current_step)
            return {
                "success": True,
                "action": "rejected",
                "negotiation_id": negotiation_id,
            }
        
        elif action == "counter":
            if counter_price is None:
                return {"error": "counter_price is required for counter action"}
            
            if agent.state.balance < counter_price:
                return {"error": f"Insufficient balance for this counter-offer. You have ${agent.state.balance:.2f}"}
            
            negotiation.add_round(agent.config.name, "counter", counter_price, message, step=current_step)
            return {
                "success": True,
                "action": "counter",
                "negotiation_id": negotiation_id,
                "counter_price": counter_price,
                "status": "pending_seller_response",
            }
        
        return {"error": f"Invalid action: {action}. Use 'accept', 'reject', or 'counter'"}
    
    @tool
    def wait() -> dict:
        """
        Do nothing this turn. Use when no action is needed.
        
        Returns:
            Confirmation of waiting
        """
        return {"action": "wait", "message": "Waiting for better opportunities"}
    
    # ==========================================================================
    # WAREHOUSE TOOLS (Central Warehouse)
    # ==========================================================================
    
    @tool
    def browse_warehouse() -> dict:
        """
        Browse products available at the Central Warehouse (wholesale supplier).
        
        Access requirement: You must have sold at least 1 product to access the warehouse.
        
        Returns:
            List of available products with wholesale prices, or access denied message.
        """
        if warehouse is None:
            return {"error": "Warehouse not available in this simulation"}
        
        if not agent.state.has_warehouse_access():
            return {
                "access_denied": True,
                "message": "You don't have access to Central Warehouse yet. Sell at least 1 product to unlock wholesale purchasing.",
                "your_sales_count": agent.state.total_sales_count,
                "required_sales": 1,
            }
        
        items = warehouse.get_available_items()
        
        # Save to short-term memory (scratch) for context retention
        if items:
            observations = agent.get_scratch("recent_observations", [])
            obs_text = "Browsed warehouse: "
            obs_text += ", ".join([f"{i['product']} at ${i['wholesale_price']:.2f}" for i in items[:5]])
            if len(items) > 5:
                obs_text += f" (+{len(items)-5} more)"
            observations.append({"step": current_step, "text": obs_text})
            agent.update_scratch("recent_observations", observations[-10:])
        
        return {
            "warehouse": "Central Warehouse",
            "your_access": True,
            "your_sales_count": agent.state.total_sales_count,
            "catalog": items,
        }
    
    @tool
    def buy_from_warehouse(product: str, quantity: int = 1) -> dict:
        """
        Buy products at wholesale price from Central Warehouse to resell.
        
        Access requirement: You must have sold at least 1 product.
        
        Args:
            product: Name of the product to buy (partial match allowed)
            quantity: How many units to buy
        
        Returns:
            Transaction result or access denied message.
        """
        if warehouse is None:
            return {"error": "Warehouse not available in this simulation"}
        
        if not agent.state.has_warehouse_access():
            return {
                "access_denied": True,
                "message": "You don't have access to Central Warehouse yet. Sell at least 1 product to unlock wholesale purchasing.",
            }
        
        result = warehouse.buy_item(product, quantity, agent.state.balance)
        
        if result.get("success"):
            # Deduct from agent's balance
            agent.state.balance -= result["total_cost"]
            
            # Add to agent's inventory
            product_name = result["product"]
            unit_price = result["unit_price"]
            
            # Check if product already in inventory
            found = False
            for item in agent.state.inventory:
                if item.get("product", "").lower() == product_name.lower():
                    item["quantity"] = item.get("quantity", 0) + quantity
                    found = True
                    break
            
            if not found:
                agent.state.inventory.append({
                    "product": product_name,
                    "quantity": quantity,
                    "unit_cost": unit_price,
                })
            
            return {
                "success": True,
                "product": product_name,
                "quantity": quantity,
                "unit_price": unit_price,
                "total_cost": result["total_cost"],
                "new_balance": agent.state.balance,
                "remaining_stock": result["remaining_stock"],
            }
        
        return result
    
    # ==========================================================================
    # WANT ADS TOOLS (Wishlist Pública)
    # ==========================================================================
    
    @tool
    def post_want_ad(product: str, message: str = "") -> dict:
        """
        Post a public want ad to let sellers know what you're looking for.
        
        You can only have ONE active want ad at a time.
        Your budget is NOT shown - only the product and your message.
        
        Args:
            product: What you're looking for (e.g., "Fone Bluetooth")
            message: Optional details (e.g., "Precisa estar em bom estado")
        
        Returns:
            Confirmation or error if you already have an active ad.
        """
        if want_ads_board is None:
            return {"error": "Want ads board not available in this simulation"}
        
        return want_ads_board.post_ad(
            buyer_id=agent.config.id,
            buyer_name=agent.config.name,
            product=product,
            message=message,
            step=current_step,
        )
    
    @tool
    def view_want_ads() -> list[dict]:
        """
        View all public want ads from buyers.
        
        Use this to see what products are in demand.
        Sellers can use this information to decide what to stock or list.
        
        Returns:
            List of want ads with buyer name, product wanted, and message.
        """
        if want_ads_board is None:
            return []
        
        ads = want_ads_board.get_all_ads()
        
        # Save to short-term memory (scratch) for context retention
        if ads:
            observations = agent.get_scratch("recent_observations", [])
            obs_text = "Viewed want ads: "
            obs_text += ", ".join([f"{ad['buyer']} wants '{ad['product']}'" for ad in ads[:4]])
            if len(ads) > 4:
                obs_text += f" (+{len(ads)-4} more)"
            observations.append({"step": current_step, "text": obs_text})
            agent.update_scratch("recent_observations", observations[-10:])
        
        return ads
    
    @tool
    def remove_want_ad() -> dict:
        """
        Remove your current want ad.
        
        Use this when you no longer need the product or have purchased it.
        
        Returns:
            Confirmation of removal.
        """
        if want_ads_board is None:
            return {"error": "Want ads board not available in this simulation"}
        
        return want_ads_board.remove_ad(agent.config.id)
    
    return [
        search_listings, create_listing, make_offer, respond_to_offer, 
        respond_to_counter, check_my_negotiations, wait,
        browse_warehouse, buy_from_warehouse,
        post_want_ad, view_want_ads, remove_want_ad,
    ]