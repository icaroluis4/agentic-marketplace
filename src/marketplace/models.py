"""
Pydantic models for the marketplace.

Defines data structures for listings, transactions, and the ledger.
"""

from datetime import datetime
from enum import Enum
from typing import Optional
from uuid import uuid4

from pydantic import BaseModel, Field


class TransactionStatus(str, Enum):
    """Status of a transaction."""
    PENDING = "pending"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class NegotiationStatus(str, Enum):
    """Status of a negotiation."""
    OPEN = "open"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    EXPIRED = "expired"
    ITEM_SOLD = "item_sold"  # Item was sold to another buyer


class ListingStatus(str, Enum):
    """Status of a listing."""
    ACTIVE = "active"
    SOLD = "sold"
    CANCELLED = "cancelled"
    EXPIRED = "expired"


# =============================================================================
# LISTING MODELS
# =============================================================================

class Listing(BaseModel):
    """A product listing in the marketplace."""
    
    id: str = Field(default_factory=lambda: str(uuid4())[:8])
    seller_id: str
    seller_name: str
    product: str
    description: str = ""
    asking_price: float
    quantity: int = 1
    unit_cost: float = 0.0  # Seller's cost (for their reference)
    status: ListingStatus = ListingStatus.ACTIVE
    created_at: datetime = Field(default_factory=datetime.now)
    step_created: int = 0
    
    def to_display(self) -> dict:
        """Return listing info safe to show to buyers (without cost)."""
        return {
            "id": self.id,
            "seller": self.seller_name,
            "product": self.product,
            "description": self.description,
            "price": self.asking_price,
            "quantity": self.quantity,
        }


# =============================================================================
# NEGOTIATION MODELS
# =============================================================================

class NegotiationRound(BaseModel):
    """A single round in a negotiation."""
    
    round_number: int
    actor: str  # Who made this move
    action: str  # "offer", "counter", "accept", "reject", "walk_away"
    price: Optional[float] = None
    message: str = ""
    timestamp: datetime = Field(default_factory=datetime.now)


class Negotiation(BaseModel):
    """A negotiation between buyer and seller."""
    
    id: str = Field(default_factory=lambda: str(uuid4())[:8])
    listing_id: str
    buyer_id: str
    buyer_name: str
    seller_id: str
    seller_name: str
    product: str
    asking_price: float  # Original listing price
    current_offer: float  # Most recent offer/counter
    status: NegotiationStatus = NegotiationStatus.OPEN
    rounds: list[NegotiationRound] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)
    step_created: int = 0
    last_action_step: int = 0  # Step of the last action (for expiration tracking)
    
    def add_round(self, actor: str, action: str, price: float = None, message: str = "", step: int = 0):
        """Add a negotiation round."""
        round_num = len(self.rounds) + 1
        self.rounds.append(NegotiationRound(
            round_number=round_num,
            actor=actor,
            action=action,
            price=price,
            message=message,
        ))
        if price is not None:
            self.current_offer = price
        if step > 0:
            self.last_action_step = step
    
    def get_history(self) -> list[dict]:
        """Get negotiation history for prompts."""
        return [
            {
                "actor": r.actor,
                "action": r.action,
                "price": r.price,
                "message": r.message,
            }
            for r in self.rounds
        ]


# =============================================================================
# TRANSACTION MODELS
# =============================================================================

class Transaction(BaseModel):
    """A completed transaction in the marketplace."""
    
    id: str = Field(default_factory=lambda: str(uuid4())[:8])
    listing_id: str
    negotiation_id: Optional[str] = None
    buyer_id: str
    buyer_name: str
    seller_id: str
    seller_name: str
    product: str
    quantity: int = 1
    final_price: float
    original_asking_price: float
    seller_cost: float = 0.0  # For analytics
    status: TransactionStatus = TransactionStatus.COMPLETED
    step: int = 0  # Simulation step when completed
    timestamp: datetime = Field(default_factory=datetime.now)
    
    @property
    def seller_profit(self) -> float:
        """Calculate seller's profit."""
        return self.final_price - self.seller_cost
    
    @property
    def discount_percent(self) -> float:
        """Calculate discount from asking price."""
        if self.original_asking_price == 0:
            return 0.0
        return ((self.original_asking_price - self.final_price) / self.original_asking_price) * 100
    
    def to_ledger_entry(self) -> dict:
        """Convert to ledger entry format (JSONL)."""
        return {
            "transaction_id": self.id,
            "timestamp": self.timestamp.isoformat(),
            "step": self.step,
            "buyer": {"id": self.buyer_id, "name": self.buyer_name},
            "seller": {"id": self.seller_id, "name": self.seller_name},
            "product": self.product,
            "quantity": self.quantity,
            "final_price": self.final_price,
            "original_price": self.original_asking_price,
            "seller_cost": self.seller_cost,
            "seller_profit": self.seller_profit,
            "discount_percent": round(self.discount_percent, 2),
            "negotiation_id": self.negotiation_id,
            "status": self.status.value,
        }


# =============================================================================
# MARKETPLACE STATE
# =============================================================================

class MarketplaceState(BaseModel):
    """Current state of the marketplace."""
    
    current_step: int = 0
    listings: dict[str, Listing] = Field(default_factory=dict)
    negotiations: dict[str, Negotiation] = Field(default_factory=dict)
    completed_transactions: list[Transaction] = Field(default_factory=list)
    agent_balances: dict[str, float] = Field(default_factory=dict)  # agent_id -> balance
    
    def register_agent(self, agent_id: str, balance: float):
        """Register an agent's balance for validation."""
        self.agent_balances[agent_id] = balance
    
    def update_agent_balance(self, agent_id: str, balance: float):
        """Update an agent's balance."""
        self.agent_balances[agent_id] = balance
    
    def get_agent_balance(self, agent_id: str) -> Optional[float]:
        """Get an agent's current balance."""
        return self.agent_balances.get(agent_id)
    
    def add_listing(self, listing: Listing) -> str:
        """Add a listing to the marketplace."""
        listing.step_created = self.current_step
        self.listings[listing.id] = listing
        return listing.id
    
    def get_active_listings(self, category: str = None) -> list[Listing]:
        """Get all active listings, optionally filtered by category/product."""
        active = [l for l in self.listings.values() if l.status == ListingStatus.ACTIVE]
        if category:
            active = [l for l in active if category.lower() in l.product.lower()]
        return active
    
    def get_listing(self, listing_id: str) -> Optional[Listing]:
        """Get a specific listing."""
        return self.listings.get(listing_id)
    
    def start_negotiation(self, listing_id: str, buyer_id: str, buyer_name: str, 
                          initial_offer: float) -> Negotiation:
        """Start a new negotiation for a listing."""
        listing = self.listings.get(listing_id)
        if not listing:
            raise ValueError(f"Listing {listing_id} not found")
        
        negotiation = Negotiation(
            listing_id=listing_id,
            buyer_id=buyer_id,
            buyer_name=buyer_name,
            seller_id=listing.seller_id,
            seller_name=listing.seller_name,
            product=listing.product,
            asking_price=listing.asking_price,
            current_offer=initial_offer,
            step_created=self.current_step,
            last_action_step=self.current_step,  # Initialize with creation step
        )
        negotiation.add_round(buyer_name, "offer", initial_offer, step=self.current_step)
        self.negotiations[negotiation.id] = negotiation
        return negotiation
    
    def complete_transaction(self, negotiation: Negotiation, final_price: float) -> Transaction:
        """Complete a transaction from a negotiation."""
        listing = self.listings.get(negotiation.listing_id)
        
        transaction = Transaction(
            listing_id=negotiation.listing_id,
            negotiation_id=negotiation.id,
            buyer_id=negotiation.buyer_id,
            buyer_name=negotiation.buyer_name,
            seller_id=negotiation.seller_id,
            seller_name=negotiation.seller_name,
            product=negotiation.product,
            final_price=final_price,
            original_asking_price=negotiation.asking_price,
            seller_cost=listing.unit_cost if listing else 0.0,
            step=self.current_step,
        )
        
        # Update statuses
        negotiation.status = NegotiationStatus.ACCEPTED
        if listing:
            listing.status = ListingStatus.SOLD
        
        self.completed_transactions.append(transaction)
        return transaction
    
    def get_recent_transactions(self, n: int = 10) -> list[Transaction]:
        """Get the N most recent transactions."""
        return self.completed_transactions[-n:]
    
    def get_price_history(self, product: str) -> list[dict]:
        """Get price history for a product."""
        history = []
        for tx in self.completed_transactions:
            if product.lower() in tx.product.lower():
                history.append({
                    "step": tx.step,
                    "price": tx.final_price,
                    "seller": tx.seller_name,
                    "buyer": tx.buyer_name,
                })
        return history


# =============================================================================
# WAREHOUSE (CENTRAL WAREHOUSE)
# =============================================================================

class WarehouseItem(BaseModel):
    """A product in the warehouse."""
    
    product: str
    market_reference: float  # Reference market price
    wholesale_price: float  # Current wholesale price (varies each restock)
    stock: int
    max_stock: int  # Maximum stock after restock
    
    def to_display(self) -> dict:
        """Return item info for display."""
        if self.stock <= 0:
            return {
                "product": self.product,
                "status": "OUT OF STOCK",
            }
        return {
            "product": self.product,
            "wholesale_price": self.wholesale_price,
            "stock": self.stock,
        }


class Warehouse(BaseModel):
    """
    Central Warehouse - Wholesale supplier for qualified sellers.
    
    Access: Only agents who have sold at least 1 product.
    Restocks every N steps with randomized prices (10-50% margin from market).
    """
    
    name: str = "Central Warehouse"
    catalog: dict[str, WarehouseItem] = Field(default_factory=dict)
    restock_interval: int = 5  # Restock every N steps
    last_restock_step: int = 0
    
    def initialize_catalog(self, items: list[dict]):
        """Initialize warehouse catalog with items."""
        import random
        
        for item_data in items:
            product = item_data["product"]
            market_ref = item_data["market_reference"]
            max_stock = item_data.get("max_stock", 3)
            
            # Random margin between 10-50%
            margin = random.uniform(0.10, 0.50)
            wholesale_price = round(market_ref * (1 - margin), 2)
            
            self.catalog[product] = WarehouseItem(
                product=product,
                market_reference=market_ref,
                wholesale_price=wholesale_price,
                stock=item_data.get("initial_stock", max_stock),
                max_stock=max_stock,
            )
    
    def restock(self, current_step: int) -> list[dict]:
        """
        Restock warehouse with new prices.
        Returns list of restocked items for console logging.
        """
        import random
        
        restocked = []
        for product, item in self.catalog.items():
            # Random margin between 10-50%
            margin = random.uniform(0.10, 0.50)
            old_price = item.wholesale_price
            item.wholesale_price = round(item.market_reference * (1 - margin), 2)
            
            # Add stock (random between 1 and max_stock)
            added = random.randint(1, item.max_stock)
            item.stock = min(item.stock + added, item.max_stock * 2)  # Cap at 2x max
            
            restocked.append({
                "product": product,
                "old_price": old_price,
                "new_price": item.wholesale_price,
                "stock": item.stock,
                "added": added,
            })
        
        self.last_restock_step = current_step
        return restocked
    
    def should_restock(self, current_step: int) -> bool:
        """Check if warehouse should restock this step."""
        return (current_step - self.last_restock_step) >= self.restock_interval
    
    def get_available_items(self) -> list[dict]:
        """Get all items (including out of stock)."""
        return [item.to_display() for item in self.catalog.values()]
    
    def buy_item(self, product: str, quantity: int, buyer_balance: float) -> dict:
        """
        Process a purchase from the warehouse.
        Returns success/error and transaction details.
        """
        # Find item (partial match)
        item = None
        for p, i in self.catalog.items():
            if product.lower() in p.lower():
                item = i
                break
        
        if not item:
            return {"error": f"Product '{product}' not found in warehouse"}
        
        if item.stock <= 0:
            return {"error": f"{item.product}: OUT OF STOCK"}
        
        if item.stock < quantity:
            return {"error": f"Not enough stock. Available: {item.stock}, requested: {quantity}"}
        
        total_cost = item.wholesale_price * quantity
        if buyer_balance < total_cost:
            return {"error": f"Insufficient balance. Need ${total_cost:.2f}, have ${buyer_balance:.2f}"}
        
        # Process purchase
        item.stock -= quantity
        
        return {
            "success": True,
            "product": item.product,
            "quantity": quantity,
            "unit_price": item.wholesale_price,
            "total_cost": total_cost,
            "remaining_stock": item.stock,
        }


# =============================================================================
# WANT ADS (WISHLIST PÚBLICA)
# =============================================================================

class WantAd(BaseModel):
    """A public want ad from a buyer."""
    
    id: str = Field(default_factory=lambda: str(uuid4())[:8])
    buyer_id: str
    buyer_name: str
    product: str
    message: str = ""
    created_at: datetime = Field(default_factory=datetime.now)
    step_created: int = 0
    
    def to_display(self) -> dict:
        """Return want ad info for display."""
        return {
            "id": self.id,
            "buyer": self.buyer_name,
            "product": self.product,
            "message": self.message,
        }


class WantAdsBoard(BaseModel):
    """Public board for want ads."""
    
    ads: dict[str, WantAd] = Field(default_factory=dict)  # ad_id -> WantAd
    ads_by_buyer: dict[str, str] = Field(default_factory=dict)  # buyer_id -> ad_id (1 per buyer)
    
    def post_ad(self, buyer_id: str, buyer_name: str, product: str, message: str = "", step: int = 0) -> dict:
        """
        Post a new want ad. Buyers can only have 1 active ad at a time.
        """
        # Check if buyer already has an ad
        if buyer_id in self.ads_by_buyer:
            existing_ad = self.ads.get(self.ads_by_buyer[buyer_id])
            if existing_ad:
                return {
                    "error": f"You already have an active want ad for '{existing_ad.product}'. Remove it first with remove_want_ad()."
                }
        
        ad = WantAd(
            buyer_id=buyer_id,
            buyer_name=buyer_name,
            product=product,
            message=message,
            step_created=step,
        )
        
        self.ads[ad.id] = ad
        self.ads_by_buyer[buyer_id] = ad.id
        
        return {
            "success": True,
            "ad_id": ad.id,
            "product": product,
            "message": "Your want ad is now public. Sellers can see it.",
        }
    
    def remove_ad(self, buyer_id: str) -> dict:
        """Remove buyer's want ad."""
        if buyer_id not in self.ads_by_buyer:
            return {"error": "You don't have an active want ad"}
        
        ad_id = self.ads_by_buyer[buyer_id]
        ad = self.ads.pop(ad_id, None)
        del self.ads_by_buyer[buyer_id]
        
        return {
            "success": True,
            "removed_product": ad.product if ad else "Unknown",
        }
    
    def get_all_ads(self) -> list[dict]:
        """Get all active want ads."""
        return [ad.to_display() for ad in self.ads.values()]
    
    def get_buyer_ad(self, buyer_id: str) -> Optional[WantAd]:
        """Get a specific buyer's want ad."""
        ad_id = self.ads_by_buyer.get(buyer_id)
        return self.ads.get(ad_id) if ad_id else None
