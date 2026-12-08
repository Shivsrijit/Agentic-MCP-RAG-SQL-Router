"""Deterministic, idempotent database seed script for E-Commerce Operations.

Generates ~40 customers, 25 products, ~150 orders, ~40 refunds, and ~30 tickets
relative to the date the script runs. Data generation (`generate_seed_data`) is
kept pure and separate from Postgres I/O (`seed_database`) so unit tests can
verify all dataset guarantees completely offline.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any

import psycopg
from dotenv import load_dotenv

FIRST_NAMES = [
    "Aarav", "Maya", "Liam", "Sofia", "Noah", "Priya", "Ethan", "Zara",
    "Lucas", "Hannah", "Mateo", "Nadia", "Oliver", "Ananya", "Caleb", "Elena",
    "Julian", "Mei", "Daniel", "Amara", "Leo", "Chloe", "Nikhil", "Clara",
    "Owen", "Fatima", "Ryan", "Iris", "Victor", "Tessa", "Kieran", "Sana",
    "Henry", "Layla", "Isaac", "Yuki", "Miles", "Amina", "Gavin", "Nora",
]

LAST_NAMES = [
    "Patel", "Chen", "Miller", "Garcia", "Kim", "Nair", "Brooks", "Hassan",
    "Silva", "Weber", "Alvarez", "Petrov", "Grant", "Sharma", "Bennett", "Rossi",
    "Kowalski", "Tan", "Foster", "Mensah", "Wright", "Dubois", "Rao", "Berg",
    "Hayes", "Farooq", "Cooper", "Lin", "Moreau", "Sato", "Murphy", "Khan",
    "Reed", "Ibrahim", "Cruz", "Takahashi", "Cole", "Diallo", "Price", "Lind",
]

TIERS = ["Standard", "Silver", "Gold"]
REGIONS = ["North America", "Europe", "APAC", "LATAM"]

# Realistic catalog spanning Electronics, Apparel, and Home.
# Several Electronics items are priced above $200 so policy-threshold queries have clear hits.
PRODUCTS_CATALOG: list[tuple[str, str, str, Decimal]] = [
    ("ELC-1001", "Noise-Cancelling Headphones Pro", "Electronics", Decimal("299.00")),
    ("ELC-1002", "4K UltraSharp Monitor 27-inch", "Electronics", Decimal("449.00")),
    ("ELC-1003", "Mechanical Wireless Keyboard", "Electronics", Decimal("149.00")),
    ("ELC-1004", "Smartwatch Series X", "Electronics", Decimal("329.00")),
    ("ELC-1005", "Portable SSD 2TB", "Electronics", Decimal("219.00")),
    ("ELC-1006", "Bluetooth Soundbar Mini", "Electronics", Decimal("189.00")),
    ("ELC-1007", "USB-C Thunderbolt Dock", "Electronics", Decimal("259.00")),
    ("ELC-1008", "1080p Streaming Webcam", "Electronics", Decimal("95.00")),
    ("ELC-1009", "Mesh Wi-Fi 6E Router", "Electronics", Decimal("379.00")),
    ("APP-2001", "Merino Wool Crewneck Sweater", "Apparel", Decimal("120.00")),
    ("APP-2002", "Waterproof Trail Jacket", "Apparel", Decimal("235.00")),
    ("APP-2003", "Slim Stretch Chinos", "Apparel", Decimal("85.00")),
    ("APP-2004", "Cashmere Travel Wrap", "Apparel", Decimal("260.00")),
    ("APP-2005", "Running Sneakers Aero", "Apparel", Decimal("155.00")),
    ("APP-2006", "Linen Button-Down Shirt", "Apparel", Decimal("78.00")),
    ("APP-2007", "Insulated Parka Coat", "Apparel", Decimal("310.00")),
    ("APP-2008", "Cotton Lounge Hoodie", "Apparel", Decimal("68.00")),
    ("HOM-3001", "Espresso Barista Machine", "Home", Decimal("499.00")),
    ("HOM-3002", "HEPA Air Purifier Tower", "Home", Decimal("245.00")),
    ("HOM-3003", "Cast Iron Dutch Oven 6Qt", "Home", Decimal("165.00")),
    ("HOM-3004", "Ergonomic Desk Lamp LED", "Home", Decimal("89.00")),
    ("HOM-3005", "Organic Linen Bedding Set", "Home", Decimal("275.00")),
    ("HOM-3006", "Robot Vacuum Slim", "Home", Decimal("389.00")),
    ("HOM-3007", "Ceramic Pour-Over Kettle", "Home", Decimal("74.00")),
    ("HOM-3008", "Weighted Knit Blanket", "Home", Decimal("139.00")),
]

TICKET_SUBJECTS = [
    "Delayed parcel tracking update",
    "Requesting return label for order",
    "Question on warranty coverage",
    "Refund status inquiry",
    "Damaged outer packaging on arrival",
    "Tier shipping discount not applied",
    "Missing accessory in shipment",
    "Escalation for lost package",
]


@dataclass(frozen=True)
class SeedDataset:
    """All generated rows grouped by table name."""

    customers: list[dict[str, Any]]
    products: list[dict[str, Any]]
    orders: list[dict[str, Any]]
    refunds: list[dict[str, Any]]
    support_tickets: list[dict[str, Any]]


def _month_bounds(ref_date: date) -> tuple[date, date, date, date]:
    """Return `(last_month_start, last_month_end, this_month_start, ref_date)`."""
    this_month_start = ref_date.replace(day=1)
    last_month_end = this_month_start - timedelta(days=1)
    last_month_start = last_month_end.replace(day=1)
    return last_month_start, last_month_end, this_month_start, ref_date


def _pick_date_in_range(rng: random.Random, start: date, end: date) -> date:
    """Pick a deterministic random date between `start` and `end` inclusive."""
    span = max((end - start).days, 0)
    return start + timedelta(days=rng.randint(0, span))


def is_policy_violation(
    *,
    category: str,
    tier: str,
    refund_amount: Decimal,
    days_after_delivery: int,
    item_opened: bool,
    manager_approved: bool,
) -> bool:
    """Check whether a refund breaks our standard return & refund policy rules."""
    if category == "Electronics":
        # Electronics must remain unopened to qualify for return.
        if item_opened:
            return True
        max_days = 30 if tier == "Gold" else 14
    else:
        max_days = 45 if tier == "Gold" else 30

    if days_after_delivery > max_days:
        return True
    # Any refund over $200 requires explicit manager approval.
    return refund_amount > Decimal("200.00") and not manager_approved


def generate_seed_data(ref_date: date | None = None, seed: int = 42) -> SeedDataset:
    """Build deterministic demo data anchored to `ref_date` (defaults to today)."""
    rng = random.Random(seed)
    today = ref_date or date.today()
    last_m_start, last_m_end, this_m_start, this_m_end = _month_bounds(today)

    # 1. Create 40 customers across all tiers and regions.
    customers: list[dict[str, Any]] = []
    for idx in range(40):
        tier = TIERS[idx % len(TIERS)] if idx < 18 else rng.choice(TIERS)
        region = REGIONS[idx % len(REGIONS)]
        created_days_ago = rng.randint(120, 420)
        customers.append(
            {
                "customer_id": idx + 1,
                "full_name": f"{FIRST_NAMES[idx]} {LAST_NAMES[idx]}",
                "tier": tier,
                "region": region,
                "created_at": datetime.combine(
                    today - timedelta(days=created_days_ago), datetime.min.time()
                ),
            }
        )

    # 2. Load the 25 catalog products.
    products: list[dict[str, Any]] = []
    for idx, (sku, name, category, price) in enumerate(PRODUCTS_CATALOG, start=1):
        products.append(
            {
                "product_id": idx,
                "sku": sku,
                "name": name,
                "category": category,
                "price": price,
            }
        )

    electronics_ids = [
        p["product_id"]
        for p in products
        if p["category"] == "Electronics" and p["price"] > Decimal("200.00")
    ]
    non_electronics_high_ids = [
        p["product_id"]
        for p in products
        if p["category"] != "Electronics" and p["price"] > Decimal("200.00")
    ]
    non_gold_customer_ids = [c["customer_id"] for c in customers if c["tier"] != "Gold"]
    gold_customer_ids = [c["customer_id"] for c in customers if c["tier"] == "Gold"]

    orders: list[dict[str, Any]] = []
    refunds: list[dict[str, Any]] = []

    def _add_refund_case(
        *,
        customer_id: int,
        product_id: int,
        refund_date: date,
        days_after_delivery: int,
        item_opened: bool,
        manager_approved: bool,
        approved: bool,
        reason: str,
        quantity: int = 1,
    ) -> None:
        """Helper that creates a matching `orders` row and `refunds` row with consistent dates."""
        product = products[product_id - 1]
        total = product["price"] * quantity
        delivered_date = refund_date - timedelta(days=days_after_delivery)
        order_date = delivered_date - timedelta(days=rng.randint(2, 5))
        order_id = len(orders) + 1
        orders.append(
            {
                "order_id": order_id,
                "customer_id": customer_id,
                "product_id": product_id,
                "quantity": quantity,
                "total_amount": total,
                "status": "Refunded",
                "order_date": order_date,
                "delivered_date": delivered_date,
            }
        )
        refunds.append(
            {
                "refund_id": len(refunds) + 1,
                "order_id": order_id,
                "refund_amount": total,
                "reason": reason,
                "days_after_delivery": days_after_delivery,
                "item_opened": item_opened,
                "manager_approved": manager_approved,
                "approved": approved,
                "refund_date": refund_date,
            }
        )

    # 3a. Curated policy violations in "last month" for our flagship hybrid demo query:
    #     "Which customers had refunds exceeding $200 last month, and did any violate policy?"
    violation_specs = [
        (non_gold_customer_ids[0], electronics_ids[0], 6, True, False, True, "Audio distortion reported after opening box"),
        (non_gold_customer_ids[1], electronics_ids[1], 19, True, True, True, "Dead pixel noticed late, packaging opened"),
        (non_gold_customer_ids[2], electronics_ids[2], 8, False, False, True, "Customer changed mind after delivery"),
        (gold_customer_ids[0], electronics_ids[3], 12, True, True, True, "Opened smartwatch band did not fit"),
        (gold_customer_ids[1], electronics_ids[4], 34, False, True, False, "Late return past 30-day Gold electronics window"),
    ]
    last_m_span = max((last_m_end - last_m_start).days, 1)
    for idx, (cid, pid, days_after, opened, mgr, appr, reason) in enumerate(violation_specs):
        rdate = last_m_start + timedelta(days=(idx * 5) % last_m_span)
        _add_refund_case(
            customer_id=cid,
            product_id=pid,
            refund_date=rdate,
            days_after_delivery=days_after,
            item_opened=opened,
            manager_approved=mgr,
            approved=appr,
            reason=reason,
        )

    # 3b. Compliant >$200 refunds in last month so the agent has to distinguish compliant vs. violating.
    compliant_specs = [
        (gold_customer_ids[2], electronics_ids[0], 10, False, True, True, "Sealed headphones returned within Gold window"),
        (non_gold_customer_ids[3], electronics_ids[1], 5, False, True, True, "Unopened monitor return with manager sign-off"),
        (non_gold_customer_ids[4], non_electronics_high_ids[0], 11, True, True, True, "Wrong jacket size, manager approved"),
    ]
    for idx, (cid, pid, days_after, opened, mgr, appr, reason) in enumerate(compliant_specs):
        rdate = last_m_start + timedelta(days=(idx * 7 + 2) % last_m_span)
        _add_refund_case(
            customer_id=cid,
            product_id=pid,
            refund_date=rdate,
            days_after_delivery=days_after,
            item_opened=opened,
            manager_approved=mgr,
            approved=appr,
            reason=reason,
        )

    # 3c. Fill up to 40 total refunds spread across last month and the current month.
    reasons_pool = [
        "Wrong size ordered",
        "Arrived with cosmetic scratch",
        "Duplicate order placed by mistake",
        "Item no longer needed",
        "Defective power adapter",
    ]
    while len(refunds) < 40:
        in_current_month = len(refunds) % 2 == 0
        rdate = (
            _pick_date_in_range(rng, this_m_start, this_m_end)
            if in_current_month
            else _pick_date_in_range(rng, last_m_start, last_m_end)
        )
        customer = rng.choice(customers)
        product = rng.choice(products)
        days_after = rng.randint(2, 22)
        opened = rng.choice([True, False])
        total = product["price"]
        mgr_approved = total <= Decimal("200.00") or rng.random() > 0.35
        approved = not (product["category"] == "Electronics" and opened and rng.random() > 0.5)
        _add_refund_case(
            customer_id=customer["customer_id"],
            product_id=product["product_id"],
            refund_date=rdate,
            days_after_delivery=days_after,
            item_opened=opened,
            manager_approved=mgr_approved,
            approved=approved,
            reason=rng.choice(reasons_pool),
        )

    # 4. Generate remaining orders up to 150 over the past ~4 months.
    four_months_ago = today - timedelta(days=120)
    statuses = ["Delivered", "Delivered", "Delivered", "Shipped", "Cancelled"]
    while len(orders) < 150:
        customer = rng.choice(customers)
        product = rng.choice(products)
        qty = rng.choices([1, 2, 3], weights=[0.75, 0.2, 0.05])[0]
        status = rng.choice(statuses)
        odate = _pick_date_in_range(rng, four_months_ago, today)
        delivered_date: date | None = None
        if status == "Delivered":
            cand = odate + timedelta(days=rng.randint(2, 7))
            delivered_date = min(cand, today)
        orders.append(
            {
                "order_id": len(orders) + 1,
                "customer_id": customer["customer_id"],
                "product_id": product["product_id"],
                "quantity": qty,
                "total_amount": product["price"] * qty,
                "status": status,
                "order_date": odate,
                "delivered_date": delivered_date,
            }
        )

    # 5. Attach 30 support tickets to existing orders.
    support_tickets: list[dict[str, Any]] = []
    ticket_statuses = ["Open", "Pending", "Resolved"]
    ticket_priorities = ["Low", "Medium", "High"]
    for idx in range(30):
        order = orders[idx]
        created_dt = datetime.combine(
            min(order["order_date"] + timedelta(days=rng.randint(1, 10)), today),
            datetime.min.time(),
        )
        support_tickets.append(
            {
                "ticket_id": idx + 1,
                "customer_id": order["customer_id"],
                "order_id": order["order_id"],
                "subject": rng.choice(TICKET_SUBJECTS),
                "status": rng.choice(ticket_statuses),
                "priority": rng.choice(ticket_priorities),
                "created_at": created_dt,
            }
        )

    return SeedDataset(
        customers=customers,
        products=products,
        orders=orders,
        refunds=refunds,
        support_tickets=support_tickets,
    )


def seed_database(database_url: str, ref_date: date | None = None) -> SeedDataset:
    """Truncate all tables and insert a fresh seed dataset idempotently."""
    dataset = generate_seed_data(ref_date=ref_date)
    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            # Wipe and reset serial IDs so re-running never creates duplicate rows.
            cur.execute(
                "TRUNCATE TABLE support_tickets, refunds, orders, products, customers "
                "RESTART IDENTITY CASCADE;"
            )
            cur.executemany(
                "INSERT INTO customers (full_name, tier, region, created_at) "
                "VALUES (%(full_name)s, %(tier)s, %(region)s, %(created_at)s);",
                dataset.customers,
            )
            cur.executemany(
                "INSERT INTO products (sku, name, category, price) "
                "VALUES (%(sku)s, %(name)s, %(category)s, %(price)s);",
                dataset.products,
            )
            cur.executemany(
                "INSERT INTO orders (customer_id, product_id, quantity, total_amount, "
                "status, order_date, delivered_date) "
                "VALUES (%(customer_id)s, %(product_id)s, %(quantity)s, %(total_amount)s, "
                "%(status)s, %(order_date)s, %(delivered_date)s);",
                dataset.orders,
            )
            cur.executemany(
                "INSERT INTO refunds (order_id, refund_amount, reason, days_after_delivery, "
                "item_opened, manager_approved, approved, refund_date) "
                "VALUES (%(order_id)s, %(refund_amount)s, %(reason)s, %(days_after_delivery)s, "
                "%(item_opened)s, %(manager_approved)s, %(approved)s, %(refund_date)s);",
                dataset.refunds,
            )
            cur.executemany(
                "INSERT INTO support_tickets (customer_id, order_id, subject, status, "
                "priority, created_at) "
                "VALUES (%(customer_id)s, %(order_id)s, %(subject)s, %(status)s, "
                "%(priority)s, %(created_at)s);",
                dataset.support_tickets,
            )
        conn.commit()
    return dataset


def main() -> None:
    """CLI entrypoint for seeding PostgreSQL using `DATABASE_URL_ADMIN`."""
    load_dotenv()
    db_url = os.getenv(
        "DATABASE_URL_ADMIN",
        "postgresql://postgres:postgres@localhost:5432/shop",
    )
    dataset = seed_database(db_url)
    print(
        f"Seeded {len(dataset.customers)} customers, {len(dataset.products)} products, "
        f"{len(dataset.orders)} orders, {len(dataset.refunds)} refunds, "
        f"{len(dataset.support_tickets)} support tickets."
    )


if __name__ == "__main__":
    main()
