# Unit tests verifying the deterministic demo seed data meets all Section 6.2 rules.

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from backend.db.seed import generate_seed_data, is_policy_violation


@pytest.mark.parametrize(
    "ref_date",
    [date(2026, 12, 8), date(2026, 1, 1), date(2026, 3, 1)],
)
def test_seed_data_meets_section_6_2_invariants(ref_date: date) -> None:
    """Verify row counts, calendar-month spread, >$200 refunds, and policy violations."""
    data1 = generate_seed_data(ref_date=ref_date)
    data2 = generate_seed_data(ref_date=ref_date)

    # Fixed seed must produce byte-for-byte identical datasets.
    assert data1 == data2

    assert len(data1.customers) == 40
    assert len(data1.products) == 25
    assert len(data1.orders) == 150
    assert len(data1.refunds) == 40
    assert len(data1.support_tickets) == 30

    # Both "this month" and "last month" must have refund rows (even on Jan 1 / Mar 1).
    this_month = (ref_date.year, ref_date.month)
    prev_month = (
        (ref_date.year - 1, 12) if ref_date.month == 1 else (ref_date.year, ref_date.month - 1)
    )
    this_month_refunds = [
        r for r in data1.refunds if (r["refund_date"].year, r["refund_date"].month) == this_month
    ]
    last_month_refunds = [
        r for r in data1.refunds if (r["refund_date"].year, r["refund_date"].month) == prev_month
    ]
    assert len(this_month_refunds) >= 5
    assert len(last_month_refunds) >= 8

    # At least 8 refunds over $200 overall.
    over_200 = [r for r in data1.refunds if r["refund_amount"] > Decimal("200.00")]
    assert len(over_200) >= 8

    # Last month must include both policy-violating and compliant >$200 refunds.
    customers_by_id = {c["customer_id"]: c for c in data1.customers}
    products_by_id = {p["product_id"]: p for p in data1.products}
    orders_by_id = {o["order_id"]: o for o in data1.orders}

    last_month_violations = 0
    last_month_compliant_over_200 = 0
    for refund in last_month_refunds:
        order = orders_by_id[refund["order_id"]]
        customer = customers_by_id[order["customer_id"]]
        product = products_by_id[order["product_id"]]
        violated = is_policy_violation(
            category=product["category"],
            tier=customer["tier"],
            refund_amount=refund["refund_amount"],
            days_after_delivery=refund["days_after_delivery"],
            item_opened=refund["item_opened"],
            manager_approved=refund["manager_approved"],
        )
        if violated:
            last_month_violations += 1
        elif refund["refund_amount"] > Decimal("200.00"):
            last_month_compliant_over_200 += 1

    assert last_month_violations >= 4
    assert last_month_compliant_over_200 >= 2
