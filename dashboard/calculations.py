"""Shared, transparent inventory and demand helper calculations.

All functions here are kept simple and explicit so simulated assumptions
remain clearly separated from model outputs.
"""

import math


def apply_promo_uplift(daily_demand, uplift_percent):
    """Scale baseline demand by a user-supplied promotional uplift percentage."""
    factor = 1.0 + (uplift_percent / 100.0)
    return max(0.0, float(daily_demand) * factor)


def calculate_reorder_quantity(
    avg_daily_demand,
    lead_time_days,
    safety_stock=0.0,
    on_hand_inventory=0.0,
):
    """Estimate a simple reorder quantity over the supplier lead time.

    Formula: max(0, ceil(avg_daily_demand * lead_time_days + safety_stock - on_hand_inventory))
    """
    lead_time_demand = max(0.0, float(avg_daily_demand)) * max(0, int(lead_time_days))
    target_level = lead_time_demand + max(0.0, float(safety_stock))
    shortfall = target_level - max(0.0, float(on_hand_inventory))
    return int(math.ceil(shortfall)) if shortfall > 0 else 0


def calculate_inventory_position(available_stock=0.0, incoming_stock=0.0, reserved_stock=0.0):
    """Compute inventory position from user-supplied stock components.

    Formula: Available Stock + Incoming Stock - Reserved Stock
    """
    return float(available_stock) + float(incoming_stock) - float(reserved_stock)


def simulate_reorder_scenario(
    baseline_daily_demand,
    promo_uplift_percent,
    lead_time_days,
    safety_stock=0.0,
    available_stock=0.0,
    incoming_stock=0.0,
    reserved_stock=0.0,
):
    """Calculate baseline and scenario-adjusted demand and reorder metrics."""
    base_daily = max(0.0, float(baseline_daily_demand))
    adj_daily = apply_promo_uplift(base_daily, promo_uplift_percent)
    days = max(0, int(lead_time_days))
    safety = max(0.0, float(safety_stock))
    inv_position = calculate_inventory_position(available_stock, incoming_stock, reserved_stock)

    base_lead_demand = base_daily * days
    adj_lead_demand = adj_daily * days

    base_target = base_lead_demand + safety
    adj_target = adj_lead_demand + safety

    base_reorder = int(math.ceil(max(0.0, base_target - inv_position)))
    adj_reorder = int(math.ceil(max(0.0, adj_target - inv_position)))

    return {
        "baseline_daily_demand": base_daily,
        "adjusted_daily_demand": adj_daily,
        "lead_time_days": days,
        "inventory_position": inv_position,
        "baseline_lead_time_demand": base_lead_demand,
        "adjusted_lead_time_demand": adj_lead_demand,
        "baseline_target_stock": base_target,
        "adjusted_target_stock": adj_target,
        "baseline_reorder_qty": base_reorder,
        "adjusted_reorder_qty": adj_reorder,
        "reorder_delta": adj_reorder - base_reorder,
    }


def format_number(value, decimals=1):
    """Format numeric KPI values safely, returning 'N/A' for missing values."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "N/A"
    return f"{value:,.{decimals}f}"
