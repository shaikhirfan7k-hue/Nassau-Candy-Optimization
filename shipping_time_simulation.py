
import math

# Illustrative assumptions, not actual carrier performance
SHIPPING_ASSUMPTIONS = {
    "Same Day": {"speed": 800, "processing": 0},
    "First Class": {"speed": 650, "processing": 1},
    "Second Class": {"speed": 500, "processing": 1},
    "Standard Class": {"speed": 350, "processing": 2},
}


def estimate_shipping_days(distance_km, ship_mode):
    if ship_mode not in SHIPPING_ASSUMPTIONS:
        raise ValueError(f"Unknown shipping mode: {ship_mode}")

    distance_km = float(distance_km)

    if not math.isfinite(distance_km) or distance_km < 0:
        raise ValueError("Distance must be a non-negative finite number")

    assumptions = SHIPPING_ASSUMPTIONS[ship_mode]

    transit_days = distance_km / assumptions["speed"]
    processing_days = assumptions["processing"]

    return round(transit_days + processing_days, 2)


def compare_factories(current_km, proposed_km, ship_mode):
    current_days = estimate_shipping_days(current_km, ship_mode)
    proposed_days = estimate_shipping_days(proposed_km, ship_mode)

    return {
        "Current Estimated Days": current_days,
        "Proposed Estimated Days": proposed_days,
        "Estimated Days Saved": round(current_days - proposed_days, 2),
    }


if __name__ == "__main__":
    result = compare_factories(
        current_km=1319.1,
        proposed_km=954.0,
        ship_mode="Standard Class"
    )

    print("HYPOTHETICAL SHIPPING TIME SIMULATION")
    print("-------------------------------------")

    for key, value in result.items():
        print(f"{key}: {value}")
