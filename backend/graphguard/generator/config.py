"""Generator configuration. Every field is overridable; defaults are documented assumptions."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict, replace

ALL_SCENARIOS = ("fan_in_collection", "layering_chain", "fan_out_distribution", "circular_flow")


@dataclass(frozen=True)
class GeneratorConfig:
    seed: int = 42
    id_prefix: str = "A"
    start: str = "2026-07-01"
    days: int = 90
    # population
    n_customers: int = 2000
    n_merchants: int = 120
    enhanced_merchant_share: float = 0.05     # verified-category merchants (P2M cap 5 lakh)
    n_employers: int = 8
    employed_share: float = 0.70
    n_landlords: int = 40
    renter_share: float = 0.20
    # normal behaviour (assumptions; see docs/DATA_GENERATION.md)
    mean_txn_per_month: float = 12.0
    rate_gamma_shape: float = 1.5             # heterogeneity of activity rates
    p2m_share: float = 0.60
    p2m_lognorm: tuple = (5.63, 1.0)          # median ~ Rs 280
    p2p_lognorm: tuple = (6.55, 1.1)          # median ~ Rs 700
    mean_contacts: float = 4.0
    contact_reciprocity: float = 0.5
    same_city_contact_share: float = 0.7
    group_payment_events_per_100_customers_month: float = 3.0   # legit fan-in + rapid forward
    legit_dormant_share: float = 0.03
    busy_legit_share: float = 0.015           # legit power users: ~6x activity
    small_business_share: float = 0.015       # legit fan-in from many strangers, slow lump payouts
    high_value_p2m_share: float = 0.06        # tuition/insurance style large legit payments
    # fraud
    n_rings: int = 12
    scenarios: tuple = ("fan_in_collection", "layering_chain", "fan_out_distribution")
    ring_size_range: tuple = (4, 10)          # mule accounts per ring (before relays/cashout)
    chain_depth_range: tuple = (2, 4)
    victims_per_mule: tuple = (2, 6)
    pass_through_range: tuple = (0.85, 0.98)
    forward_delay_median_min: float = 25.0
    forward_delay_sigma: float = 0.9
    ring_duration_median_h: float = 36.0
    ordinary_amount_share: float = 0.55       # rings whose amounts look like everyday payments (of non-structured rings)
    stealth_share: float = 0.3                # slower forwarding + partial pass-through (weak per-account signal)
    stealth_delay_median_min: float = 250.0
    stealth_pass_through_range: tuple = (0.55, 0.85)
    structuring_share: float = 0.25           # share of rings whose victim amounts hug the sender limit
    structuring_band: tuple = (0.82, 0.99)    # fraction of the sender's own effective cap
    burst_share: float = 0.4                  # rings compressed into a short window
    burst_hours: tuple = (2.0, 10.0)
    dormant_share: float = 0.3                # rings whose mules were silent before activation
    mule_young_account_share: float = 0.35     # assumption: mule accounts skew young

    def with_(self, **kw) -> "GeneratorConfig":
        return replace(self, **kw)

    def to_dict(self) -> dict:
        return asdict(self)

    def validate(self) -> None:
        bad = [s for s in self.scenarios if s not in ALL_SCENARIOS]
        if bad:
            raise ValueError(f"unknown scenarios {bad}")
        if self.n_rings > 0 and not self.scenarios:
            raise ValueError("n_rings > 0 requires at least one scenario")
        if self.days < 14:
            raise ValueError("days must be >= 14")
        if self.n_customers < 50:
            raise ValueError("n_customers must be >= 50")
