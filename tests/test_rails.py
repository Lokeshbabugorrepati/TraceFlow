import copy, yaml, pytest
from graphguard.rails import RailRegistry, DEFAULT_PATH


def raw():
    return yaml.safe_load(open(DEFAULT_PATH))


def test_config_loads_and_every_rail_has_sources(rails):
    assert rails.problems == []
    for name, r in rails.rails.items():
        assert r["source_ids"], name


def test_limits_come_from_config_not_code():
    r = raw(); r["rails"]["UPI_P2P"]["per_txn_cap_inr"] = 12345
    assert RailRegistry(r).cap("UPI_P2P") == 12345
    assert RailRegistry(r).cap("UPI_P2P", 0.5) == 12345 * 0.5


def test_neft_has_no_official_cap(rails):
    assert not rails.has_official_cap("NEFT") and rails.has_official_cap("IMPS")


def test_unknown_source_rejected():
    r = raw(); r["rails"]["IMPS"]["source_ids"] = ["nope"]
    with pytest.raises(ValueError):
        RailRegistry(r)


def test_missing_sources_rejected():
    r = raw(); r["rails"]["IMPS"]["source_ids"] = []
    with pytest.raises(ValueError):
        RailRegistry(r)


def test_bad_probabilities_rejected():
    r = raw(); r["account_limit_profile"]["probabilities"] = [0.5, 0.5, 0.5]
    with pytest.raises(ValueError):
        RailRegistry(r)


def test_ctr_is_cash_only_context_not_a_digital_threshold(rails):
    ctx = rails.raw["regulatory_context"]
    assert ctx["ctr_applies_to"] == "cash_only"


def test_provenance_exposes_verification_level(rails):
    prov = rails.provenance()["rails"]["IMPS"]["sources"]
    assert all("verification" in s for s in prov)
