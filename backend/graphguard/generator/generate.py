"""Dataset generation entry points: generate(cfg) and generate_splits(...)."""
from __future__ import annotations
import json
import math
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

from ..rails import RailRegistry
from .config import GeneratorConfig
from .normal import TxnBuffer, build_contacts, simulate_normal, DAY_S
from .fraud import plan_ring, RingSim

SPLIT_OFFSETS = {"train": 0, "val": 1, "test_seen": 2, "test_unseen": 3}
SPLIT_PREFIX = {"train": "TR", "val": "VA", "test_seen": "TS", "test_unseen": "TU"}


@dataclass
class Dataset:
    accounts: pd.DataFrame
    txns: pd.DataFrame
    rings: pd.DataFrame
    meta: dict

    def save(self, path: str | Path) -> Path:
        p = Path(path); p.mkdir(parents=True, exist_ok=True)
        self.accounts.to_csv(p / "accounts.csv.gz", index=False)
        self.txns.to_csv(p / "txns.csv.gz", index=False)
        self.rings.to_csv(p / "rings.csv", index=False)
        (p / "meta.json").write_text(json.dumps(self.meta, indent=2, default=str))
        return p

    @classmethod
    def load(cls, path: str | Path) -> "Dataset":
        p = Path(path)
        try:
            rings = pd.read_csv(p / "rings.csv")
        except pd.errors.EmptyDataError:          # dataset without fraud rings
            rings = pd.DataFrame()
        return cls(pd.read_csv(p / "accounts.csv.gz", keep_default_na=False, na_values=[], low_memory=False),
                   pd.read_csv(p / "txns.csv.gz", keep_default_na=False, na_values=["NaN", ""], low_memory=False),
                   rings, json.loads((p / "meta.json").read_text()))


def generate(cfg: GeneratorConfig, rails: RailRegistry | None = None) -> Dataset:
    cfg.validate()
    rails = rails or RailRegistry.from_yaml()
    rng = np.random.default_rng(cfg.seed)
    t0 = pd.Timestamp(cfg.start, tz="UTC").timestamp()
    weekday0 = pd.Timestamp(cfg.start).weekday()
    nc, nm, ne, nl = cfg.n_customers, cfg.n_merchants, cfg.n_employers, cfg.n_landlords
    cust = np.arange(nc)
    merch = np.arange(nc, nc + nm)
    emp = np.arange(nc + nm, nc + nm + ne)
    land = np.arange(nc + nm + ne, nc + nm + ne + nl)
    n_acc = nc + nm + ne + nl
    p = cfg.id_prefix
    ids = ([f"{p}C{i:05d}" for i in range(nc)] + [f"{p}M{i:04d}" for i in range(nm)]
           + [f"{p}E{i:03d}" for i in range(ne)] + [f"{p}L{i:04d}" for i in range(nl)])
    kind = np.array(["customer"] * nc + ["merchant"] * nm + ["employer"] * ne + ["landlord"] * nl, dtype=object)
    role = kind.copy()
    city = rng.integers(0, 10, size=nc)
    bank = rng.integers(0, 6, size=n_acc)
    mult = rng.choice(rails.profile["multipliers"], size=nc, p=rails.profile["probabilities"])
    created_days_before = np.clip(rng.gamma(2.0, 400.0, size=n_acc), 10, 4000)
    decoy = {}
    ring_of = np.full(n_acc, -1)
    scen_of = np.array([""] * n_acc, dtype=object)
    active_from = [0] * nc

    # ---- legit dormant accounts (hard negatives for 'dormant -> active') -------------------
    for i in rng.choice(nc, size=int(cfg.legit_dormant_share * nc), replace=False):
        active_from[i] = int(rng.integers(int(0.2 * cfg.days), int(0.7 * cfg.days)))
        created_days_before[i] = rng.uniform(300, 1000)
        decoy[int(i)] = "legit_dormant"

    # ---- plan rings and allocate mule accounts from the customer pool ----------------------
    plans, taken = [], set(decoy)
    for r in range(cfg.n_rings):
        sc = cfg.scenarios[int(rng.integers(len(cfg.scenarios)))]
        plans.append(plan_ring(rng, cfg, sc))
    need = sum(pl["n_mules"] for pl in plans)
    free = [i for i in range(nc) if i not in taken]
    if need * 3 > len(free):
        raise ValueError(f"population too small: {need} mules requested for {len(free)} free customers")
    chosen = rng.choice(free, size=need, replace=False).tolist()
    roles_by_ring = []
    for rid, pl in enumerate(plans):
        take = lambda k: [chosen.pop() for _ in range(k)]
        r = {"sources": take(pl.get("sources", 0)), "receivers": take(pl["receivers"]),
             "relays": take(pl["relays"]), "cashouts": take(pl["cashouts"])}
        roles_by_ring.append(r)
        for rname, lst in r.items():
            for a in lst:
                role[a] = {"sources": "mule_receiver", "receivers": "mule_receiver",
                           "relays": "mule_relay", "cashouts": "mule_cashout"}[rname]
                ring_of[a], scen_of[a] = rid, pl["scenario"]
                if pl["dormant"] and rng.random() < 0.5:
                    active_from[a] = None
                    created_days_before[a] = rng.uniform(300, 1000)
                elif rng.random() < cfg.mule_young_account_share:
                    created_days_before[a] = rng.uniform(20, 150)

    # ---- legitimate activity ---------------------------------------------------------------
    buf = TxnBuffer()
    n_enh = max(1, int(cfg.enhanced_merchant_share * nm))
    enh_mask = np.zeros(nm, dtype=bool); enh_mask[rng.choice(nm, size=n_enh, replace=False)] = True
    zipf = lambda n: (lambda w: w / w.sum())(1.0 / np.arange(1, n + 1))
    contacts = build_contacts(rng, cfg, cust, city)
    rest = [i for i in range(nc) if i not in {a for r in roles_by_ring for lst in r.values() for a in lst} and i not in decoy]
    pick = lambda share: [int(x) for x in rng.choice(rest, size=int(share * nc), replace=False)]
    busy = pick(cfg.busy_legit_share)
    rest = [i for i in rest if i not in set(busy)]
    small_biz = pick(cfg.small_business_share)
    for i in busy: decoy[i] = "busy_legit"
    for i in small_biz: decoy[i] = "small_business"
    acc = dict(busy=set(busy), small_biz=small_biz, cust=cust, merch=merch, enh_mask=enh_mask, emp=emp, land=land, mult=mult, decoy=decoy,
               emp_w=zipf(ne), land_w=zipf(nl))
    simulate_normal(rng, cfg, rails, buf, acc, contacts, active_from, t0, weekday0)

    # ---- fraud rings -----------------------------------------------------------------------
    mule_set = {a for r in roles_by_ring for lst in r.values() for a in lst}
    victim_pool = np.array([i for i in range(nc) if i not in mule_set])
    ring_rows, victims_all = [], set()
    for rid, (pl, r) in enumerate(zip(plans, roles_by_ring)):
        n_before = len(buf.c["ts"])
        start = t0 + float(rng.uniform(3, cfg.days - 6)) * DAY_S
        rcfg = (cfg.with_(forward_delay_median_min=cfg.stealth_delay_median_min,
                          pass_through_range=cfg.stealth_pass_through_range) if pl["stealth"] else cfg)
        sim = RingSim(rid, pl, rng, rcfg, rails, buf, mult, victim_pool, contacts, start)
        nv = sim.run(r)
        victims_all |= sim.victims
        fr = [k for k in range(n_before, len(buf.c["ts"]))]
        dep = sum(buf.c["amount"][k] for k in fr if buf.c["src"][k] in sim.victims and buf.c["dst"][k] in mule_set)
        ring_rows.append(dict(ring_id=rid, scenario=pl["scenario"], n_mules=pl["n_mules"], n_victims=nv,
                              n_fraud_txns=len(fr), victim_deposit_total=round(dep, 2), start_ts=start,
                              end_ts=sim.t_end, structured=pl["structured"], amount_profile=pl["amount_profile"], stealth=pl["stealth"], burst=pl["burst"],
                              dormant=pl["dormant"], forward_mode=pl["forward_mode"], depth=pl["depth"],
                              loops=pl["loops"]))
    for v in victims_all:
        if role[v] == "customer":
            role[v] = "victim"

    # ---- assemble tables -------------------------------------------------------------------
    created = t0 - created_days_before * DAY_S
    accounts = pd.DataFrame({
        "account_id": ids, "kind": kind, "role_gt": role, "is_mule_gt": [int(str(x).startswith("mule")) for x in role],
        "ring_id_gt": ring_of, "scenario_gt": scen_of, "created_ts": created, "bank": bank,
        "city": np.concatenate([city, np.full(n_acc - nc, -1)]),
        "limit_multiplier": np.concatenate([mult, np.ones(n_acc - nc)]),
        "decoy_gt": [decoy.get(i, "") for i in range(n_acc)],
        "enhanced_merchant": np.concatenate([np.zeros(nc, bool), enh_mask, np.zeros(ne + nl, bool)]),
        "synthetic": True})
    c = buf.c
    tx = pd.DataFrame({"src": np.asarray(c["src"], int), "dst": np.asarray(c["dst"], int),
                       "ts": np.asarray(c["ts"], float), "amount": np.asarray(c["amount"], float),
                       "channel": c["channel"], "cap_inr": np.asarray(c["cap"], float), "txn_type": c["ttype"],
                       "is_fraud_gt": np.asarray(c["fraud"], int), "ring_id_gt": np.asarray(c["ring"], int),
                       "scenario_gt": c["scenario"]})
    tx = tx.sort_values("ts", kind="stable").reset_index(drop=True)
    idarr = np.array(ids, dtype=object)
    tx.insert(0, "txn_id", [f"{p}T{k:07d}" for k in range(len(tx))])
    tx["src"], tx["dst"] = idarr[tx["src"].to_numpy()], idarr[tx["dst"].to_numpy()]
    nominal_end = t0 + cfg.days * DAY_S
    meta = {"config": cfg.to_dict(), "seed": cfg.seed, "window_start_ts": t0, "nominal_window_end_ts": nominal_end,
            "window_end_ts": float(max(nominal_end, tx.ts.max())),     # observation ends at the last transaction: nothing is "in the future"
            "rails": rails.provenance(), "synthetic": True,
            "n_accounts": n_acc, "n_txns": len(tx), "n_mules": int(accounts.is_mule_gt.sum()),
            "disclaimer": "Synthetic data. Ground-truth columns end in _gt and must never be used as features."}
    return Dataset(accounts, tx, pd.DataFrame(ring_rows), meta)


def generate_splits(base: GeneratorConfig, rails: RailRegistry | None = None,
                    unseen_scenarios=("circular_flow", "layering_chain", "fan_in_collection"),
                    unseen_overrides: dict | None = None) -> dict[str, Dataset]:
    """EXISTING benchmark (behaviour unchanged): independent train/val/test graphs with different seeds and
    disjoint account ids.

    NOTE - `test_unseen` is a *distribution-shifted* test graph, NOT a fully scenario-held-out one. Only the override
    below is applied to it; train/val/test_seen keep `base.scenarios`, so with the default config only `circular_flow`
    is genuinely unseen (layering_chain and fan_in_collection also occur in training, merely with deeper chains / larger
    rings in test_unseen). For a genuinely scenario-held-out evaluation use `generate_scenario_holdout_splits`.
    See docs/EXPERIMENTAL_DESIGN.md."""
    rails = rails or RailRegistry.from_yaml()
    out = {}
    for name, off in SPLIT_OFFSETS.items():
        cfg = base.with_(seed=base.seed + off, id_prefix=SPLIT_PREFIX[name])
        if name == "test_unseen":
            ov = dict(scenarios=tuple(unseen_scenarios), chain_depth_range=(4, 6), ring_size_range=(7, 14))
            ov.update(unseen_overrides or {})
            cfg = cfg.with_(**ov)
        out[name] = generate(cfg, rails)
    return out


# ----------------------------------------------------------------------------------------------------------------
# Scenario-held-out evaluation (separate from the benchmark above)
HOLDOUT_OFFSETS = {"train": 100, "val": 101, "test_seen": 102, "test_heldout": 103}     # seed blocks disjoint from SPLIT_OFFSETS
HOLDOUT_PREFIX = {"train": "HT", "val": "HV", "test_seen": "HS", "test_heldout": "HH"}  # account-id prefixes disjoint from SPLIT_PREFIX
DEFAULT_TRAIN_SCENARIOS = ("fan_in_collection", "fan_out_distribution")
DEFAULT_HELDOUT_SCENARIOS = ("layering_chain", "circular_flow")
_RESEED_STRIDE = 7919          # prime; used only if a split fails to contain every required scenario


def _generate_covering(cfg: GeneratorConfig, rails, required: tuple, max_attempts: int = 6) -> Dataset:
    """Generate `cfg`; if some required scenario got no ring by chance, deterministically re-seed (seed + k*stride)."""
    if cfg.n_rings < len(required):
        raise ValueError(f"n_rings={cfg.n_rings} cannot cover {len(required)} required scenarios")
    for k in range(max_attempts):
        ds = generate(cfg.with_(seed=cfg.seed + k * _RESEED_STRIDE), rails)
        if set(required) <= set(ds.rings.scenario):
            ds.meta["coverage_reseed_attempts"] = k
            return ds
    raise ValueError(f"could not generate every scenario in {required} within {max_attempts} attempts")


def generate_scenario_holdout_splits(base: GeneratorConfig, rails: RailRegistry | None = None,
                                     train_scenarios=DEFAULT_TRAIN_SCENARIOS,
                                     heldout_scenarios=DEFAULT_HELDOUT_SCENARIOS) -> dict[str, Dataset]:
    """Four independent graphs (own seeds, own account-id prefixes):
         train, val, test_seen  -> ONLY `train_scenarios`
         test_heldout           -> ONLY `heldout_scenarios` (all of them guaranteed present)
    All four splits use the same base generator configuration, with independent seeds and account-ID prefixes.
    Ring structures and transaction patterns are generated according to each scenario's own logic; the experiment evaluates
    transfer to different synthetic mule scenarios, not an isolated change in scenario labels."""
    train_scenarios, heldout_scenarios = tuple(train_scenarios), tuple(heldout_scenarios)
    if not train_scenarios or not heldout_scenarios:
        raise ValueError("train and held-out scenario sets must both be non-empty")
    if set(train_scenarios) & set(heldout_scenarios):
        raise ValueError(f"scenario sets overlap: {sorted(set(train_scenarios) & set(heldout_scenarios))}")
    rails = rails or RailRegistry.from_yaml()
    out = {}
    for name, off in HOLDOUT_OFFSETS.items():
        sc = heldout_scenarios if name == "test_heldout" else train_scenarios
        cfg = base.with_(seed=base.seed + off, id_prefix=HOLDOUT_PREFIX[name], scenarios=sc)
        out[name] = _generate_covering(cfg, rails, sc if name == "test_heldout" else ())
    return out


def audit_split_scenarios(splits: dict[str, Dataset]) -> dict:
    """Actual scenario labels per split, read from the GENERATED data (ring table, mule accounts and fraud transactions
    must agree) - never from configuration metadata."""
    rep = {}
    for k, d in splits.items():
        r = set(d.rings.scenario) if len(d.rings) else set()
        a = set(d.accounts.loc[d.accounts.is_mule_gt == 1, "scenario_gt"])
        t = set(d.txns.loc[d.txns.is_fraud_gt == 1, "scenario_gt"])
        rep[k] = {"rings": d.rings.scenario.value_counts().to_dict() if len(d.rings) else {}, "consistent": r == a == t, "scenarios": sorted(r)}
    return rep


def assert_scenarios_heldout(splits: dict[str, Dataset], heldout, train_scenarios, test_name: str = "test_heldout") -> dict:
    """Raise AssertionError unless (checked on the generated labels): no held-out scenario appears in any non-held-out
    split, the held-out split contains ONLY and ALL held-out scenarios, and the three label sources agree."""
    heldout, train_scenarios, rep = set(heldout), set(train_scenarios), audit_split_scenarios(splits)
    bad = [k for k, v in rep.items() if not v["consistent"]]
    assert not bad, f"ring/account/transaction scenario labels disagree in {bad}"
    for k, v in rep.items():
        have = set(v["scenarios"])
        if k == test_name:
            assert have == heldout, f"{k}: scenarios {sorted(have)} != held-out {sorted(heldout)}"
        else:
            assert not (have & heldout), f"{k} contains held-out scenarios {sorted(have & heldout)}"
            assert have <= train_scenarios, f"{k} contains unexpected scenarios {sorted(have - train_scenarios)}"
    return rep
