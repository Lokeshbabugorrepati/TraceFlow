"""Mule / fraud-ring scenarios. Money is tracked in a per-ring ledger, so flows are conserved and
causal *by construction*: an account can only forward funds it has already received."""
from __future__ import annotations
import math
from collections import defaultdict
import numpy as np


def plan_ring(rng, cfg, scenario):
    """Decide the ring's structure (number of mule accounts per role) and its variant tags."""
    size = int(rng.integers(cfg.ring_size_range[0], cfg.ring_size_range[1] + 1))
    p = {"scenario": scenario, "depth": 0, "loops": 0, "n_chains": 0}
    if scenario == "fan_in_collection":
        relays = 1 if size < 8 else 2
        p.update(receivers=size - relays - 1, relays=relays, cashouts=1)
    elif scenario == "layering_chain":
        d = int(rng.integers(cfg.chain_depth_range[0], cfg.chain_depth_range[1] + 1))
        n_chains = max(1, (size - 1) // d)
        p.update(depth=d, n_chains=n_chains, receivers=n_chains, relays=n_chains * (d - 1), cashouts=1)
    elif scenario == "fan_out_distribution":
        c = 1 if size < 8 else 2
        p.update(sources=1, receivers=size - 1 - c, relays=0, cashouts=c)
    elif scenario == "circular_flow":
        p.update(loops=int(rng.integers(1, 4)), receivers=0, relays=size - 1, cashouts=1)
    else:
        raise ValueError(scenario)
    p["n_mules"] = p.get("sources", 0) + p["receivers"] + p["relays"] + p["cashouts"]
    u = rng.random()
    p["structured"] = bool(u < cfg.structuring_share)
    p["amount_profile"] = ("structured" if p["structured"] else
                           "ordinary" if rng.random() < cfg.ordinary_amount_share else "large")
    p["stealth"] = bool(rng.random() < cfg.stealth_share)
    p["burst"] = bool(rng.random() < cfg.burst_share)
    p["dormant"] = bool(rng.random() < cfg.dormant_share)
    p["forward_mode"] = "batch" if rng.random() < 0.6 else "per_credit"
    return p


class RingSim:
    def __init__(self, ring_id, plan, rng, cfg, rails, buf, mult, cust_pool, contacts, t_start):
        self.id, self.p, self.rng, self.cfg, self.rails = ring_id, plan, rng, cfg, rails
        self.buf, self.mult, self.pool, self.contacts = buf, mult, cust_pool, contacts
        self.ledger = defaultdict(float)
        self.last_in = {}
        self.victims = set()
        self.t_start = t_start
        dur = (rng.uniform(*cfg.burst_hours) * 3600 if plan["burst"]
               else min(rng.lognormal(math.log(cfg.ring_duration_median_h * 3600), 0.6), 10 * 86400))
        self.dur = dur
        self.t_end = t_start

    # -- primitives ---------------------------------------------------------------------------
    def _rail(self, amount, m):
        caps = {"UPI": self.rails.cap("UPI_P2P", m), "IMPS": self.rails.cap("IMPS", m),
                "NEFT": self.rails.cap("NEFT")}
        pref = {"UPI": 0.75, "IMPS": 0.20, "NEFT": 0.05}
        ok = [c for c in caps if amount <= caps[c]]
        if not ok:
            raise ValueError(f"amount {amount} exceeds every rail cap")
        w = np.array([pref[c] for c in ok]); w /= w.sum()
        ch = str(self.rng.choice(ok, p=w))
        return ch, (np.nan if ch == "NEFT" else caps[ch])

    def _emit(self, src, dst, t, amount):
        amount = round(float(amount), 2)
        ch, cap = self._rail(amount, self.mult[src] if src < len(self.mult) else 1.0)
        self.buf.add(src, dst, t, amount, ch, cap, "P2P", 1, self.id, self.p["scenario"])
        self.ledger[src] -= amount
        self.ledger[dst] += amount
        self.last_in[dst] = max(self.last_in.get(dst, 0.0), t)
        self.t_end = max(self.t_end, t)
        return amount

    def _delay(self):
        return float(self.rng.lognormal(math.log(self.cfg.forward_delay_median_min * 60),
                                        self.cfg.forward_delay_sigma))

    def _victim(self, mule):
        for _ in range(8):
            v = int(self.rng.choice(self.pool))
            if v not in self.contacts[mule]:           # strangers: no prior contact relation
                return v
        return v

    def _victim_amount(self, v, big=False):
        m = self.mult[v]
        if self.p["amount_profile"] == "structured":
            cap = self.rails.cap("UPI_P2P", m)
            return round(cap * float(self.rng.uniform(*self.cfg.structuring_band)), 2)
        if self.p["amount_profile"] == "ordinary":      # everyday-sized payments: no amount signal
            return round(float(min(max(self.rng.lognormal(math.log(1200), 0.9), 100), self.rails.cap("UPI_P2P", m))), 2)
        mu = math.log(60000 if big else 9000)
        return round(float(min(max(self.rng.lognormal(mu, 0.8), 500), self.rails.cap("IMPS", 1.0))), 2)

    def deposit(self, mule, big=False):
        v = self._victim(mule)
        self.victims.add(v)
        t = self.t_start + float(self.rng.uniform(0, self.dur))
        a = self._victim_amount(v, big)
        self.buf.add(v, mule, t, a, *self._rail(a, self.mult[v]), "P2P", 1, self.id, self.p["scenario"])
        self.ledger[mule] += a
        self.last_in[mule] = max(self.last_in.get(mule, 0.0), t)
        self.t_end = max(self.t_end, t)
        return t, a

    def drain(self, src, dst, pt=None, share=1.0, jitter=0.0):
        pt = self.rng.uniform(*self.cfg.pass_through_range) if pt is None else pt
        amt = pt * share * self.ledger[src]
        if amt < 1.0:
            return 0.0
        t = self.last_in[src] + self._delay() + float(self.rng.uniform(0, jitter))
        return self._emit(src, dst, t, min(amt, self.ledger[src]))

    # -- scenarios ----------------------------------------------------------------------------
    def run(self, roles):
        getattr(self, "_" + self.p["scenario"])(roles)
        return len(self.victims)

    def _k(self):
        lo, hi = self.cfg.victims_per_mule
        return int(self.rng.integers(lo, hi + 1))

    def _fan_in_collection(self, r):
        for m in r["receivers"]:
            credits = [self.deposit(m) for _ in range(self._k())]
            if self.p["forward_mode"] == "batch":
                self.drain(m, int(self.rng.choice(r["relays"])))
            else:
                pt = self.rng.uniform(*self.cfg.pass_through_range)
                for tc, a in credits:
                    amt = round(pt * a, 2)
                    if amt >= 1 and self.ledger[m] >= amt:
                        self._emit(m, int(self.rng.choice(r["relays"])), tc + self._delay(), amt)
        for rl in r["relays"]:
            if rl in self.last_in:
                self.drain(rl, r["cashouts"][0])

    def _layering_chain(self, r):
        d, n = self.p["depth"], self.p["n_chains"]
        heads, rest = r["receivers"], r["relays"]
        for c in range(n):
            chain = [heads[c]] + rest[c * (d - 1):(c + 1) * (d - 1)]
            for _ in range(self._k()):
                self.deposit(chain[0])
            for a, b in zip(chain, chain[1:]):
                self.drain(a, b)
            self.drain(chain[-1], r["cashouts"][0])

    def _fan_out_distribution(self, r):
        src = r["sources"][0]
        for _ in range(int(self.rng.integers(3, 9))):
            self.deposit(src, big=True)
        pt = self.rng.uniform(*self.cfg.pass_through_range)
        total = pt * self.ledger[src]
        shares = self.rng.dirichlet(np.full(len(r["receivers"]), 10.0))
        t0 = self.last_in[src] + self._delay()
        for m, s in zip(r["receivers"], shares):
            self._emit(src, m, t0 + float(self.rng.uniform(0, 1200)), total * s)
        for m in r["receivers"]:
            self.drain(m, int(self.rng.choice(r["cashouts"])))

    def _circular_flow(self, r):
        cyc = r["relays"]
        for _ in range(self._k() + 2):
            self.deposit(cyc[0], big=True)
        for _ in range(self.p["loops"]):
            for i, a in enumerate(cyc):
                self.drain(a, cyc[(i + 1) % len(cyc)], pt=float(self.rng.uniform(0.95, 0.995)))
        self.drain(cyc[0], r["cashouts"][0])
