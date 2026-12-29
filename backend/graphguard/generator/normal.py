"""Legitimate-behaviour simulation: customers, merchants, payroll, rent, family/contact networks,
group-payment collectors (a deliberate fan-in + rapid-forward *hard negative*), high-value P2M."""
from __future__ import annotations
import math
import numpy as np

HOUR_W = np.array([0.2, 0.1, 0.05, 0.05, 0.1, 0.3, 0.8, 1.5, 2.5, 3.5, 4.0, 4.2,
                   4.5, 4.2, 4.0, 4.0, 4.3, 4.8, 5.5, 6.0, 5.5, 4.0, 2.5, 1.0])
HOUR_P = HOUR_W / HOUR_W.sum()
DAY_S = 86400.0


class TxnBuffer:
    """Column store for transactions (indices into the account table)."""
    COLS = ("src", "dst", "ts", "amount", "channel", "cap", "ttype", "fraud", "ring", "scenario")

    def __init__(self):
        self.c = {k: [] for k in self.COLS}

    def add(self, src, dst, ts, amount, channel, cap, ttype, fraud=0, ring=-1, scenario=""):
        for k, v in zip(self.COLS, (src, dst, ts, amount, channel, cap, ttype, fraud, ring, scenario)):
            self.c[k].append(v)

    def add_many(self, src, dst, ts, amount, channel, cap, ttype):
        n = len(ts)
        self.c["src"].extend([src] * n if np.isscalar(src) else list(src))
        self.c["dst"].extend([dst] * n if np.isscalar(dst) else list(dst))
        self.c["ts"].extend(np.asarray(ts, float).tolist())
        self.c["amount"].extend(np.asarray(amount, float).tolist())
        self.c["channel"].extend(list(channel))
        self.c["cap"].extend(np.asarray(cap, float).tolist())
        self.c["ttype"].extend([ttype] * n)
        self.c["fraud"].extend([0] * n)
        self.c["ring"].extend([-1] * n)
        self.c["scenario"].extend([""] * n)


def day_probs(cfg, t0_weekday: int):
    """Weekend uplift x1.2, month-start (days 1-5) uplift x1.5 (salary/rent season)."""
    w = np.ones(cfg.days)
    for d in range(cfg.days):
        if (t0_weekday + d) % 7 >= 5:
            w[d] *= 1.2
        if d % 30 < 5:
            w[d] *= 1.5
    return w / w.sum()


def build_contacts(rng, cfg, cust_idx, city):
    """Directed contact lists; reciprocity makes ~half of the ties mutual (family/friends)."""
    n = len(cust_idx)
    by_city = {c: np.where(city == c)[0] for c in np.unique(city)}
    contacts = [set() for _ in range(n)]
    for i in range(n):
        k = 2 + rng.poisson(cfg.mean_contacts)
        for _ in range(k):
            pool = by_city[city[i]] if rng.random() < cfg.same_city_contact_share else None
            j = int(rng.choice(pool)) if pool is not None and len(pool) > 1 else int(rng.integers(n))
            if j != i:
                contacts[i].add(j)
                if rng.random() < cfg.contact_reciprocity:
                    contacts[j].add(i)
    return contacts


def _pick_channel_p2p(rng, n):
    return np.where(rng.random(n) < 0.90, "UPI", "IMPS")


def simulate_normal(rng, cfg, rails, buf, acc, contacts, active_from, t0, weekday0):
    """acc: dict of arrays (cust_idx, merch_idx, enh_mask, emp_idx, land_idx, mult, decoy list)."""
    cust, merch, emp, land = acc["cust"], acc["merch"], acc["emp"], acc["land"]
    mult = acc["mult"]
    dayp = day_probs(cfg, weekday0)
    months = max(1, math.ceil(cfg.days / 30))
    # merchant popularity ~ Zipf(1.0), shuffled
    pop = 1.0 / np.arange(1, len(merch) + 1)
    pop = pop[rng.permutation(len(merch))]
    pop /= pop.sum()
    enh = acc["enh_mask"]
    std_idx = np.where(~enh)[0]
    pop_std = pop[std_idx] / pop[std_idx].sum()
    rate_scale = cfg.mean_txn_per_month * cfg.days / 30.0 / cfg.rate_gamma_shape

    def stamp(n, lo_day=0):
        p = dayp.copy()
        p[:lo_day] = 0
        p /= p.sum()
        d = rng.choice(cfg.days, size=n, p=p)
        h = rng.choice(24, size=n, p=HOUR_P)
        return t0 + d * DAY_S + h * 3600 + rng.uniform(0, 3600, size=n)

    for i, ci in enumerate(cust):
        if active_from[i] is None:      # dormant mule: no background activity
            continue
        n = rng.poisson(rng.gamma(cfg.rate_gamma_shape, rate_scale) * (6.0 if i in acc['busy'] else 1.0))
        if n == 0:
            continue
        ts = stamp(n, active_from[i])
        is_m = rng.random(n) < cfg.p2m_share
        cts = np.array(sorted(contacts[i]), dtype=int)
        if len(cts) == 0:
            is_m[:] = True
        # P2M to (non-enhanced) merchants
        nm = int(is_m.sum())
        if nm:
            dst = merch[rng.choice(std_idx, size=nm, p=pop_std)]
            amt = np.round(rng.lognormal(*cfg.p2m_lognorm, size=nm), 2)
            cap = rails.cap("UPI_P2M_STANDARD", mult[i])
            amt = np.minimum(np.maximum(amt, 1.0), cap)
            buf.add_many(ci, dst, ts[is_m], amt, ["UPI"] * nm, [cap] * nm, "P2M")
        # P2P to contacts (Zipf over contact rank -> a few close contacts dominate)
        npp = n - nm
        if npp:
            w = 1.0 / np.arange(1, len(cts) + 1)
            w /= w.sum()
            dst = acc["cust"][rng.choice(cts, size=npp, p=w)]
            amt = rng.lognormal(*cfg.p2p_lognorm, size=npp)
            rnd = rng.random(npp) < 0.4
            amt = np.where(rnd, np.maximum(10, np.round(amt / 50) * 50), np.round(amt, 2))
            chan = _pick_channel_p2p(rng, npp)
            cap = np.where(chan == "UPI", rails.cap("UPI_P2P", mult[i]), rails.cap("IMPS", mult[i]))
            amt = np.minimum(np.maximum(amt, 1.0), cap)
            buf.add_many(ci, dst, ts[~is_m], amt, chan, cap, "P2P")

    # payroll: employer -> employee on days 0-2 of each 30-day block (NEFT/IMPS)
    for i, ci in enumerate(cust):
        if active_from[i] is None or rng.random() > cfg.employed_share:
            continue
        e = int(rng.choice(emp, p=acc["emp_w"]))
        sal = float(np.round(rng.lognormal(math.log(32000), 0.55) / 100) * 100)
        for m in range(months):
            d = m * 30 + int(rng.integers(0, 3))
            if d >= cfg.days or d < active_from[i]:
                continue
            ch = "NEFT" if rng.random() < 0.5 else "IMPS"
            cap = rails.cap(ch) if ch == "NEFT" else rails.cap("IMPS", 1.0)
            t = t0 + d * DAY_S + rng.uniform(9, 17) * 3600
            buf.add(e, ci, t, min(sal, cap), ch, np.nan if ch == "NEFT" else cap, "PAYROLL")
    # rent: round amounts to a landlord, first week of month
    for i, ci in enumerate(cust):
        if active_from[i] is None or rng.random() > cfg.renter_share:
            continue
        l = int(rng.choice(land, p=acc["land_w"]))
        rent = float(max(1000, np.round(rng.lognormal(math.log(11000), 0.5) / 500) * 500))
        for m in range(months):
            d = m * 30 + int(rng.integers(0, 7))
            if d >= cfg.days or d < active_from[i]:
                continue
            ch, cap = ("UPI", rails.cap("UPI_P2P", mult[i])) if rent <= rails.cap("UPI_P2P", mult[i]) else ("IMPS", rails.cap("IMPS", mult[i]))
            t = t0 + d * DAY_S + rng.uniform(8, 21) * 3600
            buf.add(ci, l, t, min(rent, cap), ch, cap, "RENT")
            acc["decoy"][l] = "landlord"
    # high-value legit P2M (tuition/insurance-style) to enhanced-category merchants
    enh_idx = np.where(enh)[0]
    if len(enh_idx):
        for i, ci in enumerate(cust):
            if active_from[i] is None or rng.random() > cfg.high_value_p2m_share:
                continue
            for _ in range(int(rng.integers(1, 3))):
                cap = rails.cap("UPI_P2M_ENHANCED", mult[i])
                amt = float(np.round(min(max(rng.lognormal(math.log(40000), 0.8), 5000), cap), 2))
                t = float(stamp(1, active_from[i])[0])
                buf.add(ci, merch[int(rng.choice(enh_idx))], t, amt, "UPI", cap, "P2M")
                acc["decoy"][ci] = acc["decoy"].get(ci, "high_value_p2m")
    # group-payment collectors: friends pay one person, who pays the merchant minutes later
    n_ev = int(round(cfg.group_payment_events_per_100_customers_month * len(cust) / 100 * cfg.days / 30))
    for _ in range(n_ev):
        i = int(rng.integers(len(cust)))
        cts = sorted(contacts[i])
        if active_from[i] is None or len(cts) < 2:
            continue
        friends = rng.choice(cts, size=min(len(cts), int(rng.integers(2, 6))), replace=False)
        d = int(rng.choice(cfg.days, p=dayp))
        if d < active_from[i]:
            continue
        t = t0 + d * DAY_S + rng.uniform(18, 22) * 3600
        tot, last = 0.0, t
        for f in friends:
            a = float(max(10, np.round(rng.lognormal(math.log(400), 0.5) / 10) * 10))
            tf = t + rng.uniform(0, 1800)
            cap = rails.cap("UPI_P2P", mult[int(f)])
            buf.add(cust[int(f)], cust[i], tf, min(a, cap), "UPI", cap, "P2P")
            tot += a
            last = max(last, tf)
        cap = rails.cap("UPI_P2M_STANDARD", mult[i])
        buf.add(cust[i], merch[int(rng.choice(std_idx, p=pop_std))], last + rng.uniform(300, 5400),
                min(tot, cap), "UPI", cap, "P2M")
        acc["decoy"][cust[i]] = "group_collector"

    # small businesses: many unrelated payers (fan-in) but lump payouts to suppliers hours-to-days later
    for sb in acc["small_biz"]:
        n_in = int(rng.integers(25, 70)); payers = rng.choice([c for c in cust if c != sb], size=n_in)
        ts = np.sort(stamp(n_in, active_from[sb] or 0)); amt = np.round(rng.lognormal(math.log(350), 0.8, size=n_in), 2)
        for pj, t, a in zip(payers, ts, amt):
            cap = rails.cap("UPI_P2P", mult[int(pj)]); buf.add(int(pj), sb, float(t), float(min(a, cap)), "UPI", cap, "P2P")
        for wk in range(0, cfg.days, 7):
            m_ = (ts >= t0 + wk * DAY_S) & (ts < t0 + (wk + 7) * DAY_S)
            tot = float(amt[m_].sum() * 0.7)
            if tot >= 100:
                cap = rails.cap("UPI_P2M_STANDARD", mult[sb])
                buf.add(sb, merch[int(rng.choice(std_idx, p=pop_std))], float(ts[m_].max() + rng.uniform(6, 72) * 3600),
                        min(tot, cap), "UPI", cap, "P2M")
