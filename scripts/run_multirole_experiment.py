import pandas as pd
import numpy as np
import networkx as nx

from graphguard.generator.generate import Dataset
from graphguard.ml.bundle import ModelBundle
from graphguard.rails import RailRegistry
from graphguard.graph.build import aggregate_edges


TOP_FRAC = 0.03
MIN_LINKS = 2
MIN_LINK_FRAC = 0.5
HUB_PERCENTILE = 99.0


def minmax(s):
    lo, hi = s.min(), s.max()
    if hi <= lo:
        return pd.Series(0.0, index=s.index)
    return (s - lo) / (hi - lo)


def expand_and_cluster(accounts, txns, seeds):
    """Experimental copy of the production expansion and Louvain logic."""
    e = aggregate_edges(txns)

    if len(e):
        deg = pd.concat([e.src, e.dst]).value_counts()
        hubs = set(
            deg[deg > np.percentile(deg.to_numpy(), HUB_PERCENTILE)].index
        )

        link = pd.concat([
            e[e.src.isin(seeds)].dst,
            e[e.dst.isin(seeds)].src
        ]).value_counts()

        nbrs = pd.concat([
            e.src.rename("a").to_frame().assign(b=e.dst),
            e.dst.rename("a").to_frame().assign(b=e.src)
        ])
        n_nbrs = nbrs.groupby("a").b.nunique()

        nodes = set(seeds) | {
            a for a, count in link.items()
            if count >= MIN_LINKS
            and a not in hubs
            and count / n_nbrs[a] >= MIN_LINK_FRAC
        }
    else:
        nodes = set(seeds)

    sub = e[e.src.isin(nodes) & e.dst.isin(nodes)]
    U = nx.Graph()
    U.add_nodes_from(nodes)

    for r in sub.itertuples(index=False):
        U.add_edge(r.src, r.dst, weight=float(np.log1p(r.amount)))

    parts = nx.community.louvain_communities(
        U, weight="weight", seed=1
    )
    parts = sorted(
        (sorted(p) for p in parts if len(p) >= 2),
        key=lambda p: (-len(p), p[0])
    )

    labels = {
        account: cluster_id
        for cluster_id, part in enumerate(parts)
        for account in part
    }
    return labels


def main():
    print("Loading dataset and saved model...")
    ds = Dataset.load("data/demo")
    rails = RailRegistry.from_yaml()
    bundle = ModelBundle.load("models/default")

    X = bundle.features(
        ds.accounts, ds.txns, rails, ds.meta["window_end_ts"]
    )

    # Ground truth is used only after candidate selection.
    gt = set(
        ds.accounts.loc[
            pd.to_numeric(ds.accounts["is_mule_gt"], errors="coerce")
            .fillna(0).eq(1),
            "account_id"
        ]
    )

    k = max(3, int(TOP_FRAC * len(X)))

    # Observable candidate eligibility.
    receiver_pool = X[X.n_in >= 1]
    relay_pool = X[(X.n_in >= 1) & (X.n_out >= 1)]
    cashout_pool = X[X.n_in >= 1]

    receiver_score = (
        minmax(np.log1p(receiver_pool.n_in))
        + minmax(np.log1p(receiver_pool.amt_in))
        + minmax(receiver_pool.in_deg)
        + minmax(receiver_pool.unique_sender_share)
    ) / 4

    relay_score = relay_pool.rapid_forward_share

    cashout_score = (
        minmax(np.log1p(cashout_pool.n_in))
        + minmax(np.log1p(cashout_pool.amt_in))
        + minmax(cashout_pool.in_deg)
        + (1 - minmax(cashout_pool.n_out))
        + (1 - minmax(cashout_pool.amt_out))
    ) / 5

    # Combined strategy: each role contributes a normalized score.
    combined = pd.concat([
        receiver_score.rename("receiver"),
        relay_score.rename("relay"),
        cashout_score.rename("cashout")
    ], axis=1).fillna(-np.inf)

    combined_score = combined.max(axis=1)
    combined_score = combined_score.replace(-np.inf, np.nan).dropna()

    strategies = [
        ("Current relay", relay_score),
        ("Receiver", receiver_score),
        ("Cashout", cashout_score),
        ("Combined multi-role", combined_score)
    ]

    print("\nAccounts:", len(X))
    print("Ground-truth mule accounts:", len(gt))
    print("Target seed budget:", k)
    print("\nCandidate selection uses no ground-truth labels.")

    summaries = []
    coverage = []

    for name, ranking in strategies:
        seeds = set(ranking.nlargest(k).index)
        labels = expand_and_cluster(ds.accounts, ds.txns, seeds)
        clustered = set(labels)

        seed_hits = len(seeds & gt)
        cluster_hits = len(clustered & gt)

        summaries.append({
            "strategy": name,
            "seeds": len(seeds),
            "seed_mules": seed_hits,
            "seed_precision_pct": round(
                100 * seed_hits / len(seeds), 2
            ) if seeds else 0,
            "seed_recall_pct": round(
                100 * seed_hits / len(gt), 2
            ) if gt else 0,
            "cluster_accounts": len(clustered),
            "cluster_mules": cluster_hits,
            "cluster_precision_pct": round(
                100 * cluster_hits / len(clustered), 2
            ) if clustered else 0,
            "cluster_recall_pct": round(
                100 * cluster_hits / len(gt), 2
            ) if gt else 0
        })

        for account in gt:
            row = ds.accounts.loc[
                ds.accounts.account_id == account
            ].iloc[0]
            coverage.append({
                "strategy": name,
                "account_id": account,
                "role": row.role_gt,
                "scenario": row.scenario_gt,
                "in_seed": account in seeds,
                "in_cluster": account in clustered
            })

    result = pd.DataFrame(summaries)
    cov = pd.DataFrame(coverage)

    print("\nOVERALL COMPARISON")
    print(result.to_string(index=False))

    for dimension in ["role", "scenario"]:
        print(f"\nSEED AND CLUSTER COVERAGE BY {dimension.upper()}")

        grouped = cov.groupby(["strategy", dimension]).agg(
            total=("account_id", "count"),
            seed_mules=("in_seed", "sum"),
            clustered_mules=("in_cluster", "sum")
        )
        grouped["seed_recall_pct"] = (
            grouped.seed_mules / grouped.total * 100
        ).round(2)
        grouped["cluster_recall_pct"] = (
            grouped.clustered_mules / grouped.total * 100
        ).round(2)

        print(grouped.to_string())

    result.to_csv("results/multirole_seed_experiment.csv", index=False)
    cov.to_csv("results/multirole_seed_coverage.csv", index=False)

    print("\nSaved:")
    print("results/multirole_seed_experiment.csv")
    print("results/multirole_seed_coverage.csv")


if __name__ == "__main__":
    main()
