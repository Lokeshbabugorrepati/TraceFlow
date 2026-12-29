"""Aggregate result JSONs into results/RESULTS.md (mean Â± sd over replicates). Nothing is hand-typed."""
import glob, json, sys
import pandas as pd
rows, sels = [], []
for f in sorted(glob.glob("results/baselines_seed*.json")):
    P = json.load(open(f)); sels += P["selections_on_validation"]
    for r in P["rows"]: r["replicate_seed"] = P["seeds"][0]; rows.append(r)
df = pd.json_normalize(rows); M = ["pr_auc", "roc_auc", "precision", "recall", "f1", "fpr", "precision_at_npos", "recall_at_npos"]
fmt = lambda g: (g.mean().round(3).astype(str) + " Â± " + g.std().round(3).astype(str))
out = ["# Measured results (synthetic data only)\n", f"Replicates (generation seeds): {sorted(set(df.replicate_seed))}. Each replicate = 4 independent generated graphs (train/val/test_seen/test_unseen, disjoint account ids).\n"]
prev = df[df.model == "lightgbm"].groupby(["replicate_seed", "split"]).apply(lambda g: (g.n_pos / g.n).iloc[0], include_groups=False).unstack()
out += ["## Class prevalence (retail accounts)\n", prev.round(4).to_markdown(), "\n"]
out += ["## Selection made on VALIDATION only (per replicate)\n", pd.DataFrame(sels).to_markdown(index=False), "\n"]
for sp in ("val", "test_seen", "test_unseen"):
    d = df[df.split == sp]; t = fmt(d.groupby(["features", "model"])[M]).reset_index()
    lat = d.groupby(["features", "model"]).latency_ms_per_account.mean().round(4).rename("latency_ms/acct").reset_index()
    out += [f"## {sp}\n", t.merge(lat).to_markdown(index=False), "\n"]
# paired graph-feature gain per replicate
g = []
for m in ["lightgbm", "random_forest", "logreg", "isolation_forest"]:
    for sp in ("test_seen", "test_unseen"):
        a = df[(df.model == m) & (df.features == "account") & (df.split == sp)].set_index("replicate_seed").pr_auc
        b = df[(df.model == m) & (df.features == "account+graph") & (df.split == sp)].set_index("replicate_seed").pr_auc
        d = (b - a); g.append({"model": m, "split": sp, **{f"seed {k}": round(v, 3) for k, v in d.items()}, "mean": round(d.mean(), 3)})
out += ["## PR-AUC gain from adding graph features (account+graph minus account), per replicate\n", pd.DataFrame(g).to_markdown(index=False), "\n"]
sc = df[(df.model == "lightgbm") & (df.features == "account+graph") & (df.split.isin(["test_seen", "test_unseen"]))]
cols = [c for c in sc.columns if c.startswith("recall_by_scenario.")]
out += ["## Recall by scenario at the validation-chosen threshold (lightgbm, account+graph)\n", sc.groupby("split")[cols].mean().round(2).T.to_markdown(), "\n"]
try:
    T = pd.json_normalize(json.load(open("results/temporal.json"))["rows"])
    t = fmt(T.groupby(["features", "model"])[["pr_auc", "roc_auc", "precision", "recall", "f1", "fpr", "n_pos", "train_positives"]]).reset_index()
    out += ["## Temporal snapshots (train@T1, threshold@T2, test@T3; newly-emerging mules only)\n", t.to_markdown(index=False), "\n"]
except FileNotFoundError: pass
# ------------------------------------------------------------------------------------------------------------------
# Scenario-held-out experiment (SEPARATE from everything above; see docs/EXPERIMENTAL_DESIGN.md)
HF = sorted(glob.glob("results/heldout_seed*.json"))
if HF:
    hr, ha, hsel = [], {}, []
    for f in HF:
        P = json.load(open(f)); sd = P["seeds"][0]; hsel += P["selections_on_validation"]; ha[sd] = P["scenario_audit_from_generated_labels"][str(sd)]
        for r in P["rows"]: r["replicate_seed"] = sd; hr.append(r)
    H = pd.json_normalize(hr)
    out += ["\n---\n# SCENARIO-HELD-OUT EXPERIMENT (separate from the benchmark above)\n",
            f"Train/val/test_seen scenarios: {P['train_scenarios']} | test_heldout scenarios: {P['heldout_scenarios']}. All splits use the same base generator configuration, while ring structures and transaction patterns follow each scenario's own logic. Replicates: {sorted(set(H.replicate_seed))}.\n",
            "## Actual ring scenarios per split (counted from the GENERATED labels)\n",
            pd.DataFrame([{"seed": sd, "split": k, **v["rings"]} for sd, a in ha.items() for k, v in a.items()]).fillna(0).astype({c: int for c in ["circular_flow", "fan_in_collection", "fan_out_distribution", "layering_chain"] if True}, errors="ignore").to_markdown(index=False), "\n"]
    prev = H[H.model == "lightgbm"].groupby(["replicate_seed", "split"]).apply(lambda g: (g.n_pos / g.n).iloc[0], include_groups=False).unstack()
    out += ["## Class prevalence (retail accounts)\n", prev.round(4).to_markdown(), "\n", "## Selection made on VALIDATION only (per replicate)\n", pd.DataFrame(hsel).to_markdown(index=False), "\n"]
    for sp in ("val", "test_seen", "test_heldout"):
        d = H[H.split == sp]; t = fmt(d.groupby(["features", "model"])[M]).reset_index()
        lat = d.groupby(["features", "model"]).latency_ms_per_account.mean().round(4).rename("latency_ms/acct").reset_index()
        out += [f"## held-out experiment: {sp}\n", t.merge(lat).to_markdown(index=False), "\n"]
    g2 = []
    for m in ["lightgbm", "random_forest", "logreg", "isolation_forest"]:
        for sp in ("test_seen", "test_heldout"):
            a = H[(H.model == m) & (H.features == "account") & (H.split == sp)].set_index("replicate_seed").pr_auc
            b = H[(H.model == m) & (H.features == "account+graph") & (H.split == sp)].set_index("replicate_seed").pr_auc
            d = b - a; g2.append({"model": m, "split": sp, **{f"seed {k}": round(v, 3) for k, v in d.items()}, "mean": round(d.mean(), 3)})
    out += ["## PR-AUC gain from graph features (held-out experiment)\n", pd.DataFrame(g2).to_markdown(index=False), "\n"]
    ps = [{"model": r["model"], "features": r["features"], "split": r["split"], "scenario": sc, "seed": r["replicate_seed"], **m} for r in hr if "metrics_by_scenario" in r for sc, m in r["metrics_by_scenario"].items()]
    PS = pd.DataFrame(ps); pm = PS[(PS.model == "lightgbm") & (PS.features == "account+graph")]
    out += ["## Per-scenario metrics, LightGBM account+graph (positives = one scenario's mules; negatives = all non-mules)\n",
            fmt(pm.groupby(["split", "scenario"])[["pr_auc", "roc_auc", "precision", "recall", "n_pos"]]).reset_index().to_markdown(index=False), "\n",
            "## Per-scenario PR-AUC on test_heldout, every model (account+graph)\n",
            fmt(PS[(PS.features == "account+graph") & (PS.split == "test_heldout")].groupby(["model", "scenario"])[["pr_auc", "recall"]]).reset_index().to_markdown(index=False), "\n"]
    cmp_ = []
    for label, df_, sp in (("benchmark test_seen (3 train scenarios)", df, "test_seen"), ("benchmark test_unseen (PARTIALLY unseen)", df, "test_unseen"), ("held-out: test_seen (2 train scenarios)", H, "test_seen"), ("held-out: test_heldout (2 NEW scenarios)", H, "test_heldout")):
        x = df_[(df_.model == "lightgbm") & (df_.features == "account+graph") & (df_.split == sp)]
        cmp_.append({"evaluation": label, "pr_auc": f"{x.pr_auc.mean():.3f} Â± {x.pr_auc.std():.3f}", "recall": f"{x.recall.mean():.3f} Â± {x.recall.std():.3f}", "precision": f"{x.precision.mean():.3f} Â± {x.precision.std():.3f}", "prevalence": f"{(x.n_pos / x.n).mean():.4f}"})
    out += ["## Side-by-side: LightGBM account+graph (threshold from validation in every case)\n", pd.DataFrame(cmp_).to_markdown(index=False), "\n"]
open("results/RESULTS.md", "w").write("\n".join(out)); print("\n".join(out))

