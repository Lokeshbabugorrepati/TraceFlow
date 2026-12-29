/** Structured rendering for the API's account explanation. All API text is inserted using textContent. */

export interface Explanation {
  account_id: string;
  model_score: number;
  risk_band: "low" | "review" | "high";
  score_semantics: string;
  threshold: number;
  feature_contributions: {
    available: boolean;
    base_value?: number;
    raw_margin?: number;
    additivity_check?: boolean;
    top_features?: {
      feature: string;
      value: number;
      contribution: number;
      direction: string;
    }[];
  };
  motifs: {
    type: string;
    path?: string[];
    accounts: string[];
    txn_ids: string[];
    amount_total: number;
    t_start: number;
    t_end: number;
    prior_relationship_share?: number;
    model_contribution?: {
      sum_shap: number | null;
      share_of_positive_contribution: number | null;
      features: string[];
      note: string;
    };
  }[];
  transactions: {
    txn_id: string;
    src: string;
    dst: string;
    amount: number;
    ts: number;
    channel: string;
  }[];
  evidence_against: string[];
  limitations: string[];
  disclaimer: string;
}

const el = (tag: string, text?: string, cls?: string): HTMLElement => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
};

export const fmtNumber = (x: number): string => {
  if (!Number.isFinite(x)) return String(x);
  return x.toLocaleString("en-IN", { maximumFractionDigits: 6 });
};

export const fmtInr = (x: number) =>
  "\u20B9" + x.toLocaleString("en-IN", { maximumFractionDigits: 2 });

export const fmtTs = (t: number) => {
  if (!Number.isFinite(t)) return "Timestamp unavailable";
  return new Date(t * 1000).toISOString().replace("T", " ").slice(0, 19) + " UTC";
};

function section(title: string, detail?: string): HTMLElement {
  const wrap = el("section", undefined, "evidence-section");
  const heading = el("div", undefined, "evidence-section-heading");
  heading.append(el("h4", title));
  if (detail) heading.append(el("span", detail, "evidence-section-detail"));
  wrap.append(heading);
  return wrap;
}

function metric(label: string, value: string, note?: string): HTMLElement {
  const card = el("div", undefined, "evidence-metric");
  card.append(el("span", label, "evidence-metric-label"));
  card.append(el("strong", value, "evidence-metric-value"));
  if (note) card.append(el("small", note, "evidence-metric-note"));
  return card;
}

function list(items: string[], className = "evidence-list"): HTMLElement {
  const ul = el("ul", undefined, className);
  for (const item of items) ul.append(el("li", item));
  return ul;
}

function riskLabel(band: Explanation["risk_band"]): string {
  if (band === "high") return "High";
  if (band === "review") return "Review";
  return "Low";
}

export function renderEvidence(host: HTMLElement, ex: Explanation): void {
  host.replaceChildren();
  host.classList.add("evidence-panel--loaded");

  // Account identity and risk classification.
  const header = el("div", undefined, "evidence-account-header");
  const identity = el("div");
  identity.append(
    el("span", "ACCOUNT UNDER REVIEW", "evidence-eyebrow"),
    el("h3", ex.account_id, "evidence-account-id")
  );

  const risk = el("span", riskLabel(ex.risk_band), `evidence-risk evidence-risk--${ex.risk_band}`);
  header.append(identity, risk);
  host.append(header);

  // Model assessment. This is deliberately not described as a fraud probability.
  const assessment = el("section", undefined, `evidence-assessment evidence-assessment--${ex.risk_band}`);
  const scoreRow = el("div", undefined, "evidence-score-row");
  const scoreBlock = el("div");
  scoreBlock.append(
    el("span", "MODEL SCORE", "evidence-eyebrow"),
    el("strong", ex.model_score.toFixed(3), "evidence-score")
  );
  const thresholdBlock = el("div", undefined, "evidence-threshold");
  thresholdBlock.append(
    el("span", "Decision threshold"),
    el("strong", ex.threshold.toFixed(3))
  );
  scoreRow.append(scoreBlock, thresholdBlock);

  const scoreTrack = el("div", undefined, "evidence-score-track");
  const scoreFill = el("span", undefined, "evidence-score-fill");
  scoreFill.style.width = `${Math.max(0, Math.min(1, ex.model_score)) * 100}%`;
  scoreTrack.append(scoreFill);

  assessment.append(
    scoreRow,
    scoreTrack,
    el("p", ex.score_semantics, "evidence-score-semantics")
  );
  host.append(assessment);

  // Feature contribution evidence.
  const fcSection = section("Model feature contributions", "TreeSHAP \u00B7 log-odds");
  const fc = ex.feature_contributions;

  if (fc.available && fc.top_features?.length) {
    const max = Math.max(
      ...fc.top_features.map(f => Math.abs(f.contribution)),
      1e-9
    );

    const featureList = el("div", undefined, "evidence-feature-list");

    for (const feature of fc.top_features) {
      const row = el("div", undefined, "evidence-feature");
      const top = el("div", undefined, "evidence-feature-top");
      top.append(
        el("span", `${feature.feature} = ${fmtNumber(feature.value)}`, "evidence-feature-name"),
        el(
          "strong",
          `${feature.contribution > 0 ? "+" : ""}${feature.contribution.toFixed(3)}`,
          `evidence-feature-value ${feature.contribution >= 0 ? "is-positive" : "is-negative"}`
        )
      );

      const track = el("div", undefined, "evidence-feature-track");
      const bar = el(
        "span",
        undefined,
        `evidence-feature-bar bar ${feature.contribution >= 0 ? "is-positive" : "is-negative"}`
      );
      bar.style.width = `${Math.max(1, Math.abs(feature.contribution) / max * 100)}%`;
      track.append(bar);

      row.append(top, track);
      row.append(el(
        "small",
        `Input value: ${fmtNumber(feature.value)} \u00B7 ${feature.direction}`,
        "evidence-feature-note"
      ));
      featureList.append(row);
    }

    fcSection.append(featureList);
  } else {
    fcSection.append(el(
      "p",
      "Feature contribution details are unavailable for this account.",
      "evidence-empty"
    ));
  }
  host.append(fcSection);

  // Detected transaction patterns.
  const motifSection = section("Detected transaction patterns", `${ex.motifs.length} found`);

  if (!ex.motifs.length) {
    motifSection.append(el(
      "p",
      "No fan-in/fan-out transaction pattern was detected for this account.",
      "evidence-empty"
    ));
  }

  for (const motif of ex.motifs) {
    const card = el("article", undefined, "evidence-motif");
    const motifHeader = el("div", undefined, "evidence-motif-header");
    motifHeader.append(
      el("strong", motif.type.replace(/_/g, " "), "evidence-motif-title"),
      el("span", `${motif.txn_ids.length} transactions`, "evidence-motif-count")
    );

    const stats = el("div", undefined, "evidence-motif-stats");
    stats.append(
      metric("Total amount", fmtInr(motif.amount_total)),
      metric("Accounts", String(motif.accounts.length)),
      metric("Transaction IDs", String(motif.txn_ids.length))
    );

    card.append(
      motifHeader,
      stats,
      el("p", `${fmtTs(motif.t_start)} \u2192 ${fmtTs(motif.t_end)}`, "evidence-motif-time")
    );

    if (motif.path?.length) {
      card.append(el("p", `Flow path: ${motif.path.join(" \u2192 ")}`, "evidence-motif-path"));
    }

    if (motif.prior_relationship_share !== undefined) {
      card.append(el(
        "p",
        `${(motif.prior_relationship_share * 100).toFixed(1)}% of counterparties had an earlier relationship.`,
        "evidence-motif-note"
      ));
    }

    if (motif.model_contribution?.sum_shap != null) {
      card.append(el(
        "p",
        `Related-feature attribution: ${motif.model_contribution.sum_shap.toFixed(3)} log-odds. ${motif.model_contribution.note}`,
        "evidence-motif-note"
      ));
    }

    motifSection.append(card);
  }
  host.append(motifSection);

  // Evidence against the risk assessment.
  const againstSection = section("Evidence against", `${ex.evidence_against.length} items`);
  if (ex.evidence_against.length) {
    againstSection.append(list(ex.evidence_against, "evidence-list evidence-list--against"));
  } else {
    againstSection.append(el(
      "p",
      "No evidence-against items were returned by the API.",
      "evidence-empty"
    ));
  }
  host.append(againstSection);

  // Transactions cited by the explanation.
  const transactionSection = section(
    "Cited transactions",
    `${ex.transactions.length} records`
  );

  if (ex.transactions.length) {
    const tableWrap = el("div", undefined, "evidence-table-wrap");
    const table = el("table", undefined, "evidence-table");
    const thead = el("thead");
    const headerRow = el("tr");

    ["Transaction", "From", "To", "Amount", "Timestamp", "Channel"].forEach(label =>
      headerRow.append(el("th", label))
    );

    thead.append(headerRow);
    const tbody = el("tbody");

    for (const transaction of ex.transactions) {
      const row = el("tr");
      [
        transaction.txn_id,
        transaction.src,
        transaction.dst,
        fmtInr(transaction.amount),
        fmtTs(transaction.ts),
        transaction.channel
      ].forEach(value => row.append(el("td", value)));
      tbody.append(row);
    }

    table.append(thead, tbody);
    tableWrap.append(table);
    transactionSection.append(tableWrap);
  } else {
    transactionSection.append(el(
      "p",
      "No cited transaction records were returned.",
      "evidence-empty"
    ));
  }
  host.append(transactionSection);

  // Limitations and disclaimer.
  const limitationsSection = section("Limitations");
  if (ex.limitations.length) {
    limitationsSection.append(list(ex.limitations, "evidence-list evidence-list--limitations"));
  } else {
    limitationsSection.append(el(
      "p",
      "No additional limitations were returned by the API.",
      "evidence-empty"
    ));
  }
  host.append(limitationsSection);

  host.append(el("p", ex.disclaimer, "evidence-disclaimer"));
}
