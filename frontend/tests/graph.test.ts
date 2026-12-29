import { describe, it, expect, beforeEach } from "vitest";
import { chooseRenderer } from "../src/graph/strategy";
import { filterGraph, directedPaths, inspectNode, riskBand, communityMembers, pathEdgeKeys } from "../src/graph/logic";
import { runLayout } from "../src/graph/layout";
import { canvasDrawer, svgDrawer } from "../src/graph/renderers";
import { GraphView } from "../src/graph/GraphView";
import { defaultFilters, type GraphData } from "../src/graph/types";

const G: GraphData = {
  nodes: [{ id: "V1", risk: 0.1, community: 0 }, { id: "M1", risk: 0.9, community: 1, evidence: [{ feature: "rapid_forward_share", value: 0.93 }] },
          { id: "M2", risk: 0.8, community: 1 }, { id: "C1", risk: 0.75, community: 1 }, { id: "X", risk: 0.05, community: 2 }],
  edges: [{ src: "V1", dst: "M1", n_txn: 1, amount: 90000, first_ts: 10, last_ts: 10 }, { src: "M1", dst: "M2", n_txn: 1, amount: 85000, first_ts: 20, last_ts: 20 },
          { src: "M2", dst: "C1", n_txn: 2, amount: 80000, first_ts: 30, last_ts: 40 }, { src: "X", dst: "V1", n_txn: 5, amount: 300, first_ts: 1, last_ts: 50 },
          { src: "M1", dst: "C1", n_txn: 1, amount: 100, first_ts: 25, last_ts: 25 }],
};
const clone = () => structuredClone(G);

describe("renderer strategy", () => {
  it("svg for small, canvas for large, force wins", () => {
    expect(chooseRenderer(100, 200)).toBe("svg"); expect(chooseRenderer(1000, 2000)).toBe("canvas");
    expect(chooseRenderer(100, 200, { force: "canvas" })).toBe("canvas"); expect(chooseRenderer(10, 10, { svgMax: 5 })).toBe("canvas");
  });
});
describe("filtering", () => {
  it("min amount drops edges only", () => { const r = filterGraph(G, { ...defaultFilters(), minAmount: 1000 }); expect(r.edges.length).toBe(3); expect(r.nodes.length).toBe(5); });
  it("min risk drops nodes and their edges", () => { const r = filterGraph(G, { ...defaultFilters(), minRisk: 0.7 }); expect(r.nodes.map(n => n.id).sort()).toEqual(["C1", "M1", "M2"]); expect(r.edges.every(e => ["M1", "M2", "C1"].includes(e.src) && ["M1", "M2", "C1"].includes(e.dst))).toBe(true); });
  it("time window and search and community", () => {
    expect(filterGraph(G, { ...defaultFilters(), tsFrom: 35 }).edges.map(e => e.src + e.dst)).toEqual(["M2C1", "XV1"]);
    expect(filterGraph(G, { ...defaultFilters(), search: "m" }).nodes.map(n => n.id)).toEqual(["M1", "M2"]);
    expect(filterGraph(G, { ...defaultFilters(), communities: new Set([1]) }).nodes.length).toBe(3);
  });
});
describe("paths", () => {
  it("follows money direction and returns all shortest paths", () => {
    expect(directedPaths(G.edges, "V1", "C1")).toEqual([["V1", "M1", "C1"]]);
    expect(directedPaths(G.edges, "C1", "V1")).toEqual([]);
    expect(directedPaths(G.edges, "V1", "C1", 1)).toEqual([]);
  });
  it("edge keys", () => expect([...pathEdgeKeys(["a", "b", "c"])]).toEqual(["a>b", "b>c"]));
});
describe("inspection", () => {
  it("flow summary is computed from edges; evidence is passed through, not invented", () => {
    const i = inspectNode(G, "M1")!; expect(i.inAmount).toBe(90000); expect(i.outAmount).toBe(85100); expect(i.passThrough).toBeCloseTo(85100 / 90000);
    expect(i.evidence).toEqual([{ feature: "rapid_forward_share", value: 0.93 }]); expect(inspectNode(G, "V1")!.evidence).toEqual([]); expect(inspectNode(G, "nope")).toBeNull();
  });
  it("risk bands and community members", () => { expect(riskBand(0.1)).toBe("low"); expect(riskBand(0.5)).toBe("review"); expect(riskBand(0.9)).toBe("high"); expect([...communityMembers(G, 1)].sort()).toEqual(["C1", "M1", "M2"]); });
});
describe("layout", () => {
  it("assigns finite coordinates deterministically", () => {
    const a = clone().nodes, b = clone().nodes; runLayout(a, G.edges, { width: 400, height: 300, ticks: 50 }); runLayout(b, G.edges, { width: 400, height: 300, ticks: 50 });
    expect(a.every(n => Number.isFinite(n.x) && Number.isFinite(n.y))).toBe(true); expect(a.map(n => n.x)).toEqual(b.map(n => n.x));
  });
});
describe("renderers", () => {
  let host: HTMLElement; beforeEach(() => { document.body.innerHTML = ""; host = document.createElement("div"); document.body.appendChild(host); });
  const view = { selected: "M1", pathNodes: new Set<string>(), pathEdges: new Set<string>(), community: null };
  it("svg draws one circle per node and one line per edge, selected node emphasised", () => {
    const g = clone(); runLayout(g.nodes, g.edges, { width: 400, height: 300, ticks: 30 }); const d = svgDrawer(host, 400, 300); d.draw(g, view, { x: 0, y: 0, k: 1 }, new Set());
    expect(host.querySelectorAll("circle").length).toBe(5); expect(host.querySelectorAll("line").length).toBe(5);
    expect(host.querySelector('circle[data-id="M1"]')!.getAttribute("r")).toBe("13"); expect(host.querySelector("svg")!.getAttribute("aria-label")).toBeTruthy();
  });
  it("canvas hit-testing maps screen->graph coords under zoom/pan", () => {
    const g = clone(); g.nodes.forEach((n, i) => { n.x = 100 * i; n.y = 50; }); const d = canvasDrawer(host, 600, 300); const t = { x: 20, y: 10, k: 2 };
    d.draw(g, view, t, new Set());
    expect(d.hit(20 + 2 * 200, 10 + 2 * 50, t)).toBe("M2"); expect(d.hit(20 + 2 * 200 + 5, 10 + 2 * 50 - 4, t)).toBe("M2"); expect(d.hit(20 + 2 * 250, 10 + 100, t)).toBeNull();
  });
});
describe("GraphView integration", () => {
  it("selection, path highlight, filter-driven renderer switch, community", async () => {
    document.body.innerHTML = ""; const host = document.createElement("div"); document.body.appendChild(host);
    const v = new GraphView(host, 500, 300, { svgMax: 12 }); let got: any = null; v.on("select", (id, info) => { got = { id, info }; });
    v.setData(clone()); expect(v.renderer).toBe("svg");
    v.selectNode("M2"); expect(got.id).toBe("M2"); expect(got.info.outAmount).toBe(80000);
    expect(v.highlightPath("V1", "C1")).toEqual([["V1", "M1", "C1"]]); v.highlightCommunity(1); v.draw();
    expect(host.querySelectorAll("circle").length).toBe(3);
    v.setFilters({ minRisk: 0.7 }); expect(v.visible.nodes.length).toBe(3);
    v.setFilters({ minRisk: 0 }); const big = { nodes: Array.from({ length: 20 }, (_, i) => ({ id: "n" + i })), edges: [] }; v.setData(big); expect(v.renderer).toBe("canvas");
  });

  it("shows a ranked local view first, expands in batches, and preserves the full graph", () => {
    const nodes = [{ id: "ROOT" }, ...Array.from({ length: 30 }, (_, i) => ({ id: `N${i + 1}` }))];
    const edges = Array.from({ length: 30 }, (_, i) => ({
      src: "ROOT", dst: `N${i + 1}`, n_txn: i + 1, amount: (i + 1) * 100,
    }));
    const graph = { nodes, edges };
    const host = document.createElement("div");
    document.body.appendChild(host);
    const view = new GraphView(host, 700, 460);

    view.setData(graph);
    view.selectNode("ROOT", false);
    expect(view.visible.nodes).toHaveLength(13);
    expect(view.visible.edges).toHaveLength(12);
    expect(view.visible.nodes.some(n => n.id === "N30")).toBe(true);
    expect(view.canExpand).toBe(true);

    view.expandFocused(12);
    expect(view.visible.nodes).toHaveLength(25);
    expect(view.visible.edges).toHaveLength(24);

    view.showFullNetwork();
    expect(view.visible.nodes).toHaveLength(31);
    expect(view.visible.edges).toHaveLength(30);

    view.focusSelected();
    expect(view.visible.nodes).toHaveLength(25);
    view.destroy();
  });
});

import { renderEvidence, fmtInr, type Explanation } from "../src/graph/evidence";
describe("evidence panel", () => {
  const ex: Explanation = { account_id: "ACC<b>1</b>", model_score: 0.91, risk_band: "high", score_semantics: "uncalibrated model score; not a probability", threshold: 0.03,
    feature_contributions: { available: true, base_value: -3, raw_margin: 2.3, additivity_check: true, top_features: [{ feature: "rapid_forward_share", value: 0.93, contribution: 2.1, direction: "raises risk" }, { feature: "account_age_days", value: 400, contribution: -0.4, direction: "lowers risk" }] },
    motifs: [{ type: "layering_chain", path: ["V", "M1", "M2"], accounts: ["V", "M1", "M2"], txn_ids: ["t1", "t2"], amount_total: 19500, t_start: 1e9, t_end: 1e9 + 600, model_contribution: { sum_shap: 1.2, share_of_positive_contribution: 0.5, features: ["rapid_forward_share"], note: "heuristic" } }],
    transactions: [{ txn_id: "t1", src: "V", dst: "M1", amount: 10000, ts: 1e9, channel: "UPI" }], evidence_against: ["83% of senders were known contacts."], limitations: ["The model score is uncalibrated and is NOT a probability of fraud."], disclaimer: "Not definitive proof." };
  it("renders contributions, motifs, transactions, counter-evidence and limitations from the payload", () => {
    const host = document.createElement("div"); renderEvidence(host, ex); const t = host.textContent!;
    expect(t).toContain("rapid_forward_share = 0.93"); expect(t).toContain("layering chain"); expect(t).toContain("V → M1 → M2"); expect(t).toContain("t1");
    expect(t).toContain("83% of senders"); expect(t).toContain("NOT a probability"); expect(t).toContain(fmtInr(10000)); expect(host.querySelectorAll("li.x,.bar").length).toBe(2);
  });
  it("never interprets account text as HTML (no injection)", () => {
    const host = document.createElement("div"); renderEvidence(host, ex); expect(host.querySelector("b")).toBeNull(); expect(host.textContent).toContain("ACC<b>1</b>");
  });
  it("handles an account with no motifs and unavailable contributions", () => {
    const host = document.createElement("div"); renderEvidence(host, { ...ex, motifs: [], transactions: [], evidence_against: [], feature_contributions: { available: false } });
    expect(host.textContent).toContain("No fan-in/fan-out"); expect(host.textContent).toContain("unavailable");
  });
});
