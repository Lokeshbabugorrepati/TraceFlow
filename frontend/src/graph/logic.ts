import type { Filters, GEdge, GNode, GraphData, RiskBand } from "./types";

export const riskBand = (r: number | undefined, review = 0.4, high = 0.7): RiskBand => r === undefined || r < review ? "low" : r < high ? "review" : "high";

/** Filtering: amount, time window, risk, community, free-text search. Edges drop when an endpoint drops. */
export function filterGraph(g: GraphData, f: Filters): GraphData {
  const q = f.search.trim().toLowerCase();
  const keepN = new Set(g.nodes.filter(n =>
    (n.risk ?? 0) >= f.minRisk && (!f.communities || f.communities.size === 0 || (n.community !== undefined && f.communities.has(n.community))) &&
    (!q || n.id.toLowerCase().includes(q))).map(n => n.id));
  const edges = g.edges.filter(e => e.amount >= f.minAmount && keepN.has(e.src) && keepN.has(e.dst) &&
    (f.tsFrom === undefined || (e.last_ts ?? Infinity) >= f.tsFrom) && (f.tsTo === undefined || (e.first_ts ?? -Infinity) <= f.tsTo));
  return { nodes: g.nodes.filter(n => keepN.has(n.id)), edges };
}

/** Directed shortest paths (BFS) following money direction; returns up to `limit` paths of node ids. */
export function directedPaths(edges: GEdge[], src: string, dst: string, maxHops = 4, limit = 5): string[][] {
  const adj = new Map<string, string[]>();
  for (const e of edges) (adj.get(e.src) ?? adj.set(e.src, []).get(e.src)!).push(e.dst);
  const dist = new Map<string, number>([[src, 0]]); const q = [src];
  while (q.length) { const u = q.shift()!; if (dist.get(u)! >= maxHops) continue;
    for (const v of adj.get(u) ?? []) if (!dist.has(v)) { dist.set(v, dist.get(u)! + 1); q.push(v); } }
  if (!dist.has(dst)) return [];
  const out: string[][] = []; const path = [src];
  const dfs = (u: string) => { if (out.length >= limit) return;
    if (u === dst) { out.push([...path]); return; }
    for (const v of adj.get(u) ?? []) if (dist.get(v) === dist.get(u)! + 1 && dist.get(v)! <= dist.get(dst)!) { path.push(v); dfs(v); path.pop(); } };
  dfs(src); return out;
}
export const pathEdgeKeys = (p: string[]) => new Set(p.slice(1).map((v, i) => `${p[i]}>${v}`));

export interface Inspection { id: string; inCount: number; outCount: number; inAmount: number; outAmount: number;
  passThrough: number; topCounterparties: { id: string; amount: number; dir: "in" | "out" }[]; evidence: NonNullable<GNode["evidence"]>; }
/** Evidence panel data: flow summary computed from the visible edges + model-provided evidence (never invented here). */
export function inspectNode(g: GraphData, id: string): Inspection | null {
  const n = g.nodes.find(x => x.id === id); if (!n) return null;
  const ins = g.edges.filter(e => e.dst === id), outs = g.edges.filter(e => e.src === id);
  const sum = (a: GEdge[]) => a.reduce((s, e) => s + e.amount, 0);
  const ai = sum(ins), ao = sum(outs), hi = Math.max(ai, ao);
  const cps = [...ins.map(e => ({ id: e.src, amount: e.amount, dir: "in" as const })), ...outs.map(e => ({ id: e.dst, amount: e.amount, dir: "out" as const }))]
    .sort((a, b) => b.amount - a.amount).slice(0, 5);
  return { id, inCount: ins.reduce((s, e) => s + e.n_txn, 0), outCount: outs.reduce((s, e) => s + e.n_txn, 0), inAmount: ai, outAmount: ao,
    passThrough: hi > 0 ? Math.min(ai, ao) / hi : 0, topCounterparties: cps, evidence: n.evidence ?? [] };
}
export const communityMembers = (g: GraphData, c: number) => new Set(g.nodes.filter(n => n.community === c).map(n => n.id));
