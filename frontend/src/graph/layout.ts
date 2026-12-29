import { forceSimulation, forceLink, forceManyBody, forceCenter, forceCollide } from "d3-force";
import type { GEdge, GNode } from "./types";
export interface LayoutOpts { width: number; height: number; ticks?: number; seed?: number; }
/** Runs the force simulation synchronously (no animation timer) so cost is measurable and testable. */
export function runLayout(nodes: GNode[], edges: GEdge[], o: LayoutOpts): number {
  const t0 = performance.now(); const byId = new Map(nodes.map(n => [n.id, n]));
  nodes.forEach((n, i) => { if (n.x === undefined) { const a = i * 2.399963, r = 12 * Math.sqrt(i + 1); n.x = o.width / 2 + r * Math.cos(a); n.y = o.height / 2 + r * Math.sin(a); } });
  const links = edges.filter(e => byId.has(e.src) && byId.has(e.dst)).map(e => ({ source: e.src, target: e.dst }));
  const sim = forceSimulation(nodes as any).stop()
    .force("link", forceLink(links).id((d: any) => d.id).distance(30).strength(0.4))
    .force("charge", forceManyBody().strength(-30).theta(0.9)).force("collide", forceCollide(4))
    .force("center", forceCenter(o.width / 2, o.height / 2));
  const n = o.ticks ?? Math.ceil(Math.log(sim.alphaMin()) / Math.log(1 - sim.alphaDecay()));
  for (let i = 0; i < n; i++) sim.tick();
  return performance.now() - t0;
}
