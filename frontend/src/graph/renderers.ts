import { select } from "d3-selection";
import { quadtree, type Quadtree } from "d3-quadtree";
import type { GraphData, GNode, ViewState } from "./types";
import { riskBand } from "./logic";

export const COLOR = {
  low: "#64748b",
  review: "#e0a030",
  high: "#d6455d",
  unknown: "#8295a8",
  sel: "#42c8ed",
  direct: "#a9c9dc",
  incoming: "#f2b75e",
  outgoing: "#42c8ed",
  path: "#b28aff",
  comm: "#a78bfa"
};

export const nodeColor = (n: GNode) =>
  n.risk === undefined ? COLOR.unknown : COLOR[riskBand(n.risk)];

export const edgeWidth = (amount: number) =>
  Math.min(4, 0.7 + Math.log10(1 + Math.max(0, amount)) / 2.5);

export interface Transform {
  x: number;
  y: number;
  k: number;
}

export interface Drawer {
  draw(g: GraphData, v: ViewState, t: Transform, commSet: Set<string>): void;
  hit(sx: number, sy: number, t: Transform): string | null;
  resize(width: number, height: number): void;
  destroy(): void;
  el: Element;
}

function directNeighbours(g: GraphData, selected: string | null): Set<string> {
  const result = new Set<string>();
  if (!selected) return result;

  for (const edge of g.edges) {
    if (edge.src === selected) result.add(edge.dst);
    if (edge.dst === selected) result.add(edge.src);
  }

  result.delete(selected);
  return result;
}



function importantLabelIds(g: GraphData, selected: string | null, limit = 13): Set<string> {
  const ids = new Set<string>();
  if (!selected) return ids;
  ids.add(selected);

  const totals = new Map<string, { amount: number; transactions: number }>();
  for (const edge of g.edges) {
    let neighbour: string | null = null;
    if (edge.src === selected) neighbour = edge.dst;
    else if (edge.dst === selected) neighbour = edge.src;
    if (!neighbour) continue;
    const current = totals.get(neighbour) ?? { amount: 0, transactions: 0 };
    current.amount += Math.max(0, edge.amount || 0);
    current.transactions += Math.max(0, edge.n_txn || 0);
    totals.set(neighbour, current);
  }

  [...totals.entries()]
    .sort((a, b) => b[1].amount - a[1].amount ||
      b[1].transactions - a[1].transactions || a[0].localeCompare(b[0]))
    .slice(0, limit)
    .forEach(([id]) => ids.add(id));

  return ids;
}

function edgeStyle(
  src: string,
  dst: string,
  selected: string | null,
  path: boolean
) {
  if (path) {
    return { color: COLOR.path, opacity: 0.95, width: 2.8 };
  }

  if (selected && dst === selected) {
    return { color: COLOR.incoming, opacity: 0.88, width: 1.8 };
  }

  if (selected && src === selected) {
    return { color: COLOR.outgoing, opacity: 0.88, width: 1.8 };
  }

  return {
    color: "#71869a",
    opacity: selected ? 0.13 : 0.30,
    width: 0.8
  };
}

function nodeRadius(node: GNode, selected: string | null, direct: Set<string>) {
  if (node.id === selected) return 13;
  if (direct.has(node.id)) return 7;
  return 4.5;
}

export function svgDrawer(host: HTMLElement, w: number, h: number): Drawer {
  const svg = select(host).append("svg")
    .attr("viewBox", `0 0 ${w} ${h}`)
    .attr("width", "100%")
    .attr("height", "100%")
    .attr("preserveAspectRatio", "xMidYMid meet")
    .attr("role", "img")
    .attr("aria-label", "Interactive transaction graph");

  const defs = svg.append("defs");

  const glow = defs.append("filter")
    .attr("id", "traceflow-node-glow")
    .attr("x", "-100%")
    .attr("y", "-100%")
    .attr("width", "300%")
    .attr("height", "300%");

  glow.append("feGaussianBlur")
    .attr("stdDeviation", "4")
    .attr("result", "blur");

  const merge = glow.append("feMerge");
  merge.append("feMergeNode").attr("in", "blur");
  merge.append("feMergeNode").attr("in", "SourceGraphic");

  const markerData = [
    { id: "tf-arrow-default", color: "#71869a" },
    { id: "tf-arrow-in", color: COLOR.incoming },
    { id: "tf-arrow-out", color: COLOR.outgoing },
    { id: "tf-arrow-path", color: COLOR.path }
  ];

  markerData.forEach(item => {
    defs.append("marker")
      .attr("id", item.id)
      .attr("viewBox", "0 -5 10 10")
      .attr("refX", 10)
      .attr("refY", 0)
      .attr("markerWidth", 5)
      .attr("markerHeight", 5)
      .attr("orient", "auto")
      .append("path")
      .attr("d", "M0,-5L10,0L0,5")
      .attr("fill", item.color);
  });

  const root = svg.append("g");
  const edgeLayer = root.append("g").attr("class", "tf-edges");
  const nodeLayer = root.append("g").attr("class", "tf-nodes");
  const labelLayer = root.append("g").attr("class", "tf-labels");

  return {
    el: svg.node()!,
    hit: () => null,

    resize(width, height) {
      svg.attr("viewBox", `0 0 ${Math.max(1, width)} ${Math.max(1, height)}`);
    },

    draw(g, v, t, comm) {
      root.attr("transform", `translate(${t.x},${t.y}) scale(${t.k})`);

      const byId = new Map(g.nodes.map(n => [n.id, n]));
      const direct = directNeighbours(g, v.selected);
      const labelIds = importantLabelIds(g, v.selected);

      edgeLayer.selectAll<SVGLineElement, any>("line")
        .data(
          g.edges.filter(e => byId.has(e.src) && byId.has(e.dst)),
          (e: any) => e.src + ">" + e.dst
        )
        .join("line")
        .attr("x1", e => byId.get(e.src)!.x!)
        .attr("y1", e => byId.get(e.src)!.y!)
        .attr("x2", e => byId.get(e.dst)!.x!)
        .attr("y2", e => byId.get(e.dst)!.y!)
        .attr("stroke", e =>
          edgeStyle(e.src, e.dst, v.selected, v.pathEdges.has(e.src + ">" + e.dst)).color
        )
        .attr("stroke-width", e => {
          const style = edgeStyle(
            e.src, e.dst, v.selected,
            v.pathEdges.has(e.src + ">" + e.dst)
          );
          return Math.max(style.width, edgeWidth(e.amount) * (v.selected ? 0.65 : 1));
        })
        .attr("stroke-opacity", e =>
          edgeStyle(e.src, e.dst, v.selected, v.pathEdges.has(e.src + ">" + e.dst)).opacity
        )
        .attr("marker-end", e => {
          const style = edgeStyle(
            e.src, e.dst, v.selected,
            v.pathEdges.has(e.src + ">" + e.dst)
          );
          if (style.color === COLOR.path) return "url(#tf-arrow-path)";
          if (style.color === COLOR.incoming) return "url(#tf-arrow-in)";
          if (style.color === COLOR.outgoing) return "url(#tf-arrow-out)";
          return "url(#tf-arrow-default)";
        });

      nodeLayer.selectAll<SVGCircleElement, GNode>("circle")
        .data(g.nodes, (n: any) => n.id)
        .join("circle")
        .attr("data-id", n => n.id)
        .attr("cx", n => n.x!)
        .attr("cy", n => n.y!)
        .attr("r", n => nodeRadius(n, v.selected, direct))
        .attr("fill", nodeColor)
        .attr("stroke", n =>
          n.id === v.selected ? "#e7faff" :
          comm.has(n.id) ? COLOR.comm :
          direct.has(n.id) ? "#c5ddeb" : "#71869a"
        )
        .attr("stroke-width", n =>
          n.id === v.selected ? 3 :
          direct.has(n.id) || comm.has(n.id) ? 1.6 : 0.8
        )
        .attr("filter", n =>
          n.id === v.selected ? "url(#traceflow-node-glow)" : null
        )
        .attr("opacity", n =>
          v.pathNodes.size && !v.pathNodes.has(n.id) && n.id !== v.selected
            ? 0.18
            : v.selected && !direct.has(n.id) && n.id !== v.selected
              ? 0.65
              : 1
        )
        .attr("tabindex", 0)
        .attr("aria-label", n => `Account ${n.id}`)
        .style("cursor", "pointer")
        .selectAll("title")
        .data((n: GNode) => [n])
        .join("title")
        .text(n => `Account ${n.id}${n.kind ? ` Â· ${n.kind}` : ""}`);

      const labelled = g.nodes.filter(n => labelIds.has(n.id));

      labelLayer.selectAll<SVGTextElement, GNode>("text")
        .data(labelled, (n: any) => n.id)
        .join("text")
        .attr("x", n => {
          if (n.id === v.selected) return n.x! + 17;
          const dx = n.x! - (byId.get(v.selected!)?.x ?? n.x!);
          return n.x! + (dx >= 0 ? 10 : -10);
        })
        .attr("y", n => {
          if (n.id === v.selected) return n.y! + 4;
          const dy = n.y! - (byId.get(v.selected!)?.y ?? n.y!);
          return n.y! + (Math.abs(dy) < 18 ? 4 : dy > 0 ? 10 : -7);
        })
        .attr("text-anchor", n => {
          if (n.id === v.selected) return "start";
          return n.x! >= (byId.get(v.selected!)?.x ?? n.x!) ? "start" : "end";
        })
        .attr("fill", n => n.id === v.selected ? "#e8faff" : "#b7cad9")
        .attr("font-size", n => n.id === v.selected ? 12 : 9)
        .attr("font-weight", n => n.id === v.selected ? 750 : 550)
        .attr("paint-order", "stroke")
        .attr("stroke", "#08131f")
        .attr("stroke-width", 3)
        .attr("stroke-linejoin", "round")
        .attr("pointer-events", "none")
        .text(n => n.id);
    },

    destroy() {
      svg.remove();
    }
  };
}

export function canvasDrawer(
  host: HTMLElement,
  initialWidth: number,
  initialHeight: number
): Drawer {
  let w = Math.max(1, initialWidth);
  let h = Math.max(1, initialHeight);
  let dpr = typeof devicePixelRatio === "number" ? devicePixelRatio : 1;

  const cv = document.createElement("canvas");
  cv.style.width = "100%";
  cv.style.height = "100%";
  cv.setAttribute("role", "img");
  cv.setAttribute("aria-label", "Interactive transaction graph");
  host.appendChild(cv);

  const ctx = cv.getContext("2d");
  let tree: Quadtree<GNode> | null = null;

  function updateBackingStore() {
    dpr = typeof devicePixelRatio === "number" ? devicePixelRatio : 1;
    cv.width = Math.max(1, Math.round(w * dpr));
    cv.height = Math.max(1, Math.round(h * dpr));
  }

  function drawArrow(
    context: CanvasRenderingContext2D,
    x1: number, y1: number,
    x2: number, y2: number,
    color: string
  ) {
    const angle = Math.atan2(y2 - y1, x2 - x1);
    const size = 6;

    context.save();
    context.translate(x2, y2);
    context.rotate(angle);
    context.fillStyle = color;
    context.beginPath();
    context.moveTo(0, 0);
    context.lineTo(-size, -size * 0.55);
    context.lineTo(-size, size * 0.55);
    context.closePath();
    context.fill();
    context.restore();
  }

  return {
    el: cv,

    resize(width, height) {
      w = Math.max(1, width);
      h = Math.max(1, height);
      updateBackingStore();
    },

    draw(g, v, t, comm) {
      tree = quadtree<GNode>()
        .x(n => n.x!)
        .y(n => n.y!)
        .addAll(g.nodes);

      if (!ctx) return;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      ctx.save();
      ctx.translate(t.x, t.y);
      ctx.scale(t.k, t.k);

      const byId = new Map(g.nodes.map(n => [n.id, n]));
      const direct = directNeighbours(g, v.selected);
      const labelIds = importantLabelIds(g, v.selected);

      for (const edge of g.edges) {
        const a = byId.get(edge.src);
        const b = byId.get(edge.dst);
        if (!a || !b) continue;

        const onPath = v.pathEdges.has(edge.src + ">" + edge.dst);
        const style = edgeStyle(edge.src, edge.dst, v.selected, onPath);

        ctx.globalAlpha = style.opacity;
        ctx.strokeStyle = style.color;
        ctx.lineWidth = Math.max(style.width, edgeWidth(edge.amount) * 0.65);
        ctx.beginPath();
        ctx.moveTo(a.x!, a.y!);
        ctx.lineTo(b.x!, b.y!);
        ctx.stroke();

        drawArrow(ctx, a.x!, a.y!, b.x!, b.y!, style.color);
      }

      for (const node of g.nodes) {
        const selected = node.id === v.selected;
        const isDirect = direct.has(node.id);
        const radius = nodeRadius(node, v.selected, direct);

        ctx.globalAlpha =
          v.pathNodes.size && !v.pathNodes.has(node.id) && !selected
            ? 0.18
            : v.selected && !isDirect && !selected
              ? 0.65
              : 1;

        if (selected) {
          ctx.save();
          ctx.shadowColor = COLOR.sel;
          ctx.shadowBlur = 20;
          ctx.beginPath();
          ctx.arc(node.x!, node.y!, radius, 0, Math.PI * 2);
          ctx.fillStyle = COLOR.sel;
          ctx.fill();
          ctx.restore();
        }

        ctx.beginPath();
        ctx.arc(node.x!, node.y!, radius, 0, Math.PI * 2);
        ctx.fillStyle = nodeColor(node);
        ctx.fill();

        if (selected || isDirect || comm.has(node.id)) {
          ctx.lineWidth = selected ? 3 : 1.5;
          ctx.strokeStyle = selected
            ? "#e7faff"
            : comm.has(node.id)
              ? COLOR.comm
              : "#c5ddeb";
          ctx.stroke();
        }
      }

      // Labels are limited to the selected account and its direct counterparties.
      ctx.textBaseline = "middle";

      for (const node of g.nodes) {
        const selected = node.id === v.selected;
        if (!labelIds.has(node.id)) continue;

        ctx.globalAlpha = 1;
        ctx.font = selected ? "700 12px Inter, sans-serif" : "550 9px Inter, sans-serif";
        ctx.lineWidth = 3;
        ctx.strokeStyle = "#08131f";
        ctx.fillStyle = selected ? "#e8faff" : "#b7cad9";

        const center = g.nodes.find(n => n.id === v.selected);
        const dx = node.x! - (center?.x ?? node.x!);
        const dy = node.y! - (center?.y ?? node.y!);
        const labelX = node.x! + (selected ? 17 : dx >= 0 ? 10 : -10);
        const labelY = node.y! + (selected ? 1 : Math.abs(dy) < 18 ? 1 : dy > 0 ? 10 : -7);

        ctx.textAlign = selected || dx >= 0 ? "left" : "right";
        ctx.strokeText(node.id, labelX, labelY);
        ctx.fillText(node.id, labelX, labelY);
      }

      ctx.restore();
      ctx.globalAlpha = 1;
    },

    hit(sx, sy, t) {
      if (!tree) return null;

      const gx = (sx - t.x) / t.k;
      const gy = (sy - t.y) / t.k;
      const node = tree.find(gx, gy, 12 / t.k);
      return node ? node.id : null;
    },

    destroy() {
      cv.remove();
    }
  };
}

