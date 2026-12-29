import { zoom, zoomIdentity, type ZoomBehavior } from "d3-zoom";
import { select } from "d3-selection";
import { chooseRenderer } from "./strategy";
import { filterGraph, communityMembers, directedPaths, pathEdgeKeys, inspectNode, type Inspection } from "./logic";
import { runLayout } from "./layout";
import { canvasDrawer, svgDrawer, type Drawer, type Transform } from "./renderers";
import { defaultFilters, type Filters, type GraphData, type Renderer, type ViewState } from "./types";

type Handler = { select: (id: string | null, info: Inspection | null) => void };

export class GraphView {
  renderer: Renderer;
  private d!: Drawer;
  private t: Transform = { x: 0, y: 0, k: 1 };
  private full: GraphData = { nodes: [], edges: [] };
  private vis: GraphData = this.full;
  private f: Filters = defaultFilters();
  private v: ViewState = { selected: null, pathNodes: new Set(), pathEdges: new Set(), community: null };
  private z!: ZoomBehavior<Element, unknown>;
  private h: Partial<Handler> = {};
  private raf = 0;
  private resizeObserver: ResizeObserver | null = null;
  private focused = false;
  private focusLimit = 12;

  constructor(
    private host: HTMLElement,
    private w = 900,
    private ht = 600,
    private opt: { force?: Renderer; svgMax?: number } = {}
  ) {
    this.renderer = "svg";
    this.mount(this.renderer);

    if (typeof ResizeObserver !== "undefined") {
      this.resizeObserver = new ResizeObserver(entries => {
        const rect = entries[0]?.contentRect;
        if (!rect || rect.width <= 0 || rect.height <= 0) return;
        this.resize(rect.width, rect.height);
      });
      this.resizeObserver.observe(this.host);
    }
  }

  on<K extends keyof Handler>(k: K, fn: Handler[K]) {
    this.h[k] = fn;
    return this;
  }

  private mount(r: Renderer) {
    this.d?.destroy();
    this.renderer = r;

    this.d = r === "svg"
      ? svgDrawer(this.host, this.w, this.ht)
      : canvasDrawer(this.host, this.w, this.ht);

    this.z = zoom<Element, unknown>()
      .scaleExtent([0.1, 12])
      .on("zoom", ev => {
        this.t = { x: ev.transform.x, y: ev.transform.y, k: ev.transform.k };
        this.schedule();
      });

    select(this.d.el)
      .call(this.z as any)
      .on("click", (ev: MouseEvent) => this.onClick(ev));

    select(this.d.el).on("keydown", (ev: KeyboardEvent) => {
      if (ev.key === "Enter") {
        const id = (ev.target as Element).getAttribute?.("data-id");
        if (id) this.selectNode(id);
      }
    });

    select(this.d.el).call(this.z.transform as any, zoomIdentity
      .translate(this.t.x, this.t.y)
      .scale(this.t.k));
  }

  private onClick(ev: MouseEvent) {
    const id = this.renderer === "canvas"
      ? this.d.hit(ev.offsetX, ev.offsetY, this.t)
      : (ev.target as Element).getAttribute?.("data-id");

    this.selectNode(id ?? null);
  }

  private resize(width: number, height: number) {
    const nextWidth = Math.max(1, Math.round(width));
    const nextHeight = Math.max(1, Math.round(height));

    if (Math.abs(nextWidth - this.w) < 2 && Math.abs(nextHeight - this.ht) < 2) return;

    this.w = nextWidth;
    this.ht = nextHeight;
    this.d.resize(this.w, this.ht);

    if (this.focused && this.v.selected) {
      this.focusSelected(false);
    } else {
      runLayout(this.full.nodes, this.full.edges, {
        width: this.w,
        height: this.ht
      });
    }

    this.schedule();
  }

  setData(g: GraphData) {
    this.full = g;
    this.focused = false;
    this.focusLimit = 12;
    this.v.selected = null;
    this.v.pathNodes.clear();
    this.v.pathEdges.clear();
    this.applyFilters(true);
    return this;
  }

  setFilters(f: Partial<Filters>) {
    this.f = { ...this.f, ...f };
    this.focused = false;
    this.applyFilters(true);
  }

  private applyFilters(relayout: boolean) {
    this.vis = filterGraph(this.full, this.f);

    const r = chooseRenderer(this.vis.nodes.length, this.vis.edges.length, this.opt);
    if (r !== this.renderer) this.mount(r);

    if (relayout) {
      runLayout(this.full.nodes, this.full.edges, {
        width: this.w,
        height: this.ht
      });
    }

    this.schedule();
  }

  /**
   * Investigation-first view: show the selected account and its strongest
   * direct counterparties. The complete API graph remains in `this.full`.
   * Additional counterparties are revealed explicitly with expandFocused().
   */
  focusSelected(animate = true) {
    const id = this.v.selected;
    if (!id) return;

    const filtered = filterGraph(this.full, this.f);
    const selected = filtered.nodes.find(n => n.id === id);
    if (!selected) return;

    const totals = new Map<string, { amount: number; transactions: number }>();
    for (const edge of filtered.edges) {
      let neighbour: string | null = null;
      if (edge.src === id) neighbour = edge.dst;
      else if (edge.dst === id) neighbour = edge.src;
      if (!neighbour || neighbour === id) continue;

      const current = totals.get(neighbour) ?? { amount: 0, transactions: 0 };
      current.amount += Math.max(0, edge.amount || 0);
      current.transactions += Math.max(0, edge.n_txn || 0);
      totals.set(neighbour, current);
    }

    const ranked = [...totals.entries()].sort((a, b) =>
      b[1].amount - a[1].amount ||
      b[1].transactions - a[1].transactions ||
      a[0].localeCompare(b[0])
    );
    const visibleIds = new Set<string>([
      id,
      ...ranked.slice(0, this.focusLimit).map(([nodeId]) => nodeId)
    ]);

    // Only root-to-counterparty relationships are shown in the focused view.
    // Inter-counterparty links remain available in the full graph, but are
    // intentionally withheld here to prevent a dense hairball.
    const visibleNodes = filtered.nodes.filter(n => visibleIds.has(n.id));
    const visibleEdges = filtered.edges.filter(e =>
      (e.src === id && visibleIds.has(e.dst)) ||
      (e.dst === id && visibleIds.has(e.src))
    );

    const cx = this.w / 2;
    const cy = this.ht / 2;
    const maxRadius = Math.max(150, Math.min(225, Math.min(this.w, this.ht) * 0.46));

    selected.x = cx;
    selected.y = cy;
    selected.vx = 0;
    selected.vy = 0;

    const neighbours = visibleNodes.filter(n => n.id !== id)
      .sort((a, b) => {
        const ai = totals.get(a.id)!;
        const bi = totals.get(b.id)!;
        return bi.amount - ai.amount ||
          bi.transactions - ai.transactions ||
          a.id.localeCompare(b.id);
      });

    // Build concentric rings with increasing circumference.
    // Higher-ranked counterparties occupy the inner rings.
    const rings: number[] = [];
    let radius = Math.min(68, maxRadius);
    let capacity = 0;

    while (capacity < neighbours.length) {
      rings.push(radius);
      capacity += Math.max(7, Math.floor((2 * Math.PI * radius) / 56));

      if (radius >= maxRadius) break;
      radius = Math.min(maxRadius, radius + 40);
    }

    let neighbourIndex = 0;

    rings.forEach((ringRadius, ringIndex) => {
      const remaining = neighbours.length - neighbourIndex;
      if (remaining <= 0) return;

      const ringCapacity = Math.max(
        7,
        Math.floor((2 * Math.PI * ringRadius) / 56)
      );
      const count = Math.min(remaining, ringCapacity);
      const startAngle = -Math.PI / 2 + (ringIndex % 2) * (Math.PI / Math.max(1, count));

      for (let position = 0; position < count; position++) {
        const node = neighbours[neighbourIndex++];
        const angle = startAngle + (position / count) * Math.PI * 2;

        node.x = cx + Math.cos(angle) * ringRadius;
        node.y = cy + Math.sin(angle) * ringRadius;
        node.vx = 0;
        node.vy = 0;
      }
    });

    this.vis = { nodes: visibleNodes, edges: visibleEdges };
    this.focused = true;

    const renderer = chooseRenderer(this.vis.nodes.length, this.vis.edges.length, this.opt);
    if (renderer !== this.renderer) this.mount(renderer);

    if (animate) this.zoomToFit();
    this.schedule();
  }

  /** Reveal the next ranked group of direct counterparties. */
  expandFocused(step = 12) {
    if (!this.v.selected) return;
    const filtered = filterGraph(this.full, this.f);
    const totalDirect = new Set<string>();
    for (const edge of filtered.edges) {
      if (edge.src === this.v.selected) totalDirect.add(edge.dst);
      if (edge.dst === this.v.selected) totalDirect.add(edge.src);
    }
    this.focusLimit = Math.min(totalDirect.size, this.focusLimit + Math.max(1, step));
    this.focusSelected();
  }

  /** Restore every node and edge that passes the current filters. */
  showFullNetwork() {
    this.focused = false;
    this.vis = filterGraph(this.full, this.f);

    runLayout(this.full.nodes, this.full.edges, {
      width: this.w,
      height: this.ht
    });

    const renderer = chooseRenderer(this.vis.nodes.length, this.vis.edges.length, this.opt);
    if (renderer !== this.renderer) this.mount(renderer);

    this.zoomToFit();
    this.schedule();
  }

  selectNode(id: string | null, notify = true) {
    if (this.v.selected === id) {
      this.schedule();
      return;
    }

    this.v.selected = id;
    this.focusLimit = 12;

    if (id) {
      this.focusSelected();
    }

    if (notify) {
      this.h.select?.(id, id ? inspectNode(this.full, id) : null);
    }

    this.schedule();
  }

  highlightCommunity(c: number | null) {
    this.v.community = c;
    this.schedule();
  }

  highlightPath(src: string, dst: string, maxHops = 4) {
    const ps = directedPaths(filterGraph(this.full, this.f).edges, src, dst, maxHops, 5);
    this.v.pathNodes = new Set(ps.flat());
    this.v.pathEdges = new Set(ps.flatMap(p => [...pathEdgeKeys(p)]));
    this.schedule();
    return ps;
  }

  clearPath() {
    this.v.pathNodes = new Set();
    this.v.pathEdges = new Set();
    this.schedule();
  }

  zoomToFit() {
    const ns = this.vis.nodes;
    if (!ns.length) return;

    const xs = ns.map(n => n.x ?? this.w / 2);
    const ys = ns.map(n => n.y ?? this.ht / 2);

    const x0 = Math.min(...xs);
    const x1 = Math.max(...xs);
    const y0 = Math.min(...ys);
    const y1 = Math.max(...ys);

    const padding = 65;
    const k = Math.min(
      3.5,
      12,
      0.88 * Math.min(
        (this.w - padding * 2) / (x1 - x0 || 1),
        (this.ht - padding * 2) / (y1 - y0 || 1)
      )
    );

    const transform = zoomIdentity
      .translate(
        this.w / 2 - k * (x0 + x1) / 2,
        this.ht / 2 - k * (y0 + y1) / 2
      )
      .scale(k);

    select(this.d.el).call(this.z.transform as any, transform);
  }

  private schedule() {
    if (this.raf) return;

    const run = () => {
      this.raf = 0;
      this.draw();
    };

    this.raf = typeof requestAnimationFrame === "function"
      ? requestAnimationFrame(run)
      : setTimeout(run, 0) as unknown as number;
  }

  draw() {
    this.d.draw(
      this.vis,
      this.v,
      this.t,
      this.v.community === null
        ? new Set()
        : communityMembers(this.vis, this.v.community)
    );
  }

  get visible() {
    return this.vis;
  }

  get isFocused() {
    return this.focused;
  }

  get canExpand() {
    return this.focused && this.visibleDirectCount < this.totalDirectCount;
  }

  get visibleDirectCount() {
    return Math.max(0, this.vis.nodes.length - (this.v.selected ? 1 : 0));
  }

  get totalDirectCount() {
    if (!this.v.selected) return 0;
    const neighbours = new Set<string>();
    for (const edge of filterGraph(this.full, this.f).edges) {
      if (edge.src === this.v.selected) neighbours.add(edge.dst);
      if (edge.dst === this.v.selected) neighbours.add(edge.src);
    }
    return neighbours.size;
  }

  destroy() {
    this.resizeObserver?.disconnect();
    this.resizeObserver = null;

    if (this.raf) {
      if (typeof cancelAnimationFrame === "function") {
        cancelAnimationFrame(this.raf);
      } else {
        clearTimeout(this.raf);
      }
      this.raf = 0;
    }

    this.d?.destroy();
  }
}
