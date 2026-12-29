import type { Renderer } from "./types";
/** SVG gives per-element DOM events/accessibility but degrades with element count; Canvas scales further.
 *  The crossover (elements = nodes + edges) is a tunable default that bench/render-bench.html measures per device. */
export const DEFAULT_SVG_MAX_ELEMENTS = 1500;
export function chooseRenderer(nNodes: number, nEdges: number, opt: { force?: Renderer; svgMax?: number; reducedMotion?: boolean } = {}): Renderer {
  if (opt.force) return opt.force;
  return nNodes + nEdges <= (opt.svgMax ?? DEFAULT_SVG_MAX_ELEMENTS) ? "svg" : "canvas";
}
