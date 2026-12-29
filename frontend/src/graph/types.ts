export type RiskBand = "low" | "review" | "high";
export interface GNode { id: string; kind?: string; community?: number; risk?: number;           // risk: model score 0..1 (optional)
  gt_is_mule?: number;                                                                           // benchmark label (synthetic) - never shown as a prediction
  evidence?: { feature: string; value: number | string; note?: string }[];
  x?: number; y?: number; vx?: number; vy?: number; fx?: number | null; fy?: number | null; }
export interface GEdge { src: string; dst: string; n_txn: number; amount: number; first_ts?: number; last_ts?: number; }
export interface GraphData { nodes: GNode[]; edges: GEdge[]; }
export interface Filters { minAmount: number; tsFrom?: number; tsTo?: number; minRisk: number; search: string; communities?: Set<number>; }
export const defaultFilters = (): Filters => ({ minAmount: 0, minRisk: 0, search: "" });
export type Renderer = "svg" | "canvas";
export interface ViewState { selected: string | null; pathNodes: Set<string>; pathEdges: Set<string>; community: number | null; }
