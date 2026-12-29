// Node benchmark of the CPU-bound part (force layout). Rendering FPS must be measured in a browser: bench/render-bench.html
import { forceSimulation, forceLink, forceManyBody, forceCenter, forceCollide } from "d3-force";
function rng(s){ return () => (s = (s * 1664525 + 1013904223) % 4294967296) / 4294967296; }
for (const n of [250, 1000, 2500, 5000]) {
  const r = rng(7), nodes = Array.from({ length: n }, (_, i) => ({ id: i })), links = [];
  for (let i = 0; i < n * 2; i++) links.push({ source: Math.floor(r() * n), target: Math.floor(r() * n) });
  const t0 = performance.now();
  const sim = forceSimulation(nodes).stop().force("link", forceLink(links).distance(30).strength(0.4)).force("charge", forceManyBody().strength(-30).theta(0.9)).force("collide", forceCollide(4)).force("center", forceCenter(450, 300));
  const ticks = Math.ceil(Math.log(sim.alphaMin()) / Math.log(1 - sim.alphaDecay()));
  for (let i = 0; i < ticks; i++) sim.tick();
  console.log(`nodes=${n} edges=${links.length} ticks=${ticks} layout_ms=${(performance.now() - t0).toFixed(0)}`);
}
