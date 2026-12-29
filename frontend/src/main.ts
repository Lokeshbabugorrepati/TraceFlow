import { GraphView } from "./graph/GraphView";
import { renderEvidence, type Explanation } from "./graph/evidence";
import type { GNode } from "./graph/types";
import { NetworkScene } from "./visuals/NetworkScene";
import { CapabilityScenes } from "./visuals/CapabilityScenes";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";

const API: string =
  (import.meta as any).env?.VITE_API ?? "http://localhost:8000";

const $ = <T extends HTMLElement>(id: string): T => {
  const element = document.getElementById(id);
  if (!element) throw new Error(`Required element #${id} was not found.`);
  return element as T;
};

const graphElement = $("graph");
const evidenceElement = $("evidence");
const accountInput = $("account") as HTMLInputElement;
const investigateButton = $("go") as HTMLButtonElement;
const graphExpandButton = $("graph-expand") as HTMLButtonElement;
const graphFocusButton = $("graph-focus") as HTMLButtonElement;
const graphFullButton = $("graph-full") as HTMLButtonElement;
const graphCount = $("graph-count");

const view = new GraphView(graphElement, 900, 600);
const heroSceneElement = document.getElementById("hero-scene");
let heroScene: NetworkScene | null = null;

if (heroSceneElement) {
  try {
    const reducedMotion = window.matchMedia(
      "(prefers-reduced-motion: reduce)"
    ).matches;

    heroScene = new NetworkScene(heroSceneElement, { reducedMotion });
  } catch (error) {
    console.error("The 3D hero scene could not be initialized:", error);
    heroSceneElement.classList.add("scene-unavailable");
  }
}

gsap.registerPlugin(ScrollTrigger);

const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
let capabilityScenes: CapabilityScenes | null = null;

try {
  capabilityScenes = new CapabilityScenes(reducedMotion);
} catch (error) {
  console.error("Capability visualisations could not be initialized:", error);
}

if (!reducedMotion) {
  // The hero scene responds to the page position instead of looping in isolation.
  if (heroScene) {
    ScrollTrigger.create({
      trigger: "#home",
      start: "top top",
      end: "bottom top",
      scrub: 1.1,
      onUpdate: (self) => heroScene?.setScrollProgress(self.progress)
    });
  }

  // Reveal complete interface regions with a controlled, staggered entrance.
  gsap.fromTo(".hero-copy > *, .hero-topline, .hero-bottomline",
    { y: 22, opacity: 0 },
    { y: 0, opacity: 1, duration: 1.05, stagger: 0.11, ease: "power3.out", delay: 0.18 }
  );

  gsap.utils.toArray<HTMLElement>(".intel-panel").forEach((panel, index) => {
    gsap.fromTo(panel,
      { y: 58, opacity: 0, rotateX: 7, transformPerspective: 900 },
      {
        y: 0, opacity: 1, rotateX: 0, duration: 1.15,
        delay: index * 0.12, ease: "power3.out",
        scrollTrigger: { trigger: ".intelligence-board", start: "top 78%", once: true }
      }
    );
  });

  gsap.fromTo(".command-shell",
    { y: 65, opacity: 0, scale: 0.985 },
    {
      y: 0, opacity: 1, scale: 1, duration: 1.15, ease: "power3.out",
      scrollTrigger: { trigger: ".command-shell", start: "top 82%", once: true }
    }
  );

  gsap.fromTo(".method-orbit",
    { scale: 0.76, opacity: 0, rotateY: -22, rotateX: 12, transformPerspective: 1100 },
    {
      scale: 1, opacity: 1, rotateY: 0, rotateX: 0, duration: 1.5, ease: "power3.out",
      scrollTrigger: { trigger: ".method-section", start: "top 78%", once: true }
    }
  );

  gsap.fromTo(".method-content > div:last-child > *",
    { y: 28, opacity: 0 },
    { y: 0, opacity: 1, duration: .9, stagger: .12, ease: "power3.out",
      scrollTrigger: { trigger: ".method-content", start: "top 78%", once: true } }
  );

  // The workspace is an investigation surface, not a static form: reveal its
  // graph and evidence columns with a restrained depth transition.
  gsap.fromTo(".graph-column, .inspector-column",
    { y: 34, opacity: 0, rotateX: 3, transformPerspective: 1200 },
    { y: 0, opacity: 1, rotateX: 0, duration: 1.05, stagger: .14, ease: "power3.out",
      scrollTrigger: { trigger: ".command-body", start: "top 82%", once: true } }
  );

  // Subtle pointer parallax is applied to the capability panels, not their text.
  document.querySelectorAll<HTMLElement>(".intel-panel").forEach((panel) => {
    const visual = panel.querySelector<HTMLElement>(".intel-visual");
    if (!visual) return;
    panel.addEventListener("pointermove", (event) => {
      const rect = panel.getBoundingClientRect();
      const x = (event.clientX - rect.left) / rect.width - 0.5;
      const y = (event.clientY - rect.top) / rect.height - 0.5;
      gsap.to(visual, { rotateY: x * 5, rotateX: -y * 4, transformPerspective: 700, duration: 0.45, overwrite: true });
    });
    panel.addEventListener("pointerleave", () => {
      gsap.to(visual, { rotateY: 0, rotateX: 0, duration: 0.7, ease: "power3.out" });
    });
  });
}

window.addEventListener("pagehide", () => {
  heroScene?.destroy();
  capabilityScenes?.destroy();
}, { once: true });

let requestVersion = 0;
let activeAccount: string | null = null;

const status = document.createElement("div");
status.className = "investigation-status";
status.setAttribute("role", "status");
status.setAttribute("aria-live", "polite");

graphElement.insertAdjacentElement("beforebegin", status);

function setStatus(message: string, isError = false) {
  status.textContent = message;
  status.classList.toggle("is-error", isError);
}

function syncGraphActions() {
  const total = view.totalDirectCount;
  const visible = view.visibleDirectCount;
  const hasSelection = Boolean(activeAccount);

  graphExpandButton.disabled = !hasSelection || !view.canExpand;
  graphFocusButton.disabled = !hasSelection || view.isFocused;
  graphFullButton.disabled = !hasSelection || view.visible.nodes.length === 0 || !view.isFocused;
  graphCount.textContent = hasSelection
    ? view.isFocused
      ? `Showing ${visible} of ${total} direct counterparties`
      : `Full network · ${view.visible.nodes.length} accounts`
    : "No account selected";
}

async function fetchJson<T>(url: string): Promise<T> {
  const response = await fetch(url);

  if (!response.ok) {
    throw new Error(`API request failed (${response.status} ${response.statusText}).`);
  }

  return response.json() as Promise<T>;
}

async function load(id: string) {
  const accountId = id.trim();

  if (!accountId) {
    setStatus("Enter an account ID before investigating.", true);
    accountInput.focus();
    return;
  }

  const version = ++requestVersion;
  activeAccount = accountId;
  investigateButton.disabled = true;
  setStatus(`Loading transaction neighbourhood for ${accountId}...`);

  try {
    const [neighbourhood, explanation] = await Promise.all([
      fetchJson<{
        nodes: Array<{
          id: string;
          kind?: string;
          community?: number;
        }>;
        edges: Array<{
          src: string;
          dst: string;
          n_txn: number;
          amount: number;
          first_ts?: number;
          last_ts?: number;
        }>;
      }>(
        `${API}/graph/neighbourhood/${encodeURIComponent(accountId)}?hops=2&limit=300`
      ),
      fetch(
        `${API}/accounts/${encodeURIComponent(accountId)}/explanation`
      ).then(async (response) => {
        if (response.status === 404) return null;
        if (!response.ok) {
          throw new Error(
            `Explanation API failed (${response.status} ${response.statusText}).`
          );
        }
        return response.json() as Promise<Explanation>;
      })
    ]);

    if (version !== requestVersion) return;

    if (
      !neighbourhood ||
      !Array.isArray(neighbourhood.nodes) ||
      !Array.isArray(neighbourhood.edges)
    ) {
      throw new Error("The API returned an invalid neighbourhood response.");
    }

    if (neighbourhood.nodes.length === 0) {
      throw new Error(`No transaction neighbourhood found for ${accountId}.`);
    }

    const nodes: GNode[] = neighbourhood.nodes.map((node) => ({
      id: node.id,
      kind: node.kind,
      community: node.community,
      risk:
        node.id === accountId && explanation
          ? explanation.model_score
          : undefined
    }));

    graphElement.querySelector(".graph-empty")?.remove();
    graphElement.classList.add("has-graph");

    view.setData({
      nodes,
      edges: neighbourhood.edges
    });

    view.zoomToFit();

    // Programmatic selection must not trigger another API request.
    view.selectNode(accountId, false);
    syncGraphActions();

    if (explanation) {
      renderEvidence(evidenceElement, explanation);
    } else {
      evidenceElement.replaceChildren();
      const message = document.createElement("div");
      message.className = "evidence-placeholder";
      message.textContent =
        "No explanation is currently available for this account.";
      evidenceElement.appendChild(message);
    }

    setStatus(
      `Loaded ${accountId} · ${neighbourhood.nodes.length} accounts · ${neighbourhood.edges.length} connections`
    );
  } catch (error) {
    if (version !== requestVersion) return;

    const message =
      error instanceof Error ? error.message : "An unexpected error occurred.";

    setStatus(message, true);
  } finally {
    if (version === requestVersion) {
      investigateButton.disabled = false;
    }
  }
}

view.on("select", (id) => {
  if (id && id !== activeAccount) {
    accountInput.value = id;
    void load(id);
  }
});

graphExpandButton.addEventListener("click", () => {
  view.expandFocused(12);
  syncGraphActions();
});

graphFocusButton.addEventListener("click", () => {
  view.focusSelected();
  syncGraphActions();
});

graphFullButton.addEventListener("click", () => {
  view.showFullNetwork();
  syncGraphActions();
});

investigateButton.addEventListener("click", () => {
  void load(accountInput.value);
});

accountInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    void load(accountInput.value);
  }
});
