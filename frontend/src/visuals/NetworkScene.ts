import * as THREE from "three";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";

type SceneOptions = {
  reducedMotion?: boolean;
};

type ParticleRoute = {
  curve: THREE.CatmullRomCurve3;
  speed: number;
  offset: number;
};

export class NetworkScene {
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(43, 1, 0.1, 120);
  private renderer: THREE.WebGLRenderer;
  private composer!: EffectComposer;
  private bloom!: UnrealBloomPass;
  private root = new THREE.Group();
  private particles!: THREE.Points;
  private routes: ParticleRoute[] = [];
  private clock = new THREE.Clock();
  private frame = 0;
  private observer: ResizeObserver;
  private targetRotation = new THREE.Vector2();
  private reducedMotion: boolean;
  private disposed = false;

  constructor(
    private host: HTMLElement,
    options: SceneOptions = {}
  ) {
    this.reducedMotion = options.reducedMotion ?? false;

    this.renderer = new THREE.WebGLRenderer({
      alpha: true,
      antialias: true,
      powerPreference: "high-performance"
    });

    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.25;

    // Initialise the post-processing chain before the first resize/render.
    // Without these passes the hero throws during resize and remains blank.
    this.composer = new EffectComposer(this.renderer);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloom = new UnrealBloomPass(
      new THREE.Vector2(1, 1),
      1.35,
      0.82,
      0.12
    );
    this.composer.addPass(this.bloom);

    this.renderer.domElement.className = "network-scene-canvas";
    this.renderer.domElement.setAttribute("aria-hidden", "true");
    this.host.appendChild(this.renderer.domElement);

    this.scene.add(this.root);
    this.camera.position.set(1.7, 0.1, 19.5);

    this.scene.add(new THREE.AmbientLight(0x8bb8e8, 1.5));

    const blueLight = new THREE.PointLight(0x167aff, 170, 42);
    blueLight.position.set(-7, 5, 7);
    this.scene.add(blueLight);

    const cyanLight = new THREE.PointLight(0x20d9e8, 135, 38);
    cyanLight.position.set(7, -5, 5);
    this.scene.add(cyanLight);

    this.buildNetwork();
    this.buildStarField();

    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(this.host);

    this.host.addEventListener("pointermove", this.onPointerMove);
    this.host.addEventListener("pointerleave", this.onPointerLeave);

    this.resize();
    this.render();
  }

  private random(seed: number) {
    const value = Math.sin(seed * 127.1 + 311.7) * 43758.5453;
    return value - Math.floor(value);
  }

  private buildNetwork() {
    const clusterCenters = [
      new THREE.Vector3(-6.0, 2.3, -1.4),
      new THREE.Vector3(-2.4, 4.4, 1.5),
      new THREE.Vector3(3.1, 3.0, -1.2),
      new THREE.Vector3(5.0, -3.0, 1.2),
      new THREE.Vector3(-2.7, -4.0, -1.0)
    ];

    const clusterColors = [
      new THREE.Color(0x268cff),
      new THREE.Color(0x59d9f2),
      new THREE.Color(0x3889e8),
      new THREE.Color(0x1ec7cb),
      new THREE.Color(0x83baff)
    ];

    const nodes: THREE.Vector3[] = [];
    const nodeColors: THREE.Color[] = [];
    const clusterNodes: number[][] = [];

    // Five spatial communities, each with 24 entities.
    for (let cluster = 0; cluster < clusterCenters.length; cluster++) {
      const members: number[] = [];
      const center = clusterCenters[cluster];
      const color = clusterColors[cluster];

      for (let i = 0; i < 24; i++) {
        const seed = cluster * 100 + i + 1;

        const angle = this.random(seed) * Math.PI * 2;
        const elevation = (this.random(seed + 30) - 0.5) * 1.6;
        const radius = 1.0 + this.random(seed + 60) * 2.0;

        const position = new THREE.Vector3(
          center.x + Math.cos(angle) * radius,
          center.y + Math.sin(angle) * radius * 0.78,
          center.z + elevation * radius
        );

        members.push(nodes.length);
        nodes.push(position);

        const highlighted = i === 0 || i === 7;
        nodeColors.push(
          highlighted
            ? new THREE.Color(0xf4b85e)
            : color.clone().lerp(
                new THREE.Color(0xb2eaff),
                this.random(seed + 90) * 0.3
              )
        );
      }

      clusterNodes.push(members);

      // Subtle volumetric community glow.
      const glow = new THREE.Mesh(
        new THREE.SphereGeometry(2.9, 28, 22),
        new THREE.MeshBasicMaterial({
          color,
          transparent: true,
          opacity: 0.035,
          depthWrite: false,
          side: THREE.BackSide
        })
      );

      glow.position.copy(center);
      this.root.add(glow);
    }

    const linkSet = new Set<string>();
    const links: [number, number][] = [];

    const addLink = (a: number, b: number) => {
      if (a === b) return;
      const key = a < b ? `${a}-${b}` : `${b}-${a}`;

      if (!linkSet.has(key)) {
        linkSet.add(key);
        links.push([a, b]);
      }
    };

    // Connect each entity to its nearest neighbours within its cluster.
    for (const members of clusterNodes) {
      for (const index of members) {
        const nearest = members
          .filter((other) => other !== index)
          .map((other) => ({
            id: other,
            distance: nodes[index].distanceTo(nodes[other])
          }))
          .sort((a, b) => a.distance - b.distance)
          .slice(0, 4);

        for (const neighbour of nearest) {
          addLink(index, neighbour.id);
        }
      }
    }

    // Connect communities through selected bridge entities.
    for (let cluster = 0; cluster < clusterNodes.length - 1; cluster++) {
      const left = clusterNodes[cluster];
      const right = clusterNodes[cluster + 1];

      let bestA = left[0];
      let bestB = right[0];
      let bestDistance = Infinity;

      for (const a of left) {
        for (const b of right) {
          const distance = nodes[a].distanceTo(nodes[b]);

          if (distance < bestDistance) {
            bestDistance = distance;
            bestA = a;
            bestB = b;
          }
        }
      }

      addLink(bestA, bestB);

      // Additional connections create a more natural network structure.
      addLink(left[7], right[12]);
      addLink(left[15], right[4]);
    }

    // Add a few longer-range relationships.
    addLink(clusterNodes[0][2], clusterNodes[2][11]);
    addLink(clusterNodes[1][18], clusterNodes[3][6]);
    addLink(clusterNodes[2][19], clusterNodes[4][8]);
    addLink(clusterNodes[4][20], clusterNodes[0][13]);

    const linePositions: number[] = [];
    const lineColors: number[] = [];

    for (const [a, b] of links) {
      const start = nodes[a];
      const end = nodes[b];

      linePositions.push(
        start.x, start.y, start.z,
        end.x, end.y, end.z
      );

      const bridge = clusterNodes.some(
        (members, index) =>
          members.includes(a) &&
          clusterNodes[(index + 1) % clusterNodes.length].includes(b)
      );

      const color = bridge
        ? new THREE.Color(0x63ddec)
        : nodeColors[a].clone().lerp(nodeColors[b], 0.5);

      const faded = color.clone().multiplyScalar(0.55);
      lineColors.push(
        faded.r, faded.g, faded.b,
        faded.r, faded.g, faded.b
      );

      const midpoint = start.clone().lerp(end, 0.5);
      midpoint.z += 0.35;

      this.routes.push({
        curve: new THREE.CatmullRomCurve3([
          start.clone(),
          midpoint,
          end.clone()
        ]),
        speed: 0.045 + this.random(a * 13 + b) * 0.065,
        offset: this.random(a * 31 + b * 7)
      });
    }

    const lineGeometry = new THREE.BufferGeometry();
    lineGeometry.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(linePositions, 3)
    );
    lineGeometry.setAttribute(
      "color",
      new THREE.Float32BufferAttribute(lineColors, 3)
    );

    const lines = new THREE.LineSegments(
      lineGeometry,
      new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity: 0.58,
        blending: THREE.AdditiveBlending,
        depthWrite: false
      })
    );

    this.root.add(lines);

    // A small set of luminous 3D filaments gives the network a readable,
    // layered structure instead of relying on hairline wireframe edges.
    const filamentMaterial = new THREE.MeshBasicMaterial({
      color: 0x48c9f2,
      transparent: true,
      opacity: 0.42,
      blending: THREE.AdditiveBlending,
      depthWrite: false
    });
    links.forEach(([a, b], index) => {
      if (index % 7 !== 0) return;
      const curve = new THREE.CatmullRomCurve3([
        nodes[a].clone(),
        nodes[a].clone().lerp(nodes[b], 0.5).add(new THREE.Vector3(0, 0, 0.22)),
        nodes[b].clone()
      ]);
      const tube = new THREE.Mesh(
        new THREE.TubeGeometry(curve, 18, 0.012, 5, false),
        filamentMaterial.clone()
      );
      this.root.add(tube);
    });

    // Visible 3D hubs create foreground/midground depth and focal points.
    clusterCenters.forEach((center, index) => {
      const hub = new THREE.Mesh(
        new THREE.SphereGeometry(index === 2 ? 0.18 : 0.13, 20, 16),
        new THREE.MeshStandardMaterial({
          color: clusterColors[index],
          emissive: clusterColors[index],
          emissiveIntensity: 2.1,
          roughness: 0.28,
          metalness: 0.18
        })
      );
      hub.position.copy(center);
      this.root.add(hub);

      const halo = new THREE.Mesh(
        new THREE.TorusGeometry(index === 2 ? 0.42 : 0.31, 0.009, 8, 64),
        new THREE.MeshBasicMaterial({
          color: clusterColors[index],
          transparent: true,
          opacity: 0.65,
          blending: THREE.AdditiveBlending
        })
      );
      halo.position.copy(center);
      halo.rotation.x = Math.PI / 2.4;
      this.root.add(halo);
    });

    // Add a second, softer connection layer.
    const glowLines = new THREE.LineSegments(
      lineGeometry,
      new THREE.LineBasicMaterial({
        color: 0x168eea,
        transparent: true,
        opacity: 0.075,
        blending: THREE.AdditiveBlending,
        depthWrite: false
      })
    );

    this.root.add(glowLines);

    // Render nodes with per-entity colours.
    const nodeGeometry = new THREE.BufferGeometry();
    const nodePositions: number[] = [];
    const colors: number[] = [];

    nodes.forEach((point, index) => {
      nodePositions.push(point.x, point.y, point.z);
      colors.push(
        nodeColors[index].r,
        nodeColors[index].g,
        nodeColors[index].b
      );
    });

    nodeGeometry.setAttribute(
      "position",
      new THREE.Float32BufferAttribute(nodePositions, 3)
    );
    nodeGeometry.setAttribute(
      "color",
      new THREE.Float32BufferAttribute(colors, 3)
    );

    const nodePoints = new THREE.Points(
      nodeGeometry,
      new THREE.PointsMaterial({
        color: 0xffffff,
        vertexColors: true,
        size: 0.17,
        sizeAttenuation: true,
        transparent: true,
        opacity: 1,
        blending: THREE.AdditiveBlending,
        depthWrite: false
      })
    );

    this.root.add(nodePoints);

    nodes.forEach((point, index) => {
      if (index % 5 !== 0) return;
      const core = new THREE.Mesh(
        new THREE.SphereGeometry(index % 10 === 0 ? 0.075 : 0.045, 12, 10),
        new THREE.MeshBasicMaterial({
          color: nodeColors[index],
          transparent: true,
          opacity: 0.95
        })
      );
      core.position.copy(point);
      this.root.add(core);
    });

    // Animated transaction-flow particles.
    const particleCount = Math.min(this.routes.length, 180);
    const particleGeometry = new THREE.BufferGeometry();
    const particlePositions = new Float32Array(particleCount * 3);
    const particleColors = new Float32Array(particleCount * 3);

    for (let i = 0; i < particleCount; i++) {
      particleColors[i * 3] = 0.35;
      particleColors[i * 3 + 1] = 0.88;
      particleColors[i * 3 + 2] = 1.0;
    }

    particleGeometry.setAttribute(
      "position",
      new THREE.BufferAttribute(particlePositions, 3)
    );
    particleGeometry.setAttribute(
      "color",
      new THREE.BufferAttribute(particleColors, 3)
    );

    this.particles = new THREE.Points(
      particleGeometry,
      new THREE.PointsMaterial({
        color: 0xffffff,
        vertexColors: true,
        size: 0.075,
        transparent: true,
        opacity: 0.95,
        sizeAttenuation: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false
      })
    );

    this.root.add(this.particles);
  }

  private buildStarField() {
    const positions = new Float32Array(700 * 3);

    for (let i = 0; i < 700; i++) {
      const seed = i + 1000;

      positions[i * 3] = (this.random(seed) - 0.5) * 34;
      positions[i * 3 + 1] = (this.random(seed + 20) - 0.5) * 25;
      positions[i * 3 + 2] = -7 - this.random(seed + 40) * 16;
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      "position",
      new THREE.BufferAttribute(positions, 3)
    );

    this.root.add(
      new THREE.Points(
        geometry,
        new THREE.PointsMaterial({
          color: 0x528cba,
          size: 0.025,
          transparent: true,
          opacity: 0.42,
          depthWrite: false
        })
      )
    );
  }

  private onPointerMove = (event: PointerEvent) => {
    const rect = this.host.getBoundingClientRect();

    const x = (event.clientX - rect.left) / rect.width;
    const y = (event.clientY - rect.top) / rect.height;

    this.targetRotation.set(
      (0.5 - y) * 0.11,
      (x - 0.5) * 0.16
    );
  };

  private onPointerLeave = () => {
    this.targetRotation.set(0, 0);
  };

  private resize() {
    if (this.disposed) return;

    const width = Math.max(1, this.host.clientWidth);
    const height = Math.max(1, this.host.clientHeight);

    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
    this.composer.setSize(width, height);
    this.bloom.setSize(width, height);
  }

  private render = () => {
    if (this.disposed) return;

    this.frame = requestAnimationFrame(this.render);

    const delta = Math.min(this.clock.getDelta(), 0.05);
    const elapsed = this.clock.elapsedTime;

    if (!this.reducedMotion) {
      this.root.rotation.y += delta * 0.018;

      this.root.rotation.x +=
        (this.targetRotation.x - this.root.rotation.x) * 0.025;

      this.root.rotation.y +=
        (this.targetRotation.y - this.root.rotation.y) * 0.025;

      const positions = this.particles.geometry.getAttribute(
        "position"
      ) as THREE.BufferAttribute;

      const particleCount = Math.min(this.routes.length, 180);

      for (let i = 0; i < particleCount; i++) {
        const route = this.routes[i];
        const progress = (elapsed * route.speed + route.offset) % 1;
        const point = route.curve.getPoint(progress);

        positions.setXYZ(i, point.x, point.y, point.z);
      }

      positions.needsUpdate = true;
    }

    this.composer.render();
  };

  setScrollProgress(progress: number) {
    const value = Math.max(0, Math.min(1, progress));

    this.root.position.y = -value * 0.85;
    this.root.rotation.z = value * 0.09;
    this.camera.position.z = 17.5 - value * 1.2;
    this.camera.lookAt(1.7, 0, 0);
  }

  destroy() {
    if (this.disposed) return;

    this.disposed = true;
    cancelAnimationFrame(this.frame);
    this.observer.disconnect();

    this.host.removeEventListener("pointermove", this.onPointerMove);
    this.host.removeEventListener("pointerleave", this.onPointerLeave);

    this.scene.traverse((object) => {
      if (
        object instanceof THREE.Mesh ||
        object instanceof THREE.Points ||
        object instanceof THREE.LineSegments
      ) {
        object.geometry.dispose();

        const material = object.material;

        if (Array.isArray(material)) {
          material.forEach((item) => item.dispose());
        } else {
          material.dispose();
        }
      }
    });

    this.composer.dispose();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }
}
