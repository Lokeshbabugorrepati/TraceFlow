import * as THREE from "three";

type Mode = "network" | "risk" | "evidence" | "method" | "investigation";
type SceneRecord = {
  host: HTMLElement;
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  root: THREE.Group;
  mode: Mode;
  clock: THREE.Clock;
  frame: number;
  observer: ResizeObserver;
  pointerX: number;
  pointerY: number;
};

/** Decorative 3D scenes. The live investigation graph remains owned by GraphView. */
export class CapabilityScenes {
  private records: SceneRecord[] = [];
  private reducedMotion: boolean;

  constructor(reducedMotion = false) {
    this.reducedMotion = reducedMotion;
    const targets: Array<[string, Mode]> = [
      [".network-visual", "network"],
      [".risk-visual", "risk"],
      [".evidence-visual", "evidence"],
      [".method-orbit", "method"],
      ["#graph", "investigation"]
    ];
    for (const [selector, mode] of targets) {
      const host = document.querySelector<HTMLElement>(selector);
      if (host) this.mount(host, mode);
    }
  }

  private mount(host: HTMLElement, mode: Mode) {
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(37, 1, 0.1, 100);
    camera.position.set(0, 0, mode === "investigation" ? 7.15 : mode === "method" ? 8 : 7.6);
    const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true, powerPreference: "low-power" });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.35));
    renderer.setClearColor(0x000000, 0);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.22;
    renderer.domElement.className = mode === "investigation" ? "investigation-ambient-canvas" : mode === "method" ? "method-scene-canvas" : "capability-scene-canvas";
    renderer.domElement.setAttribute("aria-hidden", "true");
    host.appendChild(renderer.domElement);

    const root = new THREE.Group();
    scene.add(root);
    scene.add(new THREE.AmbientLight(0x9cc8ec, 1.7));
    const key = new THREE.PointLight(0x258dff, 52, 24);
    key.position.set(-3.5, 3, 5);
    scene.add(key);
    const fill = new THREE.PointLight(0x25d9e6, 36, 20);
    fill.position.set(3, -2.5, 4);
    scene.add(fill);

    if (mode === "network") this.buildNetwork(root);
    if (mode === "risk") this.buildRisk(root);
    if (mode === "evidence") this.buildEvidence(root);
    if (mode === "method") this.buildMethod(root);
    if (mode === "investigation") this.buildInvestigation(root);

    const record: SceneRecord = {
      host, renderer, scene, camera, root, mode, clock: new THREE.Clock(), frame: 0, pointerX: 0, pointerY: 0,
      observer: new ResizeObserver(() => this.resize(record))
    };
    record.observer.observe(host);
    if (mode === "investigation") {
      host.addEventListener("pointermove", (event) => {
        const rect = host.getBoundingClientRect();
        record.pointerX = ((event.clientX - rect.left) / Math.max(1, rect.width) - .5) * 2;
        record.pointerY = ((event.clientY - rect.top) / Math.max(1, rect.height) - .5) * 2;
      });
      host.addEventListener("pointerleave", () => {
        record.pointerX = 0;
        record.pointerY = 0;
      });
    }
    this.records.push(record);
    this.resize(record);
    this.animate(record);
  }

  private addSphere(root: THREE.Group, position: THREE.Vector3, color: number, radius = 0.045, glow = 3.2) {
    const node = new THREE.Mesh(new THREE.SphereGeometry(radius, 16, 12), new THREE.MeshStandardMaterial({
      color, emissive: color, emissiveIntensity: 1.8, metalness: .25, roughness: .24
    }));
    node.position.copy(position);
    root.add(node);
    const halo = new THREE.Mesh(new THREE.SphereGeometry(radius * glow, 16, 12), new THREE.MeshBasicMaterial({
      color, transparent: true, opacity: .12, blending: THREE.AdditiveBlending, depthWrite: false
    }));
    halo.position.copy(position);
    root.add(halo);
    return node;
  }

  private addTube(root: THREE.Group, points: THREE.Vector3[], color: number, radius = .012, opacity = .72) {
    const curve = new THREE.CatmullRomCurve3(points);
    const tube = new THREE.Mesh(new THREE.TubeGeometry(curve, 42, radius, 6, false), new THREE.MeshBasicMaterial({
      color, transparent: true, opacity, blending: THREE.AdditiveBlending, depthWrite: false
    }));
    root.add(tube);
    return curve;
  }

  private addFlow(root: THREE.Group, routes: THREE.CatmullRomCurve3[], count = 36, color = 0xa9f7ff) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(count * 3), 3));
    const points = new THREE.Points(geometry, new THREE.PointsMaterial({
      color, size: .075, transparent: true, opacity: .95, blending: THREE.AdditiveBlending,
      depthWrite: false, sizeAttenuation: true
    }));
    (points as any).userData.routes = routes;
    root.add(points);
    return points;
  }

  /** Spatial account communities with curved bridges and visible transfer traffic. */
  private buildNetwork(root: THREE.Group) {
    const centers = [
      new THREE.Vector3(-1.9, .65, -.35), new THREE.Vector3(-.15, -.45, .55),
      new THREE.Vector3(1.75, .65, -.35), new THREE.Vector3(1.15, -1.15, .45)
    ];
    const colors = [0x62def0, 0x4d9ff0, 0xe9b45f, 0x76d4e8];
    const routes: THREE.CatmullRomCurve3[] = [];
    centers.forEach((center, c) => {
      const members: THREE.Vector3[] = [];
      for (let i = 0; i < 11; i++) {
        const a = (i / 11) * Math.PI * 2 + c * .42;
        const r = .35 + (i % 4) * .12;
        const p = new THREE.Vector3(center.x + Math.cos(a) * r, center.y + Math.sin(a) * r * .7, center.z + Math.sin(i * 1.7) * .25);
        members.push(p);
        if (i % 2 === 0) this.addSphere(root, p, colors[c], i === 0 ? .075 : .043, 3.8);
      }
      for (let i = 0; i < members.length; i++) {
        const next = members[(i + 1) % members.length];
        const mid = members[i].clone().lerp(next, .5).add(new THREE.Vector3(0, 0, .22));
        this.addTube(root, [members[i], mid, next], colors[c], .008, .48);
      }
      const shell = new THREE.Mesh(new THREE.SphereGeometry(.92, 32, 24), new THREE.MeshBasicMaterial({
        color: colors[c], wireframe: true, transparent: true, opacity: .13, depthWrite: false
      }));
      shell.position.copy(center); shell.scale.set(1.25, .86, .7); root.add(shell);
    });
    [[0,1],[1,2],[2,3],[3,0],[0,2]].forEach(([a,b], i) => {
      const start = centers[a].clone(); const end = centers[b].clone();
      const mid = start.clone().lerp(end, .5); mid.z += i % 2 ? .85 : -.72;
      routes.push(this.addTube(root, [start, mid, end], i === 2 ? 0xe9b45f : 0x55d8f0, .022, .9));
    });
    this.addFlow(root, routes, 48);
    const dust = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ color: 0x6bbde9, size: .025, transparent: true, opacity: .4 }));
    const dustPositions = new Float32Array(260 * 3);
    for (let i = 0; i < 260; i++) {
      dustPositions[i*3] = Math.sin(i * 12.989) * 2.7;
      dustPositions[i*3+1] = Math.cos(i * 7.17) * 1.7;
      dustPositions[i*3+2] = Math.sin(i * 4.11) * 1.5;
    }
    dust.geometry.setAttribute("position", new THREE.BufferAttribute(dustPositions, 3)); root.add(dust);
  }

  /** Risk globe retained as the strongest of the three capability scenes. */
  private buildRisk(root: THREE.Group) {
    const orb = new THREE.Mesh(new THREE.IcosahedronGeometry(1.15, 4), new THREE.MeshStandardMaterial({
      color: 0x174b77, metalness: .48, roughness: .28, emissive: 0x0a6593, emissiveIntensity: .5,
      transparent: true, opacity: .48, wireframe: true
    })); root.add(orb);
    const core = new THREE.Mesh(new THREE.SphereGeometry(.23, 32, 24), new THREE.MeshStandardMaterial({
      color: 0x7eefff, emissive: 0x22bce7, emissiveIntensity: 2.4, metalness: .2, roughness: .18
    })); root.add(core);
    [1.55,2.05,2.55].forEach((r,i) => {
      const ring = new THREE.Mesh(new THREE.TorusGeometry(r,.008,8,120), new THREE.MeshBasicMaterial({
        color: i===2 ? 0x337bb2 : 0x4dc9e6, transparent: true, opacity: .48-i*.08
      })); ring.rotation.x = Math.PI/2+i*.22; ring.rotation.y=i*.48; root.add(ring);
    });
    for (let i=0;i<28;i++) {
      const a=i*2.399, r=.8+(i%6)*.29;
      this.addSphere(root,new THREE.Vector3(Math.cos(a)*r,Math.sin(a*1.7)*.9,Math.sin(a)*r*.42),i%7===0?0xf0b45d:0x62d9ed,i%7===0?.065:.035,3.5);
    }
    const scan = new THREE.Mesh(new THREE.SphereGeometry(2.7,48,32),new THREE.MeshBasicMaterial({
      color:0x1a9ed0,wireframe:true,transparent:true,opacity:.075
    })); root.add(scan);
    (root as any).userData.riskOrb=orb; (root as any).userData.riskScan=scan;
  }

  /** Evidence chain: separate physical evidence plates connected by a travelling trace. */
  private buildEvidence(root: THREE.Group) {
    const positions=[new THREE.Vector3(-2.05,.85,.1),new THREE.Vector3(-.68,.25,.5),new THREE.Vector3(.72,-.28,-.12),new THREE.Vector3(2.02,-.92,.25)];
    const colors=[0x65dce9,0xe8b45f,0x5e9ee7,0x80c8dc];
    positions.forEach((p,i)=>{
      const plate=new THREE.Mesh(new THREE.BoxGeometry(.88,.5,.13),new THREE.MeshPhysicalMaterial({
        color:0x102a40,metalness:.55,roughness:.26,emissive:colors[i],emissiveIntensity:.26,
        transparent:true,opacity:.92,clearcoat:.8
      })); plate.position.copy(p); root.add(plate);
      const inset=new THREE.Mesh(new THREE.BoxGeometry(.56,.035,.025),new THREE.MeshBasicMaterial({color:0x8bc8e6}));
      inset.position.set(p.x+.05,p.y-.02,p.z+.09); root.add(inset);
      this.addSphere(root,new THREE.Vector3(p.x-.31,p.y+.02,p.z+.13),colors[i],.075,4.2);
      const ring=new THREE.Mesh(new THREE.TorusGeometry(.25,.009,8,64),new THREE.MeshBasicMaterial({color:colors[i],transparent:true,opacity:.55}));
      ring.position.set(p.x-.31,p.y+.02,p.z+.14); root.add(ring);
    });
    const routes:THREE.CatmullRomCurve3[]=[];
    for(let i=0;i<positions.length-1;i++){
      const s=positions[i].clone().add(new THREE.Vector3(.42,-.12,.08));
      const e=positions[i+1].clone().add(new THREE.Vector3(-.42,.12,.08));
      routes.push(this.addTube(root,[s,s.clone().lerp(e,.5).add(new THREE.Vector3(0,.48,.48)),e],0x55d6ef,.018,.82));
    }
    this.addFlow(root,routes,30,0xe4fbff);
    const halo=new THREE.Mesh(new THREE.TorusGeometry(2.55,.008,8,120),new THREE.MeshBasicMaterial({color:0x398bc2,transparent:true,opacity:.24}));
    halo.rotation.set(.7,.15,.1); root.add(halo);
  }

  /** Final principle section becomes a 3D flow from transaction to review. */
  private buildMethod(root: THREE.Group) {
    const center=new THREE.Mesh(new THREE.IcosahedronGeometry(.58,3),new THREE.MeshStandardMaterial({
      color:0x1b6d9b,emissive:0x167fae,emissiveIntensity:1.25,metalness:.55,roughness:.22,wireframe:true
    })); root.add(center);
    const rings:THREE.Mesh[]=[];
    [1.15,1.72,2.35].forEach((r,i)=>{
      const ring=new THREE.Mesh(new THREE.TorusGeometry(r,.012,8,150),new THREE.MeshBasicMaterial({
        color:[0x5ed8ed,0x4d9de9,0xe5b45f][i],transparent:true,opacity:.58
      })); ring.rotation.set(.6+i*.45,.25+i*.55,.15); root.add(ring); rings.push(ring);
    });
    const positions=[new THREE.Vector3(-2.2,.9,.1),new THREE.Vector3(-.9,-.55,.55),new THREE.Vector3(1.05,.65,-.45),new THREE.Vector3(2.15,-.75,.15)];
    const routes:THREE.CatmullRomCurve3[]=[];
    positions.forEach((p,i)=>{
      this.addSphere(root,p,i===3?0xe9b45f:0x62d9ed,.07,4);
      const c=new THREE.CatmullRomCurve3([p,p.clone().lerp(new THREE.Vector3(0,0,0),.5).add(new THREE.Vector3(0,.28,.35)),new THREE.Vector3(0,0,0)]);
      routes.push(this.addTube(root,c.getPoints(12),i===3?0xe9b45f:0x55d8f0,.014,.7));
    });
    this.addFlow(root,routes,42,0xd8faff);
    (root as any).userData.methodRings=rings; (root as any).userData.methodCore=center;
  }

  /** A broad, multi-community transaction topology behind the live GraphView. */
  private buildInvestigation(root: THREE.Group) {
    const centers = [
      new THREE.Vector3(-3.05, 1.05, -.55),
      new THREE.Vector3(-1.05, -.72, .55),
      new THREE.Vector3(1.25, 1.0, -.35),
      new THREE.Vector3(3.05, -.82, .42)
    ];
    const palette = [0x55d9ef, 0x4e9ff0, 0xe8b15d, 0x67c9e8];
    const communities: THREE.Vector3[][] = [];
    const bridgeRoutes: THREE.CatmullRomCurve3[] = [];
    const localPositions: number[] = [];
    const dustPositions: number[] = [];

    centers.forEach((center, groupIndex) => {
      const members: THREE.Vector3[] = [];
      const count = 14;
      for (let i = 0; i < count; i++) {
        const angle = (i / count) * Math.PI * 2 + groupIndex * .31;
        const radius = .58 + (i % 4) * .105 + Math.sin(i * 1.7 + groupIndex) * .045;
        const p = new THREE.Vector3(
          center.x + Math.cos(angle) * radius * 1.08,
          center.y + Math.sin(angle) * radius * .72,
          center.z + Math.sin(i * 1.13 + groupIndex) * .62
        );
        members.push(p);
        const major = i === 0 || i === 5 || i === 9;
        this.addSphere(root, p, palette[groupIndex], major ? .064 : .036, major ? 5.2 : 3.7);
      }
      communities.push(members);

      // Fine transaction edges are batched into one geometry to keep the scene light.
      for (let i = 0; i < count; i++) {
        const a = members[i];
        const b = members[(i + 1) % count];
        const c = members[(i + 3) % count];
        localPositions.push(a.x,a.y,a.z,b.x,b.y,b.z, a.x,a.y,a.z,c.x,c.y,c.z);
      }

      const shell = new THREE.Mesh(
        new THREE.SphereGeometry(1, 32, 24),
        new THREE.MeshBasicMaterial({
          color: palette[groupIndex], wireframe: true, transparent: true,
          opacity: .095, depthWrite: false
        })
      );
      shell.position.copy(center);
      shell.scale.set(1.16, .78, .68);
      root.add(shell);

      const halo = new THREE.Mesh(
        new THREE.TorusGeometry(.95, .006, 6, 100),
        new THREE.MeshBasicMaterial({ color: palette[groupIndex], transparent: true, opacity: .34 })
      );
      halo.position.copy(center);
      halo.rotation.set(.72 + groupIndex * .17, .3 + groupIndex * .28, .15);
      root.add(halo);
    });

    const localEdges = new THREE.BufferGeometry();
    localEdges.setAttribute("position", new THREE.Float32BufferAttribute(localPositions, 3));
    root.add(new THREE.LineSegments(localEdges, new THREE.LineBasicMaterial({
      color: 0x4e9fc4, transparent: true, opacity: .38,
      blending: THREE.AdditiveBlending, depthWrite: false
    })));

    // Cross-community transfers are the visual spine of the investigation.
    const bridges: Array<[number, number, number, number]> = [
      [0, 0, 1, 5], [0, 5, 1, 10], [1, 2, 2, 8],
      [1, 8, 2, 12], [2, 4, 3, 9], [2, 10, 3, 2],
      [0, 9, 2, 1], [1, 12, 3, 6]
    ];
    bridges.forEach(([ga, na, gb, nb], index) => {
      const a = communities[ga][na];
      const b = communities[gb][nb];
      const mid = a.clone().lerp(b, .5);
      mid.z += index % 2 ? 1.0 : -1.05;
      mid.y += index % 3 === 0 ? .42 : -.28;
      const curve = this.addTube(root, [a, mid, b],
        index === 4 ? 0xe8b15d : 0x58dff2, index < 3 ? .018 : .012, .78);
      bridgeRoutes.push(curve);
    });

    // A few bright transfer lanes and their hubs establish hierarchy at a glance.
    centers.forEach((center, i) => {
      const hub = new THREE.Mesh(new THREE.IcosahedronGeometry(.14, 2), new THREE.MeshStandardMaterial({
        color: palette[i], emissive: palette[i], emissiveIntensity: 2.1,
        metalness: .35, roughness: .2
      }));
      hub.position.copy(center);
      root.add(hub);
      const hubRing = new THREE.Mesh(new THREE.TorusGeometry(.24, .009, 8, 72),
        new THREE.MeshBasicMaterial({ color: palette[i], transparent: true, opacity: .62 }));
      hubRing.position.copy(center);
      hubRing.rotation.set(.8 + i * .2, .35 + i * .4, 0);
      root.add(hubRing);
    });

    this.addFlow(root, bridgeRoutes, 92, 0xd5fbff);

    for (let i = 0; i < 420; i++) {
      dustPositions.push(
        Math.sin(i * 12.989) * 4.8,
        Math.cos(i * 7.17) * 2.35,
        Math.sin(i * 4.11) * 2.0
      );
    }
    const dustGeometry = new THREE.BufferGeometry();
    dustGeometry.setAttribute("position", new THREE.Float32BufferAttribute(dustPositions, 3));
    root.add(new THREE.Points(dustGeometry, new THREE.PointsMaterial({
      color: 0x6bbde9, size: .018, transparent: true, opacity: .32,
      depthWrite: false, sizeAttenuation: true
    })));
  }

  private resize(record:SceneRecord){
    const w=Math.max(1,record.host.clientWidth),h=Math.max(1,record.host.clientHeight);
    record.camera.aspect=w/h;record.camera.updateProjectionMatrix();record.renderer.setSize(w,h,false);
  }

  private animate(record:SceneRecord){
    const tick=()=>{
      record.frame=requestAnimationFrame(tick);
      const t=record.clock.getElapsedTime();
      if(!this.reducedMotion){
        const speed=record.mode==="investigation"?.16:.22;
        record.root.rotation.y=Math.sin(t*speed)* (record.mode==="network"?.3:record.mode==="investigation"?.13:.18) + record.pointerX*.055;
        record.root.rotation.x=Math.sin(t*.19)* (record.mode==="network"?.12:.075) - record.pointerY*.045;
        record.root.position.y=Math.sin(t*.48)* (record.mode==="investigation"?.075:.045);
        const flowObjects:THREE.Points[]=[];
        record.root.traverse(o=>{if(o instanceof THREE.Points && (o as any).userData.routes)flowObjects.push(o);});
        for(const points of flowObjects){
          const routes=(points as any).userData.routes as THREE.CatmullRomCurve3[];
          const attr=points.geometry.getAttribute("position") as THREE.BufferAttribute;
          for(let i=0;i<attr.count;i++){
            const route=routes[i%routes.length];const p=route.getPoint((t*.12+i/attr.count)%1);
            attr.setXYZ(i,p.x,p.y,p.z+Math.sin(t*2+i)*.035);
          }
          attr.needsUpdate=true;
        }
        if(record.mode==="risk"){
          const orb=(record.root as any).userData.riskOrb as THREE.Mesh;
          const scan=(record.root as any).userData.riskScan as THREE.Mesh;
          orb.rotation.y=t*.14;orb.rotation.x=t*.09;scan.rotation.y=-t*.08;scan.rotation.z=t*.045;
          orb.scale.setScalar(1+Math.sin(t*1.8)*.045);
        }
        if(record.mode==="method"){
          const rings=(record.root as any).userData.methodRings as THREE.Mesh[];
          rings.forEach((ring,i)=>{ring.rotation.z+=.002+(i*.0007);ring.rotation.x+=.001;});
          const core=(record.root as any).userData.methodCore as THREE.Mesh;
          core.rotation.set(t*.18,t*.27,t*.12);core.scale.setScalar(1+Math.sin(t*1.6)*.07);
        }
        if(record.mode==="network"||record.mode==="evidence"||record.mode==="investigation"){
          record.root.children.forEach((child,i)=>{
            if(child instanceof THREE.Mesh && child.geometry instanceof THREE.SphereGeometry){
              const pulse=1+Math.sin(t*1.35+i*.7)*.06;child.scale.setScalar(pulse);
            }
          });
        }
      }
      record.renderer.render(record.scene,record.camera);
    };
    tick();
  }

  destroy(){
    for(const record of this.records){
      cancelAnimationFrame(record.frame);record.observer.disconnect();
      record.scene.traverse(obj=>{
        if(obj instanceof THREE.Mesh||obj instanceof THREE.Points||obj instanceof THREE.LineSegments){
          obj.geometry.dispose();const m=obj.material;if(Array.isArray(m))m.forEach(x=>x.dispose());else m.dispose();
        }
      });
      record.renderer.dispose();record.renderer.domElement.remove();
    }
    this.records=[];
  }
}
