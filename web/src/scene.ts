import {
  BoxGeometry,
  BufferGeometry,
  CapsuleGeometry,
  Color,
  CylinderGeometry,
  DirectionalLight,
  Group,
  HemisphereLight,
  LineBasicMaterial,
  LineSegments,
  type Material,
  Float32BufferAttribute,
  MathUtils,
  Mesh,
  MeshBasicMaterial,
  MeshStandardMaterial,
  PCFShadowMap,
  PerspectiveCamera,
  PlaneGeometry,
  Scene,
  ShadowMaterial,
  SphereGeometry,
  Vector3,
  WebGLRenderer,
  Box3,
  Sphere,
} from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';

import { Arrows } from './arrows';
import { Hand, type Grip } from './hand';

/** Los colores que dependen del tema. Los demás son iguales en los dos. */
interface Palette {
  paper: string;
  body: string;
  line: string;
  shadow: number;
  scenery: string;
}

const LIGHT: Palette = {
  paper: '#f1f0ea',
  body: '#1d1d1f',
  line: '#cfcec6',
  shadow: 0.2,
  scenery: '#d3d1c6',
};
const DARK: Palette = {
  paper: '#121212',
  body: '#e9e8e1',
  line: '#4a4a47',
  shadow: 0.55,
  scenery: '#3d3d3a',
};
const LIME = '#c5f135';
const PINK = '#ff4f9a';

/** Cuántos números trae cada forma y cada pose desde el motor. */
const SHAPE = 5;
const POSE = 12;
/** De qué hace cada forma, como lo dice el motor. El cuerpo es el cero. */
const JOINT = 1;
const THING = 2;
const SCENERY = 3;
const TARGET = 4;
/** Cuántas veces su tamaño mide la bola para el dedo: la de verdad es demasiado pequeña. */
const EASY = 2.2;

/** Lo que tarda la cámara en acercarse a donde se ha ido el robot, en segundos. */
const FOLLOW = 0.18;
/** Metros que se dejan pasar: seguir cada temblor marea. */
const SLACK = 0.002;
const CELL = 0.1;

/** Dibuja lo que dice el motor. No sabe nada de física: recibe formas y poses. */
export class RobotView {
  private readonly renderer: WebGLRenderer;
  private readonly scene = new Scene();
  private readonly camera = new PerspectiveCamera(32, 1, 0.01, 60);
  private readonly controls: OrbitControls;
  private readonly robot = new Group();
  private readonly sun = new DirectionalLight('#ffffff', 2.6);
  private readonly body = new MeshStandardMaterial({ roughness: 0.62 });
  private readonly joint = new MeshStandardMaterial({ color: LIME, roughness: 0.55 });
  private readonly thing = new MeshStandardMaterial({ color: PINK, roughness: 0.6 });
  private readonly scenery = new MeshStandardMaterial({ roughness: 0.8 });
  private readonly target = new MeshBasicMaterial({ color: PINK });
  private readonly shade = new ShadowMaterial();
  private readonly lines = new LineBasicMaterial({ transparent: true, vertexColors: true });
  private readonly theme = window.matchMedia('(prefers-color-scheme: dark)');
  private readonly calm = window.matchMedia('(prefers-reduced-motion: reduce)');
  private readonly canvas: HTMLCanvasElement;
  private readonly arrows = new Arrows(PINK);
  private readonly hand: Hand;
  /** Del punto agarrado a la mano. */
  private readonly string = new Mesh(
    new CylinderGeometry(0.0025, 0.0025, 1, 10).translate(0, 0.5, 0),
    new MeshBasicMaterial({ depthTest: false, transparent: true }),
  );
  /** Lo que va con el robot: el suelo que se ve, la luz y su sombra. */
  private readonly ground = new Group();
  /** Dónde está el robot y hasta dónde lo ha seguido la cámara, sobre el suelo. */
  private readonly place = new Vector3();
  private readonly followed = new Vector3();
  /** Lo que se puede tocar, con el número de su forma en `userData`. */
  private touchable: Mesh[] = [];
  /** Píxeles que tapan los botones por arriba y por abajo. */
  private covered = { top: 0, bottom: 0 };
  private stale = true;

  constructor(canvas: HTMLCanvasElement, grip: Grip) {
    this.canvas = canvas;
    this.renderer = new WebGLRenderer({ canvas, antialias: true });
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = PCFShadowMap;

    // El motor tiene la Z hacia arriba.
    this.camera.up.set(0, 0, 1);
    this.hand = new Hand(
      canvas,
      this.camera,
      () => this.touchable,
      grip,
      (free) => (this.controls.enabled = free),
    );
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.minDistance = 0.25;
    this.controls.maxDistance = 6;
    // Justo por encima del suelo: por debajo no hay nada que ver.
    this.controls.maxPolarAngle = Math.PI / 2 - 0.03;
    canvas.addEventListener('keydown', (event) => this.steer(event));
    this.controls.addEventListener('change', () => this.invalidate());

    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    this.sun.shadow.radius = 5;
    // Sin separarla de la superficie, lo curvo se da sombra a rayas.
    this.sun.shadow.normalBias = 0.004;
    const reach = this.sun.shadow.camera;
    reach.left = reach.bottom = -0.9;
    reach.right = reach.top = 0.9;
    reach.near = 0.1;
    reach.far = 6;

    const floor = new Mesh(new PlaneGeometry(40, 40), this.shade);
    floor.receiveShadow = true;
    this.ground.add(floor, this.grid(), this.sun, this.sun.target);
    this.scene.add(this.ground, this.robot);
    this.string.visible = false;
    this.string.renderOrder = 1;
    this.scene.add(this.arrows, this.string);
    this.scene.add(new HemisphereLight('#ffffff', '#b9b7ad', 1.9));

    this.theme.addEventListener('change', () => this.paint());
    this.paint();
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
  }

  /** Deja al robot en medio de lo que no tapan los botones. */
  setCovered(top: number, bottom: number): void {
    this.covered = { top, bottom };
    this.resize();
  }

  /** Cambia de robot y lo encuadra. */
  show(shapes: Float32Array, poses: Float32Array): void {
    for (const child of this.robot.children) {
      if (child instanceof Mesh) (child.geometry as BufferGeometry).dispose();
    }
    this.robot.clear();
    this.touchable = [];
    this.hand.drop();
    for (let i = 0; i < shapes.length; i += SHAPE) {
      const [kind = 0, a = 0, b = 0, c = 0, role = 0] = shapes.subarray(i, i + SHAPE);
      const mesh = new Mesh(geometry(kind, a, b, c), this.materialOf(role));
      mesh.castShadow = role !== TARGET;
      mesh.receiveShadow = role !== TARGET;
      mesh.matrixAutoUpdate = false;
      this.robot.add(mesh);
      if (role === SCENERY) continue;
      const touched = role === TARGET ? new Mesh(new SphereGeometry(EASY * a, 12, 8)) : mesh;
      touched.userData.piece = i / SHAPE;
      // La de tocar no se pinta: solo comparte el sitio con la que se ve.
      touched.matrixWorld = mesh.matrixWorld;
      this.touchable.push(touched);
    }
    this.move(poses);
    this.followed.copy(this.place);
    this.frame();
  }

  private materialOf(role: number): Material {
    switch (role) {
      case JOINT:
        return this.joint;
      case THING:
        return this.thing;
      case SCENERY:
        return this.scenery;
      case TARGET:
        return this.target;
      default:
        return this.body;
    }
  }

  /** Coloca cada forma donde está ahora. */
  move(poses: Float32Array): void {
    this.robot.children.forEach((mesh, index) => {
      const p = poses.subarray(index * POSE, (index + 1) * POSE);
      const at = (i: number): number => p[i] ?? 0;
      // prettier-ignore
      mesh.matrix.set(
        at(0), at(3), at(6), at(9),
        at(1), at(4), at(7), at(10),
        at(2), at(5), at(8), at(11),
        0, 0, 0, 1,
      );
      mesh.matrixWorldNeedsUpdate = true;
    });
    // La primera forma es la base, o lo que lleva encima.
    this.place.set(poses[9] ?? 0, poses[10] ?? 0, 0);
    this.invalidate();
  }

  /** Las fuerzas de los contactos: seis números por cada una, o ninguno para no enseñarlas. */
  showForces(contacts: Float32Array): void {
    this.arrows.show(contacts);
    this.invalidate();
  }

  /** Une el punto agarrado con la mano. Sin punto, no enseña nada. */
  showString(point: Float32Array, target: Vector3 | undefined): void {
    this.string.visible = point.length === 3 && target !== undefined;
    if (!this.string.visible || !target) return;
    this.string.position.fromArray(point);
    const span = target.clone().sub(this.string.position);
    const length = Math.max(span.length(), 1e-4);
    this.string.quaternion.setFromUnitVectors(new Vector3(0, 1, 0), span.divideScalar(length));
    this.string.scale.set(1, length, 1);
    this.invalidate();
  }

  /** Hacia dónde mira la cámara, sin contar si sube o baja. */
  ahead(): Vector3 {
    return this.camera.getWorldDirection(new Vector3()).setZ(0).normalize();
  }

  /** Pinta si algo ha cambiado desde la última vez. */
  render(elapsed: number): void {
    this.follow(elapsed);
    this.controls.update();
    if (!this.stale) return;
    this.stale = false;
    this.renderer.render(this.scene, this.camera);
  }

  /** Gira y acerca la vista con el teclado, dentro de lo que deja el ratón. */
  private steer(event: KeyboardEvent): void {
    const turn = 0.12;
    const zoom = 1.12;
    const moves: Record<string, [around: number, down: number, distance: number]> = {
      ArrowLeft: [-turn, 0, 1],
      ArrowRight: [turn, 0, 1],
      ArrowUp: [0, -turn, 1],
      ArrowDown: [0, turn, 1],
      '+': [0, 0, 1 / zoom],
      '-': [0, 0, zoom],
    };
    const move = moves[event.key];
    if (!move || event.ctrlKey || event.metaKey || event.altKey) return;
    event.preventDefault();
    const [around, down, distance] = move;
    const { target, minDistance, maxDistance, maxPolarAngle } = this.controls;
    const offset = this.camera.position.clone().sub(target);
    const length = MathUtils.clamp(offset.length() * distance, minDistance, maxDistance);
    // Justo encima del robot no se sabría hacia dónde queda arriba.
    const polar = MathUtils.clamp(
      Math.acos(offset.z / offset.length()) + down,
      0.05,
      maxPolarAngle,
    );
    const azimuth = Math.atan2(offset.y, offset.x) + around;
    this.camera.position
      .set(
        Math.sin(polar) * Math.cos(azimuth),
        Math.sin(polar) * Math.sin(azimuth),
        Math.cos(polar),
      )
      .multiplyScalar(length)
      .add(target);
    this.invalidate();
  }

  private follow(elapsed: number): void {
    const away = this.place.clone().sub(this.followed);
    // Con el robot en la mano, mover la cámara movería también la mano.
    if (this.hand.busy || away.length() <= (this.calm.matches ? 0 : SLACK)) return;
    // Quien ha pedido menos movimiento no quiere una cámara que llega tarde.
    if (!this.calm.matches) away.multiplyScalar(1 - Math.exp(-elapsed / FOLLOW));
    this.followed.add(away);
    this.controls.target.add(away);
    this.camera.position.add(away);
    this.settle();
    this.invalidate();
  }

  /** Pone el suelo bajo el robot, a saltos de un cuadro para que no parezca que se mueve. */
  private settle(): void {
    const { x, y } = this.followed;
    this.ground.position.set(Math.round(x / CELL) * CELL, Math.round(y / CELL) * CELL, 0);
  }

  private invalidate(): void {
    this.stale = true;
  }

  /** Pone la cámara y la luz a la distancia que pide el tamaño del robot. */
  private frame(): void {
    this.robot.updateMatrixWorld(true);
    // Hasta el suelo, que es donde acaba.
    const box = new Box3().setFromObject(this.robot);
    box.min.z = 0;
    const { center, radius } = box.getBoundingSphere(new Sphere());
    // En un móvil de pie aprieta el ancho; en uno tumbado, lo que dejan libre los botones.
    const half = Math.atan(
      Math.tan((this.camera.fov * Math.PI) / 360) * Math.min(this.camera.aspect, this.clear()),
    );
    const distance = (1.3 * radius) / Math.sin(half);
    this.controls.target.copy(center);
    this.camera.position
      .copy(center)
      .addScaledVector(new Vector3(0.72, -1, 0.42).normalize(), distance);
    this.sun.position.set(-0.9, -0.7, 2.4);
    this.settle();
    this.controls.update();
    this.invalidate();
  }

  /** Qué parte del alto queda libre. */
  private clear(): number {
    const { top, bottom } = this.covered;
    return Math.max(0.2, 1 - (top + bottom) / Math.max(1, this.canvas.clientHeight));
  }

  private resize(): void {
    const { clientWidth: width, clientHeight: height } = this.canvas;
    if (width === 0 || height === 0) return;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    const { top, bottom } = this.covered;
    this.camera.setViewOffset(width, height, 0, (bottom - top) / 2, width, height);
    this.invalidate();
  }

  private paint(): void {
    const palette = this.theme.matches ? DARK : LIGHT;
    this.scene.background = new Color(palette.paper);
    this.body.color.set(palette.body);
    this.lines.color.set(palette.line);
    this.scenery.color.set(palette.scenery);
    this.string.material.color.set(palette.body);
    this.shade.opacity = palette.shadow;
    this.invalidate();
  }

  /** Cuadros de diez centímetros que se pierden a lo lejos, para tener idea del tamaño. */
  private grid(): LineSegments {
    const reach = 2.4;
    const points: number[] = [];
    const colors: number[] = [];
    const add = (x: number, y: number): void => {
      points.push(x, y, 0);
      const fade = Math.max(0, 1 - Math.hypot(x, y) / reach) ** 1.5;
      colors.push(1, 1, 1, fade);
    };
    const count = Math.round(reach / CELL);
    for (let i = -count; i <= count; i++) {
      for (let j = -count; j < count; j++) {
        add(i * CELL, j * CELL);
        add(i * CELL, (j + 1) * CELL);
        add(j * CELL, i * CELL);
        add((j + 1) * CELL, i * CELL);
      }
    }
    const lines = new BufferGeometry();
    lines.setAttribute('position', new Float32BufferAttribute(points, 3));
    lines.setAttribute('color', new Float32BufferAttribute(colors, 4));
    return new LineSegments(lines, this.lines);
  }
}

/** La forma que dice el motor. Las de Three.js crecen a lo largo de Y, y las del motor, de Z. */
function geometry(kind: number, a: number, b: number, c: number): BufferGeometry {
  switch (kind) {
    case 0:
      return new SphereGeometry(a, 40, 24);
    case 1:
      return new CapsuleGeometry(a, 2 * b, 14, 36).rotateX(Math.PI / 2);
    case 2: {
      // Solo se quita el filo: una esquina redonda parecería flotar donde el motor sí choca.
      const edge = 0.12 * Math.min(a, b, c);
      return new RoundedBoxGeometry(2 * a, 2 * b, 2 * c, 3, edge);
    }
    case 3:
      return new CylinderGeometry(a, a, 2 * b, 40).rotateX(Math.PI / 2);
    default:
      return new BoxGeometry(0, 0, 0);
  }
}
