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
  Float32BufferAttribute,
  Mesh,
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

/** Los colores que dependen del tema. Los demás son iguales en los dos. */
interface Palette {
  paper: string;
  body: string;
  line: string;
  shadow: number;
}

const LIGHT: Palette = { paper: '#f1f0ea', body: '#1d1d1f', line: '#cfcec6', shadow: 0.2 };
const DARK: Palette = { paper: '#121212', body: '#e9e8e1', line: '#4a4a47', shadow: 0.55 };
const LIME = '#c5f135';

/** Cuántos números trae cada forma y cada pose desde el motor. */
const SHAPE = 4;
const POSE = 12;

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
  private readonly shade = new ShadowMaterial();
  private readonly lines = new LineBasicMaterial({ transparent: true, vertexColors: true });
  private readonly theme = window.matchMedia('(prefers-color-scheme: dark)');
  private readonly canvas: HTMLCanvasElement;
  private stale = true;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.renderer = new WebGLRenderer({ canvas, antialias: true });
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = PCFShadowMap;

    // El motor tiene la Z hacia arriba.
    this.camera.up.set(0, 0, 1);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.minDistance = 0.25;
    this.controls.maxDistance = 6;
    // Justo por encima del suelo: por debajo no hay nada que ver.
    this.controls.maxPolarAngle = Math.PI / 2 - 0.03;
    this.controls.listenToKeyEvents(canvas);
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
    this.scene.add(floor, this.grid(), this.robot, this.sun, this.sun.target);
    this.scene.add(new HemisphereLight('#ffffff', '#b9b7ad', 1.9));

    this.theme.addEventListener('change', () => this.paint());
    this.paint();
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.resize();
  }

  /** Cambia de robot y lo encuadra. */
  show(shapes: Float32Array, poses: Float32Array): void {
    for (const child of this.robot.children) {
      if (child instanceof Mesh) (child.geometry as BufferGeometry).dispose();
    }
    this.robot.clear();
    for (let i = 0; i < shapes.length; i += SHAPE) {
      const [kind = 0, a = 0, b = 0, c = 0] = shapes.subarray(i, i + SHAPE);
      const mesh = new Mesh(geometry(kind, a, b, c), kind === 3 ? this.joint : this.body);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.matrixAutoUpdate = false;
      this.robot.add(mesh);
    }
    this.move(poses);
    this.frame();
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
    this.invalidate();
  }

  /** Pinta si algo ha cambiado desde la última vez. */
  render(): void {
    this.controls.update();
    if (!this.stale) return;
    this.stale = false;
    this.renderer.render(this.scene, this.camera);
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
    // En un móvil de pie, lo que aprieta es el ancho.
    const half = Math.atan(
      Math.tan((this.camera.fov * Math.PI) / 360) * Math.min(this.camera.aspect, 1),
    );
    const distance = (1.3 * radius) / Math.sin(half);
    this.controls.target.copy(center);
    this.camera.position
      .copy(center)
      .addScaledVector(new Vector3(0.72, -1, 0.42).normalize(), distance);
    this.sun.target.position.set(center.x, center.y, 0);
    this.sun.position.set(center.x - 0.9, center.y - 0.7, 2.4);
    this.controls.update();
    this.invalidate();
  }

  private resize(): void {
    const { clientWidth: width, clientHeight: height } = this.canvas;
    if (width === 0 || height === 0) return;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.invalidate();
  }

  private paint(): void {
    const palette = this.theme.matches ? DARK : LIGHT;
    this.scene.background = new Color(palette.paper);
    this.body.color.set(palette.body);
    this.lines.color.set(palette.line);
    this.shade.opacity = palette.shadow;
    this.invalidate();
  }

  /** Cuadros de diez centímetros que se pierden a lo lejos, para tener idea del tamaño. */
  private grid(): LineSegments {
    const reach = 2.4;
    const cell = 0.1;
    const points: number[] = [];
    const colors: number[] = [];
    const add = (x: number, y: number): void => {
      points.push(x, y, 0);
      const fade = Math.max(0, 1 - Math.hypot(x, y) / reach) ** 1.5;
      colors.push(1, 1, 1, fade);
    };
    const count = Math.round(reach / cell);
    for (let i = -count; i <= count; i++) {
      for (let j = -count; j < count; j++) {
        add(i * cell, j * cell);
        add(i * cell, (j + 1) * cell);
        add(j * cell, i * cell);
        add((j + 1) * cell, i * cell);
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
