import { Plane, Raycaster, Vector2, Vector3, type Camera, type Mesh } from 'three';

/** Lo que puede hacer una mano con el robot. Los puntos y direcciones van en el mundo. */
export interface Grip {
  grab(piece: number, point: Vector3): void;
  drag(point: Vector3): void;
  release(): void;
  shove(piece: number, point: Vector3, direction: Vector3): void;
}

/** Un toque es corto y no se mueve; lo demás es arrastrar. */
const TAP_PIXELS = 6;
const TAP_MILLISECONDS = 250;

interface Hold {
  pointer: number;
  piece: number;
  point: Vector3;
  /** Por donde se mueve la mano: de cara a la cámara y a la profundidad de lo agarrado. */
  plane: Plane;
  x: number;
  y: number;
  since: number;
  moved: boolean;
}

/**
 * Convierte el ratón o el dedo en agarrar y empujar. Hay que crearla antes que el control de la cámara: si
 * lo que se toca es el robot, `free(false)` le quita el gesto antes de que lo vea.
 */
export class Hand {
  private readonly ray = new Raycaster();
  private hold: Hold | undefined;
  private readonly canvas: HTMLCanvasElement;
  private readonly camera: Camera;
  private readonly pieces: () => Mesh[];
  private readonly grip: Grip;
  private readonly free: (free: boolean) => void;

  constructor(
    canvas: HTMLCanvasElement,
    camera: Camera,
    pieces: () => Mesh[],
    grip: Grip,
    free: (free: boolean) => void,
  ) {
    this.canvas = canvas;
    this.camera = camera;
    this.pieces = pieces;
    this.grip = grip;
    this.free = free;
    canvas.addEventListener('pointerdown', (event) => this.down(event));
    canvas.addEventListener('pointermove', (event) => this.move(event));
    canvas.addEventListener('pointerup', (event) => this.up(event));
    canvas.addEventListener('pointercancel', (event) => this.up(event));
    canvas.addEventListener('lostpointercapture', (event) => this.up(event));
  }

  /** Si tiene algo agarrado. */
  get busy(): boolean {
    return this.hold !== undefined;
  }

  /** Suelta sin empujar, porque el robot ya no es el mismo. */
  drop(): void {
    if (!this.hold) return;
    this.hold = undefined;
    this.canvas.dataset.hand = '';
    this.free(true);
  }

  private aim(event: PointerEvent): void {
    const box = this.canvas.getBoundingClientRect();
    const spot = new Vector2(
      ((event.clientX - box.left) / box.width) * 2 - 1,
      1 - ((event.clientY - box.top) / box.height) * 2,
    );
    this.ray.setFromCamera(spot, this.camera);
  }

  private touch(event: PointerEvent): { piece: number; point: Vector3 } | undefined {
    this.aim(event);
    const pieces = this.pieces();
    const hit = this.ray.intersectObjects(pieces, false)[0];
    if (!hit) return undefined;
    return { piece: pieces.indexOf(hit.object as Mesh), point: hit.point };
  }

  private down(event: PointerEvent): void {
    if (this.hold || event.button !== 0 || !event.isPrimary) return;
    const touched = this.touch(event);
    if (!touched) return;
    const facing = this.camera.getWorldDirection(new Vector3());
    this.hold = {
      ...touched,
      pointer: event.pointerId,
      plane: new Plane().setFromNormalAndCoplanarPoint(facing, touched.point),
      x: event.clientX,
      y: event.clientY,
      since: event.timeStamp,
      moved: false,
    };
    this.free(false);
    this.canvas.setPointerCapture(event.pointerId);
    this.canvas.dataset.hand = 'closed';
    this.grip.grab(touched.piece, touched.point);
  }

  private move(event: PointerEvent): void {
    const hold = this.hold;
    if (!hold) {
      if (event.pointerType === 'mouse' && event.buttons === 0) {
        this.canvas.dataset.hand = this.touch(event) ? 'open' : '';
      }
      return;
    }
    if (event.pointerId !== hold.pointer) return;
    hold.moved ||= Math.hypot(event.clientX - hold.x, event.clientY - hold.y) > TAP_PIXELS;
    if (!hold.moved) return;
    this.aim(event);
    const target = this.ray.ray.intersectPlane(hold.plane, new Vector3());
    if (!target) return;
    // Bajo el suelo no hay sitio adonde llevarlo.
    target.z = Math.max(target.z, 0);
    this.grip.drag(target);
  }

  private up(event: PointerEvent): void {
    const hold = this.hold;
    if (!hold || event.pointerId !== hold.pointer) return;
    this.drop();
    this.grip.release();
    const tapped =
      event.type === 'pointerup' && !hold.moved && event.timeStamp - hold.since < TAP_MILLISECONDS;
    if (!tapped) return;
    const away = this.camera.getWorldDirection(new Vector3()).setZ(0);
    this.grip.shove(hold.piece, hold.point, away);
  }
}
