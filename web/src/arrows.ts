import {
  ConeGeometry,
  CylinderGeometry,
  DynamicDrawUsage,
  Group,
  InstancedMesh,
  Matrix4,
  MeshBasicMaterial,
  Quaternion,
  Vector3,
} from 'three';

/** Metros que mide la flecha de una fuerza igual al peso del robot, y lo más que llega a medir. */
const METRES_PER_WEIGHT = 0.3;
const LONGEST = 0.45;
/** Por debajo de esto sería solo punta. */
const SHORTEST = 0.012;
const MOST = 64;
const HEAD = 0.024;
/** Cuántos números trae cada contacto: punto y fuerza. */
const CONTACT = 6;

const UP = new Vector3(0, 1, 0);

/** Una flecha por contacto, desde donde se toca y hacia donde empuja. */
export class Arrows extends Group {
  private readonly shafts: InstancedMesh;
  private readonly heads: InstancedMesh;

  constructor(color: string) {
    super();
    // Encima de todo: casi siempre salen de debajo de un pie.
    const material = new MeshBasicMaterial({ color, depthTest: false, transparent: true });
    const shaft = new CylinderGeometry(0.0035, 0.0035, 1, 10).translate(0, 0.5, 0);
    const head = new ConeGeometry(0.0105, HEAD, 16).translate(0, HEAD / 2, 0);
    this.shafts = new InstancedMesh(shaft, material, MOST);
    this.heads = new InstancedMesh(head, material, MOST);
    for (const mesh of [this.shafts, this.heads]) {
      mesh.instanceMatrix.setUsage(DynamicDrawUsage);
      mesh.frustumCulled = false;
      mesh.renderOrder = 1;
      mesh.count = 0;
      this.add(mesh);
    }
  }

  show(contacts: Float32Array): void {
    const matrix = new Matrix4();
    const turn = new Quaternion();
    const point = new Vector3();
    const force = new Vector3();
    let count = 0;
    for (let i = 0; i + CONTACT <= contacts.length && count < MOST; i += CONTACT) {
      point.fromArray(contacts, i);
      force.fromArray(contacts, i + 3);
      const length = Math.min(force.length() * METRES_PER_WEIGHT, LONGEST);
      if (length < SHORTEST) continue;
      force.normalize();
      turn.setFromUnitVectors(UP, force);
      this.shafts.setMatrixAt(count, matrix.compose(point, turn, new Vector3(1, length, 1)));
      point.addScaledVector(force, length);
      this.heads.setMatrixAt(count, matrix.compose(point, turn, new Vector3(1, 1, 1)));
      count++;
    }
    for (const mesh of [this.shafts, this.heads]) {
      mesh.count = count;
      mesh.instanceMatrix.needsUpdate = true;
    }
  }
}
