/** Lo cerca del centro, en partes de uno, que hay que soltar el mando para que se quede en él. */
const PULL = 0.14;
/** Lo que mueve el mando cada pulsación. */
const NUDGE = 0.25;

const KEYS: Record<string, [side: number, ahead: number]> = {
  w: [0, NUDGE],
  s: [0, -NUDGE],
  a: [-NUDGE, 0],
  d: [NUDGE, 0],
};

function snap(value: number): number {
  const inside = Math.min(1, Math.max(-1, value));
  return Math.abs(inside) < PULL ? 0 : inside;
}

/**
 * Un mando que se queda donde se deja. Lo que vale está en dos controles deslizantes, de −1 a 1, que son los que
 * usan el teclado y los lectores de pantalla; lo que se ve solo los sigue.
 */
export class Pad {
  private readonly area: HTMLElement;
  private readonly side: HTMLInputElement;
  private readonly ahead: HTMLInputElement;
  private readonly changed: () => void;

  constructor(
    area: HTMLElement,
    side: HTMLInputElement,
    ahead: HTMLInputElement,
    changed: () => void,
  ) {
    this.area = area;
    this.side = side;
    this.ahead = ahead;
    this.changed = changed;
    for (const input of [side, ahead]) input.addEventListener('input', () => this.show());
    area.addEventListener('pointerdown', (event) => {
      if (event.button !== 0) return;
      event.preventDefault();
      area.setPointerCapture(event.pointerId);
      this.follow(event);
    });
    area.addEventListener('pointermove', (event) => {
      if (area.hasPointerCapture(event.pointerId)) this.follow(event);
    });
    this.show();
  }

  /** Lo que se pide: hacia la derecha y hacia delante, de −1 a 1. */
  get value(): { side: number; ahead: number } {
    return { side: this.side.valueAsNumber, ahead: this.ahead.valueAsNumber };
  }

  /** Mueve el mando con las letras. Dice si la tecla era suya. */
  press(key: string): boolean {
    const move = KEYS[key.toLowerCase()];
    if (!move) return false;
    this.set(this.side.valueAsNumber + move[0], this.ahead.valueAsNumber + move[1]);
    return true;
  }

  private follow(event: PointerEvent): void {
    const box = this.area.getBoundingClientRect();
    this.set(
      snap(((event.clientX - box.left) / box.width) * 2.5 - 1.25),
      snap(1.25 - ((event.clientY - box.top) / box.height) * 2.5),
    );
  }

  private set(side: number, ahead: number): void {
    this.side.valueAsNumber = side;
    this.ahead.valueAsNumber = ahead;
    this.show();
  }

  private show(): void {
    this.area.style.setProperty('--side', this.side.value);
    this.area.style.setProperty('--ahead', this.ahead.value);
    this.changed();
  }
}
