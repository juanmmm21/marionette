/** Lo más que se simula de una vez. Tras una pestaña dormida o un tirón, el tiempo que sobra se pierde. */
const LONGEST_FRAME = 0.05;

/** Reparte el tiempo que pasa en pasos enteros, y guarda lo que sobra para la vez siguiente. */
export class Clock {
  /** Segundos simulados por segundo de verdad. */
  rate = 1;
  private pending = 0;
  private readonly timestep: number;

  constructor(timestep: number) {
    this.timestep = timestep;
  }

  /** Los pasos que tocan tras `elapsed` segundos. */
  advance(elapsed: number): number {
    this.pending += Math.min(Math.max(elapsed, 0), LONGEST_FRAME) * this.rate;
    // La millonésima evita que un paso justo se quede sin dar por el redondeo.
    const steps = Math.floor(this.pending / this.timestep + 1e-6);
    this.pending = Math.max(this.pending - steps * this.timestep, 0);
    return steps;
  }

  /** Olvida lo que sobraba. */
  clear(): void {
    this.pending = 0;
  }
}
