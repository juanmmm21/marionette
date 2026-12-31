import { describe, expect, it } from 'vitest';

import { Clock } from './clock';

function total(clock: Clock, frame: number, frames: number): number {
  let steps = 0;
  for (let i = 0; i < frames; i++) steps += clock.advance(frame);
  return steps;
}

describe('Clock', () => {
  it('no pierde tiempo entre fotogramas, a cualquier frecuencia', () => {
    for (const hertz of [30, 60, 90, 144]) {
      const steps = total(new Clock(0.001), 1 / hertz, hertz * 10);
      expect(Math.abs(steps - 10_000)).toBeLessThanOrEqual(1);
    }
  });

  it('da un paso entero cuando toca justo', () => {
    expect(new Clock(0.001).advance(0.01)).toBe(10);
  });

  it('va más despacio si se le pide', () => {
    const clock = new Clock(0.001);
    clock.rate = 0.1;
    expect(total(clock, 0.01, 100)).toBe(100);
  });

  it('no intenta recuperar una pestaña dormida', () => {
    const clock = new Clock(0.001);
    expect(clock.advance(3600)).toBe(50);
    expect(clock.advance(-1)).toBe(0);
  });

  it('olvida lo que sobraba', () => {
    const clock = new Clock(0.001);
    clock.advance(0.0009);
    clock.clear();
    expect(clock.advance(0.0009)).toBe(0);
  });
});
