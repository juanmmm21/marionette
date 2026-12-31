import { describe, expect, it } from 'vitest';

import { describeFloor, describeGravity, snapGravity } from './words';

describe('gravedad', () => {
  it('se queda en los sitios conocidos', () => {
    expect(snapGravity(9.6)).toBe(9.81);
    expect(snapGravity(0.3)).toBe(0);
    expect(snapGravity(6)).toBe(6);
  });

  it('dice dónde se está', () => {
    expect(describeGravity(1.62)).toBe('Luna 1,62');
    expect(describeGravity(6)).toBe('6,00');
  });
});

describe('suelo', () => {
  it('tiene un nombre para cada rozamiento', () => {
    expect(describeFloor(0)).toBe('Hielo 0,00');
    expect(describeFloor(0.8)).toBe('Parqué 0,80');
    expect(describeFloor(1.5)).toBe('Goma 1,50');
  });
});
