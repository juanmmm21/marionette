import { describe, expect, it } from 'vitest';

import {
  describeFloor,
  describeGravity,
  describeOrder,
  describePractice,
  snapGravity,
} from './words';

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

describe('práctica', () => {
  it('se dice en la unidad en la que se entiende', () => {
    expect(describePractice(20)).toBe('1 min');
    expect(describePractice(600)).toBe('10 min');
    expect(describePractice(3600 * 27.4)).toBe('27 h');
    expect(describePractice(3600 * 24 * 9.1)).toBe('9 días');
  });
});

describe('orden', () => {
  it('dice hacia dónde', () => {
    expect(describeOrder(0.4, 'Adelante', 'Atrás', 'Quieto')).toBe('Adelante 0,40');
    expect(describeOrder(-0.3, 'Adelante', 'Atrás', 'Quieto')).toBe('Atrás 0,30');
    expect(describeOrder(0, 'Adelante', 'Atrás', 'Quieto')).toBe('Quieto');
  });
});
