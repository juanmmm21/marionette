import { describe, expect, it } from 'vitest';

import { pickLanguage } from './language';
import { TEXTS } from './texts';
import { Words, snapGravity } from './words';

const spanish = new Words('es');
const english = new Words('en');

describe('gravedad', () => {
  it('se queda en los sitios conocidos', () => {
    expect(snapGravity(9.6)).toBe(9.81);
    expect(snapGravity(0.3)).toBe(0);
    expect(snapGravity(6)).toBe(6);
  });

  it('dice dónde se está', () => {
    expect(spanish.gravity(1.62)).toBe('Luna 1,62');
    expect(spanish.gravity(6)).toBe('6,00');
  });
});

describe('suelo', () => {
  it('tiene un nombre para cada rozamiento', () => {
    expect(spanish.floor(0)).toBe('Hielo 0,00');
    expect(spanish.floor(0.8)).toBe('Parqué 0,80');
    expect(spanish.floor(1.5)).toBe('Goma 1,50');
  });
});

describe('práctica', () => {
  it('se dice en la unidad en la que se entiende', () => {
    expect(spanish.practice(20)).toBe('1 min');
    expect(spanish.practice(600)).toBe('10 min');
    expect(spanish.practice(3600 * 27.4)).toBe('27 h');
    expect(spanish.practice(3600 * 24 * 9.1)).toBe('9 días');
  });
});

describe('orden', () => {
  it('dice hacia dónde', () => {
    expect(spanish.order(0.4, 'forward', 'backward', 'still')).toBe('Adelante 0,40');
    expect(spanish.order(-0.3, 'forward', 'backward', 'still')).toBe('Atrás 0,30');
    expect(spanish.order(0, 'forward', 'backward', 'still')).toBe('Quieto');
  });
});

describe('idioma', () => {
  it('dice lo mismo en inglés, con sus números', () => {
    expect(english.gravity(1.62)).toBe('Moon 1.62');
    expect(english.floor(0.8)).toBe('Wood 0.80');
    expect(english.practice(3600 * 24 * 9.1)).toBe('9 days');
    expect(english.order(-0.3, 'forward', 'backward', 'still')).toBe('Backward 0.30');
  });

  it('rellena los huecos', () => {
    expect(english.say('passes', { practice: '27 h', share: 90 })).toBe(
      'With 27 h of practice it passes 90% of its tests.',
    );
  });

  it('tiene los mismos huecos en los dos', () => {
    const blanks = (text: string): string[] => (text.match(/\{\w+\}/g) ?? []).sort();
    for (const [key, text] of Object.entries(TEXTS.en)) {
      expect(blanks(TEXTS.es[key as keyof typeof TEXTS.es]), key).toEqual(blanks(text));
    }
  });

  it('manda lo elegido, luego el navegador y, si no, el inglés', () => {
    expect(pickLanguage('es', ['en-US'])).toBe('es');
    expect(pickLanguage('en', ['es-ES'])).toBe('en');
    expect(pickLanguage(null, ['fr-FR', 'es-MX', 'en'])).toBe('es');
    expect(pickLanguage('toString', ['de'])).toBe('en');
    expect(pickLanguage(null, [])).toBe('en');
  });
});
