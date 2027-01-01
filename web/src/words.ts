import { TEXTS, type Key, type Language } from './texts';

/** Sitios con una gravedad conocida, en metros por segundo al cuadrado. */
const PLACES = [
  { name: 'none', gravity: 0 },
  { name: 'moon', gravity: 1.62 },
  { name: 'mars', gravity: 3.71 },
  { name: 'earth', gravity: 9.81 },
  { name: 'jupiter', gravity: 24.79 },
] as const;

/** Lo cerca que hay que estar de uno para que el ratón se quede en él. */
const PULL = 0.4;

const FLOORS = [
  { name: 'ice', upTo: 0.1 },
  { name: 'wet', upTo: 0.45 },
  { name: 'wood', upTo: 1 },
  { name: 'rubber', upTo: Infinity },
] as const;

/** La gravedad del sitio conocido más cercano, si lo hay cerca. */
export function snapGravity(gravity: number): number {
  const place = PLACES.find((each) => Math.abs(each.gravity - gravity) <= PULL);
  return place?.gravity ?? gravity;
}

const HOUR = 3600;
const DAY = 24 * HOUR;

/** Cómo se dice cada cosa en un idioma. */
export class Words {
  readonly language: Language;
  private readonly twoPlaces: Intl.NumberFormat;

  constructor(language: Language) {
    this.language = language;
    this.twoPlaces = new Intl.NumberFormat(language, {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
      useGrouping: false,
    });
  }

  say(key: Key, blanks: Record<string, string | number> = {}): string {
    return TEXTS[this.language][key].replace(/\{(\w+)\}/g, (blank, name: string) =>
      String(blanks[name] ?? blank),
    );
  }

  number(value: number): string {
    return this.twoPlaces.format(value);
  }

  gravity(value: number): string {
    const place = PLACES.find((each) => Math.abs(each.gravity - value) < 0.005);
    return place ? `${this.say(place.name)} ${this.number(value)}` : this.number(value);
  }

  floor(friction: number): string {
    const floor = FLOORS.find((each) => friction <= each.upTo);
    return floor ? `${this.say(floor.name)} ${this.number(friction)}` : this.number(friction);
  }

  /** Lo que ha practicado un robot, con la unidad en la que se entiende. */
  practice(seconds: number): string {
    if (seconds < HOUR) {
      return this.say('minutes', { count: Math.max(1, Math.round(seconds / 60)) });
    }
    if (seconds < 2 * DAY) return this.say('hours', { count: Math.round(seconds / HOUR) });
    return this.say('days', { count: Math.round(seconds / DAY) });
  }

  /** Una orden con signo: hacia un lado, hacia el otro o ninguno. */
  order(value: number, more: Key, less: Key, none: Key): string {
    if (Math.abs(value) < 0.005) return this.say(none);
    return `${this.say(value > 0 ? more : less)} ${this.number(Math.abs(value))}`;
  }
}
