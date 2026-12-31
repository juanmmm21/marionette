/** Sitios con una gravedad conocida, en metros por segundo al cuadrado. */
const PLACES = [
  { name: 'Ninguna', gravity: 0 },
  { name: 'Luna', gravity: 1.62 },
  { name: 'Marte', gravity: 3.71 },
  { name: 'Tierra', gravity: 9.81 },
  { name: 'Júpiter', gravity: 24.79 },
] as const;

/** Lo cerca que hay que estar de uno para que el ratón se quede en él. */
const PULL = 0.4;

const FLOORS = [
  { name: 'Hielo', upTo: 0.1 },
  { name: 'Mojado', upTo: 0.45 },
  { name: 'Parqué', upTo: 1 },
  { name: 'Goma', upTo: Infinity },
] as const;

const twoPlaces = new Intl.NumberFormat('es', {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
  useGrouping: false,
});

export function number(value: number): string {
  return twoPlaces.format(value);
}

/** La gravedad del sitio conocido más cercano, si lo hay cerca. */
export function snapGravity(gravity: number): number {
  const place = PLACES.find((each) => Math.abs(each.gravity - gravity) <= PULL);
  return place?.gravity ?? gravity;
}

export function describeGravity(gravity: number): string {
  const place = PLACES.find((each) => Math.abs(each.gravity - gravity) < 0.005);
  return place ? `${place.name} ${number(gravity)}` : number(gravity);
}

const HOUR = 3600;
const DAY = 24 * HOUR;

/** Lo que ha practicado un robot, con la unidad en la que se entiende. */
export function describePractice(seconds: number): string {
  if (seconds < HOUR) return `${Math.max(1, Math.round(seconds / 60))} min`;
  if (seconds < 2 * DAY) return `${Math.round(seconds / HOUR)} h`;
  return `${Math.round(seconds / DAY)} días`;
}

/** Una orden con signo: hacia un lado, hacia el otro o ninguno. */
export function describeOrder(value: number, more: string, less: string, none: string): string {
  if (Math.abs(value) < 0.005) return none;
  return `${value > 0 ? more : less} ${number(Math.abs(value))}`;
}

export function describeFloor(friction: number): string {
  const floor = FLOORS.find((each) => friction <= each.upTo);
  return `${floor?.name ?? ''} ${number(friction)}`;
}
