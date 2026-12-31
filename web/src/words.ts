/** Sitios con una gravedad conocida, en metros por segundo al cuadrado. */
const PLACES = [
  { name: 'sin gravedad', gravity: 0 },
  { name: 'Luna', gravity: 1.62 },
  { name: 'Marte', gravity: 3.71 },
  { name: 'Tierra', gravity: 9.81 },
  { name: 'Júpiter', gravity: 24.79 },
] as const;

/** Lo cerca que hay que estar de uno para que el ratón se quede en él. */
const PULL = 0.4;

const FLOORS = [
  { name: 'hielo', upTo: 0.1 },
  { name: 'mojado', upTo: 0.45 },
  { name: 'parqué', upTo: 1 },
  { name: 'goma', upTo: Infinity },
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
  return place ? `${number(gravity)} · ${place.name}` : number(gravity);
}

export function describeFloor(friction: number): string {
  const floor = FLOORS.find((each) => friction <= each.upTo);
  return `${number(friction)} · ${floor?.name ?? ''}`;
}
