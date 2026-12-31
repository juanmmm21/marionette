import '@fontsource/open-runde/latin-400.css';
import '@fontsource/open-runde/latin-600.css';
import pauseIcon from 'lucide-static/icons/pause.svg?raw';
import playIcon from 'lucide-static/icons/play.svg?raw';
import moreIcon from 'lucide-static/icons/sliders-horizontal.svg?raw';
import resetIcon from 'lucide-static/icons/rotate-ccw.svg?raw';
import stepIcon from 'lucide-static/icons/step-forward.svg?raw';

import type { Vector3 } from 'three';

import { Clock } from './clock';
import type { Grip } from './hand';
import { RobotView } from './scene';
import './styles.css';
import load, { Simulation, defaultFriction, defaultGravity, robotNames } from './wasm/mn_wasm';
import { describeFloor, describeGravity, number, snapGravity } from './words';

/** Cómo se llaman aquí los robots del motor. */
const TITLES: Record<string, string> = {
  quadruped: 'Cuadrúpedo',
  arm: 'Brazo',
  hopper: 'Saltador',
};

/** Segundos que avanza el botón de paso: menos no se nota. */
const NUDGE = 0.01;
const SLOW = 0.1;

function find<T extends HTMLElement>(id: string, kind: new () => T): T {
  const element = document.getElementById(id);
  if (!(element instanceof kind)) throw new Error(`La página no tiene #${id}`);
  return element;
}

const notice = find('notice', HTMLParagraphElement);
const controls = find('controls', HTMLElement);
const play = find('play', HTMLButtonElement);
const step = find('step', HTMLButtonElement);
const reset = find('reset', HTMLButtonElement);
const slow = find('slow', HTMLButtonElement);
const motors = find('motors', HTMLButtonElement);
const more = find('more', HTMLButtonElement);
const panel = find('panel', HTMLElement);
const forces = find('forces', HTMLButtonElement);
const shove = find('shove', HTMLButtonElement);
const gravity = find('gravity', HTMLInputElement);
const gravityValue = find('gravity-value', HTMLOutputElement);
const friction = find('friction', HTMLInputElement);
const frictionValue = find('friction-value', HTMLOutputElement);
const hint = find('hint', HTMLParagraphElement);
const time = find('time', HTMLOutputElement);
const canvas = find('view', HTMLCanvasElement);

function complain(text: string, error: unknown): void {
  console.error(error);
  notice.textContent = text;
  notice.hidden = false;
}

/** Quien tiene el simulador se pone aquí cuando ha cargado; hasta entonces no hay nada que agarrar. */
interface Hands {
  grip?: Grip;
}

function start(view: RobotView, hands: Hands): void {
  const names = robotNames();
  let simulation: Simulation | undefined;
  let clock = new Clock(0.001);
  // Quien ha pedido menos movimiento decide cuándo empieza.
  let running = !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let powered = true;
  let slowed = false;
  let forced = false;
  let target: Vector3 | undefined;

  const showTime = (): void => {
    time.textContent = `${number(simulation?.time ?? 0)} s`;
  };
  const showButtons = (): void => {
    play.innerHTML = running ? pauseIcon : playIcon;
    play.ariaLabel = running ? 'Pausar' : 'Seguir';
    play.title = `${play.ariaLabel} (espacio)`;
    motors.ariaPressed = String(powered);
    slow.ariaPressed = String(slowed);
    forces.ariaPressed = String(forced);
  };
  const showRobot = (): void => {
    if (!simulation) return;
    view.move(simulation.poses());
    view.showForces(forced ? simulation.contacts() : new Float32Array());
    view.showString(simulation.grabbed(), target);
    showTime();
  };
  const showDials = (): void => {
    gravityValue.textContent = describeGravity(gravity.valueAsNumber);
    gravity.ariaValueText = gravityValue.textContent;
    frictionValue.textContent = describeFloor(friction.valueAsNumber);
    friction.ariaValueText = frictionValue.textContent;
    for (const dial of [gravity, friction]) {
      dial.style.setProperty('--filled', String(dial.valueAsNumber / Number(dial.max)));
    }
  };
  const run = (value: boolean): void => {
    running = value;
    clock.clear();
    showButtons();
  };
  const advance = (steps: number): void => {
    if (!simulation || steps === 0) return;
    try {
      simulation.step(steps);
    } catch (error) {
      run(false);
      complain('La simulación se ha parado. Empieza de nuevo para seguir.', error);
    }
    showRobot();
  };
  const restart = (): void => {
    if (!simulation) return;
    simulation.reset();
    clock.clear();
    target = undefined;
    notice.hidden = true;
    showRobot();
  };
  const choose = (name: string): void => {
    const next = new Simulation(name);
    simulation?.free();
    simulation = next;
    simulation.setPowered(powered);
    simulation.setGravity(gravity.valueAsNumber);
    simulation.setFriction(friction.valueAsNumber);
    clock = new Clock(simulation.timestep);
    clock.rate = slowed ? SLOW : 1;
    target = undefined;
    notice.hidden = true;
    view.show(simulation.shapes(), simulation.poses());
    showRobot();
    canvas.ariaLabel = `${TITLES[name] ?? name} en 3D. Arrastra o usa las flechas para girar la vista.`;
  };
  const nudge = (): void => {
    run(false);
    if (simulation) advance(Math.round(NUDGE / simulation.timestep));
  };

  hands.grip = {
    grab: (piece, { x, y, z }) => {
      simulation?.grab(piece, x, y, z);
      hint.hidden = true;
    },
    drag: (point) => {
      target = point;
      simulation?.drag(point.x, point.y, point.z);
      showRobot();
    },
    release: () => {
      target = undefined;
      simulation?.release();
      showRobot();
    },
    shove: (piece, point, direction) => {
      simulation?.shove(piece, Float64Array.from(point), Float64Array.from(direction));
    },
  };

  for (const [index, name] of names.entries()) {
    const label = document.createElement('label');
    const option = document.createElement('input');
    option.type = 'radio';
    option.name = 'robot';
    option.value = name;
    option.checked = index === 0;
    option.addEventListener('change', () => choose(name));
    const title = document.createElement('span');
    title.textContent = TITLES[name] ?? name;
    label.append(option, title);
    find('robots', HTMLFieldSetElement).append(label);
  }

  reset.innerHTML = resetIcon;
  step.innerHTML = stepIcon;
  play.addEventListener('click', () => run(!running));
  step.addEventListener('click', nudge);
  reset.addEventListener('click', restart);
  motors.addEventListener('click', () => {
    powered = !powered;
    simulation?.setPowered(powered);
    showButtons();
  });
  slow.addEventListener('click', () => {
    slowed = !slowed;
    clock.rate = slowed ? SLOW : 1;
    showButtons();
  });
  forces.addEventListener('click', () => {
    forced = !forced;
    showButtons();
    showRobot();
  });
  // Para quien no usa ratón: la primera pieza es la base o lo que lleva encima.
  shove.addEventListener('click', () => {
    if (!simulation) return;
    const poses = simulation.poses();
    const place = Float64Array.from(poses.subarray(9, 12));
    simulation.shove(0, place, Float64Array.from(view.ahead()));
  });

  const toggle = (open: boolean): void => {
    panel.hidden = !open;
    if (open) hint.hidden = true;
    more.ariaExpanded = String(open);
  };
  more.innerHTML = moreIcon;
  more.addEventListener('click', () => toggle(more.ariaExpanded !== 'true'));

  // Solo el ratón y el dedo se quedan en los sitios conocidos: con las flechas no se podría salir de ellos.
  let sliding = false;
  gravity.addEventListener('pointerdown', () => (sliding = true));
  gravity.addEventListener('keydown', () => (sliding = false));
  gravity.addEventListener('input', () => {
    if (sliding) gravity.valueAsNumber = snapGravity(gravity.valueAsNumber);
    simulation?.setGravity(gravity.valueAsNumber);
    showDials();
  });
  friction.addEventListener('input', () => {
    simulation?.setFriction(friction.valueAsNumber);
    showDials();
  });
  gravity.valueAsNumber = defaultGravity();
  friction.valueAsNumber = defaultFriction();
  showDials();

  window.addEventListener('keydown', (event) => {
    if (event.ctrlKey || event.metaKey || event.altKey) return;
    const onButton = event.target instanceof HTMLButtonElement;
    if (event.key === ' ' && !onButton) {
      event.preventDefault();
      if (!event.repeat) run(!running);
    } else if (event.key === '.') {
      nudge();
    } else if (event.key.toLowerCase() === 'r') {
      restart();
    } else if (event.key === 'Escape' && !panel.hidden) {
      if (panel.contains(document.activeElement)) more.focus();
      toggle(false);
    }
  });

  const first = names[0];
  if (first !== undefined) choose(first);
  showButtons();
  controls.hidden = false;
  hint.hidden = false;

  let before = performance.now();
  const frame = (now: number): void => {
    const elapsed = (now - before) / 1000;
    before = now;
    if (running) advance(clock.advance(elapsed));
    view.render(elapsed);
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

async function main(): Promise<void> {
  const hands: Hands = {};
  let view: RobotView;
  try {
    view = new RobotView(canvas, {
      grab: (piece, point) => hands.grip?.grab(piece, point),
      drag: (point) => hands.grip?.drag(point),
      release: () => hands.grip?.release(),
      shove: (piece, point, direction) => hands.grip?.shove(piece, point, direction),
    });
  } catch (error) {
    complain('Este navegador no puede dibujar en 3D. Prueba con otro o activa WebGL.', error);
    return;
  }
  try {
    // Con la letra ya puesta, los botones no se mueven bajo el dedo. Si no llega, se sigue con la del sistema.
    const letters = ['400', '600'].map((weight) =>
      document.fonts.load(`${weight} 1rem 'Open Runde'`),
    );
    await Promise.all([load(), Promise.allSettled(letters)]);
  } catch (error) {
    complain('No se ha podido cargar el simulador. Recarga la página.', error);
    return;
  }
  start(view, hands);
}

void main();
