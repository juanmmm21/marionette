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
import { Pad } from './pad';
import { RobotView } from './scene';
import './styles.css';
import load, { Simulation, defaultFriction, defaultGravity, taskNames } from './wasm/mn_wasm';
import {
  describeFloor,
  describeGravity,
  describeOrder,
  describePractice,
  number,
  snapGravity,
} from './words';

interface Task {
  title: string;
  /** Quién lo hace. */
  robot: string;
  hint: string;
  /** Con qué se dirige, si va a algún sitio. */
  orders?: 'pad' | 'pace';
}

/** Lo que saben hacer los robots del motor, dicho aquí. */
const TASKS: Record<string, Task> = {
  walk: {
    title: 'Andar',
    robot: 'Cuadrúpedo',
    hint: 'Dirígelo con el mando. Si lo tocas, lo empujas; si lo arrastras, tiras de él.',
    orders: 'pad',
  },
  hop: {
    title: 'Saltar',
    robot: 'Saltador de una pierna',
    hint: 'Elige a qué velocidad salta. Si lo tocas, lo empujas.',
    orders: 'pace',
  },
  reach: {
    title: 'Señalar',
    robot: 'Brazo',
    hint: 'Arrastra la bola rosa y el brazo irá detrás.',
  },
  pick: {
    title: 'Coger',
    robot: 'Brazo',
    hint: 'Lleva el cubo rosa al pedestal. Cámbialo de sitio o quítaselo de la mano.',
  },
};

/** Lo más que se le puede pedir al que anda: metros por segundo y radianes por segundo. */
const FORWARD = 0.6;
const BACKWARD = 0.3;
const TURN = 0.8;

/** Segundos que avanza el botón de paso: menos no se nota. */
const NUDGE = 0.01;
const SLOW = 0.1;
/** Milisegundos que se queda la pista a la vista. */
const READING = 9000;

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
const orders = find('orders', HTMLElement);
const pad = find('pad', HTMLDivElement);
const ahead = find('ahead', HTMLInputElement);
const side = find('side', HTMLInputElement);
const pace = find('pace', HTMLLabelElement);
const speed = find('speed', HTMLInputElement);
const speedValue = find('speed-value', HTMLOutputElement);
const school = find('school', HTMLElement);
const marks = find('marks', HTMLParagraphElement);
const levels = find('levels', HTMLFieldSetElement);
const hint = find('hint', HTMLParagraphElement);
const time = find('time', HTMLOutputElement);
const robots = find('robots', HTMLFieldSetElement);
const canvas = find('view', HTMLCanvasElement);

/** Añade una opción a un grupo de los que solo dejan elegir una. */
function addOption(
  group: HTMLFieldSetElement,
  name: string,
  title: string,
  chosen: () => void,
): HTMLInputElement {
  const label = document.createElement('label');
  const option = document.createElement('input');
  option.type = 'radio';
  option.name = name;
  option.value = title;
  option.addEventListener('change', chosen);
  const text = document.createElement('span');
  text.textContent = title;
  label.append(option, text);
  group.append(label);
  return option;
}

function complain(text: string, error: unknown): void {
  console.error(error);
  notice.textContent = text;
  notice.hidden = false;
}

/** Quien tiene el simulador se pone aquí cuando ha cargado; hasta entonces no hay nada que agarrar. */
interface Hands {
  grip?: Grip;
}

/** Lo aprendido en una tarea, que se descarga una vez. */
const lessons = new Map<string, Promise<Uint8Array>>();

function fetchLessons(name: string): Promise<Uint8Array> {
  const known = lessons.get(name);
  if (known) return known;
  const fetched = fetch(`./levels/${name}.bin`).then(async (response) => {
    if (!response.ok) throw new Error(`${response.status} al pedir ${response.url}`);
    return new Uint8Array(await response.arrayBuffer());
  });
  lessons.set(name, fetched);
  // Si ha fallado la red, la próxima vez se vuelve a intentar.
  fetched.catch(() => lessons.delete(name));
  return fetched;
}

function start(view: RobotView, hands: Hands): void {
  const names = taskNames().filter((name) => name in TASKS);
  let current: Task | undefined;
  let reading: ReturnType<typeof setTimeout> | undefined;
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
  const showOrders = (): void => {
    speedValue.textContent = `${number(speed.valueAsNumber)} m/s`;
    speed.ariaValueText = speedValue.textContent;
    const { min, max } = speed;
    const filled = (speed.valueAsNumber - Number(min)) / (Number(max) - Number(min));
    speed.style.setProperty('--filled', String(filled));
    const order = asked();
    ahead.ariaValueText = describeOrder(order.ahead, 'Adelante', 'Atrás', 'Quieto');
    side.ariaValueText = describeOrder(order.turn, 'Izquierda', 'Derecha', 'Recto');
  };
  /** Lo que se le pide, en metros y en radianes por segundo. */
  const asked = (): { ahead: number; turn: number } => {
    if (current?.orders === 'pace') return { ahead: speed.valueAsNumber, turn: 0 };
    const [forward, right] = [ahead.valueAsNumber, side.valueAsNumber];
    return { ahead: forward * (forward > 0 ? FORWARD : BACKWARD), turn: -right * TURN };
  };
  const steer = (): void => {
    const order = asked();
    simulation?.steer(order.ahead, order.turn);
    showOrders();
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
  /** Le dice a la cámara qué tapan los botones. En una esquina no estorban. */
  const clearView = (): void => {
    const highest = school.getBoundingClientRect().top;
    const mine = orders.getBoundingClientRect();
    const above = !orders.hidden && mine.bottom <= highest;
    const free = above ? mine.top : highest;
    view.setCovered(robots.getBoundingClientRect().bottom, window.innerHeight - free);
  };
  window.addEventListener('resize', () => {
    if (!school.hidden) clearView();
  });

  /** Enseña cuánto ha practicado, y deja elegirlo. */
  const showSchool = (robot: Simulation): void => {
    const numbers = robot.levels();
    levels.querySelectorAll('label').forEach((label) => label.remove());
    const known = [{ title: 'Nada', text: 'Sin practicar se mueve al azar.' }];
    for (let i = 0; i < numbers.length; i += 3) {
      const [practice = 0, solved = 0, exams = 0] = numbers.subarray(i, i + 3);
      known.push({
        title: describePractice(practice),
        text: `Con ${describePractice(practice)} de práctica aprueba el ${Math.round((100 * solved) / exams)} %.`,
      });
    }
    const pick = (level: number): void => {
      robot.setLevel(level);
      marks.textContent = known[level]?.text ?? '';
    };
    known.forEach(({ title }, level) => {
      const option = addOption(levels, 'level', title, () => pick(level));
      option.checked = level === known.length - 1;
    });
    pick(known.length - 1);
    levels.hidden = known.length === 1;
    school.hidden = false;
  };
  const choose = async (name: string): Promise<void> => {
    const task = TASKS[name];
    if (!task) throw new Error(`No se sabe qué es ${name}`);
    current = task;
    // Hasta que llegue lo aprendido sigue en pantalla el de antes: uno que no sabe nada parecería roto.
    const next = new Simulation(name);
    let learned = true;
    try {
      next.teach(await fetchLessons(name));
    } catch (error) {
      console.error(error);
      learned = false;
    }
    if (current !== task) {
      next.free();
      return;
    }
    simulation?.free();
    simulation = next;
    simulation.setPowered(powered);
    simulation.setGravity(gravity.valueAsNumber);
    simulation.setFriction(friction.valueAsNumber);
    clock = new Clock(simulation.timestep);
    clock.rate = slowed ? SLOW : 1;
    target = undefined;
    notice.hidden = true;
    orders.hidden = task.orders === undefined;
    pad.hidden = task.orders !== 'pad';
    pace.hidden = task.orders !== 'pace';
    steer();
    showSchool(simulation);
    if (!learned) marks.textContent = 'No ha llegado lo aprendido: va al azar.';
    hint.textContent = task.hint;
    hint.hidden = !panel.hidden;
    clearTimeout(reading);
    reading = setTimeout(() => (hint.hidden = true), READING);
    clearView();
    view.show(simulation.shapes(), simulation.poses());
    showRobot();
    canvas.ariaLabel = `${task.robot} en 3D. Arrastra o usa las flechas para girar la vista.`;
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

  const change = (name: string): void => {
    choose(name).catch((error: unknown) => {
      complain('Este robot no arranca. Elige otro o recarga la página.', error);
    });
  };
  for (const [index, name] of names.entries()) {
    const title = TASKS[name]?.title ?? name;
    const option = addOption(robots, 'task', title, () => change(name));
    option.checked = index === 0;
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

  // Empieza andando en círculos, para que haya algo que ver sin tocar nada.
  ahead.valueAsNumber = 0.65;
  side.valueAsNumber = -0.35;
  speed.valueAsNumber = 0.7;
  const stick = new Pad(pad, side, ahead, steer);
  speed.addEventListener('input', steer);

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
    } else if (!pad.hidden && !orders.hidden && stick.press(event.key)) {
      event.preventDefault();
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
  if (first !== undefined) change(first);
  showButtons();
  controls.hidden = false;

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
