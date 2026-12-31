import '@fontsource/open-runde/latin-400.css';
import '@fontsource/open-runde/latin-600.css';
import pauseIcon from 'lucide-static/icons/pause.svg?raw';
import playIcon from 'lucide-static/icons/play.svg?raw';
import resetIcon from 'lucide-static/icons/rotate-ccw.svg?raw';
import stepIcon from 'lucide-static/icons/step-forward.svg?raw';

import { Clock } from './clock';
import { RobotView } from './scene';
import './styles.css';
import load, { Simulation, robotNames } from './wasm/mn_wasm';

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
const time = find('time', HTMLOutputElement);
const canvas = find('view', HTMLCanvasElement);

function complain(text: string, error: unknown): void {
  console.error(error);
  notice.textContent = text;
  notice.hidden = false;
}

function start(view: RobotView): void {
  const names = robotNames();
  let simulation: Simulation | undefined;
  let clock = new Clock(0.001);
  // Quien ha pedido menos movimiento decide cuándo empieza.
  let running = !window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  let powered = true;
  let slowed = false;

  const showTime = (): void => {
    time.textContent = `${(simulation?.time ?? 0).toFixed(2).replace('.', ',')} s`;
  };
  const showButtons = (): void => {
    play.innerHTML = running ? pauseIcon : playIcon;
    play.ariaLabel = running ? 'Pausar' : 'Seguir';
    play.title = `${play.ariaLabel} (espacio)`;
    motors.ariaPressed = String(powered);
    slow.ariaPressed = String(slowed);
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
    view.move(simulation.poses());
    showTime();
  };
  const restart = (): void => {
    if (!simulation) return;
    simulation.reset();
    clock.clear();
    notice.hidden = true;
    view.move(simulation.poses());
    showTime();
  };
  const choose = (name: string): void => {
    const next = new Simulation(name);
    simulation?.free();
    simulation = next;
    simulation.setPowered(powered);
    clock = new Clock(simulation.timestep);
    clock.rate = slowed ? SLOW : 1;
    notice.hidden = true;
    view.show(simulation.shapes(), simulation.poses());
    canvas.ariaLabel = `${TITLES[name] ?? name} en 3D. Arrastra para girar la vista.`;
    showTime();
  };
  const nudge = (): void => {
    run(false);
    if (simulation) advance(Math.round(NUDGE / simulation.timestep));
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
    }
  });

  const first = names[0];
  if (first !== undefined) choose(first);
  showButtons();
  controls.hidden = false;

  let before = performance.now();
  const frame = (now: number): void => {
    if (running) advance(clock.advance((now - before) / 1000));
    before = now;
    view.render();
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

async function main(): Promise<void> {
  let view: RobotView;
  try {
    view = new RobotView(canvas);
  } catch (error) {
    complain('Este navegador no puede dibujar en 3D. Prueba con otro o activa WebGL.', error);
    return;
  }
  try {
    await load();
  } catch (error) {
    complain('No se ha podido cargar el simulador. Recarga la página.', error);
    return;
  }
  start(view);
}

void main();
