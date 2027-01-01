import AxeBuilder from '@axe-core/playwright';
import { expect, test, type Page } from '@playwright/test';

const SIZES = [
  { width: 1280, height: 800 },
  { width: 390, height: 844 },
  { width: 320, height: 568 },
  { width: 740, height: 360 },
];

// Dibuja la CPU: con menos píxeles se prueba lo mismo.
test.use({ viewport: { width: 960, height: 600 } });

async function open(page: Page): Promise<void> {
  await page.goto('./');
  await expect(page.locator('#school')).toBeVisible();
}

/** Los segundos que marca el reloj de la simulación. */
async function clock(page: Page): Promise<number> {
  const text = await page.locator('#time').textContent();
  return Number((text ?? '').replace(' s', '').replace(',', '.'));
}

/** Lo que se ve del robot, sin los botones. */
async function picture(page: Page): Promise<Buffer> {
  // Dos fotogramas, para que se haya pintado lo último.
  await page.evaluate(
    () => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))),
  );
  return page.locator('#view').screenshot({ style: 'header, main > :not(canvas) { opacity: 0 }' });
}

/** La página en pausa y con el robot en su sitio: dos fotos seguidas salen iguales. */
async function freeze(page: Page): Promise<void> {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await open(page);
  expect(await clock(page)).toBe(0);
}

/** El tronco del cuadrúpedo, que está en medio de la pantalla. */
async function middle(page: Page): Promise<{ x: number; y: number }> {
  const { width, height } = page.viewportSize() ?? { width: 0, height: 0 };
  for (let y = height * 0.25; y < height * 0.6; y += 5) {
    await page.mouse.move(width / 2, y);
    if ((await page.locator('#view').getAttribute('data-hand')) === 'open') {
      return { x: width / 2, y: y + 5 };
    }
  }
  throw new Error('No hay robot en medio de la pantalla');
}

test('el tiempo corre, se para, avanza a pasos y vuelve a empezar', async ({ page }) => {
  await open(page);
  await expect.poll(() => clock(page)).toBeGreaterThan(0.2);
  await page.getByRole('button', { name: 'Pausar' }).click();
  const stopped = await clock(page);
  await page.waitForTimeout(200);
  expect(await clock(page)).toBe(stopped);
  await page.getByRole('button', { name: 'Avanzar 10 milésimas' }).click();
  expect(await clock(page)).toBeCloseTo(stopped + 0.01, 6);
  await page.getByRole('button', { name: 'Empezar de nuevo' }).click();
  expect(await clock(page)).toBe(0);
  await expect(page.getByRole('button', { name: 'Seguir' })).toBeVisible();
});

test('el teclado hace lo mismo que los botones', async ({ page }) => {
  await freeze(page);
  await page.keyboard.press('.');
  expect(await clock(page)).toBeCloseTo(0.01, 6);
  await page.keyboard.press('Space');
  await expect(page.getByRole('button', { name: 'Pausar' })).toBeVisible();
  await page.keyboard.press('Space');
  await page.keyboard.press('r');
  expect(await clock(page)).toBe(0);

  // Con un botón enfocado, el espacio es suyo y no pausa dos veces.
  await page.getByRole('button', { name: 'Motores' }).focus();
  await page.keyboard.press('Space');
  await expect(page.getByRole('button', { name: 'Motores' })).toHaveAttribute(
    'aria-pressed',
    'false',
  );
  await expect(page.getByRole('button', { name: 'Seguir' })).toBeVisible();

  await page.locator('#view').focus();
  const before = await picture(page);
  await page.keyboard.press('ArrowLeft');
  expect(before.equals(await picture(page))).toBe(false);
});

test('cada robot se ve distinto y empieza de cero', async ({ page }) => {
  await freeze(page);
  const seen = [await picture(page)];
  for (const name of ['Saltar', 'Señalar', 'Coger']) {
    await page.keyboard.press('.');
    await page.getByRole('radio', { name }).check();
    await expect.poll(() => clock(page)).toBe(0);
    const now = await picture(page);
    expect(seen.some((other) => other.equals(now))).toBe(false);
    seen.push(now);
  }
});

test('arrastrar el robot lo mueve, y arrastrar el fondo gira la vista', async ({ page }) => {
  await freeze(page);
  const view = page.locator('#view');
  await expect(page.locator('#hint')).toBeVisible();
  const { x, y } = await middle(page);
  const before = await picture(page);
  await page.mouse.down();
  await expect(view).toHaveAttribute('data-hand', 'closed');
  await page.mouse.move(x + 40, y - 150, { steps: 3 });
  for (let i = 0; i < 10; i++) await page.keyboard.press('.');
  await page.mouse.up();
  await expect(view).toHaveAttribute('data-hand', '');
  await expect(page.locator('#hint')).toBeHidden();
  const lifted = await picture(page);
  expect(before.equals(lifted)).toBe(false);

  await page.mouse.move(60, 400);
  await page.mouse.down();
  await expect(view).not.toHaveAttribute('data-hand', 'closed');
  await page.mouse.move(200, 420, { steps: 3 });
  await page.mouse.up();
  expect(lifted.equals(await picture(page))).toBe(false);
});

test('los ajustes cambian la simulación y se cierran con Escape', async ({ page }) => {
  await freeze(page);
  const settings = page.getByRole('button', { name: 'Ajustes' });
  await settings.click();
  await expect(settings).toHaveAttribute('aria-expanded', 'true');

  const gravity = page.getByRole('slider', { name: 'Gravedad' });
  await expect(gravity).toHaveAttribute('aria-valuetext', 'Tierra 9,81');
  await gravity.press('Home');
  await expect(gravity).toHaveAttribute('aria-valuetext', 'Ninguna 0,00');
  // Con las flechas se sale de un sitio conocido.
  await gravity.press('ArrowRight');
  await expect(gravity).toHaveAttribute('aria-valuetext', '0,25');
  const floor = page.getByRole('slider', { name: 'Rozamiento del suelo' });
  await floor.press('Home');
  await expect(floor).toHaveAttribute('aria-valuetext', 'Hielo 0,00');

  // Con las fuerzas a la vista, un robot apoyado enseña flechas.
  await gravity.press('End');
  for (let i = 0; i < 12; i++) await page.keyboard.press('.');
  const without = await picture(page);
  await page.getByRole('button', { name: 'Ver fuerzas' }).click();
  expect(without.equals(await picture(page))).toBe(false);

  await page.keyboard.press('Escape');
  await expect(page.getByRole('region', { name: 'Ajustes' })).toBeHidden();
  await expect(settings).toBeFocused();
});

test('un empujón mueve al robot', async ({ page }) => {
  const after = async (shoved: boolean): Promise<Buffer> => {
    await freeze(page);
    await page.getByRole('button', { name: 'Ajustes' }).click();
    if (shoved) await page.getByRole('button', { name: 'Dar un empujón' }).click();
    for (let i = 0; i < 10; i++) await page.keyboard.press('.');
    return picture(page);
  };
  const still = await after(false);
  expect(still.equals(await after(false))).toBe(true);
  expect(still.equals(await after(true))).toBe(false);
});

test.describe('con el dedo', () => {
  test.use({ hasTouch: true, isMobile: true, viewport: { width: 390, height: 844 } });

  test('un toque empuja al robot y no mueve la página', async ({ page }) => {
    await freeze(page);
    const { x, y } = await middle(page);
    await page.touchscreen.tap(x, y);
    await expect(page.locator('#hint')).toBeHidden();
    for (let i = 0; i < 10; i++) await page.keyboard.press('.');
    const shoved = await picture(page);
    await page.keyboard.press('r');
    for (let i = 0; i < 10; i++) await page.keyboard.press('.');
    expect(shoved.equals(await picture(page))).toBe(false);
    expect(await page.evaluate(() => window.scrollY)).toBe(0);
  });
});

for (const size of SIZES) {
  for (const locale of ['es-ES', 'en-US']) {
    test.describe(locale, () => {
      test.use({ locale });
      test(`a ${size.width}x${size.height} cabe todo y se acierta con el dedo`, async ({
        page,
      }) => {
        await page.setViewportSize(size);
        await freeze(page);
        await page.locator('#more').click();
        const targets = page.locator('button:visible, #robots label, #levels label');
        for (const target of await targets.all()) {
          await target.scrollIntoViewIfNeeded();
          const box = await target.boundingBox();
          if (!box) throw new Error('Un botón visible no tiene sitio');
          expect(box.height).toBeGreaterThanOrEqual(44);
          expect(box.width).toBeGreaterThanOrEqual(44);
          expect(box.x).toBeGreaterThanOrEqual(0);
          expect(box.x + box.width).toBeLessThanOrEqual(size.width);
          expect(box.y + box.height).toBeLessThanOrEqual(size.height);
        }
        // La barra no se sale de su propio marco.
        const spill = await page
          .locator('#controls')
          .evaluate((bar) => bar.scrollWidth - bar.clientWidth);
        expect(spill).toBeLessThanOrEqual(0);
      });
    });
  }
}

for (const colorScheme of ['light', 'dark'] as const) {
  test(`accesible en ${colorScheme}`, async ({ page }) => {
    await page.emulateMedia({ colorScheme, reducedMotion: 'reduce' });
    await open(page);
    expect((await new AxeBuilder({ page }).analyze()).violations).toEqual([]);
    await page.getByRole('button', { name: 'Ajustes' }).click();
    expect((await new AxeBuilder({ page }).analyze()).violations).toEqual([]);
  });
}

test('el mando dirige al que anda, con el ratón, con letras y con flechas', async ({ page }) => {
  await freeze(page);
  const ahead = page.getByRole('slider', { name: 'Avance' });
  const turn = page.getByRole('slider', { name: 'Giro' });
  await expect(ahead).toHaveAttribute('aria-valuetext', 'Adelante 0,39');
  await expect(turn).toHaveAttribute('aria-valuetext', 'Izquierda 0,28');

  const walked = async (): Promise<Buffer> => {
    await page.keyboard.press('r');
    for (let i = 0; i < 25; i++) await page.keyboard.press('.');
    return picture(page);
  };
  const box = await page.locator('#pad').boundingBox();
  if (!box) throw new Error('No hay mando');
  await page.mouse.move(box.x + box.width / 2, box.y + 3);
  await page.mouse.down();
  await expect(ahead).toHaveAttribute('aria-valuetext', 'Adelante 0,60');
  const forward = await walked();
  await page.mouse.move(box.x + box.width - 3, box.y + box.height + 80);
  await page.mouse.up();
  await expect(ahead).toHaveAttribute('aria-valuetext', 'Atrás 0,30');
  await expect(turn).toHaveAttribute('aria-valuetext', 'Derecha 0,80');
  expect(forward.equals(await walked())).toBe(false);

  // Casi en el centro se queda en él.
  await page.mouse.click(box.x + box.width / 2 + 4, box.y + box.height / 2 - 4);
  await expect(ahead).toHaveAttribute('aria-valuetext', 'Quieto');
  await expect(turn).toHaveAttribute('aria-valuetext', 'Recto');
  await page.keyboard.press('w');
  await expect(ahead).toHaveAttribute('aria-valuetext', 'Adelante 0,15');
  await turn.press('ArrowRight');
  await expect(turn).toHaveAttribute('aria-valuetext', 'Derecha 0,01');

  // El que salta solo tiene velocidad, y el brazo, nada que dirigir.
  await page.getByRole('radio', { name: 'Saltar' }).check();
  await expect(page.getByRole('slider', { name: 'Velocidad' })).toHaveAttribute(
    'aria-valuetext',
    '0,70 m/s',
  );
  await expect(ahead).toBeHidden();
  await page.getByRole('radio', { name: 'Señalar' }).check();
  await expect(page.getByRole('region', { name: 'Mando' })).toBeHidden();
});

test('se puede ver lo que sabía antes de practicar', async ({ page }) => {
  await freeze(page);
  const levels = page.locator('#levels').getByRole('radio');
  expect(await levels.count()).toBeGreaterThan(2);
  await expect(levels.last()).toBeChecked();
  await expect(page.locator('#marks')).toHaveText(/^Con .+ de práctica aprueba el \d+ %\.$/);
  const after = async (): Promise<Buffer> => {
    await page.keyboard.press('r');
    for (let i = 0; i < 25; i++) await page.keyboard.press('.');
    return picture(page);
  };
  const taught = await after();
  await levels.first().check();
  await expect(page.locator('#marks')).toHaveText('Sin practicar se mueve al azar.');
  expect(taught.equals(await after())).toBe(false);
});

test('la bola se arrastra y el brazo la sigue', async ({ page }) => {
  await freeze(page);
  await page.getByRole('radio', { name: 'Señalar' }).check();
  await expect(page.locator('#hint')).toHaveText(/Arrastra la bola/);
  const { width, height } = page.viewportSize() ?? { width: 0, height: 0 };
  /** Dónde está el rosa de la bola en la pantalla. */
  const ball = async (): Promise<{ x: number; y: number }> => {
    const shot = (await picture(page)).toString('base64');
    return page.evaluate(async (data) => {
      const image = await createImageBitmap(
        await (await fetch(`data:image/png;base64,${data}`)).blob(),
      );
      const canvas = new OffscreenCanvas(image.width, image.height);
      const pen = canvas.getContext('2d');
      if (!pen) throw new Error('Sin lienzo');
      pen.drawImage(image, 0, 0);
      const { data: pixels } = pen.getImageData(0, 0, image.width, image.height);
      let [count, x, y] = [0, 0, 0];
      for (let i = 0; i < pixels.length; i += 4) {
        const [r = 0, g = 0, b = 0] = pixels.subarray(i, i + 3);
        if (r < 230 || g > 110 || b < 120) continue;
        count++;
        x += (i / 4) % image.width;
        y += Math.floor(i / 4 / image.width);
      }
      if (count === 0) throw new Error('No se ve la bola');
      return { x: x / count, y: y / count };
    }, shot);
  };
  const start = await ball();
  await page.mouse.move(start.x, start.y);
  await page.mouse.down();
  const goal = { x: width * 0.45, y: height * 0.35 };
  await page.mouse.move(goal.x, goal.y, { steps: 4 });
  await page.mouse.up();
  const moved = await ball();
  expect(Math.hypot(moved.x - goal.x, moved.y - goal.y)).toBeLessThan(12);
});

test('sin lo aprendido, el robot sigue ahí', async ({ page }) => {
  await page.route('**/walk.bin', (route) => route.abort());
  await open(page);
  await expect(page.locator('#marks')).toHaveText(/No ha llegado lo aprendido/);
  await expect(page.locator('#levels')).toBeHidden();
  await expect.poll(() => clock(page)).toBeGreaterThan(0.1);
  await page.getByRole('radio', { name: 'Saltar' }).check();
  await expect(page.locator('#marks')).toHaveText(/de práctica aprueba/);
});

test('si falta algo, lo dice', async ({ page, context }) => {
  await page.route('**/*.wasm', (route) => route.abort());
  await page.goto('./');
  await expect(page.getByRole('alert')).toHaveText(/No se ha podido cargar el simulador/);
  await expect(page.getByRole('region', { name: 'Simulación' })).toBeHidden();

  const old = await context.newPage();
  await old.addInitScript(() => {
    HTMLCanvasElement.prototype.getContext = () => null;
  });
  await old.goto('./');
  await expect(old.getByRole('alert')).toHaveText(/no puede dibujar en 3D/);
});

test.describe('en inglés', () => {
  test.use({ locale: 'en-GB' });

  test('habla el idioma del navegador y se puede cambiar sin perder nada', async ({ page }) => {
    await freeze(page);
    const html = page.locator('html');
    const marks = page.locator('#marks');
    await expect(html).toHaveAttribute('lang', 'en');
    await page.getByRole('radio', { name: 'Hop' }).check();
    await expect(page.locator('#hint')).toHaveText(/Choose how fast/);
    await expect(page.locator('#speed-value')).toHaveText('0.70 m/s');
    await page.locator('#levels').getByRole('radio').first().check();
    await expect(marks).toHaveText('With no practice it moves at random.');
    await page.keyboard.press('.');
    expect((await new AxeBuilder({ page }).analyze()).violations).toEqual([]);
    // Nada se queda sin traducir.
    await page.locator('#more').click();
    expect(await page.locator('body').innerHTML()).not.toMatch(/[áéíóú¿¡]/);

    await page.getByRole('button', { name: 'Español' }).click();
    await expect(html).toHaveAttribute('lang', 'es');
    await expect(marks).toHaveText('Sin practicar se mueve al azar.');
    await expect(page.getByRole('radio', { name: 'Saltar' })).toBeChecked();
    await expect(page.getByRole('slider', { name: 'Gravedad' })).toHaveAttribute(
      'aria-valuetext',
      'Tierra 9,81',
    );
    expect(await clock(page)).toBeCloseTo(0.01, 6);

    // Lo elegido manda sobre el navegador la próxima vez.
    await page.reload();
    await expect(page.getByRole('button', { name: 'English' })).toBeVisible();
    await expect(page.getByRole('radio', { name: 'Andar' })).toBeChecked();
  });

  test('avisa en inglés si falta algo, y en español si se cambia', async ({ page }) => {
    await page.route('**/*.wasm', (route) => route.abort());
    await page.goto('./');
    await expect(page.getByRole('alert')).toHaveText(/could not be loaded/);
    await page.getByRole('button', { name: 'Español' }).click();
    await expect(page.getByRole('alert')).toHaveText(/No se ha podido cargar/);
  });
});
