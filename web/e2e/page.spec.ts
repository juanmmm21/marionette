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
  await expect(page.getByRole('region', { name: 'Simulación' })).toBeVisible();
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
  for (let y = height * 0.4; y < height * 0.6; y += 5) {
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
  for (const name of ['Brazo', 'Saltador']) {
    await page.keyboard.press('.');
    await page.getByRole('radio', { name }).check();
    expect(await clock(page)).toBe(0);
    const now = await picture(page);
    expect(seen.some((other) => other.equals(now))).toBe(false);
    seen.push(now);
  }
});

test('arrastrar el robot lo mueve, y arrastrar el fondo gira la vista', async ({ page }) => {
  await freeze(page);
  const view = page.locator('#view');
  await expect(page.getByText('Arrastra el robot')).toBeVisible();
  const { x, y } = await middle(page);
  const before = await picture(page);
  await page.mouse.down();
  await expect(view).toHaveAttribute('data-hand', 'closed');
  await page.mouse.move(x + 40, y - 150, { steps: 3 });
  for (let i = 0; i < 10; i++) await page.keyboard.press('.');
  await page.mouse.up();
  await expect(view).toHaveAttribute('data-hand', '');
  await expect(page.getByText('Arrastra el robot')).toBeHidden();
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
    await expect(page.getByText('Arrastra el robot')).toBeHidden();
    for (let i = 0; i < 10; i++) await page.keyboard.press('.');
    const shoved = await picture(page);
    await page.keyboard.press('r');
    for (let i = 0; i < 10; i++) await page.keyboard.press('.');
    expect(shoved.equals(await picture(page))).toBe(false);
    expect(await page.evaluate(() => window.scrollY)).toBe(0);
  });
});

for (const size of SIZES) {
  test(`a ${size.width}x${size.height} cabe todo y se acierta con el dedo`, async ({ page }) => {
    await page.setViewportSize(size);
    await freeze(page);
    await page.getByRole('button', { name: 'Ajustes' }).click();
    const targets = page.locator('button:visible, #robots label');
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
