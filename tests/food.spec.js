const { test, expect } = require('@playwright/test');
const axe = require('axe-core');
const fs = require('node:fs');

async function audit(page) {
  if (!(await page.evaluate(() => !!window.axe))) await page.evaluate(axe.source);
  const problems = await page.evaluate(async () => {
    const { violations } = await window.axe.run({
      runOnly: {
        type: 'tag',
        values: ['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa'],
      },
    });
    return violations.map((issue) => [issue.id, issue.nodes.map((item) => item.target)]);
  });
  expect.soft(problems).toEqual([]);
}

test('responsive home, accessible themes and searchable food library', async ({ page }) => {
  await page.goto('/');
  for (const width of [320, 390, 768, 1024, 1440]) {
    await page.setViewportSize({ width, height: 840 });
    await expect(page.locator('#intro')).toBeVisible();
    expect(await page.evaluate(() => document.body.scrollWidth <= innerWidth)).toBe(true);
  }
  await audit(page);
  await page.getByLabel('Switch to dark theme').click();
  await page.reload();
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  await audit(page);
  await page.getByRole('button', { name: 'How it works' }).click();
  await expect(page.locator('#help')).toBeVisible();
  await page.keyboard.press('Escape');
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole('button', { name: 'Food library' }).click();
  await expect(page.locator('#foods button')).toHaveCount(34);
  await audit(page);
  await page.locator('#filter').fill('chicken curry');
  await page.locator('#foods button').click();
  await expect(page.locator('#dish')).toHaveText('Chicken Curry');
  await expect(page.locator('#cal')).not.toBeEmpty();
  await audit(page);
});

test('real multipart upload, serving calculations, sources and corrections', async ({ page }) => {
  await page.goto('/');
  const chooser = page.waitForEvent('filechooser');
  await page.getByRole('button', { name: 'Upload photo' }).click();
  await (await chooser).setFiles('static/images/classes/pizza.jpg');
  await expect(page.locator('#quality')).toContainText('detail');
  await page.locator('#analyze').click();
  await expect(page.locator('#dish')).toHaveText('Pizza');
  await expect(page.locator('#method')).toContainText('% score');
  await expect(page.locator('#cal')).toHaveText('266');
  await page.locator('#more').click();
  await expect(page.locator('#grams')).toHaveValue('125');
  await page.locator('#less').click();
  await page.locator('#grams').fill('0');
  await expect(page.locator('#values')).toBeHidden();
  await page.locator('#grams').fill('');
  await page.locator('#more').click();
  await expect(page.locator('#grams')).toHaveValue('125');
  await page.locator('#grams').fill('200');
  await expect(page.locator('#cal')).toHaveText('532');
  await page.getByText('More nutrients').click();
  await expect(page.locator('#micros')).toContainText('Calcium');
  await page.getByText('Sources & recipe assumptions').click();
  await expect(page.locator('#sources a')).toHaveAttribute('href', /173292/);
  await page.getByText('Other predictions', { exact: true }).click();
  await page.locator('#options button').nth(1).click();
  await expect(page.locator('#dish')).not.toHaveText('Pizza');
  await page.getByRole('button', { name: 'Change food' }).click();
  await page.locator('#filter').fill('kaathi');
  await page.locator('#foods button').click();
  await expect(page.locator('#dish')).toHaveText('Kaathi Rolls');
  await expect(page.locator('#grams')).toHaveValue('200');
  await page.locator('#reset').click();
  await expect(page.locator('#photo')).not.toHaveAttribute('src', /blob/);
});

test('drop, invalid photo, interrupted scan, network error and recovery', async ({ page }) => {
  await page.goto('/');
  await page
    .locator('#upload')
    .setInputFiles({ name: 'fake.jpg', mimeType: 'image/jpeg', buffer: Buffer.from('bad') });
  await expect(page.locator('#alert')).toBeVisible();
  const bytes = fs.readFileSync('static/images/classes/pizza.jpg').toString('base64');
  await page.evaluate((data) => {
    const transfer = new DataTransfer();
    const array = Uint8Array.from(atob(data), (c) => c.charCodeAt(0));
    transfer.items.add(new File([array], 'food.jpg', { type: 'image/jpeg' }));
    window.dispatchEvent(new DragEvent('drop', { dataTransfer: transfer }));
  }, bytes);
  await expect(page.locator('#analyze')).toBeVisible();
  let release;
  const wait = new Promise((resolve) => {
    release = resolve;
  });
  await page.route('**/predict', async (route) => {
    await wait;
    await route.abort();
  });
  await page.locator('#analyze').click();
  await expect(page.locator('#scan')).toBeVisible();
  await page.locator('#cancel').click();
  release();
  await page.locator('#analyze').click();
  await expect(page.locator('#analyze')).toHaveText('Retry analysis');
  await page.unroute('**/predict');
  await page.locator('#analyze').click();
  await expect(page.locator('#dish')).toHaveText('Pizza');
});

test('sample runs inference and camera can capture and release', async ({ page, browserName }) => {
  await page.goto('/');
  const response = page.waitForResponse((r) => r.url().endsWith('/predict'));
  await page.locator('[data-sample=pizza]').click();
  expect((await response).status()).toBe(200);
  await expect(page.locator('#dish')).toHaveText('Pizza');
  await page.locator('#reset').click();
  if (browserName === 'chromium') {
    await page.locator('#snap').click();
    await page.locator('#capture').click();
    await expect(page.locator('#review')).toBeVisible();
    await expect.poll(() => page.locator('video').evaluate((el) => el.srcObject === null)).toBe(true);
  }
});

test('the highest score immediately opens nutrition even for a close call', async ({ page }) => {
  await page.goto('/');
  await page.route('**/predict', (route) =>
    route.fulfill({ json: {
      decision: 'uncertain', model: 'foodvision',
      alternatives: [{ food: 'masala_dosa', confidence: 0.39 }, { food: 'idli', confidence: 0.38 }],
    } }),
  );
  await page.locator('[data-sample=masala_dosa]').click();
  await expect(page.locator('#dish')).toHaveText('Masala Dosa');
  await expect(page.locator('#method')).toContainText('39% score');
  await expect(page.locator('#cal')).not.toBeEmpty();
  await expect(page.locator('#review')).toBeHidden();
  await page.getByText('Other predictions', { exact: true }).click();
  await page.locator('#options button').nth(1).click();
  await expect(page.locator('#dish')).toHaveText('Idli');
});

test('About and all library thumbnails work in a narrow viewport', async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 740 });
  await page.goto('/about');
  await expect(page.locator('#about')).toBeVisible();
  await page.locator('#about summary').nth(1).click();
  await expect(page.locator('#about')).toContainText('ResNet50');
  await audit(page);
  await page.keyboard.press('Escape');
  await page.getByRole('button', { name: 'About', exact: true }).click();
  await page.getByRole('button', { name: 'Close About' }).click();
  await page.getByRole('button', { name: 'Food library' }).click();
  await expect(page.locator('#foods img')).toHaveCount(34);
  const images = await page.locator('#foods img').evaluateAll(async (list) => {
    return Promise.all(list.map(async (image) => {
      image.loading = 'eager';
      await image.decode();
      return image.naturalWidth > 0 && image.src.endsWith('.jpg') && !image.src.includes('%20');
    }));
  });
  expect(images.every(Boolean)).toBe(true);
  for (const name of ['Hot Dog', 'Crispy Chicken', 'Baked Potato']) {
    await page.locator('#examplesMode').click();
    await page.locator('#filter').fill(name);
    await page.locator('#foods button').click();
    await expect(page.locator('#tiles img')).toHaveCount(10);
    await page.locator('#tiles img').evaluateAll((list) => Promise.all(list.map((img) => img.decode())));
    await page.locator('#backFoods').click();
  }
});

test('library photos can be tapped, dragged and compared across models', async ({ page }) => {
  await page.goto('/');
  await page.getByRole('button', { name: 'Food library' }).click();
  await page.locator('#examplesMode').click();
  await page.locator('#filter').fill('pizza');
  await page.locator('#foods button').click();
  const tile = page.locator('#tiles button').first();
  await expect(page.locator('#tiles button')).toHaveCount(10);
  await expect(page.locator('#creditList li')).toHaveCount(10);
  await page.locator('#credits summary').click();
  await expect(page.locator('#creditList a').first()).toHaveAttribute('href', /commons.wikimedia.org/);
  await page.locator('#credits summary').click();
  if (page.context().browser().browserType().name() === 'chromium') {
    await audit(page);
    await tile.dragTo(page.locator('#galleryDrop'));
  } else await tile.click();
  await expect(page.locator('#review')).toBeVisible();
  await expect(page.locator('#model')).toBeVisible();
  await expect(page.locator('#model')).toHaveValue('plus');
  for (const key of ['plus', 'clip', 'foodvision', 'vgg16', 'resnet', 'custom_cnn']) {
    await expect(page.locator(`#model option[value="${key}"]`)).toHaveCount(1);
  }
  await page.locator('#model').selectOption('clip');
  const firstResponse = page.waitForResponse((r) => r.url().endsWith('/predict'));
  await page.locator('#analyze').click();
  const original = await firstResponse;
  expect((await original.json()).model).toBe('clip');
  await page.locator('#model').selectOption('foodvision');
  const secondResponse = page.waitForResponse((r) => r.url().endsWith('/predict'));
  await page.locator('#compare').click();
  const trained = await secondResponse;
  expect((await trained.json()).model).toBe('foodvision');
  await expect(page.locator('#compare')).toBeHidden();
  if (page.context().browser().browserType().name() === 'chromium') {
    for (const key of ['vgg16', 'custom_cnn', 'resnet', 'resnet_refit', 'vgg16_refit']) {
      await page.locator('#model').selectOption(key);
      const inference = page.waitForResponse((r) => r.url().endsWith('/predict'));
      await page.locator('#compare').click();
      const result = await (await inference).json();
      expect(result.model).toBe(key);
      const first = result.alternatives[0];
      const label = first.food.replaceAll('_', ' ').replace(/\b\w/g, (s) => s.toUpperCase());
      await expect(page.locator('#dish')).toHaveText(label);
      await expect(page.locator('#cal')).not.toBeEmpty();
    }
  }
});
