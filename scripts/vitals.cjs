// Lab sample only. Run with a local server on port 3000 and fresh Chromium contexts.
const { chromium } = require('@playwright/test');
(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
  try {
    for (const width of [390, 1440]) {
      for (let sample = 0; sample < 3; sample++) {
        const page = await browser.newPage({ viewport: { width, height: 844 } });
        await page.addInitScript(() => {
          window.measured = { lcp_ms: null, cls: 0 };
          new PerformanceObserver((list) => {
            for (const item of list.getEntries()) window.measured.lcp_ms = item.startTime;
          }).observe({ type: 'largest-contentful-paint', buffered: true });
          new PerformanceObserver((list) => {
            for (const item of list.getEntries())
              if (!item.hadRecentInput) window.measured.cls += item.value;
          }).observe({ type: 'layout-shift', buffered: true });
        });
        await page.goto('http://127.0.0.1:3000/', { waitUntil: 'networkidle' });
        await page.evaluate(() => document.fonts.ready);
        await page.waitForTimeout(1000);
        console.log(width, await page.evaluate(() => window.measured));
        await page.close();
      }
    }
  } finally {
    await browser.close();
  }
})();
