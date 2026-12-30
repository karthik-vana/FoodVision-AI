const { defineConfig } = require('@playwright/test');
const baseURL = process.env.TEST_URL || 'http://127.0.0.1:5010';
const browsers = ['chromium', 'firefox', 'webkit'];
module.exports = defineConfig({
  testDir: './tests',
  timeout: 90000,
  expect: { timeout: 15000 },
  workers: 1,
  use: { baseURL, reducedMotion: 'reduce', colorScheme: 'light' },
  webServer: process.env.TEST_URL
    ? undefined
    : {
        command: 'gunicorn app:app --bind 127.0.0.1:5010 --workers 1 --threads 4 --timeout 90',
        url: baseURL + '/ready',
        timeout: 120000,
      },
  projects: browsers.map((browserName) => ({
    name: browserName,
    use: {
      browserName,
      launchOptions: {
        executablePath: process.env[browserName.toUpperCase() + '_PATH'],
        args:
          browserName === 'chromium'
            ? ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream']
            : [],
      },
    },
  })),
});
