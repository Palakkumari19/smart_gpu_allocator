const { chromium } = require('playwright-core'),
  assert = require('node:assert/strict'),
  fs = require('fs');
const base = process.env.URL || 'http://127.0.0.1:10000',
  out = process.env.SHOTS || '/tmp/ag-shots';
fs.mkdirSync(out, { recursive: true });
(async () => {
  const b = await chromium.launch({ channel: 'chrome', headless: true });
  const errors = [];
  const page = async () => {
    const p = await b.newPage({ viewport: { width: 1440, height: 980 } });
    p.setDefaultTimeout(12000);
    p.on('pageerror', (e) => {
      console.log('pageerror', e.message);
      errors.push(e.message);
    });
    await p.addInitScript(() => {
      window.WebSocket = class extends WebSocket {
        constructor(...args) {
          super(...args);
          window.latest = this;
          window.opens = (window.opens || 0) + 1;
        }
      };
    });
    await p.goto(base + '/overview');
    await p.getByRole('heading', { name: 'Cluster overview' }).waitFor();
    return p;
  };
  let p;
  try {
    p = await page();
    const other = await page();
    const click = async (text) =>
      p.getByRole('button', { name: text, exact: true }).first().click();
    const state = async (page) =>
      page.evaluate(
        async (path) => (await fetch(path + '/api/status')).json(),
        process.env.LOCAL ? '/console-api' : '',
      );
    const nav = async (route) => {
      if (p.viewportSize().width <= 900) await click('Open navigation');
      await p.locator('nav a[href="/' + route + '"]').click();
      await p.locator('main h1').waitFor();
      await p.waitForTimeout(100);
    };
    await click('Start Sample Simulation');
    await p.getByText(/Step [2-9] \/ 60/).waitFor();
    await click('Pause');
    assert.equal((await state(other)).tasks.length, 0);
    await other.close();
    await p.reload();
    await p.locator('main h1').waitFor();
    await p.evaluate(() => window.latest.close());
    await p.waitForFunction(() => window.opens >= 2);
    await p.locator('main h1').waitFor();
    assert.equal((await state(p)).tasks.length, 6);
    console.log('sessions, refresh, socket reconnect passed');
    await nav('simulator');
    await click('Step');
    await click('Submit task');
    await p.getByText('video_0007').first().waitFor();
    await nav('agents');
    await click('New MARL sample');
    await p.getByText(/Highest feasible/).waitFor();
    await nav('faults');
    await click('Prepare recovery drill');
    await p.getByText('Suspended', { exact: true }).first().waitFor();
    await click('Thermal trip · 85°C');
    await p.getByText('Recovering', { exact: true }).first().waitFor();
    for (let i = 0; i < 6; i++) await click('Step');
    await p.getByText('Recovered', { exact: true }).first().waitFor();
    await nav('workloads');
    await click('UCI video');
    await click('Start new replay');
    await p.getByText(/Active · UCI video/).waitFor();
    await click('Pause');
    await click('Reset');
    await click('BurstGPT');
    await click('Start new replay');
    await p.getByText(/Active · BurstGPT/).waitFor();
    await nav('benchmarks');
    await click('Stress scenarios');
    await p.getByText('Scenario heatmap').waitFor();
    await click('Synthetic');
    await p.getByText(/18 historical/).waitFor();
    await nav('research');
    await p.getByText('REJECTED', { exact: true }).waitFor();
    await nav('architecture');
    await p.getByText('Task registry', { exact: false }).first().click();
    await p.goBack();
    await p.getByText('REJECTED', { exact: true }).waitFor();
    console.log(
      'task, bid, fault, recovery, both traces, filters, history passed',
    );
    await nav('agents');
    await click('New MARL sample');
    await p.getByText(/Highest feasible/).waitFor();
    await nav('overview');
    await p.getByText(/Step [2-9] \/ 60/).waitFor();
    await click('Pause');
    await p.waitForTimeout(500);
    for (const w of [1440, 1280, 1024, 768, 390]) {
      await p.setViewportSize({ width: w, height: w < 500 ? 844 : 980 });
      for (const route of [
        'overview',
        'simulator',
        'agents',
        'faults',
        'workloads',
        'benchmarks',
        'research',
        'architecture',
      ]) {
        await nav(route);
        if (route === 'faults') {
          await click('Thermal trip · 85°C');
          await p.getByText('Recovering', { exact: true }).first().waitFor();
        }
        await p.evaluate(() => {
          window.scrollTo(0, 0);
          return document.fonts.ready;
        });
        await p.waitForTimeout(250);
        const overflow = await p.evaluate(
          () => document.documentElement.scrollWidth - innerWidth,
        );
        if (overflow > 0) errors.push([w, route, overflow]);
        await p.screenshot({
          path: out + '/' + route + '-' + w + '.png',
          fullPage: true,
          animations: 'disabled',
        });
        if (route === 'faults') {
          await nav('agents');
          await click('New MARL sample');
          await nav('overview');
          await p.getByText(/Step [2-9] \/ 60/).waitFor();
          await click('Pause');
          await p.waitForTimeout(400);
        }
      }
      console.log(w, errors);
    }
    assert.deepEqual(errors, []);
  } catch (e) {
    if (p) console.log((await p.locator('body').innerText()).slice(0, 720));
    throw e;
  } finally {
    await b.close();
  }
})().catch((e) => {
  console.error(String(e).slice(0, 700));
  process.exitCode = 1;
});
