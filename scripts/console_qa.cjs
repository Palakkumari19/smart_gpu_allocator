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
    if (process.env.CHECK_CONTROLS === '1') {
      await verifyControls(p);
      assert.deepEqual(errors, []);
      return;
    }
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
async function verifyControls(p) {
  const click = (name) =>
    p.getByRole('button', { name, exact: true }).first().click();
  const nav = async (id) => {
    if (p.viewportSize().width <= 900) await click('Open navigation');
    await p.locator('nav a[href="/' + id + '"]').click();
    await p.locator('main h1').waitFor();
  };
  const choose = (title, value) =>
    p.getByRole('combobox', { name: title, exact: true }).selectOption(value);
  const wait = (text) => p.getByText(text, { exact: true }).first().waitFor();
  const command = async (name) => {
    const [r] = await Promise.all([
      p.waitForResponse((response) => response.request().method() === 'POST'),
      click(name),
    ]);
    assert.equal(r.ok(), true, name + ' ' + r.status());
  };
  const shot = async (name) => {
    await p.evaluate(() => window.scrollTo(0, 0));
    await p.screenshot({ path: out + '/' + name + '.png', fullPage: true });
  };
  await wait('No history');
  await shot('empty');
  await click('Toggle sidebar');
  await click('Toggle sidebar');
  await p.locator('main').getByRole('button', { name: 'Guided tour' }).click();
  for (let j = 0; j < 5; j++) await click('Next');
  await click('Finish');
  await nav('overview');
  await p.locator('.warnings summary').click();
  await choose('VRAM warning', '70');
  await choose('Temperature warning', '50');
  await p.locator('.warnings summary').click();
  await nav('simulator');
  assert.equal(await p.locator('select').count(), 3);
  for (const [k, label] of Object.entries({
    fcfs: 'FCFS',
    round_robin: 'Round Robin',
    least_loaded: 'Least Loaded',
    random: 'Random',
    rl: 'Single-agent RL',
    marl: 'Risk-aware MARL',
  })) {
    await choose('Scheduler', k);
    await p.locator('header b').filter({ hasText: label }).waitFor();
    assert.equal(
      (await p.locator('header').innerText()).includes('Untrained'),
      ['marl', 'rl'].includes(k),
    );
  }
  await choose('Individual task', 'Extreme');
  await command('Submit task');
  await p.locator('.phase.Queued').first().waitFor();
  await command('Step');
  await wait('Step 1');
  await nav('overview');
  await wait('1 reading');
  await wait('High VRAM');
  assert.equal(await p.locator('.usage polyline').count(), 0);
  await command('Step');
  await p.locator('.cluster-plot polyline').waitFor({ state: 'attached' });
  const points = await p
    .locator('.usage polyline')
    .evaluateAll((nodes) => nodes.map((el) => el.points[1].y));
  const avg = await p
    .locator('.cluster-plot polyline')
    .evaluate((el) => el.points[1].y);
  assert.equal(points.length, 4);
  assert.ok(Math.abs(points.reduce((a, b) => a + b) / 4 - avg) < 0.001);
  await p.locator('.lanes button').first().click();
  await p
    .locator('.cursor-key')
    .filter({ hasText: /^Step 2$/ })
    .waitFor();
  await wait('Running');
  await command('Reset');
  await wait('Start');
  await choose('Intensity', '12');
  await command('Start new sample');
  await wait('Pause');
  await command('Pause');
  await command('Reset');
  await wait('Start');
  await choose('Intensity', '6');
  await command('Start new sample');
  await p.locator('.completion').first().waitFor({ timeout: 75000 });
  await shot('comparison');
  await command('Replay');
  await wait('Pause');
  await command('Pause');
  await nav('faults');
  await command('Prepare recovery drill');
  await p
    .locator('.cursor-key')
    .filter({ hasText: /^Step 2$/ })
    .waitFor();
  await command('Preempt & retry');
  await wait('Released for retry');
  await command('Recover');
  await command('Quarantine');
  await wait('Quarantined');
  await command('Recover');
  await command('Fail GPU');
  await wait('Recovering');
  await command('Recover');
  await command('Queue 7.5 GB task');
  await nav('workloads');
  await click('UCI video');
  await wait('Preview · UCI video');
  await choose('Intensity', '24');
  await choose('Next run scheduler', 'fcfs');
  await p.locator('.columns button').nth(23).hover();
  assert.match(await p.locator('output').first().innerText(), /Record 24/);
  await p.locator('.columns button').nth(23).click();
  await p.getByText(/^Record 24 · Select/).waitFor();
  await choose('Intensity', '6');
  await p.locator('summary').first().click();
  await p.locator('.columns button').last().focus();
  await p.locator('summary').nth(1).click();
  await shot('preview');
  await command('Start new replay');
  await wait('Active · UCI video / FCFS');
  await click('BurstGPT');
  await wait('Preview · BurstGPT');
  await wait('Active · UCI video / FCFS');
  await nav('research');
  await wait('Key Findings');
  for (const key of [
    'crash_count',
    'completed_tasks',
    'risk_per_completed_task',
  ]) {
    await choose('Metric', key);
    assert.equal(await p.locator('.grouped i').count(), 12);
  }
  await wait('Below cutoff');
  await wait('REJECTED');
  await nav('benchmarks');
  for (const field of [
    'Algorithm',
    'Window',
    'Workload',
    'Seed',
    'Target ρ',
    'Metric',
  ]) {
    await p
      .getByRole('combobox', { name: field, exact: true })
      .selectOption({ index: 1 });
  }
  await p.locator('summary').first().click();
  await p.locator('th button').first().click();
  await nav('architecture');
  for (const node of await p.locator('.graph button').all()) await node.click();
  await p.setViewportSize({ width: 390, height: 844 });
  await nav('workloads');
  await click('BurstGPT');
  await choose('Intensity', '24');
  await p.locator('.columns button').first().click();
  await p.locator('.columns button').nth(23).click();
  await shot('mobile-tooltip');
  assert.equal(
    await p.evaluate(() => document.documentElement.scrollWidth - innerWidth),
    0,
  );
  console.log(
    'history, alerts, guide, scheduler, timeline, runs, fault controls, record inspection, analytics and navigation OK',
  );
}
