const assert = require('node:assert/strict');
const {readFileSync} = require('node:fs');
const {join} = require('node:path');
const test = require('node:test');
const sync = require('./labels.cjs');

const template = readFileSync(join(__dirname, '../PULL_REQUEST_TEMPLATE.md'), 'utf8');
const levels = ['L1: Small change', 'L2: Operator or feature', 'L3: Core framework', 'L4: Architecture or dependency'];
const ai = {review: {status: 'triage_only'}, labels: [levels[0]]};
const bot = 'github-actions[bot]';
const label = (name, login = bot) => ({event: 'labeled', label: {name}, actor: {login}});
const check = (...items) => items.reduce((body, item) => body.replace('[ ] ' + item, '[X] ' + item), template);

async function run({
  body = template, current = [], events = [], triage = ai, sha = 'head',
  eventTitle = 'fix: local change', title = eventTitle,
} = {}) {
  const pr = {number: 15, head: {sha: 'head'}, body: template, title: eventTitle};
  const data = {state: 'open', head: {sha}, base: {ref: 'main'}, body, title, labels: current.map(name => ({name}))};
  const writes = [];
  const issues = {
    listEvents() {},
    addLabels: ({labels}) => writes.push(['add', ...labels]),
    removeLabel: ({name}) => writes.push(['remove', name]),
  };
  const github = {
    rest: {issues, pulls: {get: async () => ({data})}},
    paginate: async method => {
      assert.equal(method, issues.listEvents);
      return events;
    },
  };
  await sync(github, {repo: {}, payload: {pull_request: pr}}, triage);
  return writes;
}

test('each optional level in the live template overrides AI', async () => {
  for (const level of levels) {
    const body = check(level.slice(0, 2)).replaceAll('\n', '\r\n');
    assert.deepEqual(await run({body}), [['add', level]]);
  }
});

test('absent, ambiguous or unrelated checkboxes leave the choice to AI', async () => {
  for (const body of [null, template, check('L2', 'L3'), '- [x] L4', template + '\n## Other\n- [x] L3']) {
    assert.deepEqual(await run({body}), [['add', levels[0]]]);
  }
});

test('a body edit can replace an automated level without model output', async () => {
  const current = [levels[0], 'security', 'other'];
  const events = [label(levels[0]), label('security')];
  assert.deepEqual(await run({body: check('L4'), current, events, triage: null}),
    [['add', levels[3]], ['remove', levels[0]]]);
});

test('manual or unknown levels win, even after reapplying a bot label', async () => {
  const current = [levels[1]];
  for (const events of [[], [label(levels[1]), label(levels[1], 'maintainer')]]) {
    assert.deepEqual(await run({body: check('L3'), current, events}), []);
  }
});

test('manual override removes only the superseded automation label', async () => {
  const current = [levels[0], levels[2], 'security'];
  const events = [label(levels[0]), label(levels[2], 'author')];
  assert.deepEqual(await run({current, events, triage: null}), [['remove', levels[0]]]);
});

test('security is independent and additive', async () => {
  assert.deepEqual(await run({body: check('Security'), triage: null}), [['add', 'security']]);
  const triage = {...ai, manual_specialist: true};
  assert.deepEqual(await run({current: [levels[2]], triage}), [['add', 'security']]);
});

test('rule-only levels sync without a model and respect human choices', async () => {
  const triage = {review: {status: 'rules_only'}, labels: [levels[1]]};
  assert.deepEqual(await run({triage}), [['add', levels[1]]]);
  assert.deepEqual(await run({triage, body: check('L4')}), [['add', levels[3]]]);
  assert.deepEqual(await run({triage, current: [levels[0]]}), []);
});

test('failed inference preserves the existing level and security', async () => {
  const triage = {...ai, review: {status: 'model_error'}};
  const current = [levels[2], 'security'];
  assert.deepEqual(await run({current, events: [label(levels[2])], triage}), []);
});

test('ignore stale runs and unrecognized suggestions', async () => {
  assert.deepEqual(await run({sha: 'new', body: check('L2')}), []);
  assert.deepEqual(await run({triage: {...ai, labels: ['unrelated']}}), []);
});

test('title edits ignore stale triage without blocking live self-assessment', async () => {
  const current = [levels[0]];
  const events = [label(levels[0])];
  const title = 'feat: local change';
  const triage = {review: {status: 'rules_only'}, labels: [levels[1]], manual_specialist: true};
  assert.deepEqual(await run({current, events, title, triage}), []);
  assert.deepEqual(await run({current, events, title, triage, body: check('L4')}),
    [['add', levels[3]], ['remove', levels[0]]]);
  assert.deepEqual(await run({current, events, eventTitle: title, title, triage}),
    [['add', levels[1], 'security'], ['remove', levels[0]]]);
});

test('a later successful prediction refreshes only an automated level', async () => {
  const current = [levels[1], 'security'];
  const events = [label(levels[1]), label('security', 'maintainer')];
  assert.deepEqual(await run({current, events}), [['add', levels[0]], ['remove', levels[1]]]);
  assert.deepEqual(await run({current, events, triage: null}), []);
});
