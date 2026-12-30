const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const html = fs.readFileSync(path.join(__dirname, '../src/web/index.html'), 'utf8');
const summarySource = html.slice(html.indexOf('function boundedSummaryInput('), html.indexOf('// Goal and loop bars'));
const sendSource = html.slice(html.indexOf('async function send(text, auto)'), html.indexOf('// A new reply to the user message'));
const policySource = html.slice(html.indexOf('const canCompact ='), html.indexOf('function ctxShow()'));
const replySource = html.slice(html.indexOf('const RECOVERY_REQUEST ='), html.indexOf('// Runs one tool call'));
const response = (finish, used, text) => new Response(
  'data: ' + JSON.stringify({
    choices: [{finish_reason: finish, delta: {content: text}}],
    usage: {prompt_tokens: used - 1, completion_tokens: 1},
  }) + '\n\ndata: [DONE]\n\n'
);

async function reproduce(used, finish = 'length', { compact = true, allowTools = true, summaryFinish = 'stop' } = {}) {
  const chat = {nodes: [{role: 'user', content: 'Develop the project'}]};
  const output = {isConnected: false};
  const message = {querySelector: (selector) => selector === '.body' ? output : null};
  const settings = {
    msgs: {querySelectorAll: () => [message]},
    model: {value: 'test'},
    acont: {checked: true},
    acontmax: {value: 8},
    acon: {checked: compact},
    tools: {checked: allowTools},
    think: {options: [{value: 'off'}]},
    acextra: {value: ''},
  };
  const requests = [];
  const stub = () => {};
  const context = vm.createContext({
    cur: chat, lastStats: {ctx: 16384}, AbortController, TextDecoder, TextEncoder, performance, setTimeout, clearTimeout,
    $: (key) => settings[key] ?? {},
    runSet: () => ({max_tokens: 4096}), sysJoin: stub, projOf: stub,
    path: () => chat.nodes, node: stub, buildChatPrompt: () => ({msgs: chat.nodes.slice()}), wire: () => [],
    add: (_, m) => chat.nodes.push(m), show: stub, body: stub, ic: stub,
    toolset: () => ({defs: [{type: 'function'}], by: {}}),
    headers: stub, fields: () => ({}), status: stub, cutNote: stub, secs: stub,
    save: stub, stats: stub, sbar: stub,
    view: (nodes) => ({msgs: nodes, summary: ''}), ctxUse: () => ({used}),
    unlink: (_, node) => chat.nodes.splice(chat.nodes.indexOf(node), 1),
    fetch: async (_, options) => {
      requests.push(JSON.parse(options.body));
      if (requests.length === 1) return response(finish, used, 'partial');
      if (requests.at(-1).messages[0]?.content.startsWith('Summarize task')) {
        return response(summaryFinish, 256, 'Project still needs an implementation.');
      }
      return response('stop', used, ' continued');
    },
  });
  vm.runInContext('let busy, live, flow; const stick = false;\n' + policySource + replySource + summarySource, context);
  await vm.runInContext('reply(false)', context);
  return {requests, chat};
}

test('ordinary send compacts a two-message chat at 81% without changing retention', async () => {
  const chat = {nodes: [
    {role: 'user', content: 'Improve the Turbo Racer visuals'},
    {role: 'assistant', content: 'First revision. '.repeat(2000), used: 13192, finish: 'length'},
  ]};
  const original = chat.nodes.slice();
  const settings = {
    ackeep: {value: '2'}, acon: {checked: true}, model: {value: 'test'},
    status: {classList: {contains: () => false}},
    think: {options: [{value: 'off'}]}, acextra: {value: ''},
  };
  let summary;
  let sent = 0;
  const stub = () => {};
  const context = vm.createContext({
    cur: chat, lastStats: {ctx: 16384}, pendingImages: [],
    $: (key) => settings[key] ?? {},
    runSet: () => ({max_tokens: 8192}), acPct: () => 80,
    ctxUse: () => ({used: 13192, ctx: 16384, pct: 100 * 13192 / 16384}),
    path: () => chat.nodes, view: (msgs) => ({msgs, summary: ''}),
    renderPreview: stub, projOf: stub, status: stub, save: stub,
    add: (c, m) => { c.nodes.push(m); return m; },
    reply: async (_, __, set, sum) => {
      summary = {set, ...sum};
      chat.nodes.push({role: 'assistant', compact: true, content: 'Verified pending plan'});
    },
    runs: async (request) => {
      sent++;
      assert.equal(chat.nodes.at(-2).compact, true);
      assert.equal(request.content, 'Continue the visual review');
      chat.nodes.push({role: 'assistant', content: 'Work resumed', finish: 'stop'});
      return true;
    },
  });
  vm.runInContext('let busy;\n' + policySource + summarySource + sendSource, context);
  assert.equal(await vm.runInContext('send("Continue the visual review")', context), true);
  assert.deepEqual(chat.nodes.slice(0, 2), original);
  assert.equal(settings.ackeep.value, '2');
  assert.equal(summary.bounded, true);
  assert.equal(summary.before, 13192);
  assert.equal(summary.set.max_tokens, 1024);
  assert.equal(sent, 1);
});

test('automatic compaction keeps regular retention when older messages are available', async () => {
  const before = html.indexOf('async function autoCompact()');
  const after = html.indexOf('// Goal and loop bars', before);
  const calls = [];
  const context = vm.createContext({
    ctxUse: () => ({used: 13192, ctx: 16384, pct: 81}),
    $: () => ({checked: true}),
    autoDue: () => true,
    acPct: () => 80,
    cur: {},
    path: () => [{}, {}, {}, {}],
    view: (msgs) => ({msgs}),
    compactKeep: () => 2,
    compact: async (_, options) => { calls.push(options.bounded); return true; },
  });
  vm.runInContext(html.slice(before, after), context);
  assert.equal(await vm.runInContext('autoCompact()', context), true);
  assert.deepEqual(calls, [false]);
});

test('full context compacts and starts a fresh round with tools enabled', async () => {
  const {requests, chat} = await reproduce(16384);
  assert.equal(requests.length, 3);
  assert.equal(requests[1].tools, undefined);
  assert.match(requests[1].messages[0].content, /Latest user task: Develop the project/);
  assert.ok(requests[2].tools.length);
  assert.equal(chat.nodes[1].finish, 'length');
  assert.equal(chat.nodes[1].used, 16384);
  assert.match(chat.nodes[3].content, /Resume the unfinished task/);
});

test('opt-out preserves the stop and 129 free tokens reuse the prefix', async () => {
  assert.equal((await reproduce(16384 - 128, 'length', {compact: false})).requests.length, 1);
  const {requests} = await reproduce(16384 - 129);
  assert.equal(requests.length, 2);
  assert.equal(requests[1].tools, undefined);
});

test('recovered round retains disabled tools', async () => {
  const {requests} = await reproduce(16384, 'length', {allowTools: false});
  assert.equal(requests.length, 3);
  assert.equal(requests[2].tools, undefined);
});

test('a truncated summary preserves the original chat and stops recovery', async () => {
  const {requests, chat} = await reproduce(16384, 'length', {summaryFinish: 'length'});
  assert.equal(requests.length, 2);
  assert.equal(chat.nodes.length, 2);
  assert.equal(chat.nodes.at(-1).content, 'partial');
});

test('natural finish and abort do not start automatic follow-up', async () => {
  for (const finish of ['stop', 'abort']) {
    assert.equal((await reproduce(16384, finish)).requests.length, 1);
  }
});


test('project routing distinguishes development requests from chat questions', () => {
  const start = html.indexOf('function developmentRequest(');
  const end = html.indexOf('async function startProjectJob(', start);
  const route = vm.runInNewContext(html.slice(start, end) + '\ndevelopmentRequest');
  assert.equal(route('Melhore a qualidade visual deste jogo.'), true);
  assert.equal(route('Please, fix the rendering.'), true);
  assert.equal(route('O jogo não inicia, verifique o problema e corrija.'), true);
  assert.equal(route('O canvas fica preto. Corrija o problema.'), true);
  assert.equal(route('Você poderia corrigir o menu?'), true);
  assert.equal(route('O jogo não inicia, não altere o arquivo.'), false);
  assert.equal(route('Por que o jogo não inicia?'), false);
  assert.equal(route('Como funciona a física?'), false);
  assert.equal(route('Crie um resumo do código.'), false);
});


test('new project button invokes the browser name prompt', async () => {
  const source = html.match(/^\$\('pnew'\)\.onclick = .*;$/m)[0];
  const button = {};
  const names = [];
  const context = vm.createContext({
    $: () => button,
    window: {prompt: (message, initial) => {
      assert.equal(message, 'Project name');
      assert.equal(initial, 'New project');
      return 'Turbo Racer';
    }},
    newProject: async (name) => { names.push(name); },
  });
  vm.runInContext(source, context);
  await button.onclick();
  assert.deepEqual(names, ['Turbo Racer']);
});


test('project development tools remain available without Docker or MCP', () => {
  const start = html.indexOf('function syncToolsControl()');
  const end = html.indexOf('function mcpShow()', start);
  const indicator = {};
  const label = {};
  const context = vm.createContext({
    cur: null, projNow: () => ({id: 'turboracer'}),
    $: id => id === 'toolsl' ? indicator : label,
    toolset: () => ({defs: []}), sbx: {ready: false}, mcp: {servers: []},
  });
  vm.runInContext(html.slice(start, end) + '\nsyncToolsControl()', context);
  assert.equal(indicator.hidden, false);
  assert.equal(label.textContent, 'development tools · automatic');
});

test('project tools show the server check capability without changing saved consent', async () => {
  const start = html.indexOf('function projectJobs(');
  const end = html.indexOf('// The project of the open chat', start);
  const make = (tag, _, textContent) => ({
    tag, textContent, children: [],
    append(...children) { this.children.push(...children); },
    replaceChildren() { this.children.length = 0; },
    get childElementCount() { return this.children.length; },
  });
  let checks = {available: false, error: 'Bubblewrap namespaces unavailable'};
  const context = vm.createContext({
    el: make,
    store: {get: () => '1', set: () => assert.fail('refresh must preserve consent')},
    document: {createTextNode: text => text},
    api: async () => ({jobs: [], checks}),
  });
  const box = vm.runInContext(html.slice(start, end) + '\nprojectJobs({id: "turboracer"})', context);
  const [head, note] = box.children;
  const checkbox = head.children[1].children[0];
  const refresh = head.children[2].onclick;
  await refresh();
  assert.match(note.textContent, /Bubblewrap namespaces unavailable/);
  assert.equal(checkbox.checked, true);
  checks = {available: true};
  await refresh();
  assert.match(note.textContent, /offline, with a read-only project/);
  assert.equal(checkbox.checked, true);
});

test('project bug report starts the autonomous tools without a chat tools toggle', async () => {
  const text = 'O jogo não inicia, verifique o problema e corrija.';
  const chat = {};
  const settings = {tools: {checked: false}, cmpon: {checked: false}, input: {value: ''}};
  const statuses = [];
  let queued = 0;
  const routeStart = html.indexOf('function developmentRequest(');
  const routeEnd = html.indexOf('async function startProjectJob(', routeStart);
  const context = vm.createContext({
    cur: chat, loop: null, pendingImages: [],
    $: id => settings[id], renderPreview: () => {}, projOf: () => ({id: 'turboracer'}),
    cmdShow: () => {}, status: (message) => statuses.push(message),
    autoCompact: async () => { assert.fail('ordinary chat must not receive the bug report'); },
    startProjectJob: async (active, project, request) => {
      assert.equal(active, chat);
      assert.equal(project.id, 'turboracer');
      assert.equal(request, text);
      queued++;
      return true;
    },
  });
  vm.runInContext('let busy;\n' + html.slice(routeStart, routeEnd) + sendSource, context);
  assert.equal(await vm.runInContext('send(' + JSON.stringify(text) + ')', context), true);
  assert.equal(queued, 1);
  assert.equal(settings.tools.checked, false);
  assert.equal(statuses.length, 0);
});

test('agent polling recovers history during chat work and ignores a switched project', async () => {
  const start = html.indexOf('async function pollAgentProgress()');
  const end = html.indexOf("document.addEventListener('visibilitychange'", start);
  const calls = [];
  const renders = [];
  let finish;
  const context = vm.createContext({
    cur: {agentJob: 'turbojob'}, busy: true, document: {hidden: false}, AbortSignal,
    renderAgentProgress: (snapshot, stale) => renders.push({snapshot, stale}),
    restoreAgentSplit() {},
    resetAgentPins() {},
    $: () => ({textContent: ""}),
    setTimeout: () => 1,
    async api(url) {
      calls.push(url);
      if (url.endsWith('/events?after=0')) return {events: [{seq: 2}], next: 2, gap: true};
      if (calls.length === 1) return {latest: 2, status: 'running'};
      return new Promise(resolve => { finish = resolve; });
    },
  });
  vm.runInContext(`
    let observedAgentJob = '', observedAgentSnapshot = null, agentPollFailures = 0;
    let agentPollInFlight = false, agentPollTimer, agentActivityCursor = 0;
    let agentActivity = [], agentHistoryGap = false, agentSelectedStep = '';
    ${html.slice(start, end)}
  `, context);
  await vm.runInContext('pollAgentProgress()', context);
  assert.equal(calls.length, 2);
  assert.equal(vm.runInContext('agentActivityCursor', context), 2);
  assert.equal(vm.runInContext('agentHistoryGap', context), true);
  assert.equal(renders.at(-1).snapshot.status, 'running');
  const pending = vm.runInContext('pollAgentProgress()', context);
  context.cur = {agentJob: 'differentjob'};
  finish({latest: 9, status: 'completed'});
  await pending;
  assert.equal(renders.at(-1).snapshot.status, 'running');
  assert.equal(calls.length, 3);

  context.api = async (url) => {
    calls.push(url);
    if (url.endsWith('/snapshot')) throw Object.assign(new Error('Unknown route'), {httpStatus: 404});
    if (url === '/api/agent/jobs') return {jobs: [{id: 'differentjob', status: 'completed'}]};
    assert.fail('A legacy server has no event stream');
  };
  await vm.runInContext('pollAgentProgress()', context);
  assert.equal(renders.at(-1).snapshot.status, 'completed');
  assert.equal(renders.at(-1).snapshot.activity_available, false);
  assert.deepEqual(calls.slice(-2), ['/api/agent/jobs/differentjob/snapshot', '/api/agent/jobs']);
});

test('the activity GET request passes its timeout signal to fetch', async () => {
  const signal = AbortSignal.timeout(8000);
  const source = html.slice(html.indexOf('async function api('), html.indexOf('const status = (t, bad)'));
  const context = vm.createContext({
    signal, headers: () => ({}),
    fetch: async (url, options) => {
      assert.equal(url, '/activity');
      assert.equal(options.signal, signal);
      return {ok: true, json: async () => ({latest: 1})};
    },
  });
  vm.runInContext(source, context);
  assert.equal((await vm.runInContext("api('/activity', undefined, signal)", context)).latest, 1);
});

function nodeMock(tag = 'div') {
  return {
    tagName: tag.toUpperCase(), children: [], dataset: {}, value: '', checked: false,
    hidden: false, className: '', textContent: '', scrollTop: 0, attributes: {},
    append(...items) { this.children.push(...items); },
    replaceChildren(...items) { this.children = [...items]; },
    setAttribute(name, value) { this.attributes[name] = String(value); },
    querySelectorAll(selector) {
      const wanted = selector.toUpperCase();
      return this.children.flatMap(child => {
        if (!child || typeof child !== 'object') return [];
        return (child.tagName === wanted ? [child] : []).concat(
          child.querySelectorAll ? child.querySelectorAll(selector) : []);
      });
    },
  };
}

function nodeText(node) {
  if (node == null) return '';
  if (typeof node !== 'object') return String(node);
  return [node.textContent || '', ...(node.children || []).map(nodeText)].join(' ').replace(/\s+/g, ' ').trim();
}

function eventOf(seq, operation, stage, tool_id, detail) {
  return {seq, unix_ms: seq, activity: {operation, stage, turn: 1, tool_id, detail}};
}

test('agent filters separate files, tools and partial failures and explain blocked work', () => {
  const source = html.slice(html.indexOf('function agentEventFile('), html.indexOf('function renderAgentPanel('));
  const context = vm.createContext({document: {createElement: tag => nodeMock(tag)}});
  vm.runInContext(source, context);
  const helpers = vm.runInContext(
    '({agentEventFile, agentToolName, agentEventFailed, agentEventIndex, filterAgentEvents, agentStepDetailLines, agentReadySummary})',
    context);
  const events = [
    eventOf(1, 'edit_file', 'started', 2, null),
    eventOf(2, 'edit_file', 'ended', 2, null),
    eventOf(3, 'workspace_change', 'observed', 2, {type: 'file_change', path: 'game.html'}),
    eventOf(4, 'check_project', 'started', 3, null),
    eventOf(5, 'verification', 'observed', 3, {type: 'verification', status: 'failed', tests: 2}),
    eventOf(6, 'run_cmd', 'started', 4, null),
    eventOf(7, 'command', 'observed', 4, {type: 'command', exit_code: null, timed_out: true}),
    eventOf(8, 'check_project', 'started', 5, null),
    eventOf(9, 'verification', 'observed', 5, {type: 'verification', status: 'passed', tests: 3}),
    eventOf(10, 'review_work', 'started', 6, null),
    eventOf(11, 'review_result', 'observed', 6, {type: 'review', passed: false}),
    eventOf(12, 'inference', 'interrupted', null, null),
  ];
  const index = helpers.agentEventIndex(events);
  assert.deepEqual([...index.files], ['game.html']);
  assert.deepEqual([...index.tools], ['check_project', 'edit_file', 'review_work', 'run_cmd']);
  const seqs = options => Array.from(helpers.filterAgentEvents(events, index, options), event => event.seq);
  assert.deepEqual(seqs({file: 'game.html'}), [1, 2, 3]);
  assert.deepEqual(seqs({tool: 'check_project'}), [4, 5, 8, 9]);
  assert.deepEqual(seqs({failures: true}), [5, 7, 11, 12]);
  assert.deepEqual(seqs({stepEvidence: [2]}), [1, 2, 3]);
  assert.deepEqual(seqs({activity: 'verification', failures: true}), [5]);
  assert.equal(helpers.agentEventFailed(eventOf(0, 'command', 'observed', null, {type: 'command', exit_code: 1, timed_out: false})), true);
  assert.equal(helpers.agentEventFailed(eventOf(0, 'command', 'observed', null, {type: 'command', exit_code: 0, timed_out: false})), false);
  const blocked = {
    id: 'audit', title: 'Auditar', status: 'blocked', depends_on: [], acceptance: 'Ler notas',
    attempts: 2, reflection: 'notes4.md ausente', ready: false,
  };
  assert.deepEqual(Array.from(helpers.agentStepDetailLines(blocked)), [
    'Acceptance: Ler notas', 'Attempts: 2', 'Reflection: notes4.md ausente',
  ]);
  assert.deepEqual(Array.from(helpers.agentStepDetailLines({...blocked, reflection: null})), [
    'Acceptance: Ler notas', 'Attempts: 2', 'Cause not recorded',
  ]);
  const independent = {id: 'docs', title: 'Documentar', status: 'pending', depends_on: [], ready: true};
  assert.equal(helpers.agentReadySummary([]), '');
  assert.match(helpers.agentReadySummary([blocked, independent]), /Blocked or failed: Auditar\. Independent work ready: Documentar\./);
  assert.match(helpers.agentReadySummary([blocked]), /No independent work is ready right now\./);
});

test('agent card shows last sync and plan revision across empty, replanned and blocked plans', () => {
  const start = html.indexOf('function renderAgentProgress(');
  const end = html.indexOf('async function pollAgentProgress()', start);
  const nodes = Object.fromEntries(['agent-progress', 'agent-progress-text', 'agent-progress-timing',
    'agent-progress-sync', 'agent-progress-plan'].map(id => [id, nodeMock()]));
  const renders = [];
  const context = vm.createContext({
    cur: {agentJob: 'job1'}, observedAgentSyncedAt: 0,
    $: id => nodes[id],
    document: {createElement: tag => nodeMock(tag)},
    renderAgentPanel: (snapshot, summary) => renders.push({snapshot, summary}),
  });
  vm.runInContext(html.slice(start, end), context);
  const synced = Date.UTC(2026, 0, 1, 12, 0, 0);
  const draw = (snapshot, stale = false) => {
    context.snapshot = snapshot;
    context.stale = stale;
    vm.runInContext('renderAgentProgress(snapshot, stale)', context);
  };
  draw({status: 'running', plan: {revision: 0, steps: []}, synced_at: synced});
  assert.equal(nodes['agent-progress-text'].textContent, 'Running');
  assert.match(nodes['agent-progress-sync'].textContent, /^Last sync .* · Plan revision 0$/);
  assert.equal(nodes['agent-progress-plan'].children.length, 0);
  draw({status: 'running', plan: null, synced_at: synced});
  assert.match(nodes['agent-progress-sync'].textContent, /^Last sync [^·]+$/);
  draw({status: 'running', plan: {revision: 2, steps: [
    {id: 'a', title: 'Primeira', status: 'in_progress'}, {id: 'b', title: 'Segunda', status: 'pending'},
  ]}, synced_at: synced});
  assert.equal(nodes['agent-progress-text'].textContent, 'Running · 0/2');
  assert.match(nodes['agent-progress-sync'].textContent, /Plan revision 2$/);
  assert.deepEqual(nodes['agent-progress-plan'].children.map(item => item.textContent),
    ['In progress · Primeira', 'Pending · Segunda']);
  draw({status: 'running', plan: {revision: 3, steps: [
    {id: 'a', title: 'Primeira', status: 'done'}, {id: 'c', title: 'Replanejada', status: 'in_progress'},
  ]}, synced_at: synced + 1000});
  assert.match(nodes['agent-progress-sync'].textContent, /Plan revision 3$/);
  assert.deepEqual(nodes['agent-progress-plan'].children.map(item => item.textContent),
    ['In progress · Replanejada']);
  draw({status: 'blocked', plan: {revision: 4, steps: [
    {id: 'a', title: 'Primeira', status: 'done'}, {id: 'd', title: 'Bloqueada', status: 'blocked'},
    {id: 'e', title: 'Pendente', status: 'pending'},
  ]}, synced_at: synced});
  assert.equal(nodes['agent-progress-text'].textContent, 'Blocked · 1/3');
  assert.deepEqual(nodes['agent-progress-plan'].children.map(item => item.textContent),
    ['Blocked · Bloqueada', 'Pending · Pendente']);
  context.observedAgentSyncedAt = 0;
  draw({status: 'paused', plan: {revision: 1, steps: []}});
  assert.equal(nodes['agent-progress-sync'].textContent, 'Not synced yet · Plan revision 1');
  draw({status: 'paused', plan: {revision: 1, steps: []}}, true);
  assert.equal(nodes['agent-progress-text'].textContent, 'Paused · Progress unavailable');
});

test('agent panel renders empty and replanned plans, blocked context and combined filters', () => {
  const start = html.indexOf('function agentEventFile(');
  const end = html.indexOf("let observedAgentJob = '';", start);
  const ids = ['agent-history-job', 'agent-history-picker', 'agent-panel-state', 'agent-panel-plan',
    'agent-panel-ready', 'agent-panel-filter', 'agent-panel-file', 'agent-panel-tool',
    'agent-panel-failures', 'agent-panel-history-status', 'agent-panel-history', 'agent-panel', 'agent-older', 'agent-latest'];
  const nodes = Object.fromEntries(ids.map(id => [id, nodeMock()]));
  const data = new Map();
  const store = {get: (key, fallback = '') => data.has(key) ? data.get(key) : fallback,
    set: (key, value) => data.set(key, value)};
  const context = vm.createContext({
    cur: {agentJob: 'job1', project: 'alpha', agentJobs: ['job1']},
    agentActivity: [], agentArchivedActivity: [], agentArchiveExhausted: false, agentSelectedStep: '', agentActionButtons: [], agentHistoryGap: false,
    store, $: id => nodes[id], esc: value => String(value), applyAgentScroll() {},
    document: {createElement: tag => nodeMock(tag)},
    el: (tag, cls, html) => { const node = nodeMock(tag); node.className = cls || ''; node.textContent = html || ''; return node; },
  });
  vm.runInContext('function persistAgentStep() { store.set("agent-step-alpha", agentSelectedStep); }\n' + html.slice(start, end), context);
  const draw = (snapshot, summary = 'Running') => {
    context.snapshot = snapshot;
    context.summary = summary;
    vm.runInContext('renderAgentPanel(snapshot, summary)', context);
  };
  draw({project: 'alpha', status: 'running', plan: {revision: 1, steps: []},
    activity_available: true, activity_enabled: true});
  assert.equal(nodes['agent-panel-plan'].children.length, 0);
  assert.equal(nodes['agent-panel-ready'].textContent, '');
  assert.equal(nodes['agent-panel-history-status'].textContent, '');

  context.agentActivity = [
    eventOf(1, 'edit_file', 'started', 2, null),
    eventOf(2, 'workspace_change', 'observed', 2, {type: 'file_change', path: 'game.html'}),
    eventOf(3, 'check_project', 'started', 3, null),
    eventOf(4, 'verification', 'observed', 3, {type: 'verification', status: 'timed_out', tests: null}),
    eventOf(5, 'check_project', 'started', 4, null),
    eventOf(6, 'verification', 'observed', 4, {type: 'verification', status: 'passed', tests: 2}),
  ];
  const plan = {revision: 2, steps: [
    {id: 'audit', title: 'Auditar', status: 'blocked', depends_on: [], acceptance: 'Ler notas',
      attempts: 2, reflection: 'notes4.md ausente', evidence: [], ready: false},
    {id: 'docs', title: 'Documentar', status: 'pending', depends_on: [], acceptance: 'Escrever resumo',
      attempts: 0, reflection: null, evidence: [], ready: true},
    {id: 'fix', title: 'Corrigir', status: 'pending', depends_on: ['audit'], acceptance: 'Título correto',
      attempts: 0, reflection: null, evidence: [], ready: false},
  ]};
  draw({project: 'alpha', status: 'running', plan, activity_available: true, activity_enabled: true});
  const rows = nodes['agent-panel-plan'].children;
  assert.equal(rows.length, 3);
  assert.match(nodeText(rows[0]), /Blocked · Auditar/);
  assert.match(nodeText(rows[0]), /Acceptance: Ler notas/);
  assert.match(nodeText(rows[0]), /Attempts: 2/);
  assert.match(nodeText(rows[0]), /Reflection: notes4\.md ausente/);
  assert.match(nodes['agent-panel-ready'].textContent,
    /Blocked or failed: Auditar\. Independent work ready: Documentar\./);
  assert.deepEqual(nodes['agent-panel-file'].children.map(option => option.value), ['', 'game.html']);
  assert.deepEqual(nodes['agent-panel-tool'].children.map(option => option.value), ['', 'check_project', 'edit_file']);
  assert.equal(nodes['agent-panel-history'].children.length, 6);

  nodes['agent-panel-file'].value = 'game.html';
  draw({project: 'alpha', status: 'running', plan, activity_available: true, activity_enabled: true});
  assert.equal(nodes['agent-panel-history'].children.length, 2);
  nodes['agent-panel-file'].value = '';
  nodes['agent-panel-tool'].value = 'check_project';
  nodes['agent-panel-failures'].checked = true;
  draw({project: 'alpha', status: 'running', plan, activity_available: true, activity_enabled: true});
  assert.equal(nodes['agent-panel-history'].children.length, 1);
  assert.match(nodeText(nodes['agent-panel-history'].children[0]), /timed out/);

  nodes['agent-panel-tool'].value = '';
  nodes['agent-panel-failures'].checked = false;
  nodes['agent-panel-file'].value = 'missing.html';
  draw({project: 'alpha', status: 'running', plan, activity_available: true, activity_enabled: true});
  assert.equal(nodes['agent-panel-file'].value, '');
  assert.equal(nodes['agent-panel-history'].children.length, 6);

  nodes['agent-panel-plan'].children[1].children[0].onclick();
  assert.equal(context.agentSelectedStep, 'docs');
  assert.equal(data.get('agent-step-alpha'), 'docs');
  assert.match(nodeText(nodes['agent-panel-plan'].children[1]), /Acceptance: Escrever resumo/);
  nodes['agent-panel-plan'].children[1].children[0].onclick();
  assert.equal(context.agentSelectedStep, '');
  nodes['agent-panel-plan'].children[0].children[0].onclick();
  assert.equal(context.agentSelectedStep, 'audit');

  const replanned = {revision: 3, steps: [
    {id: 'verify', title: 'Verificar', status: 'in_progress', depends_on: [], acceptance: 'Rodar testes',
      attempts: 1, reflection: null, evidence: [], ready: true},
  ]};
  draw({project: 'alpha', status: 'running', plan: replanned, activity_available: true, activity_enabled: true});
  assert.equal(context.agentSelectedStep, '');
  assert.equal(nodes['agent-panel-plan'].children.length, 1);
  assert.match(nodeText(nodes['agent-panel-plan'].children[0]), /In progress · Verificar/);
  assert.equal(nodes['agent-panel-ready'].textContent, '');
  assert.equal(nodes['agent-panel-history'].children.length, 6);
});

test('agent polling marks stale on disconnection and recovers on a later poll', async () => {
  const start = html.indexOf('async function pollAgentProgress()');
  const end = html.indexOf("document.addEventListener('visibilitychange'", start);
  const calls = [];
  const renders = [];
  let phase = 'first';
  const context = vm.createContext({
    cur: {agentJob: 'job'}, busy: true, document: {hidden: false}, AbortSignal,
    renderAgentProgress: (snapshot, stale = false) => renders.push({snapshot, stale}),
    restoreAgentSplit() {},
    resetAgentPins() {},
    $: () => ({textContent: ''}),
    setTimeout: () => 1,
    async api(url) {
      calls.push(url);
      if (phase === 'offline') throw new Error('Failed to fetch');
      if (url.endsWith('/snapshot')) {
        return phase === 'recovered'
          ? {latest: 1, status: 'completed', synced_at: 5678, plan: {revision: 2, steps: []}}
          : {latest: 1, status: 'running', synced_at: 1234, plan: {revision: 1, steps: []}};
      }
      return {events: [{seq: 1}], next: 1, gap: false};
    },
  });
  vm.runInContext(`
    let observedAgentJob = '', observedAgentSnapshot = null, observedAgentSyncedAt = 0, agentPollFailures = 0;
    let agentPollInFlight = false, agentPollTimer, agentActivityCursor = 0;
    let agentActivity = [], agentHistoryGap = false;
    ${html.slice(start, end)}
  `, context);
  await vm.runInContext('pollAgentProgress()', context);
  assert.deepEqual(calls, ['/api/agent/jobs/job/snapshot', '/api/agent/jobs/job/events?after=0']);
  assert.equal(renders.at(-1).snapshot.status, 'running');
  assert.equal(renders.at(-1).stale, false);
  assert.equal(vm.runInContext('observedAgentSyncedAt', context), 1234);
  assert.equal(vm.runInContext('agentPollFailures', context), 0);

  phase = 'offline';
  await vm.runInContext('pollAgentProgress()', context);
  assert.equal(calls.length, 3);
  assert.equal(renders.at(-1).snapshot.status, 'running');
  assert.equal(renders.at(-1).stale, true);
  assert.equal(vm.runInContext('agentPollFailures', context), 1);
  assert.equal(vm.runInContext('observedAgentSyncedAt', context), 1234);

  phase = 'recovered';
  await vm.runInContext('pollAgentProgress()', context);
  assert.equal(calls.length, 4);
  assert.equal(calls.at(-1), '/api/agent/jobs/job/snapshot');
  assert.equal(renders.at(-1).snapshot.status, 'completed');
  assert.equal(renders.at(-1).stale, false);
  assert.equal(vm.runInContext('agentPollFailures', context), 0);
  assert.equal(vm.runInContext('observedAgentSyncedAt', context), 5678);
});

test('panel width, selection and scroll persist per project like separate tabs', () => {
  const keysSource = html.slice(html.indexOf('let reloadDockWidth'), html.indexOf('function resizePanel('));
  const projectKeySource = html.slice(html.indexOf('function projectLayoutKey()'), html.indexOf('function resizePanel('));
  const resizeSource = html.slice(html.indexOf('function resizePanel('), html.indexOf("resizePanel('side', 1);"));
  const data = new Map();
  const store = {get: (key, fallback = '') => data.has(key) ? data.get(key) : fallback,
    set: (key, value) => data.set(key, value)};
  const select = {value: 'alpha'};
  const rootStyle = {
    values: {},
    setProperty(name, value) { this.values[name] = value; },
    removeProperty(name) { delete this.values[name]; },
    getPropertyValue(name) { return this.values[name] || ''; },
  };
  const panel = {getBoundingClientRect() { return {width: Number.parseFloat(rootStyle.values['--dock-preferred']) || 300}; }};
  const handlers = {};
  const grip = {
    setAttribute() {}, focus() {}, setPointerCapture() {},
    addEventListener(type, handler) { handlers[type] = handler; },
    classList: {add() {}, remove() {}},
  };
  const context = vm.createContext({
    store, $: id => ({cproj: select, dock: panel, 'dock-grip': grip})[id],
    document: {documentElement: {style: rootStyle, clientWidth: 1200},
      body: {classList: {add() {}, remove() {}}}},
    ResizeObserver: class { observe() {} },
    window: {addEventListener() {}},
  });
  vm.runInContext(keysSource + resizeSource + "\nresizePanel('dock', -1);", context);
  const press = key => handlers.keydown({key, shiftKey: false, preventDefault() {}});
  press('ArrowLeft');
  press('ArrowLeft');
  assert.equal(rootStyle.values['--dock-preferred'], '332px');
  assert.equal(data.get('dock-width-alpha'), 332);
  select.value = 'beta';
  vm.runInContext('reloadDockWidth()', context);
  assert.equal(rootStyle.values['--dock-preferred'], undefined);
  press('ArrowRight');
  assert.equal(data.get('dock-width-beta'), 284);
  select.value = 'alpha';
  vm.runInContext('reloadDockWidth()', context);
  assert.equal(rootStyle.values['--dock-preferred'], '332px');
  select.value = 'none';
  data.set('dock-width', 280);
  vm.runInContext('reloadDockWidth()', context);
  assert.equal(rootStyle.values['--dock-preferred'], '280px');

  const layoutSource = html.slice(html.indexOf('const agentSplitMedia'), html.indexOf("$('agent-progress-details').onclick"));
  const alphaPanel = nodeMock();
  let scrollHandler = null;
  alphaPanel.addEventListener = (type, handler) => { if (type === 'scroll') scrollHandler = handler; };
  let reloads = 0;
  const renders = [];
  const stateNodes = {
    cproj: select,
    'agent-panel': alphaPanel,
    'agent-panel-state': {textContent: 'Idle'},
    'agent-split': {setAttribute() {}, textContent: ''},
  };
  const layoutContext = vm.createContext({
    store, reloadDockWidth: () => { reloads++; },
    $: id => stateNodes[id],
    document: {body: {classList: {contains: () => false, toggle() {}}}},
    files: () => {},
    matchMedia: () => ({matches: false, addEventListener() {}}),
    renderAgentPanel: () => { renders.push(alphaPanel.scrollTop); },
    observedAgentSnapshot: {status: 'running'},
    observedAgentJob: '', agentPollTimer: 0, cur: {},
    clearTimeout() {}, setTimeout: handler => { handler(); return 1; },
  });
  vm.runInContext(projectKeySource + layoutSource, layoutContext);
  data.set('agent-step-alpha', 's1');
  data.set('agent-scroll-alpha', 120);
  data.set('agent-step-beta', 's2');
  data.set('agent-scroll-beta', 40);
  select.value = 'alpha';
  vm.runInContext('restoreAgentProjectState()', layoutContext);
  assert.equal(reloads, 1);
  assert.equal(vm.runInContext('agentSelectedStep', layoutContext), 's1');
  assert.equal(alphaPanel.scrollTop, 120);
  alphaPanel.scrollTop = 200;
  select.value = 'beta';
  vm.runInContext('restoreAgentProjectState()', layoutContext);
  assert.equal(reloads, 2);
  assert.equal(data.get('agent-scroll-alpha'), 200);
  assert.equal(vm.runInContext('agentSelectedStep', layoutContext), 's2');
  assert.equal(alphaPanel.scrollTop, 40);
  alphaPanel.scrollTop = 75;
  scrollHandler();
  assert.equal(data.get('agent-scroll-beta'), 75);
  select.value = 'alpha';
  vm.runInContext('restoreAgentProjectState()', layoutContext);
  assert.equal(data.get('agent-scroll-beta'), 75);
  assert.equal(alphaPanel.scrollTop, 200);
  assert.equal(vm.runInContext('agentSelectedStep', layoutContext), 's1');
});

test('reload keeps the project selection and restores scroll after the snapshot arrives', () => {
  const panelStart = html.indexOf('function agentEventFile(');
  const panelEnd = html.indexOf("let observedAgentJob = '';", panelStart);
  const layoutStart = html.indexOf('const agentSplitMedia');
  const layoutEnd = html.indexOf("$('agent-progress-details').onclick", layoutStart);
  const ids = ['agent-history-job', 'agent-history-picker', 'agent-panel-state', 'agent-panel-plan',
    'agent-panel-ready', 'agent-panel-filter', 'agent-panel-file', 'agent-panel-tool',
    'agent-panel-failures', 'agent-panel-history-status', 'agent-panel-history', 'agent-panel', 'agent-older', 'agent-latest',
    'agent-split'];
  const nodes = Object.fromEntries(ids.map(id => [id, nodeMock()]));
  const data = new Map([
    ['agent-step-alpha', 'audit'],
    ['agent-scroll-alpha', '240'],
  ]);
  const store = {get: (key, fallback = '') => data.has(key) ? data.get(key) : fallback,
    set: (key, value) => data.set(key, value)};
  let polls = 0;
  let scrollWrite = null;
  Object.defineProperty(nodes['agent-panel'], 'scrollTop', {
    get() { return this._scrollTop || 0; },
    set(value) {
      this._scrollTop = value;
      scrollWrite = {value, rows: nodes['agent-panel-history'].children.length};
    },
  });
  nodes['agent-panel'].addEventListener = () => {};
  const context = vm.createContext({
    store, cur: {agentJob: 'job1', project: 'alpha', agentJobs: ['job1']},
    observedAgentSnapshot: null, observedAgentJob: '', agentActivity: [], agentArchivedActivity: [], agentArchiveExhausted: false, agentHistoryGap: false,
    agentActionButtons: [], agentPollTimer: 0, pollAgentProgress: () => { polls++; },
    reloadDockWidth: () => {}, files: () => {}, clearTimeout() {}, setTimeout: () => 1,
    matchMedia: () => ({matches: false, addEventListener() {}}),
    $: id => id === 'cproj' ? {value: 'alpha'} : nodes[id],
    esc: value => String(value),
    document: {body: {classList: {contains: () => false, toggle() {}}},
      createElement: tag => nodeMock(tag)},
    el: (tag, cls, html) => { const node = nodeMock(tag); node.className = cls || ''; node.textContent = html || ''; return node; },
  });
  const projectKey = html.slice(html.indexOf('function projectLayoutKey()'), html.indexOf('function resizePanel('));
  vm.runInContext(projectKey + '\n' + html.slice(panelStart, panelEnd) + '\n' + html.slice(layoutStart, layoutEnd), context);

  vm.runInContext('restoreAgentProjectState()', context);
  assert.equal(polls, 1);
  assert.equal(vm.runInContext('agentSelectedStep', context), 'audit');
  assert.equal(vm.runInContext('agentScrollRestore', context), 240);
  assert.equal(nodes['agent-panel-plan'].children.length, 0);
  assert.equal(nodes['agent-panel-history'].children.length, 0);
  assert.equal(nodes['agent-panel'].scrollTop, 0);

  const snapshot = {project: 'alpha', status: 'completed', revision: 2,
    plan: {revision: 2, steps: [
      {id: 'audit', title: 'Auditar', status: 'done', depends_on: [], acceptance: 'Ler notas',
        attempts: 0, reflection: null, evidence: [1], ready: true},
    ]}, activity_available: true, activity_enabled: true};
  context.observedAgentJob = 'job1';
  context.observedAgentSnapshot = snapshot;
  context.agentActivity = [eventOf(1, 'read_file', 'started', 1, null)];
  context.snapshot = snapshot;
  context.summary = 'Completed';
  vm.runInContext('renderAgentPanel(snapshot, summary)', context);
  assert.equal(vm.runInContext('agentSelectedStep', context), 'audit');
  const button = nodes['agent-panel-plan'].children[0].children[0];
  assert.equal(button.attributes['aria-pressed'], 'true');
  assert.deepEqual(scrollWrite, {value: 240, rows: 1});
  assert.equal(nodes['agent-panel'].scrollTop, 240);
  assert.equal(vm.runInContext('agentScrollRestore', context), null);

  nodes['agent-panel'].clientHeight = 0;
  nodes['agent-panel'].scrollHeight = 0;
  vm.runInContext('agentScrollRestore = 320', context);
  vm.runInContext('applyAgentScroll()', context);
  assert.equal(nodes['agent-panel'].scrollTop, 240);
  assert.equal(vm.runInContext('agentScrollRestore', context), 320);
  nodes['agent-panel'].clientHeight = 384;
  nodes['agent-panel'].scrollHeight = 1200;
  vm.runInContext('applyAgentScroll()', context);
  assert.equal(nodes['agent-panel'].scrollTop, 320);
  assert.equal(vm.runInContext('agentScrollRestore', context), null);
});

test('stored evidence loads on demand and pin changes use the selected job', async () => {
  const start = html.indexOf('function agentEvidenceDetails(');
  const end = html.indexOf('async function refreshAgentPins(', start);
  const calls = [];
  const context = vm.createContext({
    AbortSignal,
    document: {createElement: tag => nodeMock(tag)},
    async api(path, body) {
      calls.push({path, body});
      return body ? {pinned: body.pinned} : {pinned: false, data: {evidence: {status: 'passed'}}};
    },
    refreshAgentPins() {},
  });
  vm.runInContext(html.slice(start, end), context);
  const details = vm.runInContext("agentEvidenceDetails('pilotjob', 42)", context);
  assert.equal(calls.length, 0);
  details.open = true;
  await details.ontoggle();
  assert.equal(calls[0].path, '/api/agent/jobs/pilotjob/artifacts/42');
  const [, pin, content] = details.children;
  assert.match(content.textContent, /passed/);
  assert.equal(pin.textContent, 'Pin evidence');
  await pin.onclick();
  assert.equal(calls[1].body.action, 'pin_artifact');
  assert.equal(calls[1].body.id, 'pilotjob');
  assert.equal(calls[1].body.seq, 42);
  assert.equal(calls[1].body.pinned, true);
  assert.equal(pin.textContent, 'Unpin evidence');
  await pin.onclick();
  assert.equal(calls[2].body.pinned, false);
});

test('older activity is paged by the oldest cursor and can return to latest', async () => {
  const start = html.indexOf("$('agent-older').onclick");
  const end = html.indexOf('function agentEventFile(', start);
  const nodes = {'agent-older': nodeMock(), 'agent-latest': nodeMock(),
    'agent-panel-state': nodeMock(), 'agent-panel-history-status': nodeMock()};
  const calls = [];
  const context = vm.createContext({
    AbortSignal, cur: {agentJob: 'pilotjob'}, agentActivity: [{seq: 513}],
    agentArchivedActivity: [], agentArchiveExhausted: false, observedAgentSnapshot: {},
    $: id => nodes[id], renderAgentPanel() {},
    async api(url) {
      calls.push(url);
      return {events: [{seq: 412}, {seq: 512}], has_more: calls.length === 1};
    },
  });
  vm.runInContext(html.slice(start, end), context);
  await nodes['agent-older'].onclick();
  assert.match(calls[0], /archive\?before=513$/);
  assert.equal(context.agentArchivedActivity[0].seq, 412);
  await nodes['agent-older'].onclick();
  assert.match(calls[1], /archive\?before=412$/);
  assert.equal(context.agentArchiveExhausted, true);
  nodes['agent-latest'].onclick();
  assert.equal(context.agentArchivedActivity.length, 0);
  assert.equal(context.agentArchiveExhausted, false);
});
