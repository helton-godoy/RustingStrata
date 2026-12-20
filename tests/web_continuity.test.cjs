const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const html = fs.readFileSync(path.join(__dirname, '../src/web/index.html'), 'utf8');
const summarySource = html.slice(html.indexOf('function boundedSummaryInput('), html.indexOf('// Goal and loop bars'));
const sendSource = html.slice(html.indexOf('async function send(text, auto)'), html.indexOf('// A new reply to the user message'));
const policySource = html.slice(html.indexOf('const autoDue ='), html.indexOf('function ctxShow()'));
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
    cur: chat, lastStats: {ctx: 16384}, AbortController, TextDecoder, TextEncoder, performance,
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
  vm.runInContext('let busy, live, flow; const stick = false;\n' + replySource + summarySource, context);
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
  assert.equal(label.textContent, 'development tools');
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

test('project bug report requires tools and preserves the draft before any inference', async () => {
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
  assert.equal(await vm.runInContext('send(' + JSON.stringify(text) + ')', context), false);
  assert.equal(settings.input.value, text);
  assert.match(statuses[0], /Enable development tools/);
  assert.equal(queued, 0);
  settings.tools.checked = true;
  assert.equal(await vm.runInContext('send(' + JSON.stringify(text) + ')', context), true);
  assert.equal(queued, 1);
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
