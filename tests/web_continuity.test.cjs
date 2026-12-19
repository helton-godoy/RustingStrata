const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const html = fs.readFileSync(path.join(__dirname, '../src/web/index.html'), 'utf8');
const summarySource = html.slice(html.indexOf('function boundedSummaryInput('), html.indexOf('// Goal and loop bars'));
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
    path: () => chat.nodes, node: stub, prompt: () => ({msgs: chat.nodes.slice()}), wire: () => [],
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
  assert.equal(route('Como funciona a física?'), false);
  assert.equal(route('Crie um resumo do código.'), false);
});
