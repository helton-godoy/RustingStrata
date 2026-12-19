const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const html = fs.readFileSync(path.join(__dirname, '../src/web/index.html'), 'utf8');
const replySource = html.slice(html.indexOf('function continueMaxTokens('), html.indexOf('// Runs one tool call'));
const response = (finish, used, text) => new Response(
  'data: ' + JSON.stringify({
    choices: [{finish_reason: finish, delta: {content: text}}],
    usage: {prompt_tokens: used - 1, completion_tokens: 1},
  }) + '\n\ndata: [DONE]\n\n'
);

async function reproduce(used, finish = 'length', { compact = true, allowTools = true } = {}) {
  const chat = {nodes: []};
  const output = {isConnected: false};
  const message = {querySelector: (selector) => selector === '.body' ? output : null};
  const settings = {
    msgs: {querySelectorAll: () => [message]},
    model: {value: 'test'},
    acont: {checked: true},
    acontmax: {value: 8},
    acon: {checked: compact},
    tools: {checked: allowTools},
  };
  const requests = [];
  let compacted = 0;
  const stub = () => {};
  const context = vm.createContext({
    cur: chat, lastStats: {ctx: 16384}, AbortController, TextDecoder, performance,
    $: (key) => settings[key] ?? {},
    runSet: () => ({max_tokens: 4096}), sysJoin: stub, projOf: stub,
    path: () => chat.nodes, node: stub, prompt: () => ({msgs: []}), wire: () => [],
    add: (_, m) => chat.nodes.push(m), show: stub, body: stub, ic: stub,
    toolset: () => ({defs: [{type: 'function'}], by: {}}),
    headers: stub, fields: () => ({}), status: stub, cutNote: stub, secs: stub,
    save: stub, stats: stub, sbar: stub,
    compact: async (_, options) => { assert.equal(options.bounded, true); compacted++; return true; },
    fetch: async (_, options) => {
      requests.push(JSON.parse(options.body));
      return requests.length === 1 ? response(finish, used, 'partial') : response('stop', used, ' continued');
    },
  });
  vm.runInContext('let busy, live, flow; const stick = false;\n' + replySource, context);
  await vm.runInContext('reply(false)', context);
  return {requests, chat, compacted};
}

test('full context compacts and starts a fresh round with tools enabled', async () => {
  const {requests, chat, compacted} = await reproduce(16384);
  assert.equal(compacted, 1);
  assert.equal(requests.length, 2);
  assert.ok(requests[1].tools.length);
  assert.equal(chat.nodes[0].finish, 'length');
  assert.equal(chat.nodes[0].used, 16384);
  assert.match(chat.nodes[1].content, /Resume the unfinished task/);
});

test('opt-out preserves the stop and 129 free tokens reuse the prefix', async () => {
  assert.equal((await reproduce(16384 - 128, 'length', {compact: false})).requests.length, 1);
  const {compacted, requests} = await reproduce(16384 - 129);
  assert.equal(compacted, 0);
  assert.equal(requests.length, 2);
  assert.equal(requests[1].tools, undefined);
});

test('recovered round retains disabled tools', async () => {
  const {requests} = await reproduce(16384, 'length', {allowTools: false});
  assert.equal(requests.length, 2);
  assert.equal(requests[1].tools, undefined);
});

test('natural finish and abort do not start automatic follow-up', async () => {
  for (const finish of ['stop', 'abort']) {
    assert.equal((await reproduce(16384, finish)).requests.length, 1);
  }
});
