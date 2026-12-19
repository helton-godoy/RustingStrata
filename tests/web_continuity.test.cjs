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

async function reproduce(used, finish = 'length') {
  const chat = {nodes: []};
  const output = {isConnected: false};
  const message = {querySelector: (selector) => selector === '.body' ? output : null};
  const settings = {
    msgs: {querySelectorAll: () => [message]},
    model: {value: 'test'},
    acont: {checked: true},
    acontmax: {value: 8},
    acon: {checked: true},
  };
  const requests = [];
  const stub = () => {};
  const context = vm.createContext({
    cur: chat, lastStats: {ctx: 16384}, AbortController, TextDecoder, performance,
    $: (key) => settings[key] ?? {},
    runSet: () => ({max_tokens: 4096}), sysJoin: stub, projOf: stub,
    path: () => chat.nodes, node: stub, prompt: () => ({msgs: []}), wire: () => [],
    add: (_, m) => chat.nodes.push(m), show: stub, body: stub, ic: stub,
    headers: stub, fields: () => ({}), status: stub, cutNote: stub, secs: stub,
    save: stub, stats: stub, sbar: stub,
    autoCompact: () => { throw new Error('Unexpected compaction'); },
    fetch: async (_, options) => {
      requests.push(JSON.parse(options.body));
      return requests.length === 1 ? response(finish, used, 'partial') : response('stop', used, ' continued');
    },
  });
  vm.runInContext('let busy, live; const stick = false;\n' + replySource, context);
  await vm.runInContext('reply(false)', context);
  return {requests, chat};
}

test('full context stops the ordinary chat on the existing web path', async () => {
  const {requests, chat} = await reproduce(16384);
  assert.equal(requests.length, 1);
  assert.equal(chat.nodes.at(-1).finish, 'length');
  assert.equal(chat.nodes.at(-1).used, 16384);
});

test('continuation boundary distinguishes 128 and 129 tokens of room', async () => {
  assert.equal((await reproduce(16384 - 128)).requests.length, 1);
  assert.equal((await reproduce(16384 - 129)).requests.length, 2);
});

test('natural finish and abort do not start automatic follow-up', async () => {
  for (const finish of ['stop', 'abort']) {
    assert.equal((await reproduce(16384, finish)).requests.length, 1);
  }
});
