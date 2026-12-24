import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { stripTypeScriptTypes } from 'node:module';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const repoRoot = path.resolve(__dirname, '..');
const serverDir = path.join(repoRoot, 'harmonycpm', 'src', 'main', 'ets', 'server');

// Transpile pure .ets modules (no @kit/@ohos imports) to temporary .mjs files
// using Node's built-in TypeScript type stripper.
const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'harmonycpm-tests-'));

async function loadEtsModule(filename) {
  const srcPath = path.join(serverDir, filename);
  const src = fs.readFileSync(srcPath, 'utf8');
  const js = stripTypeScriptTypes(src, { mode: 'strip' });
  const outPath = path.join(tmpDir, filename.replace(/\.ets$/, '.mjs'));
  fs.writeFileSync(outPath, js, 'utf8');
  return import(pathToFileURL(outPath).href);
}

let passed = 0;
let failed = 0;

function test(name, fn) {
  try {
    fn();
    passed += 1;
    console.log(`  PASS  ${name}`);
  } catch (err) {
    failed += 1;
    console.error(`  FAIL  ${name}`);
    console.error(`        ${err && err.stack ? err.stack : err}`);
  }
}

try {
  const flattener = await loadEtsModule('ChatTemplateFlattener.ets');
  const toolParser = await loadEtsModule('ToolCallParser.ets');
  const memoExtractor = await loadEtsModule('MemoExtractor.ets');
  const httpFraming = await loadEtsModule('HttpFraming.ets');

  console.log('\n[ChatTemplateFlattener]');

  test('single user message with system and developer prompts', () => {
    const plan = flattener.flattenMessages(
      [
        { role: 'system', content: 'You are helpful.', toolCallId: '' },
        { role: 'developer', content: 'Be concise.', toolCallId: '' },
        { role: 'user', content: '你好，介绍一下鸿蒙', toolCallId: '' },
      ],
      [],
      null,
    );
    assert.equal(plan.rebuild, true);
    assert.equal(plan.systemPrompt, 'You are helpful.\n\nBe concise.');
    assert.equal(plan.userPrompt, '你好，介绍一下鸿蒙');
    assert.equal(plan.committed.length, 1);
  });

  test('injects tool instructions into systemPrompt', () => {
    const plan = flattener.flattenMessages(
      [{ role: 'user', content: '北京今天天气怎么样？', toolCallId: '' }],
      [
        {
          name: 'get_weather',
          description: 'Query city weather',
          parametersJson: '{"type":"object","properties":{"city":{"type":"string"}}}',
        },
      ],
      null,
    );
    assert.equal(plan.rebuild, true);
    assert.ok(plan.systemPrompt.includes('<tool_call>'));
    assert.ok(plan.systemPrompt.includes('- get_weather: Query city weather'));
    assert.ok(plan.systemPrompt.includes('parameters: {"type":"object"'));
  });

  test('continues in KV cache when committed prefix matches and tail has no assistant', () => {
    const committed = [
      { role: 'user', content: 'Hi', toolCallId: '' },
      { role: 'assistant', content: 'Hello!', toolCallId: '' },
    ];
    const plan = flattener.flattenMessages(
      [
        ...committed,
        { role: 'tool', content: '{"temp": 22}', toolCallId: 'call_1' },
        { role: 'user', content: 'Thanks, what should I wear?', toolCallId: '' },
      ],
      [],
      committed,
    );
    assert.equal(plan.rebuild, false);
    assert.ok(plan.userPrompt.includes('Tool result (call_1):\n{"temp": 22}'));
    assert.ok(plan.userPrompt.includes('Thanks, what should I wear?'));
    assert.equal(plan.committed.length, 4);
  });

  test('rebuilds when tail contains an assistant message', () => {
    const committed = [{ role: 'user', content: 'Hi', toolCallId: '' }];
    const plan = flattener.flattenMessages(
      [
        ...committed,
        { role: 'user', content: 'Follow up', toolCallId: '' },
        { role: 'assistant', content: 'Prefill text', toolCallId: '' },
      ],
      [],
      committed,
    );
    assert.equal(plan.rebuild, true);
    assert.ok(plan.userPrompt.includes('Conversation so far:'));
    assert.ok(plan.userPrompt.includes('Assistant: Prefill text\nContinue the assistant reply.'));
  });

  test('rebuilds when committed prefix diverges', () => {
    const committed = [
      { role: 'user', content: 'Old question', toolCallId: '' },
      { role: 'assistant', content: 'Old answer', toolCallId: '' },
    ];
    const plan = flattener.flattenMessages(
      [
        { role: 'user', content: 'Different question', toolCallId: '' },
        { role: 'assistant', content: 'Old answer', toolCallId: '' },
        { role: 'user', content: 'Next', toolCallId: '' },
      ],
      [],
      committed,
    );
    assert.equal(plan.rebuild, true);
    assert.ok(plan.userPrompt.includes('User: Different question'));
  });

  test('replaces empty prompt with single space', () => {
    const plan = flattener.flattenMessages(
      [{ role: 'user', content: '   ', toolCallId: '' }],
      [],
      null,
    );
    assert.equal(plan.userPrompt, ' ');
  });

  console.log('\n[ToolCallParser]');

  test('parses standard <tool_call> block with Chinese args', () => {
    const raw = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "北京"}}\n</tool_call>';
    const res = toolParser.parseToolCalls(raw);
    assert.equal(res.calls.length, 1);
    assert.equal(res.calls[0].name, 'get_weather');
    assert.deepEqual(JSON.parse(res.calls[0].argumentsJson), { city: '北京' });
    assert.equal(res.content, '');
  });

  test('parses multiple <tool_call> blocks after <think> block and preserves prose', () => {
    const raw =
      '<think>需要先查天气再查日程</think>好的，我来帮你查一下。\n' +
      '<tool_call>{"name": "get_weather", "arguments": {"city": "上海"}}</tool_call>\n' +
      '<tool_call>{"function": {"name": "list_events", "arguments": "{\\"day\\": \\"tomorrow\\"}"}}</tool_call>';
    const res = toolParser.parseToolCalls(raw);
    assert.equal(res.calls.length, 2);
    assert.equal(res.calls[0].name, 'get_weather');
    assert.equal(res.calls[1].name, 'list_events');
    assert.deepEqual(JSON.parse(res.calls[1].argumentsJson), { day: 'tomorrow' });
    assert.equal(res.content, '好的，我来帮你查一下。');
  });

  test('parses fenced ```json tool_calls wrapper and parameters alias', () => {
    const raw = '```json\n{"tool_calls": [{"name": "search_memo", "parameters": {"q": "乌龙茶"}}]}\n```';
    const res = toolParser.parseToolCalls(raw);
    assert.equal(res.calls.length, 1);
    assert.equal(res.calls[0].name, 'search_memo');
    assert.deepEqual(JSON.parse(res.calls[0].argumentsJson), { q: '乌龙茶' });
    assert.equal(res.content, '');
  });

  test('parses bare JSON array of tool calls', () => {
    const raw = '[{"name": "a", "arguments": {"x": 1}}, {"name": "b"}]';
    const res = toolParser.parseToolCalls(raw);
    assert.equal(res.calls.length, 2);
    assert.equal(res.calls[1].argumentsJson, '{}');
  });

  test('handles malformed JSON inside <tool_call> without throwing', () => {
    const raw = '<tool_call>{bad json</tool_call>';
    const res = toolParser.parseToolCalls(raw);
    assert.equal(res.calls.length, 0);
    assert.equal(res.content, raw);
  });

  test('maybeToolCallPrefix detects prefixes, unclosed think, and plain prose', () => {
    assert.equal(toolParser.maybeToolCallPrefix(''), true);
    assert.equal(toolParser.maybeToolCallPrefix('  <tool_c'), true);
    assert.equal(toolParser.maybeToolCallPrefix('<think>正在思考中'), true);
    assert.equal(toolParser.maybeToolCallPrefix('<think>ok</think>  <tool_call>'), true);
    assert.equal(toolParser.maybeToolCallPrefix('<think>ok</think> 今天天气很好'), false);
    assert.equal(toolParser.maybeToolCallPrefix('Hello world'), false);
    assert.equal(toolParser.maybeToolCallPrefix('```json'), true);
    assert.equal(toolParser.maybeToolCallPrefix('{'), true);
  });

  console.log('\n[MemoExtractor]');

  test('buildMemoExtractionPrompt includes transcript, few-shot, and JSON-only rule', () => {
    const prompt = memoExtractor.buildMemoExtractionPrompt('明天上午十点给王总发季度报告');
    assert.ok(prompt.includes('明天上午十点给王总发季度报告'));
    assert.ok(prompt.includes('"op":"propose"'));
    assert.ok(prompt.includes('JSON 数组'));
    assert.ok(prompt.includes('Example input:'));
  });

  test('parseMemoProposals parses clean Chinese JSON array', () => {
    const out = JSON.stringify([
      {
        op: 'propose',
        subject: '我',
        predicate: '待办',
        object: '明天上午10点给王总发季度报告',
        confidence: 0.91,
        sourceText: '明天上午十点给王总发季度报告',
      },
    ]);
    const res = memoExtractor.parseMemoProposals(out);
    assert.equal(res.length, 1);
    assert.equal(res[0].op, 'propose');
    assert.equal(res[0].subject, '我');
    assert.equal(res[0].predicate, '待办');
    assert.equal(res[0].object, '明天上午10点给王总发季度报告');
    assert.equal(res[0].confidence, 0.91);
    assert.equal(res[0].sourceText, '明天上午十点给王总发季度报告');
  });

  test('parseMemoProposals tolerates closed <think>, markdown fence, and surrounding prose', () => {
    const out =
      '<think>用户提到了两个事项，需要提取成 JSON。</think>\n' +
      '根据你的语音备忘，提取结果如下：\n' +
      '```json\n' +
      '[\n' +
      '  {"op": "insert", "subject": "张敏", "predicate": "偏好", "object": "无糖美式", "confidence": 1.8, "sourceText": "张敏喜欢喝无糖美式"},\n' +
      '  {"subject": "我", "predicate": "提醒", "object": "周五还信用卡", "confidence": -0.3, "source_text": "周五记得还信用卡"}\n' +
      ']\n' +
      '```\n' +
      '希望有帮助！';
    const res = memoExtractor.parseMemoProposals(out);
    assert.equal(res.length, 2);
    assert.equal(res[0].op, 'propose');
    assert.equal(res[0].confidence, 1);
    assert.equal(res[1].op, 'propose');
    assert.equal(res[1].confidence, 0);
    assert.equal(res[1].sourceText, '周五记得还信用卡');
  });

  test('parseMemoProposals tolerates unclosed <think> block', () => {
    const out =
      '<think>嗯，这条记录提到牙医预约...\n' +
      '[{"op":"propose","subject":"me","predicate":"appointment","object":"dentist Friday 10am","sourceText":"dentist Friday 10am"}]';
    const res = memoExtractor.parseMemoProposals(out);
    assert.equal(res.length, 1);
    assert.equal(res[0].subject, 'me');
    assert.equal(res[0].confidence, 0.5);
  });

  test('parseMemoProposals accepts {"proposals": [...]} and single object, drops invalid entries', () => {
    const wrapped = JSON.stringify({
      proposals: [
        { subject: 'Alice', predicate: 'lives_in', object: 'Beijing', confidence: '0.85', sourceText: 'Alice lives in Beijing' },
        { subject: '', predicate: 'bad', object: 'x' },
        { subject: 'MissingObject', predicate: 'p' },
        null,
        42,
      ],
    });
    const res1 = memoExtractor.parseMemoProposals(wrapped);
    assert.equal(res1.length, 1);
    assert.equal(res1[0].subject, 'Alice');
    assert.equal(res1[0].confidence, 0.85);
    assert.equal(res1[0].op, 'propose');

    const single = JSON.stringify({
      subject: '我',
      predicate: '买',
      object: '牛奶',
      sourceText: '买牛奶',
    });
    const res2 = memoExtractor.parseMemoProposals(single);
    assert.equal(res2.length, 1);
    assert.equal(res2[0].op, 'propose');
    assert.equal(res2[0].confidence, 0.5);
  });

  test('parseMemoProposals returns [] on garbage or malformed JSON and never throws', () => {
    assert.deepEqual(memoExtractor.parseMemoProposals(''), []);
    assert.deepEqual(memoExtractor.parseMemoProposals('   '), []);
    assert.deepEqual(memoExtractor.parseMemoProposals('抱歉，我无法理解这段语音。'), []);
    assert.deepEqual(memoExtractor.parseMemoProposals('<think>截断了没有输出'), []);
    assert.deepEqual(memoExtractor.parseMemoProposals('```json\n[{"subject": "a", "predicate": \n```'), []);
    assert.deepEqual(memoExtractor.parseMemoProposals('[]'), []);
  });

  console.log('\n[HttpFraming]');

  test('handles split TCP packets with multi-byte UTF-8 Chinese body', () => {
    const bodyObj = { model: 'minicpm5-2b', messages: [{ role: 'user', content: '你好世界，测试分包🚀' }] };
    const bodyStr = JSON.stringify(bodyObj);
    const bodyBytes = new TextEncoder().encode(bodyStr);
    // Byte length is strictly greater than JS string length for UTF-8 Chinese + emoji.
    assert.ok(bodyBytes.byteLength > bodyStr.length);
    const rawReq =
      `POST /v1/chat/completions?foo=bar HTTP/1.1\r\n` +
      `Host: 127.0.0.1:4530\r\n` +
      `Content-Type: application/json\r\n` +
      `Content-Length: ${bodyBytes.byteLength}\r\n\r\n` +
      bodyStr;
    const rawBytes = new TextEncoder().encode(rawReq);

    // Feed 3 bytes at a time so both header CRLF and multi-byte UTF-8 chars are split.
    let acc = new Uint8Array(0);
    let result = null;
    for (let i = 0; i < rawBytes.length; i += 3) {
      acc = httpFraming.concatBytes(acc, rawBytes.subarray(i, Math.min(i + 3, rawBytes.length)));
      result = httpFraming.tryParseHttpRequest(acc);
      if (i + 3 < rawBytes.length) {
        assert.equal(result.state, 'incomplete');
      }
    }
    assert.equal(result.state, 'ready');
    assert.equal(result.method, 'POST');
    assert.equal(result.path, '/v1/chat/completions');
    const decoded = new TextDecoder('utf-8').decode(result.bodyBytes);
    assert.deepEqual(JSON.parse(decoded), bodyObj);
  });

  test('decodes Transfer-Encoding: chunked across split packets', () => {
    const part1 = '{"messages":[{"role":"user","content":"你好';
    const part2 = '世界"}]}';
    const b1 = new TextEncoder().encode(part1);
    const b2 = new TextEncoder().encode(part2);
    const raw =
      `POST /v1/chat/completions HTTP/1.1\r\n` +
      `Host: 127.0.0.1:4530\r\n` +
      `Transfer-Encoding: chunked\r\n\r\n` +
      `${b1.byteLength.toString(16)};ext=1\r\n${part1}\r\n` +
      `${b2.byteLength.toString(16)}\r\n${part2}\r\n` +
      `0\r\nX-Trailer: ok\r\n\r\n`;
    const rawBytes = new TextEncoder().encode(raw);
    let acc = new Uint8Array(0);
    let res = null;
    for (let i = 0; i < rawBytes.length; i += 5) {
      acc = httpFraming.concatBytes(acc, rawBytes.subarray(i, Math.min(i + 5, rawBytes.length)));
      res = httpFraming.tryParseHttpRequest(acc);
    }
    assert.equal(res.state, 'ready');
    const decoded = new TextDecoder('utf-8').decode(res.bodyBytes);
    assert.equal(decoded, part1 + part2);
  });

  test('rejects oversized headers (431), oversized body (413), bad Content-Length (400), and unknown TE (501)', () => {
    const bigHeader = new TextEncoder().encode('GET /health HTTP/1.1\r\nX-Pad: ' + 'a'.repeat(200));
    const r431 = httpFraming.tryParseHttpRequest(bigHeader, 64, 1024);
    assert.equal(r431.state, 'error');
    assert.equal(r431.status, 431);

    const bigBody = new TextEncoder().encode('POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 2048\r\n\r\n');
    const r413 = httpFraming.tryParseHttpRequest(bigBody, 1024, 1024);
    assert.equal(r413.state, 'error');
    assert.equal(r413.status, 413);

    const badCl = new TextEncoder().encode('POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 12abc\r\n\r\n');
    const r400 = httpFraming.tryParseHttpRequest(badCl);
    assert.equal(r400.state, 'error');
    assert.equal(r400.status, 400);

    const badTe = new TextEncoder().encode('POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n');
    const r501 = httpFraming.tryParseHttpRequest(badTe);
    assert.equal(r501.state, 'error');
    assert.equal(r501.status, 501);
  });

  console.log(`\nResult: ${passed} passed, ${failed} failed`);
  if (failed > 0) {
    process.exitCode = 1;
  }
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}
