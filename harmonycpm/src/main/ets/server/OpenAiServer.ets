// Minimal OpenAI-compatible HTTP server on the loopback interface.
//
// Listens ONLY on 127.0.0.1:4530 (4530 is reserved for harmonyCPM; 4517 is the
// HarmonyGo dsh bridge and 4518-4521 belong to HarmonyGo HostBridge).
// Uses the same @kit.NetworkKit TCPSocketServer pattern as HarmonyGo's
// HostBridge / JournalLoopback, but speaks real HTTP/1.1 framing (request
// line + headers + Content-Length body), not newline-delimited JSON.
//
//   GET  /v1/models            -> list of the loaded local model
//   GET  /health               -> {"status":"ok", ...}
//   POST /v1/chat/completions  -> chat completion, or SSE stream when
//                                 "stream": true
//
// Generation is serialized: the native engine is single-stream.

import { socket } from '@kit.NetworkKit';
import { util } from '@kit.ArkTS';
import hilog from '@ohos.hilog';
import { LlamaEngine, DEFAULT_PREDICT_LENGTH, TokenChunk } from '../engine/LlamaEngine';
import { ChatMessage, ToolFunctionDef, FlattenPlan, flattenMessages } from './ChatTemplateFlattener';
import { ParsedToolCall, ToolParseResult, parseToolCalls, maybeToolCallPrefix } from './ToolCallParser';

const DOMAIN = 0x0001;
const TAG = 'CpmOpenAiServer';

export const CPM_SERVER_HOST: string = '127.0.0.1';
export const CPM_SERVER_PORT: number = 4530;

const MAX_HEADER_BYTES = 32 * 1024;
const MAX_BODY_BYTES = 16 * 1024 * 1024;
const READ_TIMEOUT_MS = 30000;

interface HttpRequest {
  method: string;
  path: string;
  headers: Map<string, string>;
  body: string;
}

interface HttpReply {
  status: number;
  contentType: string;
  body: string;
}

interface ChatParams {
  messages: ChatMessage[];
  tools: ToolFunctionDef[];
  stream: boolean;
  maxTokens: number;
  model: string;
}

function utf8Decode(bytes: Uint8Array): string {
  return util.TextDecoder.create('utf-8', { ignoreBOM: true }).decodeToString(bytes);
}

function utf8Encode(s: string): Uint8Array {
  return new util.TextEncoder().encodeInto(s);
}

function concat(a: Uint8Array, b: Uint8Array): Uint8Array {
  const out = new Uint8Array(a.length + b.length);
  out.set(a, 0);
  out.set(b, a.length);
  return out;
}

function indexOfHeaderEnd(buf: Uint8Array): number {
  for (let i = 0; i + 3 < buf.length; i++) {
    if (buf[i] === 13 && buf[i + 1] === 10 && buf[i + 2] === 13 && buf[i + 3] === 10) {
      return i;
    }
  }
  return -1;
}

function reasonPhrase(status: number): string {
  switch (status) {
    case 200: return 'OK';
    case 400: return 'Bad Request';
    case 404: return 'Not Found';
    case 405: return 'Method Not Allowed';
    case 413: return 'Payload Too Large';
    case 503: return 'Service Unavailable';
    default: return 'Internal Server Error';
  }
}

function errorJson(message: string, type: string): string {
  const e: Record<string, Object> = {};
  const inner: Record<string, string | null> = { 'message': message, 'type': type, 'param': null, 'code': null };
  e['error'] = inner;
  return JSON.stringify(e);
}

function contentToText(c: Object | undefined): string {
  if (c === undefined || c === null) {
    return '';
  }
  if (typeof c === 'string') {
    return c as string;
  }
  if (Array.isArray(c)) {
    // Multimodal content parts: keep text parts only (images are not
    // forwarded through the HTTP layer yet).
    const parts: string[] = [];
    for (const p of c as Object[]) {
      if (p !== null && typeof p === 'object') {
        const rec = p as Record<string, Object>;
        if (rec['type'] === 'text' && typeof rec['text'] === 'string') {
          parts.push(rec['text'] as string);
        }
      }
    }
    return parts.join('\n');
  }
  return '';
}

function parseChatParams(body: string, defaultModel: string): ChatParams {
  const root = JSON.parse(body) as Record<string, Object>;
  if (root === null || typeof root !== 'object' || !Array.isArray(root['messages'])) {
    throw new Error("'messages' must be an array");
  }
  const messages: ChatMessage[] = [];
  for (const raw of root['messages'] as Object[]) {
    if (raw === null || typeof raw !== 'object') {
      continue;
    }
    const rec = raw as Record<string, Object>;
    const role = typeof rec['role'] === 'string' ? rec['role'] as string : 'user';
    let content = contentToText(rec['content']);
    // Assistant messages that only carried tool_calls are replayed as the
    // equivalent tool-call text so the model sees what it previously did.
    if (role === 'assistant' && Array.isArray(rec['tool_calls'])) {
      const blocks: string[] = [];
      for (const tc of rec['tool_calls'] as Object[]) {
        if (tc === null || typeof tc !== 'object') {
          continue;
        }
        const t = tc as Record<string, Object>;
        const fn = t['function'] as Record<string, Object> | undefined;
        if (fn === undefined) {
          continue;
        }
        const name = typeof fn['name'] === 'string' ? fn['name'] as string : '';
        let args = '{}';
        if (typeof fn['arguments'] === 'string') {
          args = fn['arguments'] as string;
        } else if (fn['arguments'] !== undefined) {
          args = JSON.stringify(fn['arguments']);
        }
        blocks.push(`<tool_call>\n{"name": ${JSON.stringify(name)}, "arguments": ${args}}\n</tool_call>`);
      }
      if (blocks.length > 0) {
        content = content.length > 0 ? `${content}\n${blocks.join('\n')}` : blocks.join('\n');
      }
    }
    const m: ChatMessage = {
      role: role,
      content: content,
      toolCallId: typeof rec['tool_call_id'] === 'string' ? rec['tool_call_id'] as string : '',
    };
    messages.push(m);
  }
  const tools: ToolFunctionDef[] = [];
  if (Array.isArray(root['tools'])) {
    for (const raw of root['tools'] as Object[]) {
      if (raw === null || typeof raw !== 'object') {
        continue;
      }
      const t = raw as Record<string, Object>;
      const fn = (t['function'] !== undefined ? t['function'] : t) as Record<string, Object>;
      if (typeof fn['name'] !== 'string') {
        continue;
      }
      const def: ToolFunctionDef = {
        name: fn['name'] as string,
        description: typeof fn['description'] === 'string' ? fn['description'] as string : '',
        parametersJson: fn['parameters'] !== undefined ? JSON.stringify(fn['parameters']) : '',
      };
      tools.push(def);
    }
  }
  let maxTokens = DEFAULT_PREDICT_LENGTH;
  const mt = root['max_tokens'] !== undefined ? root['max_tokens'] : root['max_completion_tokens'];
  if (typeof mt === 'number' && (mt as number) > 0) {
    maxTokens = Math.floor(mt as number);
  }
  const params: ChatParams = {
    messages: messages,
    tools: tools,
    stream: root['stream'] === true,
    maxTokens: maxTokens,
    model: typeof root['model'] === 'string' ? root['model'] as string : defaultModel,
  };
  return params;
}


interface ModelEntry { id: string; object: string; created: number; owned_by: string; }
interface ModelsResponse { object: string; data: ModelEntry[]; }
interface ChunkChoice { index: number; delta: Record<string, Object>; finish_reason: string | null; }
interface ChunkResponse { id: string; object: string; created: number; model: string; choices: ChunkChoice[]; }
interface FunctionCallJson { name: string; arguments: string; }
interface ToolCallDelta { index: number; id: string; type: string; function: FunctionCallJson; }
interface ToolCallJson { id: string; type: string; function: FunctionCallJson; }
interface CompletionChoice { index: number; message: Record<string, Object | null>; finish_reason: string; }
interface UsageJson { prompt_tokens: number; completion_tokens: number; total_tokens: number; }
interface CompletionResponse {
  id: string; object: string; created: number; model: string; choices: CompletionChoice[]; usage: UsageJson;
}

class HttpConn {
  readonly conn: socket.TCPSocketConnection;
  private buf: Uint8Array = new Uint8Array(0);
  private dispatched: boolean = false;
  closed: boolean = false;
  private timer: number = -1;
  private readonly owner: OpenAiServer;

  constructor(conn: socket.TCPSocketConnection, owner: OpenAiServer) {
    this.conn = conn;
    this.owner = owner;
  }

  open(): void {
    this.timer = setTimeout(() => { void this.close(); }, READ_TIMEOUT_MS);
    this.conn.on('close', () => { this.closed = true; });
    this.conn.on('error', () => { void this.close(); });
    this.conn.on('message', (info: socket.SocketMessageInfo) => { this.receive(info); });
    void this.checkPeer();
  }

  private async checkPeer(): Promise<void> {
    try {
      const remote = await this.conn.getRemoteAddress();
      const local = await this.conn.getLocalAddress();
      if (remote.address !== CPM_SERVER_HOST || local.address !== CPM_SERVER_HOST) {
        hilog.warn(DOMAIN, TAG, 'rejecting non-loopback peer');
        await this.close();
      }
    } catch (e) {
      await this.close();
    }
  }

  private receive(info: socket.SocketMessageInfo): void {
    if (this.dispatched || this.closed) {
      return;
    }
    this.buf = concat(this.buf, new Uint8Array(info.message));
    const headerEnd = indexOfHeaderEnd(this.buf);
    if (headerEnd < 0) {
      if (this.buf.length > MAX_HEADER_BYTES) {
        void this.replyError(431, 'headers too large');
      }
      return;
    }
    const head = utf8Decode(this.buf.subarray(0, headerEnd));
    const lines = head.split('\r\n');
    const reqLine = lines[0].split(' ');
    if (reqLine.length < 2) {
      void this.replyError(400, 'bad request line');
      return;
    }
    const headers = new Map<string, string>();
    for (let i = 1; i < lines.length; i++) {
      const idx = lines[i].indexOf(':');
      if (idx > 0) {
        headers.set(lines[i].substring(0, idx).trim().toLowerCase(), lines[i].substring(idx + 1).trim());
      }
    }
    if ((headers.get('transfer-encoding') ?? '').toLowerCase().includes('chunked')) {
      void this.replyError(400, 'chunked request bodies are not supported; send Content-Length');
      return;
    }
    const lenStr = headers.get('content-length');
    const contentLength = lenStr !== undefined ? parseInt(lenStr, 10) : 0;
    if (isNaN(contentLength) || contentLength < 0) {
      void this.replyError(400, 'bad Content-Length');
      return;
    }
    if (contentLength > MAX_BODY_BYTES) {
      void this.replyError(413, 'body too large');
      return;
    }
    const bodyStart = headerEnd + 4;
    if (this.buf.length - bodyStart < contentLength) {
      return;
    }
    this.dispatched = true;
    clearTimeout(this.timer);
    const req: HttpRequest = {
      method: reqLine[0].toUpperCase(),
      path: reqLine[1].split('?')[0],
      headers: headers,
      body: utf8Decode(this.buf.subarray(bodyStart, bodyStart + contentLength)),
    };
    void this.owner.handle(this, req);
  }

  private async replyError(status: number, msg: string): Promise<void> {
    this.dispatched = true;
    const r: HttpReply = { status: status, contentType: 'application/json', body: errorJson(msg, 'invalid_request_error') };
    await this.reply(r);
  }

  async sendRaw(s: string): Promise<boolean> {
    if (this.closed) {
      return false;
    }
    try {
      const data = utf8Encode(s);
      await this.conn.send({ data: data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer });
      return true;
    } catch (e) {
      this.closed = true;
      return false;
    }
  }

  async reply(r: HttpReply): Promise<void> {
    const bytes = utf8Encode(r.body).length;
    const head = `HTTP/1.1 ${r.status} ${reasonPhrase(r.status)}\r\n` +
      `Content-Type: ${r.contentType}; charset=utf-8\r\n` +
      `Content-Length: ${bytes}\r\n` +
      'Access-Control-Allow-Origin: *\r\n' +
      'Connection: close\r\n\r\n';
    await this.sendRaw(head + r.body);
    await this.close();
  }

  async startSse(): Promise<boolean> {
    return this.sendRaw('HTTP/1.1 200 OK\r\n' +
      'Content-Type: text/event-stream; charset=utf-8\r\n' +
      'Cache-Control: no-cache\r\n' +
      'Access-Control-Allow-Origin: *\r\n' +
      'Connection: close\r\n\r\n');
  }

  async close(): Promise<void> {
    if (this.closed) {
      return;
    }
    this.closed = true;
    clearTimeout(this.timer);
    try { this.conn.off('message'); } catch (e) { }
    try { await this.conn.close(); } catch (e) { }
  }
}

export class OpenAiServer {
  private server: socket.TCPSocketServer | null = null;
  private readonly engine: LlamaEngine;
  private modelId: string = 'local-model';
  private modelReady: () => boolean = (): boolean => true;
  private committed: ChatMessage[] | null = null;
  private queue: Promise<void> = Promise.resolve();
  readonly port: number;

  constructor(engine: LlamaEngine, port: number = CPM_SERVER_PORT) {
    this.engine = engine;
    this.port = port;
  }

  setModelId(id: string): void {
    this.modelId = id;
    this.committed = null;
  }

  /** Lets the host report whether a model is loaded; requests get 503 otherwise. */
  setReadyCheck(fn: () => boolean): void {
    this.modelReady = fn;
  }

  isRunning(): boolean {
    return this.server !== null;
  }

  async start(): Promise<void> {
    if (this.server !== null) {
      return;
    }
    const server = socket.constructTCPSocketServerInstance();
    await server.listen({ address: CPM_SERVER_HOST, port: this.port, family: 1 });
    const local = await server.getLocalAddress();
    if (local.address !== CPM_SERVER_HOST || local.port !== this.port) {
      try { await server.close(); } catch (e) { }
      throw new Error(`could not bind ${CPM_SERVER_HOST}:${this.port}`);
    }
    server.on('connect', (conn: socket.TCPSocketConnection) => {
      new HttpConn(conn, this).open();
    });
    server.on('error', (e: Error) => {
      hilog.error(DOMAIN, TAG, 'server error: %{public}s', `${e}`);
    });
    this.server = server;
    hilog.info(DOMAIN, TAG, 'listening on %{public}s:%{public}d', CPM_SERVER_HOST, this.port);
  }

  async stop(): Promise<void> {
    const s = this.server;
    this.server = null;
    if (s !== null) {
      try { s.off('connect'); } catch (e) { }
      try { await s.close(); } catch (e) { }
    }
  }

  private enqueue(fn: () => Promise<void>): Promise<void> {
    const run = this.queue.then(fn);
    this.queue = run.catch((e: Object) => {
      hilog.error(DOMAIN, TAG, 'request failed: %{public}s', `${e}`);
    });
    return run;
  }

  async handle(c: HttpConn, req: HttpRequest): Promise<void> {
    try {
      if (req.method === 'OPTIONS') {
        await c.reply({ status: 200, contentType: 'text/plain', body: '' });
        return;
      }
      if (req.path === '/health' || req.path === '/') {
        await c.reply({ status: 200, contentType: 'application/json',
          body: JSON.stringify({ status: 'ok', model: this.modelId, ready: this.modelReady() }) });
        return;
      }
      if (req.path === '/v1/models' || req.path === '/models') {
        if (req.method !== 'GET') {
          await c.reply({ status: 405, contentType: 'application/json', body: errorJson('use GET', 'invalid_request_error') });
          return;
        }
        await c.reply({ status: 200, contentType: 'application/json', body: this.modelsJson() });
        return;
      }
      if (req.path === '/v1/chat/completions' || req.path === '/chat/completions') {
        if (req.method !== 'POST') {
          await c.reply({ status: 405, contentType: 'application/json', body: errorJson('use POST', 'invalid_request_error') });
          return;
        }
        await this.enqueue(() => this.chat(c, req));
        return;
      }
      await c.reply({ status: 404, contentType: 'application/json', body: errorJson(`unknown path ${req.path}`, 'invalid_request_error') });
    } catch (e) {
      await c.reply({ status: 500, contentType: 'application/json', body: errorJson(`${e}`, 'server_error') });
    }
  }

  private modelsJson(): string {
    const entry: ModelEntry = {
      id: this.modelId, object: 'model', created: Math.floor(Date.now() / 1000), owned_by: 'harmonycpm',
    };
    const resp: ModelsResponse = { object: 'list', data: [entry] };
    return JSON.stringify(resp);
  }

  private chunkJson(id: string, created: number, delta: Record<string, Object>, finish: string | null): string {
    const choice: ChunkChoice = { index: 0, delta: delta, finish_reason: finish };
    const resp: ChunkResponse = {
      id: id, object: 'chat.completion.chunk', created: created, model: this.modelId, choices: [choice],
    };
    return JSON.stringify(resp);
  }

  private async chat(c: HttpConn, req: HttpRequest): Promise<void> {
    let params: ChatParams;
    try {
      params = parseChatParams(req.body, this.modelId);
    } catch (e) {
      await c.reply({ status: 400, contentType: 'application/json', body: errorJson(`invalid request: ${e}`, 'invalid_request_error') });
      return;
    }
    if (!this.modelReady() || this.engine.getState().name !== 'ModelReady') {
      await c.reply({ status: 503, contentType: 'application/json',
        body: errorJson(`no local model loaded (engine state ${this.engine.getState().name})`, 'model_not_loaded') });
      return;
    }
    const plan: FlattenPlan = flattenMessages(params.messages, params.tools, this.committed);
    const id = `chatcmpl-${Date.now().toString(36)}`;
    const created = Math.floor(Date.now() / 1000);
    const wantTools = params.tools.length > 0;
    let sseStarted = false;
    let streamed = '';
    let held = wantTools; // hold streaming until we know it is not a tool call

    try {
      if (plan.rebuild) {
        await this.engine.clearContext();
        if (plan.systemPrompt.length > 0) {
          await this.engine.setSystemPrompt(plan.systemPrompt);
        }
      }
      this.committed = null;
      if (params.stream) {
        sseStarted = await c.startSse();
        const d: Record<string, Object> = { 'role': 'assistant', 'content': '' };
        await c.sendRaw(`data: ${this.chunkJson(id, created, d, null)}\n\n`);
      }
      let output = '';
      const stream = this.engine.sendUserPrompt(plan.userPrompt, params.maxTokens);
      while (true) {
        const chunk: TokenChunk = await stream.next();
        if (chunk.done) {
          break;
        }
        output += chunk.value;
        if (params.stream && !c.closed) {
          if (held && !maybeToolCallPrefix(output)) {
            held = false;
          }
          if (!held) {
            const pending = output.substring(streamed.length);
            if (pending.length > 0) {
              streamed = output;
              const d: Record<string, Object> = { 'content': pending };
              await c.sendRaw(`data: ${this.chunkJson(id, created, d, null)}\n\n`);
            }
          }
        }
        if (c.closed && params.stream) {
          this.engine.cancelGeneration();
        }
      }
      if (c.closed && params.stream) {
        return;
      }
      const parsed: ToolParseResult = wantTools ? parseToolCalls(output) : { calls: [], content: output };
      const calls: ParsedToolCall[] = parsed.calls;
      const finish = calls.length > 0 ? 'tool_calls' : 'stop';

      // Remember the conversation including our reply, so the next request
      // that extends it can continue in the existing KV cache.
      const reply: ChatMessage = { role: 'assistant', content: output, toolCallId: '' };
      this.committed = plan.committed.concat([reply]);

      if (params.stream) {
        if (calls.length > 0) {
          const tcList: ToolCallDelta[] = [];
          for (let i = 0; i < calls.length; i++) {
            const fn: FunctionCallJson = { name: calls[i].name, arguments: calls[i].argumentsJson };
            const tc: ToolCallDelta = { index: i, id: calls[i].id, type: 'function', function: fn };
            tcList.push(tc);
          }
          const d: Record<string, Object> = { 'tool_calls': tcList };
          await c.sendRaw(`data: ${this.chunkJson(id, created, d, null)}\n\n`);
        } else if (held) {
          const d: Record<string, Object> = { 'content': output };
          await c.sendRaw(`data: ${this.chunkJson(id, created, d, null)}\n\n`);
        }
        const empty: Record<string, Object> = {};
        await c.sendRaw(`data: ${this.chunkJson(id, created, empty, finish)}\n\n`);
        await c.sendRaw('data: [DONE]\n\n');
        await c.close();
        return;
      }

      const message: Record<string, Object | null> = { 'role': 'assistant' };
      if (calls.length > 0) {
        const tcList: ToolCallJson[] = [];
        for (const pc of calls) {
          const fn: FunctionCallJson = { name: pc.name, arguments: pc.argumentsJson };
          const tc: ToolCallJson = { id: pc.id, type: 'function', function: fn };
          tcList.push(tc);
        }
        message['content'] = parsed.content.length > 0 ? parsed.content : null;
        message['tool_calls'] = tcList;
      } else {
        message['content'] = output;
      }
      const choice: CompletionChoice = { index: 0, message: message, finish_reason: finish };
      const usage: UsageJson = { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 };
      const resp: CompletionResponse = {
        id: id, object: 'chat.completion', created: created, model: this.modelId, choices: [choice], usage: usage,
      };
      const body = JSON.stringify(resp);
      await c.reply({ status: 200, contentType: 'application/json', body: body });
    } catch (e) {
      this.committed = null;
      if (sseStarted) {
        await c.sendRaw(`data: ${errorJson(`${e}`, 'server_error')}\n\n`);
        await c.sendRaw('data: [DONE]\n\n');
        await c.close();
      } else {
        await c.reply({ status: 500, contentType: 'application/json', body: errorJson(`${e}`, 'server_error') });
      }
    }
  }
}
