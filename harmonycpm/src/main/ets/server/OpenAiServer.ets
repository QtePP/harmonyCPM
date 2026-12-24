// Minimal OpenAI-compatible HTTP server on the loopback interface.
//
// Listens ONLY on 127.0.0.1:4530 (4530 is reserved for harmonyCPM; 4517 is the
// HarmonyGo dsh bridge and 4518-4521 belong to HarmonyGo HostBridge).
// Uses the same @kit.NetworkKit TCPSocketServer pattern as HarmonyGo's
// HostBridge / JournalLoopback, speaking HTTP/1.1 framing (request line +
// headers + byte-accurate Content-Length or Transfer-Encoding: chunked).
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
import {
  DEFAULT_MAX_HEADER_BYTES,
  DEFAULT_MAX_BODY_BYTES,
  HttpFrameResult,
  concatBytes,
  tryParseHttpRequest,
} from './HttpFraming';

const DOMAIN = 0x0001;
const TAG = 'CpmOpenAiServer';

export const CPM_SERVER_HOST: string = '127.0.0.1';
export const CPM_SERVER_PORT: number = 4530;

const READ_TIMEOUT_MS: number = 30000;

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
  extraHeaders?: string[];
}

interface ChatParams {
  messages: ChatMessage[];
  tools: ToolFunctionDef[];
  stream: boolean;
  maxTokens: number;
  model: string;
}

interface HealthResponse {
  status: string;
  model: string;
  ready: boolean;
}

interface ErrorDetail {
  message: string;
  type: string;
  param: string | null;
  code: string | null;
}

interface ErrorEnvelope {
  error: ErrorDetail;
}

function utf8Decode(bytes: Uint8Array): string {
  if (bytes.length === 0) {
    return '';
  }
  return util.TextDecoder.create('utf-8', { ignoreBOM: true }).decodeToString(bytes);
}

function utf8Encode(s: string): Uint8Array {
  if (s.length === 0) {
    return new Uint8Array(0);
  }
  return new util.TextEncoder().encodeInto(s);
}

function reasonPhrase(status: number): string {
  switch (status) {
    case 200: return 'OK';
    case 204: return 'No Content';
    case 400: return 'Bad Request';
    case 404: return 'Not Found';
    case 405: return 'Method Not Allowed';
    case 413: return 'Payload Too Large';
    case 431: return 'Request Header Fields Too Large';
    case 501: return 'Not Implemented';
    case 503: return 'Service Unavailable';
    default: return 'Internal Server Error';
  }
}

function errorJson(message: string, type: string): string {
  const detail: ErrorDetail = {
    message: message,
    type: type,
    param: null,
    code: null,
  };
  const env: ErrorEnvelope = { error: detail };
  return JSON.stringify(env);
}

function contentToText(c: Object | null | undefined): string {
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
      if (p !== null && p !== undefined && typeof p === 'object') {
        const rec = p as Record<string, Object | null | undefined>;
        if (rec['type'] === 'text' && typeof rec['text'] === 'string') {
          parts.push(rec['text'] as string);
        }
      }
    }
    return parts.join('\n');
  }
  return '';
}

function serializeToolArgs(rawArgs: Object | null | undefined): string {
  if (typeof rawArgs === 'string') {
    const trimmed = (rawArgs as string).trim();
    if (trimmed.length === 0) {
      return '{}';
    }
    try {
      JSON.parse(trimmed);
      return trimmed;
    } catch (e) {
      return JSON.stringify(trimmed);
    }
  }
  if (rawArgs !== undefined && rawArgs !== null) {
    try {
      const s = JSON.stringify(rawArgs);
      return s !== undefined ? s : '{}';
    } catch (e) {
      return '{}';
    }
  }
  return '{}';
}

function parseChatParams(body: string, defaultModel: string): ChatParams {
  if (body.trim().length === 0) {
    throw new Error('empty request body');
  }
  const parsed: Object | null = JSON.parse(body) as Object | null;
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('request body must be a JSON object');
  }
  const root = parsed as Record<string, Object | null | undefined>;
  const rawMessages = root['messages'];
  if (!Array.isArray(rawMessages) || (rawMessages as Object[]).length === 0) {
    throw new Error("'messages' must be a non-empty array");
  }
  const messages: ChatMessage[] = [];
  for (const raw of rawMessages as Object[]) {
    if (raw === null || raw === undefined || typeof raw !== 'object' || Array.isArray(raw)) {
      continue;
    }
    const rec = raw as Record<string, Object | null | undefined>;
    const role = typeof rec['role'] === 'string' ? rec['role'] as string : 'user';
    let content = contentToText(rec['content']);
    // Assistant messages that only carried tool_calls are replayed as the
    // equivalent tool-call text so the model sees what it previously did.
    if (role === 'assistant' && Array.isArray(rec['tool_calls'])) {
      const blocks: string[] = [];
      for (const tc of rec['tool_calls'] as Object[]) {
        if (tc === null || tc === undefined || typeof tc !== 'object') {
          continue;
        }
        const t = tc as Record<string, Object | null | undefined>;
        const fnRaw = t['function'];
        if (fnRaw === undefined || fnRaw === null || typeof fnRaw !== 'object') {
          continue;
        }
        const fn = fnRaw as Record<string, Object | null | undefined>;
        const name = typeof fn['name'] === 'string' ? fn['name'] as string : '';
        const args = serializeToolArgs(fn['arguments']);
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
  if (messages.length === 0) {
    throw new Error("'messages' must contain at least one valid message object");
  }

  const tools: ToolFunctionDef[] = [];
  if (Array.isArray(root['tools'])) {
    for (const raw of root['tools'] as Object[]) {
      if (raw === null || raw === undefined || typeof raw !== 'object') {
        continue;
      }
      const t = raw as Record<string, Object | null | undefined>;
      const fnCandidate = t['function'] !== undefined && t['function'] !== null && typeof t['function'] === 'object'
        ? t['function']
        : t;
      const fn = fnCandidate as Record<string, Object | null | undefined>;
      if (typeof fn['name'] !== 'string' || (fn['name'] as string).length === 0) {
        continue;
      }
      const def: ToolFunctionDef = {
        name: fn['name'] as string,
        description: typeof fn['description'] === 'string' ? fn['description'] as string : '',
        parametersJson: fn['parameters'] !== undefined && fn['parameters'] !== null
          ? JSON.stringify(fn['parameters'])
          : '',
      };
      tools.push(def);
    }
  }
  let maxTokens = DEFAULT_PREDICT_LENGTH;
  const mt = root['max_tokens'] !== undefined && root['max_tokens'] !== null
    ? root['max_tokens']
    : root['max_completion_tokens'];
  if (typeof mt === 'number' && Number.isFinite(mt as number) && (mt as number) > 0) {
    maxTokens = Math.floor(mt as number);
  }
  const params: ChatParams = {
    messages: messages,
    tools: tools,
    stream: root['stream'] === true,
    maxTokens: maxTokens,
    model: typeof root['model'] === 'string' && (root['model'] as string).length > 0
      ? root['model'] as string
      : defaultModel,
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
    this.owner.trackConn(this);
    this.timer = setTimeout(() => { void this.close(); }, READ_TIMEOUT_MS);
    this.conn.on('close', () => {
      this.closed = true;
      clearTimeout(this.timer);
      this.owner.untrackConn(this);
    });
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
    try {
      this.buf = concatBytes(this.buf, new Uint8Array(info.message));
      const framed: HttpFrameResult = tryParseHttpRequest(
        this.buf,
        DEFAULT_MAX_HEADER_BYTES,
        DEFAULT_MAX_BODY_BYTES,
      );
      if (framed.state === 'incomplete') {
        return;
      }
      this.dispatched = true;
      clearTimeout(this.timer);
      if (framed.state === 'error') {
        this.buf = new Uint8Array(0);
        void this.replyError(framed.status, framed.errorMessage);
        return;
      }
      // Decode the full body bytes once complete so multi-byte UTF-8 sequences
      // split across TCP packets are decoded intact.
      const bodyStr = utf8Decode(framed.bodyBytes);
      this.buf = new Uint8Array(0);
      const req: HttpRequest = {
        method: framed.method,
        path: framed.path,
        headers: framed.headers,
        body: bodyStr,
      };
      void this.owner.handle(this, req);
    } catch (e) {
      this.dispatched = true;
      clearTimeout(this.timer);
      this.buf = new Uint8Array(0);
      void this.replyError(400, `malformed HTTP request: ${e}`);
    }
  }

  private async replyError(status: number, msg: string): Promise<void> {
    this.dispatched = true;
    const r: HttpReply = {
      status: status,
      contentType: 'application/json',
      body: errorJson(msg, 'invalid_request_error'),
    };
    await this.reply(r);
  }

  async sendBytes(data: Uint8Array): Promise<boolean> {
    if (this.closed) {
      return false;
    }
    try {
      const ab = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength) as ArrayBuffer;
      await this.conn.send({ data: ab });
      return true;
    } catch (e) {
      this.closed = true;
      return false;
    }
  }

  async sendRaw(s: string): Promise<boolean> {
    if (this.closed) {
      return false;
    }
    return this.sendBytes(utf8Encode(s));
  }

  async reply(r: HttpReply): Promise<void> {
    const bodyBytes = utf8Encode(r.body);
    let head = `HTTP/1.1 ${r.status} ${reasonPhrase(r.status)}\r\n` +
      `Content-Type: ${r.contentType}; charset=utf-8\r\n` +
      `Content-Length: ${bodyBytes.byteLength}\r\n` +
      'Access-Control-Allow-Origin: *\r\n' +
      'Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n' +
      'Access-Control-Allow-Headers: Content-Type, Authorization\r\n';
    if (r.extraHeaders !== undefined) {
      for (const h of r.extraHeaders) {
        head += `${h}\r\n`;
      }
    }
    head += 'Connection: close\r\n\r\n';
    const headBytes = utf8Encode(head);
    const payload = concatBytes(headBytes, bodyBytes);
    await this.sendBytes(payload);
    await this.close();
  }

  async startSse(): Promise<boolean> {
    return this.sendRaw('HTTP/1.1 200 OK\r\n' +
      'Content-Type: text/event-stream; charset=utf-8\r\n' +
      'Cache-Control: no-cache\r\n' +
      'X-Accel-Buffering: no\r\n' +
      'Access-Control-Allow-Origin: *\r\n' +
      'Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n' +
      'Access-Control-Allow-Headers: Content-Type, Authorization\r\n' +
      'Connection: close\r\n\r\n');
  }

  async close(): Promise<void> {
    if (this.closed) {
      return;
    }
    this.closed = true;
    clearTimeout(this.timer);
    this.owner.untrackConn(this);
    try { this.conn.off('message'); } catch (e) { }
    try { this.conn.off('close'); } catch (e) { }
    try { this.conn.off('error'); } catch (e) { }
    try { await this.conn.close(); } catch (e) { }
  }
}

export class OpenAiServer {
  private server: socket.TCPSocketServer | null = null;
  private readonly engine: LlamaEngine;
  private modelId: string = 'local-model';
  private modelReady: () => boolean = (): boolean => true;
  private committed: ChatMessage[] | null = null;
  private committedSystemPrompt: string = '';
  private queue: Promise<void> = Promise.resolve();
  private activeConns: Set<HttpConn> = new Set<HttpConn>();
  readonly port: number;

  constructor(engine: LlamaEngine, port: number = CPM_SERVER_PORT) {
    this.engine = engine;
    this.port = port;
  }

  trackConn(c: HttpConn): void {
    this.activeConns.add(c);
  }

  untrackConn(c: HttpConn): void {
    this.activeConns.delete(c);
  }

  setModelId(id: string): void {
    this.modelId = id;
    this.committed = null;
    this.committedSystemPrompt = '';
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
      try {
        new HttpConn(conn, this).open();
      } catch (e) {
        hilog.error(DOMAIN, TAG, 'accept failed: %{public}s', `${e}`);
      }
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
    const conns: HttpConn[] = Array.from(this.activeConns);
    this.activeConns.clear();
    for (const c of conns) {
      try { await c.close(); } catch (e) { }
    }
    if (s !== null) {
      try { s.off('connect'); } catch (e) { }
      try { s.off('error'); } catch (e) { }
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
        const preflight: HttpReply = {
          status: 204,
          contentType: 'text/plain',
          body: '',
          extraHeaders: ['Access-Control-Max-Age: 86400'],
        };
        await c.reply(preflight);
        return;
      }
      if (req.path === '/health' || req.path === '/') {
        if (req.method !== 'GET') {
          const r: HttpReply = {
            status: 405,
            contentType: 'application/json',
            body: errorJson('use GET', 'invalid_request_error'),
            extraHeaders: ['Allow: GET, OPTIONS'],
          };
          await c.reply(r);
          return;
        }
        const health: HealthResponse = {
          status: 'ok',
          model: this.modelId,
          ready: this.modelReady() && this.engine.getState().name === 'ModelReady',
        };
        const r: HttpReply = {
          status: 200,
          contentType: 'application/json',
          body: JSON.stringify(health),
        };
        await c.reply(r);
        return;
      }
      if (req.path === '/v1/models' || req.path === '/models') {
        if (req.method !== 'GET') {
          const r: HttpReply = {
            status: 405,
            contentType: 'application/json',
            body: errorJson('use GET', 'invalid_request_error'),
            extraHeaders: ['Allow: GET, OPTIONS'],
          };
          await c.reply(r);
          return;
        }
        const r: HttpReply = {
          status: 200,
          contentType: 'application/json',
          body: this.modelsJson(),
        };
        await c.reply(r);
        return;
      }
      if (req.path === '/v1/chat/completions' || req.path === '/chat/completions') {
        if (req.method !== 'POST') {
          const r: HttpReply = {
            status: 405,
            contentType: 'application/json',
            body: errorJson('use POST', 'invalid_request_error'),
            extraHeaders: ['Allow: POST, OPTIONS'],
          };
          await c.reply(r);
          return;
        }
        await this.enqueue(() => this.chat(c, req));
        return;
      }
      const notFound: HttpReply = {
        status: 404,
        contentType: 'application/json',
        body: errorJson(`unknown path ${req.path}`, 'invalid_request_error'),
      };
      await c.reply(notFound);
    } catch (e) {
      try {
        const errReply: HttpReply = {
          status: 500,
          contentType: 'application/json',
          body: errorJson(`${e}`, 'server_error'),
        };
        await c.reply(errReply);
      } catch (inner) {
        hilog.error(DOMAIN, TAG, 'error reply failed: %{public}s', `${inner}`);
      }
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
    if (c.closed) {
      return;
    }
    let params: ChatParams;
    try {
      params = parseChatParams(req.body, this.modelId);
    } catch (e) {
      const r: HttpReply = {
        status: 400,
        contentType: 'application/json',
        body: errorJson(`invalid request: ${e}`, 'invalid_request_error'),
      };
      await c.reply(r);
      return;
    }
    if (!this.modelReady() || this.engine.getState().name !== 'ModelReady') {
      const r: HttpReply = {
        status: 503,
        contentType: 'application/json',
        body: errorJson(`no local model loaded (engine state ${this.engine.getState().name})`, 'model_not_loaded'),
      };
      await c.reply(r);
      return;
    }

    let plan: FlattenPlan = flattenMessages(params.messages, params.tools, this.committed);
    if (!plan.rebuild && plan.systemPrompt !== this.committedSystemPrompt) {
      // System prompt or tools changed since the cached turns; force a clean rebuild.
      plan = flattenMessages(params.messages, params.tools, null);
    }
    const id = `chatcmpl-${Date.now().toString(36)}`;
    const created = Math.floor(Date.now() / 1000);
    const wantTools = params.tools.length > 0;
    let sseStarted = false;
    let streamed = '';
    let held = wantTools; // hold streaming until we know it is not a tool call
    let cancelledByClient = false;

    try {
      if (plan.rebuild) {
        await this.engine.clearContext();
        if (plan.systemPrompt.length > 0) {
          await this.engine.setSystemPrompt(plan.systemPrompt);
        }
      }
      this.committed = null;
      this.committedSystemPrompt = '';
      if (params.stream) {
        sseStarted = await c.startSse();
        if (!sseStarted) {
          return;
        }
        const d: Record<string, Object> = { 'role': 'assistant', 'content': '' };
        const ok = await c.sendRaw(`data: ${this.chunkJson(id, created, d, null)}\n\n`);
        if (!ok) {
          return;
        }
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
              const sent = await c.sendRaw(`data: ${this.chunkJson(id, created, d, null)}\n\n`);
              if (!sent && !cancelledByClient) {
                cancelledByClient = true;
                this.engine.cancelGeneration();
              }
            }
          }
        }
        if (c.closed && !cancelledByClient) {
          cancelledByClient = true;
          this.engine.cancelGeneration();
        }
      }
      if (c.closed || cancelledByClient) {
        // KV cache may contain a truncated turn; force rebuild on next request.
        this.committed = null;
        this.committedSystemPrompt = '';
        await c.close();
        return;
      }
      const parsed: ToolParseResult = wantTools ? parseToolCalls(output) : { calls: [], content: output };
      const calls: ParsedToolCall[] = parsed.calls;
      const finish = calls.length > 0 ? 'tool_calls' : 'stop';

      // Remember the conversation including our reply, so the next request
      // that extends it can continue in the existing KV cache.
      const replyMsg: ChatMessage = { role: 'assistant', content: output, toolCallId: '' };
      this.committed = plan.committed.concat([replyMsg]);
      this.committedSystemPrompt = plan.systemPrompt;

      if (params.stream) {
        let tailSse = '';
        if (calls.length > 0) {
          const tcList: ToolCallDelta[] = [];
          for (let i = 0; i < calls.length; i++) {
            const fn: FunctionCallJson = { name: calls[i].name, arguments: calls[i].argumentsJson };
            const tc: ToolCallDelta = { index: i, id: calls[i].id, type: 'function', function: fn };
            tcList.push(tc);
          }
          const d: Record<string, Object> = { 'tool_calls': tcList };
          tailSse += `data: ${this.chunkJson(id, created, d, null)}\n\n`;
        } else if (held) {
          const d: Record<string, Object> = { 'content': output };
          tailSse += `data: ${this.chunkJson(id, created, d, null)}\n\n`;
        }
        const empty: Record<string, Object> = {};
        tailSse += `data: ${this.chunkJson(id, created, empty, finish)}\n\n`;
        tailSse += 'data: [DONE]\n\n';
        await c.sendRaw(tailSse);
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
      const okReply: HttpReply = { status: 200, contentType: 'application/json', body: body };
      await c.reply(okReply);
    } catch (e) {
      this.committed = null;
      this.committedSystemPrompt = '';
      if (sseStarted) {
        await c.sendRaw(`data: ${errorJson(`${e}`, 'server_error')}\n\ndata: [DONE]\n\n`);
        await c.close();
      } else {
        const errReply: HttpReply = {
          status: 500,
          contentType: 'application/json',
          body: errorJson(`${e}`, 'server_error'),
        };
        await c.reply(errReply);
      }
    }
  }
}
