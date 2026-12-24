// Parses tool calls out of raw model text into the OpenAI tool_calls shape.
// The native engine has no tools API, so tools are described in the prompt
// (see ChatTemplateFlattener) and the model answers with text such as:
//
//   <tool_call>
//   {"name": "get_weather", "arguments": {"city": "北京"}}
//   </tool_call>
//
// Also accepted: Qwen-style "<tool_call>{...}</tool_call>", a bare JSON object
// or array of {"name", "arguments"}, and a ```json fenced block.

export interface ParsedToolCall {
  id: string;
  name: string;
  // OpenAI carries arguments as a JSON-encoded string.
  argumentsJson: string;
}

export interface ToolParseResult {
  calls: ParsedToolCall[];
  // Model text outside the tool-call blocks.
  content: string;
}

interface RawCall {
  name: string;
  argumentsJson: string;
}

let callCounter: number = 0;

function nextId(): string {
  callCounter += 1;
  return `call_${Date.now().toString(36)}_${callCounter}`;
}

function argsToJson(v: Object | undefined | null): string {
  if (v === undefined || v === null) {
    return '{}';
  }
  if (typeof v === 'string') {
    const s = (v as string).trim();
    if (s.length === 0) {
      return '{}';
    }
    try {
      JSON.parse(s);
      return s;
    } catch (e) {
      return JSON.stringify(s);
    }
  }
  try {
    const serialized = JSON.stringify(v);
    return serialized !== undefined ? serialized : '{}';
  } catch (e) {
    return '{}';
  }
}

function readCall(obj: Object | null | undefined): RawCall | null {
  if (obj === null || obj === undefined || typeof obj !== 'object' || Array.isArray(obj)) {
    return null;
  }
  const rec = obj as Record<string, Object | null | undefined>;
  let name: Object | null | undefined = rec['name'];
  let args: Object | null | undefined = rec['arguments'];
  const fnRaw = rec['function'];
  if (name === undefined && fnRaw !== undefined && fnRaw !== null &&
      typeof fnRaw === 'object' && !Array.isArray(fnRaw)) {
    const fn = fnRaw as Record<string, Object | null | undefined>;
    name = fn['name'];
    args = fn['arguments'];
    if (args === undefined && fn['parameters'] !== undefined) {
      args = fn['parameters'];
    }
  }
  if (typeof name !== 'string' || (name as string).trim().length === 0) {
    return null;
  }
  if (args === undefined && rec['parameters'] !== undefined) {
    args = rec['parameters'];
  }
  const call: RawCall = { name: (name as string).trim(), argumentsJson: argsToJson(args) };
  return call;
}

function parseJsonCalls(text: string): RawCall[] {
  const out: RawCall[] = [];
  let parsed: Object | null = null;
  try {
    parsed = JSON.parse(text) as Object;
  } catch (e) {
    return out;
  }
  if (parsed === null || parsed === undefined) {
    return out;
  }
  if (Array.isArray(parsed)) {
    for (const item of parsed as Object[]) {
      const c = readCall(item);
      if (c !== null) {
        out.push(c);
      }
    }
    return out;
  }
  if (typeof parsed !== 'object') {
    return out;
  }
  const rec = parsed as Record<string, Object | null | undefined>;
  const tcField = rec['tool_calls'];
  if (tcField !== undefined && tcField !== null && Array.isArray(tcField)) {
    for (const item of tcField as Object[]) {
      const c = readCall(item);
      if (c !== null) {
        out.push(c);
      }
    }
    return out;
  }
  const single = readCall(parsed);
  if (single !== null) {
    out.push(single);
  }
  return out;
}

function stripFences(text: string): string {
  let s = text.trim();
  if (s.startsWith('```')) {
    const nl = s.indexOf('\n');
    if (nl >= 0) {
      s = s.substring(nl + 1);
    } else {
      s = s.substring(3);
    }
    const trimmed = s.trim();
    if (trimmed.endsWith('```')) {
      s = trimmed.substring(0, trimmed.length - 3);
    }
  }
  return s.trim();
}

function stripThink(text: string): string {
  // Drop closed <think>...</think> blocks so reasoning does not hide a tool call.
  const openTag = '<think>';
  const closeTag = '</think>';
  let out = '';
  let pos = 0;
  while (pos < text.length) {
    const s = text.indexOf(openTag, pos);
    if (s < 0) {
      out += text.substring(pos);
      break;
    }
    const e = text.indexOf(closeTag, s + openTag.length);
    if (e < 0) {
      // Unclosed <think>: keep it intact so maybeToolCallPrefix() stays true
      // while the model is still streaming its reasoning block.
      out += text.substring(pos);
      break;
    }
    out += text.substring(pos, s);
    pos = e + closeTag.length;
  }
  return out;
}

export function parseToolCalls(rawText: string): ToolParseResult {
  const text = stripThink(rawText);
  const calls: ParsedToolCall[] = [];
  const open = '<tool_call>';
  const close = '</tool_call>';
  let rest = '';
  let pos = 0;
  let foundBlock = false;
  while (true) {
    const s = text.indexOf(open, pos);
    if (s < 0) {
      rest += text.substring(pos);
      break;
    }
    foundBlock = true;
    rest += text.substring(pos, s);
    const e = text.indexOf(close, s + open.length);
    const bodyEnd = e < 0 ? text.length : e;
    const body = stripFences(text.substring(s + open.length, bodyEnd));
    for (const c of parseJsonCalls(body)) {
      const pc: ParsedToolCall = { id: nextId(), name: c.name, argumentsJson: c.argumentsJson };
      calls.push(pc);
    }
    if (e < 0) {
      break;
    }
    pos = e + close.length;
  }
  if (!foundBlock) {
    const bare = stripFences(text);
    if (bare.startsWith('{') || bare.startsWith('[')) {
      for (const c of parseJsonCalls(bare)) {
        const pc: ParsedToolCall = { id: nextId(), name: c.name, argumentsJson: c.argumentsJson };
        calls.push(pc);
      }
      if (calls.length > 0) {
        rest = '';
      }
    }
  }
  const result: ToolParseResult = { calls: calls, content: calls.length > 0 ? rest.trim() : rawText };
  return result;
}

/** True while streamed text could still turn out to be a tool call. */
export function maybeToolCallPrefix(text: string): boolean {
  const t = stripThink(text).trim();
  if (t.length === 0) {
    return true;
  }
  const markers: string[] = ['<tool_call>', '```', '{', '[', '<think>'];
  for (const m of markers) {
    if (m.startsWith(t) || t.startsWith(m)) {
      return true;
    }
  }
  return false;
}
