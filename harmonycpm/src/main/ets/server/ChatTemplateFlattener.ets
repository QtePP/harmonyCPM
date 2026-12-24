// Flattens an OpenAI-style messages[] array into prompts the stateful
// MiniCPM native engine understands.
//
// The native engine (llama_napi.cpp) is single-stream: it keeps one KV cache
// and exposes only processSystemPrompt() + streamUserPrompt(). Each
// streamUserPrompt() call wraps its argument as ONE user turn (the GGUF chat
// template is applied natively for text-only MiniCPM5; vision models get
// "<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n") and then
// generates the assistant reply into the same KV cache.
//
// There is no API to inject a previous assistant message, so:
//   * continuation: if the new request starts with exactly the turns already
//     in the KV cache (including the assistant reply we generated), and none
//     of the new trailing turns is an assistant message, only the new trailing
//     user/tool messages are sent as the next user turn;
//   * otherwise: fullReset, push the system prompt, and fold the whole
//     history into one user turn as a labelled transcript.

export interface ChatMessage {
  role: string;
  content: string;
  toolCallId: string;
}

export interface ToolFunctionDef {
  name: string;
  description: string;
  parametersJson: string;
}

export interface FlattenPlan {
  // true => clearContext + setSystemPrompt(systemPrompt) before sending.
  rebuild: boolean;
  systemPrompt: string;
  userPrompt: string;
  // Messages that will be represented in the KV cache once this turn's user
  // prompt has been consumed (everything except the generated reply).
  committed: ChatMessage[];
}

const TOOL_INSTRUCTIONS: string =
  'You have access to the following tools. When a tool is needed, reply with ' +
  'one or more tool calls and nothing else, each on its own block in exactly ' +
  'this format:\n<tool_call>\n{"name": "<tool name>", "arguments": {<json arguments>}}\n</tool_call>\n' +
  'If no tool is needed, answer the user normally.\n\nTools:\n';

function sameMessage(a: ChatMessage, b: ChatMessage): boolean {
  return a.role === b.role && a.content === b.content && a.toolCallId === b.toolCallId;
}

function renderTools(tools: ToolFunctionDef[]): string {
  if (tools.length === 0) {
    return '';
  }
  let out = TOOL_INSTRUCTIONS;
  for (const t of tools) {
    out += `- ${t.name}`;
    if (t.description.length > 0) {
      out += `: ${t.description}`;
    }
    out += '\n';
    if (t.parametersJson.length > 0) {
      out += `  parameters: ${t.parametersJson}\n`;
    }
  }
  return out;
}

function renderTurn(m: ChatMessage): string {
  if (m.role === 'tool') {
    const id = m.toolCallId.length > 0 ? ` (${m.toolCallId})` : '';
    return `Tool result${id}:\n${m.content}`;
  }
  if (m.role === 'assistant') {
    return `Assistant: ${m.content}`;
  }
  return `User: ${m.content}`;
}

/**
 * @param messages   normalized request messages, in order
 * @param tools      tool definitions from the request (may be empty)
 * @param committed  turns currently represented in the native KV cache,
 *                   or null when the cache state is unknown
 */
export function flattenMessages(messages: ChatMessage[], tools: ToolFunctionDef[],
                                committed: ChatMessage[] | null): FlattenPlan {
  const systemParts: string[] = [];
  const turns: ChatMessage[] = [];
  for (const m of messages) {
    if (m.role === 'system' || m.role === 'developer') {
      if (m.content.length > 0) {
        systemParts.push(m.content);
      }
    } else {
      turns.push(m);
    }
  }
  const toolsText = renderTools(tools);
  let systemPrompt = systemParts.join('\n\n');
  if (toolsText.length > 0) {
    systemPrompt = systemPrompt.length > 0 ? `${systemPrompt}\n\n${toolsText}` : toolsText;
  }

  // Continuation check: committed prefix must match, and none of the new
  // trailing turns may be an assistant message (we cannot inject assistant text
  // into the KV cache without rebuilding).
  if (committed !== null && committed.length > 0 && turns.length > committed.length) {
    let prefixOk = true;
    for (let i = 0; i < committed.length; i++) {
      if (!sameMessage(committed[i], turns[i])) {
        prefixOk = false;
        break;
      }
    }
    if (prefixOk) {
      const tail = turns.slice(committed.length);
      let hasAssistantInTail = false;
      for (const m of tail) {
        if (m.role === 'assistant') {
          hasAssistantInTail = true;
          break;
        }
      }
      if (!hasAssistantInTail) {
        const parts: string[] = [];
        for (const m of tail) {
          parts.push(m.role === 'tool' ? renderTurn(m) : m.content);
        }
        let nextPrompt = parts.join('\n\n');
        if (nextPrompt.trim().length === 0) {
          nextPrompt = ' ';
        }
        const plan: FlattenPlan = {
          rebuild: false,
          systemPrompt: systemPrompt,
          userPrompt: nextPrompt,
          committed: turns.slice(),
        };
        return plan;
      }
    }
  }

  // Rebuild. Find the last user/tool message; everything before it becomes a
  // transcript, everything after it (an assistant prefill) is appended.
  let lastInput = -1;
  for (let i = turns.length - 1; i >= 0; i--) {
    if (turns[i].role !== 'assistant') {
      lastInput = i;
      break;
    }
  }
  let userPrompt = '';
  if (lastInput < 0) {
    // Only assistant messages: replay them as a transcript and ask to continue.
    const parts: string[] = [];
    for (const m of turns) {
      parts.push(renderTurn(m));
    }
    userPrompt = parts.join('\n\n');
  } else if (turns.length === 1) {
    userPrompt = turns[0].role === 'tool' ? renderTurn(turns[0]) : turns[0].content;
  } else {
    const history: string[] = [];
    for (let i = 0; i < lastInput; i++) {
      history.push(renderTurn(turns[i]));
    }
    let out = '';
    if (history.length > 0) {
      out += `Conversation so far:\n${history.join('\n\n')}\n\n`;
    }
    out += lastInput === turns.length - 1 && history.length === 0
      ? (turns[lastInput].role === 'tool' ? renderTurn(turns[lastInput]) : turns[lastInput].content)
      : renderTurn(turns[lastInput]);
    for (let i = lastInput + 1; i < turns.length; i++) {
      out += `\n\n${renderTurn(turns[i])}\nContinue the assistant reply.`;
    }
    userPrompt = out;
  }
  if (userPrompt.trim().length === 0) {
    userPrompt = ' ';
  }
  const plan: FlattenPlan = {
    rebuild: true,
    systemPrompt: systemPrompt,
    userPrompt: userPrompt,
    committed: turns.slice(),
  };
  return plan;
}
