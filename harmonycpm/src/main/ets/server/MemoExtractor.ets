// Pure prompt builder and strict parser for turning offline ASR voice-memo
// transcripts ("随身记") into structured ontology proposals using a small
// on-device model such as MiniCPM5-2B.
//
// Zero HarmonyOS kit dependencies so this module can be unit-tested directly
// in Node as well as compiled under ArkTS strict mode.

export interface MemoProposal {
  op: 'propose';
  subject: string;
  predicate: string;
  object: string;
  confidence: number;
  sourceText: string;
}

const DEFAULT_CONFIDENCE: number = 0.5;

const MEMO_SYSTEM_AND_FEWSHOT: string =
  '你是“随身记”语音备忘录知识抽取器 (voice memo ontology extractor)。\n' +
  '从口语转写文本中抽取明确的事实、计划、偏好或关系，输出为三元组提案 JSON 数组。\n' +
  '每条提案必须是包含以下字段的 JSON 对象：\n' +
  '{"op":"propose","subject":"主体","predicate":"关系/属性","object":"客体/值","confidence":0.0到1.0,"sourceText":"对应原文片段"}\n' +
  '规则：\n' +
  '1. 只输出一个合法的 JSON 数组，不要输出任何解释、标题或 Markdown 代码块。\n' +
  '2. 没有可抽取事实时输出 []。\n' +
  '3. 保持语言与原文一致（中文或英文），subject/predicate/object 简洁准确。\n\n' +
  '示例输入：\n' +
  '下周三下午三点要和张敏在国贸开产品评审会，顺便提醒我买一箱无糖乌龙茶。\n' +
  '示例输出：\n' +
  '[{"op":"propose","subject":"我","predicate":"会议安排","object":"下周三15:00与张敏在国贸开产品评审会","confidence":0.92,"sourceText":"下周三下午三点要和张敏在国贸开产品评审会"},{"op":"propose","subject":"我","predicate":"待办事项","object":"买一箱无糖乌龙茶","confidence":0.9,"sourceText":"顺便提醒我买一箱无糖乌龙茶"}]\n\n' +
  'Example input:\n' +
  'Remind me that Alex prefers oat milk and our dentist appointment is on Friday at 10am.\n' +
  'Example output:\n' +
  '[{"op":"propose","subject":"Alex","predicate":"prefers","object":"oat milk","confidence":0.95,"sourceText":"Alex prefers oat milk"},{"op":"propose","subject":"me","predicate":"dentist_appointment","object":"Friday at 10am","confidence":0.93,"sourceText":"our dentist appointment is on Friday at 10am"}]\n\n' +
  '待抽取转写文本：\n';

/**
 * Builds a compact Chinese/English extraction prompt for MiniCPM5-2B that
 * turns a voice-memo ASR transcript into ontology proposals.
 */
export function buildMemoExtractionPrompt(transcript: string): string {
  const cleaned = transcript.trim();
  return `${MEMO_SYSTEM_AND_FEWSHOT}${cleaned}\n\n请只输出 JSON 数组：`;
}

function clampConfidence(v: Object | null | undefined): number {
  let num = DEFAULT_CONFIDENCE;
  if (typeof v === 'number') {
    num = v as number;
  } else if (typeof v === 'string') {
    const s = (v as string).trim();
    if (s.length > 0) {
      num = Number(s);
    }
  } else {
    return DEFAULT_CONFIDENCE;
  }
  if (!Number.isFinite(num)) {
    return DEFAULT_CONFIDENCE;
  }
  if (num < 0) {
    return 0;
  }
  if (num > 1) {
    return 1;
  }
  return num;
}

function normalizeProposal(raw: Object | null | undefined): MemoProposal | null {
  if (raw === null || raw === undefined || typeof raw !== 'object' || Array.isArray(raw)) {
    return null;
  }
  const rec = raw as Record<string, Object | null | undefined>;
  const subjRaw = rec['subject'];
  const predRaw = rec['predicate'];
  const objRaw = rec['object'];
  if (typeof subjRaw !== 'string' || typeof predRaw !== 'string' || typeof objRaw !== 'string') {
    return null;
  }
  const subject = (subjRaw as string).trim();
  const predicate = (predRaw as string).trim();
  const obj = (objRaw as string).trim();
  if (subject.length === 0 || predicate.length === 0 || obj.length === 0) {
    return null;
  }
  const srcRaw = rec['sourceText'] !== undefined ? rec['sourceText'] : rec['source_text'];
  const sourceText = typeof srcRaw === 'string' ? (srcRaw as string).trim() : '';
  const confidence = clampConfidence(rec['confidence']);
  const proposal: MemoProposal = {
    op: 'propose',
    subject: subject,
    predicate: predicate,
    object: obj,
    confidence: confidence,
    sourceText: sourceText,
  };
  return proposal;
}

function extractFromParsed(parsed: Object | null | undefined): MemoProposal[] {
  const out: MemoProposal[] = [];
  if (parsed === null || parsed === undefined || typeof parsed !== 'object') {
    return out;
  }
  if (Array.isArray(parsed)) {
    for (const item of parsed as Object[]) {
      const p = normalizeProposal(item);
      if (p !== null) {
        out.push(p);
      }
    }
    return out;
  }
  const rec = parsed as Record<string, Object | null | undefined>;
  const proposalsField = rec['proposals'];
  if (proposalsField !== undefined && proposalsField !== null && Array.isArray(proposalsField)) {
    for (const item of proposalsField as Object[]) {
      const p = normalizeProposal(item);
      if (p !== null) {
        out.push(p);
      }
    }
    return out;
  }
  const single = normalizeProposal(parsed);
  if (single !== null) {
    out.push(single);
  }
  return out;
}

function stripClosedThinkBlocks(text: string): string {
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
      out += text.substring(pos);
      break;
    }
    out += text.substring(pos, s);
    pos = e + closeTag.length;
  }
  return out;
}

function extractFencedBlocks(text: string): string[] {
  const blocks: string[] = [];
  let pos = 0;
  while (pos < text.length) {
    const start = text.indexOf('```', pos);
    if (start < 0) {
      break;
    }
    const lineEnd = text.indexOf('\n', start + 3);
    const contentStart = lineEnd >= 0 ? lineEnd + 1 : start + 3;
    const end = text.indexOf('```', contentStart);
    if (end < 0) {
      blocks.push(text.substring(contentStart).trim());
      break;
    }
    blocks.push(text.substring(contentStart, end).trim());
    pos = end + 3;
  }
  return blocks;
}

function findBalancedJsonSnippets(text: string): string[] {
  const snippets: string[] = [];
  let i = 0;
  while (i < text.length) {
    const ch = text.charAt(i);
    if (ch !== '[' && ch !== '{') {
      i += 1;
      continue;
    }
    const stack: string[] = [ch === '[' ? ']' : '}'];
    let inString = false;
    let escaped = false;
    let j = i + 1;
    let matchedEnd = -1;
    while (j < text.length) {
      const c = text.charAt(j);
      if (inString) {
        if (escaped) {
          escaped = false;
        } else if (c === '\\') {
          escaped = true;
        } else if (c === '"') {
          inString = false;
        }
      } else {
        if (c === '"') {
          inString = true;
        } else if (c === '[') {
          stack.push(']');
        } else if (c === '{') {
          stack.push('}');
        } else if (c === ']' || c === '}') {
          if (stack.length > 0 && stack[stack.length - 1] === c) {
            stack.pop();
            if (stack.length === 0) {
              matchedEnd = j;
              break;
            }
          } else {
            break;
          }
        }
      }
      j += 1;
    }
    if (matchedEnd >= 0) {
      snippets.push(text.substring(i, matchedEnd + 1));
      i = matchedEnd + 1;
    } else {
      i += 1;
    }
  }
  return snippets;
}

function tryParseJsonCandidates(text: string): MemoProposal[] {
  const trimmed = text.trim();
  if (trimmed.length === 0) {
    return [];
  }

  // 1. Direct JSON parse.
  try {
    const parsed = JSON.parse(trimmed) as Object | null;
    const direct = extractFromParsed(parsed);
    if (direct.length > 0) {
      return direct;
    }
    if (Array.isArray(parsed) && (parsed as Object[]).length === 0) {
      return [];
    }
  } catch (e) {
    // Fall through to fence and balanced-JSON extraction.
  }

  // 2. Markdown code fences (```json ... ``` or ``` ... ```).
  const fenced = extractFencedBlocks(trimmed);
  for (const block of fenced) {
    if (block.length === 0) {
      continue;
    }
    try {
      const parsed = JSON.parse(block) as Object | null;
      const res = extractFromParsed(parsed);
      if (res.length > 0) {
        return res;
      }
    } catch (e) {
      const innerSnippets = findBalancedJsonSnippets(block);
      for (const snip of innerSnippets) {
        try {
          const parsed = JSON.parse(snip) as Object | null;
          const res = extractFromParsed(parsed);
          if (res.length > 0) {
            return res;
          }
        } catch (innerErr) {
          // continue
        }
      }
    }
  }

  // 3. Balanced JSON array/object embedded in surrounding prose.
  const snippets = findBalancedJsonSnippets(trimmed);
  for (const snip of snippets) {
    try {
      const parsed = JSON.parse(snip) as Object | null;
      const res = extractFromParsed(parsed);
      if (res.length > 0) {
        return res;
      }
    } catch (e) {
      // continue
    }
  }

  return [];
}

/**
 * Strictly parses model output into validated MemoProposal entries.
 * Tolerates <think>...</think> (including unclosed <think>), markdown fences,
 * surrounding prose, {"proposals": [...]}, and a single JSON object.
 * Drops invalid entries, clamps confidence to [0, 1] (default 0.5), forces
 * op to "propose", and never throws.
 */
export function parseMemoProposals(modelOutput: string): MemoProposal[] {
  try {
    if (typeof modelOutput !== 'string' || modelOutput.trim().length === 0) {
      return [];
    }
    const withoutClosedThink = stripClosedThinkBlocks(modelOutput);
    const unclosedIdx = withoutClosedThink.indexOf('<think>');
    if (unclosedIdx >= 0) {
      // Prefer anything outside the unclosed <think> block first.
      const beforeThink = withoutClosedThink.substring(0, unclosedIdx);
      const fromBefore = tryParseJsonCandidates(beforeThink);
      if (fromBefore.length > 0) {
        return fromBefore;
      }
      // If the model emitted JSON after an unclosed <think> without </think>,
      // still recover valid proposals if present.
      const afterThink = withoutClosedThink.substring(unclosedIdx + '<think>'.length);
      return tryParseJsonCandidates(afterThink);
    }
    return tryParseJsonCandidates(withoutClosedThink);
  } catch (e) {
    return [];
  }
}
