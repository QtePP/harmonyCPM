// Pure HTTP/1.1 request framing helpers (no HarmonyOS kit imports so this
// module can be unit-tested directly in Node as well as compiled in ArkTS).

export const DEFAULT_MAX_HEADER_BYTES: number = 32 * 1024;
export const DEFAULT_MAX_BODY_BYTES: number = 16 * 1024 * 1024;

export interface ParsedHttpHead {
  method: string;
  target: string;
  path: string;
  version: string;
  headers: Map<string, string>;
  bodyStart: number;
  isChunked: boolean;
  contentLength: number;
}

export interface HttpFrameResult {
  // 'incomplete' => wait for more bytes; 'ready' => complete request; 'error' => reject with status
  state: string;
  status: number;
  errorMessage: string;
  method: string;
  path: string;
  headers: Map<string, string>;
  bodyBytes: Uint8Array;
}

export function concatBytes(a: Uint8Array, b: Uint8Array): Uint8Array {
  if (a.length === 0) {
    return b;
  }
  if (b.length === 0) {
    return a;
  }
  const out = new Uint8Array(a.length + b.length);
  out.set(a, 0);
  out.set(b, a.length);
  return out;
}

export function indexOfCrLf(buf: Uint8Array, start: number): number {
  for (let i = start; i + 1 < buf.length; i++) {
    if (buf[i] === 13 && buf[i + 1] === 10) {
      return i;
    }
  }
  return -1;
}

export function indexOfHeaderEnd(buf: Uint8Array): number {
  for (let i = 0; i + 3 < buf.length; i++) {
    if (buf[i] === 13 && buf[i + 1] === 10 && buf[i + 2] === 13 && buf[i + 3] === 10) {
      return i;
    }
  }
  return -1;
}

function decodeAscii(bytes: Uint8Array): string {
  let out = '';
  for (let i = 0; i < bytes.length; i++) {
    out += String.fromCharCode(bytes[i]);
  }
  return out;
}

function isDigitsOnly(s: string): boolean {
  if (s.length === 0) {
    return false;
  }
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    if (c < 48 || c > 57) {
      return false;
    }
  }
  return true;
}

function isHexDigitsOnly(s: string): boolean {
  if (s.length === 0) {
    return false;
  }
  for (let i = 0; i < s.length; i++) {
    const c = s.charCodeAt(i);
    const isNum = c >= 48 && c <= 57;
    const isLower = c >= 97 && c <= 102;
    const isUpper = c >= 65 && c <= 70;
    if (!isNum && !isLower && !isUpper) {
      return false;
    }
  }
  return true;
}

function isValidMethod(m: string): boolean {
  if (m.length === 0 || m.length > 24) {
    return false;
  }
  for (let i = 0; i < m.length; i++) {
    const c = m.charCodeAt(i);
    if (c < 65 || c > 90) {
      return false;
    }
  }
  return true;
}

function makeFrameError(status: number, message: string): HttpFrameResult {
  const res: HttpFrameResult = {
    state: 'error',
    status: status,
    errorMessage: message,
    method: '',
    path: '',
    headers: new Map<string, string>(),
    bodyBytes: new Uint8Array(0),
  };
  return res;
}

function makeFrameIncomplete(): HttpFrameResult {
  const res: HttpFrameResult = {
    state: 'incomplete',
    status: 0,
    errorMessage: '',
    method: '',
    path: '',
    headers: new Map<string, string>(),
    bodyBytes: new Uint8Array(0),
  };
  return res;
}

interface ChunkDecodeResult {
  state: string; // 'incomplete' | 'ready' | 'error'
  status: number;
  errorMessage: string;
  bodyBytes: Uint8Array;
}

function decodeChunkedBody(buf: Uint8Array, bodyStart: number, maxBodyBytes: number): ChunkDecodeResult {
  let pos = bodyStart;
  const chunks: Uint8Array[] = [];
  let totalLen = 0;

  while (true) {
    const lineEnd = indexOfCrLf(buf, pos);
    if (lineEnd < 0) {
      if (buf.length - pos > 1024) {
        return { state: 'error', status: 400, errorMessage: 'malformed chunk size line', bodyBytes: new Uint8Array(0) };
      }
      return { state: 'incomplete', status: 0, errorMessage: '', bodyBytes: new Uint8Array(0) };
    }
    const sizeLineRaw = decodeAscii(buf.subarray(pos, lineEnd));
    const semiIdx = sizeLineRaw.indexOf(';');
    const sizeHex = (semiIdx >= 0 ? sizeLineRaw.substring(0, semiIdx) : sizeLineRaw).trim();
    if (!isHexDigitsOnly(sizeHex)) {
      return { state: 'error', status: 400, errorMessage: 'invalid chunk size', bodyBytes: new Uint8Array(0) };
    }
    const chunkSize = parseInt(sizeHex, 16);
    if (!Number.isFinite(chunkSize) || chunkSize < 0) {
      return { state: 'error', status: 400, errorMessage: 'invalid chunk size', bodyBytes: new Uint8Array(0) };
    }
    pos = lineEnd + 2;

    if (chunkSize === 0) {
      // Consume optional trailer lines until an empty CRLF line.
      while (true) {
        if (pos + 1 >= buf.length) {
          return { state: 'incomplete', status: 0, errorMessage: '', bodyBytes: new Uint8Array(0) };
        }
        if (buf[pos] === 13 && buf[pos + 1] === 10) {
          // Assemble final decoded body.
          const out = new Uint8Array(totalLen);
          let offset = 0;
          for (const ch of chunks) {
            out.set(ch, offset);
            offset += ch.length;
          }
          return { state: 'ready', status: 200, errorMessage: '', bodyBytes: out };
        }
        const trailerEnd = indexOfCrLf(buf, pos);
        if (trailerEnd < 0) {
          if (buf.length - pos > DEFAULT_MAX_HEADER_BYTES) {
            return { state: 'error', status: 431, errorMessage: 'chunk trailers too large', bodyBytes: new Uint8Array(0) };
          }
          return { state: 'incomplete', status: 0, errorMessage: '', bodyBytes: new Uint8Array(0) };
        }
        pos = trailerEnd + 2;
      }
    }

    if (totalLen + chunkSize > maxBodyBytes) {
      return { state: 'error', status: 413, errorMessage: 'body too large', bodyBytes: new Uint8Array(0) };
    }

    // Need chunkSize bytes + trailing CRLF.
    if (pos + chunkSize + 2 > buf.length) {
      return { state: 'incomplete', status: 0, errorMessage: '', bodyBytes: new Uint8Array(0) };
    }
    if (buf[pos + chunkSize] !== 13 || buf[pos + chunkSize + 1] !== 10) {
      return { state: 'error', status: 400, errorMessage: 'missing CRLF after chunk data', bodyBytes: new Uint8Array(0) };
    }
    chunks.push(buf.subarray(pos, pos + chunkSize));
    totalLen += chunkSize;
    pos += chunkSize + 2;
  }
}

/**
 * Incrementally parses an HTTP/1.1 request from an accumulated raw byte buffer.
 * Handles split TCP packets (headers or body arriving in arbitrary chunks),
 * byte-accurate Content-Length, Transfer-Encoding: chunked, and size limits.
 */
export function tryParseHttpRequest(
  buf: Uint8Array,
  maxHeaderBytes: number = DEFAULT_MAX_HEADER_BYTES,
  maxBodyBytes: number = DEFAULT_MAX_BODY_BYTES,
): HttpFrameResult {
  const headerEnd = indexOfHeaderEnd(buf);
  if (headerEnd < 0) {
    if (buf.length > maxHeaderBytes) {
      return makeFrameError(431, 'headers too large');
    }
    return makeFrameIncomplete();
  }
  if (headerEnd > maxHeaderBytes) {
    return makeFrameError(431, 'headers too large');
  }

  const headText = decodeAscii(buf.subarray(0, headerEnd));
  const lines = headText.split('\r\n');
  if (lines.length === 0 || lines[0].length === 0) {
    return makeFrameError(400, 'bad request line');
  }
  const reqLine = lines[0].split(' ');
  if (reqLine.length < 2 || reqLine.length > 3) {
    return makeFrameError(400, 'bad request line');
  }
  const method = reqLine[0].toUpperCase();
  const target = reqLine[1];
  if (!isValidMethod(method) || target.length === 0 || (!target.startsWith('/') && target !== '*')) {
    return makeFrameError(400, 'bad request line');
  }
  if (reqLine.length === 3 && !reqLine[2].startsWith('HTTP/1.')) {
    return makeFrameError(400, 'unsupported HTTP version');
  }

  const headers = new Map<string, string>();
  let seenContentLength = false;
  let contentLengthRaw = '';
  for (let i = 1; i < lines.length; i++) {
    const line = lines[i];
    if (line.length === 0) {
      continue;
    }
    const idx = line.indexOf(':');
    if (idx <= 0) {
      return makeFrameError(400, 'malformed header');
    }
    const key = line.substring(0, idx).trim().toLowerCase();
    const val = line.substring(idx + 1).trim();
    if (key.length === 0) {
      return makeFrameError(400, 'malformed header');
    }
    if (key === 'content-length') {
      if (seenContentLength && contentLengthRaw !== val) {
        return makeFrameError(400, 'conflicting Content-Length headers');
      }
      seenContentLength = true;
      contentLengthRaw = val;
    }
    const prev = headers.get(key);
    if (prev !== undefined && key !== 'content-length') {
      headers.set(key, `${prev}, ${val}`);
    } else {
      headers.set(key, val);
    }
  }

  const teRaw = (headers.get('transfer-encoding') ?? '').trim().toLowerCase();
  const bodyStart = headerEnd + 4;
  const qIdx = target.indexOf('?');
  const path = qIdx >= 0 ? target.substring(0, qIdx) : target;

  if (teRaw.length > 0) {
    const encodings = teRaw.split(',');
    let isChunked = false;
    for (const enc of encodings) {
      const e = enc.trim();
      if (e === 'chunked') {
        isChunked = true;
      } else if (e === 'identity' || e.length === 0) {
        // allowed no-op
      } else {
        return makeFrameError(501, `unsupported Transfer-Encoding: ${e}`);
      }
    }
    if (isChunked) {
      // Guard against runaway raw buffer before chunk boundaries arrive.
      if (buf.length - bodyStart > maxBodyBytes + 64 * 1024) {
        return makeFrameError(413, 'body too large');
      }
      const decoded = decodeChunkedBody(buf, bodyStart, maxBodyBytes);
      if (decoded.state === 'incomplete') {
        return makeFrameIncomplete();
      }
      if (decoded.state === 'error') {
        return makeFrameError(decoded.status, decoded.errorMessage);
      }
      const res: HttpFrameResult = {
        state: 'ready',
        status: 200,
        errorMessage: '',
        method: method,
        path: path,
        headers: headers,
        bodyBytes: decoded.bodyBytes,
      };
      return res;
    }
  }

  let contentLength = 0;
  if (seenContentLength) {
    if (!isDigitsOnly(contentLengthRaw)) {
      return makeFrameError(400, 'bad Content-Length');
    }
    contentLength = parseInt(contentLengthRaw, 10);
    if (!Number.isFinite(contentLength) || contentLength < 0) {
      return makeFrameError(400, 'bad Content-Length');
    }
    if (contentLength > maxBodyBytes) {
      return makeFrameError(413, 'body too large');
    }
  }

  if (buf.length - bodyStart < contentLength) {
    return makeFrameIncomplete();
  }

  const res: HttpFrameResult = {
    state: 'ready',
    status: 200,
    errorMessage: '',
    method: method,
    path: path,
    headers: headers,
    bodyBytes: buf.subarray(bodyStart, bodyStart + contentLength),
  };
  return res;
}
