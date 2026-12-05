import * as util from "node:util";

const Q = (fn) => {
  try {
    return fn();
  } catch {}
};

const overwrite = (obj, prop, val) => {
  Object.defineProperty(obj, prop, {
    value: val,
    writable: true,
    configurable: true,
    enumerable: true,
  });
  return obj;
};

const assign = (object, key, value) => {
  try {
    object[key] = value;
  } catch {
    Q(() => overwrite(object, key, value));
  }
  return object;
};

const assignAll = (target, ...srcs) => {
  for (const src of srcs) {
    for (const key in src) {
      assign(target, key, src[key]);
    }
    for (const key of Reflect.ownKeys(src)) {
      assign(target, key, src[key]);
    }
  }
  return target;
};

const flattenObject = (req) => {
  req = Object(req);
  const obj = {};
  for (const key in req) {
    if (typeof req[key] !== "function") {
      obj[key] = req[key];
    }
  }
  for (const key of Reflect.ownKeys(req)) {
    if (typeof req[key] !== "function") {
      obj[String(key)] = req[key];
    }
  }
  return obj;
};

const flattenArray = (arr) => {
  return assignAll({}, arr, ...arr.map(flattenObject));
};

const instanceOf = (value, constructor) =>
  Q(() => value instanceof constructor) || false;

const isString = (value) =>
  typeof value === "string" || instanceOf(value, String);

const isArray = (value) =>
  Q(() => Array.isArray(value) || instanceOf(value, Array)) || false;

const isObject = (value) => typeof value === "object" && value !== null;

const randId = () =>
  Q(() => crypto.randomUUID()) ?? String(Math.random()).replace("0.", "");

const stringify = (value) => {
  try {
    if (isString(value)) return String(value);
    return String(JSON.stringify(flattenObject(value)));
  } catch {
    try {
      return String(value);
    } catch {
      try {
        return String(util.inspect(value));
      } catch (e) {
        try {
          return String(e);
        } catch {
          return "";
        }
      }
    }
  }
};

const decoder = new TextDecoder();
const _decode = decoder.decode.bind(decoder);
const decode = bytes =>
  Q(() => _decode(bytes)) ??
  Q(() => _decode(new Uint8Array(bytes))) ??
  stringify(bytes);

const encoder = new TextEncoder();
const _encode = encoder.encode.bind(encoder);
const encode = text =>
  Q(() => !isString(text) ? new Uint8Array(text) : undefined) ??
  _encode(stringify(text));

// Paste this entire file into a Cloudflare Worker (module syntax).
// Clients send their own Groq API key as Authorization: Bearer <key>.
const API = "https://api.groq.com/openai/v1";

export const modelLimits = new Map();

export function estimateTokens(body) {
  return Math.ceil(encode(stringify(body)).byteLength / 4);
}

const stupidCompact = messages => {
  messages = [...messages ?? []]?.toReversed?.() ?? [];
  const roles = {};
  for (const message of messages) {
    try {
      const role = stringify(message.role);
      if (/system|developer/.test(role)) continue;
      if (!isString(message.content)) continue;
      roles[role] ??= new Set();
      const shreds = [...new Set(message.content.split(' '))].filter(x => !roles[role].has(x));
      for (const shred of shreds) {
        roles[role].add(shred);
      }
      message.content = shreds.join(' ').trim();
    } catch {}
  }
  return messages.reverse();
};

export function trimRequest(body, budget) {
  const result = structuredClone(body);
  result.messages = stupidCompact(result.messages);
  if (estimateTokens(result) <= budget) {
    return result;
  }
  for (const message of result.messages) {
    try {
      const estimate = estimateTokens(result);
      if (estimate <= budget) break;
      if (/system|developer/.test(message.role)) continue;
      if (!isString(message.content)) continue;
      if (estimate - message.content.length > budget) {
        message.content = "[compacted]";
        continue;
      } else {
        message.content = message.content.slice(0, message.content.length - (estimate - budget));
      }
    } catch {}
  }
  return result;
}

export default {
  async fetch(request) {
    const incoming = new URL(request.url);
    const path = incoming.pathname.replace(/^\/v1\//, "/openai/v1/");
    const url = `https://api.groq.com${path}${incoming.search}`;
    if (request.method !== "POST" || path !== "/openai/v1/chat/completions" ||
      !request.headers.has("authorization") || request.headers.has("content-encoding")) {
      return fetch(new Request(url, request));
    }

    const raw = await request.arrayBuffer();
    const estimatedTokens = Math.ceil(raw.byteLength / 4);
    const headers = new Headers(request.headers);
    let outgoing = raw;
    try {
      // Parsing once is necessary to discover the model and output reservation.
      // Fitting requests keep their original bytes; no message walk or reserialization.
      const body = JSON.parse(decode(raw));
      // Groq rejects `annotations` on messages; fold them into the content as text.
      if (body.messages?.some(m => m.annotations)) {
        body.messages = body.messages.map(({
          annotations,
          ...message
        }) => {
          if (!annotations) return message;
          const note = `Annotations: ${stringify(annotations)}`;
          message.content = isArray(message.content) ?
            [...message.content, {
              type: "text",
              text: note
            }] :
            message.content ? `${message.content}\n\n${note}` : note;
          return message;
        });
        outgoing = encode(stringify(body)).buffer;
        headers.delete("content-length");
      }
      const discoveryHeaders = {
        Authorization: headers.get("authorization"),
        "Content-Type": "application/json",
      };
      const discover = (url, init = {}) => fetch(url, {
        ...init,
        headers: discoveryHeaders
      });
      // Scope TPM by credential and model without retaining the raw API key.
      const digest = await crypto.subtle.digest("SHA-256",
        encode(stringify([discoveryHeaders.Authorization, body.model])));
      const cacheKey = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, "0")).join("");
      let limits = modelLimits.get(cacheKey);
      if (!limits) {
        const model = await discover(`${API}/models/${body.model}`);
        if (model.ok) {
          const metadata = await model.json();
          // Only cache misses need this extra billable request to discover TPM.
          const probe = await discover(`${API}/chat/completions`, {
            method: "POST",
            body: JSON.stringify({
              model: body.model,
              messages: [{
                role: "user",
                content: "Hi"
              }],
              max_completion_tokens: 1,
              stream: false,
            }),
          });
          const tpm = Number(probe.headers.get("x-ratelimit-limit-tokens"));
          await probe.body?.cancel();
          if (probe.ok && metadata.context_window > 0 && tpm > 0) {
            limits = {
              contextWindow: metadata.context_window,
              tpm
            };
            modelLimits.set(cacheKey, limits);
          }
        } else {
          await model.body?.cancel();
        }
      }
      if (limits) {
        const budget = Math.min(limits.contextWindow, limits.tpm) -
          (body.max_completion_tokens ?? body.max_tokens ?? 1024);
        if (budget > 0 && estimatedTokens > budget) {
          const trimmed = trimRequest(body, budget);
          if (trimmed !== body) {
            outgoing = encode(stringify(trimmed)).buffer;
            headers.delete("content-length");
          }
        }
      }
    } catch (e) {
      console.error(e);
    }
    // Keep upstream errors and streaming responses intact; never retry completion.
    return fetch(url, {
      method: request.method,
      headers,
      body: outgoing
    });
  },
};
