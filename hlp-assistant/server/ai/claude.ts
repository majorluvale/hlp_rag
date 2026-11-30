import Anthropic from '@anthropic-ai/sdk';
import type OpenAI from 'openai';
import type { LlmConfig } from '../settings';

/**
 * Native Claude support through Anthropic's official SDK (Messages API), used when the provider is "anthropic"
 * or the base URL is api.anthropic.com. The agent keeps its OpenAI-style message list; it is converted here,
 * and Claude's own assistant content (thinking + tool_use blocks) is kept and sent back unchanged.
 */
export type AgentMsg = OpenAI.Chat.Completions.ChatCompletionMessageParam & { anthropicContent?: Anthropic.Beta.BetaContentBlockParam[] };

const hostOf = (u: string) => {
  try {
    return new URL(u).hostname;
  } catch {
    return '';
  }
};

export const isAnthropic = (cfg: Pick<LlmConfig, 'provider' | 'baseURL'>) =>
  cfg.provider === 'anthropic' || /(^|\.)anthropic\.com$/i.test(hostOf(cfg.baseURL));

let cached: { key: string; client: Anthropic } | null = null;
export function anthropicClient(baseURL: string, apiKey: string): Anthropic {
  const key = `${baseURL}|${apiKey}`;
  if (cached?.key === key) return cached.client;
  const official = /(^|\.)anthropic\.com$/i.test(hostOf(baseURL));
  const client = new Anthropic({
    apiKey: apiKey || 'missing-key',
    // the official endpoint uses the SDK default; a proxy/gateway URL is used as given (without a trailing /v1)
    ...(official ? {} : { baseURL: baseURL.replace(/\/v1\/?$/, '') }),
    timeout: 120_000,
    maxRetries: 1,
  });
  cached = { key, client };
  return client;
}

const textOf = (c: unknown): string =>
  typeof c === 'string' ? c : Array.isArray(c) ? c.map((p) => (typeof p === 'string' ? p : ((p as { text?: string }).text ?? ''))).join('') : '';

/** OpenAI-style messages → Anthropic system prompt + alternating user/assistant messages. */
export function toAnthropic(msgs: AgentMsg[]): { system: string; messages: Anthropic.Beta.BetaMessageParam[] } {
  const system: string[] = [];
  const out: Anthropic.Beta.BetaMessageParam[] = [];
  const push = (role: 'user' | 'assistant', blocks: Anthropic.Beta.BetaContentBlockParam[]) => {
    if (!blocks.length) return;
    const last = out[out.length - 1];
    if (last && last.role === role && Array.isArray(last.content)) last.content.push(...blocks);
    else out.push({ role, content: blocks });
  };
  for (const m of msgs) {
    if (m.role === 'system' || m.role === 'developer') {
      system.push(textOf(m.content));
    } else if (m.role === 'user') {
      const t = textOf(m.content);
      if (t) push('user', [{ type: 'text', text: t }]);
    } else if (m.role === 'assistant') {
      if (m.anthropicContent) {
        push('assistant', m.anthropicContent);
        continue;
      }
      const blocks: Anthropic.Beta.BetaContentBlockParam[] = [];
      const t = textOf(m.content);
      if (t) blocks.push({ type: 'text', text: t });
      for (const c of m.tool_calls ?? []) {
        if (c.type !== 'function') continue;
        let input: Record<string, unknown> = {};
        try {
          input = JSON.parse(c.function.arguments || '{}');
        } catch {
          /* keep {} */
        }
        blocks.push({ type: 'tool_use', id: c.id, name: c.function.name, input });
      }
      push('assistant', blocks);
    } else if (m.role === 'tool') {
      push('user', [{ type: 'tool_result', tool_use_id: m.tool_call_id, content: textOf(m.content) || '(vide)' }]);
    }
  }
  // the conversation must start with a user turn
  while (out.length && out[0].role !== 'user') out.shift();
  return { system: system.join('\n\n'), messages: out };
}

export function toAnthropicTools(tools: OpenAI.Chat.Completions.ChatCompletionTool[]): Anthropic.Beta.BetaTool[] {
  return tools.flatMap((t) =>
    t.type === 'function'
      ? [{ name: t.function.name, description: t.function.description, input_schema: (t.function.parameters ?? { type: 'object' }) as Anthropic.Beta.BetaTool.InputSchema }]
      : [],
  );
}

const effortOf = (e: string) => (['low', 'medium', 'high'].includes(e) ? (e as 'low' | 'medium' | 'high') : undefined);

/** Models with server-side refusal fallbacks: if a safety classifier declines, the API reruns the request on a fallback model. */
const supportsFallback = (model: string) => /claude-(opus-5|sonnet-5-5|fable-5|mythos-5)/i.test(model);

export interface ClaudeStep {
  content: string;
  calls: { id: string; name: string; args: string }[];
  usage: { prompt_tokens: number; completion_tokens: number };
  assistantContent: Anthropic.Beta.BetaContentBlockParam[];
  refused: boolean;
}

/** One streamed agent step with Claude. Text deltas go to onText; tool calls are returned for the agent loop. */
export async function claudeStep(o: {
  cfg: LlmConfig;
  messages: AgentMsg[];
  tools?: Anthropic.Beta.BetaTool[];
  onText: (delta: string) => void;
  onReset: () => void;
  signal?: AbortSignal;
}): Promise<ClaudeStep> {
  const client = anthropicClient(o.cfg.baseURL, o.cfg.apiKey);
  const { system, messages } = toAnthropic(o.messages);
  const effort = effortOf(o.cfg.reasoningEffort);
  const stream = client.beta.messages.stream(
    {
      model: o.cfg.model,
      max_tokens: 16000,
      system,
      messages,
      // automatic prompt caching: later steps of the same question reuse the (large) system prompt + history
      cache_control: { type: 'ephemeral' },
      ...(o.tools?.length ? { tools: o.tools } : {}),
      ...(effort ? { output_config: { effort } } : {}),
      ...(supportsFallback(o.cfg.model) ? { betas: ['server-side-fallback-2026-07-01'], fallbacks: 'default' as const } : {}),
    },
    { signal: o.signal },
  );
  let streamed = '';
  stream.on('text', (d) => {
    streamed += d;
    o.onText(d);
  });
  const msg = await stream.finalMessage();

  const text = msg.content.flatMap((b) => (b.type === 'text' ? [b.text] : [])).join('');
  // a fallback model may have taken over mid-answer: show the final text if it differs from what was streamed
  if (text !== streamed) {
    o.onReset();
    if (text) o.onText(text);
  }
  const refused = msg.stop_reason === 'refusal';
  // never run tools from a refused turn or from a tool input cut off at max_tokens
  const toolBlocks = refused || msg.stop_reason === 'max_tokens' ? [] : msg.content.filter((b): b is Anthropic.Beta.BetaToolUseBlock => b.type === 'tool_use');
  const keep = new Set(['text', 'thinking', 'redacted_thinking', 'tool_use']);
  return {
    content: text,
    calls: toolBlocks.map((b) => ({ id: b.id, name: b.name, args: JSON.stringify(b.input ?? {}) })),
    usage: {
      prompt_tokens: (msg.usage.input_tokens ?? 0) + (msg.usage.cache_creation_input_tokens ?? 0) + (msg.usage.cache_read_input_tokens ?? 0),
      completion_tokens: msg.usage.output_tokens ?? 0,
    },
    // sent back unchanged on the next step (thinking blocks must not be altered)
    assistantContent: msg.content.filter((b) => keep.has(b.type)) as unknown as Anthropic.Beta.BetaContentBlockParam[],
    refused,
  };
}

/** Single prompt → text (judge, connection test). */
export async function claudeComplete(cfg: Pick<LlmConfig, 'baseURL' | 'apiKey' | 'reasoningEffort'>, model: string, prompt: string, maxTokens = 4000) {
  const client = anthropicClient(cfg.baseURL, cfg.apiKey);
  const effort = effortOf(cfg.reasoningEffort);
  const msg = await client.messages.create({
    model,
    max_tokens: maxTokens,
    messages: [{ role: 'user', content: prompt }],
    ...(effort ? { output_config: { effort } } : {}),
  });
  if (msg.stop_reason === 'refusal') throw new Error('Claude declined this request (refusal)');
  return msg.content.flatMap((b) => (b.type === 'text' ? [b.text] : [])).join('');
}

export async function claudeModels(cfg: Pick<LlmConfig, 'baseURL' | 'apiKey'>): Promise<string[]> {
  const client = anthropicClient(cfg.baseURL, cfg.apiKey);
  const ids: string[] = [];
  for await (const m of client.models.list()) ids.push(m.id);
  return ids.sort();
}
