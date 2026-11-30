import OpenAI from 'openai';
import { getLlmConfig, type LlmConfig } from '../settings';
import { claudeComplete, isAnthropic } from './claude';

/**
 * Any OpenAI-compatible endpoint: Groq (default), OpenAI, Mistral, OpenRouter, (Claude: see claude.ts)
 * Azure OpenAI, Ollama, vLLM… Configured in the console (Settings) or in .env.
 */
let cached: { key: string; client: OpenAI } | null = null;

export function makeClient(baseURL: string, apiKey: string) {
  return new OpenAI({ baseURL, apiKey: apiKey || 'missing-key', timeout: 120_000, maxRetries: 1 });
}

export async function getLlm(): Promise<{ client: OpenAI; cfg: LlmConfig }> {
  const cfg = await getLlmConfig();
  const key = `${cfg.baseURL}|${cfg.apiKey}`;
  if (!cached || cached.key !== key) cached = { key, client: makeClient(cfg.baseURL, cfg.apiKey) };
  return { client: cached.client, cfg };
}

/** One short completion with the fast model, whatever the provider (titles, small utility tasks). */
export async function completeText(prompt: string): Promise<string> {
  const { client, cfg } = await getLlm();
  if (isAnthropic(cfg)) return claudeComplete(cfg, cfg.fastModel, prompt, 2000);
  const r = await client.chat.completions.create({
    model: cfg.fastModel,
    messages: [{ role: 'user', content: prompt }],
    max_tokens: 1500,
    temperature: 0,
    ...(/gpt-oss|^(openai\/)?o\d|gpt-5/i.test(cfg.fastModel) ? { reasoning_effort: 'low' as const } : {}),
  });
  return r.choices[0]?.message?.content ?? '';
}
