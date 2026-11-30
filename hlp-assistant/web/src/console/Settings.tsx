import { useEffect, useState, type ChangeEvent } from 'react';
import { api } from '../api';
import { useI18n } from '../i18n';

interface LlmSettings {
  provider: string;
  baseURL: string;
  model: string;
  fastModel: string;
  temperature: number;
  maxSteps: number;
  reasoningEffort: string;
  hasApiKey: boolean;
  apiKeyHint: string;
  source: 'console' | 'env';
}

/** LLM providers (Anthropic uses its native SDK, the others the OpenAI-compatible API). Models are suggestions; "Load models" lists what the key really gives access to. */
const PRESETS: { id: string; label: string; baseURL: string; model: string; fastModel: string; keyUrl?: string }[] = [
  { id: 'groq', label: 'Groq', baseURL: 'https://api.groq.com/openai/v1', model: 'openai/gpt-oss-120b', fastModel: 'openai/gpt-oss-20b', keyUrl: 'https://console.groq.com/keys' },
  { id: 'openai', label: 'OpenAI', baseURL: 'https://api.openai.com/v1', model: '', fastModel: '', keyUrl: 'https://platform.openai.com/api-keys' },
  { id: 'anthropic', label: 'Anthropic (Claude)', baseURL: 'https://api.anthropic.com', model: 'claude-opus-5-5', fastModel: 'claude-haiku-5-5', keyUrl: 'https://console.anthropic.com/settings/keys' },
  { id: 'mistral', label: 'Mistral AI', baseURL: 'https://api.mistral.ai/v1', model: 'mistral-large-latest', fastModel: 'mistral-small-latest', keyUrl: 'https://console.mistral.ai/api-keys' },
  { id: 'openrouter', label: 'OpenRouter', baseURL: 'https://openrouter.ai/api/v1', model: '', fastModel: '', keyUrl: 'https://openrouter.ai/keys' },
  { id: 'azure', label: 'Azure OpenAI', baseURL: 'https://VOTRE-RESSOURCE.openai.azure.com/openai/v1', model: '', fastModel: '' },
  { id: 'ollama', label: 'Ollama (local)', baseURL: 'http://localhost:11434/v1', model: 'llama3.1', fastModel: 'llama3.1' },
  { id: 'custom', label: '', baseURL: '', model: '', fastModel: '' },
];

export function Settings() {
  const { t } = useI18n();
  const [saved, setSaved] = useState<LlmSettings | null>(null);
  const [system, setSystem] = useState<any>(null);
  const [web, setWeb] = useState<{ provider: string; hasTavilyKey: boolean; tavilyHint: string; source: string } | null>(null);
  const [form, setForm] = useState({ provider: 'groq', baseURL: '', apiKey: '', clearApiKey: false, model: '', fastModel: '', temperature: '0.3', maxSteps: '6', reasoningEffort: 'low' });
  const [models, setModels] = useState<string[]>([]);
  const [msg, setMsg] = useState<{ kind: 'ok' | 'err' | 'info'; text: string } | null>(null);
  const [busy, setBusy] = useState(false);

  const fill = (s: LlmSettings) => {
    setSaved(s);
    const known = PRESETS.find((p) => p.id === s.provider) ?? PRESETS.find((p) => p.baseURL && s.baseURL.startsWith(p.baseURL));
    setForm({
      provider: known?.id ?? 'custom',
      baseURL: s.baseURL,
      apiKey: '',
      clearApiKey: false,
      model: s.model,
      fastModel: s.fastModel,
      temperature: String(s.temperature),
      maxSteps: String(s.maxSteps),
      reasoningEffort: s.reasoningEffort || 'low',
    });
  };

  useEffect(() => {
    api<{ llm: LlmSettings; system: any; web: any }>('/admin/settings').then((r) => {
      fill(r.llm);
      setSystem(r.system);
      setWeb(r.web);
    });
  }, []);

  const set = (k: keyof typeof form) => (e: ChangeEvent<HTMLInputElement | HTMLSelectElement>) =>
    setForm({ ...form, [k]: e.target.type === 'checkbox' ? (e.target as HTMLInputElement).checked : e.target.value });

  const choosePreset = (id: string) => {
    const p = PRESETS.find((x) => x.id === id)!;
    setForm({ ...form, provider: id, baseURL: p.baseURL || form.baseURL, model: p.model, fastModel: p.fastModel, apiKey: '' });
    setModels([]);
    setMsg(null);
  };

  const test = async () => {
    setBusy(true);
    setMsg({ kind: 'info', text: t('set.testing') });
    try {
      const r = await api<{ ok: boolean; latencyMs?: number; reply?: string; error?: string; models: string[] }>('/admin/settings/llm/test', {
        body: { provider: form.provider, baseURL: form.baseURL, apiKey: form.apiKey, model: form.model },
      });
      setModels(r.models ?? []);
      setMsg(
        r.ok
          ? { kind: 'ok', text: t('set.ok', { s: ((r.latencyMs ?? 0) / 1000).toFixed(1), reply: r.reply ?? '', models: r.models?.length ? t('set.models', { n: r.models.length }) : '' }) }
          : { kind: 'err', text: t('set.fail', { error: r.error ?? '', models: r.models?.length ? t('set.failModels', { n: r.models.length }) : '' }) },
      );
    } catch (e) {
      setMsg({ kind: 'err', text: (e as Error).message });
    } finally {
      setBusy(false);
    }
  };

  const save = async () => {
    setBusy(true);
    try {
      const r = await api<{ llm: LlmSettings }>('/admin/settings/llm', {
        method: 'PUT',
        body: {
          provider: form.provider,
          baseURL: form.baseURL,
          apiKey: form.apiKey,
          clearApiKey: form.clearApiKey,
          model: form.model,
          fastModel: form.fastModel,
          temperature: Number(form.temperature),
          maxSteps: Number(form.maxSteps),
          reasoningEffort: form.reasoningEffort,
        },
      });
      fill(r.llm);
      setMsg({ kind: 'ok', text: t('set.saved') });
    } catch (e) {
      setMsg({ kind: 'err', text: (e as Error).message });
    } finally {
      setBusy(false);
    }
  };

  const reset = async () => {
    if (!confirm(t('set.confirmReset'))) return;
    const r = await api<{ llm: LlmSettings }>('/admin/settings/llm', { method: 'PUT', body: { reset: true } });
    fill(r.llm);
    setMsg({ kind: 'info', text: t('set.resetDone') });
  };

  if (!saved) return <div className="card pad">{t('common.loading')}</div>;
  const preset = PRESETS.find((p) => p.id === form.provider);

  return (
    <div className="settings">
      <section className="card pad">
        <div className="row between">
          <h3>{t('set.llm')}</h3>
          <span className={`badge ${saved.source === 'console' ? 'green' : 'grey'}`}>
            {saved.source === 'console' ? t('set.fromConsole') : t('set.fromEnv')}
          </span>
        </div>
        <p className="small muted">{t('set.intro')}</p>

        <form className="form grid2 flush" onSubmit={(e) => { e.preventDefault(); save(); }}>
          <label>
            {t('set.provider')}
            <select value={form.provider} onChange={(e) => choosePreset(e.target.value)}>
              {PRESETS.map((p) => <option key={p.id} value={p.id}>{p.label || t('set.custom')}</option>)}
            </select>
          </label>
          <label>
            {t('set.baseUrl')}
            <input value={form.baseURL} onChange={set('baseURL')} placeholder="https://…/v1" required />
          </label>
          <label className="span2">
            {t('set.apiKey')} {preset?.keyUrl && <a className="xsmall" href={preset.keyUrl} target="_blank" rel="noreferrer">{t('set.getKey')}</a>}
            <input
              type="password"
              autoComplete="off"
              value={form.apiKey}
              onChange={set('apiKey')}
              placeholder={saved.hasApiKey ? t('set.keySaved', { hint: saved.apiKeyHint }) : t('set.keyPaste')}
            />
          </label>
          {saved.hasApiKey && (
            <label className="span2 check">
              <input type="checkbox" checked={form.clearApiKey} onChange={set('clearApiKey')} /> {t('set.clearKey')}
            </label>
          )}
          <label>
            {t('set.model')}
            <input value={form.model} onChange={set('model')} list="llm-models" placeholder="ex. openai/gpt-oss-120b" required />
          </label>
          <label>
            {t('set.fastModel')}
            <input value={form.fastModel} onChange={set('fastModel')} list="llm-models" placeholder={t('set.fastModelPh')} />
          </label>
          <datalist id="llm-models">{models.map((m) => <option key={m} value={m} />)}</datalist>
          <label>
            {t('set.temperature')}
            <input type="number" min={0} max={2} step={0.1} value={form.temperature} onChange={set('temperature')} />
          </label>
          <label>
            {t('set.maxSteps')}
            <input type="number" min={1} max={10} value={form.maxSteps} onChange={set('maxSteps')} />
          </label>
          <label>
            {t('set.reasoning')}
            <select value={form.reasoningEffort} onChange={set('reasoningEffort')}>
              <option value="low">{t('set.reasoning.low')}</option>
              <option value="medium">{t('set.reasoning.medium')}</option>
              <option value="high">{t('set.reasoning.high')}</option>
              <option value="off">{t('set.reasoning.off')}</option>
            </select>
            <small className="muted">{t('set.reasoning.help')}</small>
          </label>

          {msg && <div className={`alert span2 ${msg.kind === 'ok' ? 'success' : msg.kind === 'info' ? 'info' : ''}`}>{msg.text}</div>}

          <div className="row between span2">
            <button type="button" className="btn ghost" onClick={reset} disabled={busy || saved.source !== 'console'}>{t('set.backToEnv')}</button>
            <span className="row gap8">
              <button type="button" className="btn outline" onClick={test} disabled={busy || !form.baseURL}>{t('set.test')}</button>
              <button className="btn primary" disabled={busy}>{t('common.save')}</button>
            </span>
          </div>
        </form>
      </section>

      {web && <WebSearchCard web={web} onChange={setWeb} />}

      {system && (
        <section className="card pad">
          <h3>{t('set.env')}</h3>
          <table className="table">
            <tbody>
              <tr><td>{t('set.database')}</td><td>{system.database === 'turso' ? t('set.dbTurso') : t('set.dbLocal')}</td></tr>
              <tr><td>{t('set.embeddings')}</td><td>{system.embedding.provider} — {system.embedding.model}</td></tr>
              <tr><td>{t('set.hosting')}</td><td>{system.vercel ? t('set.vercel') : t('set.node')}</td></tr>
              <tr><td>{t('set.langfuse')}</td><td>{system.langfuse ? t('set.on') : t('set.off')}</td></tr>
            </tbody>
          </table>
          <p className="xsmall muted">{t('set.envHint')}</p>
        </section>
      )}
    </div>
  );
}

/** Web search: Tavily key (searches only the trusted humanitarian sites). Without it, servers are usually blocked by DuckDuckGo. */
function WebSearchCard({ web, onChange }: { web: { provider: string; hasTavilyKey: boolean; tavilyHint: string; source: string }; onChange: (w: any) => void }) {
  const { t } = useI18n();
  const [key, setKey] = useState('');
  const [msg, setMsg] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);
  const save = async (clear = false) => {
    try {
      const r = await api<{ web: any }>('/admin/settings/web', { method: 'PUT', body: clear ? { clear: true } : { tavilyKey: key } });
      onChange(r.web);
      setKey('');
      setMsg({ kind: 'ok', text: t(clear ? 'web.removed' : 'web.saved') });
    } catch (e) {
      setMsg({ kind: 'err', text: (e as Error).message });
    }
  };
  return (
    <section className="card pad">
      <div className="row between">
        <h3>{t('web.title')}</h3>
        <span className={`badge ${web.hasTavilyKey ? 'green' : 'grey'}`}>{web.hasTavilyKey ? t('web.on', { hint: web.tavilyHint }) : t('web.off')}</span>
      </div>
      <p className="small muted">{t('web.intro')}</p>
      <form className="form grid2 flush" onSubmit={(e) => { e.preventDefault(); save(); }}>
        <label className="span2">
          {t('web.key')}
          <input type="password" autoComplete="off" placeholder={web.hasTavilyKey ? t('web.keepKey') : 'tvly-…'} value={key} onChange={(e) => setKey(e.target.value)} />
          <small className="muted">
            {t('web.keyHelp')} <a href="https://app.tavily.com" target="_blank" rel="noreferrer">app.tavily.com</a>
          </small>
        </label>
        {msg && <div className={`alert span2 ${msg.kind === 'ok' ? 'success' : ''}`}>{msg.text}</div>}
        <div className="row between span2">
          <button type="button" className="btn ghost" disabled={web.source !== 'console'} onClick={() => save(true)}>{t('web.remove')}</button>
          <button className="btn primary" disabled={!key.trim()}>{t('common.save')}</button>
        </div>
      </form>
    </section>
  );
}
