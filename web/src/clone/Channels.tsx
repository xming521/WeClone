import { useState } from 'react';
import { Download, Plus, RefreshCw } from 'lucide-react';
import { Trans, useTranslation } from 'react-i18next';
import { api } from '../api';
import { CopyField } from '../assistant/accessParts';
import { SelectInput } from '../Dropdown';
import { confirm } from '../feedback/confirm';
import type { Channel, Character, Strategy } from './types';

const DEFAULT = 'default';

/** The address an adapter connects to for a channel, as this page reaches the server. */
function socketUrl(channelId: string) {
  const scheme = window.location.protocol === 'https:' ? 'wss' : 'ws';
  return `${scheme}://${window.location.host}/api/v1/channels/${channelId}/ws`;
}

/** Whether this page is open at an address that means another machine inside a container. */
const loopback = ['localhost', '127.0.0.1', '[::1]'].includes(window.location.hostname);

/** The chat accounts the clone is reached on. Each one's adapter connects with the channel's own token. */
export function Channels({
  character,
  channels,
  onChanged,
}: {
  character: Character;
  channels: Channel[] | null;
  onChanged: () => Promise<void>;
}) {
  const { t, i18n } = useTranslation();
  const [name, setName] = useState('');
  const [adding, setAdding] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  // The token just made, shown this once, with the channel it is for.
  const [created, setCreated] = useState<{ channelId: string; token: string } | null>(null);

  async function run(request: () => Promise<unknown>) {
    setBusy(true);
    setError('');
    try {
      await request();
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      setBusy(false);
      await onChanged();
    }
  }

  function add(event: { preventDefault(): void }) {
    event.preventDefault();
    void run(async () => {
      const made = await api.post<Channel & { token: string }>('v1/channels', {
        character_id: character.id,
        name: name.trim(),
      });
      setCreated({ channelId: made.id, token: made.token });
      setName('');
      setAdding(false);
    });
  }

  async function reissue(channel: Channel) {
    const ok = await confirm({
      title: t(($) => $.clone.channels.confirmReissueTitle),
      body: t(($) => $.clone.channels.confirmReissue),
      action: t(($) => $.access.token.reissue),
      tone: 'danger',
    });
    if (!ok) return;
    void run(async () => {
      const { token } = await api.post<{ token: string }>(`v1/channels/${channel.id}/token`);
      setCreated({ channelId: channel.id, token });
    });
  }

  async function remove(channel: Channel) {
    const ok = await confirm({
      title: t(($) => $.clone.channels.confirmRemoveTitle, { name: channel.name }),
      body: t(($) => $.clone.channels.confirmRemove),
      action: t(($) => $.clone.channels.remove),
      tone: 'danger',
    });
    if (!ok) return;
    void run(async () => {
      await api.delete(`v1/channels/${channel.id}`);
      if (created?.channelId === channel.id) setCreated(null);
    });
  }

  const setStrategy = (channel: Channel, value: string) =>
    void run(() =>
      api.patch(`v1/channels/${channel.id}`, { strategy: value === DEFAULT ? null : (value as Strategy) }),
    );

  const setNotice = (channel: Channel, on: boolean) =>
    void run(() => api.patch(`v1/channels/${channel.id}`, { ai_notice: on }));

  if (!channels) return null;
  const locale = i18n.language.startsWith('zh') ? 'zh' : 'en';
  const docs = <a className="wc-link" href={t(($) => $.docs.cloneChannel)} target="_blank" rel="noreferrer" />;
  return (
    <div className="clone-channels">
      <p className="summary-hint clone-lead">
        <Trans i18nKey={($) => $.clone.channels.intro} components={{ a: docs }} />
      </p>
      {error && (
        <p className="wc-field__hint" data-tone="danger" role="alert">
          {error}
        </p>
      )}
      {channels.map((channel) => {
        // Known once the plugin has connected: a platform that cannot push answers each message right away.
        const pushless = channel.platform !== null && !channel.can_push;
        return (
          <section
            key={channel.id}
            className={`assistant-card${created?.channelId === channel.id ? ' assistant-created' : ''}`}
            aria-label={channel.name}
          >
            <div className="assistant-card-head">
              <h2>
                {channel.name}
                {channel.platform && <span className="clone-meta">{channel.platform}</span>}
              </h2>
              <span className={`assistant-state${channel.connected ? ' on clone wc-clone' : ''}`}>
                {channel.connected ? t(($) => $.clone.channels.connected) : t(($) => $.clone.channels.disconnected)}
              </span>
            </div>
            {created?.channelId === channel.id ? (
              <div className="assistant-setup">
                <p className="summary-hint">{t(($) => $.clone.channels.setup.once)}</p>
                <CopyField label={t(($) => $.clone.channels.setup.address)} text={socketUrl(channel.id)} />
                <p className="summary-hint">{t(($) => $.clone.channels.setup.token)}</p>
                <CopyField label={t(($) => $.access.token.title)} text={created.token} />
                {loopback && (
                  <p className="summary-hint">
                    <Trans i18nKey={($) => $.clone.channels.setup.docker} components={{ a: docs }} />
                  </p>
                )}
                <button className="wc-btn assistant-done" type="button" onClick={() => setCreated(null)}>
                  {t(($) => $.assistant.setup.done)}
                </button>
              </div>
            ) : (
              !channel.platform && <p className="summary-hint">{t(($) => $.clone.channels.never)}</p>
            )}
            <div className="wc-field clone-strategy">
              <label className="wc-field__label" htmlFor={`strategy-${channel.id}`}>
                {t(($) => $.clone.channels.strategy)}
              </label>
              <SelectInput
                id={`strategy-${channel.id}`}
                value={pushless ? 'immediate' : (channel.strategy ?? DEFAULT)}
                disabled={busy || pushless}
                onChange={(value) => setStrategy(channel, value)}
                options={[
                  {
                    value: DEFAULT,
                    label: t(($) => $.clone.channels.strategyDefault, {
                      strategy: t(($) => $.clone.channels.strategies[channel.default_strategy]),
                    }),
                  },
                  { value: 'im', label: t(($) => $.clone.channels.strategies.im) },
                  { value: 'immediate', label: t(($) => $.clone.channels.strategies.immediate) },
                ]}
              />
              <p className="wc-field__hint">
                {pushless ? t(($) => $.clone.channels.cannotPush) : t(($) => $.clone.channels.strategyHint)}
              </p>
            </div>
            <div className="wc-field clone-ai-notice">
              <label className="wc-check">
                <input
                  type="checkbox"
                  checked={channel.ai_notice}
                  disabled={busy}
                  aria-describedby={channel.ai_notice ? `notice-${channel.id}` : undefined}
                  onChange={(event) => setNotice(channel, event.target.checked)}
                />
                <span className="wc-check__box" aria-hidden="true" />
                {t(($) => $.clone.channels.aiNotice)}
              </label>
              {channel.ai_notice && (
                <p className="wc-field__hint" id={`notice-${channel.id}`}>
                  {t(($) => $.clone.channels.aiNoticeHint, { text: channel.notice_texts[locale] })}
                </p>
              )}
            </div>
            <div className="assistant-actions">
              <button className="wc-btn" type="button" disabled={busy} onClick={() => void reissue(channel)}>
                <RefreshCw size={14} strokeWidth={1.8} aria-hidden="true" />
                {t(($) => $.clone.channels.reissue)}
              </button>
              <button
                className="wc-btn wc-btn--danger"
                type="button"
                disabled={busy}
                onClick={() => void remove(channel)}
              >
                {t(($) => $.clone.channels.remove)}
              </button>
            </div>
          </section>
        );
      })}
      {adding && (
        <form className="assistant-card clone-add" onSubmit={add}>
          <div className="wc-field">
            <label className="wc-field__label" htmlFor="channel-name">
              {t(($) => $.clone.channels.name)}
            </label>
            <div className="wc-input">
              <input
                id="channel-name"
                value={name}
                maxLength={40}
                placeholder={t(($) => $.clone.channels.namePlaceholder)}
                onChange={(event) => setName(event.target.value)}
              />
            </div>
          </div>
          <div className="assistant-actions">
            <button className="wc-btn wc-btn--primary" type="submit" disabled={busy || !name.trim()}>
              {t(($) => $.clone.channels.add)}
            </button>
            <button className="wc-btn wc-btn--ghost" type="button" onClick={() => setAdding(false)}>
              {t(($) => $.common.cancel)}
            </button>
          </div>
        </form>
      )}
      <div className="clone-channel-actions">
        {!adding && (
          <button
            className={`wc-btn${channels.length ? '' : ' wc-btn--primary'}`}
            type="button"
            onClick={() => setAdding(true)}
          >
            <Plus size={14} strokeWidth={1.8} aria-hidden="true" />
            {t(($) => $.clone.channels.add)}
          </button>
        )}
        <a className="wc-btn wc-btn--ghost" href="/api/v1/channels/astrbot-plugin.zip" download>
          <Download size={14} strokeWidth={1.8} aria-hidden="true" />
          {t(($) => $.clone.channels.plugin)}
        </a>
      </div>
    </div>
  );
}
