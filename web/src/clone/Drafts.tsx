import { useState } from 'react';
import { RotateCcw, Send } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { api } from '../api';
import { moment } from '../assistant/accessParts';
import { MessageText } from './Thread';
import { userName, type Channel, type ChatUser, type Contact, type Draft } from './types';

/** Replies waiting for the owner: drafts of contacts whose replies wait for them, replies the clone handed to them,
 * and replies that quote the owner's rules. */
export function Drafts(props: {
  drafts: Draft[] | null;
  users: ChatUser[];
  contacts: Contact[];
  channels: Channel[];
  onChanged: () => Promise<void>;
  onOpenChat: (userId: string) => void;
}) {
  const { t } = useTranslation();
  if (!props.drafts) return null;
  if (!props.drafts.length) return <p className="clone-empty">{t(($) => $.clone.drafts.empty)}</p>;
  return (
    <div className="clone-drafts">
      {props.drafts.map((draft) => (
        <DraftCard
          key={draft.run_id}
          draft={draft}
          name={userName(draft, props.contacts) ?? t(($) => $.clone.chats.unnamed)}
          channel={props.channels.find((c) => c.id === draft.channel_id)?.name ?? null}
          onChanged={props.onChanged}
          onOpenChat={() => props.onOpenChat(draft.user_id)}
        />
      ))}
    </div>
  );
}

function DraftCard({
  draft,
  name,
  channel,
  onChanged,
  onOpenChat,
}: {
  draft: Draft;
  name: string;
  channel: string | null;
  onChanged: () => Promise<void>;
  onOpenChat: () => void;
}) {
  const { t } = useTranslation();
  const written = draft.lines.join('\n');
  const [text, setText] = useState(written);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const handed = draft.reason === 'handoff';

  async function act(action: 'approve' | 'regenerate' | 'reject') {
    setBusy(true);
    setError('');
    try {
      // The draft as written goes without a text, so its lines keep the clone's name on them.
      const body = action === 'approve' && text.trim() !== written ? { text } : {};
      await api.post(`v1/drafts/${draft.run_id}/${action}`, body);
      await onChanged();
    } catch (reason) {
      setError((reason as Error).message);
      setBusy(false);
    }
  }

  return (
    <article className="assistant-card clone-draft" aria-label={name}>
      <div className="assistant-card-head">
        <h2>
          <button className="clone-name-link" type="button" onClick={onOpenChat}>
            {name}
          </button>
          <span className="clone-meta">{[channel, moment(draft.created_at)].filter(Boolean).join(' · ')}</span>
        </h2>
        <span className={`assistant-state on${handed ? ' clone wc-clone' : ''}`}>
          {t(($) => $.clone.drafts.reason[draft.reason])}
        </span>
      </div>
      <div className="wc-thread clone-asked">
        {draft.asked.map((message, index) => (
          <div key={index} className="wc-bubble" data-from="other">
            <MessageText message={message} />
          </div>
        ))}
      </div>
      {handed && (
        <p className="summary-hint">
          {draft.handoff_reason && t(($) => $.clone.drafts.handoffReason, { reason: draft.handoff_reason })}{' '}
          {t(($) => $.clone.drafts.paused)}
        </p>
      )}
      {draft.reason === 'leak' && <p className="summary-hint">{t(($) => $.clone.drafts.leakHint)}</p>}
      <div className="wc-field clone-reply">
        <label className="wc-field__label" htmlFor={`draft-${draft.run_id}`}>
          {t(($) => $.clone.drafts.reply)}
        </label>
        <div className="wc-input clone-textarea">
          <textarea
            id={`draft-${draft.run_id}`}
            rows={Math.max(2, Math.min(6, text.split('\n').length))}
            value={text}
            maxLength={4000}
            placeholder={handed ? t(($) => $.clone.drafts.placeholder) : undefined}
            onChange={(event) => setText(event.target.value)}
          />
        </div>
        <p className="wc-field__hint">{t(($) => $.clone.drafts.lineHint)}</p>
      </div>
      {error && (
        <p className="wc-field__hint" data-tone="danger" role="alert">
          {error}
        </p>
      )}
      <div className="assistant-actions">
        <button
          className="wc-btn wc-btn--primary"
          type="button"
          disabled={busy || !text.trim()}
          onClick={() => void act('approve')}
        >
          <Send size={13} strokeWidth={1.8} aria-hidden="true" />
          {t(($) => $.clone.drafts.send)}
        </button>
        <button className="wc-btn" type="button" disabled={busy} onClick={() => void act('regenerate')}>
          <RotateCcw size={13} strokeWidth={1.8} aria-hidden="true" />
          {t(($) => $.clone.drafts.rewrite)}
        </button>
        <button className="wc-btn wc-btn--ghost" type="button" disabled={busy} onClick={() => void act('reject')}>
          {t(($) => $.clone.drafts.skip)}
        </button>
      </div>
    </article>
  );
}
