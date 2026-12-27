import { useState } from 'react';
import { RotateCcw, Send } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { api } from '../api';
import { moment } from '../assistant/accessParts';
import { draftCards } from './draftCards';
import { MessageText, RunError } from './Thread';
import { userName, type Channel, type ChatUser, type Contact, type Draft, type DraftEdit } from './types';

/** Replies waiting for the owner: drafts of contacts whose replies wait for them, replies the clone handed to them,
 * replies that quote the owner's rules, and those the clone could not write or send.
 *
 * A contact that writes again has its draft written again, under a new run. What the owner has typed meanwhile stays,
 * by contact: on a card of its own until the new draft is there, then on that one. */
export function Drafts(props: {
  drafts: Draft[] | null;
  edits: Record<string, DraftEdit>;
  onEdit: (userId: string, edit: DraftEdit | null) => void;
  users: ChatUser[];
  contacts: Contact[];
  channels: Channel[];
  onChanged: () => Promise<void>;
  onOpenChat: (userId: string) => void;
}) {
  const { t } = useTranslation();
  const { drafts, edits } = props;
  if (!drafts) return null;
  const cards = draftCards(drafts, edits);
  if (!cards.length) return <p className="clone-empty">{t(($) => $.clone.drafts.empty)}</p>;
  return (
    <div className="clone-drafts">
      {cards.map(({ key, draft, edit, gone }) => (
        <DraftCard
          key={key}
          draft={draft}
          edit={edit}
          gone={gone}
          name={userName(draft, props.contacts) ?? t(($) => $.clone.chats.unnamed)}
          channel={props.channels.find((c) => c.id === draft.channel_id)?.name ?? null}
          onEdit={(found) => props.onEdit(draft.user_id, found)}
          onChanged={props.onChanged}
          onOpenChat={() => props.onOpenChat(draft.user_id)}
        />
      ))}
    </div>
  );
}

function DraftCard({
  draft,
  edit,
  gone,
  name,
  channel,
  onEdit,
  onChanged,
  onOpenChat,
}: {
  draft: Draft;
  edit: DraftEdit | null;
  /** The draft is being written again: there is nothing to send yet. */
  gone: boolean;
  name: string;
  channel: string | null;
  onEdit: (edit: DraftEdit | null) => void;
  onChanged: () => Promise<void>;
  onOpenChat: () => void;
}) {
  const { t } = useTranslation();
  const written = draft.lines.join('\n');
  const text = edit ? edit.text : written;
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
      onEdit(null);
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      await onChanged();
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
          {t(($) => $.clone.drafts.reason[draft.error_code ? 'failed' : draft.reason])}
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
      {draft.error_code && (
        <p className="summary-hint">
          <RunError code={draft.error_code} />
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
            placeholder={draft.lines.length ? undefined : t(($) => $.clone.drafts.placeholder)}
            onChange={(event) => onEdit({ draft: edit?.draft ?? draft, text: event.target.value })}
          />
        </div>
        {(gone || (edit && edit.draft.run_id !== draft.run_id)) && (
          <p className="clone-suggest" role="status">
            <span>{gone ? t(($) => $.clone.drafts.rewriting) : t(($) => $.clone.drafts.rewritten)}</span>
            <button className="wc-btn wc-btn--sm" type="button" disabled={busy} onClick={() => onEdit(null)}>
              {gone ? t(($) => $.clone.drafts.discard) : t(($) => $.clone.drafts.takeNew)}
            </button>
          </p>
        )}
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
          disabled={busy || gone || !text.trim()}
          onClick={() => void act('approve')}
        >
          <Send size={13} strokeWidth={1.8} aria-hidden="true" />
          {t(($) => $.clone.drafts.send)}
        </button>
        <button className="wc-btn" type="button" disabled={busy || gone} onClick={() => void act('regenerate')}>
          <RotateCcw size={13} strokeWidth={1.8} aria-hidden="true" />
          {t(($) => $.clone.drafts.rewrite)}
        </button>
        <button
          className="wc-btn wc-btn--ghost"
          type="button"
          disabled={busy || gone}
          onClick={() => void act('reject')}
        >
          {t(($) => $.clone.drafts.skip)}
        </button>
      </div>
    </article>
  );
}
