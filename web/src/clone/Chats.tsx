import { useCallback, useEffect, useState } from 'react';
import { Plus, Send, Trash2 } from 'lucide-react';
import { Trans, useTranslation } from 'react-i18next';
import { api } from '../api';
import { moment } from '../assistant/accessParts';
import { displayProfileText } from '../data';
import { SelectInput } from '../Dropdown';
import { confirm } from '../feedback/confirm';
import { PrivacyBadge } from '../review/privacy';
import { hasEarlier, withEarlier, withLatest } from './messagePages';
import { MessageText, Thread } from './Thread';
import {
  REPLY_MODES,
  TIER_LEVELS,
  TIERS,
  userName,
  type Character,
  type ChatUser,
  type Contact,
  type MemoryFact,
  type Message,
  type ReplyMode,
  type Run,
  type Tier,
} from './types';

const POLL_MS = 5000;
const NO_CONTACT = '-';

/** Everyone the clone chats with, and the chat open beside the list: its settings, its messages and what the clone
 * remembers of it. A trial chat lets the owner speak to the clone as someone else. */
export function Chats(props: {
  character: Character;
  users: ChatUser[] | null;
  contacts: Contact[];
  selected: string | null;
  onSelect: (userId: string | null) => void;
  onChanged: () => Promise<void>;
  onOpenDrafts: () => void;
  onOpenChannels: () => void;
}) {
  const { t } = useTranslation();
  const [creating, setCreating] = useState(false);
  const users = props.users ?? [];
  const selected = users.find((u) => u.id === props.selected) ?? null;
  if (!props.users) return null;

  return (
    <div className="clone-chats">
      <aside className="clone-list" aria-label={t(($) => $.clone.tabs.chats)}>
        <button className="wc-btn wc-btn--sm clone-new" type="button" onClick={() => setCreating(!creating)}>
          <Plus size={13} strokeWidth={1.8} aria-hidden="true" />
          {t(($) => $.clone.chats.newTrial)}
        </button>
        {creating && (
          <TrialForm
            character={props.character}
            contacts={props.contacts}
            onCreated={async (userId) => {
              setCreating(false);
              await props.onChanged();
              props.onSelect(userId);
            }}
          />
        )}
        {!users.length && !creating && (
          <p className="clone-empty">
            <Trans
              i18nKey={($) => $.clone.chats.empty}
              components={{
                a: <button className="wc-link clone-inline" type="button" onClick={props.onOpenChannels} />,
              }}
            />
          </p>
        )}
        <ul>
          {users.map((user) => (
            <li key={user.id}>
              <button
                type="button"
                className="clone-list-item"
                aria-current={user.id === selected?.id ? 'true' : undefined}
                onClick={() => props.onSelect(user.id)}
              >
                <span className="clone-list-head">
                  <strong>{userName(user, props.contacts) ?? t(($) => $.clone.chats.unnamed)}</strong>
                  {user.drafts > 0 && <span className="wc-count wc-count--you">{user.drafts}</span>}
                  {user.last_at && <span className="clone-meta">{moment(user.last_at)}</span>}
                </span>
                <span className="clone-list-sub">
                  {user.external_id
                    ? `${source(user, t)} · ${t(($) => $.clone.chats.modes[user.reply_mode])}`
                    : source(user, t)}
                </span>
                {user.last_content !== null && (
                  <span className="clone-list-last">
                    <MessageText
                      message={{ kind: user.last_kind ?? 'text', content: user.last_content, metadata: null }}
                    />
                  </span>
                )}
              </button>
            </li>
          ))}
        </ul>
      </aside>
      {selected ? (
        <ChatDetail
          key={selected.id}
          character={props.character}
          user={selected}
          contacts={props.contacts}
          onChanged={props.onChanged}
          onOpenDrafts={props.onOpenDrafts}
        />
      ) : (
        users.length > 0 && <p className="clone-empty clone-pick">{t(($) => $.clone.chats.select)}</p>
      )}
    </div>
  );
}

/** Where someone writes from: the chat platform's name, or this page for a trial chat. */
function source(user: ChatUser, t: ReturnType<typeof useTranslation>['t']) {
  return user.external_id ? user.external_id.split(':')[0] : t(($) => $.clone.chats.trial);
}

function TrialForm({
  character,
  contacts,
  onCreated,
}: {
  character: Character;
  contacts: Contact[];
  onCreated: (userId: string) => Promise<void>;
}) {
  const { t } = useTranslation();
  const [nickname, setNickname] = useState('');
  const [contact, setContact] = useState(NO_CONTACT);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  async function create(event: { preventDefault(): void }) {
    event.preventDefault();
    setBusy(true);
    setError('');
    try {
      const user = await api.post<{ id: string }>('v1/users', {
        nickname: nickname.trim(),
        contact_key: contact === NO_CONTACT ? null : contact,
      });
      // The pair's settings start with the defaults; making them puts the trial in the list.
      await api.patch(`v1/users/${user.id}/state`, { character_id: character.id });
      await onCreated(user.id);
    } catch (reason) {
      setError((reason as Error).message);
      setBusy(false);
    }
  }

  return (
    <form className="clone-trial" onSubmit={(event) => void create(event)}>
      <p className="summary-hint clone-lead">{t(($) => $.clone.chats.trialForm.hint)}</p>
      <div className="wc-field">
        <label className="wc-field__label" htmlFor="trial-name">
          {t(($) => $.clone.chats.trialForm.name)}
        </label>
        <div className="wc-input">
          <input id="trial-name" value={nickname} maxLength={40} onChange={(e) => setNickname(e.target.value)} />
        </div>
      </div>
      <div className="wc-field">
        <label className="wc-field__label" htmlFor="trial-contact">
          {t(($) => $.clone.chats.contact)}
        </label>
        <SelectInput id="trial-contact" value={contact} onChange={setContact} options={contactOptions(contacts, t)} />
        <p className="wc-field__hint">{t(($) => $.clone.chats.contactHint)}</p>
      </div>
      {error && (
        <p className="wc-field__hint" data-tone="danger" role="alert">
          {error}
        </p>
      )}
      <button className="wc-btn wc-btn--primary wc-btn--sm" type="submit" disabled={busy || !nickname.trim()}>
        {t(($) => $.clone.chats.trialForm.submit)}
      </button>
    </form>
  );
}

function contactOptions(contacts: Contact[], t: ReturnType<typeof useTranslation>['t']) {
  return [
    { value: NO_CONTACT, label: t(($) => $.clone.chats.noContact) },
    ...contacts.map((c) => ({
      value: c.contact_key,
      label: c.relation
        ? t(($) => $.clone.chats.contactOption, { name: c.name, relation: displayProfileText(c.relation) })
        : c.name,
    })),
  ];
}

function ChatDetail({
  character,
  user,
  contacts,
  onChanged,
  onOpenDrafts,
}: {
  character: Character;
  user: ChatUser;
  contacts: Contact[];
  onChanged: () => Promise<void>;
  onOpenDrafts: () => void;
}) {
  const { t } = useTranslation();
  const [messages, setMessages] = useState<Message[]>([]);
  const [runs, setRuns] = useState<Run[]>([]);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const trial = user.external_id === null;
  const query = `user_id=${encodeURIComponent(user.id)}&character_id=${encodeURIComponent(character.id)}`;

  const load = useCallback(async () => {
    try {
      const [found, latest] = await Promise.all([
        api.get<Message[]>(`v1/chat/messages?${query}`),
        api.get<Run[]>(`v1/runs?${query}`),
      ]);
      setMessages((held) => withLatest(held, found));
      setRuns(latest);
    } catch (reason) {
      setError((reason as Error).message);
    }
  }, [query]);

  useEffect(() => {
    void load();
    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') void load();
    }, POLL_MS);
    return () => window.clearInterval(timer);
  }, [load]);

  async function loadEarlier() {
    setError('');
    try {
      const page = await api.get<Message[]>(`v1/chat/messages?${query}&before=${messages[0].sequence_no}`);
      setMessages((held) => withEarlier(held, page));
    } catch (reason) {
      setError((reason as Error).message);
    }
  }
  const onEarlier = hasEarlier(messages) ? loadEarlier : undefined;

  async function change(request: () => Promise<unknown>) {
    setBusy(true);
    setError('');
    try {
      await request();
      await onChanged();
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const setState = (changes: { reply_mode?: ReplyMode; disclosure_tier?: Tier }) =>
    change(() => api.patch(`v1/users/${user.id}/state`, { character_id: character.id, ...changes }));
  const bind = (contactKey: string | null) =>
    change(() => api.put(`v1/users/${user.id}/contact`, { contact_key: contactKey }));
  const suggested = user.contact_key ? null : contacts.find((c) => c.suggested_user_ids.includes(user.id));
  const name = userName(user, contacts) ?? t(($) => $.clone.chats.unnamed);
  // Those left to the owner wait among the drafts, and show here why.
  const failed = runs.filter((r) => r.status === 'failed' || (r.status === 'pending_approval' && r.error_code));
  const coming =
    trial || user.reply_mode !== 'off'
      ? runs.find((r) => r.status === 'waiting' || r.status === 'generating')
      : undefined;
  // A draft is written as soon as the contact pauses; a reply on its own waits as long as the owner would.
  const next =
    coming &&
    (coming.status === 'waiting' && user.reply_mode === 'auto'
      ? t(($) => $.clone.chats.later)
      : t(($) => $.clone.chats.typing));

  return (
    <section className="clone-detail" aria-label={name}>
      <header className="clone-detail-head">
        <h2>{name}</h2>
        <span className="clone-meta">{source(user, t)}</span>
      </header>
      {user.paused && (
        <p className="assistant-strip clone" role="status">
          <span className="wc-clone" aria-hidden="true" />
          <span>
            <Trans
              i18nKey={($) => $.clone.chats.paused}
              components={{ a: <button className="wc-link clone-inline" type="button" onClick={onOpenDrafts} /> }}
            />
          </span>
        </p>
      )}
      {suggested && (
        <p className="clone-suggest" role="status">
          <span>{t(($) => $.clone.chats.suggest, { name: suggested.name })}</span>
          <button
            className="wc-btn wc-btn--sm"
            type="button"
            disabled={busy}
            onClick={() => void bind(suggested.contact_key)}
          >
            {t(($) => $.clone.chats.confirmSuggest)}
          </button>
        </p>
      )}
      <div className="clone-settings-row">
        {!trial && (
          <div className="wc-field">
            <label className="wc-field__label" htmlFor="pair-mode">
              {t(($) => $.clone.chats.replyMode)}
            </label>
            <SelectInput
              id="pair-mode"
              value={user.reply_mode}
              disabled={busy}
              onChange={(value) => void setState({ reply_mode: value as ReplyMode })}
              options={REPLY_MODES.map((mode) => ({ value: mode, label: t(($) => $.clone.chats.modes[mode]) }))}
            />
          </div>
        )}
        <div className="wc-field">
          <label className="wc-field__label" htmlFor="pair-tier">
            {t(($) => $.clone.chats.tier)}
          </label>
          <SelectInput
            id="pair-tier"
            value={user.disclosure_tier}
            disabled={busy}
            onChange={(value) => void setState({ disclosure_tier: value as Tier })}
            options={TIERS.map((tier) => ({ value: tier, label: t(($) => $.clone.chats.tiers[tier]) }))}
          />
          <p className="wc-field__hint">
            {t(($) => $.clone.chats.tierHint, {
              levels: TIER_LEVELS[user.disclosure_tier]
                .map((level) => t(($) => $.privacy.levels[level].label))
                .join(t(($) => $.common.listSeparator)),
            })}
          </p>
        </div>
        <div className="wc-field">
          <label className="wc-field__label" htmlFor="pair-contact">
            {t(($) => $.clone.chats.contact)}
          </label>
          <SelectInput
            id="pair-contact"
            value={user.contact_key ?? NO_CONTACT}
            disabled={busy}
            onChange={(value) => void bind(value === NO_CONTACT ? null : value)}
            options={contactOptions(contacts, t)}
          />
          <p className="wc-field__hint">{t(($) => $.clone.chats.contactHint)}</p>
        </div>
      </div>
      {error && (
        <p className="wc-field__hint" data-tone="danger" role="alert">
          {error}
        </p>
      )}
      {trial ? (
        <TrialChat
          character={character}
          user={user}
          name={name}
          messages={messages}
          failed={failed}
          next={next}
          onEarlier={onEarlier}
          onSent={load}
        />
      ) : (
        <Thread messages={messages} failed={failed} next={next} onEarlier={onEarlier} />
      )}
      <Memories character={character} user={user} />
    </section>
  );
}

/** The owner speaking to the clone as a trial contact: the clone answers at once, whatever the reply mode. */
function TrialChat({
  character,
  user,
  name,
  messages,
  failed,
  next,
  onEarlier,
  onSent,
}: {
  character: Character;
  user: ChatUser;
  name: string;
  messages: Message[];
  failed: Run[];
  next?: string;
  onEarlier?: () => Promise<void>;
  onSent: () => Promise<void>;
}) {
  const { t } = useTranslation();
  const [text, setText] = useState('');
  const [asked, setAsked] = useState('');
  const [error, setError] = useState('');

  async function send(event?: { preventDefault(): void }) {
    event?.preventDefault();
    const message = text.trim();
    if (!message || asked) return;
    setAsked(message);
    setText('');
    setError('');
    try {
      await api.post('v1/chat', { user_id: user.id, character_id: character.id, message });
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      await onSent();
      setAsked('');
    }
  }

  return (
    <>
      <Thread messages={messages} failed={failed} asked={asked} next={next} onEarlier={onEarlier} />
      {error && (
        <p className="wc-field__hint" data-tone="danger" role="alert">
          {error}
        </p>
      )}
      <form className="playground-form" onSubmit={(event) => void send(event)}>
        <div className="wc-input">
          <textarea
            rows={2}
            value={text}
            maxLength={4000}
            placeholder={t(($) => $.clone.chats.trialPlaceholder, { name })}
            aria-label={t(($) => $.clone.chats.trialPlaceholder, { name })}
            onChange={(event) => setText(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) void send(event);
            }}
          />
        </div>
        <button type="submit" className="wc-btn wc-btn--primary" disabled={Boolean(asked) || !text.trim()}>
          <Send size={13} strokeWidth={1.8} aria-hidden="true" />
          {t(($) => $.clone.chats.send)}
        </button>
      </form>
    </>
  );
}

/** What the clone took down about this contact in its nightly tidy-ups; the owner can drop what is wrong. */
function Memories({ character, user }: { character: Character; user: ChatUser }) {
  const { t } = useTranslation();
  const [facts, setFacts] = useState<MemoryFact[] | null>(null);
  const [error, setError] = useState('');
  const query = `user_id=${encodeURIComponent(user.id)}&character_id=${encodeURIComponent(character.id)}`;

  const load = useCallback(async () => {
    try {
      setFacts(await api.get<MemoryFact[]>(`v1/memory/facts?${query}`));
    } catch (reason) {
      setError((reason as Error).message);
    }
  }, [query]);

  useEffect(() => {
    void load();
  }, [load]);

  async function remove(fact: MemoryFact) {
    const ok = await confirm({
      title: t(($) => $.clone.memory.confirmTitle),
      body: displayProfileText(fact.value),
      action: t(($) => $.common.delete),
      tone: 'danger',
    });
    if (!ok) return;
    try {
      await api.delete(`v1/memory/facts/${fact.id}`);
      await load();
    } catch (reason) {
      setError((reason as Error).message);
    }
  }

  const active = (facts ?? []).filter((f) => f.status === 'active');
  return (
    <details className="clone-memory">
      <summary>
        {t(($) => $.clone.memory.title)}
        <span className="wc-count">{active.length}</span>
      </summary>
      {error && (
        <p className="wc-field__hint" data-tone="danger" role="alert">
          {error}
        </p>
      )}
      {facts && !active.length && <p className="summary-hint">{t(($) => $.clone.memory.empty)}</p>}
      <ul>
        {active.map((fact) => (
          <li key={fact.id}>
            <PrivacyBadge level={fact.sensitivity} />
            <span className="clone-memory-text">{displayProfileText(fact.value)}</span>
            <span className="clone-meta">{moment(fact.created_at)}</span>
            <button
              className="wc-iconbtn wc-iconbtn--sm"
              type="button"
              aria-label={t(($) => $.common.delete)}
              title={t(($) => $.common.delete)}
              onClick={() => void remove(fact)}
            >
              <Trash2 size={14} strokeWidth={1.8} />
            </button>
          </li>
        ))}
      </ul>
    </details>
  );
}
