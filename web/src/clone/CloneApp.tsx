import { useCallback, useEffect, useState } from 'react';
import { Trans, useTranslation } from 'react-i18next';
import { api } from '../api';
import { BrandMark } from '../BrandMark';
import { useBuildStore } from '../build/buildState';
import { toast } from '../feedback/toast';
import { PageTopbar } from '../settings/PageTopbar';
import type { RunInfo } from '../settings/SettingsApp';
import { Channels } from './Channels';
import { Chats } from './Chats';
import { BUILD_HREF, CloneSettings } from './CloneSettings';
import { Drafts } from './Drafts';
import type { Channel, Character, ChatUser, Contact, Draft, DraftEdit } from './types';
import '../assistant/assistant.css';
import '../bots/bots.css';
import '../summary/summary.css';
import './clone.css';

// How often the page asks what came in: drafts, chats and whether the channels are connected.
const POLL_MS = 5000;

type Tab = 'drafts' | 'chats' | 'channels' | 'settings';
const TABS: Tab[] = ['drafts', 'chats', 'channels', 'settings'];

/** The AI clone: what waits for the owner, the clone's chats, the accounts it chats on, and its rules. */
export function CloneApp() {
  const { t } = useTranslation();
  const [run, setRun] = useState<RunInfo | null>(null);
  const [characters, setCharacters] = useState<Character[] | null>(null);
  const [error, setError] = useState('');

  const load = useCallback(async () => {
    setError('');
    try {
      const info = await api.get<RunInfo>('run');
      setRun(info);
      setCharacters(await api.get<Character[]>('v1/characters'));
    } catch (reason) {
      setError((reason as Error).message);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  if (!characters && error)
    return (
      <div className="load-state">
        <BrandMark />
        <h1>{t(($) => $.clone.loadFailed)}</h1>
        <p>{error}</p>
        <button className="wc-btn" type="button" onClick={() => void load()}>
          {t(($) => $.common.retry)}
        </button>
      </div>
    );
  if (!run || !characters)
    return (
      <div className="load-state">
        <BrandMark className="loading-mark" />
        <h1>{t(($) => $.clone.loading)}</h1>
      </div>
    );
  if (!characters.length) return <CreateClone run={run} onCreated={load} />;
  return <Workspace run={run} characters={characters} onCharacterChanged={load} />;
}

function CreateClone({ run, onCreated }: { run: RunInfo; onCreated: () => Promise<void> }) {
  const { t } = useTranslation();
  const [name, setName] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  async function create(event: { preventDefault(): void }) {
    event.preventDefault();
    if (!name.trim()) return;
    setBusy(true);
    setError('');
    try {
      await api.post('v1/characters', { name: name.trim() });
      // On to the clone: the build page need not celebrate the build any more.
      if (run.clone) useBuildStore.getState().see(run.clone.run);
      await onCreated();
    } catch (reason) {
      setError((reason as Error).message);
      setBusy(false);
    }
  }

  return (
    <div className="summary-page">
      <PageTopbar mode="clone" />
      <main className="summary-main clone-main">
        <section className="summary-intro">
          <h1>{t(($) => $.clone.create.title)}</h1>
          <p>{t(($) => $.clone.intro)}</p>
        </section>
        {run.clone ? (
          <form className="assistant-card clone-create" onSubmit={(event) => void create(event)}>
            <div className="wc-field">
              <label className="wc-field__label" htmlFor="clone-name">
                {t(($) => $.clone.create.name)}
              </label>
              <div className="wc-input">
                <input id="clone-name" value={name} maxLength={40} onChange={(e) => setName(e.target.value)} />
              </div>
              <p className="wc-field__hint">{t(($) => $.clone.create.nameHint)}</p>
            </div>
            {(run.clone.level === 'quick' || (run.clone.level === 'full' && !run.style)) && (
              <p className="summary-hint">
                <Trans
                  i18nKey={run.clone.level === 'quick' ? ($) => $.clone.create.quick : ($) => $.clone.create.noStyle}
                  components={{ a: <a className="wc-link" href={BUILD_HREF} /> }}
                />
              </p>
            )}
            {error && (
              <p className="wc-field__hint" data-tone="danger" role="alert">
                {error}
              </p>
            )}
            <div className="assistant-actions">
              <button className="wc-btn wc-btn--primary" type="submit" disabled={busy || !name.trim()}>
                {busy ? t(($) => $.clone.create.busy) : t(($) => $.clone.create.submit)}
              </button>
            </div>
          </form>
        ) : (
          <p className="assistant-card summary-hint">
            <Trans
              i18nKey={($) => $.clone.create.noProfile}
              components={{ a: <a className="wc-link" href={BUILD_HREF} /> }}
            />
          </p>
        )}
      </main>
    </div>
  );
}

function Workspace({
  run,
  characters,
  onCharacterChanged,
}: {
  run: RunInfo;
  characters: Character[];
  onCharacterChanged: () => Promise<void>;
}) {
  const { t } = useTranslation();
  const [characterId, setCharacterId] = useState(characters[0].id);
  const character = characters.find((c) => c.id === characterId) ?? characters[0];
  const [drafts, setDrafts] = useState<Draft[] | null>(null);
  const [users, setUsers] = useState<ChatUser[] | null>(null);
  const [channels, setChannels] = useState<Channel[] | null>(null);
  const [contacts, setContacts] = useState<Contact[]>([]);
  const [tab, setTab] = useState<Tab | null>(null);
  const [chatUser, setChatUser] = useState<string | null>(null);
  // By contact, and here rather than on the drafts tab, so that a look at the chat does not lose them.
  const [edits, setEdits] = useState<Record<string, DraftEdit>>({});
  const [updating, setUpdating] = useState(false);
  const [error, setError] = useState('');

  const refresh = useCallback(async () => {
    const query = `character_id=${encodeURIComponent(character.id)}`;
    try {
      const [found, chats, accounts] = await Promise.all([
        api.get<Draft[]>(`v1/drafts?${query}`),
        api.get<ChatUser[]>(`v1/users?${query}`),
        api.get<Channel[]>(`v1/channels?${query}`),
      ]);
      setDrafts(found);
      setUsers(chats);
      setChannels(accounts);
      setError('');
    } catch (reason) {
      setError((reason as Error).message);
    }
  }, [character.id]);

  const loadContacts = useCallback(async () => {
    try {
      setContacts(await api.get<Contact[]>(`v1/contacts?character_id=${encodeURIComponent(character.id)}`));
    } catch (reason) {
      setError((reason as Error).message);
    }
  }, [character.id]);

  useEffect(() => {
    void refresh();
    void loadContacts();
    const timer = window.setInterval(() => {
      if (document.visibilityState === 'visible') void refresh();
    }, POLL_MS);
    return () => window.clearInterval(timer);
  }, [refresh, loadContacts]);

  // Until the owner picks a tab: what waits for them first, else the chats.
  const shown: Tab = tab ?? (drafts?.length ? 'drafts' : 'chats');

  function openChat(userId: string) {
    setChatUser(userId);
    setTab('chats');
  }

  function edit(userId: string, found: DraftEdit | null) {
    setEdits((current) => {
      const next = { ...current };
      if (found) next[userId] = found;
      else delete next[userId];
      return next;
    });
  }

  // A clone keeps the portrait it was given until it is given another.
  const outdated = Boolean(run.clone && character.profile_run && character.profile_run !== run.clone.run);
  const quick = run.clone?.level === 'quick';
  async function updateProfile() {
    setUpdating(true);
    try {
      await api.post(`v1/characters/${character.id}/profile`);
      if (run.clone) useBuildStore.getState().see(run.clone.run);
      await onCharacterChanged();
      await loadContacts();
      toast(t(($) => $.clone.settings.updated));
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      setUpdating(false);
    }
  }

  return (
    <div className="summary-page">
      <PageTopbar mode="clone" />
      <main className="summary-main clone-main">
        <section className="summary-intro clone-intro">
          <div>
            <h1>{t(($) => $.modes.clone)}</h1>
            <p>{t(($) => $.clone.intro)}</p>
          </div>
          {characters.length > 1 && (
            <div className="wc-seg" role="radiogroup" aria-label={t(($) => $.clone.which)}>
              {characters.map((c) => (
                <button
                  key={c.id}
                  type="button"
                  role="radio"
                  aria-checked={c.id === character.id}
                  onClick={() => {
                    setCharacterId(c.id);
                    setChatUser(null);
                    setEdits({});
                  }}
                >
                  {c.name}
                </button>
              ))}
            </div>
          )}
        </section>
        {error && (
          <div className="summary-error" role="alert">
            <span>{error}</span>
            <button className="wc-btn wc-btn--ghost wc-btn--sm" type="button" onClick={() => void refresh()}>
              {t(($) => $.common.retry)}
            </button>
          </div>
        )}
        {outdated && (
          <p className="clone-suggest clone-outdated" role="status">
            <span>
              {quick
                ? t(($) => $.clone.outdatedQuick)
                : !run.style && character.profile_style
                  ? t(($) => $.clone.outdatedNoStyle)
                  : t(($) => $.clone.outdated)}
            </span>
            <button
              className="wc-btn wc-btn--sm"
              type="button"
              disabled={updating}
              onClick={() => void updateProfile()}
            >
              {quick ? t(($) => $.build.finished.quick.update) : t(($) => $.build.finished.succeeded.updateClone)}
            </button>
          </p>
        )}
        <div className="wc-tabs clone-tabs" role="tablist">
          {TABS.map((name) => (
            <button
              key={name}
              id={`clone-tab-${name}`}
              className="wc-tab"
              type="button"
              role="tab"
              aria-selected={shown === name}
              aria-controls={`clone-panel-${name}`}
              onClick={() => setTab(name)}
            >
              {t(($) => $.clone.tabs[name])}
              {name === 'drafts' && Boolean(drafts?.length) && (
                <span className="wc-count wc-count--you">{drafts!.length}</span>
              )}
            </button>
          ))}
        </div>
        <section id={`clone-panel-${shown}`} role="tabpanel" aria-labelledby={`clone-tab-${shown}`}>
          {shown === 'drafts' && (
            <Drafts
              drafts={drafts}
              edits={edits}
              onEdit={edit}
              users={users ?? []}
              contacts={contacts}
              channels={channels ?? []}
              onChanged={refresh}
              onOpenChat={openChat}
            />
          )}
          {shown === 'chats' && (
            <Chats
              character={character}
              users={users}
              contacts={contacts}
              selected={chatUser}
              onSelect={setChatUser}
              onChanged={async () => {
                await refresh();
                await loadContacts();
              }}
              onOpenDrafts={() => setTab('drafts')}
              onOpenChannels={() => setTab('channels')}
            />
          )}
          {shown === 'channels' && <Channels character={character} channels={channels} onChanged={refresh} />}
          {shown === 'settings' && (
            <CloneSettings
              key={character.id}
              character={character}
              run={run}
              onChanged={async () => {
                await onCharacterChanged();
                await loadContacts();
              }}
            />
          )}
        </section>
      </main>
    </div>
  );
}
