import { Fragment, useLayoutEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { moment } from '../assistant/accessParts';
import type { Message, Run } from './types';

const KINDS = ['sticker', 'image', 'voice', 'video', 'file'] as const;
// A time shows above a message said this long after the one before, as chat apps mark a new stretch of talk.
const GAP_MS = 10 * 60 * 1000;
// Within this many pixels of its end, the thread follows what is new.
const END_PX = 40;

/** A message's text; what is not text, such as a picture, as a mark, and a quote above the reply to it. */
export function MessageText({
  message,
}: {
  message: { kind: string; content: string; metadata: { quote?: string } | null };
}) {
  const { t } = useTranslation();
  if (message.kind === 'text' || message.kind === 'notice') return <>{message.content}</>;
  if (message.kind === 'quote')
    return (
      <>
        {message.metadata?.quote && <span className="clone-quote">{message.metadata.quote}</span>}
        {message.content}
      </>
    );
  const kind = KINDS.find((k) => k === message.kind);
  return (
    <span className="clone-kind">
      {kind ? t(($) => $.clone.chats.kinds[kind]) : t(($) => $.clone.chats.kinds.other)}
    </span>
  );
}

function said(message: Message) {
  return message.sent_at ?? message.due_at ?? message.created_at;
}

/** The clone's chat with one contact: what each side said, the clone's messages still to go, and the replies that
 * failed, by their error only. `asked` is what the owner has just sent in a trial chat and waits for an answer to;
 * `next` says that a reply is on its way; `onEarlier` loads the messages before these, when there are any. */
export function Thread({
  messages,
  failed,
  asked,
  next,
  onEarlier,
}: {
  messages: Message[];
  failed: Run[];
  asked?: string;
  next?: string;
  onEarlier?: () => Promise<void>;
}) {
  const { t } = useTranslation();
  const ref = useRef<HTMLDivElement>(null);
  // How far the top of the view is from the thread's end, which stays the same as earlier messages come in above it.
  const fromEnd = useRef(0);
  const atEnd = useRef(true);
  const [loading, setLoading] = useState(false);
  const shown = messages.filter((m) => m.status !== 'cancelled');
  // A failure from before the messages loaded shows once they reach back to it.
  const since = onEarlier ? messages[0].created_at : '';
  const items = [
    ...shown.map((message) => ({ at: said(message), message, run: null as Run | null })),
    ...failed
      .filter((run) => run.created_at >= since)
      .map((run) => ({ at: run.created_at, message: null as Message | null, run })),
  ].sort((a, b) => a.at.localeCompare(b.at));
  const last = items[items.length - 1];
  const lastId = last && (last.message?.id ?? last.run!.id);

  function measure() {
    const thread = ref.current;
    if (!thread) return;
    fromEnd.current = thread.scrollHeight - thread.scrollTop;
    atEnd.current = fromEnd.current - thread.clientHeight < END_PX;
  }
  const firstId = messages[0]?.id;
  useLayoutEffect(() => {
    const thread = ref.current;
    if (thread) thread.scrollTop = thread.scrollHeight - fromEnd.current;
  }, [firstId]);
  useLayoutEffect(() => {
    const thread = ref.current;
    if (thread && (asked || atEnd.current)) thread.scrollTop = thread.scrollHeight;
  }, [lastId, asked, next]);
  useLayoutEffect(measure);

  async function loadEarlier() {
    setLoading(true);
    await onEarlier?.();
    setLoading(false);
  }

  return (
    <div className="wc-thread clone-thread" ref={ref} aria-live="polite" onScroll={measure}>
      {onEarlier && (
        <button
          className="wc-btn wc-btn--ghost wc-btn--sm clone-earlier"
          type="button"
          disabled={loading}
          onClick={() => void loadEarlier()}
        >
          {t(($) => $.clone.chats.earlier)}
        </button>
      )}
      {!items.length && <p className="playground-empty">{t(($) => $.clone.chats.noMessages)}</p>}
      {items.map(({ at, message, run }, index) => {
        const before = index ? items[index - 1].at : null;
        const mark = !before || new Date(at).getTime() - new Date(before).getTime() > GAP_MS;
        return (
          <Fragment key={message?.id ?? run!.id}>
            {mark && <p className="clone-time">{moment(at)}</p>}
            {run && <FailedRun run={run} />}
            {message && <Bubble message={message} />}
          </Fragment>
        );
      })}
      {asked && !messages.some((m) => m.author === 'contact' && m.content === asked) && (
        <div className="wc-bubble" data-from="other">
          {asked}
        </div>
      )}
      {(asked || next) && (
        <p className="clone-note ours playground-typing">{asked ? t(($) => $.clone.chats.typing) : next}</p>
      )}
    </div>
  );
}

function Bubble({ message }: { message: Message }) {
  const { t } = useTranslation();
  const ours = message.author !== 'contact';
  const waiting = message.status === 'planned' || message.status === 'pending_approval' || message.status === 'sending';
  let status = '';
  if (message.status === 'planned' && message.due_at)
    status = t(($) => $.clone.chats.status.planned, { time: moment(message.due_at) });
  else if (message.status === 'pending_approval') status = t(($) => $.clone.chats.status.pending_approval);
  else if (message.status === 'sending') status = t(($) => $.clone.chats.status.sending);
  else if (message.status === 'unknown') status = t(($) => $.clone.chats.status.unknown);
  else if (message.status === 'failed') status = t(($) => $.clone.chats.status.failed);
  // Sent by the program, or asked of it: no part of the chat as the clone sees it.
  const notice = message.kind === 'notice';
  const notes = [message.author === 'owner' ? t(($) => $.clone.chats.byYou) : '', status].filter(Boolean);
  return (
    <>
      <div
        className={`wc-bubble${notice ? ' clone-notice' : message.author === 'clone' ? ' playground-clone' : ''}${waiting ? ' clone-waiting' : ''}`}
        data-from={ours ? 'you' : 'other'}
      >
        <MessageText message={message} />
      </div>
      {notes.length > 0 && (
        <p
          className={`clone-note${ours ? ' ours' : ''}`}
          data-tone={message.status === 'failed' ? 'danger' : undefined}
        >
          {notes.join(' · ')}
        </p>
      )}
    </>
  );
}

const RUN_ERRORS = [
  'model_unavailable',
  'codex_unavailable',
  'generation_failed',
  'empty_reply',
  'send_failed',
] as const;

function FailedRun({ run }: { run: Run }) {
  return (
    <p className="clone-note ours" data-tone="danger">
      <RunError code={run.error_code} />
    </p>
  );
}

/** Why a reply did not go out, with the way to the settings when that is what it takes. */
export function RunError({ code }: { code: string | null }) {
  const { t } = useTranslation();
  const known = RUN_ERRORS.find((item) => item === code);
  const reason = known
    ? t(($) => $.clone.chats.runErrors[known])
    : t(($) => $.clone.chats.runErrors.other, { code: code ?? '' });
  return (
    <>
      {t(($) => $.clone.chats.failedRun, { reason })}
      {known === 'model_unavailable' && (
        <>
          {' '}
          <a className="wc-link" href="#/settings">
            {t(($) => $.clone.chats.modelSettings)}
          </a>
        </>
      )}
    </>
  );
}
