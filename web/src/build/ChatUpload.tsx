import { useId, useState, type DragEvent } from 'react';
import { CircleCheck, FileSpreadsheet, FolderUp, LoaderCircle } from 'lucide-react';
import { Trans, useTranslation } from 'react-i18next';
import { api, ApiError, errorCode } from '../api';
import i18n from '../i18n';
import { TelegramIcon, WhatsAppIcon } from './SourceIcons';
import { droppedFiles, pickedFiles, type Picked, type Source, type UploadResult } from './upload';

const SOURCES: Source[] = ['whatsapp', 'telegram', 'csv'];
const SOURCE_KEY = 'weclone.build.source';
/** Each source's section of the page on preparing data. */
const DOCS = {
  zh: {
    page: 'https://docs.weclone.love/zh/docs/deploy/export-chat-history',
    // The heading 通用 CSV 格式, percent-encoded as the page's address has it.
    anchors: { whatsapp: 'whatsapp', telegram: 'telegram', csv: '%E9%80%9A%E7%94%A8-csv-%E6%A0%BC%E5%BC%8F' },
  },
  en: {
    page: 'https://docs.weclone.love/en/docs/deploy/export-chat-history',
    anchors: { whatsapp: 'whatsapp', telegram: 'telegram', csv: 'generic-csv-format' },
  },
} satisfies Record<string, { page: string; anchors: Record<Source, string> }>;
/** What each source's files are picked as: WhatsApp's are files, a Telegram export and CSV chats are folders too. */
const PICK: Record<Source, { accept: string; folder: boolean }> = {
  whatsapp: { accept: '.zip,application/zip,.txt,text/plain,.crypt15,.vcf,text/vcard', folder: false },
  telegram: { accept: '.json,application/json,.zip,application/zip', folder: true },
  csv: { accept: '.zip,application/zip', folder: true },
};

function readSource(): Source {
  try {
    const saved = localStorage.getItem(SOURCE_KEY);
    return SOURCES.find((source) => source === saved) ?? 'whatsapp';
  } catch {
    return 'whatsapp';
  }
}

function SourceIcon({ source, size }: { source: Source; size: number }) {
  if (source === 'whatsapp') return <WhatsAppIcon size={size} />;
  if (source === 'telegram') return <TelegramIcon size={size} />;
  return <FileSpreadsheet size={size} strokeWidth={1.8} aria-hidden="true" />;
}

/** What an app's upload is asked for before its chats are placed: the WhatsApp backup's key, and your name in chats
 * exported one by one. */
interface Answers {
  whatsapp_key?: string;
  whatsapp_owner?: string;
  telegram_owner?: string;
}
type OwnerField = 'whatsapp_owner' | 'telegram_owner';

function discard(id: string) {
  void api.delete(`data/uploads/${id}`).catch(() => undefined);
}

/** Sends the files one by one and returns the upload, to finish. `onProgress` hears the bytes sent so far. */
export async function sendFiles(files: Picked[], onProgress: (sent: number) => void): Promise<string> {
  const { id } = await api.post<{ id: string }>('data/uploads');
  let sent = 0;
  try {
    for (const { path, file } of files) {
      await api.put(`data/uploads/${id}/files?${new URLSearchParams({ path })}`, file);
      sent += file.size;
      onProgress(sent);
    }
  } catch (reason) {
    discard(id);
    throw reason;
  }
  return id;
}

/** The key as WhatsApp shows it, in groups of four: 64 hexadecimal digits once the spaces go. */
function keyDigits(text: string): string {
  return text.replace(/[\s-]/g, '');
}

function size(bytes: number): string {
  return new Intl.NumberFormat(i18n.language, {
    style: 'unit',
    unit: 'megabyte',
    maximumFractionDigits: 1,
  }).format(bytes / 1e6);
}

type Upload =
  | { state: 'idle' }
  | { state: 'sending'; sent: number; total: number }
  | { state: 'reading' }
  | { state: 'key'; id: string; answers: Answers; wrong: boolean }
  | { state: 'owner'; id: string; answers: Answers; field: OwnerField; names: string[] }
  | { state: 'done'; result: UploadResult }
  | { state: 'failed'; message: string };

/** The sources to pick from, each with the chats uploaded from it, and the box their files are picked or dropped on,
 * which says what the picked source's files are. Any source's files are read wherever they are dropped; they replace
 * the chats uploaded before from their own source, which the title says once there are some. An app's upload may
 * first ask for the WhatsApp backup's key or which name is yours. With no chats yet (`empty`) the box is the step's
 * one task and stands larger. */
export function ChatUpload({
  disabled,
  empty,
  onUploaded,
}: {
  disabled: boolean;
  empty: boolean;
  onUploaded: () => void;
}) {
  const { t } = useTranslation();
  const [upload, setUpload] = useState<Upload>({ state: 'idle' });
  const [source, setSource] = useState(readSource);
  // The chats uploaded from each source on this visit: the page clears the ones of earlier visits.
  const [counts, setCounts] = useState<UploadResult['sources']>({});
  const [over, setOver] = useState(false);
  const [key, setKey] = useState('');
  const keyId = useId();
  const ownerId = useId();
  // Sending, reading, or waiting for an answer: another upload waits until this one is done or cancelled.
  const sending = !['idle', 'done', 'failed'].includes(upload.state);

  async function finish(id: string, answers: Answers) {
    setUpload({ state: 'reading' });
    try {
      const result = await api.post<UploadResult>(`data/uploads/${id}/done`, answers);
      setKey('');
      setUpload({ state: 'done', result });
      setCounts(result.sources);
      onUploaded();
    } catch (reason) {
      const code = errorCode(reason);
      // The upload stays open for the answer. A wrong key stays in the field to be corrected; once the key is
      // taken, or the upload ends, the field is cleared.
      if (code === 'whatsapp_key_missing' || code === 'whatsapp_key_wrong')
        setUpload({ state: 'key', id, answers, wrong: code === 'whatsapp_key_wrong' });
      else if (code === 'whatsapp_owner_unknown' || code === 'telegram_owner_unknown') {
        setKey('');
        const field = code === 'whatsapp_owner_unknown' ? 'whatsapp_owner' : 'telegram_owner';
        setUpload({ state: 'owner', id, answers, field, names: (reason as ApiError).data.names as string[] });
      } else {
        setKey('');
        discard(id);
        setUpload({ state: 'failed', message: (reason as Error).message });
      }
    }
  }

  async function send(files: Picked[]) {
    if (!files.length) {
      setUpload({ state: 'failed', message: t(($) => $.build.upload.nothing) });
      return;
    }
    const total = files.reduce((sum, picked) => sum + picked.file.size, 0);
    setUpload({ state: 'sending', sent: 0, total });
    let id: string;
    try {
      id = await sendFiles(files, (sent) => setUpload({ state: 'sending', sent, total }));
    } catch (reason) {
      setUpload({ state: 'failed', message: (reason as Error).message });
      return;
    }
    setKey('');
    await finish(id, {});
  }

  const keyValid = /^[0-9a-f]{64}$/i.test(keyDigits(key));
  function submitKey(id: string, answers: Answers) {
    void finish(id, { ...answers, whatsapp_key: keyDigits(key) });
  }

  function cancel(id: string) {
    discard(id);
    setKey('');
    setUpload({ state: 'idle' });
  }

  function drop(event: DragEvent) {
    event.preventDefault();
    setOver(false);
    if (disabled || sending) return;
    droppedFiles(event.dataTransfer).then(send, (reason: Error) =>
      setUpload({ state: 'failed', message: reason.message }),
    );
  }

  function pick(next: Source) {
    setSource(next);
    try {
      localStorage.setItem(SOURCE_KEY, next);
    } catch {
      // Storage may be off: the pick lasts for this visit.
    }
  }

  const off = disabled || sending;
  const docs = i18n.language.startsWith('zh') ? DOCS.zh : DOCS.en;
  // Keyed, so a folder picker is never reused as a file picker.
  const picker = (folder: boolean) => (
    <label key={folder ? 'folder' : 'files'} className="wc-btn wc-btn--sm" aria-disabled={off || undefined}>
      {folder ? t(($) => $.build.upload.folder) : t(($) => $.build.upload.files)}
      <input
        type="file"
        className="wc-sr"
        multiple
        disabled={off}
        accept={folder ? undefined : PICK[source].accept}
        // React has no prop for folder picking.
        ref={(node) => {
          if (folder) node?.setAttribute('webkitdirectory', '');
        }}
        onChange={(event) => {
          void send(pickedFiles(event.target.files ?? []));
          event.target.value = '';
        }}
      />
    </label>
  );
  return (
    <div className="build-upload-group">
      <div className="build-sources" role="radiogroup" aria-label={t(($) => $.build.upload.sourceLabel)}>
        {SOURCES.map((item) => {
          const count = counts[item] ?? 0;
          return (
            <label key={item} className="build-source" data-source={item}>
              <input
                type="radio"
                className="wc-sr"
                name="chat-source"
                checked={source === item}
                onChange={() => pick(item)}
              />
              <span className="build-source__icon">
                <SourceIcon source={item} size={22} />
              </span>
              <span className="build-source__name">{t(($) => $.build.upload.source[item].name)}</span>
              {count > 0 && (
                <span className="build-source__count" title={t(($) => $.build.upload.done, { count })}>
                  <CircleCheck size={14} strokeWidth={2} aria-hidden="true" />
                  <span aria-hidden="true">{count}</span>
                  <span className="wc-sr">{t(($) => $.build.upload.done, { count })}</span>
                </span>
              )}
            </label>
          );
        })}
      </div>
      <div
        className="build-upload"
        data-over={over || undefined}
        data-empty={empty || undefined}
        onDragOver={(event) => {
          event.preventDefault();
          if (!off) setOver(true);
        }}
        onDragLeave={() => setOver(false)}
        onDrop={drop}
      >
        <span className="build-upload__icon" aria-hidden="true">
          <FolderUp size={20} strokeWidth={1.8} />
        </span>
        <span className="build-upload__text">
          <strong>
            {counts[source]
              ? t(($) => $.build.upload.source[source].replace)
              : t(($) => $.build.upload.source[source].drop)}
          </strong>
          <span>
            <Trans
              i18nKey={($) => $.build.upload.source[source].hint}
              components={{
                a: (
                  <a
                    className="wc-link"
                    href={`${docs.page}#${docs.anchors[source]}`}
                    target="_blank"
                    rel="noreferrer"
                  />
                ),
              }}
            />
          </span>
        </span>
        <span className="build-upload__actions">
          {PICK[source].folder && picker(true)}
          {picker(false)}
        </span>
        {upload.state === 'key' && (
          // Not a form: the build page is one, and Enter or a submit here would submit it.
          <div className="build-upload__ask" role="group" aria-labelledby={keyId}>
            <div className="wc-field">
              <label className="wc-field__label" htmlFor={keyId}>
                {t(($) => $.build.upload.keyLabel)}
              </label>
              <div className="wc-input" aria-invalid={upload.wrong || undefined}>
                <input
                  id={keyId}
                  value={key}
                  autoComplete="off"
                  spellCheck={false}
                  autoFocus
                  onChange={(event) => setKey(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key !== 'Enter') return;
                    event.preventDefault();
                    if (keyValid) submitKey(upload.id, upload.answers);
                  }}
                />
                <span className="build-upload__count" aria-hidden="true">
                  {keyDigits(key).length}/64
                </span>
              </div>
              <p
                className="wc-field__hint"
                data-tone={upload.wrong ? 'danger' : undefined}
                role={upload.wrong ? 'alert' : undefined}
              >
                {upload.wrong ? t(($) => $.errors.whatsapp_key_wrong) : t(($) => $.build.upload.keyHint)}
              </p>
            </div>
            <div className="build-upload__answers">
              <button
                className="wc-btn wc-btn--primary wc-btn--sm"
                type="button"
                disabled={!keyValid}
                onClick={() => submitKey(upload.id, upload.answers)}
              >
                {t(($) => $.build.upload.continue)}
              </button>
              <button className="wc-btn wc-btn--ghost wc-btn--sm" type="button" onClick={() => cancel(upload.id)}>
                {t(($) => $.common.cancel)}
              </button>
            </div>
          </div>
        )}
        {upload.state === 'owner' && (
          <div className="build-upload__ask" role="group" aria-labelledby={ownerId}>
            <p className="build-upload__question" id={ownerId}>
              <strong>{t(($) => $.build.upload.ownerQuestion)}</strong>
            </p>
            <div className="build-upload__answers">
              {upload.names.map((name) => (
                <button
                  key={name}
                  className="wc-btn wc-btn--sm"
                  type="button"
                  onClick={() => void finish(upload.id, { ...upload.answers, [upload.field]: name })}
                >
                  {name}
                </button>
              ))}
              <button className="wc-btn wc-btn--ghost wc-btn--sm" type="button" onClick={() => cancel(upload.id)}>
                {t(($) => $.common.cancel)}
              </button>
            </div>
          </div>
        )}
        {['sending', 'reading', 'done', 'failed'].includes(upload.state) && (
          <p
            className="wc-field__hint build-upload__state"
            data-tone={upload.state === 'failed' ? 'danger' : undefined}
            role={upload.state === 'failed' ? 'alert' : 'status'}
          >
            {upload.state === 'sending' && (
              <>
                <LoaderCircle className="build-spin" size={13} aria-hidden="true" />{' '}
                {t(($) => $.build.upload.sending, { sent: size(upload.sent), total: size(upload.total) })}
              </>
            )}
            {upload.state === 'reading' && (
              <>
                <LoaderCircle className="build-spin" size={13} aria-hidden="true" /> {t(($) => $.build.upload.reading)}
              </>
            )}
            {upload.state === 'done' &&
              (upload.result.skipped
                ? t(($) => $.build.upload.doneSkipped, { count: upload.result.chats, skipped: upload.result.skipped })
                : t(($) => $.build.upload.done, { count: upload.result.chats }))}
            {upload.state === 'failed' && upload.message}
          </p>
        )}
      </div>
    </div>
  );
}
