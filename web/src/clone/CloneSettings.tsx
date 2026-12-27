import { useState } from 'react';
import { RefreshCw } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import { api } from '../api';
import { moment } from '../assistant/accessParts';
import { toast } from '../feedback/toast';
import type { RunInfo } from '../settings/SettingsApp';
import type { Character } from './types';

// Opens the build page on the clone's purpose, where its level is chosen.
export const BUILD_HREF = '#/build/clone';

// The server's cap on the owner's rules (harness_args.prompt.owner_rules_chars); it says so again when it differs.
const RULES_CHARS = 400;

/** The clone's name and the owner's rules, and the profile it uses. */
export function CloneSettings({
  character,
  run: shown,
  onChanged,
}: {
  character: Character;
  run: RunInfo;
  onChanged: () => Promise<void>;
}) {
  const { t } = useTranslation();
  const [name, setName] = useState(character.name);
  const [rules, setRules] = useState(character.owner_rules);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  // Null for a clone given its portrait before there were levels.
  const level = character.profile_level;
  const changed = name.trim() !== character.name || rules !== character.owner_rules;

  async function run(request: () => Promise<unknown>, done: string) {
    setBusy(true);
    setError('');
    try {
      await request();
      await onChanged();
      toast(done);
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      setBusy(false);
    }
  }

  function save(event: { preventDefault(): void }) {
    event.preventDefault();
    void run(
      () => api.patch(`v1/characters/${character.id}`, { name: name.trim(), owner_rules: rules }),
      t(($) => $.clone.settings.saved),
    );
  }

  return (
    <div className="clone-settings">
      <form className="assistant-card" onSubmit={save}>
        <div className="wc-field">
          <label className="wc-field__label" htmlFor="clone-settings-name">
            {t(($) => $.clone.create.name)}
          </label>
          <div className="wc-input">
            <input
              id="clone-settings-name"
              value={name}
              maxLength={40}
              onChange={(event) => setName(event.target.value)}
            />
          </div>
          <p className="wc-field__hint">{t(($) => $.clone.create.nameHint)}</p>
        </div>
        <div className="wc-field">
          <label className="wc-field__label" htmlFor="clone-rules">
            {t(($) => $.clone.settings.rules)}
          </label>
          <div className="wc-input clone-textarea">
            <textarea
              id="clone-rules"
              rows={6}
              value={rules}
              placeholder={t(($) => $.clone.settings.rulesPlaceholder)}
              onChange={(event) => setRules(event.target.value)}
            />
          </div>
          <p className="wc-field__hint" data-tone={rules.length > RULES_CHARS ? 'danger' : undefined}>
            {t(($) => $.clone.settings.rulesHint)} {rules.length}/{RULES_CHARS}
          </p>
        </div>
        {error && (
          <p className="wc-field__hint" data-tone="danger" role="alert">
            {error}
          </p>
        )}
        <div className="assistant-actions">
          <button className="wc-btn wc-btn--primary" type="submit" disabled={busy || !changed || !name.trim()}>
            {t(($) => $.common.save)}
          </button>
        </div>
      </form>
      <section className="assistant-card" aria-labelledby="clone-profile-title">
        <div className="assistant-card-head">
          <h2 id="clone-profile-title">{t(($) => $.clone.settings.profile)}</h2>
          {level && (
            <span className="assistant-state">
              {t(($) => $.clone.settings.level, { level: t(($) => $.build.levels[level].label) })}
            </span>
          )}
        </div>
        <p className="summary-hint">
          {character.profile_imported_at
            ? t(($) => (level === 'quick' ? $.clone.settings.importedAtQuick : $.clone.settings.importedAt), {
                time: moment(character.profile_imported_at),
              })
            : t(($) => $.clone.settings.noProfile)}{' '}
          {shown.name ? t(($) => $.clone.settings.updateHint) : t(($) => $.clone.settings.updateHintQuick)}
        </p>
        <div className="assistant-actions">
          <button
            className="wc-btn"
            type="button"
            disabled={busy}
            onClick={() =>
              void run(
                () => api.post(`v1/characters/${character.id}/profile`),
                t(($) => $.clone.settings.updated),
              )
            }
          >
            <RefreshCw size={14} strokeWidth={1.8} aria-hidden="true" />
            {level === 'quick' && !shown.name
              ? t(($) => $.build.finished.quick.update)
              : t(($) => $.clone.settings.update)}
          </button>
          {level && level !== 'full' && (
            <a className="wc-btn" href={BUILD_HREF}>
              {t(($) => $.build.finished.quick.raise)}
            </a>
          )}
        </div>
      </section>
    </div>
  );
}
