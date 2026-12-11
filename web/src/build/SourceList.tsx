import { Trash2 } from 'lucide-react';
import { useTranslation } from 'react-i18next';
import i18n from '../i18n';
import { SourceIcon } from './SourceIcons';
import type { ChatSource } from './upload';

/** The months a source's messages span, one month when they share it. */
function months(source: ChatSource): string | null {
  if (!source.first_at || !source.last_at) return null;
  const format = new Intl.DateTimeFormat(i18n.language, { year: 'numeric', month: 'short' });
  const [from, to] = [format.format(new Date(source.first_at)), format.format(new Date(source.last_at))];
  return from === to ? from : i18n.t(($) => $.build.sources.months, { from, to });
}

/** The sources every build reads, oldest first, each deleted on its own. With a portrait open (`profiled`), the ones it
 * was not built from are marked. */
export function SourceList({
  sources,
  profiled,
  disabled,
  onDelete,
}: {
  sources: ChatSource[];
  profiled: boolean;
  disabled: boolean;
  onDelete: (source: ChatSource) => void;
}) {
  const { t } = useTranslation();
  const label = t(($) => $.build.sources.delete);
  return (
    <ul className="build-source-list">
      {sources.map((source) => (
        <li key={source.id} data-source={source.type}>
          <span className="build-source__icon">
            <SourceIcon type={source.type} size={18} />
          </span>
          <span className="build-source-list__text">
            <span className="build-source-list__name">
              {source.demo ? t(($) => $.build.sources.demo) : t(($) => $.build.upload.source[source.type].name)}
              {profiled && !source.in_profile && (
                <span className="assistant-state">{t(($) => $.build.sources.notInProfile)}</span>
              )}
            </span>
            <span className="build-source-list__meta">
              {[
                t(($) => $.build.sources.imported, {
                  date: new Date(source.imported_at).toLocaleDateString(i18n.language, { dateStyle: 'medium' }),
                }),
                t(($) => $.build.prepare.chatCount, { count: source.chats }),
                months(source),
              ]
                .filter(Boolean)
                .join(t(($) => $.settings.run.separator))}
            </span>
          </span>
          <button
            className="wc-iconbtn wc-iconbtn--sm build-source-list__delete"
            type="button"
            disabled={disabled}
            aria-label={label}
            title={label}
            onClick={() => onDelete(source)}
          >
            <Trash2 size={15} strokeWidth={1.8} aria-hidden="true" />
          </button>
        </li>
      ))}
    </ul>
  );
}
