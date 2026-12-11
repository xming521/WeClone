import { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { api } from '../api';
import { confirm } from '../feedback/confirm';
import type { ChatSource } from './upload';

/** The sources every build reads, null until the server answers and read again when `reload` changes, and the deletion
 * of one once the owner confirms it. `profiled`: a portrait is open, whose memories a deleted source can take with it
 * at the next update. `onDeleted` runs after each deletion tried. */
export function useSources(profiled: boolean, reload: unknown, onDeleted?: () => void) {
  const { t } = useTranslation();
  const [sources, setSources] = useState<ChatSource[] | null>(null);
  const [error, setError] = useState('');
  const [removing, setRemoving] = useState<string | null>(null);

  useEffect(() => {
    let stale = false;
    api.get<ChatSource[]>('sources').then(
      (list) => {
        if (stale) return;
        setSources(list);
        setError('');
      },
      (reason: Error) => {
        if (!stale) setError(reason.message);
      },
    );
    return () => {
      stale = true;
    };
  }, [reload]);

  async function remove(source: ChatSource) {
    const counts = { count: source.chats };
    const ok = await confirm({
      title: t(($) => $.build.sources.confirmDeleteTitle),
      // Memories come from its chats only once a portrait was built from it.
      body: [
        t(($) => $.build.sources.confirmDelete, counts),
        ...(profiled && source.in_profile ? [t(($) => $.build.sources.confirmDeleteUpdate, counts)] : []),
      ].join(t(($) => $.common.sentenceSeparator)),
      action: t(($) => $.build.sources.delete),
      tone: 'danger',
    });
    if (!ok) return;
    setRemoving(source.id);
    setError('');
    try {
      await api.delete(`sources/${encodeURIComponent(source.id)}`);
      setSources((list) => list && list.filter((item) => item.id !== source.id));
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      setRemoving(null);
      onDeleted?.();
    }
  }

  return { sources, setSources, error, setError, removing, remove };
}
