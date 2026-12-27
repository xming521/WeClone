import type { Draft, DraftEdit } from './types.ts';

export interface DraftItem {
  key: string;
  draft: Draft;
  /** What the owner typed over it, or over the draft it takes the place of. */
  edit: DraftEdit | null;
  /** The contact wrote again and the new draft is not there yet: the card stands for the old one. */
  gone: boolean;
}

/** The cards of the drafts page, newest first. One the owner is typing in keeps its place and its key when the draft
 * under it is replaced, so that the text and the cursor stay where they are. */
export function draftCards(drafts: Draft[], edits: Record<string, DraftEdit>): DraftItem[] {
  const runs = new Set(drafts.map((draft) => draft.run_id));
  const seen = new Set<string>();
  const cards: DraftItem[] = drafts.map((draft) => {
    const first = !seen.has(draft.user_id);
    seen.add(draft.user_id);
    const edit = edits[draft.user_id];
    const own = edit && (edit.draft.run_id === draft.run_id || (first && !runs.has(edit.draft.run_id)));
    return { key: first ? draft.user_id : draft.run_id, draft, edit: own ? edit : null, gone: false };
  });
  for (const [userId, edit] of Object.entries(edits))
    if (!seen.has(userId)) cards.push({ key: userId, draft: edit.draft, edit, gone: true });
  const at = (card: DraftItem) => (card.edit?.draft ?? card.draft).created_at;
  return cards.sort((a, b) => at(b).localeCompare(at(a)));
}
