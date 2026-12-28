import type { Message } from './types.ts';

// A chat comes in pages, the latest first and each oldest first, and is held as one stretch without holes: a pair's
// messages are numbered from 1 with none left out.

/** Whether the chat has messages before those held. */
export function hasEarlier(held: Message[]) {
  return held.length > 0 && held[0].sequence_no > 1;
}

/** The latest page, after the earlier messages held. When it starts past what follows them, as when many came while
 * the page was in the background, they go: they can be asked for again. */
export function withLatest(held: Message[], page: Message[]) {
  if (!page.length) return page;
  const start = page[0].sequence_no;
  const earlier = held.filter((message) => message.sequence_no < start);
  return earlier[earlier.length - 1]?.sequence_no === start - 1 ? [...earlier, ...page] : page;
}

/** The page before the messages held, and them; only them when they changed meanwhile and it is not next to them. */
export function withEarlier(held: Message[], page: Message[]) {
  return page.length && page[page.length - 1].sequence_no === held[0]?.sequence_no - 1 ? [...page, ...held] : held;
}
