import assert from 'node:assert/strict';
import { test } from 'node:test';
import { hasEarlier, withEarlier, withLatest } from '../src/clone/messagePages.ts';
import type { Message } from '../src/clone/types.ts';

/** Messages numbered from `first` to `last`. */
function page(first: number, last: number, status: Message['status'] = 'sent'): Message[] {
  return Array.from({ length: last - first + 1 }, (_, index) => ({
    id: `m${first + index}`,
    sequence_no: first + index,
    author: 'contact',
    kind: 'text',
    content: '',
    metadata: null,
    status,
    created_at: '',
    due_at: null,
    sent_at: null,
    run_id: null,
  }));
}

const numbers = (messages: Message[]) => messages.map((message) => message.sequence_no);

test('the earlier messages loaded stay as the latest page is read again', () => {
  let held = withLatest([], page(6, 10, 'planned'));
  assert.ok(hasEarlier(held));
  held = withEarlier(held, page(1, 5));
  assert.ok(!hasEarlier(held));
  // One more has come, and the page moved on by one.
  held = withLatest(held, page(7, 11));
  assert.deepEqual(numbers(held), numbers(page(1, 11)));
  assert.equal(held[6].status, 'sent');
});

test('no message goes missing in the middle of the chat', () => {
  // More came than a page holds.
  assert.deepEqual(numbers(withLatest(page(1, 10), page(12, 16))), [12, 13, 14, 15, 16]);
  assert.deepEqual(numbers(withLatest(page(1, 10), page(11, 15))), numbers(page(1, 15)));
  // The earlier page asked for no longer comes right before what is held.
  assert.deepEqual(numbers(withEarlier(page(12, 16), page(1, 5))), [12, 13, 14, 15, 16]);
  assert.deepEqual(withLatest([], []), []);
  assert.deepEqual(withEarlier([], page(1, 5)), []);
});
