import assert from 'node:assert/strict';
import { test } from 'node:test';
import { draftCards } from '../src/clone/draftCards.ts';
import type { Draft } from '../src/clone/types.ts';

function draft(run_id: string, user_id: string, created_at: string): Draft {
  return {
    run_id,
    user_id,
    contact_key: null,
    nickname: user_id,
    channel_id: 'channel',
    reason: 'draft',
    handoff_reason: null,
    error_code: null,
    created_at,
    asked: [],
    lines: ['written'],
  };
}

const old = draft('r1', 'ann', '2026-12-26T10:00:00Z');
const other = draft('r2', 'bob', '2026-12-26T10:01:00Z');
const edits = { ann: { draft: old, text: 'typed' } };

test('what the owner types outlives the draft it was typed over, on the same card and in the same place', () => {
  const keys = (cards: ReturnType<typeof draftCards>) => cards.map(({ key, gone }) => [key, gone]);
  assert.deepEqual(keys(draftCards([other, old], edits)), [
    ['bob', false],
    ['ann', false],
  ]);
  // The contact wrote again: the draft is gone, then written anew.
  const waiting = draftCards([other], edits);
  assert.deepEqual(keys(waiting), [
    ['bob', false],
    ['ann', true],
  ]);
  assert.equal(waiting[1].edit?.text, 'typed');
  const anew = draftCards([draft('r3', 'ann', '2026-12-26T10:02:00Z'), other], edits);
  assert.deepEqual(keys(anew), [
    ['bob', false],
    ['ann', false],
  ]);
  assert.equal(anew[1].draft.run_id, 'r3');
  assert.equal(anew[1].edit?.text, 'typed');
});

test('an edit stays on its own draft when the contact has two', () => {
  const cards = draftCards([draft('r3', 'ann', '2026-12-26T10:02:00Z'), old], edits);
  assert.deepEqual(
    cards.map(({ key, draft, edit }) => [key, draft.run_id, edit?.text ?? null]),
    [
      ['ann', 'r3', null],
      ['r1', 'r1', 'typed'],
    ],
  );
});
