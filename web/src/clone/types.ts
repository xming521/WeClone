// Shapes of the AI clone's routes under /api/v1, served by weclone/harness/api.py.

import type { Level } from '../build/progress';

export type ReplyMode = 'auto' | 'draft' | 'off';
export type Tier = 'stranger' | 'acquaintance' | 'close' | 'self';
export type Strategy = 'immediate' | 'im';

export const REPLY_MODES: ReplyMode[] = ['auto', 'draft', 'off'];
export const TIERS: Tier[] = ['stranger', 'acquaintance', 'close', 'self'];
/** The most private level of memories the clone may bring up with someone of each tier (visibility.py TIER_CAPS). */
export const TIER_LEVELS = {
  stranger: ['public'],
  acquaintance: ['public', 'normal'],
  close: ['public', 'normal', 'private'],
  self: ['public', 'normal', 'private', 'sensitive'],
} as const;

export interface Character {
  id: string;
  name: string;
  owner_rules: string;
  profile_imported_at: string | null;
  /** The build it uses, by the name GET /api/run gives it, its level, and whether it has the speaking style. */
  profile_run: string | null;
  profile_level: Level | null;
  profile_style: boolean;
}

export interface Channel {
  id: string;
  name: string;
  /** What the adapter said when it last connected; null until then. */
  platform: string | null;
  can_push: boolean;
  /** The strategy the owner chose, null for the default. */
  strategy: Strategy | null;
  effective_strategy: Strategy;
  /** What a channel that chose none uses: the settings' default. */
  default_strategy: Strategy;
  /** Whether a contact is told, before the clone's first message to them, that it is AI, and in what words. */
  ai_notice: boolean;
  notice_texts: Record<'zh' | 'en', string>;
  connected: boolean;
}

/** Someone the clone chats with, with the pair's settings and its latest message. */
export interface ChatUser {
  id: string;
  nickname: string | null;
  contact_key: string | null;
  /** `platform:account` for someone met on a channel; null for a trial chat made on this page. */
  external_id: string | null;
  disclosure_tier: Tier;
  reply_mode: ReplyMode;
  drafts: number;
  paused: boolean;
  last_content: string | null;
  last_kind: string | null;
  last_author: string | null;
  last_at: string | null;
}

/** A contact of the chat history in the clone's profile. */
export interface Contact {
  contact_key: string;
  contact_id: string;
  name: string;
  relation: string | null;
  user_ids: string[];
  suggested_user_ids: string[];
}

export interface Draft {
  run_id: string;
  user_id: string;
  nickname: string | null;
  contact_key: string | null;
  channel_id: string | null;
  reason: 'draft' | 'leak' | 'handoff';
  handoff_reason: string | null;
  /** Why there is no reply yet, for one the clone could not write or send. */
  error_code: string | null;
  created_at: string;
  asked: { content: string; kind: string; metadata: { quote?: string } | null; at: string }[];
  lines: string[];
}

/** What the owner has typed over a draft, with the draft as it was. */
export interface DraftEdit {
  draft: Draft;
  text: string;
}

export interface Message {
  id: string;
  sequence_no: number;
  author: 'contact' | 'clone' | 'owner';
  kind: string;
  content: string;
  metadata: { quote?: string } | null;
  status: 'received' | 'planned' | 'pending_approval' | 'sending' | 'sent' | 'cancelled' | 'failed' | 'unknown';
  created_at: string;
  due_at: string | null;
  sent_at: string | null;
  run_id: string | null;
}

export interface Run {
  id: string;
  user_id: string;
  status: string;
  error_code: string | null;
  created_at: string;
}

export interface MemoryFact {
  id: string;
  subject_type: 'user' | 'relationship' | 'commitment';
  value: string;
  sensitivity: 'public' | 'normal' | 'private' | 'sensitive';
  status: 'active' | 'superseded';
  created_at: string;
}

/** The name the page shows for someone: theirs, else the contact of the history they are, else a placeholder. */
export function userName(user: { nickname: string | null; contact_key: string | null }, contacts: Contact[]) {
  return user.nickname || contacts.find((c) => c.contact_key === user.contact_key)?.name || null;
}
