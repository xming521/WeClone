import type { CSSProperties } from 'react';
import type zhCN from '../i18n/locales/zh-CN/translation.json';
import type { StyleContact, StyleInput, StyleLeaf, VariationClass } from './types';
// The traits, shared with the clone's prompt (weclone/harness/style.py).
import catalog from '../../../weclone/data/agent/distill_style/traits.json';

export type TraitGroupId = 'typing' | 'words' | 'emotion' | 'manner';

// Names, notes and units are in the catalog under `style`, by these ids.
export const TRAIT_GROUPS: { id: TraitGroupId }[] = [
  { id: 'typing' },
  { id: 'words' },
  { id: 'emotion' },
  { id: 'manner' },
];

/**
 * A group's colour comes from the design system's section rule, not from a list: group i of n takes the i-th hue.
 * Put `data-sec` on the element together with these variables, and `--c` / `--ct` follow.
 */
export function groupVars(id: TraitGroupId): CSSProperties {
  return { '--i': TRAIT_GROUPS.findIndex((group) => group.id === id), '--n': TRAIT_GROUPS.length } as CSSProperties;
}

/** A trait is shown only when it appears at least once in 25 messages. */
export const MIN_RATE = catalog.min_rate;
/** Above this share of undecided messages the rate could sit almost anywhere. */
const MAX_MISSING = catalog.max_missing;

// Bubbles are shaded by how often the trait shows up.
export const TIERS = [
  { id: 'most', min: 0.5 },
  { id: 'often', min: 0.2 },
  { id: 'sometimes', min: 0.1 },
  { id: 'rarely', min: 0 },
] as const;

export type Tier = (typeof TIERS)[number];

export function tierOf(rate: number): Tier {
  return TIERS.find((tier) => rate >= tier.min) ?? TIERS[TIERS.length - 1];
}

export type TraitId = keyof typeof zhCN.style.traits;
/** What the denominator counts: whole messages unless a trait says otherwise. */
export type TraitUnit = 'messages' | 'boundaries' | 'bubbles' | 'stances' | 'requests';

// Titles name the habit without saying how often, since the rate differs from person to person.
interface TraitSpec {
  /** Its title and note in the catalog. */
  id: TraitId;
  item: string;
  /** Rate leaves added into one rate; they share one denominator. */
  paths: string[];
  group: TraitGroupId;
  /** The situation the rate is counted in, when it is not every message. */
  when?: keyof typeof zhCN.style.when;
  unit?: TraitUnit;
  /** Distribution whose most frequent entries are shown as examples. */
  forms?: string;
}

const SPECS = catalog.traits as TraitSpec[];

export interface ContactRate {
  contact: StyleContact;
  rate: number;
}

export interface Trait extends TraitSpec {
  key: string;
  rate: number;
  messages: number;
  basis: 'counted' | 'sampled' | 'modeled';
  examples: string[];
  variation: VariationClass | null;
  /** Tested contacts, most frequent first, rates adjusted for message length. */
  contacts: ContactRate[];
}

// Single punctuation marks and multi-line quotes make poor examples.
const LONE_MARK = /^[\p{P}\p{S}]$/u;

function examplesOf(data: StyleInput, spec: TraitSpec) {
  const distribution = data.items[spec.item]?.distributions.find((entry) => entry.path === spec.forms);
  return (distribution?.top ?? [])
    .map(([form]) => form)
    .filter((form) => form.length <= 8 && !form.includes('\n') && !LONE_MARK.test(form))
    .slice(0, 4);
}

function contactRates(data: StyleInput, leaf: StyleLeaf, rate: number): ContactRate[] {
  return data.contacts
    .flatMap((contact) => {
      const cell = leaf.groups[contact.id];
      if (!cell?.tested || !cell.messages) return [];
      const adjusted = cell.ratio != null ? Math.min(1, rate * cell.ratio) : cell.hits / cell.messages;
      return [{ contact, rate: adjusted }];
    })
    .sort((left, right) => right.rate - left.rate);
}

/** Traits the person shows often enough, most frequent first. */
export function selectTraits(data: StyleInput): Trait[] {
  const { surface, semantic } = data.run.scope;
  const modelBasis = surface && semantic && semantic.windows < surface.windows ? 'sampled' : 'modeled';
  return SPECS.flatMap<Trait>((spec) => {
    const leaves = spec.paths.map((path) => data.items[spec.item]?.leaves.find((leaf) => leaf.path === path));
    if (!leaves.every(Boolean)) return [];
    const found = leaves as StyleLeaf[];
    const messages = found[0].person.messages;
    if (!messages || found.some((leaf) => leaf.person.messages !== messages)) return [];
    const rate = found.reduce((sum, leaf) => sum + leaf.person.hits, 0) / messages;
    // Summed shares carry no reliability record of their own.
    const { person } = found[0];
    const reliable = found.length > 1 || (person.class === 'estimable' && (person.missing_share ?? 0) <= MAX_MISSING);
    if (!reliable || rate < MIN_RATE) return [];
    const single = found.length === 1 ? found[0] : null;
    return [
      {
        ...spec,
        key: `${spec.item}:${spec.paths.join('+')}`,
        rate,
        messages,
        basis: found[0].source === 'contextual' ? modelBasis : 'counted',
        examples: examplesOf(data, spec),
        variation: single?.test?.class ?? null,
        contacts: single ? contactRates(data, single, rate) : [],
      },
    ];
  }).sort((left, right) => right.rate - left.rate);
}

export function formatPercent(rate: number) {
  const percent = rate * 100;
  return `${percent >= 10 ? Math.round(percent) : percent.toFixed(1)}%`;
}
