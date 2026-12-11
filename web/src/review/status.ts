import type { ReviewStatus, ReviewView } from '../data';

export const REVIEW_VIEWS: ReviewView[] = ['all', 'pending', 'approved', 'rejected'];
/** Offered after the status views when the build added facts to an earlier version (`hasNewFacts`). */
export const NEW_VIEW: ReviewView = 'new';

/** The design system names an approved fact `adopted`: the `data-status` value of its marks. */
export const MARK_STATUS: Record<ReviewStatus, 'pending' | 'adopted' | 'rejected'> = {
  pending: 'pending',
  approved: 'adopted',
  rejected: 'rejected',
};
