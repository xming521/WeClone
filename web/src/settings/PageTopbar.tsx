import type { ReactNode } from 'react';
import { useTranslation } from 'react-i18next';
import { LogoutButton } from '../Auth';
import { AppBrand, BrandMark } from '../BrandMark';
import { BuildIndicator } from '../build/BuildIndicator';
import { LanguageSwitch } from '../LanguageSwitch';
import { ModeSwitch, type AppMode } from '../ModeSwitch';
import { SettingsLink } from './SettingsLink';

/** The topbar of the document-like pages: brand, page switch and, for a page the switch does not name, its heading;
 * then language, settings and sign-out. */
export function PageTopbar({ mode, heading }: { mode: AppMode; heading?: string }) {
  const { t } = useTranslation();
  return (
    <header className="summary-topbar">
      <div className="topbar-leading">
        <AppBrand />
        <ModeSwitch mode={mode} />
        {heading && (
          <div className="topbar-heading">
            <span className="topbar-divider">/</span> <strong>{heading}</strong>
          </div>
        )}
      </div>
      <div className="topbar-actions" aria-label={t(($) => $.settings.actions)}>
        <BuildIndicator />
        <LanguageSwitch />
        <SettingsLink />
        <LogoutButton />
      </div>
    </header>
  );
}

/** A page with nothing to show yet, under its topbar: what is missing, and the way to make it. */
export function PageEmpty({
  mode,
  title,
  hint,
  children,
}: {
  mode: AppMode;
  title: string;
  hint: string;
  children: ReactNode;
}) {
  return (
    <div className="summary-page page-empty">
      <PageTopbar mode={mode} />
      <div className="load-state">
        <BrandMark />
        <h1>{title}</h1>
        <p>{hint}</p>
        {children}
      </div>
    </div>
  );
}
