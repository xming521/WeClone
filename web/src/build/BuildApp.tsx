import { useCallback, useEffect, useId, useRef, useState, type FormEvent, type ReactNode } from 'react';
import { ArrowRight, CircleAlert, CircleCheck, CircleDashed, CircleMinus, LoaderCircle } from 'lucide-react';
import { Trans, useTranslation } from 'react-i18next';
import { api, ApiError, errorCode } from '../api';
import { CopyField } from '../assistant/accessParts';
import { replayNightIntro } from '../atlas/nightIntro';
import i18n from '../i18n';
import { BrandMark } from '../BrandMark';
import type { Character } from '../clone/types';
import { confirm } from '../feedback/confirm';
import { ErrorDetails } from '../feedback/ErrorDetails';
import { toast } from '../feedback/toast';
import { ModelSettings } from '../settings/ModelSettings';
import type { Provider } from '../settings/modelSettings';
import { PageTopbar } from '../settings/PageTopbar';
import { useRun } from '../settings/useRun';
import { useProfileStore } from '../store';
import { useBuildStatus, useBuildStore } from './buildState';
import { ChatUpload } from './ChatUpload';
import { budgetAmount, currencyRate } from './cost';
import { EstimateRow, trialNeeded } from './EstimateRow';
import { ProblemText } from './problems';
import { Party } from './Party';
import { PurposeArt } from './PurposeArt';
import { BuildBar } from './BuildBar';
import { SourceList } from './SourceList';
import { useSources } from './useSources';
import {
  buildStep,
  clock,
  LEVELS,
  nextLevel,
  overspent,
  projectBuild,
  roughTime,
  type BuildCheck,
  type BuildStage,
  type BuildStatus,
  type Estimate,
  type Estimates,
  type Level,
  type Problem,
  type Purpose,
  type StageState,
} from './progress';
import { amountText, estimatedTotal, spend, timeText } from './spend';
import '../summary/summary.css';
import '../assistant/assistant.css';
import '../settings/settings.css';
import './build.css';

const PURPOSES: Purpose[] = ['assistant', 'clone'];
// What a build of each level makes, most of it named by the page that shows it (stage_list in
// weclone/data/agent/profile_pipeline.py). A build for assistants makes a portrait and its summary.
type Output = 'typing' | 'profile' | 'summary' | 'style';
const ASSISTANT_OUTPUTS: readonly Output[] = ['profile', 'summary'];
const CLONE_OUTPUTS: Record<Level, readonly Output[]> = {
  quick: ['typing'],
  standard: ['profile', 'summary', 'typing'],
  full: ['profile', 'summary', 'style'],
};
// What only the full level of a clone needs, shown under the levels with what installs it instead of in the list.
const STYLE_PROBLEM = 'style_deps_missing';
// No chats uploaded yet, which the reminder under the start button says.
const CHATS_PROBLEM = 'chats_missing';
const STAGE_ICONS = {
  pending: CircleDashed,
  running: LoaderCircle,
  succeeded: CircleCheck,
  failed: CircleAlert,
  cancelled: CircleMinus,
} satisfies Record<StageState, unknown>;

function since(start: string | null, end: string | null, now: number): string | null {
  if (!start) return null;
  return clock(((end ? Date.parse(end) : now) - Date.parse(start)) / 1000);
}

/** The time now, a second at a time while `live`. */
function useNow(live: boolean): number {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!live) return;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [live]);
  return now;
}

/** How far a stage is: requests when it counts them, with those that failed, else the chats it has read. */
function progressText(stage: BuildStage): string {
  const counts = { done: stage.done ?? 0, total: stage.total ?? 0, failed: stage.failed ?? 0 };
  if (stage.unit !== 'requests') return i18n.t(($) => $.build.files, counts);
  return counts.failed ? i18n.t(($) => $.build.requestsFailed, counts) : i18n.t(($) => $.build.requestsDone, counts);
}

/** Why a build stopped, in the owner's words, for the stops the page knows. */
function stopText(error: NonNullable<BuildStatus['error']>): string | null {
  if (error.type === 'CostLimitReached') return i18n.t(($) => $.build.finished.costLimit);
  if (error.type === 'CostUnknown') return i18n.t(($) => $.build.finished.costUnknown);
  if (error.type === 'UsageLimitReached') return i18n.t(($) => $.build.finished.usageLimit);
  if (error.type !== 'RequestsFailing') return null;
  if (error.status === 402) return i18n.t(($) => $.build.finished.requestsFailing.balance);
  if (error.status === 401 || error.status === 403) return i18n.t(($) => $.build.finished.requestsFailing.key);
  return i18n.t(($) => $.build.finished.requestsFailing.other);
}

/** What a stage has sent and cost. Its requests are left out when its progress already counts them. */
function stageSpend(stage: BuildStage): string | null {
  const usage = stage.usage;
  if (!usage || usage.requests <= 0) return null;
  const parts = [
    stage.unit !== 'requests' ? i18n.t(($) => $.build.requests, { count: usage.requests }) : null,
    usage.cost !== null ? amountText(usage.cost) : null,
  ].filter(Boolean);
  return parts.join(' · ') || null;
}

/** What a build is for, with its level when that is the owner's choice. */
function buildLabel({ purpose, level }: BuildStatus): string {
  const label = i18n.t(($) => $.build.purposes[purpose].label);
  if (purpose !== 'clone' || !level) return label;
  return [label, i18n.t(($) => $.build.levels[level].label)].join(i18n.t(($) => $.settings.run.separator));
}

function StageList({ status }: { status: BuildStatus }) {
  const { t } = useTranslation();
  const now = useNow(status.state === 'running');
  return (
    <ol className="build-stages">
      {status.stages.map((stage: BuildStage, index) => {
        const Icon = STAGE_ICONS[stage.state];
        const elapsed = since(stage.started_at, stage.finished_at, now);
        return (
          <li key={stage.key} className="build-stage" data-state={stage.state}>
            <Icon className="build-stage__icon" size={16} strokeWidth={1.9} aria-hidden="true" />
            <span className="build-stage__step">
              {index + 1}/{status.stages.length}
            </span>
            <span className="build-stage__name">
              {t(($) => $.build.stages[stage.key])}
              <span className="wc-sr">{t(($) => $.build.stageStates[stage.state])}</span>
            </span>
            <span className="build-stage__count">{stage.total != null && progressText(stage)}</span>
            <span className="build-stage__spend">{stageSpend(stage)}</span>
            <span className="build-stage__time">{elapsed}</span>
          </li>
        );
      })}
    </ol>
  );
}

/** A numbered step of the form, its number filled in once the step is done. */
function Step({
  n,
  id,
  title,
  done,
  aside,
  children,
}: {
  n: number;
  id: string;
  title: string;
  done: boolean;
  aside?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="build-step" aria-labelledby={id}>
      <div className="build-step__head">
        <span className="build-step__n" data-done={done || undefined} aria-hidden="true">
          {n}
        </span>
        <h2 id={id}>{title}</h2>
        {aside}
      </div>
      {children}
    </section>
  );
}

/** One purpose as a card to pick: its picture, what it is for and what the build makes. */
function PurposeCard({
  purpose,
  outputs,
  checked,
  disabled,
  onPick,
}: {
  purpose: Purpose;
  outputs: readonly Output[];
  checked: boolean;
  disabled: boolean;
  onPick: () => void;
}) {
  const { t } = useTranslation();
  return (
    <label className="build-purpose">
      <input type="radio" name="purpose" className="wc-sr" checked={checked} disabled={disabled} onChange={onPick} />
      <PurposeArt purpose={purpose} />
      <span className="build-purpose__body">
        <span className="build-purpose__head">
          <span className="build-purpose__name">{t(($) => $.build.purposes[purpose].label)}</span>
          <span className="build-purpose__check" aria-hidden="true" />
        </span>
        <span className="build-purpose__hint">{t(($) => $.build.purposes[purpose].hint)}</span>
        <span className="build-purpose__outputs">
          {outputs.map((output) => (
            <span key={output} data-extra={!ASSISTANT_OUTPUTS.includes(output) || undefined}>
              {output === 'typing' ? t(($) => $.build.levels.typing) : t(($) => $.modes[output])}
            </span>
          ))}
        </span>
      </span>
    </label>
  );
}

/** How long a build of a level takes: by its estimate once a trial has timed it, else by its number of requests, or
 * with no estimate as for someone with many chats. */
function levelTime(level: Level, estimate: Estimate | undefined, unsaved: boolean): string {
  const timed = !unsaved && estimate?.probe && estimate.seconds;
  return [
    timed
      ? i18n.t(($) => $.build.cost.about, { amount: timeText(timed.low, timed.high) })
      : i18n.t(($) => $.build.levels.times[level === 'quick' ? 'minute' : roughTime(level, estimate)]),
    estimate && i18n.t(($) => $.build.requests, { count: estimate.requests }),
  ]
    .filter(Boolean)
    .join(i18n.t(($) => $.settings.run.separator));
}

/** One level of a clone as a card to pick: how strong it is, what it gives the clone and how long it takes. */
function LevelCard({
  level,
  time,
  checked,
  covered,
  disabled,
  onPick,
}: {
  level: Level;
  time: string;
  checked: boolean;
  /** The portrait shown has all of it already. */
  covered: boolean;
  disabled: boolean;
  onPick: () => void;
}) {
  const { t } = useTranslation();
  return (
    <label className="build-purpose build-level" data-covered={covered || undefined}>
      <input
        type="radio"
        name="level"
        className="wc-sr"
        checked={checked}
        disabled={disabled || covered}
        onChange={onPick}
      />
      <span className="build-purpose__body">
        <span className="build-purpose__head">
          <span className="build-purpose__name build-level__name">
            <span className="build-level__bars" aria-hidden="true">
              {LEVELS.map((item) => (
                <i key={item} data-on={LEVELS.indexOf(item) <= LEVELS.indexOf(level) || undefined} />
              ))}
            </span>
            {t(($) => $.build.levels[level].label)}
          </span>
          <span className="build-purpose__check" aria-hidden="true" />
        </span>
        <span className="build-purpose__hint">{t(($) => $.build.levels[level].hint)}</span>
        <span className="build-level__time">{covered ? t(($) => $.build.levels.covered) : time}</span>
      </span>
    </label>
  );
}

function Prepare({ last }: { last: BuildStatus | null }) {
  const { t } = useTranslation();
  const purposeId = useId();
  const levelId = useId();
  const chatsId = useId();
  const confirmId = useId();
  const needsId = useId();
  const reorganizeId = useId();
  // With a portrait open, a build updates it from every source, and may group its domains anew.
  const run = useRun();
  const profiled = Boolean(run?.name);
  // The clone's page links to its own purpose.
  const [purpose, setPurpose] = useState<Purpose>(() =>
    window.location.hash.startsWith('#/build/clone') ? 'clone' : (last?.purpose ?? 'assistant'),
  );
  // Until the owner picks one: the level that adds to what a clone would be given now.
  const [pickedLevel, setLevel] = useState<Level | null>(null);
  const cloneLevel = pickedLevel ?? nextLevel(run?.clone?.level);
  const level = purpose === 'clone' ? cloneLevel : 'full';
  const quick = level === 'quick';
  const [reorganize, setReorganize] = useState(false);
  // Runs the check and reads the sources again.
  const [round, setRound] = useState(0);
  const [check, setCheck] = useState<BuildCheck | null>(null);
  const [checking, setChecking] = useState(true);
  const [consent, setConsent] = useState(false);
  const limitId = useId();
  const rate = currencyRate(i18n.language);
  // Preserve the amount the owner entered, including when they change the page language.
  const [budget, setBudget] = useState({ value: '', rate });
  const limit =
    budget.rate === rate || !budget.value
      ? budget.value
      : String(Number(((Number(budget.value) / budget.rate) * rate).toFixed(6)));
  const [busy, setBusy] = useState(false);
  // The backend in the model form while it has changes not saved yet, and the form's save.
  const [pendingBackend, setPendingBackend] = useState<Provider | null>(null);
  const saveBackend = useRef<() => Promise<boolean>>(null);
  const [error, setError] = useState('');
  // The estimates of what a build of each level sends and costs, for the saved settings, and the trial that makes
  // them more exact.
  const [estimates, setEstimates] = useState<Estimates | null>(null);
  const estimate = estimates?.[level] ?? null;
  const [estimating, setEstimating] = useState(false);
  const [estimateError, setEstimateError] = useState('');
  const [estimateRound, setEstimateRound] = useState(0);
  const [probing, setProbing] = useState(false);
  const [probeError, setProbeError] = useState<{ message: string; detail: string } | null>(null);
  // When the last trial ended: an estimate asked for before that may not have it in, so it is not shown.
  const probedAt = useRef(0);

  const runCheck = useCallback(async (purpose: Purpose) => {
    setChecking(true);
    try {
      const query = new URLSearchParams({ purpose });
      setCheck(await api.get<BuildCheck>(`build/check?${query}`));
      setError('');
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      setChecking(false);
    }
  }, []);

  useEffect(() => {
    void runCheck(purpose);
  }, [purpose, round, runCheck]);
  const recheck = () => setRound((value) => value + 1);
  const {
    sources,
    setSources,
    error: sourcesError,
    setError: setSourcesError,
    removing,
    remove: removeSource,
  } = useSources(profiled, round, recheck);

  // The estimate waits for a check that found nothing, and is made again after each check and after a retry, which is
  // also what changing the purpose or saving the model settings leads to.
  const estimable = Boolean(check) && !check?.problems.some(({ code }) => code !== STYLE_PROBLEM) && !checking;
  useEffect(() => {
    setEstimates(null);
    setEstimateError('');
    if (!estimable) return;
    let stale = false;
    const asked = Date.now();
    setEstimating(true);
    api
      .get<Estimates>(`build/estimate?${new URLSearchParams({ purpose, reorganize: String(reorganize) })}`)
      .then((result) => {
        if (!stale && asked >= probedAt.current) setEstimates(result);
      })
      .catch((reason: Error) => {
        if (!stale) setEstimateError(reason.message);
      })
      .finally(() => {
        if (!stale) setEstimating(false);
      });
    return () => {
      stale = true;
      setEstimating(false);
    };
  }, [estimable, purpose, reorganize, round, estimateRound]);

  // Sends the trial requests, which the estimate then comes from. Like starting, it reads the saved settings.
  async function probe() {
    setProbing(true);
    setProbeError(null);
    try {
      if (pendingBackend && !(await saveBackend.current?.())) return;
      const result = await api.post<Estimates>('build/probe', { purpose, level, reorganize });
      probedAt.current = Date.now();
      setEstimateError('');
      setEstimates(result);
    } catch (reason) {
      const detail = reason instanceof ApiError ? reason.data.reason : null;
      setProbeError({
        message: (reason as Error).message,
        // The service's own words, which the page cannot put in its own language.
        detail:
          ['probe_failed', 'usage_limit'].includes(errorCode(reason) ?? '') && typeof detail === 'string' ? detail : '',
      });
    } finally {
      setProbing(false);
    }
  }

  async function start(event: FormEvent) {
    event.preventDefault();
    if (!startable || busy) return;
    setBusy(true);
    setError('');
    try {
      // A build reads the saved settings, so changes still in the form are saved first. A trial of the settings before
      // does not price the new ones, which then wait for their own.
      if (pendingBackend) {
        if (!(await saveBackend.current?.())) return;
        if (!quick) {
          const query = new URLSearchParams({ purpose, reorganize: String(reorganize) });
          const fresh = await api.get<Estimates>(`build/estimate?${query}`);
          if (trialNeeded(fresh[level] ?? null, false)) return;
        }
      }
      const body = { purpose, level, consent, reorganize, cost_limit_usd: limitUsd };
      useBuildStore.setState({ status: await api.post<BuildStatus>('build', body) });
      void useBuildStore.getState().refresh();
    } catch (reason) {
      setError((reason as Error).message);
      // Problems found since the last check replace it.
      const problems = reason instanceof ApiError ? reason.data.problems : undefined;
      if (check && Array.isArray(problems)) setCheck({ ...check, problems: problems as Problem[] });
    } finally {
      setBusy(false);
    }
  }

  // What the check found about the saved model service is out of date while the form has changes, which starting
  // saves and checks again.
  const problems = (check?.problems ?? []).filter(
    (problem) => !(pendingBackend && problem.backend) && !(problem.code === STYLE_PROBLEM && level !== 'full'),
  );
  const listed = problems.filter((problem) => problem.code !== STYLE_PROBLEM && problem.code !== CHATS_PROBLEM);
  const styleProblems = problems.filter((problem) => problem.code === STYLE_PROBLEM);
  const backend = check?.backend;
  const chats = check?.chats;
  const ready = Boolean(check) && !problems.length && !checking;
  // A build starts once a trial has priced it, unless it has nothing to try or the estimate could not be made. A quick
  // one costs nothing.
  const trialMissing = trialNeeded(estimate, Boolean(pendingBackend));
  const apiBuild = !quick && (pendingBackend ?? estimate?.backend ?? backend?.provider) === 'api';
  const limitUsd = apiBuild && budget.value ? Number(budget.value) / budget.rate : undefined;
  const canLimit = Boolean(estimate?.can_limit && !estimate.unmetered);
  const startable =
    ready &&
    consent &&
    !trialMissing &&
    !probing &&
    Boolean(quick || estimate || estimateError) &&
    (limitUsd === undefined || (canLimit && Number.isFinite(limitUsd) && limitUsd > 0));
  // What starting waits for, said under the button; the check and the estimate in progress say so themselves.
  const needs = [
    ...(!checking && problems.some((problem) => problem.code === CHATS_PROBLEM)
      ? [t(($) => $.build.prepare.needs.chats)]
      : []),
    ...((listed.length || styleProblems.length) && !checking ? [t(($) => $.build.prepare.needs.problems)] : []),
    ...(trialMissing && !probing
      ? [
          (pendingBackend ?? estimate?.backend) === 'codex_exec'
            ? t(($) => $.build.prepare.needs.trialCodex)
            : t(($) => $.build.prepare.needs.trial),
        ]
      : []),
    ...(consent ? [] : [t(($) => $.build.prepare.needs.consent)]),
  ];

  return (
    <form className="build-form" onSubmit={(event) => void start(event)}>
      {last?.state === 'succeeded' && last.current && last.level !== 'quick' && (
        <p className="summary-hint build-last">
          {t(($) => $.build.prepare.last, {
            time: new Date(last.finished_at ?? last.started_at).toLocaleString(i18n.language, {
              dateStyle: 'medium',
              timeStyle: 'short',
            }),
          })}
        </p>
      )}

      <Step
        n={1}
        id={purposeId}
        title={t(($) => $.build.prepare.purpose)}
        done
        aside={<span className="build-step__aside">{t(($) => $.build.prepare.purposeHint)}</span>}
      >
        <div className="build-purposes" role="radiogroup" aria-labelledby={purposeId}>
          {PURPOSES.map((item) => (
            <PurposeCard
              key={item}
              purpose={item}
              outputs={item === 'clone' ? CLONE_OUTPUTS[cloneLevel] : ASSISTANT_OUTPUTS}
              checked={purpose === item}
              disabled={busy || probing}
              onPick={() => setPurpose(item)}
            />
          ))}
        </div>
        {purpose === 'clone' && (
          <div className="build-levels-block">
            <div className="build-levels__head">
              <h3 id={levelId}>{t(($) => $.build.levels.label)}</h3>
              <span className="build-step__aside">{t(($) => $.build.levels.hint)}</span>
            </div>
            <div className="build-levels" role="radiogroup" aria-labelledby={levelId}>
              {LEVELS.map((item) => (
                <LevelCard
                  key={item}
                  level={item}
                  time={levelTime(item, estimates?.[item], Boolean(pendingBackend))}
                  checked={level === item}
                  covered={Boolean(run?.level) && LEVELS.indexOf(item) < LEVELS.indexOf(run!.level!)}
                  disabled={busy || probing}
                  onPick={() => setLevel(item)}
                />
              ))}
            </div>
          </div>
        )}
        {styleProblems.map((problem) => (
          <div key={problem.code} className="build-problems" role="alert">
            <p>
              <ProblemText problem={problem} />
            </p>
            {Array.isArray(problem.params.commands) && (
              <CopyField label={t(($) => $.build.prepare.commands)} text={problem.params.commands.join('\n')} />
            )}
            <button className="wc-btn wc-btn--sm" type="button" disabled={checking} onClick={recheck}>
              {t(($) => $.build.prepare.recheck)}
            </button>
          </div>
        ))}
      </Step>

      <Step
        n={2}
        id={chatsId}
        title={t(($) => $.build.prepare.sources)}
        done={Boolean(chats?.count)}
        aside={
          <span className="build-step__aside build-count" data-ok={Boolean(chats?.count) || undefined}>
            {chats ? (
              <>
                {chats.count > 0 && <CircleCheck size={15} strokeWidth={2} aria-hidden="true" />}
                {t(($) => $.build.prepare.chatCount, { count: chats.count })}
              </>
            ) : (
              // A check that failed says why under the form.
              checking && t(($) => $.build.prepare.checking)
            )}
          </span>
        }
      >
        {Boolean(sources?.length) && (
          <SourceList
            sources={sources!}
            profiled={profiled}
            disabled={busy || removing !== null}
            onDelete={(source) => void removeSource(source)}
          />
        )}
        {sourcesError && (
          <div className="summary-error" role="alert">
            <span>{sourcesError}</span>
            <button className="wc-btn wc-btn--ghost wc-btn--sm" type="button" onClick={() => setSourcesError('')}>
              {t(($) => $.common.dismiss)}
            </button>
          </div>
        )}
        <ChatUpload
          disabled={busy}
          empty={!sources?.length}
          onUploaded={({ source }) => {
            setSources((list) => list && [...list.filter((item) => item.id !== source.id), source]);
            recheck();
          }}
        />
      </Step>

      <Step n={3} id={confirmId} title={t(($) => $.build.prepare.confirm)} done={startable}>
        <div className="assistant-card build-panel">
          <div className="build-backend">
            <ModelSettings
              build={{
                // Codex is not there to use: the form starts on the API.
                preferApi: Boolean(check?.problems.some((problem) => problem.code === 'codex_missing')),
                onPending: setPendingBackend,
                saver: saveBackend,
                onSaved: () => setRound((value) => value + 1),
                facts: (
                  <>
                    <div className="settings-row__text">
                      <span className="settings-row__label">{t(($) => $.build.prepare.backend)}</span>
                      <span className="settings-row__hint">
                        <Trans
                          i18nKey={($) => $.build.prepare.backendHint}
                          components={{ a: <a className="wc-link" href="#/settings" /> }}
                        />
                      </span>
                    </div>
                    <div className="build-facts">
                      {backend?.provider ? (
                        <>
                          <span>{t(($) => $.settings.model.backends[backend.provider!])}</span>
                          {backend.model && <code>{backend.model}</code>}
                        </>
                      ) : (
                        <span>{checking ? t(($) => $.build.prepare.checking) : t(($) => $.settings.run.none)}</span>
                      )}
                    </div>
                  </>
                ),
              }}
            />
          </div>

          {listed.length > 0 && (
            <div className="build-problems" role="alert">
              <strong>{t(($) => $.build.prepare.problems)}</strong>
              <ul>
                {listed.map((problem, index) => (
                  <li key={`${problem.code}-${index}`}>
                    <ProblemText problem={problem} />
                    {typeof problem.params.detail === 'string' && <ErrorDetails text={problem.params.detail} />}
                  </li>
                ))}
              </ul>
              <button className="wc-btn wc-btn--sm" type="button" disabled={checking} onClick={recheck}>
                {t(($) => $.build.prepare.recheck)}
              </button>
            </div>
          )}

          {estimable && !quick && (
            <EstimateRow
              estimate={estimate}
              unsaved={pendingBackend}
              estimating={estimating}
              unavailable={estimateError}
              probing={probing}
              probeError={probeError}
              onProbe={() => void probe()}
              onRetry={() => setEstimateRound((value) => value + 1)}
              onDismissProbeError={() => setProbeError(null)}
            />
          )}

          {apiBuild && !trialMissing && !pendingBackend && !estimating && (
            <div className="settings-row build-budget">
              <div className="settings-row__text">
                <label className="settings-row__label" htmlFor={limitId}>
                  {t(($) => $.build.estimate.limit)}
                </label>
                <span className="settings-row__hint" id={limitId + '-hint'}>
                  {t(($) => (canLimit ? $.build.estimate.limitHint : $.build.estimate.noLimitAvailable))}
                </span>
                {limitUsd !== undefined && estimate?.cost && limitUsd < estimate.cost.high && (
                  <span className="wc-field__hint" data-tone="danger" role="status">
                    {t(($) => $.build.estimate.belowEstimate)}
                  </span>
                )}
              </div>
              <div className="wc-input">
                <input
                  id={limitId}
                  type="number"
                  inputMode="decimal"
                  min="0"
                  step="any"
                  aria-describedby={limitId + '-hint'}
                  placeholder={t(($) => $.build.estimate.noLimit)}
                  value={limit}
                  onChange={(event) => setBudget({ value: event.target.value, rate })}
                  disabled={busy || (!canLimit && !limit)}
                />
              </div>
            </div>
          )}
          {error && (
            <div className="summary-error" role="alert">
              <span>{error}</span>
              <button className="wc-btn wc-btn--ghost wc-btn--sm" type="button" onClick={() => setError('')}>
                {t(($) => $.common.dismiss)}
              </button>
            </div>
          )}

          {profiled && (
            <div className="build-reorganize">
              <label className="wc-check build-consent">
                <input
                  type="checkbox"
                  checked={reorganize}
                  disabled={busy}
                  aria-describedby={reorganizeId}
                  onChange={() => setReorganize(!reorganize)}
                />
                <span className="wc-check__box" aria-hidden="true" />
                <span>{t(($) => $.build.prepare.reorganize)}</span>
              </label>
              <p className="build-step__note" id={reorganizeId}>
                {t(($) => $.build.prepare.reorganizeHint)}
              </p>
            </div>
          )}

          <div className="build-actions build-start">
            <label className="wc-check build-consent">
              <input type="checkbox" checked={consent} disabled={busy} onChange={() => setConsent(!consent)} />
              <span className="wc-check__box" aria-hidden="true" />
              <span>{t(($) => $.build.prepare.consent)}</span>
            </label>
            <button
              className="wc-btn wc-btn--primary wc-btn--lg"
              type="submit"
              disabled={!startable || busy}
              aria-describedby={needs.length ? needsId : undefined}
            >
              {profiled ? t(($) => $.build.prepare.update) : t(($) => $.build.prepare.start)}
            </button>
          </div>
          {needs.length > 0 && !busy && (
            <p className="build-needs" id={needsId}>
              {t(($) => $.build.prepare.startNeeds, {
                needs: new Intl.ListFormat(i18n.language, { type: 'conjunction' }).format(needs),
              })}
            </p>
          )}
        </div>
      </Step>
    </form>
  );
}

/** The stage a running build is on, big, above the bar of its progress. */
function Now({ status }: { status: BuildStatus }) {
  const { t } = useTranslation();
  const now = useNow(true);
  const { step, steps } = buildStep(status);
  const stage = status.stages[step - 1];
  const spent = spend(status.usage);
  const projection = projectBuild(status, now);
  // Before enough requests are in to project from, the estimate made before the build stands in.
  const forecast = projection
    ? t(($) => (projection.cost === null ? $.build.running.remaining : $.build.running.remainingCost), {
        time: timeText(projection.seconds, projection.seconds),
        amount: amountText(projection.cost ?? 0),
      })
    : estimatedTotal(status.estimate);
  return (
    <div className="build-now">
      <div className="build-now__text">
        <span className="build-now__step">{t(($) => $.build.running.step, { step, steps })}</span>
        <h3 className="build-now__stage">{t(($) => $.build.stages[stage.key])}</h3>
        <span className="build-now__meta">
          {stage.total != null && <span>{progressText(stage)}</span>}
          <span>
            {t(($) => $.build.running.elapsed, { time: clock((now - Date.parse(status.started_at)) / 1000) })}
          </span>
          {spent && <span>{t(($) => $.build.running.totalSpent, { amount: spent.text })}</span>}
          {status.cost_limit_usd != null && (
            <span>
              {t(($) => $.build.running.limit, { amount: budgetAmount(status.cost_limit_usd, i18n.language) })}
            </span>
          )}
          {forecast && <span>{forecast}</span>}
        </span>
        {overspent(status, projection) && (
          <p className="build-now__warn" role="status">
            <CircleAlert size={15} strokeWidth={2} aria-hidden="true" />
            {t(($) => $.build.running.overspent)}
          </p>
        )}
      </div>
      <BuildBar status={status} stage={stage.key} now={now} />
    </div>
  );
}

function Running({ status }: { status: BuildStatus }) {
  const { t } = useTranslation();
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  async function cancel() {
    const ok = await confirm({
      title: t(($) => $.build.running.confirmCancelTitle),
      body: t(($) => $.build.running.confirmCancel),
      action: t(($) => $.build.running.cancel),
      dismiss: t(($) => $.build.running.keep),
      tone: 'danger',
    });
    if (!ok) return;
    setBusy(true);
    try {
      await api.delete('build');
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      setBusy(false);
      await useBuildStore.getState().refresh();
    }
  }
  return (
    <section className="assistant-card build-card">
      <div className="assistant-card-head">
        <h2>{buildLabel(status)}</h2>
        <span className="assistant-state on">{t(($) => $.build.running.state)}</span>
      </div>
      <Now status={status} />
      <StageList status={status} />
      <p className="summary-hint">{t(($) => $.build.running.leave)}</p>
      {error && (
        <div className="summary-error" role="alert">
          <span>{error}</span>
          <button className="wc-btn wc-btn--ghost wc-btn--sm" type="button" onClick={() => setError('')}>
            {t(($) => $.common.dismiss)}
          </button>
        </div>
      )}
      <div className="build-actions">
        <button className="wc-btn wc-btn--danger" type="button" disabled={busy} onClick={() => void cancel()}>
          {t(($) => $.build.running.cancel)}
        </button>
      </div>
    </section>
  );
}

/** The clones there are, undefined until the server answers or when it fails. */
function useClones(): Character[] | undefined {
  const [clones, setClones] = useState<Character[]>();
  useEffect(() => {
    let active = true;
    api.get<Character[]>('v1/characters').then(
      (found) => active && setClones(found),
      () => undefined,
    );
    return () => {
      active = false;
    };
  }, []);
  return clones;
}

/** A succeeded build, celebrated until the owner goes on to the portrait or the clone, or builds another. */
function Celebration({ status }: { status: BuildStatus }) {
  const { t } = useTranslation();
  const forClone = status.purpose === 'clone';
  // A quick build has no portrait to open: the clone is all there is to go on to.
  const quick = status.level === 'quick';
  const clones = useClones();
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  // Counts the celebrations, so the picture can start again.
  const [round, setRound] = useState(0);
  const took = clock((Date.parse(status.finished_at ?? status.started_at) - Date.parse(status.started_at)) / 1000);
  const spent = spend(status.usage);
  const failed = status.stages.reduce((sum, stage) => sum + (stage.failed ?? 0), 0);
  const see = () => useBuildStore.getState().see(status.run);

  /** Opens the new portrait, if there is one, and the page at `hash` once `then` is done. */
  async function open(hash: string, then?: () => Promise<void>) {
    setBusy(true);
    setError('');
    try {
      // The server opens a build on finishing, but another version may have been opened since.
      if (!quick && !status.current) {
        await api.put('run', { name: status.run });
        useProfileStore.getState().resetSession();
        await useBuildStore.getState().refresh();
      }
      await then?.();
      see();
      // The new portrait opens as on a first visit, with the night intro.
      if (!quick) replayNightIntro();
      window.location.hash = hash;
    } catch (reason) {
      setError((reason as Error).message);
    } finally {
      setBusy(false);
    }
  }

  // A clone keeps the portrait it was given until it is given another.
  async function updateClones() {
    for (const clone of clones ?? []) await api.post(`v1/characters/${clone.id}/profile`);
    if (clones?.length) toast(t(($) => $.clone.settings.updated));
  }

  return (
    <section className="assistant-card build-card build-done">
      <button
        className="build-done__art"
        type="button"
        title={t(($) => $.build.finished.succeeded.replay)}
        aria-label={t(($) => $.build.finished.succeeded.replay)}
        onClick={() => setRound((value) => value + 1)}
      >
        <Party key={round} />
      </button>
      <span className="assistant-state on">{buildLabel(status)}</span>
      <h2 className="build-done__title">
        {quick ? t(($) => $.build.finished.quick.title) : t(($) => $.build.finished.succeeded.title)}
      </h2>
      <p className="build-done__facts">
        {status.chats != null && <span>{t(($) => $.build.finished.succeeded.read, { count: status.chats })}</span>}
        <span>{t(($) => $.build.finished.succeeded.took, { time: took })}</span>
        {spent && <span>{spent.text}</span>}
      </p>
      {failed > 0 && <p className="summary-hint">{t(($) => $.build.finished.succeeded.failed, { count: failed })}</p>}
      <p className="summary-hint">
        {quick ? (
          t(($) => $.build.finished.quick.hint)
        ) : (
          <Trans
            i18nKey={status.current ? ($) => $.build.finished.succeeded.opened : ($) => $.build.finished.succeeded.hint}
            components={{ a: <a className="wc-link" href="#/settings" /> }}
          />
        )}
      </p>
      {error && (
        <div className="summary-error" role="alert">
          <span>{error}</span>
          <button className="wc-btn wc-btn--ghost wc-btn--sm" type="button" onClick={() => setError('')}>
            {t(($) => $.common.dismiss)}
          </button>
        </div>
      )}
      <div className="build-actions build-done__actions">
        <button className="wc-btn wc-btn--lg" type="button" onClick={see}>
          {quick ? t(($) => $.build.finished.quick.raise) : t(($) => $.build.finished.another)}
        </button>
        {!quick && (
          <button
            className={`wc-btn wc-btn--lg ${forClone ? '' : 'wc-btn--primary'}`}
            type="button"
            disabled={busy}
            onClick={() => void open('#/')}
          >
            {status.current ? t(($) => $.build.finished.succeeded.view) : t(($) => $.build.finished.open)}
            {!forClone && <ArrowRight size={16} strokeWidth={2} aria-hidden="true" />}
          </button>
        )}
        {forClone && clones && (
          <button
            className="wc-btn wc-btn--primary wc-btn--lg"
            type="button"
            disabled={busy}
            onClick={() => void open('#/clone', updateClones)}
          >
            {!clones.length
              ? t(($) => $.clone.create.title)
              : quick
                ? t(($) => $.build.finished.quick.update)
                : t(($) => $.build.finished.succeeded.updateClone)}
            <ArrowRight size={16} strokeWidth={2} aria-hidden="true" />
          </button>
        )}
      </div>
      <details className="build-done__details">
        <summary>{t(($) => $.build.finished.succeeded.details)}</summary>
        <StageList status={status} />
      </details>
    </section>
  );
}

/** A build that failed, was cancelled or stopped without saying how. */
function Finished({ status, onAgain }: { status: BuildStatus; onAgain: () => void }) {
  const { t } = useTranslation();
  const stage = status.stages.find((item) => item.key === status.error?.key);
  const state = status.state as Exclude<BuildStatus['state'], 'running' | 'succeeded'>;
  const spent = spend(status.usage);
  const why = status.error && stopText(status.error);
  // The exception and the log, for a bug report: a cancelled build has nothing to report.
  const details = [
    status.error && [status.error.type, status.error.message].filter(Boolean).join(': '),
    status.log && t(($) => $.build.finished.log, { log: status.log }),
  ]
    .filter(Boolean)
    .join('\n');

  return (
    <section className="assistant-card build-card">
      <div className="assistant-card-head">
        <h2>{t(($) => $.build.finished[state].title)}</h2>
        <span className="assistant-state">{buildLabel(status)}</span>
      </div>
      <p className="summary-hint">{t(($) => $.build.finished[state].hint)}</p>
      {spent && (
        <p className="summary-hint">
          {spent.kind === 'cost'
            ? t(($) => $.build.finished.spentCost, { amount: spent.value })
            : t(($) => $.build.finished.spentTokens, { tokens: spent.value })}
        </p>
      )}
      {status.error && (
        <div className="build-problems" role="alert">
          <strong>
            {stage
              ? t(($) => $.build.finished.stoppedAt, { stage: t(($) => $.build.stages[stage.key]) })
              : t(($) => $.build.finished.stoppedBefore)}
          </strong>
          {why && <p>{why}</p>}
        </div>
      )}
      {state !== 'cancelled' && details && <ErrorDetails text={details} />}
      <StageList status={status} />
      <div className="build-actions">
        <button className="wc-btn wc-btn--primary" type="button" onClick={onAgain}>
          {t(($) => $.build.finished.again)}
        </button>
      </div>
    </section>
  );
}

export function BuildApp() {
  const { t } = useTranslation();
  const status = useBuildStatus();
  const seen = useBuildStore((state) => state.seen);
  // A build that did not succeed stays on the page until the owner asks for another.
  const [fresh, setFresh] = useState(false);
  useEffect(() => {
    if (status?.state === 'running') setFresh(false);
  }, [status?.state]);

  if (status === undefined)
    return (
      <div className="load-state">
        <BrandMark className="loading-mark" />
        <h1>{t(($) => $.build.loading)}</h1>
      </div>
    );
  let body;
  if (status?.state === 'running') body = <Running status={status} />;
  else if (status?.state === 'succeeded' && status.run !== seen) body = <Celebration status={status} />;
  else if (status && status.state !== 'succeeded' && !fresh)
    body = <Finished status={status} onAgain={() => setFresh(true)} />;
  // What a build does is said once, before it starts.
  const preparing = !body;
  body ??= <Prepare last={status} />;
  return (
    <div className="summary-page">
      <PageTopbar mode="build" heading={t(($) => $.build.title)} />
      <main className="summary-main assistant-main build-main">
        <section className="summary-intro">
          <h1>{t(($) => $.build.title)}</h1>
          {preparing && <p>{t(($) => $.build.intro)}</p>}
        </section>
        {body}
      </main>
    </div>
  );
}
