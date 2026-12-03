# Changelog

Notable changes to RegCheck. The application version lives in
`APP_VERSION` in `backend/main.py` and is what `/openapi.json` reports.


## Unreleased

### Registration sources
- Added: registration version selection for trial-registry runs, as
  `--registration-version` on the `clinical` CLI command (and a
  `registration_version` column in a batch manifest) and as the
  `registration_version` form field of `/api/v1/compare`. Values: `auto`
  (default, unchanged behaviour: the version in force when the study started),
  `latest`, `first`, a date `YYYY-MM-DD` (the version in force on that date),
  or a version number counted from 1 as on the registry's website.
  ClinicalTrials.gov supports all of them. ISRCTN supports `auto`, `latest`,
  `first` and a date, reconstructed from the record's change notes with the
  same per-field recovery tiers. A registry that publishes only its current
  record refuses a request for an earlier version instead of answering it with
  today's text.
- Added: EudraCT (EU Clinical Trials Register) as a registration source, by
  EudraCT number (`2004-000612-54`). The register holds one protocol record per
  member state; the earliest-entered record is used unless a country is named
  (`2004-000612-54/SE`). The register keeps no version history, so the current
  record is compared and the report says so.
- Added: CTIS as a registration source, by EU CT number (`2022-500024-30-00`).
  CTIS publishes only the currently authorised application; the report states
  how many modifications were authorised after recruitment started.
- Fixed: an OSF registration whose form holds only a short summary (typically
  an "Open-Ended Registration") was compared on that summary alone. When the
  form answers are short, the registration's wiki pages are now read too, and
  if there is still little text, the documents attached to the registration
  (PDF, DOCX, TXT, HTML, XML; up to 5). Each is headed with where it came from.
- Added: a report built from a registration with almost no text now says so in
  a notice above the report, in CLI output (`warnings`, and on stderr) and in
  the API's `settings.registration_warning`, instead of presenting its verdicts
  as if a full registration had been compared. Whether to run is the user's
  choice: the wizard asks before queueing (as before), the CLI asks on a
  terminal (`--thin-registration ask|continue|stop`; a batch never prompts),
  and the API takes `thin_registration=stop` to end the job instead. The
  threshold (`PREFLIGHT_MIN_REGISTRATION_CHARS`, shared with the wizard's
  pre-flight warning) now defaults to 1000 characters, up from 400.
- Fixed: the wizard's pre-flight check never ran for OSF links (the probe
  failed on a wrong call and was skipped silently), so a near-empty OSF
  registration was submitted without the "Very little text" prompt. The check
  also now covers several registration files uploaded together (judged on
  their combined text) instead of being skipped.
- Changed: the web wizard offers "Other trial registry (EudraCT, CTIS, ANZCTR,
  ChiCTR)" as a registration source, with a note on what those registries can
  and can't provide.
- Fixed: a submission rejected for a bad registration ID, OSF link or file
  type no longer leaves its already-uploaded paper in storage. Every input is
  validated, and every file size-checked, before anything is stored.
- Removed: the unused `nltk` dependency (and `joblib`, `defusedxml`, which only
  it needed), the retired `POST /append_result/{task_id}` route, and unused
  helpers (`fetch_trial_json`, `extract_flattened_trial`, `extract_nested_trial`,
  `flatten_json`, `count_tokens`, `decode_and_normalize`).
- Fixed: converting a TXT file to PDF printed the text many times over on each
  page.
- Added: ANZCTR (`ACTRN12620000445976`) and ChiCTR (`ChiCTR2000029308`) as
  registration sources. Neither registry can be read by a program and RegCheck
  does not work around their bot checks, so both are read from the WHO ICTRP
  mirror: the WHO Trial Registration Data Set only, as last refreshed there
  (the date is stated in the report, and can be years old), with no earlier
  versions. Contact details are not imported.
- Added: a registration can be supplied as a registry page saved from a browser
  (HTML, or printed to PDF; TXT and DOCX also work): `--registration-file` on
  the `clinical` CLI command, a `registration_file` column in a batch manifest,
  and the `registration_file` upload of `/api/v1/compare`. This is the route to
  the full ANZCTR or ChiCTR record and to a historical version page of any
  registry. Nothing is fetched, the version compared is the one on the page (a
  registration version can't be requested alongside it), and a supplied
  registration ID must appear on the page.
- Changed: every trial-registry run now records which registry and version
  were compared: in the report's "View settings", in the API's
  `settings.registration_recovery`, and in CLI JSON output under
  `registration` (the CLI also prints it on stderr). The ClinicalTrials.gov
  metadata gains `selected_version_number` (1-based, as on the website);
  `selected_version` keeps the API's 0-based numbering for existing reports.
- Added: ISRCTN as a registration source (wizard, `/api/v1/compare` and the
  `clinical` CLI command, as `registration_id`). ISRCTN's API serves only the
  current record, so the registration in force at recruitment start is
  reconstructed from the record's own change notes ("Current ... as of",
  "Previous ...", "Added ...", inline "(updated ..., previously: ...)"), field
  by field. Each field gets a recovery tier (confirmed, probable, unverified,
  unrecoverable, or registered after start) that the report's "View settings"
  lists. Trials registered after recruitment started use the text as first
  registered.

### Comparison engine
- Fixed: multi-study runs now tell every per-dimension judgement which study
  the registration belongs to (the label and any user note from the wizard's
  "experiment" fields). The paper text was already isolated to that study
  upstream, but the judge never knew: residual mentions of sibling studies
  (introduction, joint method sections, general discussion, cross-references)
  were read as ambiguity and produced "insufficient evidence — unclear which
  study the registration refers to". The label is also passed when isolation
  fails and the full paper is used, where it matters more.
- Fixed: the targeted verification pass now loops. Previously only pass 1's
  unlocated elements were searched; the re-judgement on augmented evidence
  produced its own unlocated lists — the ones actually emitted — which went
  unsearched, letting the final output claim elements as unlocated that are
  verbatim in the document (validation article 43). Each judgement's new
  unlocated elements are now searched and re-judged until convergence (each
  element searched at most once; capped at 3 augmentation rounds).

### Report viewer
- Fixed: opening the Evidence view scrolled only the registration pane to its
  quote; the paper pane stayed at the top. Both document panes now open on
  their first located quote (clicking a quote still moves only its own pane).

### Document intake
- Fixed: references stripping no longer truncates a registration at an
  *early* "References" heading (e.g. an OSF registration description citing
  literature — osf.io/v734e lost 94% of its form content). Only a genuinely
  trailing section (last heading match, in the final 40% of the text) is cut.
- XML uploads (`.xml`) accepted everywhere documents are: web wizard, API,
  OSF links, and CLI. Well-formed XML (e.g. JATS/PMC article XML) gets a
  structure-aware stdlib parse (no external-entity resolution); malformed
  XML falls back to the tolerant markup-soup extractor.

### CLI
- `--additional-preregistration PATH` (repeatable, `general` subcommand):
  merge extra registered materials (analysis plans, appendices, amendments)
  with the main preregistration, using the same labelled-separator
  combination as the web app's multi-file upload. Batch manifests get the
  matching `additional_preregistration` column (`;`-separated paths).


## 1.0.0 — 2026-07

First stable release. Highlights relative to the public beta:

### Comparison engine
- Rewritten verdict semantics: literal, severity-orthogonal deviations;
  specification-as-stated bounds; strict verdict precedence
  (deviation > insufficient evidence > consistent, mutual silence is never
  consistency); registered-element anchoring; CONSORT-based rules for
  unregistered additions; substance-over-surface judging (claim strength and
  epistemic status count as substance).
- Verification loop: elements the judge cannot locate trigger a targeted
  full-document search, then a re-judgement with the recovered excerpts.
- Quotes-as-IDs prompting with server-side quote reconstruction; evidence
  cards now show the excerpts the judge actually cited (falling back to all
  retrieved excerpts).
- Optional consensus voting (independent strands, plurality verdict with a
  recall-biased tiebreak).
- Registered Reports mode (Stage 1 vs Stage 2), including a deterministic
  carried-forward-text check; political-science and preclinical dimension
  presets; a dedicated preclinical comparison context for animal registrations.

### Platform
- Accounts (Google + ORCID), report ownership, naming, public/private
  visibility with allow-lists, and a keyed public API under `/api/v1`.
- Document intake: PDF (local PyMuPDF by default), DOCX, TXT, HTML uploads;
  ClinicalTrials.gov and OSF registration fetch; multi-file combining.
- Report viewer with three-tier quote tracing, offline HTML export, and a
  post-run settings disclosure (including the parser actually used).

### Hardening (v1.0.0 release gate)
- Ownership can no longer be asserted from a stale browser session; report
  visibility fails closed when metadata is incomplete.
- Deletion tombstones, regenerate idempotency, worker leases + heartbeats
  (deploy-overlap safe); `/ready` readiness probe.
- External parsing services are opt-in only; documents are never sent to an
  external OCR service by default, and any fallback parser is disclosed.
- Streamed, size-capped OSF downloads; aggregate upload and dimension caps.
- TLS verification on by default for Redis and Postgres (explicit opt-outs
  for managed providers with self-signed certificates).
- Dependency refresh to a pip-audit-clean set; self-hosted Swagger UI under
  the site CSP; CI (tests, lint, audit, migrations) with a hash-locked
  lockfile.
- Fixed `og:image`/`twitter:image` emitting a double-prefixed URL
  (`https://hosthttps://host/...`): Starlette's `url_for` is already
  absolute, so `base_url` is no longer prepended. Social cards now resolve.
- Removed the beta-era blanket `noindex,nofollow` from public pages
  (home, wizard, team, FAQ, contact, privacy, API docs, demo, jobs) —
  the site was invisible to search engines. Report, post-run, and account
  surfaces keep `noindex` deliberately (reports are public-by-link).
- Post-submit page hardened against content blockers: moved from
  `/survey/{id}` to `/next-steps/{id}` (old URL 301s; old form posts still
  accepted) and all `survey-*` selectors renamed — annoyance filter lists
  target survey-named URLs and elements, and this page is the only path from
  a submitted wizard to the report. A "View your report" link outside the
  hideable card (plus an auto-redirect when the report is ready but the card
  is hidden) guarantees the page is never a dead end. Survey analytics,
  Redis keys, and the account-offer step are unchanged.
- Wizard resilience against content blockers: a per-step guard detects
  controls force-hidden by extension-injected CSS and restores them with
  inline `!important` styles; if the wizard script itself is blocked (or
  recovery fails), a fallback notice tells the user a browser extension is
  interfering instead of leaving a silently dead page.
- Frame-bust cross-site iframe embeds: requests carrying `Sec-Fetch-Dest:
  iframe` + `Sec-Fetch-Site: cross-site` get a tiny page that navigates the
  top window to the canonical site (`CANONICAL_BASE_URL`, default
  `https://regcheck.app`), preserving path and query. Rescues browsers still
  rendering the cached pre-migration registrar masking page, whose embedded
  frame the CSP otherwise correctly blanks.
- Registration-quality evaluation (single-document completeness assessment)
  moved to its own product, PreCheck, maintained in a separate codebase. The
  Tools menu now links to the PreCheck site (`PRECHECK_URL`, default
  `https://precheck.app`). Existing quality reports remain viewable.
- Live cost tracking: per-run token/cost estimates shown on reports and in the
  CLI; chain-of-thought capture for providers that expose it (CSV exports
  only); `python -m backend.cli batch` for manifest-driven batch runs.
