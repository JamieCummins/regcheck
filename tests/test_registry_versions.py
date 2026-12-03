"""Registration-version selection: the selector grammar, ClinicalTrials.gov
history, ISRCTN reconstruction at a chosen reference, and the plumbing that
carries the choice from CLI / API / worker into the comparison."""

import asyncio
from datetime import date

import pytest

from backend import cli
from backend.services import isrctn, registries, trials
from backend.services.registry_versions import (
    AUTO,
    VersionSelector,
    parse_version_selector,
    require_current_only,
)

from test_isrctn import CHAIN, _record

# ---------------------------------------------------------------- the selector


@pytest.mark.parametrize(
    "raw, kind",
    [(None, "auto"), ("", "auto"), ("auto", "auto"), (" Latest ", "latest"), ("current", "latest"),
     ("first", "first"), ("original", "first")],
)
def test_keyword_selectors(raw, kind):
    assert parse_version_selector(raw).kind == kind


def test_number_and_date_selectors():
    assert parse_version_selector("3") == VersionSelector("number", number=3)
    assert parse_version_selector("v12").number == 12
    assert parse_version_selector(2).number == 2
    assert parse_version_selector("2021-03-05").on == date(2021, 3, 5)
    assert str(parse_version_selector("2021-3-5")) == "2021-03-05"
    assert parse_version_selector(AUTO) is AUTO


@pytest.mark.parametrize("raw", ["0", "v0", "2021-13-01", "2021-02-30", "newest", "1.5", "-1", "03/05/2021"])
def test_bad_selectors_are_rejected(raw):
    with pytest.raises(ValueError):
        parse_version_selector(raw)


def test_current_only_registries_refuse_earlier_versions():
    require_current_only(parse_version_selector("auto"), "X")
    require_current_only(parse_version_selector("latest"), "X")
    for raw in ("first", "2", "2020-01-01"):
        with pytest.raises(ValueError, match="only the current version"):
            require_current_only(parse_version_selector(raw), "X")


# ----------------------------------------------------------- ClinicalTrials.gov


class _Response:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _HistorySession:
    """Three versions (API 0..2 = website 1..3); the study started 2020-06-01,
    while version 2 (API 1) was in force."""

    history = [
        {"version": 0, "date": "2020-01-01"},
        {"version": 1, "date": "2020-05-01"},
        {"version": 2, "date": "2021-01-01"},
    ]
    start = "2020-06-01"

    def __init__(self):
        self.urls = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, url, timeout=None):
        self.urls.append(url)
        if url.endswith("/history"):
            return _Response({"changes": self.history})
        if "/history/" in url:
            return _Response({"study": {"protocolSection": {"marker": f"v{url.rsplit('/', 1)[1]}"}}})
        return _Response(
            {"protocolSection": {"marker": "latest", "statusModule": {"startDateStruct": {"date": self.start}}}}
        )


@pytest.fixture
def ctgov(monkeypatch):
    monkeypatch.setattr(trials.requests, "Session", _HistorySession)


def _marker(study):
    return study["protocolSection"]["marker"]


def test_ctgov_auto_keeps_the_version_in_force_at_study_start(ctgov):
    study, meta = trials.fetch_trial_json_with_metadata("NCT00000001")
    assert _marker(study) == "v1"
    assert meta["selected_version"] == 1 and meta["selected_version_number"] == 2
    assert meta["selected_version_date"] == "2020-05-01"
    assert meta["source"] == "history" and meta["version_selector"] == "auto"
    assert meta["registry"] == "clinicaltrials.gov"


def test_ctgov_latest_and_first(ctgov):
    study, meta = trials.fetch_trial_json_with_metadata("NCT00000001", "latest")
    assert _marker(study) == "latest"
    assert meta["selected_version_number"] == 3 and meta["source"] == "latest"
    assert meta["selected_version_date"] == "2021-01-01"

    study, meta = trials.fetch_trial_json_with_metadata("NCT00000001", "first")
    assert _marker(study) == "v0"
    assert meta["selected_version_number"] == 1 and meta["selected_version"] == 0


def test_ctgov_version_numbers_follow_the_website(ctgov):
    # Website version 2 is the API's version 1.
    study, meta = trials.fetch_trial_json_with_metadata("NCT00000001", "2")
    assert _marker(study) == "v1" and meta["selected_version_number"] == 2
    # The newest version is served from the main study endpoint.
    study, meta = trials.fetch_trial_json_with_metadata("NCT00000001", 3)
    assert _marker(study) == "latest" and meta["selected_version_number"] == 3
    with pytest.raises(ValueError, match="no version 4.*versions 1 to 3"):
        trials.fetch_trial_json_with_metadata("NCT00000001", "4")


def test_ctgov_version_by_date(ctgov):
    study, meta = trials.fetch_trial_json_with_metadata("NCT00000001", "2020-04-30")
    assert _marker(study) == "v0"
    study, meta = trials.fetch_trial_json_with_metadata("NCT00000001", "2020-05-01")
    assert _marker(study) == "v1" and meta["version_selector"] == "2020-05-01"
    study, meta = trials.fetch_trial_json_with_metadata("NCT00000001", "2030-01-01")
    assert _marker(study) == "latest"
    with pytest.raises(ValueError, match="first version is dated 2020-01-01"):
        trials.fetch_trial_json_with_metadata("NCT00000001", "2019-12-31")


def test_ctgov_explicit_version_works_without_a_start_date(monkeypatch):
    class _NoStart(_HistorySession):
        start = None

    monkeypatch.setattr(trials.requests, "Session", _NoStart)
    study, meta = trials.fetch_trial_json_with_metadata("NCT00000001")
    assert _marker(study) == "latest" and meta["selected_version"] is None
    study, meta = trials.fetch_trial_json_with_metadata("NCT00000001", "first")
    assert _marker(study) == "v0"


def test_ctgov_version_labels(ctgov):
    _s, meta = trials.fetch_trial_json_with_metadata("NCT00000001")
    assert registries.version_label(meta) == (
        "NCT00000001, version 2 of 3, dated 2020-05-01 (in force at study start, 2020-06-01)"
    )
    _s, meta = trials.fetch_trial_json_with_metadata("NCT00000001", "first")
    assert registries.version_label(meta) == "NCT00000001, version 1 of 3, dated 2020-01-01 (first version)"
    _s, meta = trials.fetch_trial_json_with_metadata("NCT00000001", "2020-12-31")
    assert registries.version_label(meta).endswith("(in force on 2020-12-31)")


# ----------------------------------------------------------------------- ISRCTN


def _isrctn(version, **kwargs):
    xml = _record(**kwargs)
    nested, meta = isrctn.extract_nested_trial_with_metadata(
        "ISRCTN12345678", xml_fetcher=lambda _: xml, version=version
    )
    return nested, meta, {f["field"]: f for f in meta["fields"]}


def test_isrctn_latest_uses_the_current_text():
    nested, meta, fields = _isrctn("latest", primary=CHAIN, start="2021-01-01")
    assert nested["Outcomes"]["Primary outcome"] == "Depression (PHQ-9) at 6, 12 and 24 weeks"
    assert fields["Primary outcome"]["tier"] == "confirmed"
    assert meta["source"] == "latest" and meta["version_selector"] == "latest"
    assert meta["reference_date"] == "2023-06-01"
    assert registries.version_label(meta) == "ISRCTN12345678, as last updated (2023-06-01)"


def test_isrctn_first_uses_the_text_as_registered():
    nested, meta, fields = _isrctn("first", primary=CHAIN, start="2021-01-01")
    assert nested["Outcomes"]["Primary outcome"] == "Depression (BDI-II) at 12 weeks"
    assert fields["Primary outcome"]["tier"] == "confirmed"
    assert "registration" in fields["Primary outcome"]["reason"]
    assert meta["reference_date"] == "2020-01-10" and meta["source"] == "reconstructed"


def test_isrctn_date_picks_the_version_in_force_then():
    nested, meta, _fields = _isrctn("2020-02-01", primary=CHAIN, start="2021-01-01")
    assert nested["Outcomes"]["Primary outcome"] == "Depression (BDI-II) at 12 weeks"
    nested, meta, fields = _isrctn("2021-06-01", primary=CHAIN, start="2020-03-01")
    assert nested["Outcomes"]["Primary outcome"] == "Depression (PHQ-9) at 6 and 12 weeks"
    assert "2021-06-01" in fields["Primary outcome"]["reason"]
    assert registries.version_label(meta) == "ISRCTN12345678, version in force on 2021-06-01"


def test_isrctn_explicit_version_ignores_retrospective_registration():
    # Registered after recruitment started: ``auto`` tiers fields retrospective,
    # an explicit date is answered as asked.
    _n, _m, fields = _isrctn(None, primary=CHAIN, start="2019-06-01")
    assert fields["Primary outcome"]["tier"] == "retrospective"
    nested, _m, fields = _isrctn("2021-06-01", primary=CHAIN, start="2019-06-01")
    assert fields["Primary outcome"]["tier"] == "confirmed"
    assert nested["Outcomes"]["Primary outcome"] == "Depression (PHQ-9) at 6 and 12 weeks"


def test_isrctn_refuses_what_it_cannot_serve():
    with pytest.raises(ValueError, match="no numbered versions"):
        _isrctn("2", primary=CHAIN)
    with pytest.raises(ValueError, match="not registered until 2020-01-10"):
        _isrctn("2019-12-01", primary=CHAIN)


def test_isrctn_auto_is_unchanged_and_labelled():
    nested, meta, _fields = _isrctn(None, primary=CHAIN, start="2021-01-01")
    assert nested["Outcomes"]["Primary outcome"] == "Depression (PHQ-9) at 6 and 12 weeks"
    assert meta["version_selector"] == "auto" and meta["reference_date"] == "2021-01-01"
    assert registries.version_label(meta) == (
        "ISRCTN12345678, version in force at recruitment start (2021-01-01)"
    )


# --------------------------------------------------------------------- plumbing


def test_cli_registration_version_flag():
    base = ["clinical", "--registration-id", "NCT01234567", "--paper", "p.pdf"]
    assert cli.build_parser().parse_args(base).registration_version == "auto"
    args = cli.build_parser().parse_args([*base, "--registration-version", "2021-03-05"])
    assert args.registration_version == "2021-03-05"


def test_batch_rows_carry_the_registration_version():
    batch = cli.build_parser().parse_args(["batch", "--manifest", "m.csv", "--output-dir", "out"])
    row = {"type": "clinical", "registration_id": "NCT01234567", "registration_version": "first", "paper": "p.pdf"}
    assert cli._batch_row_namespace(batch, row).registration_version == "first"
    assert cli._batch_row_namespace(batch, {"paper": "p.pdf"}).registration_version is None


@pytest.mark.asyncio
async def test_cli_passes_the_version_and_reports_what_was_compared(monkeypatch, capsys):
    from backend.services.comparisons import ComparisonResult

    seen = {}

    async def fake_comparison(registration_id, *args, **kwargs):
        seen.update(kwargs, registration_id=registration_id)
        return ComparisonResult(items=[], registration={"version_label": "NCT01234567, version 1 of 3"})

    monkeypatch.setattr(cli, "clinical_trial_comparison", fake_comparison)
    args = cli.build_parser().parse_args(
        ["clinical", "--registration-id", "NCT01234567", "--paper", "p.pdf", "--registration-version", "first"]
    )
    payload = await cli._run_clinical(args)
    assert seen["registration_version"] == "first"
    assert payload["registration"]["version_label"] == "NCT01234567, version 1 of 3"
    assert "Registration: NCT01234567, version 1 of 3" in capsys.readouterr().err


def test_worker_passes_the_registration_version(tmp_path, monkeypatch):
    import backend.worker as worker_mod

    from test_worker import FakeRedis, _make_job

    seen = {}

    async def stub(*args, **kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(worker_mod, "clinical_trial_comparison", stub)

    def dispatch(job):
        # A private loop: asyncio.run() would clear the global current loop that
        # later legacy tests (test_sharing, test_report_export) still rely on.
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(worker_mod._dispatch_job(job, FakeRedis()))
        finally:
            loop.close()

    job, _paper = _make_job(
        tmp_path, comparison_type="clinical_trials", registration_id="NCT01234567", registration_version="2"
    )
    dispatch(job)
    assert seen["registration_version"] == "2"

    # A job queued before the option existed has no such key: auto.
    seen.clear()
    job, _paper = _make_job(tmp_path, comparison_type="clinical_trials", registration_id="NCT01234567")
    dispatch(job)
    assert seen["registration_version"] is None


def test_route_validation_normalises_and_rejects_versions():
    from fastapi import HTTPException

    from backend.routes.comparisons import _validate_trial_registration_id as validate

    assert validate("NCT01234567") == "auto"
    assert validate("NCT01234567", " V3 ") == "3"
    assert validate("ISRCTN17573805", "2021-3-5") == "2021-03-05"
    assert validate("2004-000612-54/SE", "latest") == "latest"
    for registration_id, version in [
        ("NCT01234567", "newest"),
        ("ISRCTN17573805", "2"),
        ("2004-000612-54", "first"),
        ("2022-500024-30-00", "2023-01-01"),
        ("not a registry id", None),
    ]:
        with pytest.raises(HTTPException) as exc_info:
            validate(registration_id, version)
        assert exc_info.value.status_code == 400


@pytest.mark.asyncio
async def test_comparison_fetches_the_requested_version(tmp_path, monkeypatch):
    from backend.services import comparisons
    from backend.services.comparisons import ComparisonResult

    seen = {}

    def fake_ctgov(nct_id, **kwargs):
        seen["nct_id"], seen["kwargs"] = nct_id, kwargs
        return {"Design": {"Enrollment": "300"}}, {
            "registry": "clinicaltrials.gov", "nct_id": nct_id, "version_selector": str(kwargs.get("version", "auto")),
            "selected_version": 0, "selected_version_number": 1, "selected_version_date": "2020-01-01",
            "history_length": 3, "latest_history_version": 2, "start_date": "2020-06-01", "source": "history",
        }

    monkeypatch.setattr(comparisons, "extract_nested_trial_with_metadata", fake_ctgov)
    paper = tmp_path / "paper.txt"
    paper.write_text("Paper text.")

    def fake_run(prereg, paper_text, client, dimension, **kwargs):
        return ComparisonResult(items=[])

    result = await comparisons.clinical_trial_comparison(
        "https://clinicaltrials.gov/study/NCT01234567", str(paper), ".txt", "openai", parser_choice="pymupdf",
        selected_dimensions=[{"dimension": "Sample size", "definition": "d"}],
        comparison_runner=fake_run, registration_version="first",
    )
    assert seen["nct_id"] == "NCT01234567"
    assert str(seen["kwargs"]["version"]) == "first"
    assert result.registration["registry_label"] == "ClinicalTrials.gov"
    assert result.registration["version_label"] == "NCT01234567, version 1 of 3, dated 2020-01-01 (first version)"

    # ``auto`` is passed by omission, so pre-existing fetchers keep working.
    await comparisons.clinical_trial_comparison(
        "NCT01234567", str(paper), ".txt", "openai", parser_choice="pymupdf",
        selected_dimensions=[{"dimension": "Sample size", "definition": "d"}], comparison_runner=fake_run,
    )
    assert seen["kwargs"] == {}

    with pytest.raises(ValueError, match="Unrecognised registration version"):
        await comparisons.clinical_trial_comparison(
            "NCT01234567", str(paper), ".txt", "openai", comparison_runner=fake_run, registration_version="newest",
        )
