"""ANZCTR and ChiCTR via the WHO ICTRP mirror, and registrations supplied as a
registry page saved from a browser."""

import asyncio

import pytest

from backend import cli
from backend.services import ictrp, registries, saved_registration


def _span(element_id, value):
    return f'<tr><td>label</td><td><span id="{element_id}">{value}</span></td></tr>'


def _page(**over):
    head = {
        "DescriptionLabel": "ANZCTR",
        "Last_updatedLabel": "5 January 2026",
        "TrialIDLabel": "ACTRN12620000445976",
        "Date_registrationLabel": "06/04/2020",
        "Label1": "Yes",
        "Primary_sponsorLabel": "University of Melbourne",
        "Public_titleLabel": "Australasian COVID-19 Trial",
        "AcronymLabel": "",
        "Scientific_titleLabel": "An adaptive platform trial",
        "Date_enrollementLabel": "28/07/2020",
        "Target_sizeLabel": "2200",
        "Recruitment_statusLabel": "Recruiting",
        "Study_typeLabel": "Interventional",
        "Study_designLabel": "Allocation: Randomised controlled trial",
        "PhaseLabel": "Phase 3",
    }
    head.update(over)
    rows = [_span(f"DataList3_ctl01_{key}", value) for key, value in head.items()]
    rows += [
        '<a id="Menu1_SkipLink">Skip</a>',
        '<a id="DataList3_ctl01_HyperLink12" href="x">https://anzctr.org.au/ACTRN12620000445976.aspx</a>',
        _span("DataList2_ctl01_Country_Label", "Australia"),
        _span("DataList2_ctl02_Country_Label", "New Zealand"),
        _span("DataList4_ctl01_EmailLabel", "someone@example.org"),
        _span("DataList6_ctl01_Inclusion_criteriaLabel", "Inclusion criteria: Adults<br>admitted to hospital"),
        _span("DataList6_ctl01_Exclusion_criteriaLabel", "Exclusion criteria: Death imminent"),
        _span("DataList6_ctl01_Label8", "18 Years"),
        _span("DataList6_ctl01_Label11", "No limit"),
        _span("DataList6_ctl01_Label12", "Both males and females"),
        _span("DataList8_ctl01_Condition_FreeTextLabel", "COVID-19"),
        _span("DataList8_ctl02_Condition_FreeTextLabel", "COVID-19"),
        _span("DataList10_ctl01_Intervention_FreeTextLabel", "Nafamostat infusion &amp; standard care"),
        _span("DataList12_ctl01_Outcome_NameLabel", "Death or organ support [ Day 21]"),
        _span("DataList12_ctl01_Time_Frame1Label", ""),
        _span("DataList14_ctl01_Outcome_NameLabel", "All-cause mortality"),
        _span("DataList14_ctl01_Time_Frame2Label", "Day 28"),
        _span("DataList14_ctl02_Outcome_NameLabel", "Length of hospital stay"),
        _span("DataList14_ctl02_Time_Frame2Label", ""),
        _span("DataList16_ctl01_SecondaryIDLabel", "NCT04483960"),
    ]
    return "<html><body><table>" + "".join(rows) + "</table></body></html>"


EMPTY_PAGE = '<html><body><table id="DataList3"></table></body></html>'


# ------------------------------------------------------------------------- ids


@pytest.mark.parametrize(
    "text, anzctr, chictr",
    [
        ("actrn12620000445976", "ACTRN12620000445976", None),
        ("https://anzctr.org.au/ACTRN12620000445976.aspx", "ACTRN12620000445976", None),
        ("ACTRN 12620000445976", "ACTRN12620000445976", None),
        ("ACTRN126200004459761", None, None),
        ("chictr2000029308", None, "ChiCTR2000029308"),
        ("ChiCTR-TRC-12002399", None, "ChiCTR-TRC-12002399"),
        ("chictr-ipr-15006539", None, "ChiCTR-IPR-15006539"),
        ("ChiCTR20000293081", None, None),
        ("NCT01234567", None, None),
    ],
)
def test_ids(text, anzctr, chictr):
    assert ictrp.find_anzctr_id(text) == anzctr
    assert ictrp.find_chictr_id(text) == chictr


# ----------------------------------------------------------------------- ictrp


def test_ictrp_record_is_parsed_without_contacts():
    nested, metadata = ictrp.extract_nested_trial_with_metadata(
        "ACTRN12620000445976", html_fetcher=lambda _id: _page()
    )
    assert nested["Identification"]["Main ID"] == "ACTRN12620000445976"
    assert "Acronym" not in nested["Identification"]  # empty fields are dropped
    assert nested["Identification"]["Secondary IDs"] == "NCT04483960"
    assert nested["Design"]["Countries of recruitment"] == "Australia, New Zealand"
    assert nested["Eligibility"]["Inclusion criteria"] == "Adults\nadmitted to hospital"
    assert nested["Eligibility"]["Exclusion criteria"] == "Death imminent"
    assert nested["Conditions and interventions"]["Health conditions or problems studied"] == "COVID-19"
    assert nested["Conditions and interventions"]["Interventions"] == "Nafamostat infusion & standard care"
    assert nested["Outcomes"] == {
        "Primary outcome": "Death or organ support [ Day 21]",
        "Secondary outcome 1": "All-cause mortality [Timepoint: Day 28]",
        "Secondary outcome 2": "Length of hospital stay",
    }
    assert nested["Dates and status"]["Date of first enrolment"] == "2020-07-28"
    assert "someone@example.org" not in str(nested)

    assert metadata["registry"] == "anzctr" and metadata["anzctr_id"] == "ACTRN12620000445976"
    assert metadata["mirror_last_refreshed"] == "2026-01-05"
    assert metadata["registration_date"] == "2020-04-06" and metadata["start_date"] == "2020-07-28"
    assert metadata["prospective"] is True
    assert metadata["versioned"] is False and metadata["source"] == "ictrp"
    assert metadata["record_url"] == "https://anzctr.org.au/ACTRN12620000445976.aspx"


def test_chictr_record_uses_iso_dates_and_flags_retrospective_registration():
    page = _page(
        DescriptionLabel="ChiCTR", TrialIDLabel="ChiCTR2000029308", Last_updatedLabel="9 March 2020",
        Date_registrationLabel="2020-01-23", Date_enrollementLabel="2020-01-10", Label1="No",
    )
    _nested, metadata = ictrp.extract_nested_trial_with_metadata("ChiCTR2000029308", html_fetcher=lambda _id: page)
    assert metadata["registry"] == "chictr" and metadata["chictr_id"] == "ChiCTR2000029308"
    assert metadata["prospective"] is False
    label = registries.version_label(metadata)
    assert label.startswith("ChiCTR2000029308, current record as mirrored by WHO ICTRP (last refreshed 2020-03-09)")
    assert "Registered 2020-01-23, after first enrolment (2020-01-10)" in label


def test_ictrp_unknown_id_and_unsupported_versions():
    with pytest.raises(ValueError, match="has no record for ACTRN00000000000000"):
        ictrp.extract_nested_trial_with_metadata("ACTRN00000000000000", html_fetcher=lambda _id: EMPTY_PAGE)
    with pytest.raises(ValueError, match="Unable to find an ANZCTR ID"):
        ictrp.extract_nested_trial_with_metadata("NCT01234567", html_fetcher=lambda _id: _page())

    def no_fetch(_id):
        raise AssertionError("an unsupported version must be refused before any request")

    for version in ("first", "2", "2021-01-01"):
        with pytest.raises(ValueError, match="holds only the current record"):
            ictrp.extract_nested_trial_with_metadata("ACTRN12620000445976", version=version, html_fetcher=no_fetch)
        with pytest.raises(ValueError, match="supply it as a registration file"):
            registries.check_version_supported("chictr", version)
    registries.check_version_supported("anzctr", "latest")


def test_registries_dispatch_to_ictrp(monkeypatch):
    monkeypatch.setattr(ictrp, "fetch_record_html", lambda _id: _page())
    assert registries.detect_registry("see ACTRN12620000445976") == ("anzctr", "ACTRN12620000445976")
    nested, metadata = registries.fetch_registration("anzctr", "ACTRN12620000445976", "latest")
    assert nested["Design"]["Phase"] == "Phase 3"
    disclosure = registries.registration_disclosure(metadata, "ACTRN12620000445976")
    assert disclosure["registry_label"] == "ANZCTR"
    assert disclosure["versioned"] is False
    assert disclosure["mirror_last_refreshed"] == "2026-01-05"
    assert "First enrolment 2020-07-28" in disclosure["version_label"]


# ------------------------------------------------------------------ saved page

SAVED_PAGE = """<html><head><title>ANZCTR</title><script>var x = 'ignore me';</script></head><body>
<nav><a href="/">Home</a><a href="/search">Search trials</a></nav>
<select><option>Choose a language</option></select>
<h1>Trial registered on ANZCTR</h1>
<table>
<tr><th>Registration number</th><td>ACTRN12620000445976</td></tr>
<tr><td>Date registered:</td><td>6/04/2020</td></tr>
<tr><td>Primary outcome</td><td>Death or new requirement for organ support by day 21</td></tr>
</table>
<div class="block"><span>Key inclusion criteria</span><div>Adults admitted to hospital with confirmed infection</div></div>
<p>%s</p>
<footer>Copyright notice and site links</footer>
</body></html>""" % ("Target sample size 2200. " * 40)


def _saved(tmp_path, name="ACTRN12620000445976.html", content=SAVED_PAGE):
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def test_saved_page_text_keeps_the_record_and_drops_site_chrome(tmp_path):
    text, metadata = saved_registration.read_saved_registration(
        str(_saved(tmp_path)), registration_id="actrn12620000445976"
    )
    assert "Registration number: ACTRN12620000445976" in text
    assert "Date registered: 6/04/2020" in text
    assert "Primary outcome: Death or new requirement for organ support by day 21" in text
    assert "Adults admitted to hospital with confirmed infection" in text
    for chrome in ("ignore me", "Search trials", "Choose a language", "Copyright notice"):
        assert chrome not in text
    assert metadata["registry"] == "anzctr" and metadata["anzctr_id"] == "ACTRN12620000445976"
    assert metadata["source"] == "saved_page" and metadata["saved_file"] == "ACTRN12620000445976.html"
    label = registries.version_label(metadata)
    assert label == (
        "ACTRN12620000445976, saved ANZCTR page (ACTRN12620000445976.html); "
        "the version compared is the one shown on that page"
    )


def test_saved_page_rows_survive_line_breaks_in_the_markup():
    # Real pages indent their markup; a cell's label and value must stay on one line.
    markup = "<table><tr>\n  <td>\n    Target sample size:\n  </td>\n  <td>\n    <span>160</span>\n  </td>\n</tr></table>"
    assert saved_registration.extract_page_text(markup) == "Target sample size: 160"


def test_saved_page_identifies_the_registry_from_the_page(tmp_path):
    # The page's own ID comes before a cross-registered one.
    content = SAVED_PAGE.replace("</table>", "<tr><td>Secondary ID</td><td>NCT04483960</td></tr></table>")
    _text, metadata = saved_registration.read_saved_registration(str(_saved(tmp_path, content=content)))
    assert (metadata["registry"], metadata["registration_id"]) == ("anzctr", "ACTRN12620000445976")

    plain = tmp_path / "record.txt"
    plain.write_text("A registry record with no recognisable identifier. " * 20)
    _text, metadata = saved_registration.read_saved_registration(str(plain))
    assert metadata["registry"] is None
    assert registries.version_label(metadata).startswith("Saved registry page (record.txt)")
    assert registries.registration_disclosure(metadata)["registry_label"] == "Trial registry"


def test_saved_page_refusals(tmp_path):
    path = str(_saved(tmp_path))
    with pytest.raises(ValueError, match="doesn't mention ChiCTR2000029308"):
        saved_registration.read_saved_registration(path, registration_id="ChiCTR2000029308")
    with pytest.raises(ValueError, match="supported trial registration identifier"):
        saved_registration.read_saved_registration(path, registration_id="not an id")
    with pytest.raises(ValueError, match="can't be combined with a saved registration file"):
        saved_registration.read_saved_registration(path, version="first")
    blocked = _saved(tmp_path, "blocked.html", "<html><body><p>Checking your browser</p></body></html>")
    with pytest.raises(ValueError, match="almost no text"):
        saved_registration.read_saved_registration(str(blocked))
    with pytest.raises(ValueError, match="Unsupported registration file type"):
        saved_registration.read_saved_registration(str(_saved(tmp_path, "page.mhtml")))
    with pytest.raises(ValueError, match="not found"):
        saved_registration.read_saved_registration(str(tmp_path / "missing.html"))


# ------------------------------------------------------------------ comparison


@pytest.mark.asyncio
async def test_clinical_comparison_uses_a_saved_page_without_fetching(tmp_path, monkeypatch):
    from backend.services import comparisons
    from backend.services.comparisons import ComparisonResult

    def no_fetch(*_args, **_kwargs):
        raise AssertionError("a saved page must not trigger a registry fetch")

    monkeypatch.setattr(comparisons.registries, "fetch_registration", no_fetch)
    seen = {}

    def fake_run(prereg, paper, client, dimension, **kwargs):
        seen["prereg"] = prereg
        return ComparisonResult(items=[])

    paper = tmp_path / "paper.txt"
    paper.write_text("Paper text.")
    saved = _saved(tmp_path)
    result = await comparisons.clinical_trial_comparison(
        "", str(paper), ".txt", "openai", parser_choice="pymupdf",
        selected_dimensions=[{"dimension": "Primary outcome", "definition": "d"}], comparison_runner=fake_run,
        registration_file_path=str(saved), registration_file_ext=".html",
    )
    assert "Death or new requirement for organ support by day 21" in seen["prereg"]
    assert result.registration["registry"] == "anzctr"
    assert result.registration["source"] == "saved_page"
    assert saved.exists()  # the user's file is never removed by the comparison

    with pytest.raises(ValueError, match="can't be combined"):
        await comparisons.clinical_trial_comparison(
            "ACTRN12620000445976", str(paper), ".txt", "openai", comparison_runner=fake_run,
            registration_file_path=str(saved), registration_version="2020-05-01",
        )


@pytest.mark.asyncio
async def test_clinical_comparison_reads_anzctr_from_the_mirror(tmp_path, monkeypatch):
    from backend.services import comparisons
    from backend.services.comparisons import ComparisonResult

    monkeypatch.setattr(ictrp, "fetch_record_html", lambda _id: _page())
    seen = {}

    def fake_run(prereg, paper, client, dimension, **kwargs):
        seen["prereg"] = prereg
        return ComparisonResult(items=[])

    paper = tmp_path / "paper.txt"
    paper.write_text("Paper text.")
    result = await comparisons.clinical_trial_comparison(
        "ACTRN12620000445976", str(paper), ".txt", "openai", parser_choice="pymupdf",
        selected_dimensions=[{"dimension": "Primary outcome", "definition": "d"}], comparison_runner=fake_run,
    )
    assert "Death or organ support" in seen["prereg"]
    assert result.registration["registry_label"] == "ANZCTR"
    assert result.registration["versioned"] is False


# ------------------------------------------------------------- cli, api, worker


def test_cli_registration_file_flag_and_batch_column():
    parser = cli.build_parser()
    args = parser.parse_args(["clinical", "--registration-file", "page.html", "--paper", "p.pdf"])
    assert args.registration_file == "page.html" and args.registration_id is None
    batch = parser.parse_args(["batch", "--manifest", "m.csv", "--output-dir", "out"])
    row = {"type": "clinical", "registration_file": "page.html", "paper": "p.pdf"}
    assert cli._batch_row_namespace(batch, row).registration_file == "page.html"
    assert cli._batch_row_namespace(batch, {"paper": "p.pdf"}).registration_file is None


@pytest.mark.asyncio
async def test_cli_passes_the_registration_file(monkeypatch):
    from backend.services.comparisons import ComparisonResult

    seen = {}

    async def fake_comparison(registration_id, *args, **kwargs):
        seen.update(kwargs, registration_id=registration_id)
        return ComparisonResult(items=[])

    monkeypatch.setattr(cli, "clinical_trial_comparison", fake_comparison)
    parser = cli.build_parser()
    await cli._run_clinical(parser.parse_args(["clinical", "--registration-file", "Page.HTML", "--paper", "p.pdf"]))
    assert seen["registration_id"] == ""
    assert seen["registration_file_path"] == "Page.HTML" and seen["registration_file_ext"] == ".html"

    with pytest.raises(ValueError, match="--registration-id, --registration-file"):
        await cli._run_clinical(parser.parse_args(["clinical", "--paper", "p.pdf"]))


def test_route_validation_with_a_registration_file():
    from fastapi import HTTPException

    from backend.routes.comparisons import _validate_trial_registration_id as validate

    assert validate(None, None, has_registration_file=True) == "auto"
    assert validate("ACTRN12620000445976", "latest", has_registration_file=True) == "auto"
    assert validate("ChiCTR2000029308") == "auto"
    for registration_id, version, has_file in [
        ("ACTRN12620000445976", "first", True),
        ("not a registry id", None, True),
        ("ACTRN12620000445976", "first", False),
        ("ChiCTR2000029308", "3", False),
        (None, None, False),
    ]:
        with pytest.raises(HTTPException) as exc_info:
            validate(registration_id, version, has_registration_file=has_file)
        assert exc_info.value.status_code == 400


def test_worker_passes_a_stored_registration_file(tmp_path, monkeypatch):
    import backend.worker as worker_mod

    from test_worker import FakeRedis, _make_job

    seen = {}

    async def stub(*args, **kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(worker_mod, "clinical_trial_comparison", stub)
    monkeypatch.setattr(worker_mod, "get_s3_config", lambda: None)

    def dispatch(job):
        loop = asyncio.new_event_loop()  # see test_registry_versions: keep the global loop intact
        try:
            loop.run_until_complete(worker_mod._dispatch_job(job, FakeRedis()))
        finally:
            loop.close()

    stored = tmp_path / "t1_registration_page.html"  # a temp copy the worker owns
    stored.write_text(SAVED_PAGE)
    job, _paper = _make_job(
        tmp_path, comparison_type="clinical_trials", registration_id="ACTRN12620000445976",
        prereg_path=str(stored), prereg_ext=".html",
    )
    dispatch(job)
    assert seen["registration_file_path"] == str(stored) and seen["registration_file_ext"] == ".html"

    seen.clear()
    job, _paper = _make_job(tmp_path, comparison_type="clinical_trials", registration_id="NCT01234567")
    dispatch(job)
    assert seen["registration_file_path"] is None and seen["registration_file_ext"] is None
