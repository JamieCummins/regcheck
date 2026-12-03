"""OSF registrations whose content sits outside the form, the warning on a
report built from a near-empty registration, and the text-to-PDF overprint."""

import json

import fitz
import pytest

from backend.services import osf
from backend.services.comparisons import ComparisonResult, general_preregistration_comparison
from backend.services.documents import convert_txt_to_pdf, thin_registration_warning

# The registration from the bug report (osf.io/74d32): an Open-Ended
# Registration whose only answer points at content held on its wiki.
STUB = {
    "type": "registrations",
    "attributes": {
        "title": "A Randomized, Controlled Study on the Psychophysiological Effects of Comfort Eating",
        "description": "This experiment will test the effects of comfort eating.",
        "registration_responses": {"summary": "This registration contains a summary of the research design."},
    },
}
PLAN = "150 female participants will be randomly assigned to one of five conditions. " * 30


def _fetch(tmp_path, data=STUB, **kwargs):
    kwargs.setdefault("wiki_fetcher", lambda _d: [])
    kwargs.setdefault("document_lister", lambda _d: [])
    path, ext = osf.fetch_osf_preregistration("https://osf.io/74d32/", dest_dir=tmp_path, resolver=lambda _g: data, **kwargs)
    assert ext == ".txt"
    return open(path, encoding="utf-8").read()


def test_short_form_pulls_in_the_registration_wiki(tmp_path):
    def no_files(_data):
        raise AssertionError("the wiki held the plan, so attached files are not needed")

    text = _fetch(tmp_path, wiki_fetcher=lambda _d: [("home", PLAN)], document_lister=no_files)
    assert "summary: This registration contains a summary" in text
    assert "OSF registration wiki page: home" in text
    assert "150 female participants" in text


def test_short_form_and_no_wiki_pulls_in_attached_documents(tmp_path):
    files = [{"attributes": {"name": "prereg.pdf"}}, {"attributes": {"name": "broken.docx"}}]

    def reader(file_data, _dest, _guid):
        if file_data["attributes"]["name"] == "broken.docx":
            raise ValueError("unreadable")
        return PLAN

    text = _fetch(tmp_path, document_lister=lambda _d: files, document_reader=reader)
    assert "OSF registration attached file: prereg.pdf" in text
    assert "broken.docx" not in text  # one unreadable file doesn't sink the rest
    assert "150 female participants" in text


def test_a_full_form_is_left_alone(tmp_path):
    def unexpected(_data):
        raise AssertionError("a registration with a full form must not fetch anything more")

    data = {"type": "registrations", "attributes": {"registration_responses": {"q1": PLAN}}}
    text = _fetch(tmp_path, data, wiki_fetcher=unexpected, document_lister=unexpected)
    assert text.count("150 female participants") == 30


def test_osf_failures_while_looking_further_are_not_fatal(tmp_path):
    def boom(_data):
        raise RuntimeError("OSF is down")

    text = _fetch(tmp_path, wiki_fetcher=boom, document_lister=boom)
    assert text.startswith("Title: A Randomized, Controlled Study")


def test_registration_documents_walks_folders_and_skips_data_files(monkeypatch):
    listings = {
        "files": [{"attributes": {"provider": "osfstorage"}, "relationships": {"files": {"links": {"related": {"href": "root"}}}}},
                  {"attributes": {"provider": "github"}, "relationships": {"files": {"links": {"related": {"href": "gh"}}}}}],
        "root": [{"attributes": {"kind": "file", "name": "data.csv"}},
                 {"attributes": {"kind": "folder", "name": "docs"}, "relationships": {"files": {"links": {"related": {"href": "docs"}}}}},
                 {"attributes": {"kind": "file", "name": "Plan.PDF"}}],
        "docs": [{"attributes": {"kind": "file", "name": "analysis.docx"}}],
        "gh": [{"attributes": {"kind": "file", "name": "readme.txt"}}],
    }
    monkeypatch.setattr(osf, "_list_api", lambda url: listings[url])
    data = {"relationships": {"files": {"links": {"related": {"href": "files"}}}}}
    names = [d["attributes"]["name"] for d in osf._registration_documents(data)]
    assert names == ["analysis.docx", "Plan.PDF"]
    assert osf._registration_documents({}) == []


def test_thin_registration_warning_threshold(monkeypatch):
    assert thin_registration_warning("x" * 1000) is None
    warning = thin_registration_warning("  Title only  ")
    assert warning["code"] == "thin_registration" and warning["chars"] == 10
    assert "should not be relied on" in warning["message"]
    monkeypatch.setenv("PREFLIGHT_MIN_REGISTRATION_CHARS", "0")
    assert thin_registration_warning("") is None


async def _run(tmp_path, prereg_text, **kwargs):
    prereg = tmp_path / "prereg.txt"
    prereg.write_text(prereg_text)
    paper = tmp_path / "paper.txt"
    paper.write_text("Paper text.")
    return await general_preregistration_comparison(
        str(prereg), ".txt", str(paper), ".txt", "openai", "pymupdf",
        selected_dimensions=[{"dimension": "Hypotheses", "definition": "d"}],
        comparison_runner=lambda *a, **k: ComparisonResult(items=[]), **kwargs,
    )


@pytest.mark.asyncio
async def test_report_from_a_thin_registration_carries_a_warning(tmp_path):
    result = await _run(tmp_path, "Title: A study\n\nsummary: See the attached file.")
    assert [w["code"] for w in result.warnings] == ["thin_registration"]
    assert result.warnings[0]["chars"] < result.warnings[0]["threshold"]
    assert json.loads(result.model_dump_json())["warnings"][0]["title"].startswith("Very little")

    assert (await _run(tmp_path, PLAN)).warnings is None
    # A Stage 1 manuscript is never a stub; the check is for preregistrations.
    assert (await _run(tmp_path, "Short.", comparison_context="registered_report")).warnings is None


def test_txt_to_pdf_prints_each_line_once(tmp_path):
    source = tmp_path / "doc.txt"
    source.write_text("\n".join(f"Line {n}: the primary outcome is mortality." for n in range(120)))
    doc = fitz.open(convert_txt_to_pdf(str(source)))
    try:
        rendered = "".join(page.get_text() for page in doc)
        assert doc.page_count >= 2
    finally:
        doc.close()
    assert rendered.count("the primary outcome is mortality.") == 120
    assert rendered.count("Line 119:") == 1


@pytest.mark.asyncio
async def test_caller_decides_whether_a_thin_registration_runs(tmp_path):
    from backend.services.comparisons import ThinRegistrationError

    asked = []

    def decline(warning):
        asked.append(warning["code"])
        return False

    def no_models(*args, **kwargs):
        raise AssertionError("a declined run must stop before any model is called")

    prereg = tmp_path / "prereg.txt"
    prereg.write_text("Title: A study")
    paper = tmp_path / "paper.txt"
    paper.write_text("Paper text.")
    with pytest.raises(ThinRegistrationError, match="too little to compare"):
        await general_preregistration_comparison(
            str(prereg), ".txt", str(paper), ".txt", "openai", "pymupdf",
            selected_dimensions=[{"dimension": "Hypotheses", "definition": "d"}],
            comparison_runner=no_models, on_thin_registration=decline,
        )
    assert asked == ["thin_registration"]

    result = await _run(tmp_path, "Title: A study", on_thin_registration=lambda _w: True)
    assert result.warnings[0]["code"] == "thin_registration"
    # Nothing is asked about a full registration.
    await _run(tmp_path, PLAN, on_thin_registration=no_models)


def test_cli_thin_registration_modes(monkeypatch, capsys):
    import io
    import sys

    from backend import cli

    warning = thin_registration_warning("stub")
    assert cli._thin_registration_decider("stop")(warning) is False
    assert cli._thin_registration_decider("continue")(warning) is True
    # 'ask' without a terminal continues; the warning is still printed.
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    assert cli._thin_registration_decider(None)(warning) is True
    assert "Very little registration text was found" in capsys.readouterr().err

    class _Tty(io.StringIO):
        def isatty(self):
            return True

    monkeypatch.setattr(sys, "stderr", _Tty())
    for answer, expected in (("y\n", True), ("\n", False), ("no\n", False)):
        monkeypatch.setattr(sys, "stdin", _Tty(answer))
        assert cli._thin_registration_decider("ask")(warning) is expected

    parser = cli.build_parser()
    args = parser.parse_args(["general", "--preregistration", "p.txt", "--paper", "p.pdf", "--dimensions-csv", "d.csv"])
    assert args.thin_registration == "ask"
    batch = parser.parse_args(["batch", "--manifest", "m.csv", "--output-dir", "out", "--thin-registration", "stop"])
    assert cli._batch_row_namespace(batch, {"paper": "p.pdf"}).thin_registration == "stop"
    batch = parser.parse_args(["batch", "--manifest", "m.csv", "--output-dir", "out"])
    assert cli._batch_row_namespace(batch, {"paper": "p.pdf"}).thin_registration == "continue"


def test_worker_stops_a_thin_registration_only_when_asked(tmp_path, monkeypatch):
    import asyncio

    import backend.worker as worker_mod

    from test_worker import FakeRedis, _make_job

    seen = {}

    async def stub(*args, **kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(worker_mod, "general_preregistration_comparison", stub)
    monkeypatch.setattr(worker_mod, "get_s3_config", lambda: None)

    def dispatch(**over):
        prereg = tmp_path / "prereg.txt"
        prereg.write_text("p")
        job, _paper = _make_job(
            tmp_path, comparison_type="general_preregistration", prereg_path=str(prereg), prereg_ext=".txt", **over
        )
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(worker_mod._dispatch_job(job, FakeRedis()))
        finally:
            loop.close()

    dispatch()
    assert seen["on_thin_registration"] is None
    dispatch(thin_registration="stop")
    assert seen["on_thin_registration"]({"code": "thin_registration"}) is False
