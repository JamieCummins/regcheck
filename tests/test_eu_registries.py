"""EudraCT (EU Clinical Trials Register) and CTIS sources, and registry
detection by identifier. No network: fetchers are injected."""

import pytest

from backend.services import ctis, eudract, registries

# ---------------------------------------------------------------------- EudraCT


def _eudract_text(country="Sweden - MPA", code="SE", entered="2004-07-07", planned="8"):
    return f"""Summary
EudraCT Number: 2004-000612-54
Sponsor's Protocol Code Number: 0782-003
National Competent Authority: {country}
Clinical Trial Type: EEA CTA
Trial Status: Completed
Date on which this record was first entered in the EudraCT database: {entered}
Link: https://www.clinicaltrialsregister.eu/ctr-search/trial/2004-000612-54/{code}/

A. Protocol Information
A.1 Member State Concerned: {country}
A.2 EudraCT number: 2004-000612-54
A.3 Full title of the trial: A Multicenter, Randomized Study: Aspirin Alone or With Drug A
A.7 Trial is part of a Paediatric Investigation Plan: Information not present in EudraCT
A.8 EMA Decision number of Paediatric Investigation Plan:

B. Sponsor Information
Sponsor 1
B.1.1 Name of Sponsor: Sponsor One AB
B.3.1 and B.3.2\tStatus of the sponsor: Commercial
Sponsor 2
B.1.1 Name of Sponsor: Sponsor Two GmbH

D. IMP Identification
D.IMP: 1
D.1.2 and D.1.3 IMP Role: Test
D.3.1 Product name: Drug A
D.IMP: 2
D.1.2 and D.1.3 IMP Role: Comparator
D.3.1 Product name: Aspirin
D.8 Information on Placebo
D.8 Placebo: 1
D.8.1 Is a Placebo used in this Trial?: Yes
E. General Information on the Trial
E.1 Medical condition or disease under investigation
E.1.1 Medical condition(s) being investigated: Osteoarthritis (OA)   ICD: M19.9

Rheumatoid Arthritis (RA)      ICD: M06.9
MedDRA Classification
E.1.3 Condition being studied is a rare disease: No
E.3 Principal inclusion criteria: Age 45 or over
- clinical diagnosis of OA or RA
E.5 End points
E.5.1 Primary end point(s): Development of gastric and/or duodenal ulcers
E.5.2 Secondary end point(s):
E.8.1.1 Randomised: Yes
F. Population of Trial Subjects
F.4 Planned number of subjects to be included
F.4.1 In the member state: {planned}
F.4.2.2 In the whole clinical trial: 1360
N. Review by the Competent Authority or Ethics Committee in the country concerned
N. Competent Authority Decision: Authorised
N. Date of Competent Authority Decision: 2004-08-24
N. Ethics Committee Opinion: Reason(s) for unfavourable opinion:
P. End of Trial
P. End of Trial Status: Completed
"""


def test_find_eudract_id_variants():
    assert eudract.find_eudract_id("2004-000612-54") == ("2004-000612-54", None)
    assert eudract.find_eudract_id("EudraCT 2004-000612-54 / se") == ("2004-000612-54", "SE")
    assert eudract.find_eudract_id(
        "https://www.clinicaltrialsregister.eu/ctr-search/trial/2004-000612-54/DE/"
    ) == ("2004-000612-54", "DE")
    assert eudract.find_eudract_id("2004-000612-54/3RD") == ("2004-000612-54", "3rd")
    assert eudract.find_eudract_id("2004-000612-54/results") == ("2004-000612-54", None)
    assert eudract.find_eudract_id("2022-500024-30-00") is None  # a CTIS number
    assert eudract.find_eudract_id("2004-00612-54") is None
    with pytest.raises(ValueError):
        eudract.extract_eudract_id("NCT01234567")


def test_parse_record_text_sections_groups_and_continuations():
    nested = eudract.parse_record_text(_eudract_text())
    assert nested["Summary"]["Trial Status"] == "Completed"
    a = nested["A. Protocol Information"]
    # A colon inside a value stays in the value; absent and empty fields are dropped.
    assert a["A.3 Full title of the trial"] == "A Multicenter, Randomized Study: Aspirin Alone or With Drug A"
    assert not any(key.startswith(("A.7", "A.8")) for key in a)
    b = nested["B. Sponsor Information"]
    assert b["Sponsor 1 → B.1.1 Name of Sponsor"] == "Sponsor One AB"
    assert b["Sponsor 2 → B.1.1 Name of Sponsor"] == "Sponsor Two GmbH"
    assert b["Sponsor 1 → B.3.1 and B.3.2 Status of the sponsor"] == "Commercial"
    d = nested["D. IMP Identification"]
    assert d["IMP 1 → D.3.1 Product name"] == "Drug A" and d["IMP 2 → D.3.1 Product name"] == "Aspirin"
    assert d["Placebo 1 → D.8.1 Is a Placebo used in this Trial?"] == "Yes"
    e = nested["E. General Information on the Trial"]
    # Continuation lines join their field; sub-headings don't leak into values.
    assert e["E.1.1 Medical condition(s) being investigated"] == (
        "Osteoarthritis (OA)   ICD: M19.9\nRheumatoid Arthritis (RA)      ICD: M06.9"
    )
    assert e["E.3 Principal inclusion criteria"] == "Age 45 or over\n- clinical diagnosis of OA or RA"
    assert e["E.5.1 Primary end point(s)"] == "Development of gastric and/or duodenal ulcers"
    assert "E.5.2 Secondary end point(s)" not in e
    n = nested["N. Review by the Competent Authority or Ethics Committee in the country concerned"]
    assert n["N. Date of Competent Authority Decision"] == "2004-08-24"
    assert not any("unfavourable" in value for value in n.values())


def _eudract(identifier, records, **kwargs):
    return eudract.extract_nested_trial_with_metadata(
        identifier,
        country_lister=lambda _n: list(records),
        text_fetcher=lambda _n, code: records.get(code, ""),
        **kwargs,
    )


RECORDS = {
    "DE": _eudract_text("Germany - BfArM", "DE", entered="2004-09-01", planned="40"),
    "SE": _eudract_text(entered="2004-07-07", planned="8"),
    "GB": _eudract_text("UK - MHRA", "GB", entered="2004-08-15", planned="20"),
}


def test_eudract_defaults_to_the_earliest_entered_record():
    nested, meta = _eudract("2004-000612-54", RECORDS)
    assert meta["country"] == "SE" and meta["country_selection"] == "earliest_entered"
    assert meta["available_countries"] == ["DE", "SE", "GB"]
    assert nested["F. Population of Trial Subjects"]["F.4.1 In the member state"] == "8"
    assert meta["first_entered_date"] == "2004-07-07"
    assert meta["competent_authority_decision_date"] == "2004-08-24"
    assert meta["versioned"] is False and meta["source"] == "latest"
    label = registries.version_label(meta)
    assert label.startswith("2004-000612-54, SE record (the earliest-entered member-state record), current version")
    assert label.endswith("Other records: DE, GB")


def test_eudract_country_can_be_requested():
    nested, meta = _eudract("2004-000612-54/DE", RECORDS)
    assert meta["country"] == "DE" and meta["country_selection"] == "requested"
    assert nested["F. Population of Trial Subjects"]["F.4.1 In the member state"] == "40"
    with pytest.raises(ValueError, match="no FR record.*DE, SE, GB"):
        _eudract("2004-000612-54/FR", RECORDS)


def test_eudract_unknown_number_and_single_record():
    with pytest.raises(ValueError, match="No protocol record"):
        _eudract("2004-000612-54", {})
    _nested, meta = _eudract("2004-000612-54", {"SE": RECORDS["SE"]})
    assert meta["country_selection"] == "only_record"


def test_eudract_refuses_earlier_versions_before_fetching():
    def boom(*_a):
        raise AssertionError("must not fetch")

    for version in ("first", "2", "2010-01-01"):
        with pytest.raises(ValueError, match="only the current version"):
            eudract.extract_nested_trial_with_metadata(
                "2004-000612-54", version=version, country_lister=boom, text_fetcher=boom
            )
    _nested, meta = _eudract("2004-000612-54", RECORDS, version="latest")
    assert meta["version_selector"] == "latest"


# ------------------------------------------------------------------------- CTIS


def _ctis_record(*, recruitment_start="2022-08-25", applications=None):
    periods = [{"recruitmentStartDate": recruitment_start, "fromDate": recruitment_start}] if recruitment_start else []
    return {
        "ctNumber": "2022-500024-30-00",
        "ctStatus": "Ended",
        "authorizedApplication": {
            "authorizedPartI": {
                "rowSubjectCount": 0,
                "sponsors": [{"organisation": {"name": "Medical University"}}],
                "products": [{"productDictionaryInfo": {"prodName": "TACROLIMUS", "pharmForm": "CAPSULE, HARD"}}],
                "trialDetails": {
                    "clinicalTrialIdentifiers": {
                        "fullTitle": "A non-inferiority trial",
                        "publicTitle": "A non-inferiority trial",
                        "shortTitle": "TTV",
                    },
                    "trialInformation": {
                        "trialCategory": {"trialPhase": "4", "isLowIntervention": False},
                        "medicalCondition": {"partIMedicalConditions": [{"medicalCondition": "Kidney transplantation"}]},
                        "trialObjective": {
                            "mainObjective": "Show non-inferiority",
                            "secondaryObjectives": [
                                {"number": 2, "secondaryObjective": "Second"},
                                {"number": 1, "secondaryObjective": "First"},
                            ],
                        },
                        "eligibilityCriteria": {
                            "principalInclusionCriteria": [{"number": 1, "principalInclusionCriteria": "Adult"}],
                            "principalExclusionCriteria": [],
                        },
                        "endPoint": {
                            "primaryEndPoints": [{"number": 1, "endPoint": "Composite of infection and rejection"}],
                            "secondaryEndPoints": [
                                {"number": 1, "endPoint": "1. Infection"},
                                {"number": 2, "endPoint": "Rejection"},
                            ],
                        },
                        "trialDuration": {"estimatedRecruitmentStartDate": "2022-08-19", "estimatedEndDate": "2025-05-01"},
                        "populationOfTrialSubjects": {
                            "ageRanges": [{"ageRangeCategoryCode": "3"}, {"ageRangeCategoryCode": "99"}],
                            "isFemaleSubjects": True,
                            "isMaleSubjects": True,
                        },
                    },
                    "protocolInformation": {
                        "studyDesign": {
                            "periodDetails": [
                                {"title": "Intervention", "description": "Dose by TTV load",
                                 "armDetails": [{"title": "TTV-guided", "description": "Adjusted by TTV"}]}
                            ]
                        }
                    },
                },
            },
            "authorizedPartsII": [
                {"mscInfo": {"mscName": "Austria", "trialRecruitmentPeriod": periods}, "recruitmentSubjectCount": 92},
                {"mscInfo": {"mscName": "Germany", "trialRecruitmentPeriod": [
                    {"recruitmentStartDate": "2022-08-29"}]}, "recruitmentSubjectCount": 48},
            ],
            "applicationInfo": applications if applications is not None else [
                {"type": "INITIAL", "businessKey": "IN", "status": "Authorised",
                 "submissionDate": "2022-03-07", "decisionDate": "2022-06-28"},
                {"type": "SUBSTANTIAL MODIFICATION", "businessKey": "SM-1", "status": "Authorised",
                 "submissionDate": "2022-08-18", "decisionDate": "2022-10-12"},
                {"type": "SUBSTANTIAL MODIFICATION", "businessKey": "SM-2", "status": "Authorised",
                 "submissionDate": "2023-03-09", "decisionDate": "2023-05-17T09:00:00.000"},
            ],
            "eudraCt": {"isTransitioned": False},
        },
    }


def _ctis(record, **kwargs):
    return ctis.extract_nested_trial_with_metadata("2022-500024-30-00", json_fetcher=lambda _: record, **kwargs)


def test_find_ctis_id():
    assert ctis.find_ctis_id("EU CT 2022-500024-30-00") == "2022-500024-30-00"
    assert ctis.find_ctis_id("https://euclinicaltrials.eu/search-for-clinical-trials/?lang=en&EUCT=2023-509876-12-01") == (
        "2023-509876-12-01"
    )
    assert ctis.find_ctis_id("2004-000612-54") is None
    assert ctis.find_ctis_id("2004-000612-54-00") is None  # CTIS sequence numbers start at 5
    with pytest.raises(ValueError):
        ctis.extract_ctis_id("ISRCTN17573805")


def test_ctis_builds_the_registration_text():
    nested, meta = _ctis(_ctis_record())
    assert nested["Identification"]["Full title"] == "A non-inferiority trial"
    assert "Public title" not in nested["Identification"]  # same as the full title
    assert nested["Identification"]["Sponsors"] == "Medical University"
    assert nested["Design"]["Trial phase"] == "Therapeutic exploratory (Phase II)"
    assert nested["Design"]["Period 1 arm 1: TTV-guided"] == "Adjusted by TTV"
    assert nested["Objectives"]["Secondary objectives"] == "1. First\n2. Second"
    assert nested["Eligibility"]["Principal inclusion criteria"] == "Adult"
    assert "Principal exclusion criteria" not in nested["Eligibility"]
    # The sponsor's own numbering isn't doubled.
    assert nested["Endpoints"]["Secondary end points"] == "1. Infection\n2. Rejection"
    # An unknown code is left out rather than guessed.
    assert nested["Population"]["Age ranges"] == "18-64 years"
    assert nested["Population"]["Planned number of subjects (Austria)"] == "92"
    assert nested["Population"]["Planned number of subjects (all member states concerned)"] == "140"
    assert nested["Dates"]["Recruitment start date"] == "2022-08-25"


def test_ctis_metadata_counts_modifications_after_recruitment_start():
    _nested, meta = _ctis(_ctis_record())
    assert meta["start_date"] == "2022-08-25"
    assert meta["first_decision_date"] == "2022-06-28" and meta["latest_decision_date"] == "2023-05-17"
    assert meta["modifications_after_start"] == 2
    assert [a["key"] for a in meta["applications"]] == ["IN", "SM-1", "SM-2"]
    assert meta["versioned"] is False
    assert registries.version_label(meta) == (
        "2022-500024-30-00, currently authorised version (last decision 2023-05-17); CTIS publishes no earlier "
        "versions. 2 modifications authorised after recruitment started (2022-08-25)"
    )

    _nested, meta = _ctis(_ctis_record(recruitment_start="2023-06-01"))
    assert meta["start_date"] == "2022-08-29" and meta["modifications_after_start"] == 2

    initial_only = [{"type": "INITIAL", "businessKey": "IN", "decisionDate": "2022-06-28"}]
    _nested, meta = _ctis(_ctis_record(applications=initial_only))
    assert meta["modifications_after_start"] == 0
    assert "No modification authorised after recruitment started" in registries.version_label(meta)


def test_ctis_unknown_number_and_version_refusal():
    with pytest.raises(ValueError, match="No public CTIS record"):
        _ctis({})  # CTIS answers an unknown number with an empty object

    def boom(_ct):
        raise AssertionError("must not fetch")

    with pytest.raises(ValueError, match="only the current version"):
        ctis.extract_nested_trial_with_metadata("2022-500024-30-00", version="first", json_fetcher=boom)
    _nested, meta = _ctis(_ctis_record(), version="latest")
    assert meta["version_selector"] == "latest"


# -------------------------------------------------------------------- detection


@pytest.mark.parametrize(
    "text, expected",
    [
        ("NCT01234567", ("clinicaltrials.gov", "NCT01234567")),
        ("https://clinicaltrials.gov/study/nct01234567?tab=history", ("clinicaltrials.gov", "NCT01234567")),
        ("https://www.isrctn.com/ISRCTN17573805", ("isrctn", "ISRCTN17573805")),
        ("2022-500024-30-00", ("ctis", "2022-500024-30-00")),
        ("2004-000612-54", ("eudract", "2004-000612-54")),
        ("https://www.clinicaltrialsregister.eu/ctr-search/trial/2004-000612-54/SE", ("eudract", "2004-000612-54/SE")),
        ("ACTRN12605000004662", ("anzctr", "ACTRN12605000004662")),
        ("chictr2000029308", ("chictr", "ChiCTR2000029308")),
        ("JPRN-UMIN000012345", None),
        ("", None),
    ],
)
def test_detect_registry(text, expected):
    assert registries.detect_registry(text) == expected


def test_disclosure_carries_label_and_registry():
    _nested, meta = _eudract("2004-000612-54", RECORDS)
    out = registries.registration_disclosure(meta)
    assert out["registry"] == "eudract" and out["registry_label"] == "EudraCT"
    assert out["versioned"] is False and out["fields"] == []
    assert out["country"] == "SE" and "version_label" in out


@pytest.mark.asyncio
async def test_clinical_comparison_reads_a_eudract_record(tmp_path, monkeypatch):
    from backend.services import comparisons
    from backend.services.comparisons import ComparisonResult

    real = eudract.extract_nested_trial_with_metadata
    monkeypatch.setattr(
        comparisons.registries.eudract, "extract_nested_trial_with_metadata",
        lambda i, **kw: real(
            i, country_lister=lambda _n: list(RECORDS), text_fetcher=lambda _n, c: RECORDS[c], **kw
        ),
    )
    seen = {}

    def fake_run(prereg, paper, client, dimension, **kwargs):
        seen["prereg"] = prereg
        return ComparisonResult(items=[])

    paper = tmp_path / "paper.txt"
    paper.write_text("Paper text.")
    result = await comparisons.clinical_trial_comparison(
        "EudraCT 2004-000612-54", str(paper), ".txt", "openai", parser_choice="pymupdf",
        selected_dimensions=[{"dimension": "Primary outcome", "definition": "d"}], comparison_runner=fake_run,
    )
    assert "Development of gastric and/or duodenal ulcers" in seen["prereg"]
    assert result.registration["registry"] == "eudract" and result.registration["country"] == "SE"

    with pytest.raises(ValueError, match="only the current version"):
        await comparisons.clinical_trial_comparison(
            "2004-000612-54", str(paper), ".txt", "openai", comparison_runner=fake_run, registration_version="first",
        )
    with pytest.raises(ValueError, match="supported trial registration identifier"):
        await comparisons.clinical_trial_comparison(
            "JPRN-UMIN000012345", str(paper), ".txt", "openai", comparison_runner=fake_run,
        )
