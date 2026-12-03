"""The submit path (`_queue_comparison`): what is validated, what is stored and
what is queued. A rejected submission must leave nothing behind."""

import asyncio
import io
import json
from types import SimpleNamespace

import pytest
from fastapi import HTTPException, UploadFile

from backend.routes import comparisons as routes


class _Redis:
    def __init__(self):
        self.hashes, self.blobs, self.queue = {}, {}, []

    async def llen(self, _key):
        return 0

    async def set(self, key, value, **_kwargs):
        self.blobs[key] = value

    async def hset(self, key, mapping=None, **kwargs):
        self.hashes.setdefault(key, {}).update(mapping or kwargs)

    async def expire(self, *_args):
        return True

    async def persist(self, *_args):
        return True

    async def delete(self, key):
        self.hashes.pop(key, None)

    async def lpush(self, _key, value):
        self.queue.append(json.loads(value))


def _upload(name, content=b"some text"):
    return UploadFile(file=io.BytesIO(content), filename=name)


def _submit(tmp_path, monkeypatch, redis=None, **kwargs):
    monkeypatch.setattr(routes, "get_s3_config", lambda: None)
    redis = redis or _Redis()
    settings = SimpleNamespace(upload_dir=str(tmp_path), anonymous_task_ttl_seconds=3600, max_queue_length=10)
    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(settings=settings, redis=redis, db_sessionmaker=None)),
        state=SimpleNamespace(user=None),
        session={},
    )
    params = dict(
        comparison_type="general_preregistration", parser_choice="pymupdf", client="openai",
        reasoning_effort="medium", append_previous_output="no",
        dimensions_data=json.dumps([{"dimension": "Hypotheses", "definition": "d"}]),
        paper=_upload("paper.txt"),
    )
    params.update(kwargs)
    loop = asyncio.new_event_loop()  # keep the global loop intact (see test_registry_versions)
    try:
        return loop.run_until_complete(routes._queue_comparison(request, **params)), redis
    finally:
        loop.close()


@pytest.mark.parametrize(
    "kwargs, detail",
    [
        (dict(comparison_type="clinical_trials", registration_id="not an id"), "ClinicalTrials.gov ID"),
        (dict(comparison_type="clinical_trials", registration_id="2004-000612-54", registration_version="first"), "only the current version"),
        (dict(comparison_type="clinical_trials", registration_file=_upload("page.mhtml")), "Unsupported registration file type"),
        (dict(osf_url="https://example.org/nothing"), "valid OSF link"),
        (dict(preregistration=_upload("prereg.rtf")), "Unsupported preregistration file type"),
        (dict(), "Provide a preregistration file or an OSF link"),
        (dict(paper=_upload("paper.rtf"), preregistration=_upload("prereg.txt")), "Unsupported paper file type"),
        (dict(comparison_type="animals_trials", registration_id="PCTE0000405"), "CSV required"),
    ],
)
def test_a_rejected_submission_stores_nothing(tmp_path, monkeypatch, kwargs, detail):
    redis = _Redis()
    with pytest.raises(HTTPException) as exc_info:
        _submit(tmp_path, monkeypatch, redis, **kwargs)
    assert exc_info.value.status_code == 400 and detail in exc_info.value.detail
    assert redis.blobs == {} and redis.hashes == {} and redis.queue == []
    assert list(tmp_path.iterdir()) == []


def test_an_oversized_second_file_stores_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(routes, "MAX_UPLOAD_BYTES", 20)
    redis = _Redis()
    with pytest.raises(HTTPException) as exc_info:
        _submit(tmp_path, monkeypatch, redis, preregistration=_upload("prereg.txt", b"x" * 500))
    assert exc_info.value.status_code == 413
    assert redis.blobs == {} and redis.queue == []
    assert list(tmp_path.iterdir()) == []


def test_general_submission_stores_both_files_and_queues_the_job(tmp_path, monkeypatch):
    task_id, redis = _submit(tmp_path, monkeypatch, preregistration=_upload("prereg.txt"))
    assert set(redis.blobs) == {f"upload:{task_id}:paper", f"upload:{task_id}:prereg"}
    (job,) = redis.queue
    assert job["comparison_type"] == "general_preregistration" and job["task_id"] == task_id
    assert job["paper_ext"] == ".txt" and job["prereg_ext"] == ".txt"
    assert job["upload_keys"] == {
        "paper": f"upload:{task_id}:paper", "prereg": f"upload:{task_id}:prereg", "csv": None,
    }
    assert "thin_registration" not in job
    assert list(tmp_path.iterdir()) == []  # the request's temp copies are removed
    assert json.loads(redis.hashes[task_id]["regen_job"]) == job


def test_clinical_submission_with_a_saved_page_uses_the_prereg_slot(tmp_path, monkeypatch):
    task_id, redis = _submit(
        tmp_path, monkeypatch, comparison_type="clinical_trials",
        registration_id="ACTRN12620000445976", registration_file=_upload("anzctr.html"),
    )
    (job,) = redis.queue
    assert job["registration_id"] == "ACTRN12620000445976" and job["registration_version"] == "auto"
    assert job["prereg_ext"] == ".html" and f"{task_id}_registration_anzctr.html" in job["prereg_path"]
    assert f"upload:{task_id}:prereg" in redis.blobs

    _task, redis = _submit(
        tmp_path, monkeypatch, comparison_type="clinical_trials",
        registration_id="NCT01234567", registration_version="v2",
    )
    (job,) = redis.queue
    assert job["registration_version"] == "2" and "prereg_path" not in job


def test_thin_registration_stop_reaches_the_job(tmp_path, monkeypatch):
    _task, redis = _submit(tmp_path, monkeypatch, preregistration=_upload("prereg.txt"), thin_registration="STOP")
    assert redis.queue[0]["thin_registration"] == "stop"
