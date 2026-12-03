# RegCheck

AI-assisted comparison tool for preregistrations/clinical trial registrations/preclinical (animals) registrations and published papers. FastAPI serves the web UI and HTTP API; a CLI entrypoint enables backend-only runs with CSV-defined dimensions. Redis is used for task state when running via the web app.

Status: v1.0.0 (see [CHANGELOG.md](CHANGELOG.md)). AI judgements should be verified against the quoted sources in the report; accuracy notes live in the FAQ.

## Contents
- `app.py` / `backend/`: FastAPI app, routes, services (comparisons, embeddings, parsing).
- `templates/` + `static/`: Frontend pages and assets.
- `uploads/`: Runtime uploads directory (created at runtime; ignored by git).
- `backend/worker.py`: Background worker that pulls comparison jobs from Redis.
- `nltk_data/`: Not committed; downloaded locally via NLTK.
- `test_materials/`: CSV example inputs (PDF/DOCX samples intentionally excluded).
- `backend/cli.py`: Headless CLI for running comparisons without the UI.

## Prerequisites
- Python 3.12+ (virtualenv recommended)
- Redis (local or remote) for the web flow; CLI can run without Redis.
- API keys as needed: `OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, `CLAUDE_API_KEY` (set whichever provider you use).
- Optional: GROBID/DPT2 settings if using those parsers.

## Setup
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
Download required NLTK data (sentence tokenizer):
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```
Copy `.env.example` to `.env` (optional), then set environment variables:
```bash
cp .env.example .env
```
Environment variables:
```
REDIS_URL=redis://localhost:6379/0               # preferred (HEROKU_REDIS_OLIVE_URL also supported)
SESSION_SECRET=your-session-secret
LOG_LEVEL=INFO                                   # optional
OPENAI_API_KEY=...
DEEPSEEK_API_KEY=...
CLAUDE_API_KEY=...

# Optional model overrides
OPENAI_MODEL=gpt-6.1-terra
OPENAI_COMPARISON_MODEL=gpt-6.1-terra
OPENAI_EXPERIMENT_MODEL=gpt-6.1-terra
OPENAI_EXPERIMENT_REASONING_EFFORT=medium        # low | medium | high
DEEPSEEK_MODEL=deepseek-reasoner
CLAUDE_MODEL=claude-opus-4-8

# Optional parser overrides
GROBID_URL=https://lfoppiano-grobid.hf.space/api/processFulltextDocument
DPT_API_KEY=...
DPT_URL=https://api.va.eu-west-1.landing.ai/v1/ade/parse
PDF_PARSER_FALLBACKS=dpt2,pymupdf   # ordered fallbacks when the primary parser fails (set blank to disable)

STATIC_DIR=static            # optional override
TEMPLATES_DIR=templates      # optional override
UPLOAD_DIR=uploads           # optional override

# Optional: S3-backed upload handoff (recommended for multi-dyno deployments)
S3_BUCKET=your-bucket-name
AWS_REGION=us-east-1
# AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY (or other AWS auth) must be set for the runtime.
# S3 is used only for web-to-worker upload handoff. Completed report evidence artifacts are stored in Redis.

# Optional: resource caps for scaling
MAX_CONCURRENT_COMPARISON_TASKS=6                # per worker process
MAX_EMBEDDING_SEGMENTS=1200                      # cap segments per document
MAX_UPLOAD_BYTES=20971520                        # max upload size (bytes)
WEB_CONCURRENCY=2                                # gunicorn workers (web dyno)
WEB_TIMEOUT=120                                  # gunicorn timeout (seconds)
TASK_TTL_SECONDS=259200                          # expire task metadata after 3 days
MAX_QUEUE_LENGTH=200                             # max queued+in-flight jobs before returning 503
```
Heroku deployments must set `SESSION_SECRET` (the app will refuse to boot on dynos without it to avoid session resets).

## Running the web app
```bash
uvicorn backend.main:create_app --factory --reload
# or: uvicorn app:app --reload
```
Then open http://localhost:8000 for the UI. FastAPI routes:
- `GET /compare` (unified registration-to-paper flow)
- `POST /compare`
- `POST /general_preregistration`
- `POST /clinical_trials`
- `POST /animals_trials` (requires a `pct_id` and CSV upload until API integration is available)
- `GET /task_status/{task_id}`
- `GET /result/{task_id}`
- `GET /report/{task_id}/manifest`
- `GET /report/{task_id}/sources/{source_id}/render-data`
- `GET /report/{task_id}/sources/{source_id}/raw`
- `GET /report/{task_id}/sources/{source_id}/pages/{page_number}.png`

## Server-to-server API
Set `REGCHECK_API_TOKEN` and pass it as a bearer token or `X-API-Key`.
The multipart endpoint accepts `.txt`, `.docx`, and `.pdf` paper uploads.
For PDF uploads, `parser_choice` can be `grobid`, `dpt2`, or `pymupdf`.

Multipart upload:
```bash
curl -X POST "$REGCHECK_URL/api/v1/comparisons" \
  -H "Authorization: Bearer $REGCHECK_API_TOKEN" \
  -F "registration_file=@/path/to/preregistration.txt" \
  -F "paper=@/path/to/paper.txt" \
  -F "parser_choice=pymupdf"
```

Direct text submission:
```bash
curl -X POST "$REGCHECK_URL/api/v1/comparisons/text" \
  -H "Authorization: Bearer $REGCHECK_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "registration_text": "Full preregistration text...",
    "paper_text": "Full paper text..."
  }'
```

`POST /api/v1/comparisons` also accepts the same JSON body. For clinical trial
comparisons, use `registration_id` instead of `registration_text`. Both creation
endpoints return `202` with a `task_id` and `status_url`; poll
`GET /api/v1/comparisons/{task_id}` until `state` is `success` or `failure`.

## CLI: backend-only comparisons
The CLI reads dimensions from a CSV (`dimension,definition` columns). Example file: `test_materials/dimensions_example.csv`.

General preregistration vs paper:
```bash
python -m backend.cli general \
  --preregistration /path/prereg.pdf \
  --paper /path/paper.pdf \
  --dimensions-csv test_materials/dimensions_example.csv \
  --client openai \
  --parser-choice grobid \
  --append-previous-output \
  --reasoning-effort medium \
  --output-format csv \
  --output result.csv
```

Clinical trial (by registration ID) vs paper:
```bash
python -m backend.cli clinical \
  --registration-id NCT0000 \
  --paper /path/paper.pdf \
  --client openai \
  --parser-choice grobid \
  --output-format csv \
  --output result.csv
```
`--registration-id` takes a ClinicalTrials.gov (`NCT01234567`), ISRCTN (`ISRCTN17573805`), EudraCT (`2004-000612-54`, or `2004-000612-54/SE` for one member state's record), CTIS (`2022-500024-30-00`), ANZCTR (`ACTRN12620000445976`) or ChiCTR (`ChiCTR2000029308`) identifier or link. `--registration-version` picks the registration version: `auto` (default, the version in force when the study started), `latest`, `first`, a date `YYYY-MM-DD`, or a version number counted from 1 as on the registry website. ClinicalTrials.gov supports all of these; ISRCTN supports `auto`, `latest`, `first` and a date; EudraCT and CTIS publish only the current record. ANZCTR and ChiCTR are read from the WHO ICTRP mirror (the WHO data set only, as last refreshed there, current record only), because neither registry can be read by a program.

`--registration-file` supplies the registration as a registry page you saved from a browser (HTML, or printed to PDF) instead of fetching one. Use it for the full ANZCTR or ChiCTR record, or for a historical version page from any registry. The version compared is the one shown on the page, so it can't be combined with `--registration-version`; `--registration-id` is then optional, and if given must appear on the page.

To override default dimensions, add `--dimensions-csv custom_dimensions.csv`.

Animals (PCT) trial vs paper (CSV required until API is available):
```bash
python -m backend.cli animals \
  --registration-id PCTE0000405 \
  --registration-csv /path/preclinical_export.csv \
  --paper /path/paper.pdf \
  --client openai \
  --parser-choice grobid \
  --append-previous-output \
  --reasoning-effort medium \
  --dimensions-csv custom_dimensions.csv \
  --output-format csv \
  --output result.csv
```
If `--output` is omitted, results print to stdout. `--output-format` accepts `csv` (default) or `json`. `--append-previous-output` passes prior dimension responses into later prompts.

## Dimensions CSV format
CSV headers: `dimension,definition`. Additional columns are ignored. Blank dimension names are skipped. Definitions are optional but recommended to tighten prompts.

## Testing
```bash
pytest
```

## Notes
- Default comparison concurrency is now 6 per worker process; tune `MAX_CONCURRENT_COMPARISON_TASKS` and dyno sizing based on memory headroom and provider rate limits.
- Web flow uses Redis for progress tracking; the CLI calls comparison services directly and works without Redis.
- On Heroku, use a separate `worker` dyno to process comparisons from the Redis queue; the web dyno enqueues jobs.
- For multi-dyno deployments (web + worker), configure `S3_BUCKET` so workers can fetch uploaded files reliably. When S3 is configured, uploads are deleted from S3 after each job completes. S3 permissions only need to cover the `regcheck/uploads/...` handoff keys. Completed report evidence artifacts are stored in Redis, share the task TTL (`TASK_TTL_SECONDS`), and are not written to S3.
- Supported LLM providers: `openai`, `claude`, `deepseek` (set corresponding API key). `reasoning_effort` applies only to OpenAI models.
- PDF parser choice: `grobid` or `dpt2`; `.docx` files are supported via `python-docx` reader.

## Citation
If you use RegCheck, please cite the paper (also in [CITATION.cff](CITATION.cff), which GitHub's "Cite this repository" button reads):

> Cummins, J., Clarke, B., Hussey, I., & Elson, M. (2026). *RegCheck: A tool for structured comparisons between study registrations and papers*. arXiv. https://doi.org/10.48550/arXiv.2601.13330

```bibtex
@article{cummins_regcheck_2026,
  title   = {{RegCheck}: A tool for structured comparisons between study registrations and papers},
  author  = {Cummins, Jamie and Clarke, Beth and Hussey, Ian and Elson, Malte},
  journal = {arXiv preprint arXiv:2601.13330},
  year    = {2026},
  doi     = {10.48550/arXiv.2601.13330},
  url     = {https://arxiv.org/abs/2601.13330}
}
```

## License
GNU Affero General Public License v3.0 (see `LICENSE`).
