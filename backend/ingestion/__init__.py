"""
ingestion/ — the live-ingestion pipeline for user-uploaded FRS documents.

Stage order (see the live-ingestion plan's "Deviations from the finance-LLM
design" §1-3 for why this differs from that project's
render -> precheck -> preprocess -> convert -> number binding -> verify ->
identify -> emit):

    render        PDF -> page images (pypdfium2)
    precheck      measure each page (blur/contrast/skew/DPI/orientation); changes nothing
    preprocess    apply ONLY what precheck flagged, keep a correction ONLY if it measurably helped
    convert       Docling layout + TableFormer + RapidOCR -> structured text/tables
    describe      VLM narration for every graph/diagram/photo crop
    chunker       heading-stack chunking (docling-core base + FRS-specific layer)
    requirements  extract the FR-001-style requirement inventory
    identify      system name/version/modules/requirement-ID scheme/doc type
    embed         batch-embed chunks + narrations
    emit          write everything to live_db + MinIO, flip status to ready

No "number binding" / "verify" (footing) stage — an FRS has no subtotals to
foot and no material figures whose fidelity must be proven; that stage
exists in the finance-LLM design for a reason that doesn't apply here.

Runs in a separate worker process (ingestion/worker.py), never inside the
webapp -- see the plan's "Docling runs in a separate ingestion worker
process" decision. Each stage module is independently runnable/testable on
a local file without touching Postgres/MinIO/the LLM, so the pipeline can be
exercised stage-by-stage before the full worker loop is wired up.
"""
