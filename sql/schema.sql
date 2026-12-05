-- ============================================================================
--  PathVQA Vector Database + RAG  --  schema
--  CS 594 Vector Databases, Fall 2026
--
--  Postgres 19 + pgvector 0.8.7
--  Apply with:  python scripts/01_init_db.py
--
--  DESIGN NOTES
--  ------------
--  1. Images are the unit of retrieval. PathVQA ships one row per
--     QUESTION, not per image, and provides no image identifier -- so
--     image identity is established by content hash (image_key) and rows
--     are grouped onto it.
--
--  2. The INDEXED vector is always an IMAGE embedding. The QA-derived text
--     is a retrieved PAYLOAD (pseudo_caption), not a search key: at query
--     time the image is undescribed, so only an image vector exists to
--     search with. Query-side fusion of image+question happens in Python
--     (alpha * q_img + (1-alpha) * q_txt), which is valid because PLIP
--     aligns both modalities in one 512-d space. No schema support needed.
--
--  3. Two caption columns, not one, so the caption-construction ablation
--     (declarative rewrite vs verbatim Q/A) is a column swap rather than
--     a full re-ingest.
--
--  4. One table per embedding model, not multiple columns on one table,
--     so each model gets its own clean ANN index and PLIP-vs-CLIP is a
--     table swap.
--
--  5. ANN indexes are deliberately NOT created here. scripts/05_build_indexes.py
--     builds them so build time, index size and parameter sweeps can be
--     measured for the evaluation. Exact search = no index.
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS vector;

DROP TABLE IF EXISTS emb_plip_caption, emb_clip, emb_plip, qa_pairs, images CASCADE;

-- ----------------------------------------------------------------------------
-- images : one row per UNIQUE pathology image
-- ----------------------------------------------------------------------------
CREATE TABLE images (
    id                SERIAL PRIMARY KEY,

    -- identity: sha256 of the source image bytes. Exact-duplicate rows in
    -- PathVQA collapse onto one images row via this key.
    image_key         TEXT        NOT NULL UNIQUE,

    -- perceptual hash: catches NEAR-duplicates (same textbook figure
    -- rescanned/recompressed). Used for train/test leakage analysis.
    phash             TEXT,

    split             TEXT        NOT NULL
                      CHECK (split IN ('train','validation','test')),

    -- TRUE when this image (or a near-duplicate) also occurs in another
    -- split. Such images must be excluded from retrieval evaluation or
    -- every metric is inflated.
    is_cross_split    BOOLEAN     NOT NULL DEFAULT FALSE,

    image_path        TEXT        NOT NULL,
    width             INTEGER,
    height            INTEGER,

    n_qa              INTEGER     NOT NULL DEFAULT 0,

    -- strategy B (primary): QA rewritten into declarative sentences
    pseudo_caption    TEXT,
    -- strategy A (ablation baseline): raw "Q: ... A: ..." concatenation
    caption_verbatim  TEXT,

    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_images_split       ON images (split);
CREATE INDEX idx_images_phash       ON images (phash);
CREATE INDEX idx_images_crosssplit  ON images (is_cross_split);

COMMENT ON COLUMN images.image_key      IS 'sha256 of source image bytes; image identity';
COMMENT ON COLUMN images.phash          IS 'perceptual hash; near-duplicate + leakage detection';
COMMENT ON COLUMN images.is_cross_split IS 'image or near-dup appears in >1 split';
COMMENT ON COLUMN images.pseudo_caption IS 'retrieval payload: declarative rewrite of QA pairs';

-- ----------------------------------------------------------------------------
-- qa_pairs : raw PathVQA supervision. Ground truth for QA evaluation AND
--            the source material for pseudo_caption.
-- ----------------------------------------------------------------------------
CREATE TABLE qa_pairs (
    id         SERIAL  PRIMARY KEY,
    image_id   INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    split      TEXT    NOT NULL
               CHECK (split IN ('train','validation','test')),
    question   TEXT    NOT NULL,
    answer     TEXT    NOT NULL,

    -- ~half of PathVQA answers are yes/no. Open-ended results must be
    -- reported separately or accuracy is misleading.
    is_yesno   BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE INDEX idx_qa_image ON qa_pairs (image_id);
CREATE INDEX idx_qa_split ON qa_pairs (split);
CREATE INDEX idx_qa_yesno ON qa_pairs (is_yesno);

-- ----------------------------------------------------------------------------
-- Embedding tables. Vectors are L2-normalised on insert, so cosine
-- distance (<=>) is the metric throughout.
-- ----------------------------------------------------------------------------

-- PLIP image tower (pathology-domain CLIP) -- PRIMARY retrieval space
CREATE TABLE emb_plip (
    image_id  INTEGER     PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
    embedding vector(512) NOT NULL
);

-- Generic CLIP ViT-B/32 image tower -- BASELINE for the domain-adaptation
-- comparison (does pathology pre-training actually help?)
CREATE TABLE emb_clip (
    image_id  INTEGER     PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
    embedding vector(512) NOT NULL
);

-- OPTIONAL / may remain empty. PLIP text tower applied to pseudo_caption,
-- for the caption-rerank hybrid experiment.
-- CAVEAT: PLIP inherits CLIP's 77-token limit, so long captions are
-- TRUNCATED here. This is a documented limitation of the hybrid approach.
CREATE TABLE emb_plip_caption (
    image_id  INTEGER     PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
    embedding vector(512) NOT NULL
);
