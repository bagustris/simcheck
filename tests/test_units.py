"""
Unit tests for simcheck modules. llama_cpp is mocked via conftest.py.
"""
import os
import tempfile
import argparse

import numpy as np
import pytest

import pdf_utils
import embedding
import similarity
import main as main_module

from conftest import DIM

SAMPLE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "sample_pdfs")


# ── pdf_utils.chunk_text ──────────────────────────────────────────────────────

def test_chunk_text_empty():
    assert pdf_utils.chunk_text("") == []

def test_chunk_text_single_word():
    assert pdf_utils.chunk_text("hello") == ["hello"]

def test_chunk_text_exact_boundary():
    words = " ".join(f"w{i}" for i in range(8))
    chunks = pdf_utils.chunk_text(words, chunk_words=4)
    assert len(chunks) == 2
    assert all(len(c.split()) == 4 for c in chunks)

def test_chunk_text_non_exact_boundary():
    words = " ".join(f"w{i}" for i in range(9))
    chunks = pdf_utils.chunk_text(words, chunk_words=4)
    assert len(chunks) == 3
    assert len(chunks[-1].split()) == 1


# ── embedding.embed_chunks ────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def model():
    return embedding.load_model("/tmp/unused.gguf")

def test_embed_chunks_shape(model):
    vecs = embedding.embed_chunks(model, ["hello world", "foo bar baz"])
    assert vecs.shape == (2, DIM)

def test_embed_chunks_dtype(model):
    vecs = embedding.embed_chunks(model, ["hello world", "foo bar baz"])
    assert vecs.dtype == np.float32

def test_embed_chunks_unit_normalised(model):
    vecs = embedding.embed_chunks(model, ["hello world", "foo bar baz"])
    for i in range(2):
        assert abs(float(np.linalg.norm(vecs[i])) - 1.0) < 1e-5


# ── embedding.document_vector ─────────────────────────────────────────────────

def test_document_vector_1d(model):
    v = embedding.document_vector(model, ["chunk one", "chunk two", "chunk three"])
    assert v.ndim == 1

def test_document_vector_shape(model):
    v = embedding.document_vector(model, ["chunk one", "chunk two", "chunk three"])
    assert v.shape == (DIM,)

def test_document_vector_dtype(model):
    v = embedding.document_vector(model, ["chunk one", "chunk two", "chunk three"])
    assert v.dtype == np.float32

def test_document_vector_normalised(model):
    v = embedding.document_vector(model, ["chunk one", "chunk two", "chunk three"])
    assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-5

def test_document_vector_single_chunk(model):
    v = embedding.document_vector(model, ["only chunk"])
    assert v.ndim == 1 and v.shape == (DIM,)


@pytest.mark.parametrize("text", ["word " * 400, "x" * 2000])
def test_split_to_fit_keeps_all_text(model, text):
    parts = embedding.split_to_fit(model, text.strip())
    assert all(len(model.tokenize(p.encode())) <= model.n_batch for p in parts)
    assert "".join("".join(parts).split()) == "".join(text.split())

def test_text_beyond_the_batch_changes_the_vector():
    class Truncating(type(embedding.load_model("unused"))):
        def embed(self, text):  # like Llama.embed()
            return super().embed(text[: self.n_batch])
    m = Truncating()
    same_start = "x" * 1000
    a = embedding.document_vector(m, [same_start + "a" * 1000])
    b = embedding.document_vector(m, [same_start + "b" * 1000])
    assert not np.allclose(a, b)


# ── embedding.load_or_compute with readonly_cache_path ───────────────────────

def test_load_or_compute_readonly_cache(model):
    pdf_paths = sorted([
        os.path.join(SAMPLE_DIR, f)
        for f in os.listdir(SAMPLE_DIR)
        if f.endswith(".pdf")
    ])
    with tempfile.TemporaryDirectory() as tmpdir:
        readonly_dir = os.path.join(tmpdir, "readonly")
        rw_dir = os.path.join(tmpdir, "rw")
        os.makedirs(readonly_dir)
        os.makedirs(rw_dir)

        readonly_cache = os.path.join(readonly_dir, "embeddings_cache.npz")
        rw_cache = os.path.join(rw_dir, "embeddings_cache.npz")

        first_pdf = pdf_paths[0]
        first_fname = os.path.basename(first_pdf)
        text = pdf_utils.extract_text(first_pdf)
        chunks = pdf_utils.chunk_text(text)
        vec = embedding.document_vector(model, chunks or [""])
        marked = -vec  # differs from a computed vector, so using the cache is visible
        np.savez(readonly_cache, **{embedding.cache_key(first_pdf): marked})

        vectors = embedding.load_or_compute(model, pdf_paths, rw_cache, readonly_cache_path=readonly_cache)
        assert len(vectors) == len(pdf_paths)
        assert np.allclose(vectors[first_fname], marked)

def test_readonly_cache_not_written(model):
    pdf_paths = sorted([
        os.path.join(SAMPLE_DIR, f)
        for f in os.listdir(SAMPLE_DIR)
        if f.endswith(".pdf")
    ])
    with tempfile.TemporaryDirectory() as tmpdir:
        readonly_dir = os.path.join(tmpdir, "readonly")
        rw_dir = os.path.join(tmpdir, "rw")
        os.makedirs(readonly_dir)
        os.makedirs(rw_dir)

        readonly_cache = os.path.join(readonly_dir, "embeddings_cache.npz")
        rw_cache = os.path.join(rw_dir, "embeddings_cache.npz")

        text = pdf_utils.extract_text(pdf_paths[0])
        chunks = pdf_utils.chunk_text(text)
        vec = embedding.document_vector(model, chunks or [""])
        np.savez(readonly_cache, **{embedding.cache_key(pdf_paths[0]): vec})

        embedding.load_or_compute(model, pdf_paths, rw_cache, readonly_cache_path=readonly_cache)
        mtime_before = os.path.getmtime(readonly_cache)
        import time; time.sleep(0.05)
        embedding.load_or_compute(model, pdf_paths, rw_cache, readonly_cache_path=readonly_cache)
        assert os.path.getmtime(readonly_cache) == mtime_before


# ── embedding.load_or_compute: same names, changed files, no text ────────────

def _write_pdf(path, text=""):
    path.parent.mkdir(exist_ok=True)
    doc = pdf_utils.fitz.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return str(path)

def test_same_filename_in_two_folders(model, tmp_path):
    this_year = _write_pdf(tmp_path / "2026" / "report.pdf", "a report about birds")
    last_year = _write_pdf(tmp_path / "2025" / "report.pdf", "a report about engines")
    vectors = embedding.load_or_compute(model, [this_year, last_year], str(tmp_path / "c.npz"))
    assert set(vectors) == {"2026/report.pdf", "2025/report.pdf"}
    assert not np.allclose(vectors["2026/report.pdf"], vectors["2025/report.pdf"])

def test_changed_pdf_or_model_is_embedded_again(model, tmp_path):
    cache = str(tmp_path / "c.npz")
    pdf = tmp_path / "in" / "report.pdf"
    _write_pdf(pdf, "first version")
    first = embedding.load_or_compute(model, [str(pdf)], cache, model_name="m1")["report.pdf"]
    _write_pdf(pdf, "a second and very different version")
    second = embedding.load_or_compute(model, [str(pdf)], cache, model_name="m1")["report.pdf"]
    assert not np.allclose(first, second)
    assert embedding.cache_key(str(pdf), "m1") != embedding.cache_key(str(pdf), "m2")

def test_model_id_depends_on_the_content(tmp_path):
    # Same file name and size, one byte of the weights differs
    weights = bytearray(3 * 1024 * 1024)
    paths = []
    for folder, position in [("a", None), ("b", 0), ("c", len(weights) // 2), ("d", -1)]:
        data = bytearray(weights)
        if position is not None:
            data[position] = 1
        path = tmp_path / folder / "model.gguf"
        path.parent.mkdir()
        path.write_bytes(data)
        paths.append(str(path))
    assert len({embedding.model_id(p) for p in paths}) == 4
    assert embedding.model_id(paths[0]) == embedding.model_id(paths[0])

def test_model_id_of_a_small_file(tmp_path):
    path = tmp_path / "model.gguf"
    path.write_bytes(b"")
    assert embedding.model_id(str(path))

def test_pdfs_without_text_are_not_similar(model, tmp_path):
    pdfs = [
        _write_pdf(tmp_path / "in" / "scan1.pdf"),
        _write_pdf(tmp_path / "in" / "scan2.pdf"),
        _write_pdf(tmp_path / "in" / "text.pdf", "some text"),
    ]
    labels, matrix = similarity.cosine_matrix(
        embedding.load_or_compute(model, pdfs, str(tmp_path / "c.npz"))
    )
    assert matrix[labels.index("scan1.pdf"), labels.index("scan2.pdf")] == 0.0

def test_all_pdfs_without_text(model, tmp_path):
    pdf = _write_pdf(tmp_path / "in" / "scan.pdf")
    vectors = embedding.load_or_compute(model, [pdf], str(tmp_path / "c.npz"))
    assert not vectors["scan.pdf"].any()

def test_unreadable_pdfs_do_not_stop_the_run(model, tmp_path, capsys):
    good = _write_pdf(tmp_path / "in" / "good.pdf", "some text")
    broken = tmp_path / "in" / "broken.pdf"
    broken.write_bytes(b"not a pdf")
    locked = str(tmp_path / "in" / "locked.pdf")
    doc = pdf_utils.fitz.open(good)
    doc.save(locked, encryption=pdf_utils.fitz.PDF_ENCRYPT_AES_256, user_pw="a", owner_pw="b")
    doc.close()
    vectors = embedding.load_or_compute(model, [good, str(broken), locked], str(tmp_path / "c.npz"))
    assert vectors["good.pdf"].any()
    assert not vectors["broken.pdf"].any() and not vectors["locked.pdf"].any()
    assert "cannot read locked.pdf" in capsys.readouterr().out


# ── similarity.top_k_pairs edge cases ────────────────────────────────────────

@pytest.fixture
def sample_matrix():
    labels = ["a", "b", "c"]
    mat = np.array([
        [1.0, 0.9, 0.5],
        [0.9, 1.0, 0.3],
        [0.5, 0.3, 1.0],
    ], dtype=np.float32)
    return labels, mat

def test_top_k_zero(sample_matrix):
    labels, mat = sample_matrix
    assert similarity.top_k_pairs(labels, mat, k=0) == []

def test_top_k_exceeds_pairs(sample_matrix):
    labels, mat = sample_matrix
    pairs = similarity.top_k_pairs(labels, mat, k=100)
    assert len(pairs) == 3

def test_top_k_no_self_pairs(sample_matrix):
    labels, mat = sample_matrix
    pairs = similarity.top_k_pairs(labels, mat, k=100)
    assert all(a != b for a, b, _ in pairs)

def test_top_k_sorted(sample_matrix):
    labels, mat = sample_matrix
    pairs = similarity.top_k_pairs(labels, mat, k=100)
    assert pairs[0][2] >= pairs[1][2] >= pairs[2][2]

def test_top_k_single_document():
    labels = ["only"]
    mat = np.array([[1.0]], dtype=np.float32)
    assert similarity.top_k_pairs(labels, mat, k=5) == []


# ── main.collect_pdfs ─────────────────────────────────────────────────────────

def test_collect_pdfs_filters_non_pdf():
    with tempfile.TemporaryDirectory() as tmpdir:
        for name in ["b.pdf", "a.pdf", "c.PDF", "readme.txt"]:
            open(os.path.join(tmpdir, name), "w").close()
        collected = main_module.collect_pdfs(tmpdir)
        basenames = [os.path.basename(p) for p in collected]
        assert "readme.txt" not in basenames
        assert basenames == sorted(basenames)
        assert len(basenames) == 3

def test_collect_pdfs_empty_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        assert main_module.collect_pdfs(tmpdir) == []


# ── main.validate_args ────────────────────────────────────────────────────────

def make_args(**kwargs):
    return argparse.Namespace(
        input_dir=kwargs.get("input_dir", "/nonexistent"),
        model_path=kwargs.get("model_path", "/nonexistent.gguf"),
        additional_dir=kwargs.get("additional_dir", None),
    )

def test_validate_args_valid():
    with tempfile.TemporaryDirectory() as tmpdir:
        fake_model = os.path.join(tmpdir, "model.gguf")
        open(fake_model, "w").close()
        main_module.validate_args(make_args(input_dir=tmpdir, model_path=fake_model))

def test_validate_args_missing_input_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        fake_model = os.path.join(tmpdir, "model.gguf")
        open(fake_model, "w").close()
        with pytest.raises(SystemExit):
            main_module.validate_args(make_args(input_dir="/no/such/dir", model_path=fake_model))

def test_validate_args_missing_model():
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(SystemExit):
            main_module.validate_args(make_args(input_dir=tmpdir, model_path="/no/model.gguf"))

def test_validate_args_missing_additional_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        fake_model = os.path.join(tmpdir, "model.gguf")
        open(fake_model, "w").close()
        with pytest.raises(SystemExit):
            main_module.validate_args(make_args(
                input_dir=tmpdir, model_path=fake_model,
                additional_dir="/no/such/additional",
            ))

def test_validate_args_valid_additional_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        fake_model = os.path.join(tmpdir, "model.gguf")
        open(fake_model, "w").close()
        extra_dir = os.path.join(tmpdir, "extra")
        os.makedirs(extra_dir)
        main_module.validate_args(make_args(
            input_dir=tmpdir, model_path=fake_model, additional_dir=extra_dir,
        ))
