import numpy as np

from fake_backend import FakeBackend


def test_deterministic():
    b1, b2 = FakeBackend(), FakeBackend()
    e1 = b1.embed_style("calm, spacious, instrumental")
    e2 = b2.embed_style("calm, spacious, instrumental")
    assert np.array_equal(e1, e2)
    s1, c1 = b1.generate_chunk(None, e1)
    s2, c2 = b2.generate_chunk(None, e2)
    assert np.array_equal(c1, c2)
    assert s1 == s2


def test_embedding_scale_gives_spec_morph_distances():
    b = FakeBackend()
    prompts = ["calm ambient", "rolling thunder", "techno", "felt piano"]
    embs = [b.embed_style(p) for p in prompts]
    dists = [float(np.linalg.norm(a - c)) for i, a in enumerate(embs)
             for c in embs[i + 1 :]]
    # ~0.5 typical distance -> ~5 chunks at delta cap 0.10 ~= 10 s full morph
    assert all(0.25 < d < 0.75 for d in dists)


def test_phase_continuity_across_chunks():
    b = FakeBackend()
    e = b.embed_style("calm")
    st, c1 = b.generate_chunk(None, e)
    _, c2 = b.generate_chunk(st, e)
    # same style -> boundary step no bigger than typical sample-to-sample step
    typical = float(np.abs(np.diff(c1[:, 0])).max())
    boundary = float(abs(c2[0, 0] - c1[-1, 0]))
    assert boundary <= typical * 1.5


def test_resume_from_stored_state_is_reproducible():
    b = FakeBackend()
    e = b.embed_style("calm")
    st, _ = b.generate_chunk(None, e)
    _, ca = b.generate_chunk(st, e)
    _, cb = b.generate_chunk(st, e)  # resume twice from the same snapshot
    assert np.array_equal(ca, cb)


def test_contrasting_styles_sound_different():
    b = FakeBackend()
    ea = b.embed_style("calm, spacious, gentle, meditative, instrumental")
    eb = b.embed_style("rolling thunder, rain textures, electric tension, instrumental")
    fa, _ = b.partials(ea)
    fb, _ = b.partials(eb)
    assert not np.allclose(fa, fb, rtol=0.02)  # audibly different partials


def test_chunk_shape_and_level():
    b = FakeBackend()
    _, c = b.generate_chunk(None, b.embed_style("x"))
    assert c.shape == (96000, 2)
    assert c.dtype == np.float32
    peak = float(np.abs(c).max())
    assert 0.05 < peak < 0.9  # audible, no clipping before master gain
