import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lipread import face
from lipread.adapt import Example, _Upper, adapt, group_words, load_adapter
from lipread.distance import shrink
from lipread.decode import CTCPrefixScorer, beam_search, to_words
from lipread.grid import sentence
from lipread.metrics import edit_distance, wer
from lipread.model import LipReader, RelAttention, VSRConfig, read_safetensors
from lipread.pipeline import Quality, split_run
from lipread.tokenizer import SPACE, Tokenizer
from lipread.topics import TopicModel, stem

TINY = VSRConfig(vocab=5049, dim=32, heads=4, ff=48, enc_layers=3, dec_layers=2, kernel=7, dropout=0.0)


@pytest.fixture(scope="module")
def tok():
    return Tokenizer()


# ------------------------------------------------------------------ text


def test_tokenizer_round_trip(tok):
    assert len(tok) == 5049
    for text in ("HELLO WORLD", "IT'S A TRANSPARENT IDEA", "WE HAVE THREE DOGS"):
        assert tok.decode(tok.encode(text)) == text
    assert tok.encode("Hello,   world!") == tok.encode("HELLO WORLD")
    assert tok.encode(" .. ") == []


def test_numbers_are_spelled():
    assert Tokenizer.normalise("Bin blue at e9 now") == "BIN BLUE AT E NINE NOW"
    assert Tokenizer.normalise("21 dogs, 40 cats") == "TWENTY ONE DOGS FORTY CATS"
    assert Tokenizer.normalise("in 1984, 7th") == "IN 1984 7TH"


def test_word_error_rate():
    assert edit_distance(list("kitten"), list("sitting")) == 3
    assert wer(["a b c d"], ["A x c"]) == pytest.approx(0.5)
    assert wer(["a", "b c"], ["a", ""]) == pytest.approx(2 / 3)


def test_grid_sentence():
    assert sentence("x/bbaf1n.mpg") == "bin blue at f one now"
    assert sentence("swwzzp") == "set white with z zero please"


def test_words_keep_weakest_piece(tok):
    ids = tok.encode("IT'S HERE")
    words = to_words(tok, ids, [0.9, 0.5, 0.8, 0.7][: len(ids)])
    assert [w for w, _ in words] == ["IT'S", "HERE"]
    assert words[0][1] == min([0.9, 0.5, 0.8, 0.7][: len(ids) - 1])
    assert all(SPACE not in w for w, _ in words)


# ------------------------------------------------------------------ topics


def test_topic_from_seed_words():
    m = TopicModel()
    assert m.predict("the doctor said the patient needs medicine in hospital").label() == "Health"
    assert m.predict("the team won the football match and the coach was happy").label() == "Sports"


def test_topic_unclear_without_evidence():
    m = TopicModel()
    assert m.predict("").label() is None
    assert m.predict("well you know what I mean").label() is None
    assert m.predict([("DOCTOR", 0.2), ("PATIENT", 0.2)]).label() is None  # read, but not trusted


def test_topic_learns_new_topic(tmp_path):
    m = TopicModel()
    m.learn("Astronomy", "telescope galaxy orbit comet telescope nebula galaxy")
    assert m.predict("a galaxy seen through my telescope").label() == "Astronomy"
    m.save(tmp_path / "t.json")
    again = TopicModel.load(tmp_path / "t.json")
    assert again.predict("a galaxy seen through my telescope").label() == "Astronomy"


def test_stem_joins_forms():
    assert stem("teaching") == stem("teaches") == stem("teach")
    assert stem("companies") == stem("company")
    assert stem("running") == stem("runs") == "run"
    assert stem("business") == "business"


# ------------------------------------------------------------------ network


def test_ctc_prefix_scores_match_enumeration():
    torch.manual_seed(0)
    logp = torch.randn(5, 4).log_softmax(-1)
    exact: dict = {}
    for path in itertools.product(range(4), repeat=5):
        text = tuple(k for k, _ in itertools.groupby(path) if k)
        exact[text] = exact.get(text, 0) + math.exp(sum(logp[i, k] for i, k in enumerate(path)))
    scorer = CTCPrefixScorer(logp, 0)
    state, last, prefix = scorer.initial(), torch.tensor([99]), ()
    for token in (1, 1, 2):  # includes a repeated token
        scores, new = scorer.extend(state, last, torch.tensor([[1, 2, 3]]), empty=not prefix)
        for j, k in enumerate((1, 2, 3)):
            want = sum(p for t, p in exact.items() if t[: len(prefix) + 1] == (*prefix, k))
            assert math.exp(scores[0, j]) == pytest.approx(want, abs=1e-6)
        state, prefix, last = tuple(s[:, token - 1] for s in new), (*prefix, token), torch.tensor([token])
        assert math.exp(scorer.finish(state)) == pytest.approx(exact[prefix], abs=1e-6)


def test_relative_shift_aligns_offsets():
    t = 5
    offsets = torch.arange(t - 1, -t, -1).float().expand(1, 1, t, -1)
    shifted = RelAttention.rel_shift(offsets)[0, 0]
    want = torch.arange(t)[:, None] - torch.arange(t)[None]
    assert torch.equal(shifted, want.float())


def test_decoder_cache_equals_full_pass():
    torch.manual_seed(0)
    m = LipReader(TINY).eval()
    memory, ids, caches = torch.randn(2, 9, 32), torch.randint(1, 99, (2, 6)), None
    full = m.decoder(ids, memory)
    for i in range(6):
        out, caches = m.decoder.step(ids[:, i], i, memory, caches)
        assert torch.allclose(out, full[:, i], atol=1e-5)


def test_padding_does_not_change_attention_encoding():
    torch.manual_seed(0)
    m = LipReader(TINY).eval()
    layer = m.encoder.encoders[0].self_attn
    from lipread.model import sinusoid

    def run(x, mask=None):
        t = x.shape[1]
        return layer(x, sinusoid(torch.arange(t - 1, -t, -1), 32)[None], mask)

    x = torch.randn(1, 6, 32)
    padded = torch.cat((x, torch.randn(1, 3, 32)), 1)
    mask = (torch.arange(9) < 6)[None, None, None]
    assert torch.allclose(run(padded, mask)[:, :6], run(x), atol=1e-5)


def test_cached_features_reproduce_encoder():
    torch.manual_seed(0)
    m = LipReader(TINY).eval()
    clip = torch.randn(12, 1, 88, 88)
    with torch.no_grad():
        upper = _Upper(m, 1)
        got, _ = upper.encode(upper.features(clip)[None], torch.tensor([12]))
        want, _ = m.encoder(clip[None])
    assert torch.allclose(got, want, atol=1e-5)


def test_beam_search_returns_probabilities():
    torch.manual_seed(0)
    m = LipReader(TINY).eval()
    ids, probs = beam_search(m, torch.randn(20, 32), beam=4)
    assert ids and len(probs) == len(ids) + 1 and all(0 <= p <= 1 for p in probs)
    assert m.eos not in ids and m.BLANK not in ids


def test_adaptation_keeps_best_or_nothing(tok, tmp_path):
    torch.manual_seed(0)
    m = LipReader(TINY).eval()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    rng = np.random.default_rng(0)
    clip = lambda src: Example(rng.integers(0, 255, (30, 96, 96), np.uint8), "HELLO WORLD", src)  # noqa: E731
    with pytest.raises(ValueError):
        adapt(m, tok, [clip("a")], [clip("a")], tmp_path / "x.pt", epochs=1)
    report = adapt(m, tok, [clip("a"), clip("b")], [clip("c")], tmp_path / "x.pt", epochs=12, lr=1e-2, top_layers=1)
    assert report.wer_after <= report.wer_before
    after = m.state_dict()
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert not any("frontend" in k or "encoders.0." in k for k in changed)
    if report.kept:
        fresh = LipReader(TINY).eval()
        fresh.load_state_dict(before)
        load_adapter(fresh, tmp_path / "x.pt")
        assert all(torch.allclose(fresh.state_dict()[k], v, atol=2e-3) for k, v in after.items() if v.is_floating_point())
    else:
        assert not changed


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_adaptation_in_half_precision(tok, tmp_path):
    torch.manual_seed(0)
    m = LipReader(TINY).eval().to("cuda", torch.float16)
    clips = [Example(np.full((30, 96, 96), i * 40, np.uint8), "HELLO WORLD", str(i)) for i in range(3)]
    adapt(m, tok, clips[:2], clips[2:], tmp_path / "x.pt", epochs=2, top_layers=1)
    assert {t.dtype for t in m.state_dict().values()} <= {torch.float16, torch.int64}


def test_safetensors_reader(tmp_path):
    import json
    import struct

    data = np.arange(6, dtype=np.float32)
    head = json.dumps({"__metadata__": {}, "w": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]}}).encode()
    (tmp_path / "m.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + data.tobytes())
    ((name, value),) = read_safetensors(tmp_path / "m.safetensors")
    assert name == "w" and value.tolist() == [[0, 1, 2], [3, 4, 5]]


# ------------------------------------------------------------------ face geometry


def synthetic_face(cx=100.0, cy=100.0, eye=40.0, opening=0.0):
    p = np.full((478, 2), (cx, cy), np.float32)
    p[face.RIGHT_EYE] = (cx - eye / 2, cy)
    p[face.LEFT_EYE] = (cx + eye / 2, cy)
    p[face.NOSE] = (cx, cy + 0.75 * eye)
    p[face.LIP_RIGHT], p[face.LIP_LEFT] = (cx - eye * 0.4, cy + 1.2 * eye), (cx + eye * 0.4, cy + 1.2 * eye)
    p[face.LIP_TOP] = (cx, cy + (1.2 - opening / 2) * eye)
    p[face.LIP_BOTTOM] = (cx, cy + (1.2 + opening / 2) * eye)
    p[face.CHIN] = (cx, cy + (1.75 + opening) * eye)
    return p


def test_signals_do_not_depend_on_distance():
    near = face.mouth_signals(np.stack([synthetic_face(eye=80, opening=o) for o in (0.0, 0.3)]))
    far = face.mouth_signals(np.stack([synthetic_face(eye=16, opening=o) for o in (0.0, 0.3)]))
    assert np.allclose(near.opening, far.opening, atol=1e-4) and np.allclose(near.jaw, far.jaw, atol=1e-4)
    assert near.opening[1] > near.opening[0] and near.jaw[1] > near.jaw[0]
    assert near.mouth_px[0] == pytest.approx(64) and near.turn[0] == pytest.approx(0, abs=1e-5)


def test_crop_centres_the_mouth():
    frame = np.zeros((300, 400, 3), np.uint8)
    points = np.stack([synthetic_face(200, 120, 30)] * 3)
    mouth = face.anchors(points)[0, 3]
    frame[int(mouth[1]) - 2 : int(mouth[1]) + 3, int(mouth[0]) - 2 : int(mouth[0]) + 3] = 255
    crops = face.crop_mouths([frame] * 3, face.crop_transforms(points))
    assert crops.shape == (3, 96, 96)
    ys, xs = np.nonzero(crops[1] > 128)
    assert abs(ys.mean() - 48) < 2 and abs(xs.mean() - 48) < 2
    assert face.to_input(crops).shape == (3, 1, 88, 88)


def test_shrink_blurs_without_moving():
    y, x = np.mgrid[:96, :96]
    clip = np.stack([(120 + 60 * np.sin((x + 2 * i) / 6) * np.cos(y / 7)).astype(np.uint8) for i in range(8)])
    errors = [np.mean((shrink(clip, px, np.random.default_rng(0)).astype(float) - clip) ** 2) for px in (24, 14, 7)]
    assert errors[0] < errors[1] < errors[2]
    low = shrink(clip, 20, np.random.default_rng(1), noise=0, quality=(94, 95)).astype(float)
    moved = {d: np.mean((np.roll(low[4], d, 1) - clip[4])[8:-8, 8:-8] ** 2) for d in (-1, 0, 1)}
    assert min(moved, key=moved.get) == 0
    assert np.array_equal(shrink(clip, 40, np.random.default_rng(0)), clip)


def test_track_gaps():
    p = np.stack([synthetic_face(100 + i) for i in range(60)])
    p[10:14] = np.nan  # blink of the detector
    p[30:50] = np.nan  # really gone
    track = face.Track(p, (400, 300))
    assert track.runs(max_gap=8, min_len=5) == [(0, 30), (50, 60)]
    assert track.filled()[12, face.NOSE, 0] == pytest.approx(112)
    assert not np.isnan(track.filled()).any()


def test_tracker_recovers_and_rejects_strangers():
    def detect_factory(positions):
        """A detector that 'sees' faces painted as bright squares would be slow; use geometry instead."""
        calls = iter(positions)
        return lambda *_: next(calls)

    box = face.box_of(synthetic_face(100, 100))
    frame = np.zeros((300, 400, 3), np.uint8)
    side = box[2] * 2
    scale, shift = face.WINDOW / side, face.WINDOW / 2 - face.WINDOW / side * box[:2]
    same = (synthetic_face(102, 100) * scale + shift)[None]
    other = (synthetic_face(100 + 1.5 * box[2], 100) * scale + shift)[None]
    assert np.allclose(face.refine(detect_factory([same]), frame, box), synthetic_face(102, 100), atol=1e-2)
    assert face.refine(detect_factory([other]), frame, box) is None
    assert face.refine(detect_factory([np.zeros((0, 478, 2))]), frame, box) is None


# ------------------------------------------------------------------ pipeline pieces


def test_split_run_cuts_at_still_moments():
    motion = np.ones(1000)
    motion[[260, 520, 790]] = 0
    pieces = split_run(0, 1000, motion)
    assert pieces == [(0, 260), (260, 520), (520, 790), (790, 1000)]


def test_quality_levels():
    assert Quality(40, 0.1, 1.0).level == "good"
    assert Quality(40, 0.9, 1.0).level == "weak"
    assert Quality(Quality.LOW_PX - 1, 0.1, 1.0).level == "unreadable"
    assert Quality(40, 0.1, 0.1).level == "unreadable"


def test_group_words_respects_pause_and_length():
    words = [(0.0, 0.4, " a"), (0.5, 0.9, " b"), (2.0, 2.4, " c"), (2.5, 9.0, " d"), (9.1, 11.0, " e")]
    assert group_words(words, 0.5, 8.0) == [(0.0, 0.9, "a b"), (2.0, 9.0, "c d"), (9.1, 11.0, "e")]


def test_frames_are_resampled_to_25_fps(tmp_path):
    av = pytest.importorskip("av")
    path = tmp_path / "v.mp4"
    with av.open(str(path), "w") as out:
        s = out.add_stream("mpeg4", rate=50)
        s.width, s.height, s.pix_fmt = 64, 48, "yuv420p"
        for i in range(100):
            out.mux(s.encode(av.VideoFrame.from_ndarray(np.full((48, 64, 3), i * 2, np.uint8), format="bgr24")))
        out.mux(s.encode())
    frames = list(face.read_frames(path))
    assert 49 <= len(frames) <= 51
    assert abs(float(frames[25].mean()) - 100) < 6
    assert len(list(face.read_frames(path, max_seconds=1))) == 25
