"""The extend helpers: planning, forms and the segment chain, without a GPU."""

import json

import pytest

from jittor_minimax_h3 import extend


def test_plan_segments_whole_segments():
    assert extend.plan_segments(10) == pytest.approx([5.0, 5.0])
    assert extend.plan_segments(5) == [pytest.approx(5.0)]


def test_plan_segments_never_below_the_model_minimum():
    # a 3.2 s tail is not a legal clip, so the two halves are evened out
    assert extend.plan_segments(8.2) == pytest.approx([4.1, 4.1])
    assert extend.plan_segments(10.2) == pytest.approx([5.1, 5.1])
    assert extend.plan_segments(12.2) == pytest.approx([4.0666666, 4.0666666, 4.0666666])


def test_plan_segments_respects_the_maximum():
    for total in (15, 16, 29.9, 60):
        for piece in extend.plan_segments(total, segment_seconds=15):
            assert piece <= extend.MAX_SEGMENT_SECONDS


def test_plan_segments_single_clip():
    assert extend.plan_segments(4) == [pytest.approx(4.0)]


def test_plan_segments_rejects_illegal_totals():
    with pytest.raises(ValueError):
        extend.plan_segments(0)
    with pytest.raises(ValueError):
        extend.plan_segments(5, segment_seconds=0)
    with pytest.raises(ValueError):
        extend.plan_segments(3.5)  # shorter than the model's minimum clip


def test_segment_form():
    form = extend.segment_form(prompt="fox", width=512, height=896, fps="24",
                               seconds=5, steps=2, seed=7, model="/models/h3")
    assert form["prompt"] == "fox"
    assert (form["width"], form["height"], form["seconds"], form["seed"]) == ("512", "896", "5", "7")
    extra = json.loads(form["extra_params"])
    assert extra["task"] == "t2va" and extra["duration"] == 5.0
    assert form["model"] == "/models/h3"


def test_segment_form_fl2va_keeps_flow_shift():
    form = extend.segment_form(prompt="fox", width=512, height=512, fps=24, seconds=5,
                               steps=2, seed=0, task="fl2va", flow_shift=9.0)
    extra = json.loads(form["extra_params"])
    assert extra["task"] == "fl2va" and extra["flow_shift"] == 9.0


class _FakeClient:
    """Records every request and returns a one-byte "mp4" per segment."""

    def __init__(self):
        self.calls = []

    def run(self, base, form, **kwargs):
        self.calls.append((base, form, kwargs))
        return {"status": "completed"}, b"segment-%d" % len(self.calls)


def test_generate_extended_chains_with_the_last_frame(monkeypatch):
    fake = _FakeClient()
    monkeypatch.setattr(extend, "last_frame_png", lambda mp4: b"PNG-" + mp4)
    monkeypatch.setattr(extend, "concat_segments",
                        lambda parts, fps: b"joined:" + b"|".join(parts))
    states, mp4 = extend.generate_extended(
        "http://svc", prompt="fox", total_seconds=10, width=512, height=512,
        fps=24, steps=2, seed=3, client=fake, sleep=lambda _s: None,
    )
    assert mp4 == b"joined:segment-1|segment-2"
    assert len(states) == 2
    first = json.loads(fake.calls[0][1]["extra_params"])
    second = json.loads(fake.calls[1][1]["extra_params"])
    assert first["task"] == "t2va" and second["task"] == "fl2va"
    assert fake.calls[0][2]["files"] is None
    assert fake.calls[1][2]["files"]["input_reference"][1] == b"PNG-segment-1"
    assert fake.calls[0][1]["seed"] == "3" and fake.calls[1][1]["seed"] == "4"


def test_generate_extended_single_segment_skips_the_join(monkeypatch):
    fake = _FakeClient()
    monkeypatch.setattr(extend, "last_frame_png", lambda mp4: b"PNG")
    called = []
    monkeypatch.setattr(extend, "concat_segments", lambda parts, fps: called.append(parts))
    states, mp4 = extend.generate_extended(
        "http://svc", prompt="fox", total_seconds=4, width=512, height=512,
        fps=24, steps=2, seed=0, client=fake, sleep=lambda _s: None,
    )
    assert mp4 == b"segment-1" and called == [] and len(states) == 1


def test_generate_extended_requires_a_usable_keyframe_size(monkeypatch):
    fake = _FakeClient()
    monkeypatch.setattr(extend, "last_frame_png", lambda mp4: b"PNG")
    monkeypatch.setattr(extend, "concat_segments", lambda parts, fps: b"joined")
    with pytest.raises(ValueError):
        # 192 px is below the service's keyframe minimum and the second
        # segment would condition on it
        extend.generate_extended(
            "http://svc", prompt="fox", total_seconds=10, width=192, height=192,
            fps=24, steps=2, seed=0, client=fake, sleep=lambda _s: None,
        )
