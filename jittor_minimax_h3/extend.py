"""Long videos by chaining segments: text-to-video-audio, then first-frame continuation.

One request is bounded by the model's clip length. A longer video is a first
segment generated from the prompt and each following segment conditioned on the
last frame of the one before it (the FL2VA task, whose keyframe input is the
``input_reference`` upload of the video API). The segments are joined without
re-encoding where the codecs match, and the audio track is carried along.

Nothing here needs a GPU: the module builds forms, extracts a frame and muxes
mp4s. ``av`` is imported lazily so the host contracts can run without it.
"""

from __future__ import annotations

import io
import json

DEFAULT_SEGMENT_SECONDS = 5.0

# The model rejects a clip shorter than four seconds or longer than fifteen
# ("output duration must be in [4, 15] seconds"), so a segment plan has to
# respect both ends.
MIN_SEGMENT_SECONDS = 4.0
MAX_SEGMENT_SECONDS = 15.0

# The service rejects a keyframe reference whose sides fall outside
# [256, 5760] pixels, so a chained generation needs frames at least that big.
MIN_KEYFRAME_PIXELS = 256
MAX_KEYFRAME_PIXELS = 5760
DEFAULT_FLOW_SHIFT = 12.0
DEFAULT_AUDIO_FLOW_SHIFT = 3.0


def plan_segments(total_seconds, segment_seconds=DEFAULT_SEGMENT_SECONDS,
                  minimum=MIN_SEGMENT_SECONDS, maximum=MAX_SEGMENT_SECONDS):
    """Split ``total_seconds`` into segments the model accepts.

    Preference is ``segment_seconds`` per call, but every piece has to land in
    ``[minimum, maximum]``: a tail too short to generate on its own is spread
    back into the other segments instead of becoming an illegal clip.
    """
    total = float(total_seconds)
    segment = float(segment_seconds)
    if total <= 0 or segment <= 0:
        raise ValueError("total_seconds and segment_seconds must be positive")
    if minimum <= 0 or maximum < minimum:
        raise ValueError("minimum must be positive and not above maximum")
    if total < minimum:
        raise ValueError(
            "total_seconds must be at least %.1f s, the model's shortest clip" % minimum)
    count = max(1, int(-(-total // min(segment, maximum))))
    while count > 1 and total / count < minimum:
        count -= 1
    while total / count > maximum:
        count += 1
    return [total / count] * count


def segment_form(*, prompt, width, height, fps, seconds, steps, seed,
                 task="t2va", model=None, aspect_ratio=None,
                 flow_shift=DEFAULT_FLOW_SHIFT,
                 audio_flow_shift=DEFAULT_AUDIO_FLOW_SHIFT):
    """The multipart form for one segment of a chained generation."""
    extra = {
        "task": task,
        "duration": float(seconds),
        "flow_shift": float(flow_shift),
        "audio_flow_shift": float(audio_flow_shift),
    }
    if aspect_ratio is not None:
        extra["aspect_ratio"] = aspect_ratio
    form = {
        "prompt": prompt,
        "width": str(int(width)),
        "height": str(int(height)),
        "fps": str(fps),
        "seconds": str(seconds),
        "num_inference_steps": str(int(steps)),
        "seed": str(int(seed)),
        "extra_params": json.dumps(extra, separators=(",", ":")),
    }
    if model is not None:
        form["model"] = model
    return form


def last_frame_png(mp4_bytes):
    """The final decoded frame of an mp4, as PNG bytes (the FL2VA keyframe)."""
    av = _av()
    container = av.open(io.BytesIO(mp4_bytes), mode="r")
    try:
        last = None
        for last in container.decode(video=0):
            pass
        if last is None:
            raise ValueError("the segment contains no video frames")
        return _png_bytes(last)
    finally:
        container.close()


def _png_bytes(frame):
    image = frame.to_image().convert("RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _av():
    try:
        import av  # noqa: F401
    except ImportError as error:  # pragma: no cover - depends on the host
        raise RuntimeError(
            "the extend helper needs PyAV (`pip install av`) to read frames and mux mp4"
        ) from error
    return av


def _encoder_available(av, codec):
    try:
        return av.codec.Codec(codec, "w") is not None
    except Exception:
        return False


def _pick(av, candidates):
    for name in candidates:
        if _encoder_available(av, name):
            return name
    raise RuntimeError("no usable encoder among %s" % (", ".join(candidates),))


def concat_segments(parts, fps):
    """Join segment mp4s into one mp4; returns the bytes.

    Every segment is decoded fully and both tracks are encoded once into a
    single pass. Interleaving re-timed per-frame packets across files is the
    fragile part of a muxer round trip; concatenating the samples first keeps
    the video frame counter and the audio sample counter monotonic by
    construction.
    """
    av = _av()
    from fractions import Fraction

    import numpy as np

    video_codec = _pick(av, ("libx264", "h264", "mpeg4"))
    audio_codec = _pick(av, ("aac", "mp3"))

    frames = []
    audio_chunks = []
    width = height = None
    sample_rate = None
    layout = None
    for part in parts:
        container = av.open(io.BytesIO(part), mode="r")
        try:
            if not container.streams.video:
                raise ValueError("a segment contains no video stream")
            # Decoding one stream discards the packets of the others, so both
            # are decoded in one pass and dispatched by frame type.
            audio_streams = list(container.streams.audio[:1])
            for frame in container.decode(container.streams.video[0], *audio_streams):
                if isinstance(frame, av.VideoFrame):
                    if width is None:
                        width, height = frame.width, frame.height
                    frames.append(frame.to_ndarray(format="yuv420p"))
                else:
                    if sample_rate is None:
                        sample_rate = frame.sample_rate
                        layout = frame.layout.name or "stereo"
                    audio_chunks.append(frame.to_ndarray())
        finally:
            container.close()
    if not frames:
        raise ValueError("no video frames in the segments")

    buffer = io.BytesIO()
    out = av.open(buffer, mode="w", format="mp4")
    vout = out.add_stream(video_codec, rate=int(fps))
    vout.width = width
    vout.height = height
    vout.pix_fmt = "yuv420p"
    aout = None
    if audio_chunks:
        aout = out.add_stream(audio_codec, rate=sample_rate)
        aout.layout = layout

    frame_time_base = Fraction(1, int(fps))
    for index, data in enumerate(frames):
        frame = av.VideoFrame.from_ndarray(data, format="yuv420p")
        frame.pts = index
        frame.time_base = frame_time_base
        for packet in vout.encode(frame):
            out.mux(packet)
    for packet in vout.encode():
        out.mux(packet)

    if aout is not None:
        merged = np.concatenate(audio_chunks, axis=1)
        audio = av.AudioFrame.from_ndarray(merged, format="fltp", layout=layout)
        audio.sample_rate = sample_rate
        audio.pts = 0
        audio.time_base = Fraction(1, sample_rate)
        for packet in aout.encode(audio):
            out.mux(packet)
        for packet in aout.encode():
            out.mux(packet)

    out.close()
    return buffer.getvalue()


def generate_extended(base, *, prompt, total_seconds, width, height, fps,
                      steps, seed, segment_seconds=DEFAULT_SEGMENT_SECONDS,
                      model=None, aspect_ratio=None, transport=None,
                      interval=15.0, timeout=600, sleep=None, client=None):
    """Generate ``total_seconds`` of video+audio by chaining segments.

    Returns ``(segments, mp4_bytes)`` where ``segments`` is a list of
    ``(state, bytes)`` in order. The first segment is text-conditioned; every
    later one is conditioned on the previous segment's last frame.
    """
    if client is None:
        from . import client as client_module

        client = client_module
    if sleep is None:
        import time as _time

        sleep = _time.sleep
    durations = plan_segments(total_seconds, segment_seconds)
    if len(durations) > 1:
        for side in (int(width), int(height)):
            if not MIN_KEYFRAME_PIXELS <= side <= MAX_KEYFRAME_PIXELS:
                raise ValueError(
                    "chained generation feeds each segment's last frame as the next "
                    "keyframe, and the service accepts keyframes only between %d and %d "
                    "pixels per side; got %dx%d"
                    % (MIN_KEYFRAME_PIXELS, MAX_KEYFRAME_PIXELS, width, height))
    parts = []
    states = []
    keyframe = None
    for index, seconds in enumerate(durations):
        task = "t2va" if index == 0 else "fl2va"
        form = segment_form(
            prompt=prompt, width=width, height=height, fps=fps, seconds=seconds,
            steps=steps, seed=int(seed) + index, task=task, model=model,
            aspect_ratio=aspect_ratio,
        )
        files = None
        if keyframe is not None:
            files = {"input_reference": ("keyframe.png", keyframe, "image/png")}
        state, mp4 = client.run(
            base, form, transport=transport, interval=interval,
            timeout=timeout, sleep=sleep, files=files,
        )
        states.append(state)
        parts.append(mp4)
        keyframe = last_frame_png(mp4)
    if len(parts) == 1:
        return states, parts[0]
    return states, concat_segments(parts, fps)


__all__ = [
    "DEFAULT_SEGMENT_SECONDS",
    "MAX_KEYFRAME_PIXELS",
    "MAX_SEGMENT_SECONDS",
    "MIN_KEYFRAME_PIXELS",
    "MIN_SEGMENT_SECONDS",
    "concat_segments",
    "generate_extended",
    "last_frame_png",
    "plan_segments",
    "segment_form",
]
