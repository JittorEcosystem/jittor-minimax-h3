# Studio and long videos

The repository ships a small page that turns the `/v1/videos` protocol of `vllm-omni serve`
into "type a prompt, press generate": `examples/studio/`. It adds no dependency (the HTTP side
uses the standard library, the video join uses PyAV) and does not change the service.

## Pieces

- `examples/studio/server.py`: a dependency-free page server and forwarder. The browser talks
  only to it; it builds the video-API form, avoids cross-origin issues, and chains segments when
  a request is longer than one clip.
- `examples/studio/index.html`: the single page (prompt, size, total length, segment length, fps,
  steps, seed).

## Long videos (for example 5 s -> 10 s)

One request is bounded by the model's clip length. `jittor_minimax_h3/extend.py` chains them:

1. the first segment runs `t2va` (text to video plus audio);
2. its last frame becomes the first-frame reference of the next segment (`fl2va`, uploaded as the
   video API's `input_reference`);
3. the segments are re-encoded and joined at the requested fps, audio included.

`plan_segments()` decides the split: whole segments first, and a tail shorter than 0.5 s folds
into the previous segment instead of paying for another generation of two frames.

The model accepts **4 to 15 seconds per clip**; `plan_segments()` plans within that range and spreads a too-short tail back into the other segments instead of producing an illegal clip.


## Usage

Start the service as in `docs/quickstart.md`, then:

```bash
# page (open http://127.0.0.1:8080)
python examples/studio/server.py --base http://127.0.0.1:18091 --port 8080

# ten seconds from the command line
python examples/extend.py "a red fox walking through snow at dusk" \
    --seconds 10 --segment-seconds 5 --width 512 --height 512 --out fox.mp4
```

`examples/extend.py` and the page take the same path; with no service running both report the
server error instead of failing silently.

## Known limits

- The hand-off is "last frame of the previous segment", not a latent-space continuation; a large
  camera move shows a restart at the seam.
- The join re-encodes, so quality is the encoder's; audio follows the first segment's sample rate
  and channel layout.
- The page runs jobs one at a time; submissions queue behind each other.

The keyframe hand-off has a size bound too: the service accepts a reference image only between **256 and 5760 pixels per side**, so a chained request cannot be smaller than that.
