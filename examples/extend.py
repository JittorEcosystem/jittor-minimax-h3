"""Generate a longer video by chaining segments (for example 5 s -> 10 s).

The first segment is text-conditioned; each later one is conditioned on the last
frame of the segment before it, so the joins follow the action.
"""

import argparse
import sys

import jittor_minimax_h3 as h3
from jittor_minimax_h3 import extend


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--base", default="http://127.0.0.1:18091")
    parser.add_argument("--seconds", type=float, default=10.0, help="total length")
    parser.add_argument("--segment-seconds", type=float, default=5.0)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--fps", type=float, default=24)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", default=None)
    parser.add_argument("--out", default="out.mp4")
    args = parser.parse_args(argv)

    states, mp4 = extend.generate_extended(
        args.base,
        prompt=args.prompt,
        total_seconds=args.seconds,
        segment_seconds=args.segment_seconds,
        width=args.width,
        height=args.height,
        fps=args.fps,
        steps=args.steps,
        seed=args.seed,
        model=args.model,
    )
    with open(args.out, "wb") as stream:
        stream.write(mp4)
    print("segments=%d statuses=%s bytes=%d -> %s"
          % (len(states), [s.get("status") for s in states], len(mp4), args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
