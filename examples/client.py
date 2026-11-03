"""Submit one request, wait for it, and write the mp4."""

import json
import sys

import jittor_minimax_h3 as h3


def main(argv):
    base = argv[1] if len(argv) > 1 else "http://127.0.0.1:18091"
    model = argv[2] if len(argv) > 2 else "/models/MiniMax-H3"
    form = {
        "model": model,
        "prompt": "a red fox walking through snow at dusk",
        "width": "512",
        "height": "512",
        "fps": "24",
        "seconds": "5",
        "num_inference_steps": "50",
        "seed": "0",
        "extra_params": json.dumps({"task": "t2va", "duration": 5.0,
                                    "aspect_ratio": "1:1", "flow_shift": 12.0,
                                    "audio_flow_shift": 3.0}),
    }
    state, mp4 = h3.client.run(base, form)
    with open("out.mp4", "wb") as stream:
        stream.write(mp4)
    print("status", state.get("status"), "bytes", len(mp4))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
