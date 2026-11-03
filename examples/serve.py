"""Print the `vllm-omni serve` line for one configuration."""

import argparse

import jittor_minimax_h3 as h3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="path to a MiniMax-H3 download")
    parser.add_argument("--task-type", default="fl2va", choices=h3.TASK_TYPES)
    parser.add_argument("--num-gpus", type=int, default=4)
    parser.add_argument("--tensor-parallel-size", type=int, default=None)
    parser.add_argument("--port", type=int, default=18091)
    args = parser.parse_args()
    argv = h3.serve_argv(args.model, port=args.port, task_type=args.task_type,
                         num_gpus=args.num_gpus,
                         tensor_parallel_size=args.tensor_parallel_size)
    print(h3.serve_command(argv))


if __name__ == "__main__":
    main()
