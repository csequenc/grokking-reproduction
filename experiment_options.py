"""CLI options that can be checked without importing PyTorch."""

import argparse
import math


def parse_options(modulus, steps, fraction, decay, argv=None):
    parser = argparse.ArgumentParser(description="Train on modular addition")
    parser.add_argument("--steps", type=int, default=steps)
    parser.add_argument("--fraction", type=float, default=fraction)
    parser.add_argument("--decay", type=float, default=decay)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="grokking_curve.png")
    parser.add_argument("--no-show", action="store_false", dest="show")
    args = parser.parse_args(argv)
    if args.steps < 1:
        parser.error("steps must be positive")
    if not 1 / (modulus ** 2) <= args.fraction < 1:
        parser.error("both splits need at least one example")
    if not math.isfinite(args.decay) or args.decay < 0:
        parser.error("weight decay must be finite and nonnegative")
    return args
