"""Evaluate the 13-parameter TransformerAdder."""
import argparse
import random
import time

import torch

from model import TransformerAdder, count_params, int_to_digits, digits_to_int


def predict(model: TransformerAdder, a: int, b: int) -> int:
    model.eval()
    with torch.no_grad():
        a_t = torch.tensor([int_to_digits(a)], dtype=torch.float32)
        b_t = torch.tensor([int_to_digits(b)], dtype=torch.float32)
        r = model(a_t, b_t).round().long()
        return digits_to_int(r)[0]


def evaluate(model: TransformerAdder, n: int = 100_000, seed: int = 42) -> tuple[float, float]:
    rng = random.Random(seed)
    model.eval()
    correct, bs = 0, 10_000
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, n, bs):
            size = min(bs, n - start)
            a_vals = [rng.randint(0, 9_999_999_999) for _ in range(size)]
            b_vals = [rng.randint(0, 9_999_999_999) for _ in range(size)]
            a_t = torch.tensor([int_to_digits(a) for a in a_vals], dtype=torch.float32)
            b_t = torch.tensor([int_to_digits(b) for b in b_vals], dtype=torch.float32)
            got = digits_to_int(model(a_t, b_t).round().long())
            correct += sum(g == a + b for g, a, b in zip(got, a_vals, b_vals))
    return correct / n, time.time() - t0


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd")

    t = sub.add_parser("test", help="Evaluate on random samples")
    t.add_argument("-n", type=int, default=100_000)
    t.add_argument("--seed", type=int, default=42)

    pr = sub.add_parser("predict", help="Single prediction")
    pr.add_argument("a", type=int)
    pr.add_argument("b", type=int)

    args = p.parse_args()
    model = TransformerAdder()

    if args.cmd == "predict":
        print(f"{args.a} + {args.b} = {predict(model, args.a, args.b)}")

    elif args.cmd == "test":
        print(f"TransformerAdder — {count_params(model)} parameters\n")
        for name, param in model.named_parameters():
            print(f"  {name}: {param.data.tolist()}")

        # Stress tests
        print("\nStress tests:")
        for a, b, tag in [
            (9999999999, 1, "max carry chain"),
            (9999999999, 9999999999, "max sum"),
            (5000000000, 5000000000, "exact carry"),
            (1111111111, 8888888889, "all carries"),
            (0, 0, "zeros"),
        ]:
            ok = predict(model, a, b) == a + b
            print(f"  [{'OK' if ok else 'FAIL'}] {tag}: {a} + {b}")

        # Random evaluation
        acc, elapsed = evaluate(model, args.n, args.seed)
        print(f"\n{args.n:,} random pairs: {acc*100:.4f}% exact-match accuracy")
        print(f"{elapsed:.2f}s  ({args.n/elapsed:,.0f} additions/sec)")

    else:
        p.print_help()


if __name__ == "__main__":
    main()
