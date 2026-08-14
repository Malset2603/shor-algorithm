"""
Shor's Algorithm for Quantum Integer Factorization
Using Cirq for quantum circuit implementation

Course: Quantum Computing 2026

This program implements Shor's algorithm in three phases:
    Phase 1: Classical setup (input validation, random a, GCD check)
    Phase 2: Quantum period finding (Cirq circuit with QPE)
    Phase 3: Classical post-processing (continued fractions, factor extraction)

MODULAR STRUCTURE:
    - classical_math.py:   Mathematical utilities (GCD, primality, modular exp,
                           continued-fraction convergents)
    - quantum_circuit.py:  Quantum circuit construction and simulation
    - post_processing.py:  Classical post-processing of quantum measurements
    - shor_algorithm.py:   Main Shor's algorithm and recursive factorisation
    - gui.py:              Tkinter graphical interface (alternative to CLI)

USAGE:
    python main.py                # interactive CLI
    python main.py 15 21 55       # batch mode: factor each given integer
    python main.py --gui          # launch the Tkinter GUI
"""

import sys
from shor_algorithm import fully_factor

BANNER = r"""
    ╔══════════════════════════════════════════════════════════╗
    ║   Quantum Integer Factorization — Shor's Algorithm       ║
    ║   Implementation with Google Cirq                        ║
    ╚══════════════════════════════════════════════════════════╝
"""


def factor_one(N: int) -> list[int]:
    """Factor a single integer and pretty-print the result."""
    print(f"\n{'#' * 60}")
    print(f"#  FACTORING  N = {N}")
    print(f"{'#' * 60}")

    factors = fully_factor(N)

    if factors:
        product = 1
        for f in factors:
            product *= f
        ok = product == N
        symbol = "✓" if ok else "✗"
        factor_str = " × ".join(str(f) for f in factors)
        print(f"\n  {symbol}  Result:  {N} = {factor_str}")
        if not ok:
            print(f"      (product = {product}, expected {N})")
    else:
        print(f"\n  ✗  Failed to factor {N}.")
    return factors


def interactive_loop() -> None:
    """Prompt the user for integers and factor them one by one."""
    print(BANNER)
    print("  Enter a positive integer to factor (or 'quit' to exit).")
    print("  Suggested test cases: 15, 21, 55, 105, 231\n")

    while True:
        try:
            raw = input("  N = ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Bye.")
            return

        if not raw:
            continue
        if raw.lower() in ("q", "quit", "exit"):
            print("  Bye.")
            return

        try:
            N = int(raw)
        except ValueError:
            print(f"  '{raw}' is not a valid integer. Try again.")
            continue

        if N < 2:
            print(f"  N must be ≥ 2.")
            continue

        factor_one(N)
        print()


def batch_mode(numbers: list[int]) -> None:
    """Factor every integer in `numbers` and print a summary."""
    print(BANNER)
    results: dict[int, list[int]] = {}
    for N in numbers:
        results[N] = factor_one(N)

    # ── Summary ──────────────────────────────────────────────
    print(f"\n\n{'═' * 60}")
    print(f"  SUMMARY OF ALL FACTORIZATIONS")
    print(f"{'═' * 60}")
    ok_count = 0
    for N in numbers:
        factors = results.get(N) or []
        if factors:
            product = 1
            for f in factors:
                product *= f
            success = product == N
            if success:
                ok_count += 1
            symbol = "✓" if success else "✗"
            factor_str = " × ".join(str(f) for f in factors)
            print(f"  {symbol}  {N:>6d} = {factor_str}")
        else:
            print(f"  ✗  {N:>6d} — FAILED")

    print(f"\n  Success: {ok_count}/{len(numbers)}")
    print(f"{'═' * 60}\n")


def main() -> None:
    args = sys.argv[1:]

    # --gui flag → launch Tkinter
    if args and args[0] in ("--gui", "-g", "gui"):
        try:
            from gui import launch_gui
        except ImportError as e:
            print(f"  Failed to import GUI module: {e}")
            sys.exit(1)
        launch_gui()
        return

    # Numeric arguments → batch mode
    if args:
        try:
            numbers = [int(a) for a in args]
        except ValueError:
            print("  Usage: python main.py [N1 N2 ...]   |   python main.py --gui")
            sys.exit(1)
        batch_mode(numbers)
        return

    # No arguments → interactive
    interactive_loop()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n  Interrupted.")
        sys.exit(0)
