"""Complete Shor's Algorithm implementation.

This module provides the main algorithm logic that combines:
    - Classical setup and validation
    - Quantum period finding
    - Classical post-processing for factor extraction

Event emission for UI integration:
    Functions accept an optional `on_event` callback of type
        Callable[[str, dict], None]
    invoked at every meaningful step. The CLI passes None and only relies
    on the textual print output. The GUI passes a callback that updates
    structured widgets (treeview, circuit viewer, histogram, …).
"""

import logging
import random
from collections.abc import Callable
from typing import Any, cast

from src.classical_math import gcd, is_perfect_power, is_prime
from src.post_processing import extract_period_from_measurements, try_factor
from src.quantum_circuit import build_shor_circuit, run_circuit

# Type alias for the event callback.
EventHandler = Callable[[str, dict[str, Any]], None]
logger = logging.getLogger(__name__)


def _emit(handler: EventHandler | None, event: str, **data: Any) -> None:
    """Helper: invoke `handler` if not None, logging any exception so a misbehaving UI
    never crashes the algorithm."""
    if handler is None:
        return
    try:
        handler(event, data)
    except Exception:  # pylint: disable=broad-exception-caught
        # UI callbacks are intentionally best-effort and must not crash
        # the algorithm loop.
        logger.exception("Event callback failed for event %s", event)


def shor_factor(
    N: int,
    max_attempts: int = 15,
    repetitions: int = 2048,
    on_event: EventHandler | None = None,
) -> tuple[int, int] | None:
    """Full Shor's algorithm: factor N into a non-trivial pair (p, q).

    Args:
        N: odd composite integer to factor
        max_attempts: maximum number of quantum attempts
        repetitions: number of shots per quantum circuit run
        on_event: optional structured-event callback for UI integration

    Returns:
        (p, q) such that p * q == N, or None on failure.
    """
    print("\n" + "*" * 60)
    print(f"  SHOR'S ALGORITHM  —  Factoring N = {N}")
    print("*" * 60)

    _emit(
        on_event,
        "factoring_start",
        N=N,
        max_attempts=max_attempts,
        repetitions=repetitions,
    )

    # --- Input validation -------------------------------------------------
    if N < 4:
        print(f"  N = {N} is too small to factor non-trivially.")
        _emit(on_event, "validation_failed", reason="too_small")
        return None

    if N & 1 == 0:
        print("  N is even → trivial factor 2.")
        _emit(on_event, "validation_shortcut", kind="even", p=2, q=N >> 1)
        _emit(on_event, "factoring_done", success=True, p=2, q=N >> 1)
        return (2, N >> 1)

    if is_prime(N):
        print(f"  N = {N} is prime — cannot factor.")
        _emit(on_event, "validation_failed", reason="prime")
        return None

    pp_ok, pp_base, pp_exp = is_perfect_power(N)
    if pp_ok and pp_base is not None and pp_exp is not None:
        pp_base = cast("int", pp_base)
        pp_exp = cast("int", pp_exp)
        print(f"  N = {pp_base}^{pp_exp} — perfect power, splitting classically.")
        _emit(
            on_event,
            "validation_shortcut",
            kind="perfect_power",
            base=pp_base,
            exp=pp_exp,
            p=pp_base,
            q=N // pp_base,
        )
        _emit(
            on_event,
            "factoring_done",
            success=True,
            p=pp_base,
            q=N // pp_base,
        )
        return (pp_base, N // pp_base)

    _emit(on_event, "validation_passed", n_bit_length=N.bit_length())

    # --- Quantum period-finding loop --------------------------------------
    for attempt in range(1, max_attempts + 1):
        a = random.randint(2, N - 1)  # nosec B311 (not for cryptographic use)
        g = gcd(a, N)
        print("\n" + "=" * 60)
        print(f"  Attempt {attempt}/{max_attempts}:  a = {a}")
        print("=" * 60)
        _emit(
            on_event,
            "attempt_start",
            attempt=attempt,
            max_attempts=max_attempts,
            a=a,
            gcd_with_N=g,
        )

        if g > 1:
            print(f"  Lucky!  gcd({a}, {N}) = {g}  →  factor found classically.")
            _emit(
                on_event,
                "attempt_classical",
                attempt=attempt,
                a=a,
                gcd_with_N=g,
                p=g,
                q=N // g,
            )
            _emit(on_event, "factoring_done", success=True, p=g, q=N // g)
            return (g, N // g)

        # ── Build circuit ─────────────────────────────────────────────
        print("\n  [Phase 2] Building quantum circuit...")
        circuit, _ctrl_qubits, n_count = build_shor_circuit(N, a)
        n_target = N.bit_length()
        circuit_str = str(circuit)

        print(f"\n  ┌─── Circuit Diagram (N={N}, a={a}) ───")
        print(circuit_str)
        print("  └" + "─" * 55)
        print(
            "  Qubits: "
            f"{n_count} control + {n_target} target"
            f" = {n_count + n_target} total"
        )
        _emit(
            on_event,
            "circuit_built",
            attempt=attempt,
            a=a,
            circuit_str=circuit_str,
            n_count=n_count,
            n_target=n_target,
        )

        # ── Simulate ──────────────────────────────────────────────────
        print(f"\n  [Phase 2] Simulating circuit ({repetitions} shots)...")
        _emit(
            on_event,
            "simulation_start",
            attempt=attempt,
            repetitions=repetitions,
        )
        measured = run_circuit(circuit, repetitions=repetitions)

        # ── Analyse measurements ──────────────────────────────────────
        print("\n  [Phase 3] Post-processing measurements...")
        analysis = extract_period_from_measurements(measured, n_count, N, a)
        top_values = analysis["top_values"]
        valid = analysis["valid"]
        rejected = analysis["rejected"]

        Q = 2**n_count
        print(f"  Top measured values (out of {len(measured)} shots):")
        for k, count in top_values:
            phase = k / Q
            print(f"    k={k:5d}  (count={count:4d})  phase ≈ {phase:.6f}")

        if rejected:
            shown = rejected[:6]
            more = "" if len(rejected) <= 6 else (f", ... (+{len(rejected) - 6} more)")
            print(f"    Rejected (a^r mod N ≠ 1): {shown}{more}")
        print(f"  Valid period candidates (a^r ≡ 1 mod {N}): {valid}")

        _emit(
            on_event,
            "measurements",
            attempt=attempt,
            top_values=top_values,
            n_count=n_count,
            shots=repetitions,
            valid=valid,
            rejected=rejected,
        )

        if not valid:
            print("  ✗ No valid period found.  Retrying with new a...")
            _emit(
                on_event,
                "attempt_failed",
                attempt=attempt,
                reason="no_valid_period",
            )
            continue

        # ── Try each valid period ─────────────────────────────────────
        for r in valid:
            print(f"\n  Trying period r = {r}...")
            trial = try_factor(N, a, r)
            outcome = trial["outcome"]

            if outcome == "odd":
                print(f"    r = {r} is odd — cannot extract factors.")
            elif outcome == "trivial_minus_one":
                x = trial["x"]
                print(f"    a^(r/2) = {x} ≡ -1 (mod {N}) — trivial.")
            elif outcome == "trivial_gcd":
                gm = trial["gcd_minus"]
                gp = trial["gcd_plus"]
                print(f"    Both gcd(x-1, N)={gm} and gcd(x+1, N)={gp} are trivial.")
            elif outcome == "success":
                p, q = trial["p"], trial["q"]
                x = trial["x"]
                gm = trial["gcd_minus"]
                gp = trial["gcd_plus"]
                print(f"    x = a^(r/2) mod N = {a}^{r >> 1} mod {N} = {x}")
                print(f"    gcd(x-1, N) = gcd({x - 1}, {N}) = {gm}")
                print(f"    gcd(x+1, N) = gcd({x + 1}, {N}) = {gp}")
                print(f"\n  ✓ SUCCESS:  {N} = {p} × {q}")
                _emit(on_event, "period_tried", attempt=attempt, **trial)
                _emit(on_event, "factoring_done", success=True, p=p, q=q)
                return (p, q)

            _emit(on_event, "period_tried", attempt=attempt, **trial)

        print("\n  ✗ All period candidates failed for a = " + f"{a}.  Retrying...")
        _emit(
            on_event,
            "attempt_failed",
            attempt=attempt,
            reason="all_periods_trivial",
        )

    print("\n  ✗ FAILED after " + f"{max_attempts} attempts.")
    _emit(
        on_event,
        "factoring_done",
        success=False,
        reason="max_attempts_reached",
    )
    return None


def fully_factor(
    N: int,
    max_attempts: int = 15,
    repetitions: int = 2048,
    on_event: EventHandler | None = None,
) -> list[int]:
    """Recursively factor N into its prime components by repeatedly applying Shor's
    algorithm to composite parts.

    Args:
        N: integer to factor
        max_attempts: max attempts for Shor's algorithm at each step
        repetitions: number of shots per quantum circuit run
        on_event: optional structured-event callback for UI integration

    Returns:
        Sorted list of prime factors of N (with multiplicity). If factoring
        fails at some level, the unfactored composite is included as-is.
    """
    factors: list[int] = []
    _recursive_factor(N, max_attempts, repetitions, factors, on_event)
    factors.sort()

    # Emit a top-level summary event so the GUI can display the full
    # prime factorisation (not just the first-level p, q pair).
    product = 1
    for f in factors:
        product *= f
    _emit(
        on_event,
        "fully_factored",
        N=N,
        factors=factors,
        success=bool(factors) and product == N,
    )

    return factors


def _recursive_factor(
    N: int,
    max_attempts: int,
    repetitions: int,
    out: list[int],
    on_event: EventHandler | None,
) -> None:
    """Recursive helper: appends prime factors of N into `out`."""
    if N < 2:
        return
    if is_prime(N):
        out.append(N)
        return

    result = shor_factor(N, max_attempts, repetitions, on_event)
    if result is None:
        out.append(N)
        return

    p, q = result
    _recursive_factor(p, max_attempts, repetitions, out, on_event)
    _recursive_factor(q, max_attempts, repetitions, out, on_event)
