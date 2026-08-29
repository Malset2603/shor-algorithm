"""
Classical post-processing for quantum measurement results.

This module is data-only: functions return structured dictionaries describing
what happened. Printing / event emission is done by the caller (shor_algorithm).

Strategy:
    1. Each measured value k corresponds to an estimated phase k/2^n_count ≈ s/r.
    2. We expand k/2^n_count as a continued fraction and inspect every convergent.
       The denominator of any convergent is a candidate for the period r.
    3. We verify each candidate by checking a^r ≡ 1 (mod N).
    4. For each verified r, we apply the standard factor-extraction trick:
           x = a^(r/2) mod N,  factors = gcd(x ± 1, N)
"""

from collections import Counter
from typing import TypedDict, Literal
from src.classical_math import (
    modular_exponentiation,
    gcd,
    continued_fraction_convergents,
)


class MeasurementAnalysis(TypedDict):
    """Result of analysing a batch of QPE measurements."""

    top_values: list[tuple[int, int]]  # (k, count), sorted by count desc
    valid: list[int]  # period candidates for which a^r ≡ 1 (mod N)
    rejected: list[int]  # candidates that failed the check


class PeriodTrial(TypedDict, total=False):
    """Result of trying a single period r to extract factors."""

    r: int
    outcome: Literal["odd", "trivial_minus_one", "trivial_gcd", "success"]
    x: int  # a^(r/2) mod N        (absent when outcome == 'odd')
    gcd_minus: int  # gcd(x-1, N)          (absent on 'odd' / 'trivial_minus_one')
    gcd_plus: int  # gcd(x+1, N)          (absent on 'odd' / 'trivial_minus_one')
    p: int  # one factor            (only on success)
    q: int  # the other factor      (only on success)


def extract_period_from_measurements(
    measured_values: list[int], n_count: int, N: int, a: int
) -> MeasurementAnalysis:
    """
    Run the continued-fractions analysis on a batch of QPE measurements
    and return all candidate periods together with verification status.

    Args:
        measured_values: list of measured integers from QPE
        n_count:         number of control qubits (precision; 2^n_count = denominator)
        N:               integer being factored
        a:               base used in modular exponentiation

    Returns:
        MeasurementAnalysis with the most-common measured values and the lists
        of valid/rejected period candidates.
    """
    Q = 1 << n_count

    value_counts = Counter(measured_values)
    top_values = value_counts.most_common(8)

    # Collect candidates from the convergents of every top measured phase.
    candidates: set[int] = set()
    for val, _ in top_values:
        if val == 0:
            continue
        convs = continued_fraction_convergents(val, Q)
        for conv in convs:
            r = conv.denominator
            if 2 <= r <= N:
                candidates.add(r)
        # Sometimes the true r is a small multiple of a convergent denominator
        # (when gcd(s, r) > 1 in the s/r ≈ k/2^n relation). Probe a few.
        for conv in convs:
            base_r = conv.denominator
            for mult in (2, 3):
                if 2 <= base_r * mult <= N:
                    candidates.add(base_r * mult)

    valid: list[int] = []
    rejected: list[int] = []
    for r in sorted(candidates):
        if modular_exponentiation(a, r, N) == 1:
            valid.append(r)
        else:
            rejected.append(r)

    return MeasurementAnalysis(
        top_values=top_values,
        valid=valid,
        rejected=rejected,
    )


def try_factor(N: int, a: int, r: int) -> PeriodTrial:
    """
    Given period r, attempt to extract non-trivial factors of N.

    Returns:
        PeriodTrial dict describing the outcome:
          - 'odd':                r is odd, cannot use this r
          - 'trivial_minus_one':  a^(r/2) ≡ -1 (mod N), trivial split
          - 'trivial_gcd':        both gcd(x±1, N) gave 1 or N
          - 'success':            found 1 < p, q < N with p * q == N
    """
    if r & 1 == 1:
        return PeriodTrial(r=r, outcome="odd")

    half = r >> 1
    x = modular_exponentiation(a, half, N)

    if x == N - 1:
        return PeriodTrial(r=r, outcome="trivial_minus_one", x=x)

    gm = gcd(x - 1, N)
    gp = gcd(x + 1, N)

    if 1 < gm < N:
        return PeriodTrial(
            r=r,
            outcome="success",
            x=x,
            gcd_minus=gm,
            gcd_plus=gp,
            p=gm,
            q=N // gm,
        )
    if 1 < gp < N:
        return PeriodTrial(
            r=r,
            outcome="success",
            x=x,
            gcd_minus=gm,
            gcd_plus=gp,
            p=gp,
            q=N // gp,
        )

    return PeriodTrial(
        r=r,
        outcome="trivial_gcd",
        x=x,
        gcd_minus=gm,
        gcd_plus=gp,
    )
