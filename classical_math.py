"""
Classical mathematical utilities for Shor's Algorithm.

This module provides classical mathematical functions needed for:
    - Input validation (primality, perfect powers)
    - GCD calculations
    - Modular exponentiation
    - Order finding (fallback/verification)
    - Continued-fraction convergents (used in post-processing)
"""

import math
from fractions import Fraction


def gcd(a: int, b: int) -> int:
    """Compute Greatest Common Divisor using Euclidean algorithm."""
    while b:
        a, b = b, a % b
    return a


def is_prime(n: int) -> bool:
    """Simple primality test via trial division."""
    if n < 2:
        return False
    if n == 2:
        return True
    if n & 1 == 0:
        return False
    for i in range(3, int(math.sqrt(n)) + 1, 2):
        if n % i == 0:
            return False
    return True


def is_perfect_power(n: int) -> tuple[bool, int | None, int | None]:
    """
    Check if n = a^b for some integers a > 1, b > 1.

    Returns:
        (True, a, b) if n is a perfect power, otherwise (False, None, None)
    """
    if n < 4:
        return False, None, None
    max_b = int(math.log2(n)) + 1
    for b in range(2, max_b + 1):
        a = round(n ** (1 / b))
        # Try a, a-1, a+1 to handle floating-point rounding
        for candidate in (a - 1, a, a + 1):
            if candidate > 1 and candidate**b == n:
                return True, candidate, b
    return False, None, None


def modular_exponentiation(base: int, exponent: int, modulus: int) -> int:
    """Compute (base^exponent) mod modulus via repeated squaring."""
    result = 1
    base = base % modulus
    while exponent > 0:
        if exponent & 1:
            result = (result * base) % modulus
        exponent >>= 1
        base = (base * base) % modulus
    return result


def classical_order(a: int, N: int) -> int | None:
    """
    Find the multiplicative order r of a mod N classically.
    i.e., the smallest r > 0 such that a^r ≡ 1 (mod N).
    Used as a fallback / verification tool.
    """
    if gcd(a, N) != 1:
        return None
    r = 1
    current = a % N
    while current != 1:
        current = (current * a) % N
        r += 1
        if r > N:
            return None
    return r


def continued_fraction_convergents(num: int, den: int) -> list[Fraction]:
    """
    Compute all convergents of the continued-fraction expansion of num/den.

    Returns:
        List of Fraction objects, each a successive convergent p_i/q_i.

    Used in Shor's algorithm to extract the period r from the measured phase
    k/2^n. The denominator of a convergent is a candidate for r.
    """
    convergents: list[Fraction] = []
    a, b = num, den
    h_prev, h_curr = 0, 1  # numerators
    k_prev, k_curr = 1, 0  # denominators
    while b != 0:
        q = a // b
        a, b = b, a - q * b
        h_prev, h_curr = h_curr, q * h_curr + h_prev
        k_prev, k_curr = k_curr, q * k_curr + k_prev
        if k_curr > 0:
            convergents.append(Fraction(h_curr, k_curr))
    return convergents
