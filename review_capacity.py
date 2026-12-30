"""Assess screening at equal review fractions or equal record capacities.

The four counts per column are SH17 reference violations in Table 2.
Queue lengths J count all records, including unmatched records (Table 1).
No predictions, reviewer outcomes or timings are simulated.
"""
from fractions import Fraction

# Raw v2 rows and uniformly screened v2 columns. Order A, U, C, M.
TRANSITIONS = ((1475, 13, 0, 5), (97, 404, 0, 41),
               (12, 1, 15, 0), (0, 0, 0, 118))
J_RAW, J_SCREEN = 1672, 968


def recovered(alerts, linked, total_records, capacity):
    """Expected true alerts plus correctly reviewed violations.

    Each sampled record addresses at most its own linked reference.
    Sampling is uniform without replacement, all linked violations are
    recognized on inspection, and direct alerts stand.
    """
    if capacity < 0:
        raise ValueError("Review capacity must be nonnegative")
    return alerts + linked * Fraction(min(capacity, total_records), total_records)


def sensitivity(raw, screened):
    """Hypothetical common sensitivity on reviewed violations. Alerts cost no slots."""
    a, u, _, _ = raw
    b, v, _, _ = screened
    delta = b - a
    kink = Fraction(delta, u - v)
    print("Uniform first-segment slope at perfect review", float(Fraction(v, J_SCREEN) - Fraction(u, J_RAW)))
    print("Expected records reviewed at equal-fraction tie (raw, screened)",
          float(kink * J_RAW), float(kink * J_SCREEN))
    print("eta,continuous_tie,first_integer_raw_leads,full_screen_minus_raw")
    for eta in [Fraction(1), Fraction(95, 100), Fraction(9, 10), kink, Fraction(7, 10)]:
        def gap(k):
            return delta + eta * (recovered(0, v, J_SCREEN, k) - recovered(0, u, J_RAW, k))
        first = next((k for k in range(J_RAW + 1) if gap(k) < 0), None)
        if eta > kink:
            cross = J_RAW * (v + delta / eta) / u
            assert J_SCREEN <= cross < J_RAW and first == int(cross) + 1
            assert gap(first-1) >= 0 and gap(first) < 0
            tie = f"{float(cross):.5f}"
        else:
            assert first is None
            tie = f">={J_RAW}" if eta == kink else "none"
        print(f"{eta},{tie},{first},{float(gap(J_RAW)):.2f}")


def report():
    raw = tuple(map(sum, TRANSITIONS))
    screened = tuple(map(sum, zip(*TRANSITIONS)))
    a, u, _, _ = raw
    b, v, _, _ = screened
    print("State order A U C M")
    print("Before", raw, "After", screened)
    print("Newly unmatched", sum(row[3] for row in TRANSITIONS[:3]))
    print("True alert difference", b - a)
    print("Referral reduction in percent", round(100 * (J_RAW - J_SCREEN) / J_RAW, 2))
    equal_fraction = Fraction(b - a, u - v)
    print("Equal recovery fraction at crossover", equal_fraction, float(equal_fraction))
    print("Capacity,expected_raw,expected_screened,screened_minus_raw")
    for cap in (0, 400, 968, 1300, 1570, 1571, 1672):
        before = recovered(a, u, J_RAW, cap)
        after = recovered(b, v, J_SCREEN, cap)
        print(f"{cap},{float(before):.3f},{float(after):.3f},{float(after-before):.3f}")


    sensitivity(raw, screened)


if __name__ == "__main__":
    report()

