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


if __name__ == "__main__":
    report()

