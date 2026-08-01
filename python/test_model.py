"""
test_model.py — Regression tests for model.py.

These tests pin down the exact numbers quoted in the blog post and
technical note for the central scenario. If a future edit to model.py
changes these values unintentionally, these tests will fail and flag it.

Run with:
    python3 -m pytest test_model.py -v
or, without pytest:
    python3 test_model.py
"""

import math

from model import (
    CENTRAL_ASSUMPTIONS,
    PRESETS,
    automation_share,
    growth_boost_at,
    implied_adoption_lag,
    lives_equivalent,
    simulate,
    value_of_one_faster_year,
)


def approx(a: float, b: float, rel_tol: float = 1e-3) -> bool:
    return math.isclose(a, b, rel_tol=rel_tol)


def test_automation_share_boundaries():
    """a(t) must be exactly 0 at/before takeoff and exactly 1 at/after T."""
    assert automation_share(0, 15) == 0.0
    assert automation_share(-5, 15) == 0.0
    assert automation_share(15, 15) == 1.0
    assert automation_share(100, 15) == 1.0


def test_automation_share_midpoint_near_half():
    """The S-curve is symmetric, so a(T/2) should be close to 0.5."""
    a_mid = automation_share(7.5, 15)
    assert approx(a_mid, 0.5, rel_tol=1e-6)


def test_growth_boost_zero_before_takeoff():
    p = CENTRAL_ASSUMPTIONS
    assert growth_boost_at(0, p.T, p.f_max, p.g0, p.gfull, p.dep) == 0.0
    assert growth_boost_at(-3, p.T, p.f_max, p.g0, p.gfull, p.dep) == 0.0


def test_central_scenario_matches_published_numbers():
    """
    Pins the central scenario (T=15, D=10, H=25, g_full=18%) to the numbers
    published in the blog post / technical note, reproduced independently
    via the JS calculator (calculator.html) during development.
    """
    result = simulate(CENTRAL_ASSUMPTIONS)

    assert approx(result.ratio_at_end, 4.95, rel_tol=1e-2)
    assert approx(result.dollar_shortfall, 1.25e15, rel_tol=1e-2)
    assert approx(result.welfare_gap, 6.14e15, rel_tol=1e-2)

    one_year = value_of_one_faster_year(CENTRAL_ASSUMPTIONS)
    assert 3.7e14 < one_year < 3.9e14  # roughly CG$381T, per the post

    lives = lives_equivalent(result.welfare_gap, CENTRAL_ASSUMPTIONS)
    assert approx(lives, 1.86e9, rel_tol=5e-2)


def test_zero_lag_means_zero_gap():
    """If D=0 (no adoption lag), the two paths are identical, so the
    welfare gap, dollar shortfall, and income ratio should all vanish."""
    p = CENTRAL_ASSUMPTIONS.with_overrides(D=0.0, H=15.0)
    result = simulate(p)
    assert approx(result.ratio_at_end, 1.0, rel_tol=1e-6)
    assert abs(result.welfare_gap) < 1e6  # ~0, allowing float noise
    assert abs(result.dollar_shortfall) < 1e3


def test_longer_lag_means_larger_gap():
    """Holding T fixed, a longer adoption lag should strictly increase the
    end-of-window income ratio (more time spent behind)."""
    p10 = CENTRAL_ASSUMPTIONS
    p20 = CENTRAL_ASSUMPTIONS.with_overrides(D=20.0, H=35.0)
    r10 = simulate(p10).ratio_at_end
    r20 = simulate(p20).ratio_at_end
    assert r20 > r10


def test_presets_have_expected_timing():
    assert PRESETS["fast"].T == 5.0
    assert PRESETS["central"].T == 15.0
    assert PRESETS["slow"].T == 30.0
    for name, p in PRESETS.items():
        assert p.H == p.T + p.D, f"preset {name!r} should have H = T + D"


def test_implied_adoption_lag_cross_check():
    """h=3 years, wedge=10x should imply D=10 years exactly (log2(10)*3)."""
    D = implied_adoption_lag(halving_years=3.0, cost_wedge=10.0)
    assert approx(D, 3.0 * math.log2(10.0), rel_tol=1e-9)
    assert approx(D, 9.966, rel_tol=1e-3)


def test_implied_adoption_lag_rejects_nonpositive_wedge():
    try:
        implied_adoption_lag(halving_years=3.0, cost_wedge=0.0)
        assert False, "expected ValueError for cost_wedge=0"
    except ValueError:
        pass


def _run_all():
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_")]
    passed = 0
    for t in tests:
        t()
        passed += 1
        print(f"  ok  {t.__name__}")
    print(f"\n{passed}/{len(tests)} tests passed.")


if __name__ == "__main__":
    _run_all()
