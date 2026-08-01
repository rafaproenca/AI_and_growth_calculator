"""
model.py — Reference Python implementation of the "Catch-up growth after AI"
simulation engine.

This module is a line-for-line port of the JavaScript engine embedded in
``calculator/calculator.html`` (the full interactive calculator) and,
in simplified form, in each of the standalone widgets under ``widgets/``.
It exists so the model driving the blog post, technical note, and
interactive tools can be inspected, audited, and re-run outside a browser.

--------------------------------------------------------------------------
THE STORY IN ONE PARAGRAPH
--------------------------------------------------------------------------
A "frontier" economy begins an AI-driven automation takeoff at time t=0.
As tasks get automated, its growth rate rises smoothly from a pre-AI
baseline toward a much higher post-automation ceiling. A "follower"
economy (e.g. the median low- or middle-income country) goes through
exactly the same transition, but D years later — because adopting
AI-driven automation takes time: capital has to be built, machines have
to get cheap enough, institutions have to catch up. During the interval
between the frontier's takeoff and the follower's, incomes diverge. This
module computes how large that gap gets, in income-ratio terms, in
discounted dollars, and in a log-utility ("welfare") metric — as a
function of the takeoff speed T and the adoption lag D.

--------------------------------------------------------------------------
MODEL STRUCTURE
--------------------------------------------------------------------------
1. Automation share a(t):  a rescaled logistic ("S-curve") that is exactly
   0 before takeoff, exactly 1 by the end of the takeoff window T, and
   smoothly interpolates in between.  See `automation_share`.

2. Growth-rate path g(t):  automation share feeds into a log-linear
   interpolation between a pre-automation growth rate and a fully-automated
   growth rate.  This is the reduced form of a task-based production
   function (Aghion, Jones & Jones 2019; Zeira 1998; Acemoglu & Autor 2011)
   in which log growth is approximately linear in the automated task
   share.  See `frontier_growth_boost` / `growth_rate_at`.

3. Two income paths, same country:  the calculator does NOT compare the
   frontier to the follower directly. It compares one developing country
   to itself under two counterfactuals — the AI growth boost arriving
   immediately (t=0) vs. arriving D years late (t=D) — both riding on top
   of the SAME pre-AI baseline growth rate for that country. This isolates
   the pure effect of the adoption lag from any difference in each
   country's underlying (non-AI) growth fundamentals. See `simulate`.

4. Aggregation to dollars and welfare:  income paths are weighted by a
   growing population (5.4bn people, proxying low- and middle-income
   countries excluding China) and integrated over the simulation horizon
   H = T + D, either as a discounted dollar shortfall S(D) or as a
   discounted log-utility welfare gap W(D). See `simulate` and
   `CENTRAL_ASSUMPTIONS`.

--------------------------------------------------------------------------
VERIFIED AGAINST THE CANONICAL CENTRAL SCENARIO
--------------------------------------------------------------------------
Running this file directly (``python model.py``) reproduces the exact
numbers quoted in the blog post / technical note for the central scenario
(T=15, D=10, H=25):

    income ratio at window's end   ≈ 4.95x
    income shortfall  S(10)        ≈ $1.25 quadrillion  (PV, plain dollars)
    welfare gap        W(10)       ≈ CG$6.14 quadrillion
    value of one faster year       ≈ CG$381 trillion / year

("CG$" is a welfare-adjusted "Coefficient Giving dollar" unit: a dollar of
consumption to a person at $50,000/year reference income, log-utility
weighted. It is NOT a plain dollar amount — see `CENTRAL_ASSUMPTIONS['V']`.)

If you change any constant in this file, re-run it and confirm these
numbers still come out close to the values above (or intentionally
diverge, if you're exploring a different scenario) before trusting any
downstream reuse of this code.

--------------------------------------------------------------------------
RELATIONSHIP TO THE JAVASCRIPT WIDGETS
--------------------------------------------------------------------------
The five browser widgets each expose only a slice of this engine (e.g. the
"step 1" widget only shows automation-share -> growth-rate, without running
the full two-country simulation) and hardcode most of the assumptions
below as literals for compactness. This Python module is deliberately more
general: every assumption is a named, documented field of
`CENTRAL_ASSUMPTIONS` / `Params`, so you can change one thing (say, the
discount rate) without hunting through minified JS.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional


# ==========================================================================
# 1. THE AUTOMATION S-CURVE
# ==========================================================================

def _sigmoid(u: float) -> float:
    """Standard logistic sigmoid, 1 / (1 + e^-u)."""
    return 1.0 / (1.0 + math.exp(-u))


# The automation curve is a *rescaled* logistic: we evaluate the logistic
# only on the interval u in [-3, 3] (where sigma(-3)=0.047, sigma(3)=0.953)
# and then linearly rescale that slice so it spans exactly [0, 1]. This
# guarantees a(0)=0 and a(T)=1 exactly, with no asymptotic tail — useful
# because it means "takeoff length T" has an unambiguous, literal meaning
# (automation is *completely done* at t=T), rather than being a vague
# time-constant of an S-curve that technically never finishes.
_SIG_LO = _sigmoid(-3.0)
_SIG_HI = _sigmoid(3.0)


def automation_share(t: float, T: float) -> float:
    """
    Fraction of tasks automated at time t, given a takeoff length T (years).

    a(t) = 0                                            for t <= 0
    a(t) = 1                                            for t >= T
    a(t) = [sigma(6*(t/T - 1/2)) - sigma(-3)] / [sigma(3) - sigma(-3)]
                                                         for 0 < t < T

    This is an S-curve: automation starts slowly, accelerates through the
    middle of the takeoff window, and tapers off as it approaches
    completion — but it is exactly 0 at t=0 and exactly 1 at t=T (unlike a
    raw, unrescaled logistic, which only approaches those values in the
    limit).

    Args:
        t: years since the frontier's automation takeoff began.
        T: length of the takeoff window, in years (time to go from ~0% to
           ~100% automated).

    Returns:
        Automation share in [0, 1].
    """
    if t <= 0:
        return 0.0
    if t >= T:
        return 1.0
    return (_sigmoid(6.0 * (t / T - 0.5)) - _SIG_LO) / (_SIG_HI - _SIG_LO)


# ==========================================================================
# 2. AUTOMATION SHARE -> GROWTH RATE
# ==========================================================================
#
# The task-based growth model (Aghion-Jones-Jones 2019; building on
# Zeira 1998, Acemoglu & Autor 2011) implies that, to a good approximation,
# log growth is roughly *linear* in the automated task share f. We
# implement that as a log-linear interpolation between a "0% automated"
# growth rate and a "100% automated" growth rate, both shifted by a
# depreciation-like constant `dep` so the interpolation behaves well
# even when a growth rate is close to zero or negative:
#
#   g(f) + dep = (g0 + dep)^(1-f) * (gfull + dep)^f
#
# Equivalently or in log form:
#
#   ln(g(f) + dep) = (1-f) * ln(g0 + dep) + f * ln(gfull + dep)
#
# Setting f=0 recovers g0 (pre-automation growth); f=1 recovers gfull
# (fully-automated growth). Intermediate f values are a geometric — not
# arithmetic — blend, which is what produces the "slow, then sudden"
# character of the takeoff: equal steps in automation share multiply
# growth by a constant factor, they don't add a constant increment.

def _geometric_growth_blend(f: float, g0: float, gfull: float, dep: float) -> float:
    """
    Log-linear ("geometric") interpolation between g0 (f=0) and gfull (f=1),
    parameterized by automated task share f in [0, 1].

    Args:
        f: automated task share, in [0, 1] (already capped by the caller).
        g0: growth rate with 0% of tasks automated (annual, e.g. 0.02 = 2%).
        gfull: growth rate with 100% of tasks automated.
        dep: a positive offset added before taking logs and subtracted
            after, so the interpolation is well-defined even for growth
            rates near zero. Central value: 0.05 (5 percentage points).

    Returns:
        Growth rate at automation share f (annual, decimal).
    """
    log_g = (1.0 - f) * math.log(g0 + dep) + f * math.log(gfull + dep)
    return math.exp(log_g) - dep


def growth_rate_at(t: float, T: float, f_max: float, g0: float, gfull: float, dep: float) -> float:
    """
    Frontier growth rate g(t) at time t, given the automation path.

    The automation share used here is capped at ``f_max`` (a ceiling below
    100%, in case you want to model automation stalling short of
    everything, e.g. f_max=0.85). Central scenario uses f_max=1.0 (no cap).

    Args:
        t: years since takeoff began.
        T: takeoff length (years).
        f_max: maximum automated task share ever reached, in [0, 1].
        g0: pre-automation growth rate (annual, decimal).
        gfull: fully-automated growth rate (annual, decimal).
        dep: interpolation offset (see `_geometric_growth_blend`).

    Returns:
        Growth rate at time t (annual, decimal).
    """
    f = f_max * automation_share(t, T)
    return _geometric_growth_blend(f, g0, gfull, dep)


def growth_boost_at(t: float, T: float, f_max: float, g0: float, gfull: float, dep: float) -> float:
    """
    The *extra* growth (above the pre-automation baseline g0) contributed
    by automation at time t. This is what the calculator calls ``bOf(t)``:
    the AI-driven boost on top of whatever baseline growth a country
    already had.

    b(t) = g(t) - g0

    Defined to be exactly 0 for t <= 0 (no boost before takeoff begins),
    consistent with `growth_rate_at(0, ...) == g0`.

    This is the quantity that gets time-shifted by the adoption lag D in
    `simulate`: the follower experiences b(t - D) instead of b(t).
    """
    if t <= 0:
        return 0.0
    return growth_rate_at(t, T, f_max, g0, gfull, dep) - g0


def terminal_growth_rate(f_max: float, g0: float, gfull: float, dep: float) -> float:
    """
    The growth rate once automation is complete (t >= T), i.e. at
    automation share f_max. This is the highest growth rate the frontier
    ever sustains in the model (a plateau, not a further acceleration —
    see the "four futures" discussion in the blog post for scenarios
    where growth instead keeps rising or fades back down).
    """
    return _geometric_growth_blend(f_max, g0, gfull, dep)


# ==========================================================================
# 3. ADOPTION-LAG MICROFOUNDATION (cross-check, not the primary D estimate)
# ==========================================================================
#
# The technical note's primary estimate of the central adoption lag D~10y
# comes from historical technology-diffusion data (Comin & Mestieri 2018).
# Section 3.2 offers a *cross-check*: if adoption lag is driven by a
# developing country needing machine costs to fall far enough to be
# competitive with its (cheaper) labor, then
#
#   D = (1/lambda) * ln[(wage_follower/cost_follower) / (wage_frontier/cost_frontier)]
#
# and if machine costs fall geometrically (halving every h years, i.e.
# cost(t) = cost(0) * 2^(-t/h)), this simplifies to:
#
#   D = h * log2(wedge)
#
# where `wedge` is how many times less favorable the follower's initial
# machine-to-labor cost ratio is, relative to the frontier's. This is a
# plausibility check on D=10 (using h=3 years, wedge=10x), not an
# independent estimate — h and wedge were back-solved to match, not
# independently measured. See technical_note.tex, Section 3.2, and the
# `lag_from_costs_widget.html` standalone widget.

def implied_adoption_lag(halving_years: float, cost_wedge: float) -> float:
    """
    Adoption lag implied by a machine-cost-diffusion story.

    Args:
        halving_years: number of years for machine costs to halve (h).
            Central/illustrative value used in the note: 3 years.
        cost_wedge: how many times less favorable the follower's
            machine-to-labor cost ratio is at t=0, relative to the
            frontier's (must be > 0; values > 1 mean the follower starts
            at a disadvantage). Central/illustrative value: 10x.

    Returns:
        Implied adoption lag D, in years: D = h * log2(wedge).

    Raises:
        ValueError: if cost_wedge <= 0 (log2 undefined / lag undefined).

    Note:
        This is presented in the technical note as a plausibility
        cross-check that D~10 is a coherent number under one candidate
        mechanism, NOT as the primary basis for choosing D=10 (that comes
        from Comin-Mestieri-style diffusion-lag evidence). Treat this
        function as illustrative, not as an independently-estimated
        input.
    """
    if cost_wedge <= 0:
        raise ValueError("cost_wedge must be positive (it's a cost ratio).")
    return halving_years * math.log2(cost_wedge)


# ==========================================================================
# 4. PARAMETERS
# ==========================================================================

@dataclass(frozen=True)
class Params:
    """
    Every assumption the simulation needs, gathered in one place so that
    changing an assumption means changing one field, not hunting for a
    hardcoded literal buried in a widget's JS.

    All growth/discount rates are annual decimals (0.02 = 2%/year), all
    dollar figures are in current, undiscounted dollars, and all
    populations are head counts (not millions/billions) unless noted.

    Scenario / timing
        T: takeoff length in years (time for the frontier's automation
            share to go from ~0% to 100%). Central: 15.
        D: adoption lag in years (how much later the follower's boost
            arrives, relative to the frontier's). Central: 10.
        H: simulation horizon in years. Central: T + D = 25, i.e. the
            simulation runs until the follower has also fully caught up
            to its own long-run (fully-automated) growth rate.
        f_max: ceiling on automated task share, in [0, 1]. Central: 1.0.

    Growth rates
        g0: pre-automation ("business as usual") frontier growth rate.
            Central: 0.02 (2%/year) in the growth-boost function; note
            the follower's own separate baseline growth is `gP` below.
        gfull: fully-automated frontier growth rate ceiling. Central:
            0.18 (18%/year), following Korinek and Suh (2024), who find a
            fully automated economy eventually settles into growth of
            approximately 18%/year — an extreme, AI-take-off-scale growth
            rate, deliberately explored as a scenario rather than asserted
            as certain.
        dep: interpolation offset for the geometric growth blend
            (see `_geometric_growth_blend`). Central: 0.05.
        gP: the follower/developing country's OWN baseline (non-AI)
            growth rate, ridden underneath the (delayed) automation
            boost. Central: 0.025 (2.5%/year) — recent-history-typical
            emerging-market growth, deliberately allowed to differ from
            the frontier's g0.

    Population and income
        N0: population at t=0 for the follower/developing-country
            aggregate. Central: 5.4e9 (5.4 billion — proxy for low- and
            middle-income countries excluding China).
        n: population growth rate. Central: 0.012 (1.2%/year).
        y0: starting GDP per capita for the follower. Central: 4200
            (dollars/year).

    Discounting and welfare
        r: discount rate applied to the plain-dollar shortfall S(D).
            Central: 0.04 (4%/year).
        rho: discount rate applied to the welfare integral W(D). Central:
            0.0 (no additional time discounting beyond what's implied by
            valuing log-income directly) — see technical_note.tex for the
            justification.
        V: dollar value of one unit of log income, per person, used to
            convert income ratios into a welfare metric. Central: 50000
            (so V * ln(2) ≈ $34,657 is the welfare-equivalent of a
            doubling of income for one person for one year — this is the
            "CG$" unit; NOT the same as a plain dollar).
        daly_dollar_value: dollars associated with one DALY, used only for
            supplementary lives-equivalent conversions elsewhere in the
            broader project (kept here for completeness/consistency with
            the calculator, not used inside `simulate` itself). Central:
            100000.
        cg_dollars_per_life: how many CG$ correspond to one
            "life-equivalent" in the lives-equivalent conversion used in
            headline results (CG$3.3 million per life, roughly GiveWell's
            implied value). Central: 3.3e6.
    """

    T: float = 15.0
    D: float = 10.0
    H: float = 25.0
    f_max: float = 1.0

    g0: float = 0.02
    gfull: float = 0.18
    dep: float = 0.05
    gP: float = 0.025

    N0: float = 5.4e9
    n: float = 0.012
    y0: float = 4200.0

    r: float = 0.04
    rho: float = 0.0
    V: float = 50_000.0
    daly_dollar_value: float = 100_000.0
    cg_dollars_per_life: float = 3.3e6

    def with_overrides(self, **kwargs) -> "Params":
        """Return a copy of these parameters with the given fields changed.

        Example:
            fast_scenario = CENTRAL_ASSUMPTIONS.with_overrides(T=5, D=10, H=15)
        """
        return replace(self, **kwargs)


#: The central/default scenario used throughout the blog post, technical
#: note, and calculator. Matches `ADV_DEFAULTS` + the "central" preset in
#: calculator_rafa.html exactly.
CENTRAL_ASSUMPTIONS = Params()

#: Named scenario presets, matching the three buttons in the interactive
#: calculator ("Fast" / "Central" / "Slow" takeoff-and-lag combinations).
#: Only T, D, H differ between presets; all other assumptions are held at
#: their central values.
PRESETS: dict[str, Params] = {
    "fast": CENTRAL_ASSUMPTIONS.with_overrides(T=5.0, D=10.0, H=15.0),
    "central": CENTRAL_ASSUMPTIONS.with_overrides(T=15.0, D=10.0, H=25.0),
    "slow": CENTRAL_ASSUMPTIONS.with_overrides(T=30.0, D=10.0, H=40.0),
}


# ==========================================================================
# 5. SIMULATION RESULT
# ==========================================================================

@dataclass
class SimulationResult:
    """
    Output of `simulate`.

    Attributes:
        welfare_gap: W(D), the discounted log-utility welfare gap between
            the immediate-boost and delayed-boost paths, in "CG$" units
            (see `Params.V`). This is the model's primary headline
            welfare metric.
        dollar_shortfall: S(D), the discounted plain-dollar income
            shortfall between the two paths, integrated over the
            simulation horizon (present value, in plain dollars).
        ratio_at_end: y_immediate(H) / y_delayed(H), the income ratio
            between the two paths at the end of the simulation horizon.
            Central scenario: ~4.95x.
        annual_dollar_gap_at_end: the *flow* (not stock) dollar income gap
            at the very end of the horizon: population(H) times the
            per-capita income difference at time H. This is "how large is
            the annual income gap once the dust settles," as opposed to
            S(D), which is the accumulated present-value shortfall over
            the whole window.
        y_immediate_end: per-capita income at time H under the
            immediate-boost counterfactual.
        y_delayed_end: per-capita income at time H under the
            delayed-boost counterfactual.
        series_immediate: optional list of (t, y) pairs for the
            immediate-boost path, only populated if `keep_series=True`.
        series_delayed: optional list of (t, y) pairs for the
            delayed-boost path, only populated if `keep_series=True`.
    """

    welfare_gap: float
    dollar_shortfall: float
    ratio_at_end: float
    annual_dollar_gap_at_end: float
    y_immediate_end: float
    y_delayed_end: float
    series_immediate: Optional[list[tuple[float, float]]] = None
    series_delayed: Optional[list[tuple[float, float]]] = None


# ==========================================================================
# 6. THE SIMULATION
# ==========================================================================

def simulate(
    params: Params = CENTRAL_ASSUMPTIONS,
    D_override: Optional[float] = None,
    keep_series: bool = False,
    steps_per_year: int = 120,
) -> SimulationResult:
    """
    Run the core two-counterfactual simulation and return the income,
    dollar-shortfall, and welfare-gap results.

    WHAT IS BEING COMPARED
    -----------------------
    Both paths start from the SAME country, at the SAME starting income
    (`params.y0`), riding the SAME own baseline growth rate (`params.gP`).
    The only difference between them is *when* the AI-driven automation
    boost arrives:

      - "immediate" path:  receives growth boost b(t)       starting at t=0
      - "delayed" path:    receives growth boost b(t - D)    starting at t=D

    This is a deliberate modeling choice (see calculator.html and the
    step2_divergence_wedge.html widget caption): it isolates the pure
    effect of an adoption *delay*, holding the country's own growth
    fundamentals fixed, rather than comparing two different countries with
    two different baseline growth rates. If you want to compare frontier
    vs. follower directly (different baselines too), construct two
    separate `Params` (different `gP`/`g0`) and call `growth_rate_at`
    directly instead of using this function.

    INTEGRATION METHOD
    -------------------
    Midpoint (RK2-equivalent) Euler integration over `steps_per_year`
    steps per year (default 120, i.e. roughly weekly steps) over the
    horizon params.H. At each step of length dt:
      1. Evaluate each path's instantaneous growth rate at the step
         midpoint tm = t + dt/2.
      2. Use that midpoint growth rate to estimate each path's income
         at the midpoint (a half-step forward).
      3. Accumulate the welfare and dollar-shortfall integrals using the
         midpoint income values (higher accuracy than using the start- or
         end-of-step income).
      4. Advance each path a full step using its own midpoint growth
         rate.
    This mirrors the `simulate()` function in calculator.html
    exactly (same dt, same midpoint scheme, same accumulation order) so
    that this Python port reproduces the JS calculator's output to
    floating-point precision, not just approximately.

    Args:
        params: a `Params` instance (defaults to `CENTRAL_ASSUMPTIONS`).
        D_override: if given, use this adoption lag instead of
            `params.D` (handy for finite-difference "value of one faster
            year" comparisons without constructing a whole new Params).
        keep_series: if True, record the full (t, y) time series for both
            paths (useful for plotting); otherwise only end-of-horizon
            summary values are returned, which is much cheaper.
        steps_per_year: integration steps per year. 120 matches the
            calculator's default; increase for higher precision, decrease
            for speed (e.g. in a parameter sweep).

    Returns:
        A `SimulationResult` with the welfare gap, dollar shortfall,
        end-of-horizon income ratio, and end-of-horizon annual dollar gap.
    """
    p = params
    D = p.D if D_override is None else D_override

    dt = 1.0 / steps_per_year
    steps = round(p.H / dt)

    y_immediate = p.y0
    y_delayed = p.y0
    W = 0.0
    S = 0.0

    series_immediate: Optional[list[tuple[float, float]]] = [(0.0, p.y0)] if keep_series else None
    series_delayed: Optional[list[tuple[float, float]]] = [(0.0, p.y0)] if keep_series else None

    for i in range(steps):
        t = i * dt
        tm = t + dt / 2.0

        g_immediate = p.gP + growth_boost_at(tm, p.T, p.f_max, p.g0, p.gfull, p.dep)
        g_delayed = p.gP + growth_boost_at(tm - D, p.T, p.f_max, p.g0, p.gfull, p.dep)

        # Midpoint income estimates (half-step forward from t, using each
        # path's own midpoint growth rate).
        y_immediate_mid = y_immediate * math.exp(g_immediate * dt / 2.0)
        y_delayed_mid = y_delayed * math.exp(g_delayed * dt / 2.0)

        population_mid = p.N0 * math.exp(p.n * tm)

        # Welfare: log-utility gap, valued at V dollars per log-income
        # unit per person, discounted at rho.
        W += p.V * population_mid * math.log(y_immediate_mid / y_delayed_mid) * math.exp(-p.rho * tm) * dt

        # Dollar shortfall: plain income difference, discounted at r.
        S += population_mid * (y_immediate_mid - y_delayed_mid) * math.exp(-p.r * tm) * dt

        # Advance both paths a full step using their own midpoint growth rate.
        y_immediate *= math.exp(g_immediate * dt)
        y_delayed *= math.exp(g_delayed * dt)

        if keep_series and (i + 1) % max(1, steps_per_year // 4) == 0:
            t_next = (i + 1) * dt
            series_immediate.append((t_next, y_immediate))
            series_delayed.append((t_next, y_delayed))

    if keep_series:
        if series_immediate[-1][0] != p.H:
            series_immediate.append((p.H, y_immediate))
            series_delayed.append((p.H, y_delayed))

    population_end = p.N0 * math.exp(p.n * p.H)
    annual_dollar_gap_at_end = population_end * (y_immediate - y_delayed)

    return SimulationResult(
        welfare_gap=W,
        dollar_shortfall=S,
        ratio_at_end=y_immediate / y_delayed,
        annual_dollar_gap_at_end=annual_dollar_gap_at_end,
        y_immediate_end=y_immediate,
        y_delayed_end=y_delayed,
        series_immediate=series_immediate,
        series_delayed=series_delayed,
    )


def value_of_one_faster_year(params: Params = CENTRAL_ASSUMPTIONS) -> float:
    """
    "One year faster adoption" headline number: the reduction in the
    welfare gap W(D) from shaving exactly one year off the adoption lag D,
    holding everything else fixed.

    value = W(D) - W(D - 1)

    Returns 0.0 if params.D <= 0 (can't get any faster than immediate).

    This matches the "One year faster adoption" card in
    headline_results_panel.html (computed there as
    `r.W - sim(T, D-1, H).W`).
    """
    if params.D <= 0:
        return 0.0
    result_D = simulate(params)
    result_D_minus_1 = simulate(params.with_overrides(D=params.D - 1.0))
    return result_D.welfare_gap - result_D_minus_1.welfare_gap


def lives_equivalent(welfare_gap: float, params: Params = CENTRAL_ASSUMPTIONS) -> float:
    """
    Convert a CG$ welfare gap into a rough "lives-equivalent" count, using
    `params.cg_dollars_per_life` (central: CG$3.3 million/life, the
    order-of-magnitude GiveWell-implied value of a statistical life used
    elsewhere in Coefficient Giving's cost-effectiveness work).

    This is a unit conversion for intuition-building ONLY — it does not
    imply the welfare loss modeled here literally manifests as deaths.
    """
    return welfare_gap / params.cg_dollars_per_life


# ==========================================================================
# 7. HUMAN-READABLE FORMATTING (matches the calculator's `q()` helper)
# ==========================================================================

def format_dollars(x: float) -> str:
    """
    Format a dollar amount the way the calculator does: quadrillions get a
    'Q' suffix at two decimal places once the value is at least ~$0.995
    quadrillion; otherwise use whole trillions with a 'T' suffix.

    Examples:
        format_dollars(1.64e15) -> '$1.64Q'
        format_dollars(4.2e14)  -> '$420T'
    """
    if x >= 0.995e15:
        return f"${x / 1e15:.2f}Q"
    return f"${x / 1e12:.0f}T"


# ==========================================================================
# 8. SELF-CHECK / DEMO
# ==========================================================================

def _print_central_scenario_report() -> None:
    """
    Run the central scenario and print a report in the same units/format
    as the blog post and headline_results_panel.html, so this file can be
    used as a standalone sanity check that the Python port matches the
    JS/browser calculator.
    """
    p = CENTRAL_ASSUMPTIONS
    result = simulate(p)
    one_year_value = value_of_one_faster_year(p)
    lives = lives_equivalent(result.welfare_gap, p)

    print("Catch-up growth after AI — central scenario (T=15, D=10, H=25)")
    print("-" * 64)
    print(f"  Income ratio at window's end (immediate/delayed): {result.ratio_at_end:.2f}x")
    print(f"  Income shortfall S(D), present value:             {format_dollars(result.dollar_shortfall)}")
    print(f"  Welfare gap W(D):                                 CG{format_dollars(result.welfare_gap)}")
    print(f"  Lives-equivalent (W(D) / CG$3.3M):                {lives / 1e9:.1f} billion")
    print(f"  Value of one year faster adoption:                CG{format_dollars(one_year_value)}/yr")
    print()
    print("Expected (from the blog post / technical note):")
    print("  ratio ~ 4.95x | S(D) ~ $1.25Q | W(D) ~ CG$6.14Q | one-year value ~ CG$381T")
    print()

    # Machine-adoption-lag cross-check (Section 3.2 of the technical note):
    # a 10x less favorable machine-to-labor cost ratio, with machine costs
    # halving every 3 years, implies an adoption lag of about 10 years.
    implied_D = implied_adoption_lag(halving_years=3.0, cost_wedge=10.0)
    print(f"Adoption-lag cross-check: h=3y, wedge=10x => D = {implied_D:.1f} years (cf. central D=10)")


if __name__ == "__main__":
    _print_central_scenario_report()
