# Catch-up growth after AI

Code and materials behind "Catch-up growth after AI" — an analysis of how
much income gap a delay in AI-driven automation adoption could open up
between frontier and developing economies, and how to think about its
size in dollar and welfare terms.

This repo has three things in it: the interactive calculator and widgets
(as standalone HTML/JS, no build step needed), a documented Python port
of the same simulation engine for anyone who wants to inspect, audit, or
extend the model outside a browser, and the technical note that derives
and justifies the model.

## Contents

- **`calculator/calculator.html`** — the full interactive calculator.
  Every adjustable assumption in the model (takeoff length, adoption lag,
  baseline growth rates, discount rates, population, welfare weights,
  etc.) is exposed as a slider. Open it directly in any browser; no
  server or build step required.
- **`widgets/`** — five smaller standalone widgets, each embedded
  separately in the blog post to illustrate one piece of the model:
  - `step1_automation_to_growth.html` — automation share → frontier growth rate
  - `step2_divergence_wedge.html` — the two-country divergence wedge
  - `headline_results_panel.html` — the headline dollar/welfare results
  - `four_futures_panel.html` — four illustrative post-window scenarios
  - `lag_from_costs_widget.html` — the machine-cost-diffusion cross-check for D
  - These five share live parameters with each other in-browser (via
    `localStorage` + `BroadcastChannel`) so that changing a slider in one
    updates the others, but each also works completely standalone.
- **`python/model.py`** — a documented, dependency-free Python
  reference implementation of the same simulation engine (see below).
- **`python/test_model.py`** — regression tests that pin the central
  scenario to the exact numbers published in the blog post / technical
  note.
- **`docs/technical_note.pdf`** (and `.tex` source) — the full derivation:
  the task-based growth model, the automation S-curve, the adoption-lag
  microfoundation and its Comin–Mestieri-based calibration, and the
  dollar/welfare aggregation formulas.

## The Python model

`python/model.py` is a line-for-line port of the JavaScript engine in
`calculator/calculator.html` — same equations, same integration scheme,
same central assumptions — so it can be run, tested, and modified outside
a browser. It has no dependencies beyond the standard library.

Run it directly to print the central-scenario results and confirm they
match the published numbers:

```bash
cd python
python3 model.py
```

Expected output (central scenario: 15-year takeoff, 10-year adoption lag,
25-year horizon, 18%/yr full-automation growth benchmark):

```
Income ratio at window's end (immediate/delayed): 4.95x
Income shortfall S(D), present value:             $1.25Q
Welfare gap W(D):                                 CG$6.14Q
Value of one year faster adoption:                CG$381T/yr
```

Run the regression tests:

```bash
cd python
python3 -m pytest test_model.py -v   # if pytest is installed
# or, with no dependencies at all:
python3 test_model.py
```

To explore a different scenario, override any assumption on the central
`Params`:

```python
from model import CENTRAL_ASSUMPTIONS, simulate

# What if the takeoff were much faster (5 years) but the lag unchanged?
fast = CENTRAL_ASSUMPTIONS.with_overrides(T=5, D=10, H=15)
result = simulate(fast)
print(result.ratio_at_end, result.welfare_gap)
```

Every field of `Params` — takeoff length, adoption lag, growth rates,
discount rates, population, welfare weights — is documented in the
docstring in `model.py`, along with the reasoning behind each central
value and pointers to the relevant section of the technical note.

**Note on scope:** the model here is presented as a scenario-exploration
tool, not a point forecast — see the technical note and blog post for the
uncertainty around every input, especially the fully-automated growth
rate and the adoption lag.

## Related resources

- Technical note: `docs/technical_note.pdf`
- Interactive calculator: `calculator/calculator.html`

## License

MIT — see `LICENSE`. Feel free to reuse, adapt, or build on any of this;
attribution appreciated but not required.
