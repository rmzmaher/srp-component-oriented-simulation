# Sucker Rod Pump Simulation

A physics-based simulation of a sucker rod pump that runs in real time, builds live dynagraph cards, and computes industrial health KPIs — all from first principles.

```bash
uv sync
uv run python main.py
```

---

## What is a sucker rod pump?

A sucker rod pump is the most common way to lift oil from a well. A surface motor drives a walking beam up and down. That motion travels as mechanical force down a string of steel rods — sometimes 2000 m long — to a plunger at the bottom. On the upstroke the plunger lifts fluid. On the downstroke the barrel refills from the reservoir.

```mermaid
flowchart TD
    A["Surface Pumping Unit\nx(t) = 1.05 · sin(2π · 0.107 · t) m"]
    B["Rod Section 1\nc = 114,926 N/m · d = 5,458 N·s/m · m = 2,112 kg"]
    C["Rod Section 2\nc = 73,021 N/m · d = 3,468 N·s/m · m = 1,850 kg"]
    D["Plunger + Ball Valves\nlifts fluid on upstroke"]
    A -->|"polished rod"| B --> C --> D
```

The challenge: you can measure force and position at the **surface**, but the pump is thousands of metres underground. The simulation lets you reconstruct what is happening downhole from what you can measure at the wellhead.

---

## The model

The rod string is modelled as two elastic segments, each with mass, stiffness, and damping. The plunger carries a nonlinear valve force that switches when stroke direction changes.

### Components

| Component | Physics | Parameters |
|---|---|---|
| SpringDamper (s1) | Kelvin-Voigt rod section | c₁ = 114,926 N/m, d₁ = 5,458 N·s/m |
| Mass (m1) | Junction node between sections | m₁ = 2,112 kg |
| SpringDamper (s2) | Kelvin-Voigt rod section | c₂ = 73,021 N/m, d₂ = 3,468 N·s/m |
| Mass (m2) | Plunger | m₂ = 1,850 kg |

**Mass** (Euler-discretised Newton's 2nd law):

$$m\,a = f_1 + f_2, \qquad a = \frac{v - v_{\text{prev}}}{\Delta t}, \qquad v = \frac{x - x_{\text{prev}}}{\Delta t}$$

**SpringDamper** (Kelvin-Voigt):

$$f_2 = c\,(x_2 - x_1) + d\,\dot{x}_{\text{rel}}, \qquad f_1 = -f_2$$

**Valve force** — the key nonlinearity. The travelling valve opens on the upstroke (plunger carries the fluid column above it) and closes on the downstroke (fluid bypasses through the plunger):

$$F_{\text{plunger}}(v) = \begin{cases} (F_{S_1} + F_R)\,\tanh\!\left(\dfrac{|v|}{0.01}\right) & v > 0 \quad \text{(upstroke)} \\[6pt] F_{S_1}\,\tanh\!\left(\dfrac{|v|}{0.01}\right) & v \leq 0 \quad \text{(downstroke)} \end{cases}$$

where $F_R = -18{,}499\,\text{N}$ is the fluid column weight and $F_{S_1} = -16{,}193\,\text{N}$ is the rod string weight. The $\tanh$ gives a smooth, differentiable approximation of the valve snap — necessary for numerical stability.

### Solving

Equations are assembled symbolically with SymPy, solved once to produce closed-form expressions, then compiled to a NumPy lambda. Each animation frame calls that lambda — taking microseconds:

```mermaid
flowchart LR
    A["18 SymPy equations\nassembled at startup"] -->|"sym_solve() once\n~5 s"| B["Closed-form\nexpressions"]
    B -->|"lambdify()"| C["NumPy lambda\nf(known) → unknown"]
    C -->|"every 0.1 s"| D["Euler step\n← microseconds"]
```

---

## The dynagraph card

The dynagraph card — surface load plotted against surface position over one stroke — is the primary diagnostic tool in artificial lift. Its shape encodes the pump's health.

### Healthy pump

![Healthy dynagraph card](docs/images/dynacard_healthy.gif)

The wellhead card (blue) builds stroke by stroke into the characteristic parallelogram: high load on upstroke as the plunger lifts the fluid column, low load on downstroke when the travelling valve closes and only the rod weight acts. The plunger card (orange) is the downhole reconstruction.

| Region | What it means |
|---|---|
| Upper plateau height | Rod weight + fluid column ≈ 54 kN |
| Lower plateau height | Rod weight only ≈ 31 kN |
| Vertical gap | Fluid column weight ≈ 18.5 kN |
| Card area | Proportional to fluid production |



---

## Real-time dashboard

| Full dashboard | Schematic + dynacard close-up |
|:---:|:---:|
| ![Live simulation](docs/images/healthy_cycle.gif) | ![Schematic](docs/images/schematic.gif) |

The dashboard runs one Euler step per animation frame (100 ms interval):

- **Left, top** — pump schematic. Rod sections, junction coupling, barrel, plunger, and ball valves animate in real time. Plunger turns blue on upstroke, orange on downstroke. Travelling valve (TV) and standing valve (SV) switch colour — green when open, red when closed.
- **Left, bottom** — dynagraph card building stroke by stroke. Current cycle solid, previous cycle faded.
- **Right, top** — five sensor time-series scrolling at 200-point resolution.
- **Right, bottom** — six KPI cells, updated each complete stroke.

### Sensor panel

![Sensor panel](docs/images/sensor_panel.png)

| Signal | Source | Note |
|---|---|---|
| Surface Position | `s1.x1` | Driven input — pure sinusoid |
| Surface Load | `s1.f1 / 1000` | What a real load cell measures at wellhead |
| Plunger Position | `m2.x` | Phase-lagged — wave travel along rod |
| Plunger Load | `(-m2.f2 + FR) / 1000` | Inferred downhole — not directly measured |
| Plunger Velocity | `m2.v` | Sign determines valve state |

The phase lag between surface and plunger position reflects elastic wave propagation. A sudden change in that lag pattern is an early indicator of rod parting.

### KPI panel

![KPI panel](docs/images/kpi_panel.png)

Six diagnostics computed from one complete stroke cycle:

| KPI | Formula | Green | Yellow | Red |
|---|---|---|---|---|
| Peak Surface Load | max(wellhead load) | < 55 kN | 55–60 kN | > 60 kN |
| Min Surface Load | min(wellhead load) | > 25 kN | 15–25 kN | < 15 kN |
| Pump Fillage | (max−min plunger load) / 18.5 kN | > 80 % | 60–80 % | < 60 % |
| Fluid Pound | min d(plunger load)/dt | CLEAR | — | DETECTED |
| Stroke Efficiency | plunger travel / 2.10 m | > 90 % | 75–90 % | < 75 % |
| Valve Status | std / mean of upstroke load | NORMAL | CHECK | FAULT |

---

## Code structure

```
sucker_rod_pump/
├── components.py   — Mass, SpringDamper, Force (SymPy equations)
├── system.py       — equation assembly, symbolic solve, step()
├── solver.py       — Euler time loop
├── simulation.py   — physical parameters, run(), step_generator()
└── visualize.py    — real-time dashboard (FuncAnimation)
main.py             — two lines
```

Each component declares its own equations. The `System` class assembles them, solves them symbolically once, and compiles the result to a NumPy function. This approach mirrors how equation-based physical modelling tools work — components are reusable, and the solver never needs to know the internal structure of each element.

---

## Applications

**Condition monitoring** — simulate a library of fault signatures (fluid pound, gas interference, valve leak, rod parting) and match against field cards to classify pump health automatically.

**Downhole card reconstruction** — commercial tools (Weatherford RPC, Echometer) use exactly this rod-model approach to infer the plunger card from the surface card — the only downhole information available without intervention.

**Synthetic data for machine learning** — sweep physical parameters (inflow rate, gas fraction, spring stiffness) to generate thousands of labelled cards covering rare fault modes that appear infrequently in field data.

**Digital twin** — feed live SCADA surface load data as boundary conditions. When simulated and measured KPIs diverge, an anomaly has occurred.

---

## Dependencies

| Package | Role |
|---|---|
| sympy | Symbolic equation assembly and one-time closed-form solve |
| scipy | Static initial conditions via Levenberg-Marquardt |
| numpy | Fast per-frame evaluation via compiled lambda |
| matplotlib | Real-time FuncAnimation dashboard |
