# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: base
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Sensitivity analysis of a cooled CSTR
#
# **CHME 5137, homework after Lecture 15 (October 30, 2026).** In class we ran SALib on
# someone else's model, the electric-car battery. Here you run the whole workflow yourself,
# on a reactor.
#
# *Written for 2026 by Claude Code (Claude Opus 5.5) and checked by Prof. West.*
#
# ---
#
# A **continuous stirred-tank reactor (CSTR)** is a tank with liquid flowing in and out. A
# stirrer keeps the contents well mixed, so the outgoing liquid has the same temperature and
# composition as the liquid in the tank. Water flows through a separate jacket around the tank
# and exchanges heat with it. At **steady state**, the temperature and composition stay constant
# while liquid continues to flow.
#
# The feed contains A, which can turn into B and back again ($\mathrm{A} \rightleftharpoons
# \mathrm{B}$). The forward reaction releases heat, so we call it **exothermic**. The model
# returns the reactor temperature $T$ in kelvin and the **conversion** $X$, the fraction of the
# incoming A consumed. For example, $X=0.70$ means 70% of the A entering the tank is consumed.
#
# - **Kinetics** tells us how fast the reaction proceeds. At low temperatures, little A reacts
#   in the time the liquid spends in the tank (its *residence time*).
# - **Equilibrium** tells us how far the reaction can go at a given temperature. Warming the
#   reactor speeds up the approach to equilibrium, but higher temperatures favor A over B for
#   this exothermic reaction, lowering the equilibrium conversion.
#
# The model is provided. Start with the function's **Arguments** and **Returns** and the input
# table below. The code comments explain how the model calculates conversion at each trial
# temperature and finds where the heat entering and leaving the tank balances. The coolant
# temperature `T_cool` is an input. The reactor temperature $T$ is an output that also depends
# on the heat from the reaction, the feed temperature and the rate of heat transfer through the
# jacket. Assume the reactor contents never boil at the temperatures considered. The jacket
# contains water at atmospheric pressure.
#
# ### How to work
#
# - **Use SALib 1.6.** The first code cell prints the installed version. See the repository
#   README or the top of the Lecture 15 notebook for installation help.
# - **Use the Lecture 15 examples.** The Morris and Sobol sections show how to sample inputs,
#   run the model, and analyze the outputs in SALib.
# - **Use `seed=2026`** wherever SALib takes a seed, so that your numbers can be compared with
#   other people's.
# - **Commit as you go.** After each numbered task, commit the `.ipynb` and its paired `.py`
#   together and push. Before your final commit, use **Restart & Run All** and check the results.
# - **Answer the questions in words**, in the markdown cells marked *Answer*. A sentence or
#   two each.

# %%
# %pip install "SALib==1.6.0" jupytext

# %%
from importlib.metadata import version
import time
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['figure.figsize'] = [5, 3]
print('SALib', version('SALib'))

# %% [markdown]
# ## The model

# %%
R = 8.314  # gas constant, J/mol/K


def cstr_steady_state(log10_A=9.1, Ea=80e3, dH=-60e3, dS=-146.0,
                      tau=600.0, T_feed=310.0, T_cool=365.0,
                      U=500.0, area=6.0, C_feed=3000.0,
                      rho_cp=1.7e6, W_stir=1000.0):
    """
    Steady state of a jacketed CSTR running the reversible, exothermic,
    first-order liquid-phase reaction A <=> B.

    Arguments, all in SI units:
        log10_A  log10 of the forward pre-exponential factor (A in 1/s)
        Ea       forward activation energy, J/mol
        dH       enthalpy of reaction, J/mol (negative: exothermic)
        dS       entropy of reaction, J/mol/K
        tau      residence time V/q, s
        T_feed   feed temperature, K
        T_cool   coolant temperature in the jacket, K (the jacket is well mixed)
        U        overall heat-transfer coefficient, W/m2/K
        area     heat-transfer area of the jacket, m2
        C_feed   concentration of A in the feed, mol/m3 (no B in the feed)
        rho_cp   volumetric heat capacity of the liquid, J/m3/K
        W_stir   power the stirrer puts into the liquid, W

    Returns:
        X        conversion of A, between 0 and 1
        T        reactor temperature, K
    """
    V = 1.0          # reactor volume, m3
    q = V / tau      # volumetric flow rate, m3/s

    # We don't know the reactor temperature yet, so try every temperature
    # from 250 K to 700 K, in steps of 0.1 K, all at once (NumPy arrays).
    T = np.linspace(250.0, 700.0, 4501)

    # Kinetics: the forward rate constant, from Arrhenius.
    k_f = 10**log10_A * np.exp(-Ea / (R * T))
    # Thermodynamics: K = k_f / k_r, and -RT ln K = dG = dH - T dS.
    K = np.exp(dS / R - dH / (R * T))
    k_r = k_f / K

    # Mole balance on A at steady state, in = out + reacted:
    #     q C_feed = q C_A + V (k_f C_A - k_r C_B),
    # with C_A = C_feed (1 - X) and C_B = C_feed X. Solved for X:
    X = k_f * tau / (1 + (k_f + k_r) * tau)

    # Energy balance at steady state, in watts. The reaction and stirrer add heat.
    # The feed and jacket terms remove heat when they are cooler than the reactor.
    # A warmer jacket adds heat (the U * area term is then negative).
    heat_released = -dH * q * C_feed * X + W_stir
    heat_removed = q * rho_cp * (T - T_feed) + U * area * (T - T_cool)
    imbalance = heat_released - heat_removed

    # A steady state is a temperature where the imbalance is zero. There can be
    # more than one (ignition and extinction). Take the lowest: it's the one the
    # reactor settles at when it's started up cold.
    crossings = np.nonzero(np.diff(np.sign(imbalance)))[0]
    i = crossings[0]
    # Interpolate between the grid points either side of that crossing.
    fraction = imbalance[i] / (imbalance[i] - imbalance[i + 1])
    T_ss = T[i] + fraction * (T[i + 1] - T[i])
    X_ss = X[i] + fraction * (X[i + 1] - X[i])
    return X_ss, T_ss


# %% [markdown]
# The **base case** is one reference set of inputs. The ranges describe where you will explore
# the model. Some describe settings or designs you can choose and conditions that can change.
# Others describe how uncertain you are about a property. For Sobol analysis here, the inputs
# vary independently and equal-width intervals within each range are equally likely. For
# `log10_A` this uniform distribution is on the log scale. The rankings depend on these choices.
#
# | Input | Base | Range | Why that range |
# |---|---|---|---|
# | `log10_A` | 9.1 | 8.8 – 9.4 | *task 1(c)* |
# | `Ea` (kJ/mol) | 80 | 78 – 82 | Fitted from rate data, ± 2 kJ/mol |
# | `dH` (kJ/mol) | −60 | −65 – −55 | Heat-of-reaction measurements, ± 5 kJ/mol |
# | `dS` (J/mol/K) | −146 | −153 – −139 | Estimate based on molecular structure |
# | `tau` (s) | 600 | 300 – 1000 | The flow rate the pumps can deliver |
# | `T_feed` (K) | 310 | 290 – 330 | The feed tank is outdoors: winter to summer |
# | `T_cool` (K) | 365 | 320 – 373 | *task 1(c)* |
# | `U` (W/m²/K) | 500 | 300 – 700 | Heat-transfer estimate, ± 40% |
# | `area` (m²) | 6 | 4 – 8 | A design choice: the jacket size |
# | `C_feed` (mol/m³) | 3000 | 2500 – 3500 | The feed specification |
# | `rho_cp` (MJ/m³/K) | 1.7 | 1.6 – 1.8 | The solvent's density × heat capacity |
# | `W_stir` (kW) | 1 | 0.5 – 2 | The stirrer motor |
#
# `base` is a Python dictionary that maps each input name to its reference value. SALib's
# `problem` dictionary lists the input names and their bounds in the same order. In the code,
# use J/mol, J/m³/K and W for the quantities listed in kJ/mol, MJ/m³/K and kW in the table.

# %%
problem = {
    'num_vars': 12,
    'names': ['log10_A', 'Ea', 'dH', 'dS', 'tau', 'T_feed', 'T_cool',
              'U', 'area', 'C_feed', 'rho_cp', 'W_stir'],
    'bounds': [[8.8, 9.4],         # log10_A: see task 1(c)
               [78e3, 82e3],       # Ea, J/mol
               [-65e3, -55e3],     # dH, J/mol
               [-153.0, -139.0],   # dS, J/mol/K
               [300.0, 1000.0],    # tau, s
               [290.0, 330.0],     # T_feed, K
               [320.0, 373.0],     # T_cool, K: see task 1(c)
               [300.0, 700.0],     # U, W/m2/K
               [4.0, 8.0],         # area, m2
               [2500.0, 3500.0],   # C_feed, mol/m3
               [1.6e6, 1.8e6],     # rho_cp, J/m3/K
               [500.0, 2000.0]],   # W_stir, W
}
base = dict(log10_A=9.1, Ea=80e3, dH=-60e3, dS=-146.0, tau=600.0, T_feed=310.0,
            T_cool=365.0, U=500.0, area=6.0, C_feed=3000.0, rho_cp=1.7e6, W_stir=1000.0)

# %% [markdown]
# ## Task 1. The base case, one input at a time
#
# **(a) Worked example.** Run the model with the reference inputs. `**base` passes the values
# by name, as if you had written `log10_A=9.1, Ea=80000, ...` inside the function call. The
# function returns two numbers. The assignment below stores the conversion in `X0` and the
# reactor temperature in `T0`.

# %%
X0, T0 = cstr_steady_state(**base)
print(f'Base case: X = {X0:.3f}, T = {T0:.1f} K')

# %% [markdown]
# **(b)** Vary the coolant temperature from 320 to 400 K in 1 K steps, with everything else
# at its base value. For each temperature, copy `base` and change `T_cool` in the copy.
# For example, `dict(base, T_cool=340)` makes a copy with a coolant temperature of 340 K.
#
# Plot both conversion and reactor temperature against `T_cool`. Mark 373 K, approximately
# the boiling point of water at atmospheric pressure. Label the region above 373 K as **model
# extrapolation**. The equations there still return numbers for liquid coolant, even though water
# would boil. Which coolant temperature at or below 373 K gives the highest conversion? Why does
# the conversion rise and then fall?

# %%
T_cool_values = np.arange(320, 401, 1)

X_values = []
T_values = []

for T_cool in T_cool_values:
    inputs = dict(base, T_cool=T_cool)
    X, T = cstr_steady_state(**inputs)
    X_values.append(X)
    T_values.append(T)

X_values = np.array(X_values)
T_values = np.array(T_values)

valid = T_cool_values <= 373
valid_indices = np.where(valid)[0]
best_index = valid_indices[np.argmax(X_values[valid])]

optimal_T = T_cool_values[best_index]
optimal_X = X_values[best_index]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(T_cool_values, X_values)
axes[0].axvline(373, color='red', linestyle='--')
axes[0].axvspan(373, 400, alpha=0.15, color='red',
                label='Model extrapolation')
axes[0].scatter(optimal_T, optimal_X, color='black',
                label='Maximum conversion')
axes[0].set_xlabel('Coolant temperature (K)')
axes[0].set_ylabel('Conversion')
axes[0].set_title('Conversion vs coolant temperature')
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(T_cool_values, T_values)
axes[1].axvline(373, color='red', linestyle='--')
axes[1].axvspan(373, 400, alpha=0.15, color='red',
                label='Model extrapolation')
axes[1].set_xlabel('Coolant temperature (K)')
axes[1].set_ylabel('Reactor temperature (K)')
axes[1].set_title('Reactor temperature vs coolant temperature')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()

print(f'Optimal coolant temperature = {optimal_T} K')
print(f'Maximum conversion = {optimal_X:.4f}')

# %% [markdown]
# **Answer:**

# %% [markdown]
#
#
# The highest conversion within the physical coolant
# temperature range occurs at 367 K, with a conversion
# of approximately 73.18%. Initially, increasing the
# temperature improves the reaction kinetics, but at
# higher temperatures the equilibrium shifts toward
# the reactant because the reaction is exothermic.

# %% [markdown]
# **(c)** The available cooling water can be as cold as 320 K. Explain why the upper end of
# the `T_cool` range is a physical limit for this model. For `log10_A`, by what factor do you
# multiply or divide $A$ when `log10_A` moves by 0.3 from its base value? Why is a log scale a
# convenient way to express that uncertainty?

# %% [markdown]
# **Answer:**
# The upper limit of 373 K corresponds approximately
# to the boiling point of water at atmospheric pressure.
# Above this temperature, the liquid coolant assumption
# is no longer valid.
#
# A change of ±0.3 in log10_A corresponds to multiplying
# or dividing A by 10^0.3, which is approximately 2.
# The logarithmic scale is convenient because it
# represents multiplicative uncertainty symmetrically.

# %% [markdown]
# ## Task 2. Running the model on a sample, and local sensitivities
#
# **(a)** SALib gives us a two-dimensional array. Each row is a set of inputs for one model run.
# Its columns follow the order in `problem['names']`, which matches the order of the model's
# arguments. In the example below, `*first_row` passes those values to the model in that order.
# The model uses a temperature array internally to solve for one reactor temperature for that
# row. In the vehicle-to-grid example from class, the model could evaluate all rows at once.
#
# Complete `run_model(sample)`. Loop over the rows and collect the results into two NumPy
# arrays, one for conversion and one for reactor temperature. Keep the outputs in the same
# order as the input rows so you can pass them to SALib later. Test with `test_sample[:5]` and
# check that you get five values in each array and that the first pair matches the example.
# Time the first 1000 rows using `time.perf_counter()` before and after the call. Use the elapsed
# time to estimate how long 10 000 and 100 000 runs would take. Report those estimates and
# explain how you got them in your answer.

# %%
from SALib.sample import sobol as sobol_sample

test_sample = sobol_sample.sample(problem, 128, calc_second_order=False, seed=2026)
first_row = test_sample[0]
X_first, T_first = cstr_steady_state(*first_row)
print(f'First row: X = {X_first:.3f}, T = {T_first:.1f} K')


# %%
def run_model(sample):
    conversions = []
    temperatures = []

    for row in sample:
        X, T = cstr_steady_state(*row)
        conversions.append(X)
        temperatures.append(T)

    return np.array(conversions), np.array(temperatures)


# Test the first five rows
X_test, T_test = run_model(test_sample[:5])

print("Conversions:", X_test)
print("Temperatures:", T_test)

assert len(X_test) == 5
assert len(T_test) == 5
assert np.isclose(X_test[0], X_first)
assert np.isclose(T_test[0], T_first)

# Time the first 1000 runs
start = time.perf_counter()

X_1000, T_1000 = run_model(test_sample[:1000])

elapsed = time.perf_counter() - start

print(f"1000 runs: {elapsed:.4f} seconds")
print(f"10000 runs: {elapsed * 10:.4f} seconds")
print(f"100000 runs: {elapsed * 100:.4f} seconds")

# %% [markdown]
# **Answer:**
# The function returned five conversion and reactor
# temperature values, with the first pair matching
# the worked example. The time for 1,000 runs was
# 0.0868 seconds. Assuming linear scaling, the estimated
# times for 10,000 and 100,000 runs are 0.8676 and
# 8.6761 seconds, respectively.

# %% [markdown]
# **(b) Local sensitivity.** At the base case, compute the normalised local sensitivity
# $$S_i^\mathrm{local} = \frac{\partial \ln X}{\partial \ln |p_i|}
# \approx \frac{\ln X(p_i(1+\delta)) - \ln X(p_i(1-\delta))}{2\delta}$$
# of the conversion to each input $p_i$. Use $\delta = 0.01$. For each input, make two copies
# of `base`. Multiply that input by 1.01 in one copy and by 0.99 in the other. Run the model with
# each copy and use the two conversions in the formula. For negative inputs such as `dH` and
# `dS`, multiplying by 1.01 makes the value more negative. The sign stays fixed, so the
# derivative is with respect to the log of the input's magnitude.
#
# A sensitivity of +2 means that increasing the magnitude of the input by 1% increases $X$ by
# about 2% near the base case. For `log10_A`, apply the change to the input `log10_A` itself.
# A 1% increase there multiplies $A$ by about 1.23 at the base case.
#
# Print a table sorted by the absolute size of the sensitivities. Which inputs matter most by
# this measure? What does it say about `T_cool`?

# %%
delta = 0.01
local_sensitivity = {}

for name in problem['names']:
    inputs_plus = base.copy()
    inputs_minus = base.copy()

    inputs_plus[name] *= (1 + delta)
    inputs_minus[name] *= (1 - delta)

    X_plus, _ = cstr_steady_state(**inputs_plus)
    X_minus, _ = cstr_steady_state(**inputs_minus)

    sensitivity = (np.log(X_plus) - np.log(X_minus)) / (2 * delta)

    local_sensitivity[name] = sensitivity

local_rank = sorted(
    local_sensitivity,
    key=lambda name: abs(local_sensitivity[name]),
    reverse=True
)

print(f'{"Input":<15} {"Local sensitivity":>20}')
print("-" * 36)

for name in local_rank:
    print(f'{name:<15} {local_sensitivity[name]:>20.4f}')

# %% [markdown]
# **Answer:**
# Activation energy has the highest absolute local sensitivity
# (-3.5289), followed by dH, log10_A and dS, indicating that
# kinetic and thermodynamic parameters strongly influence conversion.
#
# The coolant temperature has a relatively small positive
# sensitivity of 0.2575 because the base case is close to
# the maximum conversion temperature.

# %% [markdown]
# ## Task 3. Morris screening
#
# Morris screens inputs by taking one-input-at-a-time steps from different starting points.
# Each route through the input grid is called a *trajectory*. Use 100 trajectories, 4 levels
# and `seed=2026`. Count the rows of your sample to find the number of model runs. Use
# `run_model` and pass the conversions to the Morris analyzer.
#
# Print μ (average signed effect), μ\* (average absolute effect) and σ (spread of the effects)
# for each input. Make the two Morris plots (`horizontal_bar_plot` and `covariance_plot`). See
# the Morris section of Lecture 15 for the plotting calls.
#
# Which inputs rank highest by μ\*, and which are candidates for fixing? Which have σ larger
# than μ\*, and what does that suggest about how their effects vary across the input ranges?

# %%
from SALib.sample import morris as morris_sample
from SALib.analyze import morris as morris_analyze
from SALib.plotting import morris as morris_plot

morris_X = morris_sample.sample(
    problem,
    N=100,
    num_levels=4,
    seed=2026
)

print("Number of model runs:", len(morris_X))

# Evaluate the model
morris_Y, morris_T = run_model(morris_X)

# Morris sensitivity analysis
Mi = morris_analyze.analyze(
    problem,
    morris_X,
    morris_Y,
    num_levels=4,
    seed=2026
)

# Rank inputs by mu_star
morris_order = np.argsort(Mi['mu_star'])[::-1]

print(f'{"Input":<15} {"mu":>12} {"mu*":>12} {"sigma":>12}')
print("-" * 51)

for i in morris_order:
    print(
        f'{problem["names"][i]:<15}'
        f'{Mi["mu"][i]:>12.4f}'
        f'{Mi["mu_star"][i]:>12.4f}'
        f'{Mi["sigma"][i]:>12.4f}'
    )

# Morris plots
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

morris_plot.horizontal_bar_plot(axes[0], Mi)
morris_plot.covariance_plot(axes[1], Mi)

plt.tight_layout()
plt.show()

# Identify inputs with large variation
print("Inputs with sigma greater than mu*:")

for i, name in enumerate(problem['names']):
    if Mi['sigma'][i] > Mi['mu_star'][i]:
        print(name)

# %% [markdown]
# **Answer:**
# T_cool and T_feed have the highest mu_star values,
# followed by Ea and log10_A. W_stir, rho_cp and area
# have the lowest values and are potential candidates
# for factor fixing.
#
# All 12 inputs have sigma greater than mu_star,
# indicating that their effects vary across the input
# ranges due to nonlinear behavior or interactions
# with other parameters.

# %% [markdown]
# ## Task 4. Sobol indices
#
# **(a)** Sobol indices describe how much of the variation in conversion is associated with
# each input. $S_1$ measures the contribution of one input alone. $S_T$ adds that contribution
# and every interaction involving the input. $S_2$ measures the contribution of a pair beyond
# the two inputs' individual effects.
#
# Use $N = 1024$ (the base sample size), `calc_second_order=True` for both sampling and
# analysis, and `seed=2026`. Save the sample as `sobol_X` and the two model outputs as
# `sobol_Y` (conversion) and `sobol_T` (reactor temperature) for reuse. How many rows are in
# the sample? Print $S_1$ and $S_T$ for each input, largest $S_T$ first. Report the approximate
# 95% interval as $S_T$ ± `ST_conf`. SALib returns the half-width in `ST_conf`.

# %%
from SALib.analyze import sobol as sobol_analyze

# Generate Sobol sample
sobol_X = sobol_sample.sample(
    problem,
    N=1024,
    calc_second_order=True,
    seed=2026
)

print("Number of model runs:", len(sobol_X))

# Run the model
sobol_Y, sobol_T = run_model(sobol_X)

# Calculate Sobol indices
Si = sobol_analyze.analyze(
    problem,
    sobol_Y,
    calc_second_order=True,
    seed=2026
)

# Sort by total-order sensitivity
sobol_order = np.argsort(Si['ST'])[::-1]

print(f'{"Input":<15} {"S1":>10} {"ST":>10} {"ST_conf":>12}')
print("-" * 49)

for i in sobol_order:
    print(
        f'{problem["names"][i]:<15}'
        f'{Si["S1"][i]:>10.4f}'
        f'{Si["ST"][i]:>10.4f}'
        f'{Si["ST_conf"][i]:>12.4f}'
    )

# %% [markdown]
# **(b)** Answer in words:
#
# 1. Rank the inputs by $S_T$. Does it agree with the Morris ranking from task 3? Morris used
#    far fewer runs: was it good enough to tell you which inputs matter?
# 2. Which input has the biggest gap between $S_T$ and $S_1$? What does that gap mean?
# 3. Compare with your local sensitivities from task 2(b). Pick the input where local and
#    global disagree most, and explain why. (Look back at your plot from task 1(b).)
# 4. Find the largest estimated second-order index above the diagonal in `Si['S2']`. Use the
#    corresponding entry in `Si['S2_conf']` as the ± half-width. Does the interval include zero?
#    What physical reason could make those two inputs interact?

# %%

print("Morris ranking:")
print([problem['names'][i] for i in morris_order])

print("\nSobol ranking:")
print([problem['names'][i] for i in sobol_order])

# Largest gap between ST and S1
gaps = Si['ST'] - Si['S1']
gap_index = np.argmax(gaps)

print("\nLargest ST - S1 gap:")
print(problem['names'][gap_index])
print(f"Gap = {gaps[gap_index]:.4f}")

# Compare local and global rankings
print("\nLocal ranking:", local_rank)

print("\nInput          Local rank    Global rank")

for name in problem['names']:
    i = problem['names'].index(name)
    local_position = local_rank.index(name) + 1
    global_position = list(sobol_order).index(i) + 1

    print(f"{name:<15}{local_position:<14}{global_position}")

# Find the largest second-order interaction
upper_i, upper_j = np.triu_indices(
    problem['num_vars'], k=1
)

pair_index = np.nanargmax(
    Si['S2'][upper_i, upper_j]
)

i = upper_i[pair_index]
j = upper_j[pair_index]

S2_max = Si['S2'][i, j]
S2_conf = Si['S2_conf'][i, j]

lower = S2_max - S2_conf
upper = S2_max + S2_conf

print("\nLargest second-order interaction:")
print(problem['names'][i], "and", problem['names'][j])

print(f"S2 = {S2_max:.4f} ± {S2_conf:.4f}")
print(f"95% interval: [{lower:.4f}, {upper:.4f}]")
print("Includes zero:", lower <= 0 <= upper)

# %% [markdown]
# **Answer:**
#
# 1. The Sobol total-order ranking is T_cool, T_feed,
#    Ea, log10_A, tau, dH, C_feed, U, area, dS,
#    rho_cp and W_stir. Morris identifies the same top
#    six inputs using only 1,300 model runs compared
#    to 26,624 for Sobol, making it effective for screening.
#
# 2. T_cool has the largest difference between ST and S1,
#    with a gap of 0.2171. This indicates that interactions
#    with other inputs contribute significantly to its
#    overall influence on conversion.
#
# 3. dS shows the largest ranking difference, moving from
#    fourth locally to tenth globally. T_cool also shows
#    an important disagreement, moving from fifth locally
#    to first globally because the base case is near the
#    conversion maximum, while conversion varies
#    significantly over the full coolant temperature range.
#
# 4. The largest estimated second-order interaction is
#    between dH and tau, with S2 = 0.0268 +/- 0.0339.
#    The approximate 95% confidence interval is
#    [-0.0071, 0.0607], which includes zero. Therefore,
#    the interaction is not clearly distinguishable from
#    zero. Physically, reaction enthalpy affects heat
#    generation, while residence time affects conversion
#    and the reactor energy balance.
#

# %% [markdown]
# ## Task 5. Can we fix the least influential inputs?
#
# Factor fixing means holding some inputs at a constant value to reduce the number you have to
# vary. Choose the inputs with estimated $S_T < 0.03$ using the unrounded values. Fix them at
# their base values, then check how closely the predictions agree.
#
# 1. Take your Sobol sample from task 4, set the fixed columns to their base values, and run
#    the model again on the same rows. (Copy the array first: `reduced = sobol_X.copy()`.)
# 2. Plot the reduced model's conversion against the full model's, one point per row, with
#    the line $y = x$.
# 3. Use the formula below to compute the **agreement score** for the paired predictions.
#    $1 - \sum (X_\mathrm{full} - X_\mathrm{reduced})^2 / \sum (X_\mathrm{full} - \bar X_\mathrm{full})^2$.
#    The score is 1 for exact agreement and 0 if the squared error equals that of predicting
#    the full-model mean for every row. Compare it with $1 - \sum S_T$ of the inputs you fixed.
#    Treat that number as a rough check. For example, a single interaction between two fixed
#    inputs contributes to both of their total indices.
# 4. Find the largest absolute difference between the two predictions for any row. Report both
#    conversions for that row. Given the plot and this difference, when would you trust the
#    reduced model?

# %%
# Identify the least influential inputs
fixed_indices = np.where(Si['ST'] < 0.03)[0]

fixed_names = [problem['names'][i] for i in fixed_indices]

print("Fixed inputs:", fixed_names)

# Copy the original Sobol sample
reduced = sobol_X.copy()

# Fix selected inputs at their base values
for i in fixed_indices:
    name = problem['names'][i]
    reduced[:, i] = base[name]

# Run the reduced model
reduced_Y, reduced_T = run_model(reduced)

# Plot full vs reduced model conversion
plt.figure(figsize=(6, 6))

plt.scatter(sobol_Y, reduced_Y, alpha=0.2, s=8,
            label='Model predictions')

plt.plot([0, 1], [0, 1], 'r--', label='y = x')

plt.xlabel('Full model conversion')
plt.ylabel('Reduced model conversion')
plt.title('Full vs reduced model')
plt.legend()
plt.grid(alpha=0.3)
plt.axis('equal')
plt.show()

# Calculate agreement score
agreement = 1 - (
    np.sum((sobol_Y - reduced_Y)**2) /
    np.sum((sobol_Y - np.mean(sobol_Y))**2)
)

approx_agreement = 1 - np.sum(Si['ST'][fixed_indices])

# Find the largest absolute difference
differences = np.abs(sobol_Y - reduced_Y)
worst_index = np.argmax(differences)

print(f"Agreement score = {agreement:.4f}")
print(f"Approximate agreement = {approx_agreement:.4f}")
print(f"Largest difference = {differences[worst_index]:.4f}")
print(f"Full conversion = {sobol_Y[worst_index]:.4f}")
print(f"Reduced conversion = {reduced_Y[worst_index]:.4f}")

# %% [markdown]
# **Answer:**
# The inputs U, area, dS, rho_cp and W_stir were fixed
# at their base values because their total Sobol indices
# were below 0.03.
#
# The agreement score is 0.9172, which is close to the
# approximate agreement of 0.9099. However, the largest
# absolute difference is 0.7934, where the full model
# predicts a conversion of 0.0333 and the reduced model
# predicts 0.8267.
#
# I would trust the reduced model for general trends and
# preliminary analysis, but not for accurate predictions
# at individual operating conditions, particularly near
# reactor ignition or transitions between steady states.
#

# %% [markdown]
# ## Task 6. What should you measure better? It depends how you run the reactor
#
# You've designed the reactor and are considering three coolant temperatures. At each setting,
# the six uncertain properties are `log10_A`, `Ea`, `dH`, `dS`, `U` and `rho_cp`. You have money
# for one set of measurements.
#
# **(a)** Make a new `problem` with those six inputs and their original ranges. Generate one
# Sobol sample with $N = 1024$ and `seed=2026`. Set `calc_second_order=False` in both sampling
# and analysis. Run the same sample at 325 K, 350 K and 373 K (the model's near-boiling limit).
# At each temperature, vary the six sampled inputs and keep the remaining inputs at their base
# values. Print a table of total Sobol indices for conversion with one row per input and one
# column per coolant temperature.
#
# Each sample row now holds only six of the model's twelve inputs. For each run start with a
# fresh `inputs = base.copy()`, then set `inputs['T_cool']` to the chosen temperature. Match
# the six names with the six values in the row, update `inputs`, and pass `**inputs` to the model.
# Keep the conversion for Sobol analysis.

# %%
uncertain_names = [
    'log10_A', 'Ea', 'dH', 'dS', 'U', 'rho_cp'
]

# Define the six uncertain inputs
problem6 = {
    'num_vars': len(uncertain_names),
    'names': uncertain_names,
    'bounds': [
        problem['bounds'][problem['names'].index(name)]
        for name in uncertain_names
    ]
}

# Generate Sobol sample
sample6 = sobol_sample.sample(
    problem6,
    N=1024,
    calc_second_order=False,
    seed=2026
)

coolant_settings = [325, 350, 373]

ST_results = np.zeros(
    (len(uncertain_names), len(coolant_settings))
)

# Evaluate each coolant temperature
for j, coolant in enumerate(coolant_settings):

    conversions = []

    for row in sample6:
        inputs = base.copy()
        inputs['T_cool'] = coolant
        inputs.update(dict(zip(uncertain_names, row)))

        X, _ = cstr_steady_state(**inputs)
        conversions.append(X)

    conversions = np.array(conversions)

    Si6 = sobol_analyze.analyze(
        problem6,
        conversions,
        calc_second_order=False,
        seed=2026
    )

    ST_results[:, j] = Si6['ST']

# Print total Sobol indices
print(f'{"Input":<15} {"325 K":>12} {"350 K":>12} {"373 K":>12}')
print("-" * 54)

for i, name in enumerate(uncertain_names):
    print(
        f'{name:<15}'
        f'{ST_results[i, 0]:>12.4f}'
        f'{ST_results[i, 1]:>12.4f}'
        f'{ST_results[i, 2]:>12.4f}'
    )

# Identify measurement priorities
print("\nMeasurement priorities:")

for j, coolant in enumerate(coolant_settings):
    highest = np.argmax(ST_results[:, j])
    print(f"{coolant} K: {uncertain_names[highest]}")

print("Lowest average priority:",
      uncertain_names[np.argmin(np.mean(ST_results, axis=1))])

# Conversion loss at 10 K below optimum
lower_coolant = optimal_T - 10

lower_X, _ = cstr_steady_state(
    **dict(base, T_cool=lower_coolant)
)

conversion_loss = (optimal_X - lower_X) * 100

print(f"\nOptimal coolant temperature: {optimal_T} K")
print(f"Lower coolant temperature: {lower_coolant} K")
print(f"Original conversion: {optimal_X:.4f}")
print(f"Lower conversion: {lower_X:.4f}")
print(f"Conversion loss: {conversion_loss:.4f} percentage points")

# %% [markdown]
# **(b)** Which property would you prioritize for measurement with cold coolant? With coolant
# near boiling? Explain the change using kinetics and equilibrium. Which property would you
# give the lowest measurement priority across these three settings?

# %% [markdown]
# **Answer:**
#
# At 325 K, I would prioritize activation energy (Ea),
# which has a total Sobol index of 0.6403, because
# reaction kinetics dominate at lower temperatures.
# At 373 K, I would prioritize reaction enthalpy (dH),
# with an index of 0.6020, because thermodynamic
# equilibrium becomes more important at higher temperatures.
#
# The volumetric heat capacity (rho_cp) has the lowest
# average sensitivity across the three temperatures
# and should receive the lowest measurement priority.

# %% [markdown]
# **(c)** Would you run the reactor at the coolant temperature that gave the highest conversion
# in Task 1? Give two reasons for caution, including a physical effect the model leaves out.
# Use your sweep to estimate how many percentage points of conversion you'd lose by lowering
# the coolant temperature 10 K from that optimum.

# %% [markdown]
# **Answer:**
#
# I would not necessarily operate at the optimal coolant
# temperature of 367 K because it is close to the boiling
# point of water, and the model does not account for
# boiling or two-phase heat transfer. Additionally,
# uncertainty in the model parameters could shift the
# optimal operating temperature.
#
# Reducing the coolant temperature by 10 K to 357 K
# decreases conversion from 73.18% to 71.88%, resulting
# in a loss of 1.3041 percentage points. This relatively
# small loss may be acceptable to provide a larger
# operating margin below the coolant boiling point.

# %% [markdown]
# ---
#
# ### Stretch (optional)
#
# - **Scatter plots.** Plot $X$ against each input for the Sobol sample, as in class. Which
#   inputs show a clear trend? Can you see `T_cool`'s optimum?
# - **Reactor temperature.** Repeat task 4 for the reactor temperature (`sobol_T`) instead of
#   the conversion. Which inputs control the temperature, and how is that different?
# - **Convergence.** Repeat task 4(a) with $N$ = 128, 256 and 512. How much do the $S_T$ values
#   and their intervals change? What $N$ would you have been happy with?
# - **More than one steady state.** The model takes the lowest steady state when there's more than
#   one. For how many rows of your Sobol sample is there more than one? Where in the input space
#   are they? How does that help explain the largest difference you found in task 5?
