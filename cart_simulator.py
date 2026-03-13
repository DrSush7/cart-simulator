import streamlit as st
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import time

st.title("CAR-T Therapy Simulator")

# -----------------------------
# Sidebar parameters
# -----------------------------

st.sidebar.header("Model Parameters")

g = st.sidebar.slider("Tumour growth rate (g)", 0.0, 1.0, 0.35)
k = st.sidebar.slider("CAR-T kill rate (k)", 0.0, 0.1, 0.02)
e = st.sidebar.slider("CAR-T expansion rate (e)", 0.0, 0.1, 0.02)
d = st.sidebar.slider("CAR-T death rate (d)", 0.0, 1.0, 0.40)

st.sidebar.header("Initial Conditions")

T0 = st.sidebar.slider("Initial tumour cells", 1, 500, 200)
C0 = st.sidebar.slider("Initial CAR-T cells", 0, 200, 0)

st.sidebar.header("Therapy Injection")

injection_time = st.sidebar.slider("CAR-T injection time", 0, 8, 3)
dose = st.sidebar.slider("Injected CAR-T dose", 0, 300, 150)

st.sidebar.header("Simulation Speed")

speed = st.sidebar.slider("Simulation speed", 1, 10, 7)
delay = 0.012 / (speed**2)

# -----------------------------
# Internal constants
# -----------------------------

K = 5000
resistance_fraction = 0.008
exhaustion_strength = 0.000008

# -----------------------------
# Model
# -----------------------------

def model(t, y):

    Ts, Tr, C = y

    # slightly damped tumour growth
    growth_s = 0.8 * g * Ts * (1 - (Ts + Tr) / K)
    growth_r = 0.8 * g * Tr * (1 - (Ts + Tr) / K)

    # stronger CAR-T killing interaction
    kill = 1.8 * k * C * Ts / (5 + Ts)

    dTsdt = growth_s - kill
    dTrdt = growth_r

    # stronger CAR-T expansion response
    expansion = 1.5 * e * C * Ts / (60 + Ts)

    exhaustion = exhaustion_strength * C * (Ts + Tr)

    dCdt = expansion - d * C - exhaustion

    return [dTsdt, dTrdt, dCdt]

# -----------------------------
# Run Simulation
# -----------------------------

if st.button("Run Simulation"):

    Ts0 = T0 * (1 - resistance_fraction)
    Tr0 = T0 * resistance_fraction

    t_eval = np.linspace(0, 10, 600)

    sol1 = solve_ivp(
        model,
        (0, injection_time),
        [Ts0, Tr0, C0],
        t_eval=t_eval[t_eval <= injection_time]
    )

    Ts1, Tr1, C1 = sol1.y

    Ts_inj = Ts1[-1]
    Tr_inj = Tr1[-1]
    C_inj = C1[-1] + dose

    sol2 = solve_ivp(
        model,
        (injection_time, 10),
        [Ts_inj, Tr_inj, C_inj],
        t_eval=t_eval[t_eval > injection_time]
    )

    Ts2, Tr2, C2 = sol2.y

    Ts = np.concatenate((Ts1, Ts2))
    Tr = np.concatenate((Tr1, Tr2))
    C = np.concatenate((C1, C2))

    T = Ts + Tr
    t = np.concatenate((sol1.t, sol2.t))

    fig, ax = plt.subplots()
    chart = st.pyplot(fig)

    step = 8

    for i in range(1, len(t), step):

        ax.clear()

        ax.plot(t[:i], T[:i], color="red", linewidth=2, label="Tumour")
        ax.plot(t[:i], C[:i], color="blue", linewidth=2, label="CAR-T")

        ax.axvline(injection_time, linestyle="--", color="black", label="Injection")

        ax.set_xlabel("Time")
        ax.set_ylabel("Cell population")

        ax.set_xlim(0, 10)

        current_max = max(T[:i].max(), C[:i].max())
        ax.set_ylim(0, current_max * 1.3 + 5)

        ax.legend()

        chart.pyplot(fig)

        time.sleep(delay)

    tumour_min = np.min(T)
    tumour_final = T[-1]

    if tumour_final < 1:
        outcome = "Tumour eliminated"

    elif tumour_min < 1 and tumour_final > 15:
        outcome = "Tumour relapse"

    elif tumour_final < T0:
        outcome = "Tumour suppressed"

    else:
        outcome = "Therapy failure"

    st.subheader(f"Outcome: {outcome}")
