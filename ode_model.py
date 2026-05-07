import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# =============================================================================
# T-CELL ODE MODEL
# Variables: HSC, T, B, I (IL), NK, M
# =============================================================================

# --- Parameters---
# Proliferation rates
beta_HSC = 0.12
beta_T   = 0.09
beta_B   = 0.11
beta_I   = 0.07
beta_NK  = 0.10
beta_M   = 0.08

# Death rates
gamma_HSC = 0.04
gamma_T   = 0.06
gamma_B   = 0.03
gamma_I   = 0.07
gamma_NK  = 0.05
gamma_M   = 0.04

# Differentiation rates FROM HSC
alpha_HSC_T  = 0.013
alpha_HSC_B  = 0.027
alpha_HSC_I  = 0.019
alpha_HSC_NK = 0.031
alpha_HSC_M  = 0.022

# Differentiation rates between cell types
alpha_T_B   = 0.008
alpha_T_I   = 0.015
alpha_T_NK  = 0.011
alpha_T_M   = 0.006

alpha_B_T   = 0.017
alpha_B_I   = 0.009
alpha_B_NK  = 0.014
alpha_B_M   = 0.012

alpha_I_T   = 0.007
alpha_I_B   = 0.018
alpha_I_NK  = 0.013
alpha_I_M   = 0.016

alpha_NK_T  = 0.011
alpha_NK_B  = 0.008
alpha_NK_I  = 0.019
alpha_NK_M  = 0.010

alpha_M_T   = 0.014
alpha_M_B   = 0.006
alpha_M_I   = 0.017
alpha_M_NK  = 0.009

# =============================================================================
# ODE SYSTEM
# =============================================================================

def tcell_odes(t, y):
    HSC, T, B, I, NK, M = y

    # (1) dHSC/dt
    dHSC = (beta_HSC * HSC
            - alpha_HSC_T  * HSC
            - alpha_HSC_B  * HSC
            - alpha_HSC_I  * HSC
            - alpha_HSC_NK * HSC
            - alpha_HSC_M  * HSC
            - gamma_HSC    * HSC)

    # (2) dT/dt
    dT = (beta_T * T
          + alpha_B_T  * B
          + alpha_I_T  * I
          + alpha_NK_T * NK
          + alpha_M_T  * M
          + alpha_HSC_T * HSC
          - alpha_T_B  * T
          - alpha_T_I  * T
          - alpha_T_NK * T
          - alpha_T_M  * T
          - gamma_T    * T)

    # (3) dB/dt
    dB = (beta_B * B
          + alpha_T_B  * T
          + alpha_I_B  * I
          + alpha_NK_B * NK
          + alpha_M_B  * M
          + alpha_HSC_B * HSC
          - alpha_B_T  * B
          - alpha_B_I  * B
          - alpha_B_NK * B
          - alpha_B_M  * B
          - gamma_B    * B)

    # (4) dI/dt  
    dI = (beta_I * I
          + alpha_T_I  * T
          + alpha_B_I  * B
          + alpha_NK_I * NK
          + alpha_M_I  * M
          + alpha_HSC_I * HSC
          - alpha_I_T  * I
          - alpha_I_B  * I
          - alpha_I_NK * I
          - alpha_I_M  * I
          - gamma_I    * I)

    # (5) dNK/dt
    dNK = (beta_NK * NK
           + alpha_T_NK  * T
           + alpha_B_NK  * B
           + alpha_I_NK  * I
           + alpha_M_NK  * M
           + alpha_HSC_NK * HSC
           - alpha_NK_T  * NK
           - alpha_NK_B  * NK
           - alpha_NK_I  * NK
           - alpha_NK_M  * NK
           - gamma_NK    * NK)

    # (6) dM/dt
    dM = (beta_M * M
          + alpha_T_M  * T
          + alpha_B_M  * B
          + alpha_I_M  * I
          + alpha_NK_M * NK
          + alpha_HSC_M * HSC
          - alpha_M_T  * M
          - alpha_M_B  * M
          - alpha_M_I  * M
          - alpha_M_NK * M
          - gamma_M    * M)

    return [dHSC, dT, dB, dI, dNK, dM]


# =============================================================================
# INITIAL CONDITIONS & TIME SPAN
# x0 = [HSC0, 0, 0, 0, 0, 0]  (as per your notes)
# =============================================================================

HSC0 = 200.0  # initial HSC concentration - adjust as needed
y0 = [HSC0, 0, 0, 0, 0, 0]

t_start = 0
t_end   = 100
t_eval  = np.linspace(t_start, t_end, 1000)

# =============================================================================
# SOLVE
# =============================================================================

sol = solve_ivp(
    tcell_odes,
    [t_start, t_end],
    y0,
    t_eval=t_eval,
    method='RK45',
    rtol=1e-6,
    atol=1e-9
)

# =============================================================================
# PLOT
# =============================================================================

labels = ['HSC', 'T', 'B', 'I (IL)', 'NK', 'M']
colors = ['black', 'blue', 'green', 'red', 'purple', 'orange']

plt.figure(figsize=(10, 6))
for i, (label, color) in enumerate(zip(labels, colors)):
    plt.plot(sol.t, sol.y[i], label=label, color=color)

plt.xlabel('Time')
plt.ylabel('Cell Concentration')
plt.title('T-Cell ODE Model')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('tcell_ode_plot.png', dpi=150)
plt.show()
