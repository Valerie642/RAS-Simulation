import numpy as np
from scipy.integrate import solve_ivp
import streamlit as st
import matplotlib.pyplot as plt



# ============================================================
# MODEL FUNCTIONS
# ============================================================
def O2_saturation_from_T(T):
    """O2-Sättigung [g/m^3 ≈ mg/L] als Funktion der Temperatur T [°C]."""
    return 14.60 - 0.394 * T + 0.0072 * (T ** 2)

def model(
    solver_method="RK45",

    # -----------------------------
    # Flow rates
    # -----------------------------
    Qrec=70.0,         # Recirculation flow [m³/h]
    Qfw=1/24,          # Freshwater inflow [m³/h]
    Qsludge=0.001,     # Sludge withdrawal [m³/h]

    # -----------------------------
    # Volumes
    # -----------------------------
    VT1=12, VT2=12, VT3=12,     # Fish tanks [m³]
    VTMF=3.0,                   # Rotary drum filter volume [m³]
    VBF=3.0,                    # Total Biofilter volume [m³]
    VPS=3.0,                    # Pump sump volume [m³]
    VLHO=1.0,                   # LHO volume[m³]

    # -----------------------------
    # Biomass & feeding
    # -----------------------------
    M0_T1=360_000, M0_T2=360_000, M0_T3=360_000,    # Initial biomass [g]
    feeding_rate=0.012,                             # Feeding rate [% body weight / day]
    N1_fish=4500, N2_fish=4500, N3_fish=4500,       # numbers of fisch
    
    # -----------------------------
    # O₂ parameters
    # -----------------------------
    RO2_LHO_nom=500.0,   # O₂ transfer in LHO [g/h]
    CO2_crit=4.0,        # Critical O₂ concentration [g/m³]
    RO2_max=1000.0,      # Emergency O₂ supply [g/h]
    CO2_FW=9.0,          # O₂ in freshwater [g/m³]
    

    # -----------------------------
    # Biofilter / Nitrification
    # -----------------------------
    SSA=700.0,           # Specific Surface Area [m²/m³]
    r_areal=0.0125,      # Areal nitrification rate at 20°C [g/(m²·h)]
    theta=1.07,         # Temperature coefficient
    T=20.0,             # Temperature [°C]
    Ks_NH4=0.3,         # Half-saturation for NH₄ [g/m³]
    fprot_T1=0.45, fprot_T2=0.45, fprot_T3=0.45,  # Protein fraction in feed [-]
    alphaNP=0.16,       # N fraction in protein [-]
    CNH4_FW=0.0,        # NH₄ in freshwater [g/m³]
    YO2_TAN=4.57,       # O₂ demand for nitrification [g O₂ / g N]
    YNO3_NH4=1.0,       # NO₃ yield from NH₄ [g NO₃ / g N]

    # -----------------------------
    # Freshwater
    # -----------------------------
    CCO2_FW=0.0,        # CO₂ in freshwater [g/m³]
    CNO3_FW=0.0,        # NO₃ in freshwater [g/m³]

    # -----------------------------
    # Mortality
    # -----------------------------
    lambda_mortality=0.00006,  # Mortality rate [1/h]

    # -----------------------------
    # Initial conditions 
    # -----------------------------
    y0=None,
    t_end=168.0,        # Simulation end time [h]
):

    # Fraction of recirculation to each tank
    f1 = f2 = f3 = 1/3

    # Volume of a single biofilter chamber
    Vc = VBF / 3.0    

    # Net overflow from the system
    Qof = Qfw - Qsludge      

    # Feeding rate converted from per day to per hour
    feeding_rate_hourly = feeding_rate / 24.0

    ## FCR table as function of fish weight
    FCR_TABLE = [
        (0.2, 2, 0.54),
        (2, 5, 0.74),
        (5, 15, 0.75),
        (15, 25, 0.8),
        (25, 50, 0.9),
        (50, 100, 0.9),
        (100, 200, 1.0),
        (200, 350, 1.0),
        (350, 400, 1.0),
        (400, 500, 1.05),
        (500, 600, 1.05),
        (600, 700, 1.05),
        (700, 800, 1.05),
        (800, 1000, 1.1),
        (1000, 1500, 1.12),
        (1500, 2500, 1.15),
        (2500, 4000, 1.17),
        (4000, 5500, 1.2),
    ]

    def get_fcr(weight_g: float) -> float:
        """Return FCR based on individual fish weight."""
        for w_from, w_to, fcr in FCR_TABLE:
            if w_from <= weight_g < w_to:
                return fcr
        return FCR_TABLE[-1][2]

    # Default initial conditions if none are provided
    if y0 is None:
        CO2_init = 7.0      # Initial O₂ concentration [g/m³]
        CNH4_init = 0.0     # Initial NH₄ [g/m³]
        CCO2_init = 0.5     # Initial CO₂ [g/m³]
        CNO3_init = 0.0     # Initial NO₃ [g/m³]

        # State vector: [O₂ (9), NH₄ (9), biomass (3), CO₂ (9), NO₃ (9)]
        y0 = [
            # O2: T1,T2,T3,TMF,BF1,BF2,BF3,PS,LHO
            CO2_init, CO2_init, CO2_init,
            CO2_init,
            CO2_init, CO2_init, CO2_init,
            CO2_init, CO2_init,
            # NH4: T1,T2,T3,TMF,BF1,BF2,BF3,PS,LHO
            CNH4_init, CNH4_init, CNH4_init,
            CNH4_init,
            CNH4_init, CNH4_init, CNH4_init,
            CNH4_init, CNH4_init,
            # Biomasse
            M0_T1, M0_T2, M0_T3,
            # CO2: T1,T2,T3,TMF,BF1,BF2,BF3,PS,LHO
            CCO2_init, CCO2_init, CCO2_init,
            CCO2_init,
            CCO2_init, CCO2_init, CCO2_init,
            CCO2_init, CCO2_init,
            # NO3: T1,T2,T3,TMF,BF1,BF2,BF3,PS,LHO
            CNO3_init, CNO3_init, CNO3_init,
            CNO3_init,
            CNO3_init, CNO3_init, CNO3_init,
            CNO3_init, CNO3_init,
        ]

    # Ensure state vector is numpy array (float)
    y0 = np.asarray(y0, dtype=float)

    def derivs(t, y):
        """
        Compute time derivatives dy/dt for all state variables.
        y contains O₂, NH₄, biomass, CO₂, NO₃ in all compartments.
        """
        
        (
            CO2_T1, CO2_T2, CO2_T3, CO2_TMF,
            CO2_BF1, CO2_BF2, CO2_BF3, CO2_PS, CO2_LHO,
            CNH4_T1, CNH4_T2, CNH4_T3, CNH4_TMF,
            CNH4_BF1, CNH4_BF2, CNH4_BF3, CNH4_PS, CNH4_LHO,
            M_T1, M_T2, M_T3,
            CCO2_T1, CCO2_T2, CCO2_T3, CCO2_TMF,
            CCO2_BF1, CCO2_BF2, CCO2_BF3, CCO2_PS, CCO2_LHO,
            CNO3_T1, CNO3_T2, CNO3_T3, CNO3_TMF,
            CNO3_BF1, CNO3_BF2, CNO3_BF3, CNO3_PS, CNO3_LHO,
        ) = y

        # -----------------------------
        # Feeding and fish weights
        # -----------------------------
        Feed1 = feeding_rate_hourly * M_T1  # Feed to tank 1 [g/h]
        Feed2 = feeding_rate_hourly * M_T2
        Feed3 = feeding_rate_hourly * M_T3

        w1 = M_T1 / N1_fish     # Mean fish weight [g]
        w2 = M_T2 / N2_fish
        w3 = M_T3 / N3_fish

        FCR1 = get_fcr(w1)      # FCR based on weight
        FCR2 = get_fcr(w2)
        FCR3 = get_fcr(w3)

        # Temperature correction factor
        chiT = theta ** (T - 20.0)

        # -----------------------------
        # O₂ consumption by fish
        # -----------------------------
        RO2_cons1 = Feed1 * 0.5 * chiT  # fresp = 0.5
        RO2_cons2 = Feed2 * 0.5 * chiT  # O₂ consumption [g/h]
        RO2_cons3 = Feed3 * 0.5 * chiT

        # Emergency O₂ if below critical threshold
        RO2_emer1 = RO2_max if CO2_T1 < CO2_crit else 0.0
        RO2_emer2 = RO2_max if CO2_T2 < CO2_crit else 0.0
        RO2_emer3 = RO2_max if CO2_T3 < CO2_crit else 0.0

        # -----------------------------
        # LHO O₂ transfer
        # -----------------------------
        CO2_sat_T = O2_saturation_from_T(T)     # O₂ saturation at T
        CO2_max_T = 2.0 * CO2_sat_T             # Max O₂ (supersaturation)
        theta_O2 = theta
        
        # O₂ transfer in LHO, limited by saturation deficit
        RO2_LHO = (
            RO2_LHO_nom
            * (theta_O2 ** (T - 20.0))
            * max(0.0, CO2_max_T - CO2_LHO)
        )

        # -----------------------------
        # NH₄ production from feed
        # -----------------------------
        fexcr1 = max(0.1, 1.0 - 1.0 / FCR1)     # Excretion fraction
        fexcr2 = max(0.1, 1.0 - 1.0 / FCR2)
        fexcr3 = max(0.1, 1.0 - 1.0 / FCR3)

        RNH4_prod1 = Feed1 * fprot_T1 * alphaNP * fexcr1 
        RNH4_prod2 = Feed2 * fprot_T2 * alphaNP * fexcr2 
        RNH4_prod3 = Feed3 * fprot_T3 * alphaNP * fexcr3 

        # -----------------------------
        # NH₄ consumption in biofilter
        # -----------------------------
        flim1 = CNH4_BF1 / (Ks_NH4 + CNH4_BF1)
        flim2 = CNH4_BF2 / (Ks_NH4 + CNH4_BF2)
        flim3 = CNH4_BF3 / (Ks_NH4 + CNH4_BF3)

        RNH4_cons1 = SSA * Vc * r_areal * chiT * flim1
        RNH4_cons2 = SSA * Vc * r_areal * chiT * flim2
        RNH4_cons3 = SSA * Vc * r_areal * chiT * flim3

        # O₂ consumption due to nitrification
        RO2_cons_BF1 = YO2_TAN * RNH4_cons1
        RO2_cons_BF2 = YO2_TAN * RNH4_cons2
        RO2_cons_BF3 = YO2_TAN * RNH4_cons3

        # -----------------------------
        # Biomass dynamics
        # -----------------------------
        # Logistic growth limited by maximum biomass density
        growth1 = Feed1 / FCR1 * (1 - M_T1 / (80_000*VT1))
        growth2 = Feed2 / FCR2 * (1 - M_T2 / (80_000*VT2))
        growth3 = Feed3 / FCR3 * (1 - M_T3 / (80_000*VT3))

        loss1 = lambda_mortality * M_T1
        loss2 = lambda_mortality * M_T2
        loss3 = lambda_mortality * M_T3

        dM_T1_dt = growth1 - loss1
        dM_T2_dt = growth2 - loss2
        dM_T3_dt = growth3 - loss3

        # -----------------------------
        # O₂ balances
        # -----------------------------
        dCO2_T1_dt = (1/VT1) * (f1*Qrec*(CO2_LHO - CO2_T1) + (RO2_emer1 - RO2_cons1))
        dCO2_T2_dt = (1/VT2) * (f2*Qrec*(CO2_LHO - CO2_T2) + (RO2_emer2 - RO2_cons2))
        dCO2_T3_dt = (1/VT3) * (f3*Qrec*(CO2_LHO - CO2_T3) + (RO2_emer3 - RO2_cons3))

        dCO2_TMF_dt = (1/VTMF) * (
            Qrec*(f1*CO2_T1 + f2*CO2_T2 + f3*CO2_T3) - Qrec*CO2_TMF
        )

        dCO2_BF1_dt = (1/Vc) * (
            (Qrec - Qsludge)*(CO2_TMF - CO2_BF1)- RO2_cons_BF1
        )
        dCO2_BF2_dt = (1/Vc) * (
            (Qrec - Qsludge)*(CO2_BF1 - CO2_BF2)- RO2_cons_BF2
        )
        dCO2_BF3_dt = (1/Vc) * (
            (Qrec - Qsludge)*(CO2_BF2 - CO2_BF3)- RO2_cons_BF3
        )

        dCO2_PS_dt = (1/VPS) * (
            (Qrec - Qsludge)*CO2_BF3
            + Qfw*CO2_FW
            - Qrec*CO2_PS
            - Qof*CO2_PS
        )

        dCO2_LHO_dt = (1/VLHO) * ((Qrec*(CO2_PS - CO2_LHO)) + RO2_LHO)

        # -----------------------------
        # NH₄ balances
        # -----------------------------
        dCNH4_T1_dt = (1/VT1) * (f1*Qrec*CNH4_LHO + RNH4_prod1 - f1*Qrec*CNH4_T1)
        dCNH4_T2_dt = (1/VT2) * (f2*Qrec*CNH4_LHO + RNH4_prod2 - f2*Qrec*CNH4_T2)
        dCNH4_T3_dt = (1/VT3) * (f3*Qrec*CNH4_LHO + RNH4_prod3 - f3*Qrec*CNH4_T3)

        dCNH4_TMF_dt = (1/VTMF) * (
            Qrec*(f1*CNH4_T1 + f2*CNH4_T2 + f3*CNH4_T3) - Qrec*CNH4_TMF
        )

        dCNH4_BF1_dt = (1/Vc) * (
            (Qrec - Qsludge)*CNH4_TMF
            - ((Qrec - Qsludge)*CNH4_BF1 + RNH4_cons1)
        )
        dCNH4_BF2_dt = (1/Vc) * (
            (Qrec - Qsludge)*CNH4_BF1
            - ((Qrec - Qsludge)*CNH4_BF2 + RNH4_cons2)
        )
        dCNH4_BF3_dt = (1/Vc) * (
            (Qrec - Qsludge)*CNH4_BF2
            - ((Qrec - Qsludge)*CNH4_BF3 + RNH4_cons3)
        )

        dCNH4_PS_dt = (1/VPS) * (
            (Qrec - Qsludge)*CNH4_BF3
            + Qfw*CNH4_FW
            - (Qrec + Qof)*CNH4_PS
        )

        dCNH4_LHO_dt = (Qrec/VLHO) * (CNH4_PS - CNH4_LHO)

        # -----------------------------
        # CO₂ balances
        # -----------------------------
        RCO2_fish1 = 1.3 * RO2_cons1    # CO₂ production from fish
        RCO2_fish2 = 1.3 * RO2_cons2
        RCO2_fish3 = 1.3 * RO2_cons3

        dCCO2_T1_dt = (1/VT1) * (f1*Qrec*(CCO2_LHO - CCO2_T1) + RCO2_fish1)
        dCCO2_T2_dt = (1/VT2) * (f2*Qrec*(CCO2_LHO - CCO2_T2) + RCO2_fish2)
        dCCO2_T3_dt = (1/VT3) * (f3*Qrec*(CCO2_LHO - CCO2_T3) + RCO2_fish3)

        dCCO2_TMF_dt = (1/VTMF) * (
            Qrec*(f1*CCO2_T1 + f2*CCO2_T2 + f3*CCO2_T3) - Qrec*CCO2_TMF
        )

        # Stripping rate in biofilter (gas exchange)
        k_strip = 0.3 * (Qrec / Vc)

        dCCO2_BF1_dt = (1/Vc) * (
            (Qrec - Qsludge)*(CCO2_TMF - CCO2_BF1) 
        )- (k_strip*CCO2_BF1)
        dCCO2_BF2_dt = (1/Vc) * (
            (Qrec - Qsludge)*(CCO2_BF1 - CCO2_BF2) 
        )- (k_strip*CCO2_BF2)
        dCCO2_BF3_dt = (1/Vc) * (
            (Qrec - Qsludge)*(CCO2_BF2 - CCO2_BF3) 
        )- (k_strip*CCO2_BF3)

        dCCO2_PS_dt = (1/VPS) * (
            (Qrec - Qsludge)*CCO2_BF3
            + Qfw*CCO2_FW
            - (Qrec + Qof)*CCO2_PS
        )

        dCCO2_LHO_dt = (1/VLHO) * (Qrec*(CCO2_PS - CCO2_LHO))

        # -----------------------------
        # NO₃ balances
        # -----------------------------
        RNO3_prod1 = YNO3_NH4 * RNH4_cons1
        RNO3_prod2 = YNO3_NH4 * RNH4_cons2
        RNO3_prod3 = YNO3_NH4 * RNH4_cons3

        dCNO3_T1_dt = (1/VT1) * (f1*Qrec*(CNO3_LHO - CNO3_T1))
        dCNO3_T2_dt = (1/VT2) * (f2*Qrec*(CNO3_LHO - CNO3_T2))
        dCNO3_T3_dt = (1/VT3) * (f3*Qrec*(CNO3_LHO - CNO3_T3))

        dCNO3_TMF_dt = (1/VTMF) * (
            Qrec*(f1*CNO3_T1 + f2*CNO3_T2 + f3*CNO3_T3) - Qrec*CNO3_TMF
        )

        dCNO3_BF1_dt = (1/Vc) * (
            (Qrec - Qsludge)*(CNO3_TMF - CNO3_BF1) + RNO3_prod1
        )
        dCNO3_BF2_dt = (1/Vc) * (
            (Qrec - Qsludge)*(CNO3_BF1 - CNO3_BF2) + RNO3_prod2
        )
        dCNO3_BF3_dt = (1/Vc) * (
            (Qrec - Qsludge)*(CNO3_BF2 - CNO3_BF3) + RNO3_prod3
        )

        dCNO3_PS_dt = (1/VPS) * (
            (Qrec - Qsludge)*CNO3_BF3
            + Qfw*CNO3_FW
            - (Qrec + Qof)*CNO3_PS
        )

        dCNO3_LHO_dt = (1/VLHO) * (Qrec*(CNO3_PS - CNO3_LHO))

        # Stack derivatives into a single array
        return np.array([
            dCO2_T1_dt, dCO2_T2_dt, dCO2_T3_dt,
            dCO2_TMF_dt,
            dCO2_BF1_dt, dCO2_BF2_dt, dCO2_BF3_dt,
            dCO2_PS_dt, dCO2_LHO_dt,
            dCNH4_T1_dt, dCNH4_T2_dt, dCNH4_T3_dt,
            dCNH4_TMF_dt,
            dCNH4_BF1_dt, dCNH4_BF2_dt, dCNH4_BF3_dt,
            dCNH4_PS_dt, dCNH4_LHO_dt,
            dM_T1_dt, dM_T2_dt, dM_T3_dt,
            dCCO2_T1_dt, dCCO2_T2_dt, dCCO2_T3_dt,
            dCCO2_TMF_dt,
            dCCO2_BF1_dt, dCCO2_BF2_dt, dCCO2_BF3_dt,
            dCCO2_PS_dt, dCCO2_LHO_dt,
            dCNO3_T1_dt, dCNO3_T2_dt, dCNO3_T3_dt,
            dCNO3_TMF_dt,
            dCNO3_BF1_dt, dCNO3_BF2_dt, dCNO3_BF3_dt,
            dCNO3_PS_dt, dCNO3_LHO_dt,
        ])

    # ODE lösen
    sol = solve_ivp(
        derivs, (0.0, t_end), y0,
        method=solver_method, dense_output=True, max_step=2.0
    )
    return sol

# ============================================================
# STREAMLIT UI
# ============================================================
# Wide layout for better plots
st.set_page_config(layout="wide")

# App title
st.title("🐟 RAS Water Quality Simulator")

# Session state for solution storage
if "sol" not in st.session_state:
    st.session_state.sol = None



# ============================================================
# SIDEBAR – INPUT PARAMETERS
# ============================================================

st.sidebar.header("Tank 1")
N1 = st.sidebar.number_input("Fish count T1", min_value=0, max_value=10000, value=4500)
W1 = st.sidebar.number_input("Initial weight T1 [g]", min_value=1, max_value=5000, value=100)
P1 = st.sidebar.slider("Protein T1 [g/g]", 0.3, 0.7, 0.45)

st.sidebar.header("Tank 2")
N2 = st.sidebar.number_input("Fish count T2", min_value=0, max_value=10000, value=4500)
W2 = st.sidebar.number_input("Initial weight T2 [g]", min_value=1, max_value=5000, value=90)
P2 = st.sidebar.slider("Protein T2 [g/g]", 0.3, 0.7, 0.45)

st.sidebar.header("Tank 3")
N3 = st.sidebar.number_input("Fish count T3", min_value=0, max_value=10000, value=4500)
W3 = st.sidebar.number_input("Initial weight T3 [g]", min_value=1, max_value=5000, value=80)
P3 = st.sidebar.slider("Protein T3 [g/g]", 0.3, 0.7, 0.45)

st.sidebar.header("Feeding")
feed_percent = st.sidebar.slider(
    "Feeding rate [% biomass/day]",
    min_value=0.001,
    max_value=1.0,
    value=0.015
)  

st.sidebar.header("Water Temperature")
T = st.sidebar.slider("Temperature [°C]", min_value=5, max_value=35, value=20)

st.sidebar.header("Flows & oxygen")
Q_fw = st.sidebar.slider("Freshwater inflow [m³/h]", 0.0, 2.0, 0.2)
R_O2_emerg = st.sidebar.number_input("Emergency O₂ [g/h]", 0, 1000, 700)
Q_rec = st.sidebar.number_input("Recirculation flow [m³/h]", min_value=50, max_value=150, value=70)


st.sidebar.header("Simulation options")
t_end = st.sidebar.number_input("Simulation time [h]", min_value=10, max_value=10000, value=2000)

st.sidebar.header("Solver Settings")
solver_method = st.sidebar.selectbox(
    "ODE Solver Method",
    ["RK45", "RK23"],
    index=1  # RK23 as default (usually faster)
)


# ============================================================
# PARAMETER DICTIONARY FOR MODEL
# ============================================================

params = dict(
    Qfw=Q_fw,
    feeding_rate=feed_percent,
    RO2_max=R_O2_emerg,
    t_end=t_end,
    M0_T1 = N1 * W1, # Convert fish count & weight to total biomass
    M0_T2 = N2 * W2,
    M0_T3 = N3 * W3,
    N1_fish = N1,
    N2_fish = N2,
    N3_fish = N3,

    fprot_T1 = P1,
    fprot_T2 = P2,
    fprot_T3 = P3,
    T=T,
    Qrec=Q_rec,
    solver_method= solver_method,


)

# ============================================================
# BUTTONS – START SIMULATION
# ============================================================
start = st.button("▶ Start simulation", type="primary")

if start:
    # Run model when user clicks Start
    with st.spinner("Calculating..."):
        st.session_state.sol = model(**params)

# If no simulation yet, show info message
if st.session_state.sol is None:
    st.info("Press ▶ Start simulation to begin.")

else:
    # Extract solution from session state
    sol = st.session_state.sol
    t = sol.t/24 # Convert hours to days
    y = sol.y

    # Extract main state variables for plotting
    O2_T1, O2_T2, O2_T3 = y[0], y[1], y[2]
    NH4_T1, NH4_T2, NH4_T3 = y[9], y[10], y[11]
    M1, M2, M3 = y[18], y[19], y[20]
    CO2_T1, CO2_T2, CO2_T3 = y[21], y[22], y[23]
    NO3_T1, NO3_T2, NO3_T3 = y[30], y[31], y[32]

    st.success("Simulation completed.")

    # Tabs for different variables
    tab_O2, tab_CO2, tab_NH4, tab_NO3, tab_BM = st.tabs(
    ["O₂", "CO₂", "NH₄", "NO₃", "Biomass"]
    )

    # ============================================================
    # O2 TAB
    # ============================================================
    with tab_O2:
        st.subheader("Show/Hide curves")

        col1, col2, col3 = st.columns(3)

        with col1:
            show_T1 = st.checkbox("Tank 1", True)
            show_T2 = st.checkbox("Tank 2", True)
            show_T3 = st.checkbox("Tank 3", True)

        with col2:
            show_BF1 = st.checkbox("BF1", False)
            show_BF2 = st.checkbox("BF2", False)
            show_BF3 = st.checkbox("BF3", False)

        with col3:
            show_LHO = st.checkbox("LHO", True)

        fig, ax = plt.subplots(figsize=(8,4))

        if show_T1:
            ax.plot(t, O2_T1, label="Tank 1")
        if show_T2:
            ax.plot(t, O2_T2, label="Tank 2")
        if show_T3:
            ax.plot(t, O2_T3, label="Tank 3")

        if show_BF1:
            ax.plot(t, y[4], "--", label="BF1")
        if show_BF2:
            ax.plot(t, y[5], "--", label="BF2")
        if show_BF3:
            ax.plot(t, y[6], "--", label="BF3")

        if show_LHO:
            ax.plot(t, y[8], "-", linewidth=2, label="LHO")

        # Critical O₂ threshold line
        ax.axhline(4, color="red", linestyle="dotted")

        ax.set_title("O₂ Concentrations")
        ax.set_xlabel("Time [days]")
        ax.set_ylabel("O₂ [g/m³]")
        ax.grid(True)
        ax.legend(loc="lower right")

        st.pyplot(fig, clear_figure=True)

    # ============================================================
    # CO₂ TAB
    # ============================================================
    with tab_CO2:
        st.subheader("Show/Hide curves")

        col1, col2, col3 = st.columns(3)

        with col1:
            c1 = st.checkbox("Tank 1", True, key="co2_t1")
            c2 = st.checkbox("Tank 2", True, key="co2_t2")
            c3 = st.checkbox("Tank 3", True, key="co2_t3")

        with col2:
            cbf1 = st.checkbox("BF1", False, key="co2_bf1")
            cbf2 = st.checkbox("BF2", False, key="co2_bf2")
            cbf3 = st.checkbox("BF3", False, key="co2_bf3")

        with col3:
            clho = st.checkbox("LHO", True, key="co2_lho")

        fig, ax = plt.subplots(figsize=(8,4))

        if c1: ax.plot(t, CO2_T1, label="Tank 1")
        if c2: ax.plot(t, CO2_T2, label="Tank 2")
        if c3: ax.plot(t, CO2_T3, label="Tank 3")

        if cbf1: ax.plot(t, y[25], "--", label="BF1")
        if cbf2: ax.plot(t, y[26], "--", label="BF2")
        if cbf3: ax.plot(t, y[27], "--", label="BF3")

        if clho: ax.plot(t, y[29], "-", linewidth=2, label="LHO")

        ax.set_title("CO₂ Concentrations")
        ax.set_xlabel("Time [days]")
        ax.set_ylabel("CO₂ [g/m³]")
        ax.grid(True)
        ax.legend(loc="lower right")
        st.pyplot(fig, clear_figure=True)


    # ============================================================
    # NH₄ TAB
    # ============================================================
    with tab_NH4:
        st.subheader("Show/Hide curves")

        col1, col2, col3 = st.columns(3)

        with col1:
            n1 = st.checkbox("Tank 1", True, key="nh4_t1")
            n2 = st.checkbox("Tank 2", True, key="nh4_t2")
            n3 = st.checkbox("Tank 3", True, key="nh4_t3")

        with col2:
            nbf1 = st.checkbox("BF1", False, key="nh4_bf1")
            nbf2 = st.checkbox("BF2", False, key="nh4_bf2")
            nbf3 = st.checkbox("BF3", False, key="nh4_bf3")

        with col3:
            nlho = st.checkbox("LHO", False, key="nh4_lho")

        fig, ax = plt.subplots(figsize=(8,4))

        if n1: ax.plot(t, NH4_T1, label="Tank 1")
        if n2: ax.plot(t, NH4_T2, label="Tank 2")
        if n3: ax.plot(t, NH4_T3, label="Tank 3")

        if nbf1: ax.plot(t, y[13], "--", label="BF1")
        if nbf2: ax.plot(t, y[14], "--", label="BF2")
        if nbf3: ax.plot(t, y[15], "--", label="BF3")

        if nlho: ax.plot(t, y[17], "--", label="LHO")

        ax.set_title("NH₄ Concentrations")
        ax.set_xlabel("Time [days]")
        ax.set_ylabel("NH₄ [g/m³]")
        ax.grid(True)
        ax.legend(loc="lower right")
        st.pyplot(fig, clear_figure=True)


    # ============================================================
    # NO3 TAB
    # ============================================================
    with tab_NO3:
        st.subheader("Show/Hide curves")

        col1, col2, col3 = st.columns(3)

        with col1:
            q1 = st.checkbox("Tank 1", True, key="no3_t1")
            q2 = st.checkbox("Tank 2", True, key="no3_t2")
            q3 = st.checkbox("Tank 3", True, key="no3_t3")

        with col2:
            qbf1 = st.checkbox("BF1", False, key="no3_bf1")
            qbf2 = st.checkbox("BF2", False, key="no3_bf2")
            qbf3 = st.checkbox("BF3", False, key="no3_bf3")

        with col3:
            qlho = st.checkbox("LHO", True, key="no3_lho")

        fig, ax = plt.subplots(figsize=(8,4))

        if q1: ax.plot(t, NO3_T1, label="Tank 1")
        if q2: ax.plot(t, NO3_T2, label="Tank 2")
        if q3: ax.plot(t, NO3_T3, label="Tank 3")

        if qbf1: ax.plot(t, y[34], "--", label="BF1")
        if qbf2: ax.plot(t, y[35], "--", label="BF2")
        if qbf3: ax.plot(t, y[36], "--", label="BF3")

        if qlho: ax.plot(t, y[38], "-", linewidth=2, label="LHO")

        ax.set_title("NO₃ Concentrations")
        ax.set_xlabel("Time [days]")
        ax.set_ylabel("NO₃ [g/m³]")
        ax.grid(True)
        ax.legend(loc="lower right")
        st.pyplot(fig, clear_figure=True)


    # ============================================================
    # BIOMASS TAB
    # ============================================================
    with tab_BM:
        st.subheader("Show/Hide curves")

        col1, col2, col3 = st.columns(3)

        with col1:
            b1 = st.checkbox("Tank 1", True, key="bm_t1")
            b2 = st.checkbox("Tank 2", True, key="bm_t2")
            b3 = st.checkbox("Tank 3", True, key="bm_t3")

        fig, ax = plt.subplots(figsize=(8,4))

        if b1: ax.plot(t, M1/1000, label="Tank 1")
        if b2: ax.plot(t, M2/1000, label="Tank 2")
        if b3: ax.plot(t, M3/1000, label="Tank 3")

        ax.set_title("Fish Biomass")
        ax.set_xlabel("Time [days]")
        ax.set_ylabel("Biomass [kg]")
        ax.grid(True)
        ax.legend(loc="lower right")
        st.pyplot(fig, clear_figure=True)










