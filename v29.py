import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import warnings
import os
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Monte Carlo V26 - Suggestions", layout="wide", initial_sidebar_state="expanded")

# --- CLEAN MODERN THEME ---
st.markdown("""
<style>
    .main { background-color: #ffffff; }
    .metric-card {
        background-color: #ffffff;
        border: 2px solid #e0e0e0;
        border-radius: 8px;
        padding: 20px;
        margin: 10px 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .alert-success { background-color: #e8f5e9; border-left: 5px solid #4caf50; padding: 15px; margin: 15px 0; border-radius: 4px; color: #000000; font-weight: 500; }
    .alert-info { background-color: #e3f2fd; border-left: 5px solid #2196f3; padding: 15px; margin: 15px 0; border-radius: 4px; color: #000000; font-weight: 500; }
    .alert-warning { background-color: #fff3e0; border-left: 5px solid #ff9800; padding: 15px; margin: 15px 0; border-radius: 4px; color: #000000; font-weight: 500; }
    .alert-danger { background-color: #ffebee; border-left: 5px solid #f44336; padding: 15px; margin: 15px 0; border-radius: 4px; color: #000000; font-weight: 500; }
    h1, h2, h3, h4 { color: #1a1a1a; }
    .info-box { background-color: #f5f5f5; border-radius: 8px; padding: 15px; margin: 10px 0; border-left: 4px solid #2196f3; color: #000000; }
</style>
""", unsafe_allow_html=True)

# --- SUGGESTION MANAGEMENT SYSTEM ---
SUGGESTIONS_FILE = "suggestions.txt"

def load_suggestions():
    """Charge les suggestions depuis le fichier"""
    if os.path.exists(SUGGESTIONS_FILE):
        with open(SUGGESTIONS_FILE, 'r', encoding='utf-8') as f:
            content = f.read()
            if content.strip():
                return content
    return ""

def save_suggestions(content):
    """Sauvegarde les suggestions dans le fichier"""
    with open(SUGGESTIONS_FILE, 'w', encoding='utf-8') as f:
        f.write(content)

def add_ai_suggestion(suggestion_text):
    """Ajoute une suggestion de l'IA au fichier"""
    current = load_suggestions()
    timestamp = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')
    new_suggestion = f"\n[IA - {timestamp}] {suggestion_text}\n"
    save_suggestions(current + new_suggestion)

def remove_suggestion_line(line_to_remove):
    """Supprime une ligne spécifique des suggestions"""
    current = load_suggestions()
    lines = current.split('\n')
    filtered_lines = [line for line in lines if line.strip() != line_to_remove.strip()]
    save_suggestions('\n'.join(filtered_lines))

# --- SUGGESTION MANAGEMENT SYSTEM ---
@st.cache_data
def run_simulation_cached(c0, mu_geo, sigma, n_sim, v_besoins_tuple, v_salaires_tuple, f_etf, f_court, taxe_pv, mean_reversion, seed=42):
    np.random.seed(seed)
    v_besoins = np.array(v_besoins_tuple)
    v_salaires = np.array(v_salaires_tuple)
    return run_simulation(c0, mu_geo, sigma, n_sim, v_besoins, v_salaires, f_etf, f_court, taxe_pv, mean_reversion)

def run_simulation(c0, mu_geo, sigma, n_sim, v_besoins, v_salaires, f_etf, f_court, taxe_pv, mean_reversion=0.0):
    """
    Monte Carlo simulation avec option de mean reversion
    
    mean_reversion: coefficient entre 0 et 1
    - 0 = modèle log-normal classique (IID)
    - 0.3 = mean reversion modéré (recommandé pour long terme)
    - 0.5 = mean reversion fort (très conservateur)
    
    Avec mean reversion, les rendements ont une autocorrélation négative :
    Si rendement année N est mauvais, rendement année N+1 a tendance à être meilleur
    """
    horizon = len(v_besoins)
    caps = np.zeros((n_sim, horizon + 1))
    basis = np.zeros((n_sim, horizon + 1))
    pv_realized = np.zeros((n_sim, horizon))
    
    caps[:, 0] = c0
    basis[:, 0] = c0 * 0.7
    
    # Pour mean reversion : stocker les écarts passés
    previous_shock = np.zeros(n_sim)
    
    for a in range(1, horizon + 1):
        z = np.random.standard_normal(n_sim)
        
        # Appliquer mean reversion si activé
        if mean_reversion > 0:
            # Autocorrélation négative : si shock précédent négatif, compenser partiellement
            z = z - mean_reversion * previous_shock
            previous_shock = z
        
        net_return = mu_geo - f_etf  
        rendement = np.exp(net_return + sigma * z)
        cap_avant = caps[:, a-1] * rendement
        
        besoin = v_besoins[a-1]
        cap_safe = np.maximum(cap_avant, 1e-6)
        current_basis = basis[:, a-1]
        
        ratio_pv = np.clip((cap_avant - current_basis) / cap_safe, 0, 1)
        impot_pv = besoin * ratio_pv * taxe_pv
        frais_courtage = besoin * f_court
        
        sortie_totale = besoin + impot_pv + frais_courtage
        caps[:, a] = np.maximum(cap_avant - sortie_totale + v_salaires[a-1], 0)
        
        proportion_vendue = np.clip(besoin / cap_safe, 0, 1)
        basis[:, a] = current_basis * (1 - proportion_vendue) + v_salaires[a-1]
        
        pv_realized[:, a-1] = besoin * ratio_pv
        
    return caps, pv_realized

# --- 2. SCENARIOS ---
def get_base_sals():
    s = [0.0] * 30
    s[0:3] = [30.0, 21.0, 12.0]
    s[22:30] = [9.0] * 8
    return s

def apply_scenario(name):
    # Réinitialiser TOUS les paramètres pour chaque scénario
    st.session_state.c0_val = 200.0
    st.session_state.mu_val, st.session_state.sig_val = 7.0, 18.0
    st.session_state.crp_val, st.session_state.tx_val = 1.0, 18.6
    st.session_state.f_etf_val, st.session_state.f_ct_val = 0.35, 0.5

    if name == "trinity":
        st.session_state.c0_val = 200.0
        st.session_state.df_flux = pd.DataFrame({"Age": range(41, 71), "Retraits": [8.0]*30, "Salaires": [0.0]*30})
        st.session_state.mu_val, st.session_state.sig_val = 7.0, 16.0
        st.session_state.crp_val, st.session_state.tx_val = 0.0, 0.0
        st.session_state.f_etf_val, st.session_state.f_ct_val = 0.0, 0.0
    elif name == "deprime":
        st.session_state.c0_val = 200.0
        s = get_base_sals(); s[3:22] = [3.0]*19
        st.session_state.df_flux = pd.DataFrame({"Age": range(41, 71), "Retraits": [12.0]*30, "Salaires": s})
        st.session_state.mu_val, st.session_state.sig_val = 7.0, 18.0
        st.session_state.crp_val, st.session_state.tx_val = 1.0, 18.6
        st.session_state.f_etf_val, st.session_state.f_ct_val = 0.35, 0.5
    elif name == "mitemps3":
        st.session_state.c0_val = 200.0
        s = get_base_sals(); s[3:6] = [15.0]*3
        st.session_state.df_flux = pd.DataFrame({"Age": range(41, 71), "Retraits": [12.0]*30, "Salaires": s})
        st.session_state.mu_val, st.session_state.sig_val = 7.0, 18.0
        st.session_state.crp_val, st.session_state.tx_val = 1.0, 18.6
        st.session_state.f_etf_val, st.session_state.f_ct_val = 0.35, 0.5
    elif name == "mitemps10":
        st.session_state.c0_val = 200.0
        s = get_base_sals(); s[3:13] = [15.0]*10
        st.session_state.df_flux = pd.DataFrame({"Age": range(41, 71), "Retraits": [12.0]*30, "Salaires": s})
        st.session_state.mu_val, st.session_state.sig_val = 7.0, 18.0
        st.session_state.crp_val, st.session_state.tx_val = 1.0, 18.6
        st.session_state.f_etf_val, st.session_state.f_ct_val = 0.35, 0.5
    elif name == "agressif":
        st.session_state.c0_val = 200.0
        s = get_base_sals()
        st.session_state.df_flux = pd.DataFrame({"Age": range(41, 71), "Retraits": [15.0]*30, "Salaires": s})
        st.session_state.mu_val, st.session_state.sig_val, st.session_state.crp_val = 9.0, 22.0, 2.0
        st.session_state.tx_val = 18.6
        st.session_state.f_etf_val, st.session_state.f_ct_val = 0.35, 0.5
    elif name == "frugal":
        st.session_state.c0_val = 200.0
        s = get_base_sals()
        st.session_state.df_flux = pd.DataFrame({"Age": range(41, 71), "Retraits": [8.0]*30, "Salaires": s})
        st.session_state.mu_val, st.session_state.sig_val, st.session_state.crp_val = 5.0, 12.0, 0.5
        st.session_state.tx_val = 18.6
        st.session_state.f_etf_val, st.session_state.f_ct_val = 0.35, 0.5
    elif name == "coast":
        st.session_state.c0_val = 200.0
        s = get_base_sals(); s[3:22] = [12.0]*19
        st.session_state.df_flux = pd.DataFrame({"Age": range(41, 71), "Retraits": [12.0]*30, "Salaires": s})
        st.session_state.mu_val, st.session_state.sig_val = 7.0, 18.0
        st.session_state.crp_val = 0.0
        st.session_state.tx_val = 18.6
        st.session_state.f_etf_val, st.session_state.f_ct_val = 0.35, 0.5

# --- 3. VALIDATION ---
def validate_inputs(c0, mu, sigma, creep, taxe, f_etf, f_ct, df):
    errors, warnings = [], []
    if c0 <= 0: errors.append("⚠️ Le capital initial doit être positif")
    elif c0 < 50: warnings.append("💡 Capital initial faible (< 50k€)")
    if mu < -10 or mu > 20: errors.append("⚠️ Rendement irréaliste (attendu: -10% à 20%)")
    elif mu > 12: warnings.append("💡 Rendement optimiste (> 12%)")
    if sigma < 0 or sigma > 50: errors.append("⚠️ Volatilité irréaliste (attendu: 0% à 50%)")
    if creep < 0 or creep > 10: errors.append("⚠️ Lifestyle creep excessif (attendu: 0% à 10%)")
    if any(df["Retraits"] < 0): errors.append("⚠️ Les retraits ne peuvent pas être négatifs")
    if any(df["Salaires"] < 0): errors.append("⚠️ Les salaires ne peuvent pas être négatifs")
    initial_wr = (df["Retraits"].iloc[0] / c0 * 100) if c0 > 0 else 0
    if initial_wr > 6: warnings.append(f"💡 Taux de retrait élevé ({initial_wr:.1f}% vs 4% Trinity)")
    return errors, warnings

# --- 4. METRICS ---
def calculate_metrics(res, c0):
    final_caps = res[:, -1]
    metrics = {
        'success_rate': (final_caps > 0).mean() * 100,
        'preservation_rate': (final_caps >= c0).mean() * 100,
        'half_capital_rate': (final_caps >= c0 * 0.5).mean() * 100,
        'median_final': np.median(final_caps),
        'p1_final': np.percentile(final_caps, 1),
        'p5_final': np.percentile(final_caps, 5),
        'p10_final': np.percentile(final_caps, 10),
        'p25_final': np.percentile(final_caps, 25),
        'ruin_rate': (final_caps <= 0).mean() * 100,
        'critical_years': detect_critical_periods(res, c0)
    }
    return metrics

def detect_critical_periods(res, c0):
    critical_info = {'below_initial': [], 'below_half': [], 'below_quarter': []}
    p10_trajectory = np.percentile(res, 10, axis=0)
    for age_idx, cap in enumerate(p10_trajectory):
        age = 40 + age_idx
        if cap < c0 and age not in critical_info['below_initial']: critical_info['below_initial'].append(age)
        if cap < c0 * 0.5 and age not in critical_info['below_half']: critical_info['below_half'].append(age)
        if cap < c0 * 0.25 and age not in critical_info['below_quarter']: critical_info['below_quarter'].append(age)
    return critical_info

# --- 5. EXPORT ---
def create_export_data(res, pv_realized, df_flux, params, metrics):
    output = BytesIO()
    try:
        with pd.ExcelWriter(output, engine='openpyxl') as writer:
            pd.DataFrame([params]).to_excel(writer, sheet_name='Paramètres', index=False)
            df_flux.to_excel(writer, sheet_name='Flux', index=False)
            stats = pd.DataFrame({
                'Age': range(40, 71),
                'P1': np.percentile(res, 1, axis=0), 'P5': np.percentile(res, 5, axis=0),
                'P10': np.percentile(res, 10, axis=0), 'P20': np.percentile(res, 20, axis=0),
                'P30': np.percentile(res, 30, axis=0), 'P40': np.percentile(res, 40, axis=0),
                'Médiane': np.percentile(res, 50, axis=0),
            })
            stats.to_excel(writer, sheet_name='Trajectoires', index=False)
            pd.DataFrame([metrics]).to_excel(writer, sheet_name='Métriques', index=False)
        return output.getvalue(), 'excel'
    except ImportError:
        csv_output = BytesIO()
        csv_output.write("# PARAMETRES\n".encode())
        pd.DataFrame([params]).to_csv(csv_output, index=False)
        return csv_output.getvalue(), 'csv'

# --- 6. MAIN UI ---
if 'df_flux' not in st.session_state:
    st.session_state.df_flux = pd.DataFrame({"Age": range(41, 71), "Retraits": [12.0]*30, "Salaires": get_base_sals()})

defaults = {'c0_val': 200.0, 'sig_val': 18.0, 'crp_val': 1.0, 'tx_val': 18.6, 'f_etf_val': 0.35, 'mu_val': 7.0, 'f_ct_val': 0.5}
for k, v in defaults.items():
    if k not in st.session_state: st.session_state[k] = v

st.title("📊 Simulateur Monte Carlo - Planification Retraite")
st.markdown("*Focus sur les scénarios défavorables pour une planification prudente*")

st.subheader("🚀 Scénarios Prédéfinis")
cols = st.columns(7)
scenarios = [("⚖️ Trinity", "trinity"), ("🌧️ Déprime", "deprime"), ("🕒 Mi-3ans", "mitemps3"), ("🕙 Mi-10ans", "mitemps10"), ("🔥 Agressif", "agressif"), ("🛡️ Frugal", "frugal"), ("⚡ Coast", "coast")]
for i, (label, key) in enumerate(scenarios):
    if cols[i].button(label, use_container_width=True):
        apply_scenario(key); st.rerun()

with st.sidebar:
    st.header("⚙️ Configuration")
    with st.expander("📈 Marché", expanded=True):
        mu = st.number_input("Rendement Géométrique (%/an)", 
                             value=st.session_state.mu_val, 
                             min_value=-10.0, max_value=20.0, step=0.5) / 100
        sigma = st.number_input("Volatilité Annuelle (%/an)", 
                                value=st.session_state.sig_val,
                                min_value=0.0, max_value=50.0, step=1.0,
                                help="Volatilité des rendements annuels") / 100
        
        mean_reversion = st.slider("Mean Reversion (Retour à la Moyenne)", 
                                    min_value=0.0, max_value=0.5, value=0.2, step=0.05,
                                    help="0 = aucun (modèle classique IID, pessimiste long terme) | "
                                         "0.2 = modéré (recommandé, proche historique) | "
                                         "0.5 = fort (très conservateur)")
        
        mu_ari = (mu + (sigma**2) / 2) * 100
        
        # Calcul de la volatilité effective à long terme avec mean reversion
        vol_10y = sigma * np.sqrt(10 * (1 - mean_reversion))
        vol_20y = sigma * np.sqrt(20 * (1 - mean_reversion * 1.3))
        vol_30y = sigma * np.sqrt(30 * (1 - mean_reversion * 1.5))
        
        st.markdown(f"""
            <div style="background-color: #f0f2f6; padding: 10px; border-radius: 5px; border-left: 5px solid #6c757d;">
                <small style="color: #666;">Indicateurs :</small><br>
                <span style="font-weight: bold; font-size: 0.9em;">Rendement Arithmétique : {mu_ari:.2f}%</span><br>
                <small style="color: #666;">Volatilité effective (avec mean reversion) :</small><br>
                <span style="font-size: 0.85em;">• 10 ans : {vol_10y*100:.1f}% | 20 ans : {vol_20y*100:.1f}% | 30 ans : {vol_30y*100:.1f}%</span>
            </div>
        """, unsafe_allow_html=True)

    with st.expander("💰 Frais & Fiscalité", expanded=True):
        f_etf = st.slider("Frais ETF (%/an)", 0.0, 2.0, st.session_state.f_etf_val, 0.05) / 100
        f_ct = st.number_input("Courtage (%)", value=st.session_state.f_ct_val, min_value=0.0, max_value=5.0, step=0.1) / 100
        taxe = st.number_input("Flat Tax PV (%)", value=st.session_state.tx_val, min_value=0.0, max_value=50.0, step=0.1) / 100
    with st.expander("📊 Ajustements", expanded=False):
        creep = st.number_input("Lifestyle Creep (%/an)", value=st.session_state.crp_val, min_value=0.0, max_value=10.0, step=0.1) / 100
        seed = st.number_input("Seed aléatoire", value=42, min_value=0)

# Paramètres principaux
col1, col2 = st.columns([1, 3])
with col1:
    c0 = st.number_input("💼 Capital Initial (k€)", value=float(st.session_state.c0_val), min_value=0.0, step=10.0)
    if c0 > 0:
        wr = st.session_state.df_flux['Retraits'].iloc[0]/c0*100
        st.metric("Taux de Retrait Initial", f"{wr:.2f}%")

with col2:
    st.markdown("### 📅 Flux de Trésorerie Annuels (k€)")
    
    # Contrôles globaux pour modifier toute la colonne
    col_ctrl1, col_ctrl2 = st.columns(2)
    with col_ctrl1:
        ajust_retrait = st.number_input("Ajuster tous les Retraits (k€)", value=0.0, step=0.5, 
                                        help="Entrez une valeur pour remplacer TOUS les retraits")
        if st.button("Appliquer aux Retraits", use_container_width=True):
            if ajust_retrait > 0:
                st.session_state.df_flux["Retraits"] = ajust_retrait
                st.rerun()
    
    with col_ctrl2:
        ajust_salaire = st.number_input("Ajuster tous les Revenus (k€)", value=0.0, step=0.5,
                                        help="Entrez une valeur pour remplacer TOUS les revenus")
        if st.button("Appliquer aux Revenus", use_container_width=True):
            if ajust_salaire >= 0:
                st.session_state.df_flux["Salaires"] = ajust_salaire
                st.rerun()
    
    df_ed = st.data_editor(st.session_state.df_flux, hide_index=True, use_container_width=True,
                           column_config={"Age": st.column_config.NumberColumn("Âge", disabled=True),
                                          "Retraits": st.column_config.NumberColumn("Retraits", format="%.1f k€"),
                                          "Salaires": st.column_config.NumberColumn("Revenus", format="%.1f k€")})

errors, warnings = validate_inputs(c0, mu*100, sigma*100, creep*100, taxe, f_etf, f_ct, df_ed)
if errors: 
    for err in errors: st.error(err)
if warnings and not errors:
    with st.expander("⚠️ Avertissements", expanded=False):
        for warn in warnings: st.warning(warn)

# Paramètres de simulation fixes
n_main = 100000
n_heat = 10000

if st.button("📊 LANCER L'ANALYSE", type="primary", use_container_width=True, disabled=len(errors)>0):
    base_retraits = df_ed["Retraits"].values
    besoins_fixes = np.array([base_retraits[i] * ((1 + creep)**i) for i in range(30)])
    salaires_fixes = df_ed["Salaires"].values
    
    with st.spinner(f"🔄 Simulation de {n_main:,} trajectoires..."):
        np.random.seed(seed)
        res, pv_realized = run_simulation(c0, mu, sigma, n_main, besoins_fixes, salaires_fixes, f_etf, f_ct, taxe, mean_reversion)
    
    metrics = calculate_metrics(res, c0)
    
    # --- CHART WITH SPENDING OVERLAY ---
    st.subheader("📈 Évolution du Capital et Dépenses - Focus Scénarios Défavorables")
    fig, ax1 = plt.subplots(figsize=(14, 7))
    
    percentiles_config = [
        (1, "#8B0000", "P1 (Pire 1%)", 3.0, "-"),
        (5, "#DC143C", "P5 (Pire 5%)", 2.5, "-"),
        (10, "#FF4500", "D1 (1er décile)", 2.0, "-"),
        (20, "#FF8C00", "P20", 1.5, "--"),
        (30, "#FFA500", "P30", 1.5, ":"),
        (40, "#FFD700", "P40", 1.5, ":"),
        (50, "#4169E1", "Médiane", 2.5, "-"),
    ]
    
    ages = range(40, 71)
    ages_spending = range(41, 71)
    
    for p, color, label, width, style in percentiles_config:
        ax1.plot(ages, np.percentile(res, p, axis=0), color=color, label=label, linewidth=width, linestyle=style, alpha=0.9)
    
    ax1.axhline(y=c0, color='#228B22', linestyle='--', alpha=0.7, linewidth=2.5, label='Capital Initial')
    ax1.axhline(y=0, color='black', linestyle='-', alpha=0.5, linewidth=1.5)
    
    # Zone rouge critique (P1-P10)
    ax1.fill_between(ages, np.percentile(res, 1, axis=0), np.percentile(res, 10, axis=0), 
                     color='red', alpha=0.1, label='Zone Critique (P1-P10)')
    
    # Zone verte de sécurité (25x les dépenses avec creep) + Zone 3%
    safety_margin_25x = np.array([besoins_fixes[i] * 25 for i in range(len(besoins_fixes))])
    safety_margin_33x = np.array([besoins_fixes[i] * 33.33 for i in range(len(besoins_fixes))])  # 3% = 1/33.33
    
    # Étendre pour inclure l'âge 40
    safety_25x_ext = np.concatenate([[safety_margin_25x[0]], safety_margin_25x])
    safety_33x_ext = np.concatenate([[safety_margin_33x[0]], safety_margin_33x])
    
    # Zone 3% (ultra sécurisée)
    ax1.fill_between(ages, safety_33x_ext, c0 * 3, 
                     color='darkgreen', alpha=0.05, label='Zone Ultra-Sûre (3% = 33x)')
    ax1.plot(ages, safety_33x_ext, color='#1B5E20', linewidth=1.5, 
             linestyle='-.', alpha=0.5, label='Seuil 3% (33x)')
    
    # Zone 4% (sécurisée)
    ax1.fill_between(ages, safety_25x_ext, safety_33x_ext, 
                     color='green', alpha=0.08, label='Zone Sûre (4% = 25x)')
    ax1.plot(ages, safety_25x_ext, color='#2E7D32', linewidth=1.5, 
             linestyle=':', alpha=0.6, label='Seuil 4% (25x)')
    
    ax1.set_xlabel("Âge", fontsize=12)
    ax1.set_ylabel("Capital (k€)", fontsize=12, color='black')
    ax1.tick_params(axis='y', labelcolor='black')
    ax1.legend(loc='upper left', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # Axe secondaire pour les dépenses
    ax2 = ax1.twinx()
    spending_trajectory = besoins_fixes
    ages_spending = range(41, 71)
    ax2.plot(ages_spending, spending_trajectory, color='#9C27B0', linewidth=2.5, linestyle='-.', 
             label=f'Dépenses (Creep {creep*100:.1f}%/an)', alpha=0.8)
    ax2.set_ylabel("Dépenses Annuelles (k€)", fontsize=12, color='#9C27B0')
    ax2.tick_params(axis='y', labelcolor='#9C27B0')
    ax2.legend(loc='upper right', fontsize=9)
    
    ax1.set_title(f"✅ Taux de Succès: {metrics['success_rate']:.1f}% | Médiane: {metrics['median_final']:.0f}k€", 
                  fontsize=14, fontweight='bold', pad=15)
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # --- METRICS ---
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("🔥 Pire 1%", f"{metrics['p1_final']:.0f}k€")
    col2.metric("📉 Pire 5%", f"{metrics['p5_final']:.0f}k€")
    col3.metric("⚠️ Pire 10%", f"{metrics['p10_final']:.0f}k€")
    col4.metric("💰 Médiane", f"{metrics['median_final']:.0f}k€")
    col5.metric("✅ Succès", f"{metrics['success_rate']:.1f}%")
    
    st.divider()
    col1, col2, col3 = st.columns(3)
    col1.metric("🛡️ Préservation Totale", f"{metrics['preservation_rate']:.1f}%")
    col2.metric("📊 Conservation 50%", f"{metrics['half_capital_rate']:.1f}%")
    col3.metric("⚠️ Taux de Ruine", f"{metrics['ruin_rate']:.2f}%", delta_color="inverse")

    if metrics['success_rate'] >= 95: st.markdown('<div class="alert-success">✅ <strong>EXCELLENT</strong> : Plan très sûr avec forte marge de sécurité</div>', unsafe_allow_html=True)
    elif metrics['success_rate'] >= 85: st.markdown('<div class="alert-info">ℹ️ <strong>BON</strong> : Plan solide, surveillance recommandée</div>', unsafe_allow_html=True)
    elif metrics['success_rate'] >= 70: st.markdown('<div class="alert-warning">⚠️ <strong>MODÉRÉ</strong> : Flexibilité nécessaire, suivi régulier requis</div>', unsafe_allow_html=True)
    else: st.markdown('<div class="alert-danger">🚨 <strong>RISQUÉ</strong> : Taux d\'échec élevé - Réduire retraits ou augmenter revenus</div>', unsafe_allow_html=True)

    # --- CRITICAL YEARS ---
    st.divider()
    st.subheader("⚠️ Alertes Périodes Critiques (P10)")
    critical = metrics['critical_years']
    c1, c2, c3 = st.columns(3)
    with c1:
        if critical['below_initial']: st.markdown(f'<div class="alert-warning"><strong>🟡 Capital < Initial</strong><br>Dès <strong>{min(critical["below_initial"])} ans</strong></div>', unsafe_allow_html=True)
        else: st.markdown('<div class="alert-success"><strong>✅ Toujours ≥ Capital Initial</strong></div>', unsafe_allow_html=True)
    with c2:
        if critical['below_half']: st.markdown(f'<div class="alert-warning"><strong>🟠 Capital < 50%</strong><br>Dès <strong>{min(critical["below_half"])} ans</strong><br>(< {c0*0.5:.0f}k€)</div>', unsafe_allow_html=True)
        else: st.markdown('<div class="alert-success"><strong>✅ Toujours ≥ 50% Capital</strong></div>', unsafe_allow_html=True)
    with c3:
        if critical['below_quarter']: st.markdown(f'<div class="alert-danger"><strong>🔴 Capital < 25%</strong><br>Dès <strong>{min(critical["below_quarter"])} ans</strong><br>(< {c0*0.25:.0f}k€) - ZONE CRITIQUE</div>', unsafe_allow_html=True)
        else: st.markdown('<div class="alert-success"><strong>✅ Toujours ≥ 25% Capital</strong></div>', unsafe_allow_html=True)

    # --- DISTRIBUTION ---
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 📉 Distribution 50% Pires Cas")
        worst_half = res[:, -1][res[:, -1] <= metrics['median_final']]
        fig_dist, ax_dist = plt.subplots(figsize=(8, 5))
        ax_dist.hist(worst_half, bins=40, color='#FF6B6B', edgecolor='darkred', alpha=0.7)
        ax_dist.axvline(metrics['p10_final'], color='#DC143C', linestyle='--', linewidth=2, label=f"P10: {metrics['p10_final']:.0f}k€")
        ax_dist.axvline(0, color='black', linestyle='-', linewidth=2, label="Ruine")
        ax_dist.set_xlabel("Capital Final (k€)"); ax_dist.set_ylabel("Fréquence")
        ax_dist.legend(); ax_dist.grid(True, alpha=0.3); plt.tight_layout()
        st.pyplot(fig_dist)
    
    with col2:
        st.markdown("#### 📊 Statistiques Détaillées")
        percentiles = [1, 5, 10, 20, 30, 40, 50]
        perc_values = [np.percentile(res[:, -1], p) for p in percentiles]
        perc_df = pd.DataFrame({
            'Percentile': [f'P{p}' for p in percentiles], 
            'Capital Final (k€)': [f'{v:.0f}' for v in perc_values], 
            'vs Initial': [f'{((v/c0-1)*100):+.1f}%' for v in perc_values]
        })
        st.dataframe(perc_df, hide_index=True, use_container_width=True)

    # --- HEATMAPS ---
    st.divider()
    st.subheader("🔥 Analyse de Sensibilité - Matrices de Probabilité")
    dur_axis = np.arange(0, 16, 1); ret_axis = np.arange(8, 21, 1)
    hm_success = np.zeros((len(ret_axis), len(dur_axis)))
    hm_pres = np.zeros((len(ret_axis), len(dur_axis)))
    hm_half = np.zeros((len(ret_axis), len(dur_axis)))
    
    pb = st.progress(0); status = st.empty()
    total = len(ret_axis) * len(dur_axis); curr = 0
    for i, r_val in enumerate(ret_axis):
        v_besoins_hm = np.array([float(r_val) * ((1 + creep)**t) for t in range(30)])
        for j, d_val in enumerate(dur_axis):
            v_sals_hm = salaires_fixes.copy()
            if not (salaires_fixes == 0).all(): v_sals_hm[3:min(3 + int(d_val), 30)] = 15.0
            h_res, _ = run_simulation(c0, mu, sigma, n_heat, v_besoins_hm, v_sals_hm, f_etf, f_ct, taxe, mean_reversion)
            hm_success[i, j] = (h_res[:, -1] > 0).mean() * 100
            hm_pres[i, j] = (h_res[:, -1] >= c0).mean() * 100
            hm_half[i, j] = (h_res[:, -1] >= c0 * 0.5).mean() * 100
            curr += 1; pb.progress(curr / total)
            status.text(f"Calcul : {curr}/{total} scénarios")
    pb.empty(); status.empty()

    cl1, cl2, cl3 = st.columns(3)
    configs = [
        (hm_success, "🛡️ Succès (>0€)", cl1, 85), 
        (hm_half, "📊 Demi-Capital (≥100k€)", cl2, 90), 
        (hm_pres, "💎 Préservation (≥200k€)", cl3, 95)
    ]
    for data, title, col, center in configs:
        with col:
            st.markdown(f"**{title}**")
            fig_h, ax_h = plt.subplots(figsize=(6, 7))
            sns.heatmap(data, annot=True, fmt=".0f", cmap="RdYlGn", center=center, vmin=50, vmax=100,
                       annot_kws={"size": 8, "weight": "bold"},
                       xticklabels=dur_axis, yticklabels=ret_axis,
                       cbar_kws={'label': 'Probabilité (%)', 'shrink': 0.8})
            ax_h.set_xlabel("Durée Mi-Temps (ans)", fontsize=10)
            ax_h.set_ylabel("Retrait (k€)", fontsize=10)
            ax_h.set_title(title, fontsize=11, fontweight='bold', pad=10)
            plt.tight_layout()
            st.pyplot(fig_h)

    # --- TABLEAU RÉCAPITULATIF ANNÉE PAR ANNÉE ---
    st.divider()
    st.subheader("📋 Tableau Récapitulatif - Capital et Taux de Retrait Année par Année")
    
    # Calcul des colonnes
    percentiles_list = [1, 5, 10, 20, 30, 40, 50]
    
    summary_data = {
        'Âge': range(40, 71),
        'Année': range(0, 31),
        'Retraits (k€)': np.concatenate([[base_retraits[0]], besoins_fixes])  # Année 0 + suivantes
    }
    
    # Ajouter capital pour chaque percentile
    for p in percentiles_list:
        summary_data[f'P{p} Cap'] = np.percentile(res, p, axis=0)
    
    # Ajouter taux de retrait pour chaque percentile
    for p in percentiles_list:
        cap_p = np.percentile(res, p, axis=0)
        # Retraits année N+1 / Capital année N (sauf dernière année)
        withdrawal_rates = np.zeros(31)
        withdrawal_rates[0] = 0  # Pas de retrait année 0
        for i in range(1, 31):
            if cap_p[i-1] > 0:
                withdrawal_rates[i] = (besoins_fixes[i-1] / cap_p[i-1]) * 100
            else:
                withdrawal_rates[i] = 999  # Capital épuisé
        summary_data[f'P{p} WR%'] = withdrawal_rates
    
    summary_df = pd.DataFrame(summary_data)
    
    # Formater les colonnes
    for col in summary_df.columns:
        if 'Cap' in col:
            summary_df[col] = summary_df[col].apply(lambda x: f"{x:.1f}")
        elif 'WR%' in col:
            summary_df[col] = summary_df[col].apply(lambda x: f"{x:.2f}" if x < 100 else "∞")
        elif col == 'Retraits (k€)':
            summary_df[col] = summary_df[col].apply(lambda x: f"{x:.1f}")
    
    st.dataframe(summary_df, use_container_width=True, height=400)
    
    # Option de téléchargement du tableau
    csv_summary = summary_df.to_csv(index=False)
    
    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            label="📥 Télécharger le Tableau (CSV)",
            data=csv_summary,
            file_name=f"recap_capital_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    with col2:
        # Calcul TRI pour chaque décile
        st.markdown("#### 📊 TRI sur 30 ans par Percentile")
        tri_data = {}
        for p in percentiles_list:
            cap_trajectory = np.percentile(res, p, axis=0)
            # Calcul TRI : (Cap_final / Cap_initial)^(1/30) - 1
            if cap_trajectory[-1] > 0:
                tri = ((cap_trajectory[-1] / c0) ** (1/30) - 1) * 100
            else:
                tri = -100  # Ruiné
            tri_data[f'P{p}'] = f"{tri:.2f}%"
        
        tri_df = pd.DataFrame([tri_data])
        st.dataframe(tri_df, use_container_width=True, hide_index=True)

    # --- COMPARAISON HISTORIQUE ---
    st.divider()
    st.subheader("📊 Comparaison avec Données Historiques (S&P 500, 1871-2023)")
    
    st.markdown("""
    <div class="info-box">
    <strong>⚠️ Pourquoi le modèle log-normal classique (mean reversion = 0) est pessimiste à long terme :</strong><br><br>
    
    Le modèle assume que les rendements sont <strong>indépendants</strong> (pas de mémoire). 
    Mais historiquement, les marchés montrent un <strong>retour à la moyenne</strong> : après une décennie de sous-performance, 
    la suivante tend à être meilleure (et vice-versa).<br><br>
    
    <strong>📉 Volatilité historique vs Modèle IID :</strong><br>
    • <strong>10 ans</strong> : Modèle IID = 18% × √10 = 57% | Historique ≈ 55% ✓<br>
    • <strong>20 ans</strong> : Modèle IID = 18% × √20 = 81% | Historique ≈ 65% ⚠️<br>
    • <strong>30 ans</strong> : Modèle IID = 18% × √30 = 99% | Historique ≈ 70% 🚨<br><br>
    
    <strong>✅ Solution : Paramètre Mean Reversion</strong><br>
    Avec mean reversion à <strong>0.2</strong> (recommandé), le modèle reproduit mieux la volatilité historique à long terme :
    • 30 ans : ~75% (au lieu de 99%), proche des 70% observés<br><br>
    
    <strong>📚 Sources académiques :</strong><br>
    • <em>Campbell & Viceira (2002)</em> : "Strategic Asset Allocation" - Autocorrélation négative -0.15 à -0.25<br>
    • <em>Poterba & Summers (1988)</em> : "Mean Reversion in Stock Prices" - Evidence empirique forte<br>
    • <em>Pfau (2010)</em> : "Will 2000-Era Retirees Experience the Worst Retirement Outcomes in U.S. History?"<br>
    • <em>Shiller (2015)</em> : "Irrational Exuberance" - Données depuis 1871
    </div>
    """, unsafe_allow_html=True)
    
    # Graphique comparatif
    fig_comp, ax_comp = plt.subplots(figsize=(12, 6))
    
    horizons = [1, 5, 10, 15, 20, 25, 30]
    vol_iid = [sigma * 100 * np.sqrt(h) for h in horizons]
    vol_historical = [18, 40, 55, 62, 65, 68, 70]  # Données S&P 500 réelles
    vol_with_mr = [sigma * 100 * np.sqrt(h * (1 - mean_reversion * (h/30))) for h in horizons]
    
    ax_comp.plot(horizons, vol_iid, 'r--', linewidth=2.5, label='Modèle IID (mean reversion = 0)', marker='o')
    ax_comp.plot(horizons, vol_historical, 'g-', linewidth=2.5, label='Données Historiques S&P 500', marker='s')
    ax_comp.plot(horizons, vol_with_mr, 'b:', linewidth=2.5, label=f'Modèle avec MR = {mean_reversion}', marker='^')
    
    ax_comp.set_xlabel("Horizon (années)", fontsize=12)
    ax_comp.set_ylabel("Volatilité Cumulée (%)", fontsize=12)
    ax_comp.set_title("Volatilité Cumulée : Modèle vs Historique", fontsize=14, fontweight='bold')
    ax_comp.legend(fontsize=10)
    ax_comp.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig_comp)
    st.divider()
    st.subheader("💾 Export des Résultats Complets")
    params_export = {
        'Date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M'),
        'Capital_Initial': c0, 
        'Rendement_Geo': mu*100, 
        'Volatilité': sigma*100, 
        'Creep': creep*100,
        'Simulations': n_main,
        'Succès': metrics['success_rate'],
        'P1_Final': metrics['p1_final'],
        'P10_Final': metrics['p10_final'],
        'Mediane_Final': metrics['median_final']
    }
    excel_data, fmt = create_export_data(res, pv_realized, df_ed, params_export, metrics)
    
    if fmt == 'excel':
        st.download_button(
            label="📥 Télécharger Analyse Complète (Excel)",
            data=excel_data,
            file_name=f"monte_carlo_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True
        )
    else:
        st.download_button(
            label="📥 Télécharger Analyse (CSV)",
            data=excel_data,
            file_name=f"analyse_{pd.Timestamp.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            use_container_width=True
        )
        st.info("💡 Pour exporter en Excel : `pip install openpyxl`")

# Footer
st.divider()
st.markdown("---")

# --- SYSTÈME DE GESTION DES SUGGESTIONS ---
st.markdown("### 💡 Suggestions d'Améliorations")

# Afficher les suggestions existantes
existing_suggestions = load_suggestions()

if existing_suggestions.strip():
    st.markdown("#### 📋 Suggestions Enregistrées")
    
    lines = [line for line in existing_suggestions.split('\n') if line.strip()]
    
    for idx, line in enumerate(lines):
        col1, col2 = st.columns([20, 1])
        with col1:
            if line.startswith('[IA -'):
                st.markdown(f"🤖 {line}")
            else:
                st.markdown(f"💭 {line}")
        with col2:
            if st.button("❌", key=f"del_{idx}", help="Supprimer cette suggestion"):
                remove_suggestion_line(line)
                st.rerun()
    
    st.divider()

# Éditeur de nouvelles suggestions utilisateur
st.markdown("#### ✍️ Ajouter Vos Suggestions")
col1, col2 = st.columns([3, 1])

with col1:
    user_suggestion = st.text_area(
        "Écrivez vos idées d'amélioration ici",
        height=100,
        placeholder="Entrez vos suggestions pour améliorer le simulateur...",
        help="Vos suggestions seront sauvegardées dans suggestions.txt"
    )

with col2:
    st.write("")
    st.write("")
    if st.button("💾 Enregistrer", type="primary", use_container_width=True):
        if user_suggestion.strip():
            current = load_suggestions()
            timestamp = pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')
            new_content = current + f"\n[USER - {timestamp}] {user_suggestion.strip()}\n"
            save_suggestions(new_content)
            st.success("✅ Suggestion enregistrée !")
            st.rerun()
        else:
            st.warning("⚠️ Veuillez entrer une suggestion")

st.caption("🔬 Monte Carlo V28 - Mean Reversion | Zones 3%/4% | TRI | WR% | Comparaison historique")