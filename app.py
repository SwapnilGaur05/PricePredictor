"""
AutoValue - Used Car Price Predictor (Model D: Passenger Cars Only)
Student: Swapnil Gaur | Roll No: 57 | Project No: 9
Subject: Mathematical Foundations with Python (MCA)

Architecture:
- Dual-theme platform (Light / Dark mode) with clean automotive dashboard aesthetic.
- Interactive Plotly visualizations: Feature waterfall, ownership sensitivity, and 4 diagnostics.
- From-scratch Normal Equation and Batch Gradient Descent linear regression inference.
- Transparent OLS predictions with explicit category representation warnings and no artificial clipping.
"""

import os
import base64
import textwrap
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from src.preprocess import (
    load_and_clean_data, train_test_split_data, compute_scaling_parameters,
    scale_features, create_design_matrix, encode_dataframe, encode_single_input,
    FEATURE_COLUMNS, ENCODED_FEATURE_COLUMNS, TARGET_COLUMN
)
from src.linear_regression import normal_equation, gradient_descent, predict
from analysis import convert_to_original_units

st.set_page_config(
    page_title="AutoValue - Car Price Predictor",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)


def render_html(html_str: str):
    """Safely renders HTML without Markdown indentation code-block bugs."""
    st.markdown(textwrap.dedent(html_str).strip(), unsafe_allow_html=True)


def metric_card(lbl: str, val: str, sub: str) -> str:
    """Helper to render compact, uniform KPI cards across pages."""
    return f"""
    <div class="metric-panel">
        <div class="metric-lbl">{lbl}</div>
        <div class="metric-val">{val}</div>
        <div class="metric-sub">{sub}</div>
    </div>
    """


@st.cache_data
def get_hero_image_base64():
    """Loads local realistic car photograph and returns base64 string."""
    img_path = "assets/hero_car.jpg"
    if os.path.exists(img_path):
        with open(img_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    return ""


@st.cache_data
def get_trained_model():
    """
    Loads dataset, trains Model D on the 158 training passenger cars,
    and returns parameters, scaling statistics, and evaluation datasets.
    """
    df, _, _, _, _, _ = load_and_clean_data(cleaned_path=None)
    train_df, test_df, _, _ = train_test_split_data(df, test_ratio=0.2, random_seed=42)

    X_train_raw = encode_dataframe(train_df).to_numpy(dtype=float)
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=float)
    X_test_raw = encode_dataframe(test_df).to_numpy(dtype=float)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=float)

    mean, std = compute_scaling_parameters(X_train_raw)
    X_train_scaled = scale_features(X_train_raw, mean, std)
    X_train_design = create_design_matrix(X_train_scaled)
    X_test_scaled = scale_features(X_test_raw, mean, std)
    X_test_design = create_design_matrix(X_test_scaled)

    theta_ne = normal_equation(X_train_design, y_train)
    orig_theta = convert_to_original_units(theta_ne, mean, std)
    _, losses_gd = gradient_descent(X_train_design, y_train, learning_rate=0.08, iterations=4000)

    y_pred_test = predict(X_test_design, theta_ne)
    residuals_test = y_test - y_pred_test

    return theta_ne, mean, std, orig_theta, train_df, test_df, y_test, y_pred_test, residuals_test, losses_gd


def format_indian_rupees(amount_inr):
    """Formats rupee amounts into Indian numbering representation (e.g., ₹5,30,453)."""
    is_neg = amount_inr < 0
    s = str(int(round(abs(amount_inr))))
    if len(s) <= 3:
        fmt = s
    else:
        last3, rem, grps = s[-3:], s[:-3], []
        while len(rem) > 2:
            grps.append(rem[-2:])
            rem = rem[:-2]
        if rem:
            grps.append(rem)
        grps.reverse()
        fmt = ",".join(grps) + "," + last3
    return f"{'-₹' if is_neg else '₹'}{fmt}"


def apply_theme_css(dark_mode: bool):
    """Injects responsive Light/Dark CSS with high-contrast text and inputs."""
    if dark_mode:
        theme = {
            "bg": "#0B1120", "sidebar": "#111C30", "card": "#111C30", "card_sec": "#1E293B",
            "input_bg": "#1E293B", "text": "#F8FAFC", "text_sec": "#94A3B8", "text_muted": "#64748B",
            "border": "#1E293B", "accent": "#60A5FA", "accent_sec": "#38BDF8", "accent_hover": "#3B82F6",
            "nav_sel_bg": "rgba(96, 165, 250, 0.15)", "nav_sel_text": "#60A5FA",
            "pos": "#34D399", "warning": "#F59E0B", "neg": "#F87171"
        }
    else:
        theme = {
            "bg": "#F4F7FB", "sidebar": "#FFFFFF", "card": "#FFFFFF", "card_sec": "#F1F5F9",
            "input_bg": "#FFFFFF", "text": "#0F172A", "text_sec": "#475569", "text_muted": "#64748B",
            "border": "#DCE3ED", "accent": "#2563EB", "accent_sec": "#0EA5E9", "accent_hover": "#1D4ED8",
            "nav_sel_bg": "#E8F0FF", "nav_sel_text": "#2563EB",
            "pos": "#059669", "warning": "#B45309", "neg": "#DC2626"
        }

    css = f"""
    <style>
    /* Global App Container */
    .stApp {{
        background-color: {theme['bg']} !important;
        color: {theme['text']} !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }}
    /* Header Fix: eliminate white bar in Dark Mode */
    header[data-testid="stHeader"], [data-testid="stHeader"] {{
        background-color: {theme['bg']} !important;
        color: {theme['text']} !important;
    }}
    /* Sidebar Styling */
    [data-testid="stSidebar"] {{
        background-color: {theme['sidebar']} !important;
        border-right: 1px solid {theme['border']} !important;
    }}
    [data-testid="stSidebar"] * {{
        color: {theme['text']} !important;
    }}
    /* High-Contrast Widget Labels */
    [data-testid="stWidgetLabel"] label,
    [data-testid="stWidgetLabel"] p,
    .stWidgetLabel p,
    label {{
        color: {theme['text']} !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
    }}
    /* Inputs & Selectboxes */
    div[data-baseweb="input"] input,
    div[data-baseweb="select"] > div {{
        background-color: {theme['input_bg']} !important;
        color: {theme['text']} !important;
        border-color: {theme['border']} !important;
        border-radius: 6px !important;
    }}
    div[data-baseweb="select"] * {{
        color: {theme['text']} !important;
    }}
    button[data-testid="stNumberInputStepUp"],
    button[data-testid="stNumberInputStepDown"] {{
        background-color: {theme['card_sec']} !important;
        color: {theme['text']} !important;
        border-color: {theme['border']} !important;
    }}
    /* Cards and Panels */
    .hero-card {{
        background: {theme['card']} !important;
        border: 1px solid {theme['border']} !important;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 16px;
    }}
    .metric-panel {{
        background: {theme['card']} !important;
        border: 1px solid {theme['border']} !important;
        border-radius: 8px;
        padding: 10px 14px;
        text-align: left;
    }}
    .metric-lbl {{
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: {theme['text_muted']};
        margin-bottom: 2px;
    }}
    .metric-val {{
        font-size: 1.35rem;
        font-weight: 800;
        color: {theme['text']};
        line-height: 1.2;
    }}
    .metric-sub {{
        font-size: 0.72rem;
        color: {theme['text_sec']};
        margin-top: 2px;
    }}
    /* Prediction Banner */
    .result-banner {{
        background: {theme['card']} !important;
        border: 1.5px solid {theme['accent']} !important;
        border-radius: 10px;
        padding: 18px 20px;
        margin-bottom: 14px;
    }}
    .price-big {{
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: {theme['accent']};
        margin: 4px 0;
        line-height: 1.15;
    }}
    .price-lakh {{
        font-size: 1.05rem;
        font-weight: 600;
        color: {theme['text_sec']};
    }}
    .live-preview-box {{
        background: {theme['card_sec']} !important;
        border: 1px dashed {theme['border']} !important;
        border-radius: 6px;
        padding: 10px 14px;
        margin-top: 10px;
        font-size: 0.85rem;
    }}
    .workflow-step-card {{
        background: {theme['card']} !important;
        border: 1px solid {theme['border']} !important;
        border-radius: 6px;
        padding: 8px 6px;
        text-align: center;
        color: {theme['text']} !important;
        font-size: 0.82rem;
    }}
    .footer-bar {{
        margin-top: 28px;
        padding: 14px 0;
        border-top: 1px solid {theme['border']};
        font-size: 0.8rem;
        color: {theme['text_muted']};
        display: flex;
        justify-content: space-between;
    }}
    /* Compact Hero Banner (40% height reduction) */
    .hero-banner {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: linear-gradient(135deg, #0B1120 0%, #111C30 60%, #1E293B 100%);
        border: 1px solid #1E293B;
        border-radius: 10px;
        min-height: 155px;
        max-height: 165px;
        padding: 0 0 0 24px;
        margin-bottom: 16px;
        overflow: hidden;
    }}
    .hero-left {{
        flex: 0 0 60%;
        max-width: 60%;
        display: flex;
        flex-direction: column;
        justify-content: center;
        z-index: 2;
    }}
    .hero-eyebrow {{
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #60A5FA;
        margin-bottom: 4px;
    }}
    .hero-heading {{
        font-size: 1.45rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #F8FAFC;
        line-height: 1.2;
        margin: 0 0 4px 0;
    }}
    .hero-description {{
        font-size: 0.85rem;
        font-weight: 400;
        color: #94A3B8;
        line-height: 1.35;
        margin: 0;
        max-width: 95%;
    }}
    .hero-right {{
        flex: 0 0 40%;
        max-width: 40%;
        height: 165px;
        display: flex;
        align-items: center;
        justify-content: flex-end;
        overflow: hidden;
        position: relative;
    }}
    .hero-car-image {{
        width: 100%;
        height: 100%;
        object-fit: cover;
        object-position: center right;
        mask-image: linear-gradient(to right, transparent 0%, black 18%, black 100%);
        -webkit-mask-image: linear-gradient(to right, transparent 0%, black 18%, black 100%);
    }}
    @media (max-width: 768px) {{
        .hero-banner {{
            flex-direction: column;
            min-height: auto;
            max-height: none;
            padding: 16px;
        }}
        .hero-left {{ flex: 0 0 100%; max-width: 100%; margin-bottom: 10px; }}
        .hero-right {{ flex: 0 0 100%; max-width: 100%; height: 120px; }}
        .hero-heading {{ font-size: 1.25rem; }}
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
    return theme


def render_feature_waterfall(year, present_price, kms_driven, owner, fuel_type, seller_type, transmission, mean, std, theta_ne, dark_mode):
    """Constructs exact mathematical feature contribution waterfall chart across all 8 features."""
    raw_single = encode_single_input(year, present_price, kms_driven, owner, fuel_type, seller_type, transmission)[0]
    z = (raw_single - mean) / std

    base = float(theta_ne[0])
    c_year = float(theta_ne[1] * z[0])
    c_price = float(theta_ne[2] * z[1])
    c_kms = float(theta_ne[3] * z[2])
    c_owner = float(theta_ne[4] * z[3])
    c_f_diesel = float(theta_ne[5] * z[4])
    c_f_cng = float(theta_ne[6] * z[5])
    c_s_indiv = float(theta_ne[7] * z[6])
    c_t_manual = float(theta_ne[8] * z[7])
    final_pred = base + c_year + c_price + c_kms + c_owner + c_f_diesel + c_f_cng + c_s_indiv + c_t_manual

    x_labels = [
        "Baseline (Mean)", "Year", "Showroom Price",
        "Kilometres", "Owners", "Diesel Effect", "CNG Effect",
        "Individual Seller", "Manual Trans", "Final Valuation"
    ]
    y_vals = [base, c_year, c_price, c_kms, c_owner, c_f_diesel, c_f_cng, c_s_indiv, c_t_manual, final_pred]
    measures = ["relative"] * 9 + ["total"]

    hover_texts = [
        f"Baseline Intercept: ₹{base*100000:,.0f} ({base:.2f} L)",
        f"Year Impact: {c_year:+.2f} L ({format_indian_rupees(c_year*100000)})",
        f"Showroom Price Impact: {c_price:+.2f} L ({format_indian_rupees(c_price*100000)})",
        f"Mileage Impact: {c_kms:+.2f} L ({format_indian_rupees(c_kms*100000)})",
        f"Owners Impact: {c_owner:+.2f} L ({format_indian_rupees(c_owner*100000)})",
        f"Fuel (Diesel) Impact: {c_f_diesel:+.2f} L ({format_indian_rupees(c_f_diesel*100000)})",
        f"Fuel (CNG) Impact: {c_f_cng:+.2f} L ({format_indian_rupees(c_f_cng*100000)})",
        f"Seller (Individual) Impact: {c_s_indiv:+.2f} L ({format_indian_rupees(c_s_indiv*100000)})",
        f"Transmission (Manual) Impact: {c_t_manual:+.2f} L ({format_indian_rupees(c_t_manual*100000)})",
        f"Estimated Total: ₹{final_pred*100000:,.0f} ({final_pred:.2f} L)"
    ]

    fig = go.Figure(go.Waterfall(
        name="Mathematical Contributions",
        orientation="v",
        measure=measures,
        x=x_labels,
        textposition="outside",
        text=[f"{v:+.2f} L" if m == "relative" else f"{v:.2f} L" for v, m in zip(y_vals, measures)],
        y=[base, c_year, c_price, c_kms, c_owner, c_f_diesel, c_f_cng, c_s_indiv, c_t_manual, 0],
        hovertext=hover_texts,
        hoverinfo="text",
        connector={"line": {"color": "#64748B" if not dark_mode else "#94A3B8"}},
        decreasing={"marker": {"color": "#DC2626" if not dark_mode else "#F87171"}},
        increasing={"marker": {"color": "#059669" if not dark_mode else "#34D399"}},
        totals={"marker": {"color": "#2563EB" if not dark_mode else "#60A5FA"}}
    ))

    fig.update_layout(
        title="<b>Mathematical Feature Contributions (Exact OLS Standardization)</b>",
        title_font_size=14,
        plot_bgcolor="#FFFFFF" if not dark_mode else "rgba(0,0,0,0)",
        paper_bgcolor="#FFFFFF" if not dark_mode else "rgba(0,0,0,0)",
        font={"color": "#0F172A" if not dark_mode else "#F8FAFC"},
        margin=dict(l=25, r=25, t=45, b=25),
        height=350,
        yaxis=dict(title="Contribution (₹ Lakhs)", gridcolor="#DCE3ED" if not dark_mode else "#334155")
    )
    return fig, final_pred


def render_ownership_comparison(year, present_price, kms_driven, current_owner, fuel_type, seller_type, transmission, mean, std, theta_ne, dark_mode):
    """Constructs ceteris paribus ownership comparison bar chart for 0, 1, 2, 3 owners."""
    owner_labels = ["0 Owners", "1 Owner", "2 Owners (Interpolated)", "3 Owners"]
    preds_lakhs = []
    preds_inr = []
    bar_colors = []

    for o_idx in range(4):
        raw = encode_single_input(year, present_price, kms_driven, o_idx, fuel_type, seller_type, transmission)
        scaled = scale_features(raw, mean, std)
        val = float(predict(create_design_matrix(scaled), theta_ne)[0])
        preds_lakhs.append(val)
        preds_inr.append(format_indian_rupees(val * 100000))
        if o_idx == current_owner:
            bar_colors.append("#2563EB" if not dark_mode else "#60A5FA")
        else:
            bar_colors.append("#94A3B8" if not dark_mode else "#334155")

    fig = go.Figure(go.Bar(
        x=owner_labels,
        y=preds_lakhs,
        marker_color=bar_colors,
        text=preds_inr,
        textposition="outside",
        hovertext=[f"Valuation: {val:.2f} Lakhs ({inr})" for val, inr in zip(preds_lakhs, preds_inr)],
        hoverinfo="text"
    ))

    fig.update_layout(
        title="<b>Ownership Valuation Impact (Holding Other Features Constant)</b>",
        title_font_size=14,
        plot_bgcolor="#FFFFFF" if not dark_mode else "rgba(0,0,0,0)",
        paper_bgcolor="#FFFFFF" if not dark_mode else "rgba(0,0,0,0)",
        font={"color": "#0F172A" if not dark_mode else "#F8FAFC"},
        margin=dict(l=25, r=25, t=45, b=25),
        height=310,
        yaxis=dict(title="Predicted Price (₹ Lakhs)", gridcolor="#DCE3ED" if not dark_mode else "#334155")
    )
    return fig


def render_diagnostic_plots(y_te, y_pred_te, residuals_te, losses_gd, dark_mode):
    """Renders 4 interactive Plotly charts in a 2x2 grid for the N=40 test passenger cars."""
    grid_color = "#334155" if dark_mode else "#DCE3ED"
    txt_color = "#F8FAFC" if dark_mode else "#0F172A"
    chart_bg = "rgba(0,0,0,0)" if dark_mode else "#FFFFFF"
    accent = "#2563EB" if not dark_mode else "#60A5FA"
    n_test = len(y_te)

    def apply_chart_layout(fig, title, x_title, y_title):
        fig.update_layout(
            title=title,
            xaxis=dict(title=x_title, gridcolor=grid_color),
            yaxis=dict(title=y_title, gridcolor=grid_color),
            plot_bgcolor=chart_bg, paper_bgcolor=chart_bg, font=dict(color=txt_color),
            height=320, margin=dict(l=25, r=25, t=45, b=25), legend=dict(orientation="h", y=1.12)
        )

    # 1. Actual vs Predicted
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(
        x=y_te, y=y_pred_te, mode="markers",
        marker=dict(size=7, color=accent, opacity=0.85),
        hovertext=[f"Actual: {a:.2f} L<br>Predicted: {p:.2f} L<br>Residual: {r:+.2f} L"
                   for a, p, r in zip(y_te, y_pred_te, residuals_te)],
        hoverinfo="text", name=f"Test Cars (N={n_test})"
    ))
    min_v, max_v = float(min(y_te.min(), y_pred_te.min())), float(max(y_te.max(), y_pred_te.max()))
    fig1.add_trace(go.Scatter(
        x=[min_v, max_v], y=[min_v, max_v], mode="lines",
        line=dict(color="#EF4444", dash="dash", width=2), name="Ideal 45° Fit"
    ))
    apply_chart_layout(fig1, f"<b>1. Actual vs Predicted Price (Test N={n_test})</b>", "Actual Price (₹ Lakhs)", "Predicted Price (₹ Lakhs)")

    # 2. Residuals vs Predicted
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=y_pred_te, y=residuals_te, mode="markers",
        marker=dict(size=7, color="#0EA5E9" if not dark_mode else "#38BDF8", opacity=0.85),
        hovertext=[f"Predicted: {p:.2f} L<br>Residual Error: {r:+.2f} L" for p, r in zip(y_pred_te, residuals_te)],
        hoverinfo="text", name="Residual Errors"
    ))
    fig2.add_trace(go.Scatter(
        x=[float(min(y_pred_te)), float(max(y_pred_te))], y=[0, 0], mode="lines",
        line=dict(color="#EF4444", dash="dash", width=2), name="Zero Baseline"
    ))
    apply_chart_layout(fig2, "<b>2. Residuals vs Predicted Price (Homoscedasticity)</b>", "Predicted Price (₹ Lakhs)", "Residual (e = y - ŷ)")

    # 3. Residual Distribution
    fig3 = go.Figure()
    fig3.add_trace(go.Histogram(
        x=residuals_te, nbinsx=10, name="Observed Residuals",
        marker=dict(color=accent, opacity=0.75, line=dict(color=grid_color, width=1))
    ))
    r_mean = float(np.mean(residuals_te))
    r_std = float(np.std(residuals_te))
    x_norm = np.linspace(float(min(residuals_te)) - 0.5, float(max(residuals_te)) + 0.5, 120)
    bin_width = (float(max(residuals_te)) - float(min(residuals_te))) / 10.0
    y_norm = len(residuals_te) * bin_width * (1.0 / (r_std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_norm - r_mean) / r_std) ** 2)

    fig3.add_trace(go.Scatter(
        x=x_norm, y=y_norm, mode="lines",
        line=dict(color="#EF4444", width=2), name=f"Normal (μ={r_mean:+.2f}, σ={r_std:.2f})"
    ))
    apply_chart_layout(fig3, "<b>3. Residual Distribution & Normality</b>", "Residual Error (₹ Lakhs)", "Frequency Count")

    # 4. Gradient Descent Convergence
    fig4 = go.Figure()
    iters = list(range(len(losses_gd)))
    fig4.add_trace(go.Scatter(
        x=iters, y=losses_gd, mode="lines",
        line=dict(color=accent, width=2), name="Batch GD Loss (α=0.08)"
    ))
    fig4.add_trace(go.Scatter(
        x=[0, len(losses_gd)], y=[losses_gd[-1], losses_gd[-1]], mode="lines",
        line=dict(color="#10B981", dash="dash", width=2), name=f"Normal Eq ({losses_gd[-1]:.4f} L²)"
    ))
    apply_chart_layout(fig4, "<b>4. Batch Gradient Descent Convergence</b>", "Iteration Count", "Training MSE Loss (Lakhs²)")

    return fig1, fig2, fig3, fig4


def main():
    # Sidebar Navigation & Branding
    st.sidebar.markdown("""
    <div style="padding:4px 0 12px 0; border-bottom:1px solid rgba(128,128,128,0.2);">
        <h3 style="margin:0; font-weight:800; letter-spacing:-0.02em;">🚗 AutoValue</h3>
        <div style="font-size:0.8rem; font-weight:500; opacity:0.85;">Car Price Predictor</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.sidebar.radio(
        "Navigation",
        ["Price Predictor", "Model Analytics", "How It Works"],
        label_visibility="collapsed"
    )

    dark_mode = st.sidebar.toggle("🌙 Dark Mode", value=False)
    apply_theme_css(dark_mode)

    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    <div style="font-size:0.78rem; opacity:0.75; line-height:1.5;">
        <strong>Swapnil Gaur</strong> | Roll No. 57<br>
        MCA Individual Project No. 9<br>
        <em>Mathematical Foundations with Python</em>
    </div>
    """, unsafe_allow_html=True)

    # Load shared cached models & datasets
    theta_ne, mean, std, orig_theta, train_df, test_df, y_te, y_pred_te, residuals_te, losses_gd = get_trained_model()

    n_train_total = len(train_df)
    train_fuel_counts = train_df["Fuel_Type"].value_counts().to_dict()
    train_seller_counts = train_df["Seller_Type"].value_counts().to_dict()
    train_owner_counts = train_df["Owner"].value_counts().to_dict()

    # =========================================================================
    # SECTION 1: PRICE PREDICTOR
    # =========================================================================
    if page == "Price Predictor":
        car_b64 = get_hero_image_base64()
        render_html(f"""
        <div class="hero-banner">
            <div class="hero-left">
                <div class="hero-eyebrow">PASSENGER CAR VALUATION ENGINE</div>
                <div class="hero-heading">AutoValue — Car Price Predictor</div>
                <div class="hero-description">Used car valuation based on Multiple Linear Regression from scratch.</div>
            </div>
            <div class="hero-right">
                <img src="data:image/jpeg;base64,{car_b64}" class="hero-car-image" alt="AutoValue Car" />
            </div>
        </div>
        """)

        # Compact Overview KPI Metrics
        k1, k2, k3 = st.columns(3)
        with k1:
            render_html(metric_card("Cleaned Car Dataset", "198 Cars", "Pure Passenger Cars (101 Two-Wheelers Excluded)"))
        with k2:
            render_html(metric_card("Test Explained Variance (R²)", "0.858295", "85.83% Resale Variance Explained (N=40 Test Cars)"))
        with k3:
            render_html(metric_card("Models Benchmarked", "3 Engines", "Normal Eq • Batch GD • Scikit-learn Parity"))

        # Session state initialization for reset capability
        if "yr" not in st.session_state:
            st.session_state.yr = 2015
            st.session_state.pr = 7.50
            st.session_state.km = 35000
            st.session_state.ow_idx = 0
            st.session_state.fuel_idx = 0
            st.session_state.seller_idx = 0
            st.session_state.trans_idx = 0

        # Two-Column Layout: Configuration Form & Valuation Result
        col_config, col_result = st.columns([1, 1], gap="medium")

        with col_config:
            st.markdown("#### ⚙️ Vehicle Configuration")
            with st.form("vehicle_valuation_form"):
                year = st.number_input(
                    "Manufacturing Year", 1980, 2026, int(st.session_state.yr), 1,
                    help="Calendar year of manufacture (Training observed range: 2003–2018)"
                )
                present_price = st.number_input(
                    "Showroom Price when New (₹ in Lakhs)", 0.01, 150.0, float(st.session_state.pr), 0.25,
                    format="%.2f", help="Original ex-showroom invoice price when new (Training observed range: ₹2.28–₹92.60 Lakhs)"
                )
                kms_driven = st.number_input(
                    "Kilometres Driven", 0, 1000000, int(st.session_state.km), 1000,
                    help="Total cumulative odometer distance (Training observed range: 500–197,176 km)"
                )
                owner_opts = ["0 Owners", "1 Owner", "2 Owners", "3 Owners"]
                owner_map = {"0 Owners": 0, "1 Owner": 1, "2 Owners": 2, "3 Owners": 3}
                owner_choice = st.selectbox(
                    "Previous Registered Owners", owner_opts, int(st.session_state.ow_idx),
                    help="Count of prior registered title holders"
                )
                owner = owner_map[owner_choice]

                fuel_opts = ["Petrol", "Diesel", "CNG"]
                fuel_choice = st.selectbox(
                    "Engine Fuel Type", fuel_opts, int(st.session_state.fuel_idx),
                    help="Powertrain fuel category (Reference category: Petrol)"
                )

                seller_opts = ["Dealer", "Individual"]
                seller_choice = st.selectbox(
                    "Seller Channel", seller_opts, int(st.session_state.seller_idx),
                    help="Vendor distribution category (Reference category: Dealer)"
                )

                trans_opts = ["Manual", "Automatic"]
                trans_choice = st.selectbox(
                    "Transmission Type", trans_opts, int(st.session_state.trans_idx),
                    help="Gearbox transmission category (Reference category: Automatic)"
                )

                # Dynamic representation warnings
                if fuel_choice == "CNG":
                    cng_cnt = train_fuel_counts.get("CNG", 0)
                    st.warning(
                        f"⚠️ **Limited Data (CNG):** Only {cng_cnt} CNG vehicles exist in training "
                        f"({cng_cnt/n_train_total*100:.1f}% of N={n_train_total}). Predictions carry higher variance."
                    )
                if seller_choice == "Individual":
                    ind_cnt = train_seller_counts.get("Individual", 0)
                    st.warning(
                        f"⚠️ **Limited Data (Individual Seller):** Only {ind_cnt} cars sold by individuals exist in training "
                        f"({ind_cnt/n_train_total*100:.1f}% of N={n_train_total}). Associated with a high-variance statistical markup."
                    )
                if owner == 1:
                    o1_cnt = train_owner_counts.get(1, 0)
                    st.warning(
                        f"⚠️ **Sparse Data (1 Owner):** Only {o1_cnt} vehicles with 1 prior owner exist in training "
                        f"({o1_cnt/n_train_total*100:.1f}% of N={n_train_total})."
                    )
                elif owner == 2:
                    st.info(
                        "ℹ️ **Interpolation Notice (2 Owners):** Zero vehicles with 2 owners exist in the dataset; "
                        "valuation is computed via mathematical linear interpolation (2 × -₹1.89 Lakhs)."
                    )
                elif owner == 3:
                    o3_cnt = train_owner_counts.get(3, 0)
                    st.warning(
                        f"⚠️ **Rare Category (3 Owners):** Only {o3_cnt} vehicle with 3 prior owners exists in training."
                    )

                b_col1, b_col2 = st.columns([3, 2])
                submit = b_col1.form_submit_button("Calculate Estimated Price", type="primary", width="stretch")
                reset = b_col2.form_submit_button("Reset Inputs", width="stretch")

            if reset:
                st.session_state.yr = 2015
                st.session_state.pr = 7.50
                st.session_state.km = 35000
                st.session_state.ow_idx = 0
                st.session_state.fuel_idx = 0
                st.session_state.seller_idx = 0
                st.session_state.trans_idx = 0
                st.rerun()

            # Live Prediction Preview
            preview_raw = encode_single_input(year, present_price, kms_driven, owner, fuel_choice, seller_choice, trans_choice)
            preview_lakhs = float(predict(create_design_matrix(scale_features(preview_raw, mean, std)), theta_ne)[0])
            if preview_lakhs <= 0:
                preview_badge = f'<span style="color:#EF4444; font-weight:700;">Reliable valuation unavailable</span> <code>({preview_lakhs:.2f} L)</code>'
            else:
                preview_badge = f'<code>{format_indian_rupees(preview_lakhs * 100000)}</code> ({preview_lakhs:.2f} Lakhs)'

            render_html(f"""
            <div class="live-preview-box">
                <strong>⚡ Live Prediction Preview:</strong> {preview_badge}
            </div>
            """)

        with col_result:
            st.markdown("#### 🏷️ Valuation Result")
            # Domain bounds & validity verification
            valid, warns = True, []
            if not np.isfinite([year, present_price, kms_driven, owner]).all() or year < 1980 or year > 2026 or present_price <= 0 or kms_driven < 0:
                st.error("Please enter valid positive vehicle attributes within allowable numerical ranges.")
                valid = False

            if year < 2003 or year > 2018:
                warns.append(f"Manufacturing year ({year}) is outside observed training data (2003–2018).")
            if present_price < 2.28 or present_price > 92.60:
                warns.append(f"Showroom price (₹{present_price:.2f} L) is outside observed training data (₹2.28–₹92.60 L).")
            if kms_driven < 500 or kms_driven > 197176:
                warns.append(f"Mileage ({kms_driven:,} km) is outside observed training range (500–197,176 km).")

            if valid:
                for w in warns:
                    st.warning(f"⚠️ **Domain Extrapolation Warning:** {w} Linear predictions outside the training envelope carry reduced reliability.")

                raw_input = encode_single_input(year, present_price, kms_driven, owner, fuel_choice, seller_choice, trans_choice)
                pred_lakhs = float(predict(create_design_matrix(scale_features(raw_input, mean, std)), theta_ne)[0])
                pred_inr = pred_lakhs * 100000.0
                diff_inr = (pred_lakhs - present_price) * 100000.0
                retained_ratio = max(0.0, min(100.0, (pred_lakhs / present_price) * 100.0)) if present_price > 0 else 0.0

                if pred_lakhs <= 0:
                    render_html(f"""
                    <div class="result-banner" style="border-color:#EF4444;">
                        <div class="metric-lbl" style="color:#EF4444;">Estimated Selling Price</div>
                        <div class="price-big" style="font-size:1.6rem; color:#EF4444;">Reliable valuation unavailable</div>
                        <div class="price-lakh" style="color:#F87171;">Unconstrained output: {pred_lakhs:.2f} Lakhs ({format_indian_rupees(pred_inr)})</div>
                        <div style="font-size:0.8rem; opacity:0.9; margin:8px 0; padding:8px 10px; background:rgba(239,68,68,0.1); border-left:3px solid #EF4444; border-radius:4px; line-height:1.4;">
                            Ordinary Least Squares linear regression lacks non-negativity bounds. Older manufacturing years and high mileage extrapolate mathematically below zero.
                        </div>
                        <div style="display:flex; justify-content:space-between; margin:8px 0 4px 0; font-size:0.82rem; opacity:0.85;">
                            <span>Showroom: <strong>₹{present_price*100000:,.0f}</strong></span>
                            <span>Difference: <strong>{format_indian_rupees(diff_inr)}</strong></span>
                        </div>
                        <div style="background:rgba(128,128,128,0.2); border-radius:4px; height:6px; width:100%; overflow:hidden;">
                            <div style="background:#EF4444; height:100%; width:0%;"></div>
                        </div>
                        <div style="font-size:0.72rem; opacity:0.7; margin-top:4px;">
                            Retained value: <strong>0.0% (Extrapolated negative)</strong> • Closed-form Normal Equation (8 features)
                        </div>
                    </div>
                    """)
                    st.metric(label="Estimated Selling Price", value=f"{pred_lakhs:.2f} Lakhs")
                    st.warning("⚠️ **Extrapolation Notice:** Unconstrained linear output is negative. Reliable valuation is unavailable.")
                else:
                    if pred_lakhs > present_price:
                        st.warning(
                            f"⚠️ **Valuation Notice:** Estimated price ({format_indian_rupees(pred_inr)}) exceeds showroom price "
                            f"(₹{present_price*100000:,.0f}). Unconstrained linear models may extrapolate above new vehicle pricing."
                        )

                    render_html(f"""
                    <div class="result-banner">
                        <div class="metric-lbl">Estimated Selling Price</div>
                        <div class="price-big">{format_indian_rupees(pred_inr)}</div>
                        <div class="price-lakh">{pred_lakhs:.2f} Lakhs INR</div>
                        <div style="display:flex; justify-content:space-between; margin:10px 0 4px 0; font-size:0.82rem; opacity:0.85;">
                            <span>Showroom: <strong>₹{present_price*100000:,.0f}</strong></span>
                            <span>Difference: <strong>{format_indian_rupees(diff_inr)}</strong></span>
                        </div>
                        <div style="background:rgba(128,128,128,0.2); border-radius:4px; height:6px; width:100%; overflow:hidden;">
                            <div style="background:#2563EB; height:100%; width:{retained_ratio:.1f}%;"></div>
                        </div>
                        <div style="font-size:0.72rem; opacity:0.7; margin-top:4px;">
                            Retained value: <strong>{retained_ratio:.1f}%</strong> • Closed-form Normal Equation (8 features)
                        </div>
                    </div>
                    """)
                    st.metric(label="Estimated Selling Price", value=f"{pred_lakhs:.2f} Lakhs")

        # Interactive Feature Waterfall Chart & Ownership Comparison
        tab_wf, tab_own = st.tabs(["📊 Feature Contribution Waterfall", "👥 Ownership Sensitivity Analysis"])

        with tab_wf:
            wf_fig, _ = render_feature_waterfall(year, present_price, kms_driven, owner, fuel_choice, seller_choice, trans_choice, mean, std, theta_ne, dark_mode)
            st.plotly_chart(wf_fig, width="stretch")
            st.caption(
                "The waterfall chart displays exact standardized feature contributions (θⱼ · zⱼ) relative to the sample baseline intercept."
            )

        with tab_own:
            own_fig = render_ownership_comparison(year, present_price, kms_driven, owner, fuel_choice, seller_choice, trans_choice, mean, std, theta_ne, dark_mode)
            st.plotly_chart(own_fig, width="stretch")
            st.caption(
                "Holding other features constant, each additional owner decreases value by ~₹1,88,611 (β₄ = -1.8861 Lakhs)."
            )

    # =========================================================================
    # SECTION 2: MODEL ANALYTICS
    # =========================================================================
    elif page == "Model Analytics":
        st.markdown("""
        <div class="hero-card">
            <h3 style="margin:0; font-weight:800;">Model D Performance & Interactive Diagnostics</h3>
            <div style="font-size:0.85rem; opacity:0.85; margin-top:2px;">
                Quantitative evaluation benchmarks and visual diagnostics evaluated on the test partition (N=40).
            </div>
        </div>
        """, unsafe_allow_html=True)

        # 4 Performance KPI Cards
        a1, a2, a3, a4 = st.columns(4)
        with a1:
            render_html(metric_card("Training R²", "0.891222", "89.12% Variance Explained"))
        with a2:
            render_html(metric_card("Testing R²", "0.858295", "85.83% Variance Explained"))
        with a3:
            render_html(metric_card("Training MSE", "2.437154", "Mean Squared Error (Lakhs²)"))
        with a4:
            render_html(metric_card("Testing MSE", "5.134780", "Mean Squared Error (Lakhs²)"))

        # Benchmark Comparison Table
        st.markdown("#### 📊 Benchmark Model Comparison")
        if os.path.exists("outputs/results.csv"):
            res_df = pd.read_csv("outputs/results.csv")
            st.dataframe(res_df, width="stretch", hide_index=True)
            st.caption(
                "Normal Equation and Batch Gradient Descent achieve exact numerical parity with scikit-learn LinearRegression down to machine precision."
            )

        # 4 Interactive Diagnostic Charts (2x2 Grid)
        st.markdown("#### 📈 Interactive Diagnostic Visualizations")
        fig1, fig2, fig3, fig4 = render_diagnostic_plots(y_te, y_pred_te, residuals_te, losses_gd, dark_mode)

        row1_c1, row1_c2 = st.columns(2)
        row1_c1.plotly_chart(fig1, width="stretch")
        row1_c2.plotly_chart(fig2, width="stretch")

        row2_c1, row2_c2 = st.columns(2)
        row2_c1.plotly_chart(fig3, width="stretch")
        row2_c2.plotly_chart(fig4, width="stretch")

        # Preserved Static Academic Plots
        with st.expander("🖼️ View Approved Static 200-DPI Academic Plots (As Generated by analysis.py)"):
            st.caption("These static high-resolution Matplotlib figures remain preserved in outputs/.")
            plots = [
                ("outputs/actual_vs_predicted.png", "Plot 1: Actual vs Predicted Price (N=40 Test Cars)"),
                ("outputs/residual_plot.png", "Plot 2: Residuals vs Predicted Price (Homoscedasticity)"),
                ("outputs/residual_distribution.png", "Plot 3: Residual Distribution & Normality Check"),
                ("outputs/gradient_descent_loss.png", "Plot 4: Gradient Descent Loss Convergence")
            ]
            row_a1, row_a2 = st.columns(2)
            if os.path.exists(plots[0][0]):
                row_a1.image(plots[0][0], caption=plots[0][1])
            if os.path.exists(plots[1][0]):
                row_a2.image(plots[1][0], caption=plots[1][1])
            row_b1, row_b2 = st.columns(2)
            if os.path.exists(plots[2][0]):
                row_b1.image(plots[2][0], caption=plots[2][1])
            if os.path.exists(plots[3][0]):
                row_b2.image(plots[3][0], caption=plots[3][1])

    # =========================================================================
    # SECTION 3: HOW IT WORKS
    # =========================================================================
    elif page == "How It Works":
        st.markdown("""
        <div class="hero-card">
            <h3 style="margin:0; font-weight:800;">Mathematical Architecture & Foundations</h3>
            <div style="font-size:0.85rem; opacity:0.85; margin-top:2px;">
                End-to-end mathematical derivations, matrix calculus, optimization mechanics, and population suitability rationale.
            </div>
        </div>
        """, unsafe_allow_html=True)

        # 6-Card Visual Pipeline Architecture
        st.markdown("#### 🔄 Machine Learning Pipeline Workflow")
        steps = [
            ("1. Raw Data", "301 Records"),
            ("2. Filtering", "101 Bikes Dropped"),
            ("3. Clean Cars", "198 Records"),
            ("4. Scaling", "Z-score (μ, σ)"),
            ("5. Solvers", "Normal Eq & GD"),
            ("6. Valuation", "Transparent OLS"),
        ]
        for col, (s_title, s_sub) in zip(st.columns(6), steps):
            col.markdown(f'<div class="workflow-step-card"><strong>{s_title}</strong><br><small>{s_sub}</small></div>', unsafe_allow_html=True)

        # 8 Expandable Mathematical Sections
        with st.expander("1. Multiple Linear Regression Formulation", expanded=True):
            st.markdown(r"""
            Multiple Linear Regression models the target variable $y$ (Selling Price in Lakhs INR)
            as a linear combination of $d = 8$ explanatory features with an intercept term:
            $$\hat{y} = \theta_0 + \sum_{j=1}^8 \theta_j z_j \equiv \beta_0 + \sum_{j=1}^8 \beta_j x_j$$
            
            **Distinction Between Intercepts:**
            - **Standardized Intercept ($\theta_0 = +6.443165$ L):** The expected selling price when all standardized features equal zero ($z_j = 0$), corresponding to a car possessing the sample mean of every attribute.
            - **Original-Units Intercept ($\beta_0 = -851.834335$ L):** The mathematical offset when raw physical inputs equal zero ($x_j = 0$, e.g. Year 0 A.D., ₹0 showroom price). Because Year 0 is physically nonexistent for cars, $\beta_0$ functions purely as an algebraic constant ($\beta_0 = \theta_0 - \sum \beta_j \mu_j$) enabling direct computation from unscaled inputs.
            
            The Mean Squared Error (MSE) objective function minimized over $n = 158$ training instances is:
            $$J(\boldsymbol{\theta}) = \frac{1}{n} \sum_{i=1}^n \left(y_i - \mathbf{x}_i^T \boldsymbol{\theta}\right)^2 = \frac{1}{n} \|\mathbf{y} - \mathbf{X}\boldsymbol{\theta}\|_2^2$$
            """)

        with st.expander("2. Feature Standardization (Z-score Scaling)"):
            st.markdown(r"""
            To eliminate numerical distortion caused by disparate feature scales (`Kms_Driven` up to 197,176 km vs binary indicators $\in \{0, 1\}$),
            features are standardized strictly using training partition mean ($\mu_j$) and standard deviation ($\sigma_j$):
            $$z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$$
            Parameters computed strictly on $N_{\text{train}} = 158$ passenger cars:
            - Manufacturing Year ($x_1$): $\mu = 2013.449$, $\sigma = 3.012$
            - Showroom Price ($x_2$): $\mu = 10.725$ L, $\sigma = 8.889$ L
            - Kilometres Driven ($x_3$): $\mu = 42,266$ km, $\sigma = 27,742$ km
            - Previous Owners ($x_4$): $\mu = 0.032$, $\sigma = 0.262$
            - Fuel Type Diesel ($x_5$): $\mu = 0.310$, $\sigma = 0.463$ (Reference: Petrol)
            - Fuel Type CNG ($x_6$): $\mu = 0.013$, $\sigma = 0.112$ (Reference: Petrol)
            - Seller Type Individual ($x_7$): $\mu = 0.025$, $\sigma = 0.157$ (Reference: Dealer)
            - Transmission Manual ($x_8$): $\mu = 0.880$, $\sigma = 0.325$ (Reference: Automatic)

            *Categorical Encoding & Full Rank:* Dropping one baseline per categorical feature prevents the dummy variable trap. Full rank ($\text{rank} = 9$) additionally requires that all categories have non-zero representation and no collinearity exists in the data matrix.
            """)

        with st.expander("3. Closed-Form Normal Equation"):
            st.markdown(r"""
            Setting the matrix gradient of the loss function to zero yields the closed-form global analytical minimum:
            $$\nabla_{\boldsymbol{\theta}} J(\boldsymbol{\theta}) = -\frac{2}{n} \mathbf{X}^T (\mathbf{y} - \mathbf{X}\boldsymbol{\theta}) = \mathbf{0}$$
            $$\mathbf{X}^T \mathbf{X} \boldsymbol{\theta} = \mathbf{X}^T \mathbf{y} \implies \boldsymbol{\theta} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$$
            Implemented via `np.linalg.solve(X.T @ X, X.T @ y)` for superior numerical stability over explicit matrix inversion.
            The design matrix is confirmed to have Full Rank ($9/9$) with a well-conditioned condition number $\kappa(\mathbf{X}) = 3.26$.
            """)

        with st.expander("4. Batch Gradient Descent"):
            st.markdown(r"""
            Batch Gradient Descent iteratively optimizes parameter weights along the negative gradient vector:
            $$\boldsymbol{\theta}^{(t+1)} = \boldsymbol{\theta}^{(t)} - \alpha \nabla_{\boldsymbol{\theta}} J\left(\boldsymbol{\theta}^{(t)}\right) = \boldsymbol{\theta}^{(t)} - \alpha \frac{2}{n} \mathbf{X}^T \left(\mathbf{X}\boldsymbol{\theta}^{(t)} - \mathbf{y}\right)$$
            Using learning rate $\alpha = 0.08$ and $T = 4000$ iterations, MSE loss converges down to $2.437154$ Lakhs$^2$,
            achieving exact numerical agreement with the Normal Equation optimum within $3.11 \times 10^{-15}$.
            """)

        with st.expander("5. Evaluation Metrics (MSE & R-squared)"):
            st.markdown(r"""
            - **Mean Squared Error (MSE):** Measures average squared deviation of predicted prices from actual values:
              $$\text{MSE} = \frac{1}{n} \sum_{i=1}^n (y_i - \hat{y}_i)^2$$
            - **Coefficient of Determination ($R^2$):** Measures the proportion of variance in vehicle prices explained by the linear model relative to the horizontal mean baseline:
              $$R^2 = 1 - \frac{\text{SS}_{\text{res}}}{\text{SS}_{\text{tot}}} = 1 - \frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{\sum_{i=1}^n (y_i - \bar{y})^2}$$
              Evaluated on the unseen test partition ($N=40$ passenger cars): $R^2 = 0.858295$ ($85.83\%$ explained variance), $\text{MSE} = 5.134780\text{ Lakhs}^2$ ($\text{RMSE} \approx ₹2,26,601$). Note that $R^2$ is an explained variance metric, not a percentage accuracy score.
            """)

        with st.expander("6. Residual Analysis & Diagnostics"):
            st.markdown(r"""
            Residual errors $e_i = y_i - \hat{y}_i$ quantify model deviation across the $N=40$ test cars:
            - **Residual Mean:** $-0.0389$ Lakhs INR (reflects empirical sample centering near zero on the test partition; a near-zero test residual mean does not prove structural unbiasedness).
            - **Residual Standard Deviation:** $2.2657$ Lakhs INR.
            - **Residual Skewness:** $+2.2039$ (indicates substantial right-skew and departure from Normality, driven primarily by the high-value outlier residual on Toyota Fortuner).
            - **Mean Squared Residual:** $5.134780$ Lakhs$^2$ (identically equals Test MSE to machine precision).
            """)

        with st.expander("7. Dataset Suitability & Two-Wheeler Exclusion Rationale"):
            st.markdown(r"""
            The original CarDekho dataset contains 301 raw records, of which **101 records are motorcycles and scooters** (Hero Splendor, Bajaj Pulsar, Royal Enfield, Honda Activa, etc.).
            All 101 two-wheelers are sold by individual sellers at low price points (₹20,000–₹1.5 Lakhs).
            Training a passenger car valuation model on this mixed population created artificial negative coefficients on individual sellers and skewed mileage depreciation.
            Excluding two-wheelers yields a pure population of **198 passenger cars** (158 train / 40 test).
            """)

        with st.expander("8. Model Limitations & Physical Scope"):
            st.markdown(r"""
            - **Category Sparsity:** Filtering out two-wheelers leaves only 5 cars sold by individuals (4 in training) and 2 CNG cars. OLS linear regression cannot reliably generalize categories with sparse representations.
            - **Unconstrained Linear Extrapolation:** Multiple Linear Regression hyperplanes lack non-negativity constraints ($y \ge 0$). While higher showroom price vehicles (e.g. ₹20–30 Lakhs) typically retain positive valuations even at advanced age or high mileage, budget entry-level cars with low showroom prices (e.g. ₹3–4 Lakhs) combined with older manufacturing years (e.g. 2003–2007) and heavy mileage can extrapolate into negative numbers. The platform transparently marks these as "Reliable valuation unavailable" while preserving the exact mathematical breakdown.
            - **Historical Benchmark Era:** The CarDekho dataset was scraped circa 2018. `Present_Price` reflects 2018 catalog ex-showroom prices and does not account for modern automotive inflation.
            """)

    # Universal Platform Footer
    st.markdown("""
    <div class="footer-bar">
        <span><strong>AutoValue</strong> • Swapnil Gaur | Roll No. 57 | Project No. 9</span>
        <span>Mathematical Foundations with Python • Master of Computer Applications (MCA)</span>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
