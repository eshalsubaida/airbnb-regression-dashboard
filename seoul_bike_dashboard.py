# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "altair==6.3.0",
#     "marimo>=0.26.1",
#     "numpy==2.5.5",
#     "pandas==3.1.2",
#     "pingouin==0.7.0",
#     "statsmodels==0.15.0",
# ]
# ///
import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import altair as alt
    import numpy as np
    import pingouin as pg
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    return alt, mo, np, pd, sm


@app.cell
def _(pd):
    url = "https://docs.google.com/spreadsheets/d/1WMfWMr8UfOBi8jp2SALlKIjfjMZ10kt3ICnBEJm-gpo/export?format=csv"

    df = pd.read_csv(url)
    return (df,)


@app.cell
def _(df):
    df


@app.cell
def _(df):
    ## Clean column names
    df_clean = df.copy()
    _cleaned_cols = []
    for _col in df_clean.columns:
        _name = (
            _col.strip()
            .replace("(°C)", "")
            .replace("(%)", "")
            .replace("(m/s)", "")
            .replace("(mm)", "")
            .replace("(cm)", "")
            .replace("(10m)", "")
            .replace("(MJ/m2)", "")
            .strip()
            .replace(" ", "_")
        )
        _cleaned_cols.append(_name)
    df_clean.columns = _cleaned_cols

    ## Member A Task 1: Drop rows where Functioning_Day == "No"
    df_clean = df_clean[df_clean["Functioning_Day"] == "Yes"].copy()

    ## Member A Task 2: Remove Dew_point_temperature, keep Temperature
    df_clean = df_clean.drop(columns=["Dew_point_temperature", "Functioning_Day"])
    return (df_clean,)


@app.cell
def _(df_clean):
    df_clean


@app.cell
def _(df_clean, np, pd):
    ## Parse Date and calendar fields
    df_clean["Date"] = pd.to_datetime(df_clean["Date"], dayfirst=True)
    df_clean["year"] = df_clean["Date"].dt.year
    df_clean["month"] = df_clean["Date"].dt.month
    df_clean["month_name"] = df_clean["Date"].dt.month_name()
    df_clean["weekday"] = df_clean["Date"].dt.dayofweek + 1
    df_clean["weekday_name"] = df_clean["Date"].dt.day_name()
    df_clean["day"] = df_clean["Date"].dt.day

    ## Cyclical features
    df_clean["hour_sin"] = np.sin(2 * np.pi * df_clean["Hour"] / 24)
    df_clean["hour_cos"] = np.cos(2 * np.pi * df_clean["Hour"] / 24)
    df_clean["dow_sin"] = np.sin(2 * np.pi * df_clean["weekday"] / 7)
    df_clean["dow_cos"] = np.cos(2 * np.pi * df_clean["weekday"] / 7)
    df_clean["month_sin"] = np.sin(2 * np.pi * df_clean["month"] / 12)
    df_clean["month_cos"] = np.cos(2 * np.pi * df_clean["month"] / 12)

    ## Member A Task 3: Encode categoricals & record exact reference categories
    _cat_cols = ["Seasons", "Holiday", "Hour"]
    reference_categories = {}
    for _col in _cat_cols:
        _sorted_vals = sorted(df_clean[_col].unique().tolist())
        reference_categories[_col] = _sorted_vals[0]

    df_encoded = pd.get_dummies(
        df_clean,
        columns=_cat_cols,
        drop_first=True,
        dtype=int,
    )

    ## Unit / Reference Category lookup for Member A Task 8 & Member B Task 1
    unit_or_ref = {
        "Temperature": "per 1 °C",
        "Humidity": "per 1 %",
        "Wind_speed": "per 1 m/s",
        "Visibility": "per 10 m",
        "Solar_Radiation": "per 1 MJ/m²",
        "Rainfall": "per 1 mm",
        "Snowfall": "per 1 cm",
    }
    for _col in df_encoded.columns:
        for _cat, _ref in reference_categories.items():
            if _col.startswith(f"{_cat}_"):
                unit_or_ref[_col] = f"ref: {_cat} = {_ref}"
    return df_encoded, reference_categories, unit_or_ref


@app.cell
def _(df_encoded):
    df_encoded


@app.cell
def _(reference_categories):
    reference_categories


@app.cell
def _(df_encoded, mo, pd):
    ## Collect numeric columns explicitly (excluding raw Date and text columns)
    _num_cols = []
    for _col in df_encoded.columns:
        if pd.api.types.is_numeric_dtype(df_encoded[_col]):
            _num_cols.append(_col)

    corr_matrix = df_encoded[_num_cols].corr().round(3)

    ## Sort correlations with Rented_Bike_Count from strongest positive to negative
    _target = "Rented_Bike_Count"
    bike_corr_df = (
        corr_matrix[[_target]]
        .drop(index=[_target])
        .rename(columns={_target: "corr_with_rentals"})
        .sort_values(by="corr_with_rentals", ascending=False)
        .reset_index()
        .rename(columns={"index": "feature"})
    )

    ## Check Temperature vs. Dew point correlation specifically if both exist
    _dew_note = ""
    if "Temperature" in corr_matrix.columns and "Dew_point_temperature" in corr_matrix.columns:
        _r_td = corr_matrix.loc["Temperature", "Dew_point_temperature"]
        _dew_note = f"\n\n**Temperature vs. Dew_point_temperature correlation:** `{_r_td}`"

    mo.vstack([
        mo.md(f"### Linear Correlations with Rented_Bike_Count{_dew_note}"),
        bike_corr_df,
    ])
    return (corr_matrix,)


@app.cell
def _(corr_matrix, mo, pd):
    ## Collect candidate predictor columns (all numeric columns except target and ID-like columns)
    _pred_cols = []
    for _col in corr_matrix.columns:
        if _col not in ["Rented_Bike_Count", "year", "day"]:
            _pred_cols.append(_col)

    ## Find every unique pair of predictors with high absolute correlation
    _high_pairs = []
    for _i in range(len(_pred_cols)):
        for _j in range(_i + 1, len(_pred_cols)):
            _c1 = _pred_cols[_i]
            _c2 = _pred_cols[_j]
            _r_val = float(corr_matrix.loc[_c1, _c2])
            if abs(_r_val) >= 0.65:
                _high_pairs.append({
                    "feature_1": _c1,
                    "feature_2": _c2,
                    "correlation": round(_r_val, 3),
                    "abs_corr": round(abs(_r_val), 3),
                })

    collinear_pairs_df = (
        pd.DataFrame(_high_pairs)
        .sort_values(by="abs_corr", ascending=False)
        .drop(columns=["abs_corr"])
        .reset_index(drop=True)
    )

    mo.vstack([
        mo.md("### Predictor Pairs with Strong Correlation (|r| >= 0.65)"),
        collinear_pairs_df,
    ])


@app.cell
def _():
    return


@app.cell
def _(df_encoded, mo, pd):
    _years = sorted(df_encoded["year"].unique().tolist())
    _year_rows = []

    for _yr in _years:
        _sub = df_encoded[df_encoded["year"] == _yr]["Rented_Bike_Count"]
        _year_rows.append({
            "year": int(_yr),
            "functioning_hours": int(len(_sub)),
            "mean_rentals": round(float(_sub.mean()), 1),
            "median_rentals": round(float(_sub.median()), 1),
            "total_rentals": int(_sub.sum()),
        })

    yearly_summary_df = pd.DataFrame(_year_rows)
    mo.vstack([
        mo.md("### Rented_Bike_Count Distribution by Year (Functioning Hours)"),
        yearly_summary_df,
    ])


@app.cell
def _():
    return


@app.cell
def _(df_encoded, mo):
    ## "Choose the predictors" checkbox menu + validation
    _excluded = {
        "Rented_Bike_Count", "Date", "month_name", "weekday_name",
        "year", "day", "month", "weekday",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
    }
    _candidates = [c for c in df_encoded.columns if c not in _excluded]

    predictor_checkboxes = mo.ui.dictionary(
        {c: mo.ui.checkbox(value=True, label=c) for c in _candidates}
    )

    mo.vstack([
        mo.md("### Choose the predictors"),
        mo.hstack(list(predictor_checkboxes.elements.values()), wrap=True),
    ])
    return (predictor_checkboxes,)


@app.cell
def _(df_encoded, mo, predictor_checkboxes, sm):
    selected = [k for k, is_checked in predictor_checkboxes.value.items() if is_checked]
    is_valid = len(selected) > 0

    def fit_models(selected_cols):
        X = sm.add_constant(df_encoded[selected_cols].astype(float), has_constant="add")
        y = df_encoded["Rented_Bike_Count"].astype(float)

        ## Fit Poisson GLM
        poisson_res = sm.GLM(y, X, family=sm.families.Poisson()).fit()
        lambda_pois = poisson_res.fittedvalues

        ## Task 5: Cameron-Trivedi overdispersion test & alpha estimate
        aux_y = ((y - lambda_pois) ** 2 - y) / lambda_pois
        aux_ols = sm.OLS(aux_y, lambda_pois).fit(cov_type="HC1")
        alpha_hat = max(float(aux_ols.params.iloc[0]), 1e-6)
        overdisp_t = float(aux_ols.tvalues.iloc[0])
        overdisp_p = float(aux_ols.pvalues.iloc[0])

        ## Task 6: Fit Negative Binomial GLM with estimated alpha
        nb_res = sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=alpha_hat)).fit()
        lambda_nb = nb_res.fittedvalues

        return {
            "poisson": poisson_res,
            "nb": nb_res,
            "alpha": alpha_hat,
            "overdisp_t": overdisp_t,
            "overdisp_p": overdisp_p,
            "lambda_poisson": lambda_pois,
            "lambda_nb": lambda_nb,
        }

    if not is_valid:
        model_results = None
        _banner = mo.callout(
            mo.md("⚠️ Select at least **one predictor** to run the models."),
            kind="warn",
        )
    else:
        model_results = fit_models(selected)
        _banner = mo.callout(
            mo.md(
                f"**Overdispersion Test:** α = `{model_results['alpha']:.4f}` "
                f"(t = `{model_results['overdisp_t']:.2f}`, p = `{model_results['overdisp_p']:.3e}`) — "
                f"Poisson and Negative Binomial models fitted on **{len(df_encoded)}** functioning hours."
            ),
            kind="info",
        )

    _banner
    return is_valid, model_results, selected


@app.cell
def _(df_encoded, is_valid, mo, model_results, np, pd, sm):
    if not is_valid or model_results is None:
        model_fit_df = None
        _view = mo.md("*Model fit table unavailable until predictors are selected.*")
    else:
        _y = df_encoded["Rented_Bike_Count"].astype(float)
        _X0 = np.ones((len(_y), 1))

        ## Null (intercept-only) log-likelihoods for McFadden R^2
        _ll_null_pois = float(sm.GLM(_y, _X0, family=sm.families.Poisson()).fit().llf)
        _ll_null_nb = float(
            sm.GLM(_y, _X0, family=sm.families.NegativeBinomial(alpha=model_results["alpha"]))
            .fit()
            .llf
        )

        _p_res = model_results["poisson"]
        _nb_res = model_results["nb"]

        _ll_p = float(_p_res.llf)
        _ll_nb = float(_nb_res.llf)

        _r2_p = 1.0 - (_ll_p / _ll_null_pois)
        _r2_nb = 1.0 - (_ll_nb / _ll_null_nb)

        model_fit_df = pd.DataFrame([
            {
                "Model": "Poisson GLM",
                "AIC": round(float(_p_res.aic), 2),
                "BIC": round(float(_p_res.bic_llf), 2),
                "Log_Likelihood": round(_ll_p, 2),
                "McFadden_R2": round(_r2_p, 4),
            },
            {
                "Model": f"Negative Binomial (alpha={model_results['alpha']:.4f})",
                "AIC": round(float(_nb_res.aic), 2),
                "BIC": round(float(_nb_res.bic_llf), 2),
                "Log_Likelihood": round(_ll_nb, 2),
                "McFadden_R2": round(_r2_nb, 4),
            },
        ])
        _view = model_fit_df

    mo.vstack([
        mo.md("### Model Fit Comparison"),
        _view,
    ])


@app.cell
def _(is_valid, mo, model_results, np, pd, unit_or_ref):
    def _fmt_p(p_val):
        if p_val < 0.0001:
            return "< 0.0001"
        return f"{p_val:.4f}"

    if not is_valid or model_results is None:
        coef_comparison_df = None
        _view = mo.md("*Coefficient table unavailable until predictors are selected.*")
    else:
        _p = model_results["poisson"]
        _nb = model_results["nb"]
        _terms = _p.params.index.tolist()

        _rows = []
        for _term in _terms:
            _p_coef = float(_p.params[_term])
            _p_se = float(_p.bse[_term])
            _p_pval = float(_p.pvalues[_term])
            _p_irr = float(np.exp(_p_coef))
            _p_pct = (_p_irr - 1.0) * 100.0

            _nb_coef = float(_nb.params[_term])
            _nb_se = float(_nb.bse[_term])
            _nb_pval = float(_nb.pvalues[_term])
            _nb_irr = float(np.exp(_nb_coef))
            _nb_pct = (_nb_irr - 1.0) * 100.0

            _rows.append({
                "term": _term,
                "unit_or_ref": "baseline intercept" if _term == "const" else unit_or_ref.get(_term, ""),
                "pois_coef": round(_p_coef, 4),
                "pois_SE": round(_p_se, 4),
                "pois_p": _fmt_p(_p_pval),
                "pois_exp_coef": round(_p_irr, 4),
                "pois_pct_change": round(_p_pct, 2),
                "nb_coef": round(_nb_coef, 4),
                "nb_SE": round(_nb_se, 4),
                "nb_p": _fmt_p(_nb_pval),
                "nb_exp_coef": round(_nb_irr, 4),
                "nb_pct_change": round(_nb_pct, 2),
            })

        coef_comparison_df = pd.DataFrame(_rows)
        _view = coef_comparison_df

    mo.vstack([
        mo.md("### Side-by-Side Coefficient & Effect-Size Table"),
        _view,
    ])
    return (coef_comparison_df,)


@app.cell
def _(alt, coef_comparison_df, is_valid, mo, pd):
    if not is_valid or coef_comparison_df is None:
        pct_change_charts_view = mo.md("*Select predictors to view percentage-change charts.*")
    else:
        _plot_df = coef_comparison_df[coef_comparison_df["term"] != "const"].copy()

        _long_rows = []
        for _, _r in _plot_df.iterrows():
            _long_rows.append({
                "term": _r["term"],
                "model": "Poisson",
                "pct_change": float(_r["pois_pct_change"]),
                "multiplier": float(_r["pois_exp_coef"]),
                "unit_or_ref": str(_r["unit_or_ref"]),
                "p_value": str(_r["pois_p"]),
            })
            _long_rows.append({
                "term": _r["term"],
                "model": "Negative Binomial",
                "pct_change": float(_r["nb_pct_change"]),
                "multiplier": float(_r["nb_exp_coef"]),
                "unit_or_ref": str(_r["unit_or_ref"]),
                "p_value": str(_r["nb_p"]),
            })

        _long_df = pd.DataFrame(_long_rows)
        _order = _plot_df["term"].tolist()

        _base = (
            alt.Chart(_long_df)
            .mark_bar()
            .encode(
                y=alt.Y("term:N", sort=_order, title="Predictor"),
                x=alt.X("pct_change:Q", title="Estimated % Change in Rentals"),
                color=alt.Color(
                    "model:N",
                    scale=alt.Scale(domain=["Poisson", "Negative Binomial"], range=["#6c9ebf", "#d95f02"]),
                    legend=None,
                ),
                tooltip=[
                    alt.Tooltip("term:N", title="Predictor"),
                    alt.Tooltip("model:N", title="Model"),
                    alt.Tooltip("pct_change:Q", title="% Change", format=".2f"),
                    alt.Tooltip("multiplier:Q", title="Multiplier exp(coef)", format=".4f"),
                    alt.Tooltip("unit_or_ref:N", title="Unit / Reference"),
                    alt.Tooltip("p_value:N", title="p-value"),
                ],
            )
        )

        _pois_bar = _base.transform_filter(alt.datum.model == "Poisson").properties(
            title="Poisson GLM (% Change)",
            width=350,
            height=500,
        )
        _nb_bar = _base.transform_filter(alt.datum.model == "Negative Binomial").properties(
            title="Negative Binomial GLM (% Change)",
            width=350,
            height=500,
        )

        pct_change_charts_view = mo.hstack([_pois_bar, _nb_bar], gap="medium")

    mo.vstack([
        mo.md("### How Each Condition Shifts Hourly Rentals (% Change)"),
        pct_change_charts_view,
    ])


@app.cell
def _(df_clean, df_encoded, is_valid, model_results, np, pd):
    if not is_valid or model_results is None:
        residuals_df = None
    else:
        _y = df_encoded["Rented_Bike_Count"].astype(float).to_numpy()
        _lam_p = np.asarray(model_results["lambda_poisson"], dtype=float)
        _lam_nb = np.asarray(model_results["lambda_nb"], dtype=float)
        _alpha = float(model_results["alpha"])

        ## Raw residuals: actual rentals minus model-predicted expected rentals
        _raw_p = _y - _lam_p
        _raw_nb = _y - _lam_nb

        ## Pearson residuals: divide raw error by each model's theoretical standard deviation
        ## Poisson Var(Y) = lambda; Negative Binomial Var(Y) = lambda + alpha * lambda^2
        _sd_p = np.sqrt(np.maximum(_lam_p, 1e-12))
        _sd_nb = np.sqrt(np.maximum(_lam_nb + _alpha * (_lam_nb ** 2), 1e-12))

        _pearson_p = _raw_p / _sd_p
        _pearson_nb = _raw_nb / _sd_nb

        _rain_col = df_clean["Rainfall (mm)"] if "Rainfall (mm)" in df_clean.columns else df_clean["Rainfall"]
        _weather_bucket = np.where(
            _rain_col > 0,
            "Rainy (> 0 mm)",
            np.where(df_clean["Temperature"] < 5, "Cold & Dry (< 5 °C)", "Mild & Dry"),
        )

        residuals_df = pd.DataFrame({
            "Rented_Bike_Count": _y,
            "Hour": df_clean["Hour"].to_numpy(),
            "Seasons": df_clean["Seasons"].to_numpy(),
            "Holiday": df_clean["Holiday"].to_numpy(),
            "Day_Type": np.where(df_clean["weekday"] >= 6, "Weekend", "Weekday"),
            "Weather_Condition": _weather_bucket,
            "lambda_poisson": _lam_p,
            "lambda_nb": _lam_nb,
            "raw_resid_poisson": _raw_p,
            "raw_resid_nb": _raw_nb,
            "pearson_resid_poisson": _pearson_p,
            "pearson_resid_nb": _pearson_nb,
            "abs_raw_resid_nb": np.abs(_raw_nb),
            "abs_pearson_resid_nb": np.abs(_pearson_nb),
        })
    return (residuals_df,)


@app.cell
def _(residuals_df):
    residuals_df


@app.cell
def _(mo):
    resid_group_dropdown = mo.ui.dropdown(
        options={
            "Hour of Day": "Hour",
            "Weather Condition": "Weather_Condition",
            "Day Type (Weekday / Weekend)": "Day_Type",
            "Season": "Seasons",
        },
        value="Hour of Day",
        label="Group residuals by",
    )

    resid_metric_dropdown = mo.ui.dropdown(
        options={
            "Pearson Residual (NB — standardized error)": "pearson_resid_nb",
            "Raw Residual (NB — actual minus predicted bikes)": "raw_resid_nb",
        },
        value="Pearson Residual (NB — standardized error)",
        label="Residual metric",
    )

    mo.hstack([resid_group_dropdown, resid_metric_dropdown], gap="medium")
    return resid_group_dropdown, resid_metric_dropdown


@app.cell
def _(
    alt,
    is_valid,
    mo,
    pd,
    resid_group_dropdown,
    resid_metric_dropdown,
    residuals_df,
):
    if not is_valid or residuals_df is None:
        resid_boxplot_view = mo.md("*Select predictors to view residual boxplots.*")
    else:
        _grp_col = resid_group_dropdown.value
        _val_col = resid_metric_dropdown.value
        _grp_encoding = "Hour:O" if _grp_col == "Hour" else f"{_grp_col}:N"

        ## Pass only the two needed columns to keep chart payload small
        _slim_df = residuals_df[[_grp_col, _val_col]].dropna()

        _zero_rule = (
            alt.Chart(pd.DataFrame({"y": [0.0]}))
            .mark_rule(strokeDash=[4, 4], color="#666666")
            .encode(y="y:Q")
        )

        _boxes = (
            alt.Chart(_slim_df)
            .mark_boxplot(extent=1.5, outliers=False, size=16)
            .encode(
                x=alt.X(_grp_encoding, title=resid_group_dropdown.selected_key),
                y=alt.Y(f"{_val_col}:Q", title=resid_metric_dropdown.selected_key),
                color=alt.value("#d95f02"),
            )
        )

        resid_boxplot_view = (
            (_zero_rule + _boxes)
            .properties(
                title=f"NB Residuals by {resid_group_dropdown.selected_key}",
                width=620,
                height=340,
            )
        )

    mo.vstack([
        mo.md("### Where Are Residuals Widest?"),
        resid_boxplot_view,
    ])


@app.cell
def _(is_valid, mo, np, pd, residuals_df):
    if not is_valid or residuals_df is None:
        worst_vs_peak_summary = None
        worst_vs_peak_view = mo.md("*Select predictors to inspect worst residuals and peak hours.*")
    else:
        def _summarize_group(df_in, col_name):
            _rows = []
            for _k, _g in df_in.groupby(col_name, observed=False):
                _raw = _g["raw_resid_nb"].to_numpy(dtype=float)
                _pear = _g["pearson_resid_nb"].to_numpy(dtype=float)
                _lam = _g["lambda_nb"].to_numpy(dtype=float)
                _q10, _q90 = np.percentile(_raw, [10, 90])
                _rows.append({
                    "group": str(_k),
                    "mean_pred_bikes": float(np.mean(_lam)),
                    "median_pearson": float(np.median(_pear)),
                    "iqr_pearson": float(np.percentile(_pear, 75) - np.percentile(_pear, 25)),
                    "mean_abs_raw_bikes": float(np.mean(np.abs(_raw))),
                    "raw_p10_to_p90_swing": float(_q90 - _q10),
                })
            return pd.DataFrame(_rows)

        _hour_df = _summarize_group(residuals_df, "Hour")
        _weath_df = _summarize_group(residuals_df, "Weather_Condition")
        _day_df = _summarize_group(residuals_df, "Day_Type")

        _peak_hours_df = _hour_df.sort_values("mean_pred_bikes", ascending=False).head(3)
        _worst_pearson_hours_df = _hour_df.sort_values("iqr_pearson", ascending=False).head(3)
        _worst_raw_hours_df = _hour_df.sort_values("mean_abs_raw_bikes", ascending=False).head(3)
        _worst_weather_row = _weath_df.sort_values("iqr_pearson", ascending=False).iloc[0]
        _worst_day_row = _day_df.sort_values("iqr_pearson", ascending=False).iloc[0]

        worst_vs_peak_summary = {
            "peak_hours": _peak_hours_df["group"].tolist(),
            "peak_mean_pred": float(_peak_hours_df["mean_pred_bikes"].mean()),
            "peak_swing_bikes": float(_peak_hours_df["raw_p10_to_p90_swing"].mean()),
            "worst_pearson_hours": _worst_pearson_hours_df["group"].tolist(),
            "worst_pearson_iqr": float(_worst_pearson_hours_df["iqr_pearson"].max()),
            "worst_raw_hours": _worst_raw_hours_df["group"].tolist(),
            "worst_raw_mae": float(_worst_raw_hours_df["mean_abs_raw_bikes"].max()),
            "worst_raw_swing": float(_worst_raw_hours_df["raw_p10_to_p90_swing"].max()),
            "worst_weather": str(_worst_weather_row["group"]),
            "worst_weather_swing": float(_worst_weather_row["raw_p10_to_p90_swing"]),
            "worst_day_type": str(_worst_day_row["group"]),
            "worst_day_swing": float(_worst_day_row["raw_p10_to_p90_swing"]),
        }

        _table_df = _hour_df.sort_values("group", key=lambda s: s.astype(int)).rename(columns={"group": "Hour"}).round(1)
        worst_vs_peak_view = mo.vstack([
            mo.md(
                f"**Peak predicted hours:** hours `{', '.join(worst_vs_peak_summary['peak_hours'])}` "
                f"(avg predicted `{worst_vs_peak_summary['peak_mean_pred']:.0f}` bikes/hr, "
                f"typical 10th–90th residual swing `{worst_vs_peak_summary['peak_swing_bikes']:.0f}` bikes). "
                f"**Widest raw misses:** hours `{', '.join(worst_vs_peak_summary['worst_raw_hours'])}` "
                f"(up to `{worst_vs_peak_summary['worst_raw_mae']:.0f}` mean abs. bikes error, "
                f"`{worst_vs_peak_summary['worst_raw_swing']:.0f}` bike swing). "
                f"**Highest Pearson spread:** `{worst_vs_peak_summary['worst_weather']}` and `{worst_vs_peak_summary['worst_day_type']}`."
            ),
            mo.ui.table(_table_df, selection=None),
        ])

    worst_vs_peak_view
    return (worst_vs_peak_summary,)


@app.cell
def _(coef_comparison_df, is_valid, mo, pd, worst_vs_peak_summary):
    if not is_valid or coef_comparison_df is None or worst_vs_peak_summary is None:
        q1_q2_summary_view = mo.md("*Select predictors above to generate the plain-language findings for Q1 and Q2.*")
    else:
        _effects = coef_comparison_df[coef_comparison_df["term"] != "const"].copy()
        _effects["nb_pct_num"] = pd.to_numeric(_effects["nb_pct_change"], errors="coerce")
        _effects = _effects.dropna(subset=["nb_pct_num"])

        _pos_df = _effects[_effects["nb_pct_num"] > 0].sort_values("nb_pct_num", ascending=False).head(3)
        _neg_df = _effects[_effects["nb_pct_num"] < 0].sort_values("nb_pct_num", ascending=True).head(3)

        _pos_lines = [
            f"- **{r['term']}**: **+{r['nb_pct_num']:.1f}%** rentals ({r['unit_or_ref']})"
            for _, r in _pos_df.iterrows()
        ]
        _neg_lines = [
            f"- **{r['term']}**: **{r['nb_pct_num']:.1f}%** rentals ({r['unit_or_ref']})"
            for _, r in _neg_df.iterrows()
        ]

        _pos_block = "\n".join(_pos_lines) if _pos_lines else "- *No positive demand drivers in current selection.*"
        _neg_block = "\n".join(_neg_lines) if _neg_lines else "- *No negative demand drivers in current selection.*"

        _peak_hrs = ", ".join(worst_vs_peak_summary["peak_hours"])
        _worst_raw_hrs = ", ".join(worst_vs_peak_summary["worst_raw_hours"])
        _worst_pear_hrs = ", ".join(worst_vs_peak_summary["worst_pearson_hours"])

        _q1_md = (
            "### Q1 · What drives hourly demand, and by how much?\n\n"
            "Holding other selected conditions constant, the Negative Binomial model estimates:\n\n"
            "**Biggest demand boosters:**\n"
            f"{_pos_block}\n\n"
            "**Biggest demand dampeners:**\n"
            f"{_neg_block}\n\n"
            "*Percentage changes come from (exp(coef) - 1) x 100 on the Negative Binomial GLM; "
            "hover over the bar charts above to compare multipliers and Poisson values.*"
        )

        _q2_md = (
            "### Q2 · When is demand hardest to predict?\n\n"
            f"- **Peak bike-count swings:** Demand peaks around hours **{_peak_hrs}** "
            f"(average predicted **{worst_vs_peak_summary['peak_mean_pred']:.0f}** bikes/hr). "
            f"Because spread grows with demand, busy hours have wider raw misses—highest around hours **{_worst_raw_hrs}**, "
            f"with a typical 10th–90th percentile residual swing of **{worst_vs_peak_summary['worst_raw_swing']:.0f}** bikes "
            f"(mean absolute error up to **{worst_vs_peak_summary['worst_raw_mae']:.0f}** bikes).\n"
            f"- **Worst relative fit:** On Pearson residuals, spread widens most during hours **{_worst_pear_hrs}**, "
            f"**{worst_vs_peak_summary['worst_weather']}** conditions (swing: **{worst_vs_peak_summary['worst_weather_swing']:.0f}** bikes), "
            f"and **{worst_vs_peak_summary['worst_day_type']}** periods (swing: **{worst_vs_peak_summary['worst_day_swing']:.0f}** bikes).\n"
            "- **Planning takeaway:** Keep the largest spare-bike buffer during peak commute hours for raw bike volume, "
            "and add contingency on rainy or weekend periods where relative surprises are wider."
        )

        q1_q2_summary_view = mo.vstack([
            mo.md(_q1_md),
            mo.md(_q2_md),
        ])
    return (q1_q2_summary_view,)


@app.cell
def _(q1_q2_summary_view):
    q1_q2_summary_view


@app.cell
def _(mo):
    mo.md("""
    # Group 2 · Seoul Shared Bikes: Demand Drivers, Uncertainty & Spare-Bike Planning
    **Members:** Eshal Subaida Nazar · Vrundavati Patel · Ko-Hsin Lo

    *An interactive decision-support dashboard comparing **Poisson** and **Negative Binomial** hourly rental models for Seoul's Transport Department.*
    """)


@app.cell
def _(
    alt,
    df_clean,
    df_encoded,
    is_valid,
    mo,
    model_results,
    np,
    pd,
    selected,
    sm,
):
    if not is_valid or model_results is None:
        sim_summary = None
        simulation_view = mo.md("*Select predictors above to run the 10,000-hour simulation.*")
    else:
        _spring_df = df_clean[df_clean["Seasons"] == "Spring"]
        _ref_df = _spring_df if len(_spring_df) > 0 else df_clean

        _scen_raw = {}
        for _col in df_clean.columns:
            if _col == "Rented_Bike_Count":
                continue
            elif _col == "Hour":
                _scen_raw[_col] = 8
            elif _col == "Seasons":
                _scen_raw[_col] = "Spring"
            elif _col == "Holiday":
                _scen_raw[_col] = "No Holiday"
            elif _col == "weekday":
                _scen_raw[_col] = 3
            elif pd.api.types.is_numeric_dtype(df_clean[_col]):
                _scen_raw[_col] = float(_ref_df[_col].median())
            else:
                _scen_raw[_col] = str(_ref_df[_col].mode().iloc[0])

        _scen_df = pd.DataFrame([_scen_raw])
        _cat_cols = ["Seasons", "Holiday", "Hour"]
        _scen_enc = pd.get_dummies(_scen_df, columns=_cat_cols, drop_first=True, dtype=int)

        _feat_cols = [
            c for c in selected
            if c in df_encoded.columns and pd.api.types.is_numeric_dtype(df_encoded[c])
        ]
        _scen_X = _scen_enc.reindex(columns=_feat_cols, fill_value=0)

        _pois_fit = model_results["poisson"]
        _nb_fit = model_results["nb"]
        _alpha = float(model_results["alpha"])

        _X_pred = sm.add_constant(_scen_X.astype(float), has_constant="add").reindex(
            columns=_pois_fit.model.exog_names,
            fill_value=0.0,
        )

        _lam_p = float(_pois_fit.predict(_X_pred).iloc[0])
        _lam_nb = float(_nb_fit.predict(_X_pred).iloc[0])

        _rng = np.random.default_rng(1)
        _pois_draws = _rng.poisson(_lam_p, size=10_000)
        _nb_draws = _rng.negative_binomial(
            n=1.0 / _alpha,
            p=1.0 / (1.0 + _alpha * _lam_nb),
            size=10_000,
        )

        _p05_p, _p95_p = np.percentile(_pois_draws, [5, 95])
        _p05_nb, _p95_nb = np.percentile(_nb_draws, [5, 95])

        sim_summary = {
            "lam_p": _lam_p,
            "lam_nb": _lam_nb,
            "alpha": _alpha,
            "p05_p": float(_p05_p),
            "p95_p": float(_p95_p),
            "width_p": float(_p95_p - _p05_p),
            "p05_nb": float(_p05_nb),
            "p95_nb": float(_p95_nb),
            "width_nb": float(_p95_nb - _p05_nb),
        }

        _interval_df = pd.DataFrame([
            {
                "Model": "Poisson GLM",
                "Expected Rentals (λ)": round(_lam_p, 1),
                "5th Percentile": round(float(_p05_p), 0),
                "95th Percentile": round(float(_p95_p), 0),
                "Middle 90% Width": round(float(_p95_p - _p05_p), 0),
            },
            {
                "Model": "Negative Binomial GLM",
                "Expected Rentals (λ)": round(_lam_nb, 1),
                "5th Percentile": round(float(_p05_nb), 0),
                "95th Percentile": round(float(_p95_nb), 0),
                "Middle 90% Width": round(float(_p95_nb - _p05_nb), 0),
            },
        ])

        _plot_df = pd.DataFrame({
            "Simulated Rentals": np.concatenate([_pois_draws[:2000], _nb_draws[:2000]]),
            "Model": ["Poisson"] * 2000 + ["Negative Binomial"] * 2000,
        })

        _sim_chart = (
                alt.Chart(_plot_df)
                .mark_bar(opacity=0.55, binSpacing=0)
                .encode(
                    x=alt.X("Simulated Rentals:Q", bin=alt.Bin(maxbins=45), title="Simulated Hourly Rentals"),
                    y=alt.Y("count():Q", stack=None, title="Simulated Hours (n = 2,000 per model)"),
                    color=alt.Color(
                        "Model:N",
                        scale=alt.Scale(domain=["Poisson", "Negative Binomial"], range=["#6c9ebf", "#d95f02"]),
                    ),
                    tooltip=[
                        alt.Tooltip("Model:N", title="Model"),
                        alt.Tooltip("count():Q", title="Simulated Hours"),
                    ],
                )
                .properties(
                    title="Spring Weekday at 08:00 · 10,000-Hour Simulation Comparison",
                    width=620,
                    height=300,
                )
            )

        simulation_view = mo.vstack([
            mo.md("### Q3 · Typical Scenario (Spring Weekday, 08:00): 10,000-Hour Simulation"),
            mo.ui.table(_interval_df, selection=None),
            _sim_chart,
        ])

    simulation_view
    return (sim_summary,)


@app.cell
def _():
    return


@app.cell
def _(is_valid, mo, sim_summary):
    if not is_valid or sim_summary is None:
        verdict_view = mo.md("*Select predictors above to generate the final planning verdict.*")
    else:
        _ratio = sim_summary["width_nb"] / max(sim_summary["width_p"], 1e-9)
        _verdict_md = f"""
    ### Which Model Should Seoul Use to Plan Spare Bikes?
    **Use the Negative Binomial model—not Poisson.**

    * **Multipliers vs. uncertainty:** Both models capture the same main drivers, but Poisson assumes variance equals the mean, producing overly tight ranges and exaggerating single-condition shifts when overdispersion (α = {sim_summary['alpha']:.4f}) is present.
    * **Spring weekday at 08:00:** Poisson gives **{sim_summary['lam_p']:.0f} expected rentals** with a middle 90% range of **{sim_summary['p05_p']:.0f}–{sim_summary['p95_p']:.0f} bikes** (width: **{sim_summary['width_p']:.0f} bikes**), whereas Negative Binomial gives **{sim_summary['lam_nb']:.0f} expected rentals** with a middle 90% range of **{sim_summary['p05_nb']:.0f}–{sim_summary['p95_nb']:.0f} bikes** (width: **{sim_summary['width_nb']:.0f} bikes**, **{_ratio:.1f}x wider**).

    ---

    ### Honest Verdict & Key Limitations
    1. **Rentals are not demand:** Completed rentals exclude riders who leave when stations are empty or full, so peak demand can be higher than observed counts.
    2. **Scope limits:** Data covers one year of citywide hourly counts in Seoul with no station-level breakdown, so it informs citywide timing and buffers rather than exact dock counts at individual stations.
    3. **Practical planning steps:** Pre-position spare bikes before morning and evening commute peaks using Negative Binomial upper percentiles, schedule fleet maintenance during rainy hours, and log empty/full dock events.
    """
        verdict_view = mo.md(_verdict_md)

    verdict_view


@app.cell
def _():
    return


@app.cell
def _(
    alt,
    coef_comparison_df,
    df_clean,
    df_encoded,
    is_valid,
    mo,
    model_results,
    np,
    pd,
    q1_q2_summary_view,
    resid_group_dropdown,
    resid_metric_dropdown,
    residuals_df,
    selected,
    sim_summary,
    sm,
):
    _header = mo.md("""
    # Group 2 · Seoul Shared Bikes Dashboard
    **Members:** Eshal Subaida Nazar · Vrundavati Patel · Ko-Hsin Lo  
    *Interactive decision-support dashboard comparing **Poisson** and **Negative Binomial** hourly rental models for Seoul's Transport Department.*
    """)

    if not is_valid or model_results is None:
        dashboard_view = mo.vstack([
            _header,
            mo.callout(mo.md("⚠️ Select at least **one predictor** above to run the models."), kind="warn"),
        ])
    else:
        _y = df_encoded["Rented_Bike_Count"].astype(float)
        _X0 = np.ones((len(_y), 1))
        _ll_null_pois = float(sm.GLM(_y, _X0, family=sm.families.Poisson()).fit().llf)
        _ll_null_nb = float(
            sm.GLM(_y, _X0, family=sm.families.NegativeBinomial(alpha=model_results["alpha"]))
            .fit()
            .llf
        )
        _p_res = model_results["poisson"]
        _nb_res = model_results["nb"]
        _fit_df = pd.DataFrame([
            {
                "Model": "Poisson GLM",
                "AIC": round(float(_p_res.aic), 2),
                "BIC": round(float(_p_res.bic_llf), 2),
                "Log_Likelihood": round(float(_p_res.llf), 2),
                "McFadden_R2": round(1.0 - (float(_p_res.llf) / _ll_null_pois), 4),
            },
            {
                "Model": f"Negative Binomial (alpha={model_results['alpha']:.4f})",
                "AIC": round(float(_nb_res.aic), 2),
                "BIC": round(float(_nb_res.bic_llf), 2),
                "Log_Likelihood": round(float(_nb_res.llf), 2),
                "McFadden_R2": round(1.0 - (float(_nb_res.llf) / _ll_null_nb), 4),
            },
        ])

        _ratio = sim_summary["width_nb"] / max(sim_summary["width_p"], 1e-9)
        _kpis = mo.hstack([
            mo.callout(mo.md(f"**Overdispersion (α)**\n\n`{model_results['alpha']:.4f}`"), kind="info"),
            mo.callout(mo.md(f"**Spring Wed 08:00 (NB)**\n\n`{sim_summary['lam_nb']:.0f}` bikes/hr"), kind="info"),
            mo.callout(mo.md(f"**NB 90% Buffer Width**\n\n`{sim_summary['width_nb']:.0f}` bikes (`{_ratio:.1f}x` Poisson)"), kind="info"),
        ], widths="equal", gap="medium")

    # --- Seasonal & Monthly Tab ---
        _month_season_df = (
            df_clean.groupby(["month", "month_name", "Seasons"], as_index=False)["Rented_Bike_Count"]
            .agg(
                mean_rentals="mean",
                total_rentals="sum",
                hours="count",
            )
            .sort_values("month")
        )
        _month_season_df["mean_rentals"] = _month_season_df["mean_rentals"].round(1)

        _month_order = [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ]

        _month_season_chart = (
            alt.Chart(_month_season_df)
            .mark_bar()
            .encode(
                x=alt.X("month_name:N", sort=_month_order, title="Month"),
                y=alt.Y("mean_rentals:Q", title="Average Hourly Rentals"),
                color=alt.Color("Seasons:N", title="Season"),
                tooltip=[
                    alt.Tooltip("month_name:N", title="Month"),
                    alt.Tooltip("Seasons:N", title="Season"),
                    alt.Tooltip("mean_rentals:Q", title="Avg Rentals/hr", format=".1f"),
                    alt.Tooltip("total_rentals:Q", title="Total Rentals", format=","),
                    alt.Tooltip("hours:Q", title="Functioning Hours", format=","),
                ],
            )
            .properties(
                title="Average Hourly Rentals by Month (Colored by Season)",
                width=660,
                height=340,
            )
        )

        _top_row = _month_season_df.sort_values("mean_rentals", ascending=False).iloc[0]
        _season_tab = mo.vstack([
            mo.md(
                f"### Monthly Usage Colored by Season\n"
                f"Highest average hourly demand appears in **{_top_row['month_name']}** "
                f"(**{_top_row['Seasons']}**, `{_top_row['mean_rentals']}` bikes/hr avg)."
            ),
            _month_season_chart,
        ])
        # --- Q1: Demand Drivers ---
        _effects = coef_comparison_df[coef_comparison_df["term"] != "const"].copy()
        _long_rows = []
        for _, _r in _effects.iterrows():
            _long_rows.append({
                "term": _r["term"], "model": "Poisson",
                "pct_change": float(_r["pois_pct_change"]), "multiplier": float(_r["pois_exp_coef"]),
                "unit_or_ref": str(_r["unit_or_ref"]), "p_value": str(_r["pois_p"]),
            })
            _long_rows.append({
                "term": _r["term"], "model": "Negative Binomial",
                "pct_change": float(_r["nb_pct_change"]), "multiplier": float(_r["nb_exp_coef"]),
                "unit_or_ref": str(_r["unit_or_ref"]), "p_value": str(_r["nb_p"]),
            })
        _long_df = pd.DataFrame(_long_rows)
        _order = _effects["term"].tolist()

        _base = (
            alt.Chart(_long_df)
            .mark_bar()
            .encode(
                y=alt.Y("term:N", sort=_order, title="Predictor"),
                x=alt.X("pct_change:Q", title="Estimated % Change in Rentals"),
                color=alt.Color("model:N", scale=alt.Scale(domain=["Poisson", "Negative Binomial"], range=["#6c9ebf", "#d95f02"]), legend=None),
                tooltip=[
                    alt.Tooltip("term:N", title="Predictor"),
                    alt.Tooltip("model:N", title="Model"),
                    alt.Tooltip("pct_change:Q", title="% Change", format=".2f"),
                    alt.Tooltip("multiplier:Q", title="Multiplier exp(coef)", format=".4f"),
                    alt.Tooltip("unit_or_ref:N", title="Unit / Reference"),
                    alt.Tooltip("p_value:N", title="p-value"),
                ],
            )
        )
        _q1_panel = mo.vstack([
                q1_q2_summary_view,
                mo.hstack([
                    _base.transform_filter(alt.datum.model == "Poisson").properties(title="Poisson (% Change)", width=350, height=440),
                    _base.transform_filter(alt.datum.model == "Negative Binomial").properties(title="Negative Binomial (% Change)", width=350, height=440),
                ], gap="medium"),
                mo.ui.table(coef_comparison_df, selection=None),
            ])

        # --- Q2: Residuals & Spread ---
        _grp_col = resid_group_dropdown.value
        _val_col = resid_metric_dropdown.value
        _grp_enc = "Hour:O" if _grp_col == "Hour" else f"{_grp_col}:N"
        _slim_df = residuals_df[[_grp_col, _val_col]].dropna()

        _q2_box = (
            (
                alt.Chart(pd.DataFrame({"y": [0.0]}))
                .mark_rule(strokeDash=[4, 4], color="#666666")
                .encode(y="y:Q")
                + alt.Chart(_slim_df)
                .mark_boxplot(extent=1.5, outliers=False, size=16)
                .encode(
                    x=alt.X(_grp_enc, title=resid_group_dropdown.selected_key),
                    y=alt.Y(f"{_val_col}:Q", title=resid_metric_dropdown.selected_key),
                    color=alt.value("#d95f02"),
                )
            )
            .properties(
                title=f"NB Residuals by {resid_group_dropdown.selected_key}",
                width=640,
                height=300,
            )
        )

        _q2_panel = mo.vstack([
            mo.hstack([resid_group_dropdown, resid_metric_dropdown], gap="medium"),
            _q2_box,
        ])

        # --- Q3: 10,000-Hour Simulation & Verdict ---
        _spring_df = df_clean[df_clean["Seasons"] == "Spring"]
        _ref_df = _spring_df if len(_spring_df) > 0 else df_clean
        _scen_raw = {}
        for _col in df_clean.columns:
            if _col == "Rented_Bike_Count":
                continue
            elif _col == "Hour":
                _scen_raw[_col] = 8
            elif _col == "Seasons":
                _scen_raw[_col] = "Spring"
            elif _col == "Holiday":
                _scen_raw[_col] = "No Holiday"
            elif _col == "weekday":
                _scen_raw[_col] = 3
            elif pd.api.types.is_numeric_dtype(df_clean[_col]):
                _scen_raw[_col] = float(_ref_df[_col].median())
            else:
                _scen_raw[_col] = str(_ref_df[_col].mode().iloc[0])

        _scen_enc = pd.get_dummies(pd.DataFrame([_scen_raw]), columns=["Seasons", "Holiday", "Hour"], drop_first=True, dtype=int)
        _feat_cols = [c for c in selected if c in df_encoded.columns and pd.api.types.is_numeric_dtype(df_encoded[c])]
        _X_pred = sm.add_constant(_scen_enc.reindex(columns=_feat_cols, fill_value=0).astype(float), has_constant="add").reindex(
            columns=_p_res.model.exog_names, fill_value=0.0
        )
        _lam_p = float(_p_res.predict(_X_pred).iloc[0])
        _lam_nb = float(_nb_res.predict(_X_pred).iloc[0])
        _alpha = float(model_results["alpha"])
        _rng = np.random.default_rng(1)
        _pois_draws = _rng.poisson(_lam_p, size=10_000)
        _nb_draws = _rng.negative_binomial(n=1.0 / _alpha, p=1.0 / (1.0 + _alpha * _lam_nb), size=10_000)

        _sim_plot_df = pd.DataFrame({
            "Simulated Rentals": np.concatenate([_pois_draws[:2000], _nb_draws[:2000]]),
            "Model": ["Poisson"] * 2000 + ["Negative Binomial"] * 2000,
        })
        _sim_chart = (
            alt.Chart(_sim_plot_df)
            .mark_bar(opacity=0.55, binSpacing=0)
            .encode(
                x=alt.X("Simulated Rentals:Q", bin=alt.Bin(maxbins=45), title="Simulated Hourly Rentals"),
                y=alt.Y("count():Q", stack=None, title="Simulated Hours (n = 2,000 per model)"),
                color=alt.Color("Model:N", scale=alt.Scale(domain=["Poisson", "Negative Binomial"], range=["#6c9ebf", "#d95f02"])),
                tooltip=[alt.Tooltip("Model:N"), alt.Tooltip("count():Q", title="Simulated Hours")],
            )
            .properties(title="Spring Weekday at 08:00 · 10,000-Hour Simulation", width=640, height=300)
        )

        _q3_panel = mo.vstack([
            _sim_chart,
            mo.ui.table(_fit_df, selection=None),
            mo.md(f"""
            ### Verdict: Use Negative Binomial for Spare-Bike Planning
            * **Spring weekday at 08:00:** Poisson gives **{sim_summary['lam_p']:.0f}** expected rentals (90% range **{sim_summary['p05_p']:.0f}–{sim_summary['p95_p']:.0f}**, width **{sim_summary['width_p']:.0f}**), while Negative Binomial gives **{sim_summary['lam_nb']:.0f}** expected rentals (90% range **{sim_summary['p05_nb']:.0f}–{sim_summary['p95_nb']:.0f}**, width **{sim_summary['width_nb']:.0f}** — **{_ratio:.1f}x wider**).
            * **Limitations & Actions:** Completed rentals censor unmet demand at empty/full docks, and citywide hourly totals lack station-level granularity. Pre-position spare bikes before morning and evening commute peaks using NB upper percentiles, maintain fleet during rain, and log empty/full dock events.
            """),
        ])

        dashboard_view = mo.vstack([
            _header,
            _kpis,
            mo.tabs({
                "Q1 · Demand Drivers": _q1_panel,
                "Q2 · Residuals & Spread": _q2_panel,
                "Q3 · 10k Simulation & Verdict": _q3_panel,
                "Seasons & Months": _season_tab,
            }),
        ])

    dashboard_view


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
