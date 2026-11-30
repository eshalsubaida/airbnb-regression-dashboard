# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "altair==6.3.0",
#     "marimo>=0.26.0",
#     "numpy==2.5.5",
#     "openpyxl==3.1.5",
#     "pandas==3.1.1",
#     "pingouin==0.7.0",
#     "statsmodels==0.15.0",
# ]
# ///
import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import altair as alt
    import numpy as np
    import pingouin as pg
    import statsmodels.api as sm

    return alt, mo, np, pd, pg, sm


@app.cell
def _(pd):
    base_url = "https://docs.google.com/spreadsheets/d/"
    doc_id = "1ecopK6oyyb4d_7-QLrCr8YlgFrCetHU7-VQfnYej7JY/"
    format_doc = "export/format=excel"

    url = base_url + doc_id + format_doc

    excel_file = pd.ExcelFile(url)
    return (excel_file,)


@app.cell
def _(excel_file, pd):
    dfs = []

    for sheet in excel_file.sheet_names:
        _df = excel_file.parse(sheet)
        _df["city"] = sheet.split("_")[0]
        _df["type_of_day"] = sheet.split("_")[1]
        dfs.append(_df)

    df = pd.concat(dfs, ignore_index=True)
    return (df,)


@app.cell
def _(df, np, pd):
    df_cleaned = df.copy()

    df_cleaned = df_cleaned.drop_duplicates().dropna().reset_index(drop=True)

    df_cleaned["price"] = df_cleaned["realSum"]/2

    df_cleaned["log_price"] = np.log(df_cleaned["price"])


    df_cleaned["host_is_superhost"] = df_cleaned["host_is_superhost"].astype(int)

    cols_to_drop = [
        "Unnamed: 0",
        "room_shared",
        "room_private",
        "attr_index",
        "rest_index",
        "lng", 
        "lat",
        "realSum"
    ]
    df_cleaned = df_cleaned.drop(
        columns=[c for c in cols_to_drop]
    )

    ##
    exclude_for_corr = ["log_price"]
    num_predictors = [
        c
        for c in df_cleaned.select_dtypes(include=[np.number]).columns
        if c not in exclude_for_corr
    ]

    corr_matrix = df_cleaned[num_predictors].corr()

    high_corr = []
    for i in range(len(corr_matrix.columns)):
      for j in range(i + 1, len(corr_matrix.columns)):
        r = corr_matrix.iloc[i, j]
        if abs(r) > 0.5:
          high_corr.append({
              "Var 1": corr_matrix.columns[i],
              "Var 2": corr_matrix.columns[j],
              "r": round(r, 3),
          })

    pd.DataFrame(high_corr)

    df_cleaned = df_cleaned.drop(columns= ['cleanliness_rating'])
    return (df_cleaned,)


@app.cell
def _(df_cleaned, pd):
    city_order = [
        "london",
        "amsterdam",
        "athens",
        "barcelona",
        "berlin",
        "budapest",
        "lisbon",
        "paris",
        "rome",
        "vienna",
    ]
    df_cleaned["city"] = pd.Categorical(
        df_cleaned["city"], categories=city_order, ordered=True
    )
    df_model = df_cleaned.copy()

    df_model = pd.get_dummies(
        df_model,
        columns=["room_type", "city", "type_of_day"],
        drop_first=True,
        dtype=int,
    )
    return (df_model,)


@app.cell
def _(alt, df_cleaned, np):
    city_eda = (
        df_cleaned.groupby("city", observed=False)
        .agg(
            listings=("log_price", "count"),
            median_log_price=("log_price", "median"),
            mean_log_price=("log_price", "mean"),
            median_price=("log_price", lambda s: np.exp(s.median())),
        )
        .reset_index()
        .sort_values("median_log_price", ascending=False)
    )


    city_order_by_median = city_eda["city"].tolist()

    city_boxplot = (
        alt.Chart(df_cleaned)
        .mark_boxplot(size=22)
        .encode(
            x=alt.X(
                "city:N",
                sort=city_order_by_median,
                title="City",
            ),
            y=alt.Y(
                "log_price:Q",
                title="log_price",
                scale=alt.Scale(zero=False),
            ),
            color=alt.Color("city:N", legend=None),
            tooltip=[
                alt.Tooltip("city:N", title="City"),
                alt.Tooltip("median(log_price):Q", title="Median log_price", format=".2f"),
            ],
        )
        .properties(
            title="log_price Distribution Across 10 Cities",
            width=520,
            height=280,
        )
    )


@app.cell
def _(mo):
    # turns a pingouin table into  y = b0 + b1 · x1 + ...
    # keep: only show these terms (for the state model); extra: text added at the end
    def formula_md(model, y, keep=None, extra=""):
        terms = ""
        for name, coef in zip(model["names"], model["coef"]):
            if keep is not None and name not in keep:
                continue
            if name == "Intercept":
                intercept = f"{coef:.2f}"
            else:
                sign = "-" if coef < 0 else "+"
                label = name.replace("_", r"\_")
                terms += f" {sign} {abs(coef):.2f} \\cdot \\text{{{label}}}"
        y_label = y.replace("_", r"\_")
        return mo.md(f"$$\\text{{{y_label}}} = {intercept}{terms}{extra}$$")

    return (formula_md,)


@app.cell
def _(df_model, np, pd, pg):
    room_cols = [c for c in df_model.columns if c.startswith("room_type_")]
    city_cols = [c for c in df_model.columns if c.startswith("city_")]
    day_cols = [c for c in df_model.columns if c.startswith("type_of_day_")]


    for col in room_cols:
      df_model[f"dist_x_{col}"] = df_model["dist"] * df_model[col]

    inter_cols = [f"dist_x_{col}" for col in room_cols]
    y = df_model["log_price"]


    x1_cols = ["dist", "person_capacity"] + room_cols
    multimodel1 = pg.linear_regression(df_model[x1_cols], y)


    x2_cols = x1_cols + ["multi", "biz"] + day_cols + city_cols
    multimodel2 = pg.linear_regression(df_model[x2_cols], y)


    x3_cols = x2_cols + inter_cols
    multimodel3 = pg.linear_regression(df_model[x3_cols], y)

    extra_cols = [
        "bedrooms",
        "metro_dist",
        "guest_satisfaction_overall",
        "host_is_superhost",
        "attr_index_norm",
        "rest_index_norm",
    ]

    x4_cols = list(
        dict.fromkeys(
            [
                c
                for c in (x3_cols + extra_cols)
                if c in df_model.columns and c not in ["log_price", "price"]
            ]
        )
    )

    multimodel4 = pg.linear_regression(df_model[x4_cols], y)


    model_summary = pd.DataFrame({
        "model": [
            "m1 (Base:location, capacity & room type)",
            "m2 (+city, host scale & day)",
            "m3 (+dist x room_type)",
            "m4 (+all remaining predictors)",
        ],
        "r2": [
            multimodel1["r2"].iloc[0],
            multimodel2["r2"].iloc[0],
            multimodel3["r2"].iloc[0],
            multimodel4["r2"].iloc[0],
        ],
        "adj_r2": [
            multimodel1["adj_r2"].iloc[0],
            multimodel2["adj_r2"].iloc[0],
            multimodel3["adj_r2"].iloc[0],
            multimodel4["adj_r2"].iloc[0],
        ],
    })

    multimodel4


    coef_pct = multimodel4[["names", "coef", "se", "pval", "r2", "adj_r2"]].copy()
    coef_pct["pct_change"] = (np.exp(coef_pct["coef"]) - 1) * 100
    return multimodel4, x4_cols


@app.cell
def _(formula_md, multimodel4):
    formula = formula_md(multimodel4, "price_log")


@app.cell
def _(alt, diag_model, mo, np, pd):
    # ==========================================
    # OVERVIEW DASHBOARD
    # ==========================================

    # Extract city coefficients directly from Model 4
    city_data = pd.DataFrame({
        "names": diag_model.params.index,
        "coef": diag_model.params.values
    })

    city_data = city_data[
        city_data["names"].str.startswith("city_")
    ].copy()

    city_data["pct_change"] = (
        np.exp(city_data["coef"]) - 1
    ) * 100

    city_data["city"] = (
        city_data["names"]
        .str.replace("city_", "", regex=False)
        .str.title()
    )

    # ------------------------------------------
    # City comparison chart (UNCHANGED SIZE)
    # ------------------------------------------

    bars = (
        alt.Chart(city_data)
        .mark_bar()
        .encode(
            x=alt.X(
                "pct_change:Q",
                title="Price difference vs London (%)",
                scale=alt.Scale(domain=[-80, 80])
            ),
            y=alt.Y("city:N", sort="-x", title=None),
            color=alt.condition(
                alt.datum.pct_change > 0,
                alt.value("#58B783"),
                alt.value("#F29BB5")
            ),
            tooltip=[
                alt.Tooltip("city:N", title="City"),
                alt.Tooltip(
                    "pct_change:Q",
                    title="Price difference (%)",
                    format=".1f"
                )
            ]
        )
    )

    labels = (
        alt.Chart(city_data)
        .mark_text(fontSize=12, fontWeight="bold")
        .encode(
            x="pct_change:Q",
            y=alt.Y("city:N", sort="-x"),
            text=alt.Text("pct_change:Q", format=".1f"),
            color=alt.value("#17233C")
        )
    )

    zero_line = (
        alt.Chart(pd.DataFrame({"x": [0]}))
        .mark_rule(color="#374151", strokeWidth=1)
        .encode(x="x:Q")
    )

    city_chart = (
        (bars + labels + zero_line)
        .properties(
            title="Airbnb price differences across cities (relative to London)",
            width=480,
            height=380
        )
    )

    # ------------------------------------------
    # KPI cards
    # ------------------------------------------

    kpi_cards = mo.md("""
    <div style="display:flex;gap:5px;width:100%;">

    <div style="flex:1;background:#E5F2FF;padding:7px;border-radius:7px;text-align:center;">
    <div style="font-size:13px;font-weight:600;color:#20334F;">Amsterdam</div>
    <div style="font-size:23px;font-weight:800;color:#16803D;">+65.3%</div>
    <div style="font-size:12px;color:#334155;">vs London</div>
    </div>

    <div style="flex:1;background:#FCE8EF;padding:7px;border-radius:7px;text-align:center;">
    <div style="font-size:13px;font-weight:600;color:#20334F;">Athens</div>
    <div style="font-size:23px;font-weight:800;color:#C91F45;">−60.6%</div>
    <div style="font-size:12px;color:#334155;">vs London</div>
    </div>

    <div style="flex:1;background:#FFF3DF;padding:7px;border-radius:7px;text-align:center;">
    <div style="font-size:13px;font-weight:600;color:#20334F;">Shared room*</div>
    <div style="font-size:23px;font-weight:800;color:#D65A32;">−61.0%</div>
    <div style="font-size:12px;color:#334155;">vs entire home</div>
    </div>

    <div style="flex:1;background:#E3F5EB;padding:7px;border-radius:7px;text-align:center;">
    <div style="font-size:13px;font-weight:600;color:#20334F;">Hosts with 5+ offers</div>
    <div style="font-size:23px;font-weight:800;color:#176B35;">+12.1%</div>
    <div style="font-size:12px;color:#334155;">vs 1 offer</div>
    </div>

    </div>
    """)

    # ------------------------------------------
    # Policy boxes
    # ------------------------------------------

    policy_cards = mo.md("""
    <div style="background:#E3F5EB;padding:8px;border-radius:7px;margin-bottom:4px;font-size:14px;line-height:1.4;">
    <strong style="color:#176B35;">✓ What the data supports</strong><br>
    Listings from hosts with multiple offers are associated with higher prices than listings from hosts with one offer.
    </div>

    <div style="background:#FFF3DF;padding:8px;border-radius:7px;margin-bottom:4px;font-size:14px;line-height:1.4;">
    <strong style="color:#984800;">⚠ What is less clear</strong><br>
    City-centre distance is not significantly associated with price overall, and the relationship may vary by room type.
    </div>

    <div style="background:#E5EDFF;padding:8px;border-radius:7px;font-size:14px;line-height:1.4;">
    <strong style="color:#1D3E9A;">ⓘ What we cannot conclude</strong><br>
    This snapshot cannot establish rising rents, displacement or whether Airbnb directly causes gentrification.
    </div>
    """)

    # ------------------------------------------
    # Chart reading note
    # ------------------------------------------

    city_reading_note = mo.md("""
    <div style="font-size:12px;">
    <strong>How to read this:</strong> Differences compared with London, holding other factors constant. Green = higher; pink = lower.
    </div>
    """)

    # ------------------------------------------
    # Overview layout
    # ------------------------------------------

    overview = mo.vstack([
        kpi_cards,

        mo.hstack([
            city_chart,
            mo.vstack([
                mo.md("### What does this mean for gentrification?"),
                policy_cards
            ], heights="stretch")
        ], gap=1),

        city_reading_note,

        mo.md("""
        <div style="display:flex;align-items:center;gap:8px;background:#EEF3FA;padding:8px;border-radius:7px;font-size:13px;">
        <div style="font-weight:bold;white-space:nowrap;">Model at a glance</div>
        <div style="flex:1;">Model 4 explains <strong>65.9%</strong> of price variation (Adjusted R² = 0.659).</div>
        </div>
        """),

        mo.md("""
        <div style="font-size:11px;">
        *Room-type effects show price differences relative to entire homes at 0 km from the city centre. Interaction terms indicate how these differences change with distance.
        </div>
        """)
    ], gap=0.5)
    return (overview,)


@app.cell
def _(alt, diag_model, mo, np, pd):
    # ==========================================
    # PRICE DRIVERS DASHBOARD — MODEL 4
    # ==========================================

    # Extract coefficients directly from Model 4
    drivers = pd.DataFrame({
        "names": diag_model.params.index,
        "coef": diag_model.params.values
    })

    drivers = drivers[
        drivers["names"].isin([
            "person_capacity",
            "bedrooms",
            "room_type_Private room",
            "room_type_Shared room",
            "multi",
            "biz",
            "type_of_day_weekends",
            "metro_dist",
            "host_is_superhost",
            "guest_satisfaction_overall",
            "attr_index_norm",
            "rest_index_norm",
            "dist",
            "dist_x_room_type_Private room",
            "dist_x_room_type_Shared room"
        ])
    ].copy()

    drivers["pct_change"] = (
        np.exp(drivers["coef"]) - 1
    ) * 100

    # ------------------------------------------
    # Friendly labels
    # ------------------------------------------

    driver_labels = {
        "person_capacity": "Guest capacity (per additional guest)",
        "bedrooms": "Bedrooms (per additional bedroom)",
        "room_type_Private room": "Private room (vs entire home)*",
        "room_type_Shared room": "Shared room (vs entire home)*",
        "multi": "Multi-listing host (2–4 offers)",
        "biz": "Hosts with 5+ offers",
        "type_of_day_weekends": "Weekend (vs weekdays)",
        "metro_dist": "Metro distance (per km)",
        "host_is_superhost": "Superhost",
        "guest_satisfaction_overall": "Guest satisfaction (per point)",
        "attr_index_norm": "Attraction index (per point)",
        "rest_index_norm": "Restaurant index (per point)",
        "dist": "Distance to centre (entire home, per km)*",
        "dist_x_room_type_Private room": "Distance interaction: private room",
        "dist_x_room_type_Shared room": "Distance interaction: shared room"
    }

    drivers["label"] = drivers["names"].map(driver_labels)

    # Sort by estimated effect
    drivers = drivers.sort_values("pct_change")

    # ------------------------------------------
    # Chart bars
    # ------------------------------------------

    driver_bars = (
        alt.Chart(drivers)
        .mark_bar()
        .encode(
            x=alt.X(
                "pct_change:Q",
                title="Estimated change in price (%)",
                scale=alt.Scale(domain=[-70, 25])
            ),
            y=alt.Y(
                "label:N",
                sort="-x",
                title=None
            ),
            color=alt.condition(
                alt.datum.pct_change > 0,
                alt.value("#58B783"),
                alt.value("#F29BB5")
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Factor"),
                alt.Tooltip(
                    "pct_change:Q",
                    title="Estimated price change (%)",
                    format=".2f"
                )
            ]
        )
    )

    driver_text = (
        alt.Chart(drivers)
        .mark_text(fontSize=11, fontWeight="bold")
        .encode(
            x="pct_change:Q",
            y=alt.Y("label:N", sort="-x"),
            text=alt.Text("pct_change:Q", format=".1f"),
            color=alt.value("#17233C")
        )
    )

    driver_zero = (
        alt.Chart(pd.DataFrame({"x": [0]}))
        .mark_rule(color="#374151", strokeWidth=1)
        .encode(x="x:Q")
    )

    driver_chart = (
        (driver_bars + driver_text + driver_zero)
        .properties(
            title="What explains Airbnb prices?",
            width=480,
            height=450
        )
    )

    # ------------------------------------------
    # How to read this box (original font size)
    # ------------------------------------------

    reading_box = mo.md("""
    <div style="background:#E5F2FF;padding:9px;border-radius:9px;">

    <div style="font-size:18px;font-weight:bold;color:#1D3E9A;">
    💡 How to read this
    </div>

    <ul>
    <li>Numbers show estimated price differences, holding other factors constant.</li>
    <li>Green = higher price; pink = lower price.</li>
    <li>Room types are compared with entire homes/apartments.</li>
    <li>The interaction terms show how room-type price differences change as distance from the city centre increases.</li>
    </ul>

    <strong>Example:</strong> One additional bedroom is associated with approximately 15.8% higher prices.

    </div>
    """)

    # ------------------------------------------
    # Compact key takeaways
    # ------------------------------------------

    takeaways = mo.md("""
    <div style="display:flex;gap:6px;width:100%;">

    <div style="flex:1;background:#EEF3FA;padding:9px;border-radius:9px;font-size:12px;line-height:1.4;">
    <div style="font-size:16px;">🛏️</div>
    <strong>More space costs more</strong><br>
    One additional bedroom is associated with approximately <strong>15.8% higher prices.</strong>
    </div>

    <div style="flex:1;background:#EEF3FA;padding:9px;border-radius:9px;font-size:12px;line-height:1.4;">
    <div style="font-size:16px;">👥</div>
    <strong>Hosts with multiple offers charge more</strong><br>
    The 5+ offer host category is associated with approximately <strong>12.1% higher prices</strong> than hosts with 1 offer.
    </div>

    <div style="flex:1;background:#EEF3FA;padding:9px;border-radius:9px;font-size:12px;line-height:1.4;">
    <div style="font-size:16px;">🚇</div>
    <strong>Metro location matters</strong><br>
    Each extra kilometre from the nearest metro is associated with approximately <strong>1.7% lower prices.</strong>
    </div>

    </div>
    """)

    # ------------------------------------------
    # Compact reference categories
    # ------------------------------------------

    reference_strip = mo.md("""
    <div style="display:flex;align-items:center;gap:8px;background:#E5F2FF;padding:9px;border-radius:9px;font-size:12px;">

    <div style="font-size:15px;">ⓘ</div>

    <div>
    <strong>Reference categories</strong><br>
    Entire home/apartment · London · Weekdays · Hosts with 1 offer<br>
    Room-type effects are evaluated at the city-centre reference point (0 km) because the model includes distance × room-type interactions.
    </div>

    </div>
    """)

    # ------------------------------------------
    # Final layout
    # ------------------------------------------

    price_drivers = mo.vstack([
        mo.md("## What explains Airbnb prices?"),
        mo.md("Estimated associations with price (Model 4), holding other factors constant."),

        mo.hstack([
            driver_chart,
            reading_box
        ], gap=1),

        mo.md("### Key takeaways"),
        takeaways,

        reference_strip
    ], gap=1)
    return (price_drivers,)


@app.cell
def _(alt, df_model, mo, np, pd, sm, x4_cols):
    # Model & Diagnostics

    # -------------------------------
    # Fit Model 4
    # -------------------------------

    diag_X = sm.add_constant(df_model[x4_cols], has_constant="add")
    diag_y = df_model["log_price"]
    diag_model = sm.OLS(diag_y, diag_X).fit()

    # -------------------------------
    # Model comparison
    # -------------------------------

    diag_comparison = pd.DataFrame({
        "model": ["M1", "M2", "M3", "M4"],
        "r2": [0.1441772, 0.6124796, 0.6135684, diag_model.rsquared],
        "adj_r2": [
            0.1441110,
            0.6123596,
            0.6134338,
            diag_model.rsquared_adj
        ]
    })

    diag_comparison_long = diag_comparison.melt(
        id_vars="model",
        value_vars=["r2", "adj_r2"],
        var_name="metric",
        value_name="score"
    )

    diag_comparison_long["metric"] = diag_comparison_long["metric"].map({
        "r2": "R²",
        "adj_r2": "Adjusted R²"
    })

    diag_comparison_chart = (
        alt.Chart(diag_comparison_long)
        .mark_bar()
        .encode(
            x=alt.X(
                "score:Q",
                title="Model fit",
                scale=alt.Scale(domain=[0, 0.8])
            ),
            y=alt.Y(
                "model:N",
                title="Model",
                sort=["M1", "M2", "M3", "M4"]
            ),
            color=alt.Color(
                "metric:N",
                title="Metric",
                scale=alt.Scale(
                    domain=["R²", "Adjusted R²"],
                    range=["#39866D", "#D17A69"]
                )
            ),
            xOffset="metric:N",
            tooltip=[
                alt.Tooltip("model:N", title="Model"),
                alt.Tooltip("metric:N", title="Metric"),
                alt.Tooltip("score:Q", title="Score", format=".3f")
            ]
        )
        .properties(
            title="R² and Adjusted R² across models",
            height=250
        )
    )

    diag_comparison_note = mo.md(f"""
    **How to read this:** Model 1 explains about 14.4% of price variation.
    Adding city and host-related variables in Model 2 substantially improves
    the model. Model 3 adds only a small improvement, while Model 4 performs
    best. Model 4 explains **{diag_model.rsquared_adj * 100:.1f}%**
    of variation after adjusting for the number of predictors.
    """)

    # -------------------------------
    # Residual data
    # -------------------------------

    diag_residual_df = pd.DataFrame({
        "residuals": diag_model.resid,
        "fitted": diag_model.fittedvalues
    })

    # Sample only for visualisation
    diag_residual_sample = diag_residual_df.sample(
        n=min(5000, len(diag_residual_df)),
        random_state=42
    )

    # -------------------------------
    # Residual histogram
    # -------------------------------

    diag_hist_chart = (
        alt.Chart(diag_residual_sample)
        .mark_bar()
        .encode(
            x=alt.X(
                "residuals:Q",
                bin=alt.Bin(maxbins=40),
                title="Residuals (actual − predicted log price)"
            ),
            y=alt.Y(
                "count()",
                title="Number of observations"
            ),
            tooltip=[
                alt.Tooltip(
                    "residuals:Q",
                    bin=True,
                    title="Residual range"
                ),
                alt.Tooltip(
                    "count():Q",
                    title="Number of observations"
                )
            ]
        )
        .properties(
            title="Model 4: Distribution of Residuals",
            height=300
        )
    )

    diag_hist_zero = (
        alt.Chart(pd.DataFrame({"x": [0]}))
        .mark_rule(
            color="red",
            strokeDash=[5, 5],
            strokeWidth=2
        )
        .encode(x="x:Q")
    )

    diag_hist_chart = diag_hist_chart + diag_hist_zero

    # -------------------------------
    # Residuals vs predicted
    # -------------------------------

    diag_scatter_chart = (
        alt.Chart(diag_residual_sample)
        .mark_circle(
            size=12,
            opacity=0.25
        )
        .encode(
            x=alt.X(
                "fitted:Q",
                title="Predicted log price (Model 4)"
            ),
            y=alt.Y(
                "residuals:Q",
                title="Residuals (actual − predicted log price)"
            ),
            tooltip=[
                alt.Tooltip("fitted:Q", title="Predicted log price", format=".3f"),
                alt.Tooltip("residuals:Q", title="Residual", format=".3f")
            ]
        )
        .properties(
            title="Model 4: Residuals vs Predicted Log Price",
            height=300
        )
    )

    diag_scatter_zero = (
        alt.Chart(pd.DataFrame({"y": [0]}))
        .mark_rule(
            color="red",
            strokeDash=[5, 5]
        )
        .encode(y="y:Q")
    )

    diag_scatter_chart = diag_scatter_chart + diag_scatter_zero

    # -------------------------------
    # Coefficients
    # -------------------------------

    diag_coefficients = pd.DataFrame({
        "Variable": diag_model.params.index,
        "Coefficient": diag_model.params.values,
        "P-value": diag_model.pvalues.values
    })

    diag_coefficients["Percentage effect"] = (
        np.exp(diag_coefficients["Coefficient"]) - 1
    ) * 100

    diag_coefficients = diag_coefficients[
        diag_coefficients["Variable"] != "const"
    ].copy()

    diag_coefficients["Significance"] = diag_coefficients["P-value"].apply(
        lambda p: "***" if p < 0.001 else
        "**" if p < 0.01 else
        "*" if p < 0.05 else
        "Not significant"
    )

    diag_coefficients = diag_coefficients.sort_values(
        "Percentage effect",
        ascending=False
    ).round(4)

    # -------------------------------
    # Coefficient interpretation
    # -------------------------------

    diag_coeff_note = mo.md("""
    **Reading the table**

    - Percentage effects are calculated from the log-price coefficients.
    - Positive effects are associated with higher prices; negative effects with lower prices.
    - P-values help assess statistical significance.
    - Room-type coefficients are evaluated at the reference distance (0 km), because the model includes distance × room-type interactions.
    - City coefficients are relative to London, holding other variables constant.
    """)

    # -------------------------------
    # Limitations and reference categories
    # -------------------------------

    diag_reference_note = mo.md("""
    ### Reference categories

    - **City:** London
    - **Room type:** Entire home/apartment
    - **Day:** Weekday
    - **Host category:** Hosts with 1 offer

    ### Limitations

    - This is a snapshot of Airbnb listing prices.
    - It does not measure residential rents or displacement.
    - We cannot establish whether Airbnb causes gentrification.
    - The model shows associations, not causal effects.
    """)

    # -------------------------------
    # Collapsible dashboard
    # -------------------------------

    diagnostics = mo.vstack([
        mo.md("## Model & Diagnostics"),

        mo.md(f"""
        The final model explains approximately
        **{diag_model.rsquared_adj * 100:.1f}%**
        of price variation (adjusted R²).
        """),

        mo.accordion({
            "Model comparison": mo.vstack([
                diag_comparison_chart,
                diag_comparison_note
            ]),

            "Residual distribution": diag_hist_chart,

            "Residuals vs predicted price": diag_scatter_chart,

            "Model 4 coefficients": mo.vstack([
                diag_coeff_note,
                mo.ui.table(
                    diag_coefficients,
                    selection=None
                )
            ]),

            "Reference categories & limitations": diag_reference_note
        })
    ])
    return diag_model, diagnostics


@app.cell
def _(diagnostics, mo, overview, price_drivers):
    # Final Dashboard

    dashboard_header = mo.vstack([
        mo.md("# Group 2: Airbnb & European cities"),
        mo.md("### What do prices tell us about short-term rentals and gentrification?"),
        mo.md("*Policy insights for the European Commission — Sustainable Cities*"),
        mo.md("**Members:** Ko-Hsin Lo · Vrundavati Patel · Eshal Subaida Nazar"),
        mo.md("---")
    ])

    dashboard_tabs = mo.ui.tabs({
        "Overview": overview,
        "Price Drivers": price_drivers,
        "Model & Diagnostics": diagnostics
    })

    final_dashboard = mo.vstack([
        dashboard_header,
        dashboard_tabs
    ])

    final_dashboard


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
