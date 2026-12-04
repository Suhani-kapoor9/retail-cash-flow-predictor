
import streamlit as st
import pandas as pd
import numpy as np
import requests
from pathlib import Path
from datetime import date

# AC420 Final Project
# Retail Cash Flow Stress Predictor
# Suhani Kapoor
#
# Course reference: Assignment 5
# ChatGPT provided substantial assistance with regression
# implementation, debugging, SEC API integration and
# Streamlit dashboard development.

st.set_page_config(
    page_title="Retail Cash Flow Stress Predictor",
    layout="wide"
)

st.title("📈 Retail Cash Flow Stress Predictor")
st.caption("AC420 Final Project | Suhani Kapoor")


# REGRESSION COEFFICIENTS FROM COLAB

coefficients = pd.Series({
    "inventory_to_sales": 0.009904,
    "revenue_growth": 0.068285,
    "current_ratio": 0.003126,
    "ocf_margin": -0.026370,
    "ocf_margin_3yr": 0.655899,
    "net_margin": 0.245455
})

intercept = 0.006476


# Winsorization thresholds from training data

bounds = pd.DataFrame({

    "lower": [
        0,
        -0.404543,
        0.142725,
        -0.865983,
        -0.779133,
        -1.290067
    ],

    "upper": [
        0.453083,
        1.031381,
        6.573220,
        0.316866,
        0.288304,
        0.227291
    ]

}, index=coefficients.index)


labels = [
    "Inventory / Sales",
    "Revenue Growth",
    "Current Ratio",
    "OCF Margin",
    "Three-Year Average OCF Margin",
    "Net Income Margin"
]


# Calculate predicted operating cash flow margin

def predict(values):

    values = pd.Series(values).reindex(
        coefficients.index
    )

    capped = values.clip(
        lower=bounds["lower"],
        upper=bounds["upper"]
    )

    prediction = intercept + (
        coefficients * capped
    ).sum()

    return float(prediction)


# SEC EDGAR API INTEGRATION
# Developed with assistance from ChatGPT
# Reference: SEC EDGAR API documentation
# No fixed cutoff year is used for financial data.

@st.cache_data(ttl=3600, show_spinner=False)
def sec_json(url, contact):

    headers = {
        "User-Agent": "AC420 Retail Research " + contact
    }

    response = requests.get(
        url,
        headers=headers,
        timeout=20
    )

    response.raise_for_status()

    return response.json()


@st.cache_data(ttl=3600, show_spinner=False)
def company_data(ticker, contact):

    directory = sec_json(
        "https://www.sec.gov/files/company_tickers.json",
        contact
    )

    match = next(
        (
            x for x in directory.values()
            if x["ticker"].upper() == ticker.upper()
        ),
        None
    )

    if match is None:
        raise ValueError(
            "Ticker not found in the SEC directory."
        )

    cik = str(match["cik_str"]).zfill(10)

    url = (
        "https://data.sec.gov/api/xbrl/"
        f"companyfacts/CIK{cik}.json"
    )

    payload = sec_json(url, contact)

    facts = payload["facts"]["us-gaap"]

    return payload.get(
        "entityName", match["title"]
    ), facts


# Extract annual financial statements.
# This section was developed with AI assistance
# because SEC data contains multiple reporting periods.

def annual_series(facts, tags, duration=True):

    rows = []

    for priority, tag in enumerate(tags):

        items = facts.get(tag, {}).get(
            "units", {}
        ).get("USD", [])

        for item in items:

            if item.get("form") not in ["10-K", "10-K/A"]:
                continue

            if duration:

                if not item.get("start"):
                    continue

                days = (
                    pd.Timestamp(item["end"])
                    - pd.Timestamp(item["start"])
                ).days

                if not 350 <= days <= 380:
                    continue

            elif item.get("start"):
                continue

            rows.append([
                item["end"],
                item["val"],
                item.get("filed", ""),
                priority
            ])

    if not rows:

        return pd.Series(dtype=float)

    result = pd.DataFrame(

        rows,

        columns=[
            "period",
            "value",
            "filed",
            "priority"
        ]
    )

    result = result.sort_values(
        ["filed", "priority"],
        ascending=[False, True]
    )

    result = result.drop_duplicates("period")

    return result.set_index("period")["value"]


# FINANCIAL DATA PREPARATION

def financial_data(facts):

    df = pd.DataFrame({

        "Revenue": annual_series(
            facts,
            [
                "RevenueFromContractWithCustomerExcludingAssessedTax",
                "Revenues",
                "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax"
            ]
        ),

        "Inventory": annual_series(
            facts,
            ["InventoryNet"],
            False
        ),

        "Operating Cash Flow": annual_series(
            facts,
            ["NetCashProvidedByUsedInOperatingActivities"]
        ),

        "Current Assets": annual_series(
            facts,
            ["AssetsCurrent"],
            False
        ),

        "Current Liabilities": annual_series(
            facts,
            ["LiabilitiesCurrent"],
            False
        ),

        "Net Income": annual_series(
            facts,
            ["NetIncomeLoss", "ProfitLoss"]
        )

    })

    df.index = pd.to_datetime(df.index)

    df = df.sort_index()

    df = df[df["Revenue"].notna()].copy()

    sales = df["Revenue"].where(
        df["Revenue"] > 0
    )

    liabilities = df["Current Liabilities"].where(
        df["Current Liabilities"] > 0
    )


    # Calculate financial ratios

    df["inventory_to_sales"] = (
        df["Inventory"] / sales
    )

    df["revenue_growth"] = (
        sales / sales.shift(1) - 1
    )

    df["current_ratio"] = (
        df["Current Assets"] / liabilities
    )

    df["ocf_margin"] = (
        df["Operating Cash Flow"] / sales
    )

    df["ocf_margin_3yr"] = (
        df["ocf_margin"].rolling(3).mean()
    )

    df["net_margin"] = (
        df["Net Income"] / sales
    )


    # Check for consecutive annual observations

    annual_gap = (
        df.index.to_series().diff().dt.days
        .between(350, 380)
    )

    df.loc[
        ~annual_gap,
        "revenue_growth"
    ] = np.nan

    valid_history = annual_gap & annual_gap.shift(
        1, fill_value=False
    )

    df.loc[
        ~valid_history,
        "ocf_margin_3yr"
    ] = np.nan

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return df


# HISTORICAL VALIDATION RESULTS FROM COLAB
# These results evaluate the model, rather than
# restrict the dates for which it can make predictions.

validation = pd.DataFrame({

    "Actual": [
        7.4883,
        4.2410,
        5.8327,
        5.0233
    ],

    "Predicted": [
        5.5492,
        8.6799,
        6.4255,
        5.1816
    ],

    "Historical Baseline": [
        7.7818,
        7.2759,
        4.1455,
        5.5631
    ]

}, index=["2021", "2022", "2023", "2024"])


# STREAMLIT APPLICATION TABS

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([

    "1. Financial Dashboard",
    "2. Cash Flow Predictions",
    "3. Scenario Analysis",
    "4. App Source Code",
    "5. Sources & Attribution",
    "6. Theory & Help"

])

values = None
period_label = None
forecast_label = None
company = None


# TAB 1: FINANCIAL DASHBOARD

with tab1:

    st.header("Retail Company Financial Dashboard")

    st.write(
        "Explore a retail company's financial performance "
        "and predict its next-year operating cash flow margin."
    )

    mode = st.radio(

        "Select data input method",

        [
            "Automatic SEC data",
            "Manual financial inputs"
        ],

        horizontal=True
    )


    # OPTION 1: AUTOMATIC FINANCIAL DATA

    if mode == "Automatic SEC data":

        st.write(
            "Enter a publicly traded US retailer's ticker, "
            "such as WMT, TGT, COST, HD or LOW."
        )

        st.caption(
            "The model was trained on retail companies. "
            "Predictions outside the retail industry "
            "have not been validated."
        )

        ticker = st.text_input(
            "Company ticker",
            "WMT"
        ).strip().upper()

        try:

            contact = st.secrets["SEC_CONTACT"]

        except Exception:

            contact = ""

        if not contact:

            st.warning(
                "SEC contact is not configured. "
                "The app owner must set SEC_CONTACT "
                "in Streamlit Secrets. "
                "Manual financial inputs remain available."
            )

        elif ticker:

            try:

                with st.spinner(
                    "Retrieving annual SEC financial statements..."
                ):

                    company, facts = company_data(
                        ticker, contact
                    )

                    df = financial_data(facts)

                usable = df.dropna(
                    subset=coefficients.index.tolist()
                )

                st.subheader(company)

                if usable.empty:

                    st.warning(
                        "No complete set of annual financial "
                        "ratios was found. Try manual inputs."
                    )

                else:

                    selected = st.selectbox(

                        "Annual reporting period ending",

                        usable.index[::-1].tolist(),

                        format_func=lambda d: d.strftime(
                            "%Y-%m-%d"
                        ),

                        key="period_" + ticker
                    )

                    latest = usable.loc[selected]

                    values = latest[
                        coefficients.index
                    ].copy()

                    period_label = selected.strftime(
                        "%Y-%m-%d"
                    )

                    forecast_date = (
                        selected + pd.DateOffset(years=1)
                    )

                    forecast_label = (
                        "Annual period ending around "
                        + forecast_date.strftime("%Y-%m-%d")
                    )

                    if selected < df.index.max():

                        st.warning(
                            "A newer revenue reporting period "
                            "exists, but this forecast uses "
                            "the selected complete period."
                        )

                    st.caption(
                        "Annual period end dates are displayed. "
                        "Historical financial data may include "
                        "subsequent restatements."
                    )

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Annual Revenue",
                        f"${latest['Revenue']/1e9:,.2f}B"
                    )

                    col2.metric(
                        "Operating Cash Flow",
                        f"${latest['Operating Cash Flow']/1e9:,.2f}B"
                    )

                    col3.metric(
                        "Current Ratio",
                        f"{values['current_ratio']:.2f}x"
                    )

                    col4, col5, col6 = st.columns(3)

                    col4.metric(
                        "Revenue Growth",
                        f"{values['revenue_growth']:.2%}"
                    )

                    col5.metric(
                        "OCF Margin",
                        f"{values['ocf_margin']:.2%}"
                    )

                    col6.metric(
                        "Net Income Margin",
                        f"{values['net_margin']:.2%}"
                    )

                    st.divider()

                    st.subheader(
                        "Historical Financial Performance ($ Billions)"
                    )

                    history = df.loc[:selected].tail(10)

                    st.line_chart(

                        history[[
                            "Revenue",
                            "Inventory",
                            "Operating Cash Flow"
                        ]] / 1e9
                    )

                    st.subheader(
                        "Historical Financial Margins (%)"
                    )

                    st.line_chart(

                        history[[
                            "ocf_margin",
                            "net_margin"
                        ]] * 100
                    )

            except Exception as e:

                st.error(
                    f"SEC data unavailable: {e}. "
                    "Try manual financial inputs."
                )


    # OPTION 2: MANUAL FINANCIAL INPUTS

    else:

        st.write(
            "Enter your own financial ratios for any "
            "reporting year, including 2025, 2026 "
            "or a hypothetical future year."
        )

        st.caption(
            "Default inputs are illustrative and do not "
            "represent actual company financial statements."
        )

        company = st.text_input(
            "Company name or ticker",
            "Custom retailer"
        )

        year = st.number_input(

            "Financial input fiscal year",

            min_value=1900,

            max_value=2100,

            value=date.today().year,

            step=1
        )

        col1, col2, col3 = st.columns(3)

        inv = col1.number_input(
            "Inventory / Sales (%)",
            min_value=0.0,
            value=10.0
        )

        growth = col2.number_input(
            "Revenue Growth (%)",
            min_value=-99.9,
            value=5.0
        )

        ratio = col3.number_input(
            "Current Ratio (x)",
            min_value=0.0,
            value=1.2
        )

        ocf = col1.number_input(
            "Current OCF Margin (%)",
            value=6.0
        )

        ocf3 = col2.number_input(
            "Three-Year Average OCF Margin (%)",
            value=5.5
        )

        net = col3.number_input(
            "Net Income Margin (%)",
            value=4.0
        )

        values = pd.Series(

            [
                inv / 100,
                growth / 100,
                ratio,
                ocf / 100,
                ocf3 / 100,
                net / 100
            ],

            index=coefficients.index
        )

        period_label = f"FY {int(year)}"

        forecast_label = f"FY {int(year)+1}"


    # Display financial inputs

    if values is not None:

        st.subheader(
            "Financial Inputs Used for Prediction"
        )

        display = values.copy() * 100

        display["current_ratio"] = values[
            "current_ratio"
        ]

        units = ["%", "%", "x", "%", "%", "%"]

        inputs = pd.DataFrame({

            "Financial Ratio": labels,

            "Input": [
                f"{v:.2f}{u}"
                for v, u in zip(display, units)
            ]

        })

        st.dataframe(
            inputs,
            hide_index=True
        )

        st.info(
            f"Financial Input Period: {period_label} | "
            f"Forecast Period: {forecast_label}"
        )


# TAB 2: CASH FLOW PREDICTIONS

with tab2:

    st.header(
        "Next-Year Operating Cash Flow Prediction"
    )

    if values is not None:

        forecast = predict(values)

        st.subheader(
            company or "Custom Retailer"
        )

        st.caption(
            f"Financial input: {period_label} | "
            f"Forecast: {forecast_label}"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Input OCF Margin",
            f"{values['ocf_margin']:.2%}"
        )

        col2.metric(
            "Predicted Next-Year Margin",
            f"{forecast:.2%}"
        )

        change = (
            forecast - values["ocf_margin"]
        ) * 100

        col3.metric(
            "Expected Change",
            f"{change:.2f} pp"
        )

        comparison = pd.DataFrame({

            "OCF Margin (%)": [
                values["ocf_margin"] * 100,
                forecast * 100
            ]

        }, index=["Input", "Forecast"])

        st.bar_chart(comparison)


        # Potential cash flow risk indicators

        st.subheader("Financial Health Indicators")

        if forecast < 0:

            st.warning(
                "Negative predicted operating cash flow "
                "margin: potential financial stress."
            )

        elif forecast < values["ocf_margin"]:

            st.warning(
                "The model predicts a decline "
                "in operating cash flow margin."
            )

        else:

            st.success(
                "The model predicts stable or increasing "
                "operating cash flow margin."
            )

        if values["current_ratio"] < 1:

            st.warning(
                "Current liabilities exceed current assets."
            )

        else:

            st.success(
                "Current assets exceed or equal "
                "current liabilities."
            )

        capped = (
            (values < bounds["lower"])
            | (values > bounds["upper"])
        )

        if capped.any():

            st.caption(
                "Inputs capped at training bounds: "
                + ", ".join(values.index[capped])
            )

    else:

        st.info(
            "Choose automatic or manual financial data "
            "in the Financial Dashboard first."
        )

    st.divider()


    # Historical model performance

    st.subheader(
        "Historical Model Validation: 2021–2024"
    )

    st.write(
        "These historical results evaluate the regression's "
        "performance. They do not limit the years "
        "for which the application can generate predictions."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Training R²",
        "0.6224"
    )

    col2.metric(
        "Winsorized Test R²",
        "0.5355"
    )

    col3.metric(
        "Winsorized Test MAE",
        "6.404 pp"
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "Winsorized Test RMSE",
        "11.261 pp"
    )

    col5.metric(
        "Benchmark MAE",
        "7.672 pp"
    )

    col6.metric(
        "MAE Reduction",
        "16.53%"
    )

    st.subheader(
        "Actual vs. Predicted Median OCF Margins (%)"
    )

    st.line_chart(validation)

    st.caption(
        "Annual median margins across the retail "
        "testing sample, not the selected company."
    )

    st.subheader("Benchmark Comparison")

    benchmark = pd.DataFrame({

        "OLS Regression": [
            6.404,
            3.538
        ],

        "Historical Baseline": [
            7.672,
            3.495
        ]

    }, index=[

        "MAE on Capped Outcomes (pp)",

        "Median Absolute Error on Original Outcomes (pp)"

    ])

    st.dataframe(benchmark)

    st.write(
        "The OLS regression reduced mean absolute error "
        "by approximately 16.53% on winsorized outcomes. "
        "However, the historical baseline performed "
        "slightly better on median absolute error "
        "against original outcomes."
    )

    with st.expander("Original Test Results and Limitations"):

        st.write(
            "The original test R-squared was approximately "
            "0.00048. Extreme financial ratios substantially "
            "affected the original evaluation."
        )

        st.write(
            "Winsorized testing is a sensitivity analysis "
            "and does not replace evaluation against "
            "original financial outcomes."
        )


# TAB 3: SCENARIO ANALYSIS

with tab3:

    st.header("Interactive Cash Flow Scenario Analysis")

    st.write(
        "Adjust sales and inventory assumptions to "
        "examine changes in predicted cash flow margins."
    )

    if values is not None:

        st.subheader(
            company or "Custom Retailer"
        )

        st.caption(
            f"Input: {period_label} | "
            f"Forecast: {forecast_label}"
        )

        col1, col2 = st.columns(2)

        sales_change = col1.slider(

            "Change in Input-Period Sales (%)",

            -30,
            30,
            0
        )

        inventory_change = col2.slider(

            "Change in Input-Period Inventory (%)",

            -30,
            30,
            0
        )

        scenario = values.copy()

        # Adjust inventory-to-sales and revenue growth

        scenario["inventory_to_sales"] = (

            values["inventory_to_sales"]

            * (1 + inventory_change / 100)

            / (1 + sales_change / 100)
        )

        scenario["revenue_growth"] = (

            (1 + values["revenue_growth"])

            * (1 + sales_change / 100)

            - 1
        )

        base = predict(values)

        adjusted = predict(scenario)

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Baseline Forecast",
            f"{base:.2%}"
        )

        col2.metric(
            "Scenario Forecast",
            f"{adjusted:.2%}"
        )

        col3.metric(
            "Change in Forecast",
            f"{(adjusted-base)*100:.2f} pp"
        )

        scenario_results = pd.DataFrame({

            "Predicted OCF Margin (%)": [
                base * 100,
                adjusted * 100
            ]

        }, index=["Baseline", "Scenario"])

        st.bar_chart(scenario_results)

        st.subheader("Changes in Financial Ratios")

        assumptions = pd.DataFrame({

            "Original (%)": [

                values["inventory_to_sales"] * 100,

                values["revenue_growth"] * 100
            ],

            "Adjusted (%)": [

                scenario["inventory_to_sales"] * 100,

                scenario["revenue_growth"] * 100
            ]

        }, index=[
            "Inventory-to-Sales",
            "Revenue Growth"
        ])

        st.dataframe(
            assumptions.round(2)
        )

        st.info(
            "This is a partial sensitivity analysis. "
            "Only revenue growth and inventory-to-sales "
            "change, while other predictors stay constant."
        )

        st.caption(
            "Regression results represent associations "
            "rather than causal effects."
        )

    else:

        st.info(
            "Provide financial inputs in the first tab."
        )


# TAB 4: APP SOURCE CODE

with tab4:

    st.header("Application Source Code")

    st.write(
        "The following Python code was used to create "
        "this financial analytics application."
    )

    source_code = Path(__file__).read_text(
        encoding="utf-8"
    )

    st.code(
        source_code,
        language="python"
    )


# TAB 5: SOURCES AND ATTRIBUTION

with tab5:

    st.header("Code Sources & Attribution")

    st.subheader("Financial Data Sources")

    st.markdown("""

    **WRDS Compustat North America**

    Historical annual financial statement data used
    for model training and validation.

    https://wrds-www.wharton.upenn.edu/

    **SEC EDGAR Company Facts API**

    Updated annual financial statements and company
    ticker information used to generate new forecasts.

    https://www.sec.gov/search-filings/edgar-application-programming-interfaces

    """)

    st.subheader("Course Materials")

    st.write(
        "AC420 Assignment 5 and the class Streamlit "
        "demonstration provided the reference structure "
        "for creating and deploying a financial "
        "analytics application through GitHub."
    )

    st.subheader("Technical References")

    st.markdown("""

    - [Streamlit Documentation](https://docs.streamlit.io/)

      Application layout, tabs, charts, metrics and sliders.

    - [Pandas Documentation](https://pandas.pydata.org/docs/)

      Financial data preparation and analysis.

    - [NumPy Documentation](https://numpy.org/doc/)

      Numerical calculations and winsorization.

    - [Statsmodels Documentation](https://www.statsmodels.org/)

      Ordinary Least Squares regression.

    - [Requests Documentation](https://requests.readthedocs.io/)

      Retrieval of financial information through APIs.

    """)

    st.subheader("Generative AI Disclosure")

    st.write(
        "OpenAI ChatGPT provided substantial assistance "
        "with Python code development, regression "
        "implementation, debugging, winsorization, "
        "SEC data retrieval and Streamlit dashboard design."
    )

    st.write(
        "The financial data was obtained through WRDS "
        "and the regression results were generated "
        "by executing the accompanying Google Colab notebook. "
        "The coefficients are rounded to the precision "
        "displayed in Colab."
    )

    st.write(
        "The documentation links are technical references "
        "rather than claims that the application code "
        "was copied directly from those sources."
    )

    st.markdown(
        "[OpenAI ChatGPT](https://chatgpt.com/)"
    )


# TAB 6: THEORY AND HELP

with tab6:

    st.header("Theory, Methodology & Help")

    st.subheader("Project Objective")

    st.write(
        "The objective is to predict next-year operating "
        "cash flow margins for publicly traded retail "
        "companies using historical financial information."
    )

    st.subheader("Operating Cash Flow Margin")

    st.latex(
        r"OCF\ Margin = "
        r"\frac{Operating\ Cash\ Flow}{Revenue}"
    )

    st.write(
        "Operating cash flow margin measures the amount "
        "of cash generated from operating activities "
        "for each dollar of revenue."
    )

    st.subheader("Ordinary Least Squares Regression")

    st.latex(
        r"\widehat{Y}_{t+1} = "
        r"\beta_0 + \sum_{j=1}^{6}\beta_j X_{j,t}"
    )

    st.write(
        "OLS estimates the relationship between "
        "six financial predictors and the following "
        "annual period's operating cash flow margin."
    )

    predictors = pd.DataFrame({

        "Financial Predictor": labels,

        "Coefficient": coefficients.values,

        "Calculation": [

            "Inventory / Revenue",

            "Revenue / Previous Annual Revenue - 1",

            "Current Assets / Current Liabilities",

            "Operating Cash Flow / Revenue",

            "Average OCF Margin Over Three Consecutive Years",

            "Net Income / Revenue"
        ]

    })

    st.dataframe(
        predictors,
        hide_index=True
    )

    st.subheader("Winsorization")

    st.write(
        "Financial predictors are capped at the 1st and "
        "99th percentiles calculated from the training "
        "dataset to reduce the influence of extreme values."
    )

    st.write(
        "The training target was also winsorized. "
        "Original testing outcomes were retained, "
        "with an additional capped-outcome sensitivity analysis."
    )

    with st.expander("View Winsorization Thresholds"):

        st.dataframe(bounds)

    st.subheader("Model Evaluation")

    st.markdown("""

    - **R-squared:** Proportion of variation explained
      by the regression model.

    - **MAE:** Average absolute prediction error.

    - **RMSE:** Prediction error metric that places
      greater weight on large errors.

    - **Median Absolute Error:** Typical prediction
      error with reduced sensitivity to extreme values.

    - **Historical Baseline:** Uses the input-period
      operating cash flow margin as the prediction.

    """)

    st.subheader("How to Use the Application")

    st.markdown("""

    1. Open the Financial Dashboard.

    2. Select automatic SEC data or manual financial inputs.

    3. Enter a retail company ticker or your own financial ratios.

    4. Select the financial reporting period.

    5. Open Cash Flow Predictions to view the next-year forecast.

    6. Use Scenario Analysis to explore changes in sales
       and inventory assumptions.

    """)

    st.subheader("Example Forecasting Periods")

    example_years = pd.DataFrame({

        "Financial Input Year": [
            2024,
            2025,
            2026,
            2027
        ],

        "Predicted Fiscal Year": [
            2025,
            2026,
            2027,
            2028
        ]

    })

    st.dataframe(
        example_years,
        hide_index=True
    )

    st.caption(
        "Future-year inputs are hypothetical until actual "
        "financial statements become available."
    )

    st.subheader("Limitations")

    st.markdown("""

    - Annual financial statements are not real-time
      market data.

    - Recent annual reporting periods may not yet
      be available through SEC EDGAR.

    - Financial reporting definitions may differ
      across companies.

    - Historical financial statements may be restated.

    - The model was trained on US retail companies
      and has not been validated for other industries.

    - Extreme financial outcomes, macroeconomic changes
      and unexpected company-specific events can affect
      prediction accuracy.

    - Regression coefficients represent associations
      rather than causal relationships.

    - Scenario analysis holds other financial
      predictors constant.

    """)

    st.warning(
        "This application is intended for educational "
        "and financial screening purposes rather than "
        "definitive forecasting or investment decisions."
    )
