# Telco Churn & Revenue-at-Risk Dashboard

An interactive Streamlit dashboard that estimates the probability that a telecom customer will cancel, based on account and billing information, subscribed services, and demographics. It uses a Logistic Regression classifier trained on the Telco Customer Churn dataset, and it shows the expected monthly revenue at risk, calculated as each customer's monthly charges multiplied by their predicted churn probability.

## Business Problem

Customer churn directly reduces recurring revenue. This dashboard helps teams identify key churn factors, quantify revenue at risk, and target retention offers rather than guessing which changes or incentives will keep customers from leaving.

## Key Findings
- Month-to-month customers carry substantially higher churn risk than customers on one-year or two-year contracts.
- New customers in their first year face the highest churn exposure, while longer-tenured customers are much more likely to stay.
- Fiber optic customers and customers without tech support face noticeably higher churn risk than DSL users, non-internet customers, or those with tech support.
- In the model and what-if simulator, higher monthly charges can lower predicted churn risk because higher billing tiers often coincide with longer-tenured, bundled accounts and higher cumulative charges (TotalCharges), rather than price increases themselves reducing churn.

## Screenshot
![Telco Churn Dashboard Preview](assets/dashboard-preview.png)

## Live Demo Link
[Telco Churn & Revenue-at-Risk Dashboard](https://customer-churn-revenue-dashboard-st.streamlit.app/)

