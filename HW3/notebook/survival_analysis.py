import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


telco = pd.read_csv("../data/telco.csv")

#First rows of the data
print(telco.head())

#Inspecting the data
print("\nColumns in dataset:")
print(telco.columns)

print("\nData types:")
print(telco.dtypes)

print("\nMissing values per column:")
print(telco.isna().sum())


#Converting churn to numeric event indicator and dropping
telco["event"] = telco["churn"].map({"Yes": 1, "No": 0})

print(telco[["churn", "event"]].head())

telco = telco.drop(columns=["churn"])
print(telco.head())


# One-hot encode categorical variables
categorical_cols = ["region", "marital", "ed", "retire", "gender",
                    "voice", "internet", "forward", "custcat"]

telco_encoded = pd.get_dummies(telco, columns=categorical_cols, drop_first=True)

print(telco_encoded.head())
print("\nNumber of columns after encoding:", len(telco_encoded.columns))


#Drop ID (not a predictor)
telco_model = telco_encoded.drop(columns=["ID"])

print(telco_model.head())
print("\nFinal columns for modeling:", telco_model.columns)


#Fit AFT models
from lifelines import WeibullAFTFitter, LogLogisticAFTFitter, LogNormalAFTFitter
aft_weibull = WeibullAFTFitter()
aft_loglogistic = LogLogisticAFTFitter()
aft_lognormal = LogNormalAFTFitter()

aft_weibull.fit(telco_model, duration_col="tenure", event_col="event")
aft_loglogistic.fit(telco_model, duration_col="tenure", event_col="event")
aft_lognormal.fit(telco_model, duration_col="tenure", event_col="event")

print("Weibull, LogLogistic, and LogNormal models fitted successfully.")



#Compare model performance
results = []

models = [
    ("Weibull", aft_weibull),
    ("Log-Logistic", aft_loglogistic),
    ("Log-Normal", aft_lognormal)
]

for name, model in models:
    results.append({
        "Model": name,
        "LogLik": model.log_likelihood_,
        "AIC": model.AIC_,
        "BIC": model.BIC_
    })

import pandas as pd
results_df = pd.DataFrame(results)

print("\nModel Comparison:")
print(results_df)

""" ------------------------------------------------------------
 Model Selection Conclusion
------------------------------------------------------------
 Based on the model comparison results (LogLik, AIC, BIC), the Log-Normal AFT model provides the best fit for the data.

 Interpretation:
    - It has the highest log-likelihood value among all fitted models.
    - It has the lowest AIC score.
    - It also has the lowest BIC score.

 Therefore, the Log-Normal AFT model will be used as the final model for further analysis, including:
    - Identifying significant predictors
    - Generating survival curves
    - Computing Customer Lifetime Value (CLV)
    - Performing segment-level CLV analysis
------------------------------------------------------------
"""


print("\nLog-Normal Model Summary:")
print(aft_lognormal.summary)


# STEP 6 — Fit final model with significant predictors only

significant_features = [
    "address",
    "age",
    "custcat_E-service",
    "custcat_Plus service",
    "custcat_Total service",
    "ed_Did not complete high school",
    "ed_High school degree",
    "ed_Some college",
    "internet_Yes",
    "marital_Unmarried",
    "voice_Yes"
]

# Build reduced dataset
telco_final = telco_model[["tenure", "event"] + significant_features]

# Fit final Log-Normal model
aft_final = LogNormalAFTFitter()
aft_final.fit(telco_final, duration_col="tenure", event_col="event")

print("\nFinal model fitted with significant predictors only.")
print(aft_final.summary)



#  — Plot survival curves from all AFT models
# Create a time grid
time_grid = np.linspace(1, telco_model["tenure"].max(), 200)

# Create an "average" customer profile
# For dummy variables, mean is OK (represents average probability)
avg_customer = telco_model.drop(columns=["tenure", "event"]).mean().to_frame().T

# Predict survival curves
surv_weibull = aft_weibull.predict_survival_function(avg_customer, times=time_grid)
surv_loglogistic = aft_loglogistic.predict_survival_function(avg_customer, times=time_grid)
surv_lognormal = aft_lognormal.predict_survival_function(avg_customer, times=time_grid)

# Plot
plt.figure(figsize=(10, 6))
plt.plot(time_grid, surv_weibull.iloc[:, 0], label="Weibull AFT")
plt.plot(time_grid, surv_loglogistic.iloc[:, 0], label="Log-Logistic AFT")
plt.plot(time_grid, surv_lognormal.iloc[:, 0], label="Log-Normal AFT (Final)")

plt.xlabel("Tenure (Time)")
plt.ylabel("Survival Probability")
plt.title("Survival Curves for Weibull, Log-Logistic, and Log-Normal AFT Models")
plt.legend()
plt.grid(True)
plt.show()



# STEP 8 — Compute Customer Lifetime Value (CLV)


# Profit per period (set to 1 for relative CLV)
m = 1.0

# Discount rate per period
r = 0.01

# Maximum time horizon (months)
T_max = 60

# Time grid: 1 to 60
time_grid_clv = np.arange(1, T_max + 1)

X_final = telco_final[significant_features]

# Predict survival function for all customers
S_all = aft_final.predict_survival_function(X_final, times=time_grid_clv)

# Discount factors for each time t
discount_factors = 1 / (1 + r) ** time_grid_clv

# Calculate CLV per customer
clv_values = (S_all.values * discount_factors[:, None] * m).sum(axis=0)

# Attach CLV to final dataframe
telco_final = telco_model[["tenure", "event"] + significant_features].copy()
telco_final.loc[:, "CLV"] = clv_values

print("\nCLV calculation complete.")
print(telco_final[['CLV']].head())


# STEP 9 — Segment-level CLV Analysis


# Rejoin CLV with original non-encoded data
telco_with_clv = telco.copy()
telco_with_clv.loc[:, "CLV"] = telco_final["CLV"].values

print("\nData with CLV (first 5 rows):")
print(telco_with_clv.head())

# CLV by customer category
print("\nAverage CLV by custcat:")
print(telco_with_clv.groupby("custcat")["CLV"].mean().sort_values(ascending=False))

# CLV by region
print("\nAverage CLV by region:")
print(telco_with_clv.groupby("region")["CLV"].mean().sort_values(ascending=False))

# CLV by marital status
print("\nAverage CLV by marital:")
print(telco_with_clv.groupby("marital")["CLV"].mean().sort_values(ascending=False))

# CLV by internet service
print("\nAverage CLV by internet:")
print(telco_with_clv.groupby("internet")["CLV"].mean().sort_values(ascending=False))

# CLV by voice service
print("\nAverage CLV by voice:")
print(telco_with_clv.groupby("voice")["CLV"].mean().sort_values(ascending=False))



# STEP 10 — Retention Budget Calculation

# Survival probability at 12 months
S_12 = aft_final.predict_survival_function(X_final, times=[12])
S_12 = S_12.iloc[0, :]  # Survival at t=12 for each customer

# Add to dataframe
telco_final.loc[:, "S_12"] = S_12.values

# Churn probability = 1 - survival
telco_final.loc[:, "churn_prob_12m"] = 1 - telco_final["S_12"]

print("\nFirst 5 churn probabilities:")
print(telco_final[["CLV", "churn_prob_12m"]].head())

# Customers with more than 30% churn probability
at_risk = telco_final[telco_final["churn_prob_12m"] > 0.30]

print("\nNumber of at-risk customers:", len(at_risk))

retention_budget = 0.10 * at_risk["CLV"].sum()

print("\nEstimated Annual Retention Budget:", retention_budget)

