# Homework 3 — Survival Analysis (Telco Churn)

This project implements parametric Accelerated Failure Time (AFT) survival models to analyze customer churn behavior in a telecommunications dataset. The goal is to:

- Fit multiple AFT survival distributions
- Select the best model using AIC/BIC/log-likelihood
- Interpret significant predictors
- Generate survival curves
- Compute Customer Lifetime Value (CLV)
- Explore CLV across segments
- Propose retention strategies and estimate a retention budget

All analysis was performed in Python using the `lifelines` survival analysis library.

---

##  Project Structure

    HW03_MA/
    │
    ├── data/
    │ └── telco.csv
    │
    ├── figure/
    │ └── Figure_1.png # outputted plot
    │
    ├── notebook/
    │ └── survival_analysis.py
    │
    ├── README.md # This file
    └── requirements.txt # Dependencies


---

## Dataset Description

The dataset contains information on 3,000+ customers, with the following key variables:

- `tenure`: Time (in months) the customer has been with the company
- `churn`: Yes/No event indicator
- `age`, `address`, `income`
- Service types: `internet`, `voice`, `custcat`, `forward`
- Demographics: `gender`, `marital`, `ed`, `retire`, `region`

For survival modeling:
- **Duration column**: `tenure`
- **Event column**: `event` (converted from churn)

---

## Methods

### 1. **Data Cleaning & Preparation**
- Converted `churn` (Yes/No) → numeric `event` (1/0)
- One-hot encoded all categorical variables
- Removed `ID` (not a predictor)
- Created a modeling dataset `telco_model`

### 2. **Models Fitted**
Using `lifelines`:

- **Weibull AFT**
- **Log-Logistic AFT**
- **Log-Normal AFT**

All models were fit using:

```python
model.fit(data, duration_col="tenure", event_col="event")
```

### 3. Model Comparison
We compared all three models using log-likelihood, AIC, and BIC:

| Model          | LogLik       | AIC         | BIC         |
| -------------- | ------------ | ----------- | ----------- |
| Weibull        | -1462.17     | 2964.34     | 2938.16     |
| Log-Logistic   | -1458.10     | 2956.21     | 2930.02     |
| **Log-Normal** | **-1457.01** | **2954.02** | **2927.84** |

#### Conclusion: Best Model -> *Log-Normal AFT*
It had:
   - Highest log-likelihood
   - Lowest AIC
   - Lowest BIC

Thus, all remaining analysis uses the Log-Normal AFT model.

###  Significant Predictors (Final Model)
A reduced Log-Normal AFT model was fit using only predictors with **p < 0.05**.

#### **✔ Significant Predictors** (Positive = longer lifetime, Negative = shorter)

| Predictor                        | Effect | Interpretation                                             |
| -------------------------------- | ------ | ---------------------------------------------------------- |
| `address`                        | +      | Customers who live longer at the same address stay longer. |
| `age`                            | +      | Older customers churn more slowly.                         |
| `custcat_E-service`              | +      | E-service customers have higher lifetime.                  |
| `custcat_Plus service`           | +      | Plus service customers stay longer.                        |
| `custcat_Total service`          | +      | Total service customers show longest retention.            |
| `ed_*` (no HS, HS, some college) | +      | Less educated groups are more loyal.                       |
| `internet_Yes`                   | **–**  | Internet users churn faster (largest negative effect).     |
| `marital_Unmarried`              | –      | Unmarried customers have shorter lifetimes.                |
| `voice_Yes`                      | –      | Voice-plan users churn faster.                             |

#### **✖ Dropped (Not significant)**
`gender_Male, income, retire_Yes, forward_Yes, region_Zone 2/3, ed_Post-undergraduate`

### Survival Curves
Survival curves were generated for:
- Weibull AFT
- Log-Logistic AFT
- Log-Normal AFT (final model)

The Log-Normal curve shows a slower drop and better fits the observed lifetimes.
Plot included in the script.


#### Formula for Customer Lifetime Value (CLV)
```text
CLV_i = Σ (from t=1 to 60) of [ 1 / (1+r)^t ] * S_i(t)
```
Where:
- _Profit per period_ :  m = 1
- _Discount rate_ : r = 0.01
- _S_i(t)_ = survival probability at month t
- Horizon = 60 months

CLV values ranged from ~30 to ~45 (relative units).

## CLV by Segment (Key Findings)
### By Customer Category
| Category         | Avg CLV   |
| ---------------- | --------- |
| **Plus service** | **39.59** |
| E-service        | 37.93     |
| Total service    | 33.47     |
| Basic service    | 30.44     |

* **Most valuable:** Plus service customers
* **Least valuable:** Basic service customers

### By Region
Differences small:

`Zone 2 > Zone 1 > Zone 3`

Region was not a significant predictor.

### By Marital Status
| Group       | CLV       |
| ----------- | --------- |
| **Married** | **37.19** |
| Unmarried   | 33.55     |

Unmarried customers churn faster.

### By Internet Service
| Internet | CLV       |
| -------- | --------- |
| **No**   | **38.02** |
| Yes      | 30.78     |

### By Voice Service
| Voice | CLV   |
| ----- | ----- |
| No    | 36.39 |
| Yes   | 32.97 |

Voice customers churn more quickly.

### Most Valuable Segment Overall

Combining all results:

#### Most Valuable Segment
**Plus Service customers who are:**
* Married
* No internet
* No voice
* Older
* Longer address history
* They have the highest predicted CLV and slowest churn rate.

#### Lowest Value / High-Risk Segments
   -  Basic service
   -  Internet users (strongest negative effect)
   -  Voice users
   -  Unmarried
   -  Younger customers
   -  Recently moved (low address length)

## Retention Budget Recommendation

To determine the annual retention budget:

1. Calculated **12-month churn probability** for each customer  
2. Defined **at-risk** as churn probability > 30%  
3. Found **83 at-risk customers**  
4. Recommended spending **10% of each at-risk customer's CLV**

### Formula:
```text
Budget = 0.10 × Σ (over i ∈ at-risk) of CLV_i
```
#### Estimated Annual Retention Budget = 160.25 units
This is the recommended annual investment to reduce churn among high-risk customers.

## Business Insights
* Internet and voice add-on users are churning faster → improve service quality or offer bundled incentives.
* Basic service customers show the lowest loyalty → consider upselling strategies.
* Marital status and age play key roles → personalize communication for younger and unmarried users.
* Customer category remains the strongest indicator of lifetime value → prioritize Plus Service segment.

## How to Run the Script
```
cd notebook/
python survival_analysis.py
```
Plot windows will appear for survival curves.

## Requirements
`pandas
numpy
lifelines
matplotlib
jupyter`

## Conclusion
This project successfully demonstrates the use of parametric AFT models for churn prediction, identifies the key customer drivers of retention, computes customer lifetime value, and provides actionable business insights for targeted retention efforts.