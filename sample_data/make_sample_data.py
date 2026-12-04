"""Creates the two small demo datasets in this folder (synthetic data, safe to share).
Run:  python sample_data/make_sample_data.py"""
import os
import numpy as np
import pandas as pd

here = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(42)

# ---------- 1) CLASSIFICATION: customer churn (imbalanced, messy on purpose) ----------
n = 1500
plan = rng.choice(["Basic", "Standard", "Premium"], n, p=[0.5, 0.3, 0.2])
region = rng.choice(["North", "South", "East", "West", "Central"], n).astype(object)
tenure = rng.integers(1, 72, n)
usage = np.clip(rng.normal(40, 15, n), 0, None).round(1)
tickets = rng.poisson(1.5, n)
charge = (np.select([plan == "Basic", plan == "Standard"], [299, 499], 799) + rng.normal(0, 25, n)).round(2)
device = np.char.add(np.char.add(rng.choice(["AND", "IOS", "WEB"], n), "-"), rng.integers(2019, 2025, n).astype(str))
logit = -2.4 + 0.35 * tickets - 0.03 * tenure - 0.012 * usage + (plan == "Basic") * 0.9 + (plan == "Premium") * -0.6
churned = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "Yes", "No")
churn = pd.DataFrame({"customer_id": np.arange(1001, 1001 + n), "plan": plan, "region": region, "device_code": device,
                      "tenure_months": tenure, "monthly_usage_hours": usage, "support_tickets": tickets,
                      "monthly_charge": charge, "churned": churned})
churn.loc[rng.choice(n, 60, replace=False), "monthly_usage_hours"] = np.nan      # missing values
churn.loc[rng.choice(n, 30, replace=False), "region"] = np.nan
churn.loc[rng.choice(n, 3, replace=False), "tenure_months"] = -5                 # impossible values (try the rule  <0)
churn.loc[rng.choice(n, 5, replace=False), "monthly_usage_hours"] = 400          # outliers
churn = pd.concat([churn, churn.sample(10, random_state=1)], ignore_index=True)  # a few duplicate rows
churn.to_csv(os.path.join(here, "customer_churn.csv"), index=False)

# ---------- 2) REGRESSION: house prices ----------
m = 1200
area = np.exp(rng.normal(7.1, 0.35, m)).round(0)
beds = np.clip((area / 450 + rng.normal(0, 0.7, m)).round(), 1, 6).astype(int)
age = rng.integers(0, 60, m).astype(float)
cond = rng.choice(["Poor", "Fair", "Good", "Excellent"], m, p=[0.1, 0.3, 0.4, 0.2])
hood = rng.choice(["Riverside", "Old Town", "Hillview", "Lakeside", "Downtown"], m)
lat = 12.97 + rng.normal(0, 0.06, m)
lon = 77.59 + rng.normal(0, 0.06, m)
dist = np.hypot(lat - 12.97, lon - 77.59) * 111
price = (0.09 * area + 18 * beds - 0.9 * age + np.select([cond == "Poor", cond == "Fair", cond == "Good"], [-25, 0, 20], 45)
         - 3.2 * dist + np.where(hood == "Downtown", 40, 0) + rng.normal(0, 12, m) + 60)
houses = pd.DataFrame({"house_id": np.arange(1, m + 1), "area_sqft": area, "bedrooms": beds, "age_years": age,
                       "condition": cond, "neighborhood": hood, "latitude": lat.round(5), "longitude": lon.round(5),
                       "price_k": price.round(1)})
houses.loc[rng.choice(m, 40, replace=False), "age_years"] = np.nan
houses.loc[rng.choice(m, 2, replace=False), "area_sqft"] = -10
houses.to_csv(os.path.join(here, "house_prices.csv"), index=False)
print("written:", "customer_churn.csv", churn.shape, "| house_prices.csv", houses.shape)
