
# Factory Reallocation & Shipping Optimization Recommendation System

## Nassau Candy Distributor | Unified Mentor

## Project Overview

An interactive decision-support system designed to identify potential factory reallocation opportunities using historical order data, geographical analysis, machine learning, and scenario-based optimization.

## Dataset

- 10,194 historical order lines
- 18 original dataset attributes
- 15 products
- 5 factories
- 4 customer regions
- 4 shipping modes

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Plotly
- Streamlit
- Pgeocode
- Joblib

## Key Features

- Data preprocessing and exploratory data analysis
- Product-factory mapping
- Geographical shipping distance calculation
- Machine learning distance prediction
- K-Means route clustering
- Factory reassignment simulation
- Estimated shipping-time comparison
- Scenario-based profit optimization
- Interactive speed versus profit priority
- Scenario evidence scoring
- Financial risk analysis
- Recommendation coverage calculation
- CSV recommendation downloads

## Machine Learning Models

1. Linear Regression
2. Random Forest Regressor
3. Gradient Boosting Regressor

Models are evaluated using MAE, RMSE and R².

## Dashboard Modules

1. Executive Overview
2. Exploratory Data Analysis
3. Factory & Route Analysis
4. ML Model Performance
5. Factory Simulator
6. Profit Optimization
7. Risk & Evidence Analysis
8. Project Information

## Installation

python -m pip install -r requirements.txt

## Run the Application

python -m streamlit run app.py

## Limitations

- Original shipment dates require source validation.
- Machine learning models predict geographical distance rather than actual shipping lead time.
- Shipping-time and financial estimates are assumption-based.
- Scenario evidence scores are heuristic, not statistical confidence probabilities.
- Alternative factory production capability and capacity remain unverified.

## Future Scope

- Validated shipping lead-time prediction
- Actual freight cost integration
- Factory capacity optimization
- Manufacturing feasibility validation
- Real-time logistics monitoring

## Developed By

Irfan Shaikh

M.Sc. Information Technology

Unified Mentor Internship Project
