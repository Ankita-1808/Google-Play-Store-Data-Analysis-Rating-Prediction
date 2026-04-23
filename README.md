# Google-Play-Store-Data-Analysis-Rating-Prediction
Data Science project showcasing analytical thinking through EDA, sentiment analysis, and machine learning on Google Play Store data.

 Project Overview

This project focuses on extracting meaningful insights from real-world app data and building a predictive model to estimate app ratings based on various features.

It covers the complete data science workflow:
- Data Cleaning
- Exploratory Data Analysis (EDA)
- Sentiment Analysis (NLP)
- Feature Engineering
- Machine Learning Modeling

## Dataset

- `googleplaystore.csv` – App details (category, rating, installs, etc.)
- `googleplaystore_user_reviews.csv` – User reviews for sentiment analysis

---
## Tech Stack

- **Python**
- **Pandas, NumPy** – Data processing
- **Matplotlib, Seaborn** – Visualization
- **TextBlob** – Sentiment Analysis (NLP)
- **Scikit-learn** – Machine Learning

## Key Features

Data Cleaning
- Removed duplicates and missing values
- Cleaned columns like `Installs`, `Price`, and `Size`
- Converted data into usable numeric formats

Exploratory Data Analysis (EDA)
- Rating distribution of apps
- Top app categories
- Free vs Paid apps comparison
- Relationship between installs and ratings

## Sentiment Analysis
- Applied NLP on user reviews using **TextBlob**
- Classified sentiments into:
  - Positive 
  - Negative 
  - Neutral 

Feature Engineering
- Log transformation:
  - `Reviews_log`
  - `Installs_log`

## Machine Learning Model
- Model Used: **Random Forest Regressor**
- Target Variable: `Rating`

---

## Model Performance

| Metric | Value |
|------|------|
| RMSE |  0.52 |
| R² Score | -0.096 |


##  Visualizations

- Rating Distribution Histogram
- Top Categories Bar Chart
- Sentiment Distribution
- Feature Importance Plot
- Correlation Matrix


## Key Insights

- Most app ratings fall between **4.0 and 4.5**
- Free apps dominate the Play Store
- Positive user sentiment strongly correlates with higher ratings
- Reviews and installs are key drivers of app success

