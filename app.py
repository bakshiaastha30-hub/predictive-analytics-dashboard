import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

st.title("Predictive Analytics Dashboard")

df = pd.read_csv("retail_black_friday_sales_100k.csv")

st.subheader("Dataset Preview")
st.dataframe(df.head())

df['purchase_date'] = pd.to_datetime(df['purchase_date'])

sales = df.groupby('purchase_date')['purchase_amount'].sum().reset_index()

sales['Day'] = np.arange(len(sales))

X = sales[['Day']]
y = sales['purchase_amount']

model = LinearRegression()
model.fit(X, y)

future_days = np.arange(len(sales), len(sales)+30).reshape(-1,1)
future_sales = model.predict(future_days)

future_dates = pd.date_range(
    sales['purchase_date'].max(),
    periods=30
)

fig, ax = plt.subplots(figsize=(12,5))

ax.plot(sales['purchase_date'], y, label='Historical Sales')
ax.plot(future_dates, future_sales, label='Predicted Sales')

ax.set_title("Sales Forecast Prediction")
ax.set_xlabel("Date")
ax.set_ylabel("Sales")

ax.legend()

st.pyplot(fig)