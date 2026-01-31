import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler,LabelEncoder,OneHotEncoder
import pandas as pd
import pickle

#load the trained model
model=tf.keras.models.load_model('model.h5')

#load encoders and scaler
##save the encoder and scalar
with open('label_encoder_geo.pkl','rb') as file:
    label_encoder_geo=pickle.load(file)
with open('label_encoder_gender.pkl','rb') as file:
    label_encoder_gender=pickle.load(file)
with open('scaler.pkl','rb') as file:
    scaler=pickle.load(file)   

##streamlit app
import streamlit as st

st.title("Customer Churn Prediction")

st.subheader("Enter Customer Details")

# Numeric inputs
credit_score = st.number_input(
    "Credit Score",
    min_value=300,
    max_value=900,
    value=600,
    step=1
)

age = st.slider(
    "Age",
    min_value=18,
    max_value=100,
    value=40,
    step=1
)

tenure = st.slider(
    "Tenure (Years)",
    min_value=0,
    max_value=10,
    value=3,
    step=1
)

balance = st.number_input(
    "Account Balance",
    min_value=0.0,
    value=600000.0,
    step=1000.0
)

estimated_salary = st.number_input(
    "Estimated Salary",
    min_value=0.0,
    value=50000.0,
    step=1000.0
)

num_products = st.selectbox(
    "Number of Products",
    options=[1, 2, 3, 4],
    index=1
)

# Categorical inputs
geography = st.selectbox(
    "Geography",
    options=["France", "Germany", "Spain"],
    index=0
)

gender = st.radio(
    "Gender",
    options=["Male", "Female"]
)

# Binary inputs
has_cr_card = st.selectbox(
    "Has Credit Card",
    options=[0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No",
    index=1
)

is_active_member = st.selectbox(
    "Is Active Member",
    options=[0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No",
    index=1
)

# Collect inputs
input_data = pd.DataFrame({
    'CreditScore': [credit_score],
    # 'Geography': [geography],
    'Gender': [label_encoder_gender.transform([gender])[0]],
    'Age': [age],
    'Tenure': [tenure],
    'Balance': [balance],
    'NumOfProducts': [num_products],
    'HasCrCard': [has_cr_card],
    'IsActiveMember': [is_active_member],
    'EstimatedSalary': [estimated_salary]
})

# st.subheader("Input Data Preview")
# st.json(input_data)

geo_encoded=label_encoder_geo.transform([[geography]]).toarray()
geo_encoded_df=pd.DataFrame(geo_encoded,columns=label_encoder_geo.get_feature_names_out(['Geography']))

input_data=pd.concat([input_data.reset_index(drop=True),geo_encoded_df],axis=1)


input_data_scaled=scaler.transform(input_data)

prediction=model.predict(input_data_scaled)
prediction_proba=prediction[0][0]

st.write(f'Churn Probablity:{prediction_proba}')

if prediction_proba > 0.5:
    st.write("Customer will remain here")
else:
    st.write("customer will churn")
