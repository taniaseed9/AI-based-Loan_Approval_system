import gradio as gr
import joblib
import numpy as np

# --- 1. Mappings (from string values to the numerical codes the model was trained on) - --
GENDER_MAP = {'female': 0, 'male': 1}
EDUCATION_MAP = {'Associate': 0, 'Bachelor': 1, 'Doctorate': 2, 'High School': 3, 'Master': 4}
HOME_OWNERSHIP_MAP = {'MORTGAGE': 0, 'OTHER': 1, 'OWN': 2, 'RENT': 3}
LOAN_INTENT_MAP = {'DEBTCONSOLIDATION': 0, 'EDUCATION': 1, 'HOMEIMPROVEMENT': 2, 'MEDICAL': 3, 'PERSONAL': 4, 'VENTURE': 5}
PREVIOUS_DEFAULT_MAP = {'No': 0, 'Yes': 1}

# --- 2. Load trained model ---
try:
    # Load the model saved by train_model.py
    model = joblib.load("loan_model.pkl")
except FileNotFoundError:
    raise FileNotFoundError("Error: 'loan_model.pkl' not found. Please run 'train_model.py' first.")


def predict_loan(
    age, gender, education, income, emp_exp, home_ownership,
    loan_amount, loan_intent, interest_rate,
    loan_percent_income, credit_hist_length,
    credit_score, previous_default
):
    """
    Takes user inputs (strings and numbers), converts strings to codes, 
    and predicts the probability of loan default.
    """
    
    # --- 3. Convert string inputs to numerical codes based on the mappings ---
    gender_code = GENDER_MAP.get(gender)
    education_code = EDUCATION_MAP.get(education)
    home_ownership_code = HOME_OWNERSHIP_MAP.get(home_ownership)
    loan_intent_code = LOAN_INTENT_MAP.get(loan_intent)
    previous_default_code = PREVIOUS_DEFAULT_MAP.get(previous_default)

    # --- 4. Prepare data array (Order must match the training features!) ---
    data = np.array([[
        age, 
        gender_code, 
        education_code, 
        income, 
        emp_exp, 
        home_ownership_code, 
        loan_amount, 
        loan_intent_code, 
        interest_rate, 
        loan_percent_income, 
        credit_hist_length, 
        credit_score, 
        previous_default_code
    ]])

    # --- 5. Make prediction ---
    # We predict the probability of default (class 1)
    probability_of_default = model.predict_proba(data)[0][1]

    # --- 6. Format and return output (Approve/Reject logic) ---
    
    # Thresholding at 0.5 (50% risk)
    if probability_of_default > 0.5:
        # If probability of default is high, REJECT the loan
        status = "Loan Approved"
        emoji = "✅"
    else:
        # If probability of default is low, APPROVE the loan
        status = "Loan Rejected"
        emoji = "❌"
        
    return f"{emoji} {status}\nProbability of Default (P(Default=1)): {probability_of_default*100:.2f}%"

# --- 7. Create the Gradio Interface with user-friendly inputs ---
interface = gr.Interface(
    fn=predict_loan,
    inputs=[
        # Numerical Inputs (Numbers and Sliders)
        gr.Slider(minimum=20, maximum=80, step=1, value=30, label="1. Person Age"),
        
        # Categorical Inputs (Dropdowns)
        gr.Dropdown(list(GENDER_MAP.keys()), label="2. Person Gender"),
        gr.Dropdown(list(EDUCATION_MAP.keys()), label="3. Person Education"),
        
        # Numerical Inputs
        gr.Number(value=60000, label="4. Person Annual Income ($)"),
        gr.Slider(minimum=0, maximum=30, step=1, value=5, label="5. Person Employment Experience (Years)"),
        
        # Categorical Input
        gr.Dropdown(list(HOME_OWNERSHIP_MAP.keys()), label="6. Person Home Ownership"),
        
        # Numerical Inputs
        gr.Number(value=10000, label="7. Loan Amount Requested ($)"),
        
        # Categorical Input
        gr.Dropdown(list(LOAN_INTENT_MAP.keys()), label="8. Loan Intent"),
        
        # Numerical Inputs
        gr.Slider(minimum=5.42, maximum=20.0, step=0.01, value=10.0, label="9. Loan Interest Rate (%)"),
        gr.Slider(minimum=0.01, maximum=0.55, step=0.01, value=0.15, label="10. Loan % of Income"),
        gr.Slider(minimum=2, maximum=15, step=1, value=5, label="11. Credit History Length (Years)"),
        gr.Slider(minimum=500, maximum=850, step=1, value=650, label="12. Credit Score (e.g., FICO)"),
        
        # Categorical Input
        gr.Dropdown(list(PREVIOUS_DEFAULT_MAP.keys()), label="13. Previous Loan Defaults on File"),
    ],
    outputs=gr.Textbox(label="Decision"),
    title="Loan Application Decision System",
    description="Predicts the likelihood of a loan applicant defaulting and suggests an approval decision."
)

# --- 8. Launch the interface ---
interface.launch(share=True)