# Insurance Price Prediction Website

## Files
- `app.py`: Streamlit website and Linear Regression model.
- `requirements.txt`: Python packages needed.
- `insurance.csv`: Your dataset (copy this file into this folder; it is not included in this ZIP).

## Run on Windows

1. Install Python if it is not already installed.
2. Put your `insurance.csv` dataset in the same folder as `app.py`.
3. Open Command Prompt in this folder.
4. (Recommended) Create and activate a virtual environment:

   ```bash
   python -m venv venv
   venv\\Scripts\\activate
   ```

5. Install packages:

   ```bash
   pip install -r requirements.txt
   ```

6. Start the website:

   ```bash
   streamlit run app.py
   ```

7. Streamlit will open the website in your browser. If it does not, open the Local URL printed in Command Prompt (usually http://localhost:8501).

## Dataset columns required
`age`, `sex`, `bmi`, `children`, `smoker`, `region`, `charges`

The app trains a Linear Regression model when it starts. It splits the data into training and test sets, fits preprocessing only on the training data through a Scikit-learn Pipeline, and displays R² and MAE test metrics.

## Important
The app expects the standard insurance dataset values:
- `sex`: `male` / `female`
- `smoker`: `yes` / `no`
- `region`: `southwest`, `southeast`, `northwest`, `northeast`

If your CSV uses different spellings or column names, adjust them in `app.py`.
