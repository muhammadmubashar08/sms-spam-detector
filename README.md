# SMS Spam Detector

**🔗 Live app:** https://sms-spam-detector-23x8xjb6xgtypzkyfjfyax.streamlit.app/

An end-to-end machine learning system that classifies SMS messages as **spam** or **ham** (legitimate), built from raw unstructured text and deployed as a web app.

Course project for **AIC354 – Machine Learning Fundamentals** (Assignment 4), COMSATS University Islamabad, Lahore Campus.

## Overview
- **Problem:** Binary text classification (spam vs. ham)
- **Dataset:** [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (5,572 messages, about 13% spam)
- **Feature extraction:** TF-IDF (unigrams + bigrams, English stop words removed)
- **Evaluation:** 80/20 stratified train-test split; accuracy, precision, recall and F1
- **Algorithms compared:** Multinomial Naive Bayes, Logistic Regression, Linear SVM, Random Forest, K-Nearest Neighbors, Decision Tree
- **Model selection:** best F1 score on the spam class (the data is imbalanced, so accuracy alone is misleading)
- **Deployment:** Streamlit Community Cloud


## Repository structure
| File | Purpose |
|---|---|
| `SMS_Spam_Detection.ipynb` | Data loading, TF-IDF, model comparison, evaluation, model export |
| `streamlit_app.py` | Streamlit web app that loads the model and predicts |
| `spam_model.joblib` | Trained pipeline (TF-IDF vectorizer + best classifier) |
| `requirements.txt` | Python dependencies |

## Run locally
```bash
git clone https://github.com/muhammadmubashar08/sms-spam-detector.git
cd sms-spam-detector
python -m venv venv
source venv/Scripts/activate     
pip install -r requirements.txt
streamlit run streamlit_app.py
```


## Author
Muhammad Mubashar
