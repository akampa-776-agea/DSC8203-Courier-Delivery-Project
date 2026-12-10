# Courier Delivery and Customer Experience

**Predicting Delivery Delays and Analysing Customer Experiences in E-commerce Logistics: A Data Science Approach to Improving Courier Service Delivery in Uganda**

**Course:** DSC8203 – Data Science Lifecycle  
**Semester:** Advent 2026  
**Institution:** Uganda Christian University

**Students:**
- Akampa Godfrey – B38625
- Nakitende Kevin – B38634

---

## 1. Project Overview

This project applies the data science lifecycle to delivery-delay prediction and customer experience analysis in e-commerce logistics.

It develops an experimental decision-support application combining two analytical components:

1. **Delivery Delay Prediction:** Uses statistical and machine learning techniques to estimate the probability of a delivery delay based on order characteristics.
2. **Customer Sentiment Analysis:** Applies natural language processing (NLP) to classify customer reviews into positive, neutral and negative sentiment categories.

The intended stakeholder is the Operations Manager of a hypothetical Ugandan courier and logistics company. The project explores how data-driven insights could support delivery monitoring, service improvement and customer communication.

The empirical analysis uses Brazilian e-commerce data. Therefore, the findings should not be interpreted as direct evidence of delivery conditions in Uganda. Application to Ugandan courier operations would require locally collected data, model adaptation and independent validation.

## 2. Dataset and Data Source

The project uses the **Brazilian E-Commerce Public Dataset by Olist**, obtained through Kaggle.

**Dataset source:** [Brazilian E-Commerce Public Dataset by Olist – Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

**Data origin:** Brazil.

The dataset contains information on:

- Customer orders.
- Order items and product details.
- Sellers.
- Payments.
- Delivery and fulfilment timestamps.
- Customer reviews.
- Product categories.
- Geolocation information.

The structured order data supports delivery-delay analysis and predictive modelling, while the customer review records provide text for sentiment analysis.

**Licensing:** The dataset is distributed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International licence (CC BY-NC-SA 4.0). Users should observe the applicable attribution, non-commercial-use and share-alike conditions.

## 3. Project Objectives

The main objectives are to:

1. Examine factors associated with delivery delays.
2. Develop and evaluate statistical and machine learning models for delivery-delay prediction.
3. Analyse customer reviews using NLP techniques.
4. Examine the relationship between customer sentiment and delivery outcomes.
5. Develop an interactive Streamlit application for demonstrating delivery predictions and customer sentiment classification.
6. Translate analytical findings into practical recommendations for courier operations.

## 4. Project Structure

The project is organised into the following directories:

```text
DSC8203_Courier_Delivery_Project/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   ├── B38625_B38634_raw.csv
│   │   └── [Original Olist source CSV files]
│   │
│   ├── processed/
│   │   └── B38625_B38634_clean.csv
│   │
│   └── text/
│       └── B38625_B38634_text.csv
│
├── models/
│   ├── B38625_B38634_ML_model.pkl
│   ├── B38625_B38634_Stat_model.pkl
│   ├── B38625_B38634_recommended_model.pkl
│   └── sentiment_analysis_model.pkl
│
├── notebooks/
│   └── 01_data_acquisition_and_profiling.ipynb
│
├── outputs/
│   └── [Generated analytical charts and diagnostic figures]
│
│
├── testing/
│   └── application_testing_record.md
│
├── requirements.txt
└── README.md
```

The project separates source data, processed datasets, analytical notebooks, trained models, visual outputs, application code and testing documentation to support organisation and reproducibility.

## 5. Technologies and Libraries

The project was developed using Python and the following libraries:

| Library | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning, preprocessing and model evaluation |
| Statsmodels | Statistical modelling and diagnostics |
| NLTK | Text preprocessing and Portuguese linguistic processing |
| Joblib | Saving and loading trained models |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Streamlit | Interactive application development |

The application dependencies and package versions are specified in `requirements.txt`.

## 6. Installation and Setup

### 6.1 Requirements

The project was developed using Python 3.14.3.

Ensure that Python is installed and available from the command line.

### 6.2 Obtain the project

Clone the project repository:

```bash
git clone https://github.com/akampa-776-agea/DSC8203-Courier-Delivery-Project
```

Navigate into the project directory:

```bash
cd DSC8203_Courier_Delivery_Project
```

Alternatively, download and extract the project ZIP file from the repository.

### 6.3 Install dependencies

Install the required Python packages:

```bash
python -m pip install -r requirements.txt
```
### Live Application

The project application is deployed on Streamlit Community Cloud and can be accessed using the link below.

**Live App:** https://dsc8203-courier-delivery-projectgit-v2k59tvujgfjxoch8ust9v.streamlit.app/

**GitHub Repository:** https://github.com/akampa-776-agea/DSC8203-Courier-Delivery-Project

### 6.4 Obtain the original dataset

The project uses the Brazilian E-Commerce Public Dataset by Olist, obtained from Kaggle using the Kaggle API/CLI.

**Dataset:** https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

The original nine CSV files should be downloaded and extracted into:

```text
data/raw/
```

The Kaggle CLI requires an appropriately configured Kaggle account and API credentials. Credentials must be stored securely on the local machine and must never be included in the project repository.

The original source files should be retained separately from the processed datasets. The acquisition, profiling and integration procedures are documented in the project notebooks.

### 6.5 Download NLTK resources

The sentiment-analysis component requires Portuguese stopwords and the RSLP stemming algorithm.

Run the following command once:

```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('rslp')"
```

### 6.6 Run the application

From the project root directory, execute:

```bash
python -m streamlit run app/app.py
```

Streamlit will provide a local URL, normally:

```text
http://localhost:8501
```

Open the URL in a web browser to access the application.

## 7. Application Components

### 7.1 Delivery Delay Assessment

The delivery prediction interface accepts the following order characteristics:

- Purchase year.
- Purchase month.
- Number of items.
- Total order price.
- Total freight charge.
- Number of unique products.
- Number of unique sellers.

The application uses the trained Gradient Boosting model to estimate the probability of a delivery delay.

A classification threshold of 0.55 is applied to display either:

- Potential delivery delay.
- Delay not flagged.

The application also provides an operational recommendation panel to guide order verification, shipment monitoring and customer communication.

These recommendations are illustrative decision-support suggestions and do not constitute confirmed delivery information.


### 7.2 Customer Sentiment Analysis

The sentiment interface accepts customer reviews written in Portuguese.

The text-processing procedure includes:

- Lowercase conversion.
- Removal of HTML tags and URLs.
- Removal of unwanted characters.
- Stopword removal while preserving negation terms.
- Portuguese RSLP stemming.
- TF-IDF vectorisation.

The trained Logistic Regression model classifies reviews into:

- Positive.
- Neutral.
- Negative.

The application displays the predicted sentiment and estimated probabilities for the three sentiment categories.

## 8. Model Evaluation and Results

### 8.1 Delivery-delay prediction

The delivery-delay models were evaluated using a chronological training and testing approach. This allowed the models to be assessed on later orders rather than relying exclusively on randomly selected observations.

The final holdout test results were:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 0.9471 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Logistic Regression | 0.9466 | 0.0000 | 0.0000 | 0.0000 | 0.3431 |
| Spline Logistic Regression | 0.9470 | 0.0000 | 0.0000 | 0.0000 | 0.3627 |
| Random Forest | 0.9471 | 0.0000 | 0.0000 | 0.0000 | 0.3772 |
| Gradient Boosting | 0.8842 | 0.0381 | 0.0490 | 0.0428 | 0.3817 |
| HistGradientBoosting | 0.9344 | 0.0308 | 0.0078 | 0.0125 | 0.3818 |

The results indicate weak predictive performance on the final holdout test set. Although Gradient Boosting identified some delayed orders, its precision and recall remained low.

The high accuracy values for some models should not be interpreted as evidence of good predictive performance because the test dataset contained substantially more on-time deliveries than delayed deliveries.

Consequently, the delivery-delay model is retained as an experimental academic model rather than an operationally approved prediction system.

### 8.2 Customer sentiment classification

Two text-classification models were evaluated using TF-IDF representations of the Portuguese customer reviews.

| Model | Accuracy | Macro F1-score |
|---|---:|---:|
| Multinomial Naive Bayes | 0.8472 | 0.6112 |
| Logistic Regression | 0.8016 | 0.6674 |

Logistic Regression was selected as the preferred sentiment model because it achieved a higher macro F1-score and better recognition of the neutral sentiment category.

Multinomial Naive Bayes achieved higher overall accuracy, but its performance across the sentiment classes was less balanced.

### 8.3 Relationship between sentiment and delivery outcomes

The analysis also examined the association between customer sentiment and delivery outcomes.

The findings indicated that:

- Positive reviews represented approximately 72.8% of matched on-time delivery reviews.
- Negative reviews represented approximately 67.28% of matched delayed delivery reviews.

A chi-square test indicated a statistically significant association between sentiment and delivery outcome (χ² = 5,197.69, df = 2, p < 0.001), with Cramér's V = 0.3656.

These results demonstrate an association in the analysed dataset; they do not establish that delivery delays alone caused negative customer sentiment.

## 9. Important Limitations

The project has several limitations:

1. **Geographical limitation:** The empirical dataset represents Brazilian e-commerce transactions, not Ugandan courier operations.
2. **Delivery prediction performance:** The delivery models demonstrated weak generalisation on the final holdout test set.
3. **Class imbalance:** Delayed deliveries represented a relatively small proportion of the observations, affecting the classification results.
4. **Language limitation:** The sentiment model was trained on Portuguese reviews and is not directly applicable to English or Ugandan local-language reviews.
5. **Operational limitation:** The application uses model estimates and does not connect to live courier tracking systems.

The application should therefore be treated as an academic prototype. Its predictions should not replace verified operational information or human judgement.

## 10. Ethical Considerations

The project considers responsible data use through:

- Avoidance of unnecessary personal information in modelling.
- Prevention of target leakage during model development.
- Appropriate treatment of customer reviews.
- Transparency about model performance and limitations.
- Recognition of the geographical and linguistic limitations of the data.
- Human oversight in operational decision-making.
- Respect for the dataset's licensing conditions.

The application is intended for academic demonstration and should not be treated as a production-ready logistics management system.

## 11. Reproducibility

For reproducibility:

- Use the package versions specified in `requirements.txt`.
- Retain the original dataset and document its source.
- Maintain the project notebooks and generated analytical outputs.
- Use the random seeds documented in the analysis notebooks.
- Preserve the saved model artefacts alongside their corresponding preprocessing procedures.
- Download the required NLTK resources before running the application.
- Follow the installation instructions before launching the Streamlit application.
- - The random seed used for reproducible model fitting and hyperparameter searches is `42` where supported by the relevant algorithms.

The original dataset should be obtained from the cited Kaggle source. Any redistribution or reuse should comply with the applicable dataset licence.

## 12. Future Improvements

Future work could include:

1. Collecting Ugandan courier delivery and customer review data.
2. Improving delivery prediction through additional operational variables.
3. Evaluating alternative modelling approaches and classification thresholds.
4. Improving model calibration and temporal generalisation.
5. Extending customer sentiment analysis to locally relevant languages.
6. Developing systematic model monitoring and retraining procedures.
7. Integrating the application with verified courier tracking information.

## 13. Authors

**Akampa Godfrey**  
Access Number: B38625

**Nakitende Kevin**  
Access Number: B38634

**Course:** DSC8203 – Data Science Lifecycle  
**Semester:** Advent 2026  
**Institution:** Uganda Christian University

---

*This project was developed for academic purposes as part of the DSC8203 Data Science Lifecycle examination.*

**Repository:** `https://github.com/akampa-776-agea/DSC8203-Courier-Delivery-Project`