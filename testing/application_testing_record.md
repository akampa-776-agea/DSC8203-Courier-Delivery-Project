# Application Functional Testing Record

**Project:** Courier Delivery and Customer Experience  
**Course:** DSC8203 – Data Science Lifecycle  
**Semester:** Advent 2026  
**Testing date:** 10 December 2026

## 1. Purpose

The purpose of this testing exercise was to verify that the Streamlit application launches, accepts user inputs, executes the saved models and displays the expected outputs.

## 2. Delivery Delay Assessment Tests

| Test ID | Test description | Expected result | Actual result | Status |
|---|---|---|---|---|
| D01 | Submit order characteristics below the 0.55 threshold | Delay not flagged | 48.5%; delay not flagged | PASS |
| D02 | Submit order characteristics above the 0.55 threshold | Potential delivery delay | 70.4%; potential delay displayed | PASS |
| D03 | Display operational recommendations | Appropriate recommendations displayed | Recommendation panel displayed | PASS |
| D04 | Display model limitations | Experimental warning displayed | Warning displayed | PASS |

## 3. Customer Sentiment Analysis Tests

| Test ID | Test description | Expected result | Actual result | Status |
|---|---|---|---|---|
| S01 | Submit a positive Portuguese review | Positive sentiment | Positive (97.98%) | PASS |
| S02 | Submit a negative Portuguese review | Negative sentiment | Negative (88.71%) | PASS |
| S03 | Submit a neutral Portuguese review | Neutral sentiment | Neutral (53.15%) | PASS |

## 4. Overall Functional Testing Summary

| Component | Tests conducted | Passed | Failed |
|---|---:|---:|---:|
| Delivery assessment and recommendations | 4 | 4 | 0 |
| Customer sentiment analysis | 3 | 3 | 0 |
| **Total** | **7** | **7** | **0** |

## 5. Testing Limitations

These tests establish that the application interfaces, model-loading procedures and prediction functions operate for the selected test inputs.

They do not establish general predictive accuracy or operational reliability.

The delivery-delay model demonstrated weak performance during independent final holdout evaluation. The application is therefore an experimental academic prototype and should not be used as the sole basis for operational decisions.

The sentiment tests use illustrative Portuguese reviews and do not replace independent evaluation using labelled customer reviews.

## 6. Conclusion

The functional tests were successfully completed. Both application components produced outputs for the selected test cases, and the delivery assessment displayed the intended operational recommendations and model limitations.

Further validation using locally representative Ugandan courier data is required before operational deployment.