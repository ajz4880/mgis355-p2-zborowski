# That A Boy Goaltending – Training Analytics

**Alex Zborowski | MGIS 355 – Project 2**

## Project Overview

As a lacrosse goalie and the owner of That A Boy Goaltending,I wanted to explore how historical professional lacrosse data
could help me make more informed coaching decisions.

This project uses historical PLL shooting data and machine learning to estimate save probabilities and identify shooting
locations that should receive greater training attention.

## Business Question

Which shooting locations should receive greater training attention based on shot difficulty and historical frequency?

## Application Features

- Interactive lacrosse shooting zone map
- Ranked training priorities
- Shot difficulty and save probability predictor
- Machine learning model comparisons
- Interactive threshold analysis
- Dynamic confusion matrix
- Coaching recommendations
- Model limitations and responsible use

## Dataset

The project uses 4,523 cleaned shot observations from the 2019–2021 PLL seasons.

- Training: 2019
- Validation: 2020
- Testing: 2021

Additional information about the data source, preparation, and redistribution restrictions is available in data.md.

## Key Findings

- Outside Middle received the highest training priority.
- Inside Middle had the lowest historical save percentage
  of 37.09%.
- Distance contributed more predictive value than signed
  shooting angle in the selected logistic regression model.
- Logistic regression achieved a test ROC AUC of 0.5944,
  compared to 0.5000 for the baseline.
- The selected model produced a testing cost of 52.13 units
  per 100 shots, compared to 51.65 for the baseline.

The model improved probability prediction performance but did not reduce testing cost. Therefore, I recommend using
the application as a supplemental coaching tool rather than a replacement for coaching judgment.

## Running the Application Locally

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Launch the Streamlit application:

```bash
python -m streamlit run app.py
```

The application loads the saved machine learning model and does not require retraining.

## Project Documentation

- `model.ipynb` – Data exploration, model development,
  evaluation, and verification
- `app.py` – Interactive Streamlit application
- `model.joblib` – Saved logistic regression model
- `model_metadata.json` – Model settings and input ranges
- `data.md` – Data source and preparation documentation
- `model_card.md` – Model performance and limitations
- `verification.md` – Independent verification and testing
- `disclosure.md` – AI usage and student contributions
- `requirements.txt` – Required Python dependencies
- `prepare_data.py` – Data preparation and reproducibility

## Project Links

- Live Streamlit Application: https://mgis355-p2-zborowski-b2szmpnedi8kz9igdbaxku.streamlit.app/
- Video Demonstration: https://youtu.be/iovUSHMaNio

## Author

Alex Zborowski

Rochester Institute of Technology

MGIS 355 – Business Intelligence

That A Boy Goaltending