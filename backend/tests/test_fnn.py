"""The saved FNN role classifier (Part A) loads and gives well-formed predictions.

Loads the real embedding model and weights, so it takes a few seconds.
"""

import pytest

from app.fnn import predict_fit, resume_too_short
from app.schemas import CandidateProfile

DS_RESUME = """Jordan Lee, Data Scientist
Data Scientist, ShopCo (2022 - Present)
- Built a customer churn model with gradient boosting that improved retention campaign ROI by 18%.
- Designed and analysed A/B tests for pricing experiments; wrote SQL pipelines over billions of rows.
- Trained a BERT-based text classifier for product reviews in PyTorch and served it with Docker.
- Presented findings to product and marketing leadership with Tableau dashboards.
Data Analyst Intern, FinStart (2021)
- Cleaned and modelled transaction data with pandas and scikit-learn; built a fraud anomaly detector.
- Automated weekly KPI reporting in Python, saving 6 hours per week.
Education: MS Data Science, Northeastern University (2022); BS Mathematics (2020)
Skills: Python, SQL, pandas, NumPy, scikit-learn, PyTorch, statistics, hypothesis testing, A/B testing,
deep learning, NLP, Tableau, Docker, AWS, Git, data visualisation, experiment design, forecasting.
"""


def profile(text: str) -> CandidateProfile:
    return CandidateProfile(skills=[], experience=[], raw_text=text)


def test_prediction_is_well_formed_and_sensible():
    fit = predict_fit(profile(DS_RESUME))
    assert len(fit.top_roles) == 3
    probs = [p for _, p in fit.top_roles]
    assert probs == sorted(probs, reverse=True) and all(0 <= p <= 1 for p in probs)
    assert fit.predicted_role == fit.top_roles[0][0] and fit.confidence == probs[0]
    assert fit.predicted_role == "Data Science"


def test_short_resume_is_flagged():
    assert resume_too_short(profile("Python developer."))
    long_resume = DS_RESUME + "\n" + DS_RESUME  # past the 1,200-character threshold
    assert len(long_resume) >= 1200 and not resume_too_short(profile(long_resume))


def test_empty_profile_raises():
    with pytest.raises(ValueError):
        predict_fit(profile("   "))
