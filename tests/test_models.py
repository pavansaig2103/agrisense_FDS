import pandas as pd
import pytest
from pathlib import Path
from machine_learning.regression import train_regressor, compare_regressors, feature_effects
from machine_learning.classification import classify_yield
from machine_learning.clustering import cluster
from machine_learning.recommendations import recommend_crops
from machine_learning.dimensionality_reduction import reduce

@pytest.fixture
def data():
    return pd.read_csv("datasets/samples/crop_production.csv")

def test_regression_produces_holdout_metrics(data):
    result = train_regressor(data, "yield_t_per_ha", ["area_hectares", "year"], "Ridge")
    assert set(result["metrics"]) == {"MAE", "MSE", "RMSE", "R²"}
    assert len(result["predictions"]) > 0

def test_target_leakage_input_rejected(data):
    with pytest.raises(ValueError): train_regressor(data, "yield_t_per_ha", ["yield_t_per_ha"], "Linear Regression")

def test_regression_comparison_and_effects(data):
    comparison=compare_regressors(data,"yield_t_per_ha",["area_hectares","year"],3)
    assert set(comparison.model)==set(["Linear Regression","Ridge","Lasso","Decision Tree","Random Forest"])
    result=train_regressor(data,"yield_t_per_ha",["area_hectares","year"],"Random Forest")
    assert not feature_effects(result).empty

def test_classification_metrics(data):
    result = classify_yield(data, "yield_t_per_ha", ["area_hectares", "year"])
    assert 0 <= result["metrics"]["Accuracy"] <= 1

def test_clustering_and_projection(data):
    features=["rainfall_mm","temperature_c","soil_ph"]
    assert cluster(data,features,3)["profile"].shape[0] == 3
    assert reduce(data,features)["coordinates"].shape == (len(data), 2)
    lda=reduce(data,features,"LDA","crop")
    assert lda["coordinates"].shape==(len(data),2)

def test_recommendations_are_dataset_grounded(data):
    result = recommend_crops(data, "crop", ["year", "area_hectares"], {"year": 2020, "area_hectares": 1000})
    assert set(result["crop"]).issubset(set(data["crop"]))

def test_streamlit_all_pages_execute():
    from streamlit.testing.v1 import AppTest
    from config.settings import NAVIGATION
    app=AppTest.from_file(Path(__file__).resolve().parents[1]/"app.py",default_timeout=30).run()
    assert len(app.exception)==0
    active=app.session_state["active_dataset"]
    app.session_state["datasets"][active]=app.session_state["datasets"][active].head(1200).copy()
    app.session_state["originals"][active]=app.session_state["originals"][active].head(1200).copy()
    for page in NAVIGATION[1:]:
        app.radio[0].set_value(page).run()
        assert not app.exception, f"Page {page} raised: {[error.message for error in app.exception]}"
    app.selectbox[0].set_value("admin_demo").run()
    app.radio[0].set_value("Explore Data").run()
    assert app.session_state["current_page"] == "Explore Data"
    assert app.session_state["demo_user"]=="admin_demo"
    assert not app.exception
