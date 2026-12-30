"""Leakage-aware regression training utilities."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from functools import partial

MODELS = {"Linear Regression": LinearRegression, "Ridge": Ridge, "Lasso": Lasso, "Decision Tree": partial(DecisionTreeRegressor,random_state=42), "Random Forest": partial(RandomForestRegressor,random_state=42,n_estimators=100,n_jobs=-1)}

def build_pipeline(X: pd.DataFrame, estimator) -> Pipeline:
    numeric = list(X.select_dtypes(include="number").columns); categorical = [c for c in X.columns if c not in numeric]
    prep = ColumnTransformer([("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric), ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical)], remainder="drop")
    return Pipeline([("preprocess", prep), ("model", estimator)])

def train_regressor(frame: pd.DataFrame, target: str, features: list[str], model_name: str, test_size: float = .2, random_state: int = 42) -> dict:
    if target not in frame or not features: raise ValueError("Choose a target and at least one feature.")
    if target in features: raise ValueError("The target cannot also be an input feature.")
    data = frame[features + [target]].copy()
    data[target] = pd.to_numeric(data[target], errors="coerce")
    data = data.dropna(subset=[target])
    if len(data) < 5: raise ValueError("At least five valid target observations are required.")
    X, y = data[features], data[target]
    estimator = MODELS[model_name]()
    pipeline = build_pipeline(X, estimator)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    pipeline.fit(X_train, y_train); pred = pipeline.predict(X_test)
    metrics = {"MAE": float(mean_absolute_error(y_test, pred)), "MSE": float(mean_squared_error(y_test, pred)), "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))), "R²": float(r2_score(y_test, pred)) if len(y_test)>1 else float("nan")}
    return {"pipeline": pipeline, "metrics": metrics, "predictions": pd.DataFrame({"actual": y_test, "predicted": pred}, index=y_test.index), "features": features, "target": target, "model": model_name}

def compare_regressors(frame: pd.DataFrame, target: str, features: list[str], folds: int = 5) -> pd.DataFrame:
    if target not in frame or target in features or not features: raise ValueError("Choose a target and separate input features.")
    data=frame[features+[target]].copy(); data[target]=pd.to_numeric(data[target],errors="coerce"); data=data.dropna(subset=[target])
    if len(data)<3: raise ValueError("At least three valid target observations are needed for cross-validation.")
    original_count=len(data)
    if len(data)>12000: data=data.sample(n=12000,random_state=42)
    fold_count=min(max(2,int(folds)),len(data)); X=data[features]; y=data[target]
    splitter=KFold(n_splits=fold_count,shuffle=True,random_state=42); rows=[]
    for name,factory in MODELS.items():
        scores=cross_validate(build_pipeline(X,factory()),X,y,cv=splitter,scoring={"mae":"neg_mean_absolute_error","rmse":"neg_root_mean_squared_error","r2":"r2"},error_score="raise")
        rows.append({"model":name,"CV MAE mean":float(-scores["test_mae"].mean()),"CV MAE std":float(scores["test_mae"].std()),"CV RMSE mean":float(-scores["test_rmse"].mean()),"CV R² mean":float(scores["test_r2"].mean())})
    comparison=pd.DataFrame(rows).sort_values("CV MAE mean").reset_index(drop=True)
    comparison.attrs["original_observations"]=original_count; comparison.attrs["evaluated_observations"]=len(data)
    return comparison

def feature_effects(result: dict) -> pd.DataFrame:
    pipeline=result["pipeline"]; model=pipeline.named_steps["model"]; names=pipeline.named_steps["preprocess"].get_feature_names_out()
    if hasattr(model,"feature_importances_"): values=model.feature_importances_; label="Tree importance"
    elif hasattr(model,"coef_"): values=np.mean(np.abs(np.asarray(model.coef_)),axis=0) if np.asarray(model.coef_).ndim>1 else np.abs(np.asarray(model.coef_)); label="Absolute coefficient"
    else: return pd.DataFrame(columns=["feature","value","measure"])
    return pd.DataFrame({"feature":names,"value":values,"measure":label}).sort_values("value",ascending=False).reset_index(drop=True)
