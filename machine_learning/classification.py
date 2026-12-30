"""Yield-band classification."""
from __future__ import annotations
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from functools import partial

CLASSIFIERS = {"Logistic Regression": partial(LogisticRegression,max_iter=1000,random_state=42), "Decision Tree": partial(DecisionTreeClassifier,random_state=42), "Random Forest": partial(RandomForestClassifier,random_state=42,n_estimators=200,n_jobs=-1)}

def classify_yield(frame: pd.DataFrame, target: str, features: list[str], algorithm: str = "Random Forest", test_size: float = .25) -> dict:
    if target in features or not features: raise ValueError("Select input features separate from target.")
    yv = pd.to_numeric(frame[target], errors="coerce"); valid = yv.notna()
    quantiles,edges=pd.qcut(yv[valid],q=3,retbins=True,duplicates="drop")
    band_count=max(1,len(edges)-1); band_names={1:["Single"],2:["Low","High"],3:["Low","Medium","High"]}[min(3,band_count)]
    labels=quantiles.cat.rename_categories(band_names)
    X = frame.loc[valid, features].select_dtypes(include="number").replace([float("inf"), -float("inf")], float("nan"))
    if X.shape[1] == 0 or labels.nunique() < 2: raise ValueError("Need numeric input features and at least two distinct target bands.")
    if labels.value_counts().min()<2: raise ValueError("At least two records per derived yield band are required for a stratified evaluation split.")
    X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=test_size, random_state=42, stratify=labels)
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), CLASSIFIERS[algorithm]())
    model.fit(X_train, y_train); pred = model.predict(X_test)
    return {"model": model, "actual": y_test, "predicted": pred, "features": list(X.columns), "metrics": {"Accuracy": accuracy_score(y_test,pred), "Precision (weighted)": precision_score(y_test,pred,average="weighted",zero_division=0), "Recall (weighted)": recall_score(y_test,pred,average="weighted",zero_division=0), "F1 (weighted)": f1_score(y_test,pred,average="weighted",zero_division=0)}, "confusion": confusion_matrix(y_test,pred), "report": classification_report(y_test,pred,zero_division=0)}
