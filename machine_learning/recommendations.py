"""Content-based crop recommendations grounded in uploaded observations."""
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import euclidean_distances

def recommend_crops(frame: pd.DataFrame, crop_column: str, features: list[str], conditions: dict[str, float], top_n: int = 5) -> pd.DataFrame:
    usable = [c for c in features if c in frame and c in conditions]
    if crop_column not in frame or not usable: raise ValueError("Choose a crop column and matching numeric conditions.")
    subset = frame[[crop_column] + usable].copy()
    for col in usable: subset[col] = pd.to_numeric(subset[col], errors="coerce")
    subset = subset.dropna(subset=[crop_column])
    if subset.empty: raise ValueError("No crop labels are available.")
    usable=[col for col in usable if subset[col].notna().any()]
    if not usable: raise ValueError("Selected condition columns have no observed numeric values.")
    imputer = SimpleImputer(strategy="median"); values = imputer.fit_transform(subset[usable]); query = imputer.transform(pd.DataFrame([{c:conditions[c] for c in usable}]))
    scaler = StandardScaler().fit(values); distances = euclidean_distances(scaler.transform(values), scaler.transform(query)).ravel()
    subset = subset.assign(distance=distances)
    grouped = subset.groupby(crop_column).agg(distance=("distance","mean"), observations=(crop_column,"size"), **{f"{c} mean":(c,"mean") for c in usable}).sort_values("distance")
    grouped["suitability score"] = (100 / (1 + grouped.distance)).clip(0,100).round(1)
    return grouped.head(top_n).reset_index()
