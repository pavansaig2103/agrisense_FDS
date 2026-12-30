"""Clustering utilities with descriptive cluster profiles."""
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

def cluster(frame: pd.DataFrame, features: list[str], k: int = 3, method: str = "K-Means") -> dict:
    X = frame[features].select_dtypes(include="number").replace([float("inf"),-float("inf")],float("nan"))
    if X.shape[1] < 2 or len(X) <= k: raise ValueError("Choose at least two numeric features and more rows than clusters.")
    values = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X))
    if method!="K-Means" and len(X)>5000: raise ValueError("Hierarchical clustering is limited to 5,000 rows because its distance matrix grows quadratically. Filter the dataset first or use K-Means.")
    estimator = KMeans(n_clusters=k, random_state=42, n_init=10) if method == "K-Means" else AgglomerativeClustering(n_clusters=k)
    labels = estimator.fit_predict(values)
    sample_size=min(3000,len(values))
    score=float(silhouette_score(values,labels,sample_size=sample_size,random_state=42)) if len(set(labels))>1 else float("nan")
    return {"labels": labels, "frame": frame.assign(cluster=labels), "profile": frame.assign(cluster=labels).groupby("cluster")[list(X.columns)].mean(), "silhouette": score,"silhouette_sample_size":sample_size}
