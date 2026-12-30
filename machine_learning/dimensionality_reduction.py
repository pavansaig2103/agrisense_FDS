"""Dimensionality reduction with validation."""
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import TSNE

def reduce(frame: pd.DataFrame, features: list[str], method: str = "PCA", labels: str | None = None) -> dict:
    X = frame[features].select_dtypes(include="number").replace([float("inf"),-float("inf")],float("nan"))
    if X.shape[1] < 2 or len(X) < 3: raise ValueError("At least three rows and two numeric features are required.")
    values = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(X))
    if method == "LDA":
        if not labels or labels not in frame: raise ValueError("Choose a categorical label column for LDA.")
        y=frame.loc[X.index,labels]
        keep=y.notna(); values=values[keep.to_numpy()]; y=y[keep]
        if y.nunique()<2 or len(y)<3: raise ValueError("LDA needs at least three records and two observed classes.")
        component_count=min(2,y.nunique()-1,values.shape[1])
        model=LinearDiscriminantAnalysis(n_components=component_count); coords=model.fit_transform(values,y)
        if coords.shape[1]==1: coords=__import__('numpy').column_stack([coords,__import__('numpy').zeros(len(coords))])
        variance=getattr(model,"explained_variance_ratio_",None); variance=variance.tolist() if variance is not None else None
        return {"coordinates":pd.DataFrame(coords,columns=["Component 1","Component 2"],index=y.index),"variance":variance,"labels":y}
    elif method == "PCA":
        model = PCA(n_components=2); coords = model.fit_transform(values); variance = model.explained_variance_ratio_.tolist()
    elif method == "SVD":
        model = TruncatedSVD(n_components=2, random_state=42); coords = model.fit_transform(values); variance = model.explained_variance_ratio_.tolist()
    else:
        if len(values) < 6: raise ValueError("t-SNE requires at least six observations here.")
        source_index=X.index
        if len(values)>5000:
            selection=__import__('numpy').random.default_rng(42).choice(len(values),size=5000,replace=False); values=values[selection]; source_index=X.index[selection]
        coords = TSNE(n_components=2, random_state=42, perplexity=min(30, max(2,(len(values)-1)//3))).fit_transform(values); variance = None
        X=X.loc[source_index]
    return {"coordinates": pd.DataFrame(coords, columns=["Component 1","Component 2"], index=X.index), "variance": variance,"sampled":len(X)<len(frame)}
