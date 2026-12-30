"""Agricultural feature derivation."""
import pandas as pd

def add_yield(frame: pd.DataFrame, production: str, area: str, output: str = "yield_per_area") -> pd.DataFrame:
    result = frame.copy()
    denominator = pd.to_numeric(result[area], errors="coerce").replace(0, float("nan"))
    result[output] = pd.to_numeric(result[production], errors="coerce") / denominator
    return result
