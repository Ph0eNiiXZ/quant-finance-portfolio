"""Walk-forward models, refit every January on all earlier months with a 1-month purge gap
(training stops at November of the year before, as a safety margin around the test start). Test years 2012-2026."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)  # inputs and outputs live next to this script


import lightgbm as lgb
import pandas as pd
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
spark = (
    SparkSession.builder.master("local[4]")
    .config("spark.driver.memory", "10g")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")
FEATS = [
    "mom12_1",
    "mom6_1",
    "rev1",
    "ltrev",
    "vol63",
    "maxret",
    "log_mcap",
    "log_dvol",
    "ep",
    "bm",
    "sp",
    "fcfp",
    "gpa",
    "roa",
    "accruals",
    "lev",
    "rev_g",
    "asset_g",
    "ni_chg",
    "iss",
    "cash_a",
]
X = ["r_" + c for c in FEATS]
panel = spark.read.parquet(f"{D}/panel.parquet")
va = VectorAssembler(inputCols=X, outputCol="x")
data = va.transform(panel).select("ticker", "month", "y_rank", "fwd1", "x", *X).cache()
pdf = panel.select("ticker", "month", "y_rank", "fwd1", *X).toPandas()
pdf["month"] = pd.to_datetime(pdf["month"])
# classic composite: textbook signs, no fitting
SIGN = {
    "r_mom12_1": 1,
    "r_rev1": -1,
    "r_vol63": -1,
    "r_maxret": -1,
    "r_ep": 1,
    "r_bm": 1,
    "r_fcfp": 1,
    "r_gpa": 1,
    "r_roa": 1,
    "r_accruals": -1,
    "r_asset_g": -1,
    "r_iss": -1,
}
pdf["p_composite"] = sum(pdf[k] * s for k, s in SIGN.items()) / len(SIGN)
out = []
for Y in range(2012, 2027):
    tr_end = pd.Timestamp(f"{Y - 1}-11-30")  # Dec(Y-1) label = Jan(Y) return -> purged
    te = (pdf.month >= f"{Y}-01-01") & (pdf.month <= f"{Y}-12-31")
    if te.sum() == 0:
        break
    trp = pdf[(pdf.month <= tr_end) & pdf.y_rank.notna()]
    res = pdf.loc[te, ["ticker", "month", "fwd1", "y_rank", "p_composite"]].copy()
    # Spark MLlib models
    tr = data.filter((F.col("month") <= F.lit(tr_end.date())) & F.col("y_rank").isNotNull())
    ts = data.filter((F.col("month") >= F.lit(f"{Y}-01-01")) & (F.col("month") <= F.lit(f"{Y}-12-31")))
    for name, est in (
        ("p_ridge", LinearRegression(featuresCol="x", labelCol="y_rank", regParam=0.01, elasticNetParam=0.0)),
        (
            "p_sparkgbt",
            GBTRegressor(
                featuresCol="x", labelCol="y_rank", maxDepth=4, maxIter=40, stepSize=0.1, subsamplingRate=0.5, seed=7
            ),
        ),
    ):
        m = est.fit(tr)
        pr = (
            m.transform(ts)
            .select("ticker", F.col("month").cast("string").alias("m"), F.col("prediction").alias(name))
            .toPandas()
        )
        pr["month"] = pd.to_datetime(pr.pop("m"))
        res = res.merge(pr, on=["ticker", "month"], how="left")
    # LightGBM with early stopping on the last 24 training months (gap of 1 month before them)
    vcut = tr_end - pd.DateOffset(months=24)
    a = trp[trp.month <= vcut - pd.DateOffset(months=1)]
    v = trp[trp.month > vcut]
    mdl = lgb.LGBMRegressor(
        n_estimators=2000,
        learning_rate=0.02,
        num_leaves=31,
        min_child_samples=500,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_lambda=5,
        verbose=-1,
        random_state=7,
    )
    mdl.fit(a[X], a.y_rank, eval_set=[(v[X], v.y_rank)], callbacks=[lgb.early_stopping(100, verbose=False)])
    res["p_lgbm"] = mdl.predict(pdf.loc[te, X])
    out.append(res)
    print(Y, "train rows", len(trp), "test rows", te.sum(), "lgbm trees", mdl.best_iteration_, flush=True)
    if Y == 2026:
        imp = pd.Series(mdl.booster_.feature_importance("gain"), index=X).sort_values(ascending=False)
        imp.to_csv(f"{D}/lgbm_importance_2026.csv")
P = pd.concat(out)
P.to_parquet(f"{D}/predictions.parquet")
print("done", len(P))
spark.stop()
