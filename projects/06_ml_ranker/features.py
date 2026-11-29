"""PySpark feature pipeline: monthly stock panel with point-in-time fundamentals (4-month filing lag),
price features, forward-return labels, and cross-sectional percentile ranks per month."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "common"), HERE]
os.chdir(HERE)  # inputs and outputs live next to this script


from pyspark.sql import SparkSession
from pyspark.sql import Window as W
from pyspark.sql import functions as F

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
spark = (
    SparkSession.builder.master("local[4]")
    .appName("stock-ranker")
    .config("spark.driver.memory", "10g")
    .config("spark.sql.shuffle.partitions", "16")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("ERROR")
px = spark.read.parquet(f"{D}/prices_monthly.parquet").withColumn("month", F.last_day(F.col("month")))
uni = spark.read.parquet(f"{D}/universe.parquet")
co = spark.read.parquet(f"{D}/sec_companies.parquet").select("cik", F.col("sic").cast("int").alias("sic"))
fr = spark.read.parquet(f"{D}/sec_frames.parquet")
# ---- fundamentals: one row per cik x fiscal year, available 120 days after the period end
fy = (
    fr.groupBy("cik", "year")
    .pivot(
        "item",
        ["rev", "gp", "ebit", "ni", "cfo", "capex", "assets", "eq", "ltd", "cash", "shares", "sh_common", "sh_diluted"],
    )
    .agg(F.first("val"))
    .withColumn("shares", F.coalesce("shares", "sh_common", "sh_diluted"))
    .join(
        fr.filter(F.col("item") == "rev").select("cik", "year", F.to_date("end").alias("end")), ["cik", "year"], "left"
    )
)
wy = W.partitionBy("cik").orderBy("year")
fy = (
    fy.withColumn(
        "avail", F.date_add(F.coalesce("end", F.to_date(F.concat(F.col("year").cast("string"), F.lit("-12-31")))), 120)
    )
    .withColumn("rev_prev", F.lag("rev").over(wy))
    .withColumn("assets_prev", F.lag("assets").over(wy))
    .withColumn("ni_prev", F.lag("ni").over(wy))
    .withColumn("shares_prev", F.lag("shares").over(wy))
)
# ---- price panel with ticker -> cik, price features by window over months
wt = W.partitionBy("ticker").orderBy("month")
p = (
    px.join(uni.select("ticker", "cik"), "ticker")
    .join(co, "cik", "left")
    .withColumn("a1", F.lag("adj", 1).over(wt))
    .withColumn("a6", F.lag("adj", 6).over(wt))
    .withColumn("a12", F.lag("adj", 12).over(wt))
    .withColumn("a36", F.lag("adj", 36).over(wt))
    .withColumn("f1", F.lead("adj", 1).over(wt))
    .withColumn("f3", F.lead("adj", 3).over(wt))
    .withColumn("mom12_1", F.col("a1") / F.col("a12") - 1)
    .withColumn("mom6_1", F.col("a1") / F.col("a6") - 1)
    .withColumn("rev1", F.col("adj") / F.col("a1") - 1)
    .withColumn("ltrev", F.col("a12") / F.col("a36") - 1)
    .withColumn("fwd1", F.col("f1") / F.col("adj") - 1)
    .withColumn("fwd3", F.col("f3") / F.col("adj") - 1)
)
# ---- latest fundamentals available at each month (as-of join via window)
j = (
    p.join(fy, (p.cik == fy.cik) & (fy.avail <= p.month) & (fy.avail > F.add_months(p.month, -24)), "left")
    .drop(fy.cik)
    .withColumn("rk", F.row_number().over(W.partitionBy("ticker", "month").orderBy(F.col("avail").desc_nulls_last())))
    .filter("rk=1")
    .drop("rk")
)
# Market cap. Yahoo's close is split-adjusted to today. The share count is from the fiscal-year filing,
# so price must be in that period's share units: close x (split factor at the period end).
# (Using the split factor of the current month was wrong whenever a split happened between the period
# end and the current month: about 2.5% of stock-months.)
sf = px.select("ticker", F.col("month").alias("sf_month"), F.col("split_f").alias("sf_end"))
sf_first = px.groupBy("ticker").agg(
    F.min_by("split_f", "month").alias("sf_first")
)  # if the period ends before the price history
j = (
    j.withColumn("sf_month", F.last_day(F.date_sub("avail", 120)))
    .join(sf, ["ticker", "sf_month"], "left")
    .join(sf_first, "ticker", "left")
    .withColumn("split_at_end", F.coalesce("sf_end", "sf_first"))
)
j = (
    j.withColumn("mcap", F.col("close") * F.col("split_at_end") * F.col("shares"))
    .withColumn("log_mcap", F.log("mcap"))
    .withColumn("log_dvol", F.log(F.col("dvol") + 1))
    .withColumn("ep", F.col("ni") / F.col("mcap"))
    .withColumn("bm", F.col("eq") / F.col("mcap"))
    .withColumn("sp", F.col("rev") / F.col("mcap"))
    .withColumn("fcfp", (F.col("cfo") - F.coalesce("capex", F.lit(0))) / F.col("mcap"))
    .withColumn("gpa", F.col("gp") / F.col("assets"))
    .withColumn("roa", F.col("ni") / F.col("assets"))
    .withColumn("accruals", (F.col("ni") - F.col("cfo")) / F.col("assets"))
    .withColumn("lev", F.col("ltd") / F.col("assets"))
    .withColumn("rev_g", F.col("rev") / F.col("rev_prev") - 1)
    .withColumn("asset_g", F.col("assets") / F.col("assets_prev") - 1)
    .withColumn("ni_chg", (F.col("ni") - F.col("ni_prev")) / F.col("assets"))
    .withColumn("iss", F.col("shares") / F.col("shares_prev") - 1)
    .withColumn("cash_a", F.col("cash") / F.col("assets"))
)
# ---- tradeable universe each month: non-financial, price >= 5, mcap >= 300M, $1M/day traded, full month of data
j = j.withColumn("price_q", F.col("close") * F.col("split_f"))
j = j.filter(
    (F.col("price_q") >= 5)
    & (F.abs("rev1") < 3)
    & (F.col("mom12_1") > -0.99)
    & (F.col("mcap") >= 3e8)
    & (F.col("dvol") >= 1e6)
    & (F.col("ndays") >= 15)
    & (F.col("mom12_1").isNotNull())
    & ~F.col("sic").between(6000, 6999)
    & (F.col("month") >= "2009-01-31")
)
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
wm = W.partitionBy("month")
for c in FEATS:  # percentile rank within the month; missing -> 0.5 (neutral)
    j = j.withColumn(
        "r_" + c,
        F.when(F.col(c).isNull() | F.isnan(c), F.lit(0.5)).otherwise(
            F.percent_rank().over(wm.orderBy(F.col(c).asc_nulls_first()))
        ),
    )
j = j.withColumn("fwd1", F.when(F.col("fwd1").isNotNull(), F.least(F.greatest("fwd1", F.lit(-0.95)), F.lit(3.0))))
j = j.withColumn(
    "y_rank", F.when(F.col("fwd1").isNotNull(), F.percent_rank().over(wm.orderBy(F.col("fwd1").asc_nulls_first())))
).withColumn("n_month", F.count("*").over(wm))
keep = (
    ["ticker", "cik", "month", "sic", "close", "mcap", "fwd1", "fwd3", "y_rank", "n_month"]
    + FEATS
    + ["r_" + c for c in FEATS]
)
j.select(*keep).repartition(1).write.mode("overwrite").parquet(f"{D}/panel.parquet")
s = spark.read.parquet(f"{D}/panel.parquet")
print(
    "panel rows",
    s.count(),
    "months",
    s.select("month").distinct().count(),
    "tickers",
    s.select("ticker").distinct().count(),
)
s.groupBy(F.year("month").alias("y")).agg(
    F.countDistinct("ticker").alias("stocks"), F.avg(F.col("ep").isNotNull().cast("int")).alias("has_fund")
).orderBy("y").show(30)
spark.stop()
