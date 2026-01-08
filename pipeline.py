from pyspark.sql import SparkSession
from pyspark.sql.functions import *
import os
import sys
import pandas as pd

# 1. Setup Spark (Minimal Config)
print(">>> Initializing Spark...")
builder = SparkSession.builder.appName("Lemici_ETL")\
    .config("spark.driver.memory", "4g") \
    .master("local[*]")

spark = builder.getOrCreate()

# 2. Extract
current_dir = os.path.dirname(os.path.abspath(__file__))
input_path = os.path.join(current_dir, "data", "raw", "yellow_tripdata_2015-01.csv")

print(f">>> Reading data from {input_path}...")
df_raw = spark.read.format("csv").option("header", True).option("inferSchema", True).load(input_path)

# 3. Transform
print(">>> Transforming Data...")
df_cleaned = df_raw\
    .filter(col("passenger_count") > 0)\
    .filter(col("trip_distance") > 0)\
    .filter(col("total_amount") > 0)\
    .withColumn("ingestion_time", current_timestamp())

# 4. Create Summary for Chatbot
print(">>> Aggregating Data for Chatbot (Day 2)...")
df_summary = df_cleaned.groupBy(to_date(col("tpep_pickup_datetime")).alias("trip_date")).agg(
    round(avg("total_amount"), 2).alias("avg_fare"),
    count("*").alias("total_trips")
).withColumn("text_summary", 
    concat_ws(" ", 
            lit("On"), col("trip_date"), 
            lit("the average fare was"), col("avg_fare"), 
            lit("dollars with"), col("total_trips"), lit("trips."))
)

# 5. SAVE USING PANDAS (Bypassing Hadoop/Windows Errors)
print(">>> Saving files using Pandas...")

# Define output paths
output_dir_gold = os.path.join(current_dir, "data", "gold")
summary_file = os.path.join(output_dir_gold, "taxi_summary.parquet")

# Ensure folder exists
if not os.path.exists(output_dir_gold):
    os.makedirs(output_dir_gold)

try:
    # Convert Spark DataFrame to Pandas (This moves data from Spark Engine to Python)
    # Note: We only save the summary because it's small and crucial for Day 2.
    # Saving the detailed table might crash your RAM if it's too big, 
    # but the summary is small (31 rows for 31 days).
    pandas_df = df_summary.toPandas()
    
    # Save as standard Parquet
    pandas_df.to_parquet(summary_file, engine='pyarrow')
    
    print(f"SUCCESS: Summary table saved to: {summary_file}")
    print("You are now ready for Day 2.")

except Exception as e:
    print(f"CRITICAL ERROR: {e}")

spark.stop()