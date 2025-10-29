import os
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StringIndexer, OneHotEncoder
from pyspark.ml import Pipeline
from pyspark.sql.functions import when, col, lit, udf
from pyspark.sql.types import DoubleType
from xgboost.spark import SparkXGBClassifier

os.environ['PYSPARK_PYTHON'] = "C:\\Users\\Dell\\AppData\\Local\\Programs\\Python\\Python311\\python.exe"

BASE_DIR = os.path.join("C:", os.sep, "Users", "Dell", "OneDrive", "Documents", "Readmission_risk_prediction")
DATA_FILE_PATH = os.path.join(BASE_DIR, "data", "diabetic_data.csv")
MODEL_SAVE_DIR = os.path.join(BASE_DIR, "SavedPipelineModel") 
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)


def run_prediction_demo(model, spark_session):
    """
    Prompts the user for custom patient data, creates a Spark DataFrame,
    runs the in-memory prediction using the trained model, and displays the result.
    The model is now trained on the FULL set of features.
    """
    print("\n" + "="*80)
    print(" 🚀 MODEL TRAINING COMPLETE. STARTING INTERACTIVE PREDICTION PORTAL...")
    print("="*80)

    patient_identifier = input("Enter Patient Number/ID: ")
    
    try:
        age_group = input("Enter Age Group (e.g., [40-50), [80-90)): ")
        race = input("Enter Race (e.g., Caucasian, AfricanAmerican): ")
        gender = input("Enter Gender (e.g., Male, Female): ")
        time_in_hospital = int(input("Enter Days in Hospital (e.g., 2 to 14): "))
        num_medications = int(input("Enter Number of Medications (e.g., 5 to 50): "))
    except ValueError:
        print("\nInvalid number input. Using default demonstration values for continuity.")
        age_group, time_in_hospital, num_medications, race, gender = "[70-80)", 6, 15, "Caucasian", "Female"
    
    print("\nPreparing data for prediction using FULL feature set...")

    new_patient_data = {
        'encounter_id': 0, 'patient_nbr': 999999999,
        'race': race,
        'gender': gender,
        'age': age_group,
        'weight': '?', 
        'admission_type_id': 1, 'discharge_disposition_id': 1, 'admission_source_id': 7,
        'time_in_hospital': time_in_hospital,  
        'payer_code': '?', 'medical_specialty': '?',
        'num_lab_procedures': 40, 'num_procedures': 1,
        'num_medications': num_medications,  
        'number_outpatient': 0, 'number_emergency': 0, 'number_inpatient': 0,
        'diag_1': '414', 'diag_2': '401', 'diag_3': '250', 
        'number_diagnoses': 9, 'max_glu_serum': 'None', 'A1Cresult': 'None',
        'metformin': 'No', 'repaglinide': 'No', 'nateglinide': 'No',
        'chlorpropamide': 'No', 'glipizide': 'No', 'glyburide': 'No',
        'pioglitazone': 'No', 'rosiglitazone': 'No', 'acarbose': 'No',
        'miglitol': 'No', 'troglitazone': 'No', 'tolazamide': 'No',
        'insulin': 'No', 'glyburide-metformin': 'No', 'glipizide-metformin': 'No',
        'glimepiride': 'No', 'acetohexamide': 'No', 'tolbutamide': 'No',
        'citoglipton': 'No', 'examide': 'No', 'change': 'No',
        'diabetesMed': 'Yes',
        'glimepiride-pioglitazone': 'No', 
        'metformin-rosiglitazone': 'No', 
        'metformin-pioglitazone': 'No', 
        'readmitted': 'NO', 
    }
    
    pdf = pd.DataFrame([new_patient_data])
    patient_df_with_name = spark_session.createDataFrame(pdf)
    
    patient_df = patient_df_with_name.drop('readmitted')
    
    print("4. Running prediction on comprehensive in-memory model...")
    
    prediction_result = model.transform(patient_df)
    
    extract_prob = udf(lambda v: float(v[1]), DoubleType())
    
    final_prediction = prediction_result.withColumn(
        "risk_probability", extract_prob(col("probability"))
    ).select(lit(patient_identifier).alias("patient_name"), "risk_probability").collect()[0]
    
    name = final_prediction["patient_name"]
    risk_score = final_prediction["risk_probability"] * 100
    
    print("\n" + "="*80)
    print("  ✅ FINAL PREDICTED READMISSION RISK SCORE")
    print("-" * 80)
    print(f"  Patient Number/ID: {name}")
    print(f"  Predicted Readmission Risk Score: {risk_score:.2f}%")
    print(f"  NOTE: This prediction is based on the full clinical and demographic feature set.")
    print("="*80)

TMP_SPARK_DIR = "C:\\tmp\\spark-temp"
os.makedirs(TMP_SPARK_DIR, exist_ok=True)


print("0. Initializing Spark Session with File System Compatibility Fix...")
print(f"   Note: Setting Spark temporary directory to: {TMP_SPARK_DIR} to avoid file lock errors.")


JAVA_COMPATIBILITY_FIX = "--add-opens=java.base/java.lang=ALL-UNNAMED"

spark = SparkSession.builder \
    .appName("DiabeticReadmissionSparkProject") \
    .config("spark.driver.memory", "4g") \
    .config("spark.driver.extraJavaOptions", JAVA_COMPATIBILITY_FIX) \
    .config("spark.hadoop.fs.file.impl", "org.apache.hadoop.fs.LocalFileSystem") \
    .config("spark.local.dir", TMP_SPARK_DIR) \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

print("Spark Session successfully initialized.")

print("\n1. Loading and cleaning data with PySpark...")

try:
    spark_df = spark.read.csv(
        f"file:///{DATA_FILE_PATH.replace(os.sep, '/')}", 
        header=True, 
        inferSchema=True, 
        nullValue='?' 
    )
except Exception as e:
    print(f"Error loading Spark DataFrame. Check file path: {DATA_FILE_PATH}. Details: {e}")
    spark.stop()
    exit()

spark_df = spark_df.dropna()

TARGET_COLUMN = 'readmitted'
FEATURE_COLUMNS = spark_df.columns

FEATURES_TO_EXCLUDE = [TARGET_COLUMN, 'encounter_id', 'patient_nbr']
feature_cols = [c for c in FEATURE_COLUMNS if c not in FEATURES_TO_EXCLUDE]

spark_df = spark_df.withColumn(
    'label', 
    when(col(TARGET_COLUMN) == 'NO', 0.0).otherwise(1.0)
)

categorical_cols = [c for c in feature_cols if spark_df.schema[c].dataType.simpleString() == 'string']
numeric_cols = [c for c in feature_cols if spark_df.schema[c].dataType.simpleString() != 'string' and c not in ['label']]

indexers = [
    StringIndexer(inputCol=c, outputCol=c + "_indexed", handleInvalid="keep")
    for c in categorical_cols
]
encoders = [
    OneHotEncoder(inputCol=c + "_indexed", outputCol=c + "_encoded")
    for c in categorical_cols
]

assembler_inputs = numeric_cols + [c + "_encoded" for c in categorical_cols]
assembler = VectorAssembler(inputCols=assembler_inputs, outputCol="features")

print("4. Splitting data...")
train_df, test_df = spark_df.randomSplit([0.8, 0.2], seed=42)

print("5. Training SparkXGBClassifier on the FULL feature set...")

xgb_model = SparkXGBClassifier(
    seed=42,
    num_workers=4
)

pipeline = Pipeline(stages=indexers + encoders + [assembler, xgb_model])

spark_model = pipeline.fit(train_df)

print("SparkXGBClassifier training complete.")

run_prediction_demo(spark_model, spark)

spark.stop()
print("\nSpark Session stopped. Big Data project run complete.")







