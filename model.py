import time
import pandas as pd
from pyspark.sql import SparkSession,functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
import tempfile

def run(n=1000000,seed=42):
    spark=SparkSession.builder.master('local[2]').appName('MediaPipeline').getOrCreate()
    start=time.perf_counter()
    try:
        raw=spark.range(n).withColumn('platform',F.when(F.col('id')%2==0,'TV').otherwise('OTT')).withColumn('age',18+F.col('id')%60).withColumn('minutes',10+F.col('age')*2+F.rand(seed)*30)
        clean=raw.dropDuplicates(['id']).filter('minutes >= 0 AND age >= 18').cache()
        clean.createOrReplaceTempView('media')
        summary=spark.sql('SELECT platform, COUNT(*) AS events, AVG(minutes) AS avg_minutes FROM media GROUP BY platform').toPandas()
        features=VectorAssembler(inputCols=['age'],outputCol='features').transform(clean)
        train,test=features.randomSplit([.8,.2],seed)
        model=LinearRegression(labelCol='minutes').fit(train)
        rmse=RegressionEvaluator(labelCol='minutes',metricName='rmse').evaluate(model.transform(test))
        with tempfile.TemporaryDirectory() as path:
            model.write().overwrite().save(path+'/model')
            clean.write.mode('overwrite').parquet(path+'/events')
        count=clean.count()
        return {'records':count,'rejected':n-count,'rmse':rmse,'seconds':time.perf_counter()-start},summary
    finally:
        spark.stop()
