import time
import pandas as pd
from pyspark.sql import SparkSession,functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator
import tempfile

def run(n=1000000,seed=42):
    spark=SparkSession.builder.master('local[2]').appName('MediaPipeline').config('spark.sql.shuffle.partitions','8').getOrCreate()
    start=time.perf_counter()
    try:
        raw=spark.range(n).withColumn('platform',F.when(F.col('id')%2==0,'TV').otherwise('OTT')).withColumn('age',18+F.col('id')%60).withColumn('minutes',10+F.col('age')*2+F.rand(seed)*30)
        clean=raw.dropDuplicates(['id']).filter('minutes >= 0 AND age >= 18').cache()
        count=clean.count()
        clean.createOrReplaceTempView('media')
        summary=spark.sql('SELECT platform, COUNT(*) AS events, AVG(minutes) AS avg_minutes FROM media GROUP BY platform').toPandas()
        features=VectorAssembler(inputCols=['age'],outputCol='features').transform(clean)
        train=features.filter(F.pmod(F.xxhash64('id',F.lit(seed)),F.lit(10))<8).cache()
        test=features.filter(F.pmod(F.xxhash64('id',F.lit(seed)),F.lit(10))>=8).cache()
        train.count()
        test.count()
        model=LinearRegression(labelCol='minutes',fitIntercept=True,solver='normal').fit(train)
        evaluator=RegressionEvaluator(labelCol='minutes',metricName='rmse')
        rmse=evaluator.evaluate(model.transform(test))
        baseline=train.agg(F.avg('minutes')).first()[0]
        baseline_rmse=evaluator.evaluate(test.withColumn('prediction',F.lit(baseline)))
        with tempfile.TemporaryDirectory() as path:
            model.write().overwrite().save(path+'/model')
            clean.write.mode('overwrite').parquet(path+'/events')
        return {'records':count,'rejected':n-count,'rmse':rmse,'baseline_rmse':baseline_rmse,'seconds':time.perf_counter()-start},summary
    finally:
        spark.stop()
