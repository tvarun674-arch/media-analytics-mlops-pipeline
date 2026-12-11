import math
from model import run
from streamlit.testing.v1 import AppTest

def test_pipeline():
    metrics,table=run(n=10000)
    assert metrics["records"]==10000
    assert metrics["rejected"]==0
    assert math.isfinite(metrics["rmse"])
    assert 0<metrics["rmse"]<15
    assert set(table.platform)=={"TV","OTT"}
    assert table.events.sum()==10000

def test_dashboard():
    app=AppTest.from_file("app.py",default_timeout=180).run()
    assert not app.exception
    app.select_slider[0].set_value(1000)
    app.button[0].click().run()
    assert not app.exception
    assert len(app.metric)==4
    assert len(app.dataframe)==1
