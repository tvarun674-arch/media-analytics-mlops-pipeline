import streamlit as st
from model import run
st.set_page_config(page_title="Media Analytics Pipeline",layout="wide")
st.title("Media Data Engineering and MLOps")
st.caption("Local Spark pipeline on synthetic TV and OTT records")
n=st.select_slider("Number of records",options=[1000,10000,100000,1000000],value=10000)
if st.button("Run pipeline"):
    with st.spinner("Processing records with Spark..."):
        st.session_state.results=run(n=n)
if "results" in st.session_state:
    metrics,table=st.session_state.results
    cols=st.columns(4)
    for col,key in zip(cols,["records","rejected","rmse","seconds"]):
        col.metric(key.title(),f"{metrics[key]:,.2f}" if isinstance(metrics[key],float) else f"{metrics[key]:,}")
    st.bar_chart(table.set_index("platform")["events"])
    st.bar_chart(table.set_index("platform")["avg_minutes"])
    st.dataframe(table)
    st.download_button("Download CSV",table.to_csv(index=False),"media_summary.csv","text/csv")
