import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.figure_factory as ff
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, roc_auc_score,
                             roc_curve)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

st.set_page_config(page_title="Heart Disease Cleveland | UAS Machine Learning", page_icon="❤️", layout="wide")

DATA_URL = "https://raw.githubusercontent.com/Ruohan-Yang/Heart-Disease-Data-Set/main/processed.cleveland.csv"
COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]

@st.cache_data
def load_default_data():
    data = pd.read_csv(DATA_URL)
    if "target" not in data.columns:
        data = pd.read_csv(DATA_URL, header=None, names=COLUMNS)
    return data

def normalize_data(raw):
    df = raw.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if len(df.columns) == 14 and "target" not in df.columns:
        df.columns = COLUMNS
    required = set(COLUMNS)
    if not required.issubset(set(df.columns)):
        raise ValueError("Kolom dataset tidak sesuai. Dataset harus memiliki 13 fitur dan 1 kolom target.")
    df = df[COLUMNS].replace("?", np.nan)
    for c in COLUMNS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["target"])
    # Nilai target asli UCI 0-4 diubah menjadi klasifikasi biner: 0 vs 1-4.
    df["target"] = (df["target"] > 0).astype(int)
    return df

st.title("❤️ Analisis dan Prediksi Penyakit Jantung")
st.markdown("**UAS Machine Learning | Heart Disease Dataset – Cleveland**  ")
st.caption("Disusun oleh Krisna Irawan Saputra | NIM 241011400791 | Regu Tulip")
st.info("Aplikasi pembelajaran Machine Learning. Hasil model bukan diagnosis medis dan tidak boleh digunakan sebagai pengganti pemeriksaan tenaga kesehatan.")

with st.sidebar:
    st.header("Pengaturan Analisis")
    uploaded = st.file_uploader("Unggah dataset CSV (opsional)", type=["csv"])
    model_name = st.selectbox("Pilih algoritma", ["Logistic Regression", "Random Forest", "Decision Tree", "K-Nearest Neighbors", "Support Vector Machine"])
    test_size = st.slider("Proporsi data testing", 0.15, 0.40, 0.20, 0.05)
    random_state = st.number_input("Random state", min_value=1, max_value=999, value=42)

try:
    raw = pd.read_csv(uploaded) if uploaded is not None else load_default_data()
    df = normalize_data(raw)
except Exception as e:
    st.error(f"Dataset gagal dibaca: {e}")
    st.markdown(f"Sumber dataset: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/45/heart+disease). Jika perlu, unduh file processed Cleveland lalu unggah CSV-nya melalui sidebar.")
    st.stop()

# Tabs
pages = st.tabs(["Ringkasan", "EDA", "Kualitas Data", "Pemodelan & Metrik", "Coba Prediksi"])

with pages[0]:
    st.subheader("Informasi Umum Dataset")
    a,b,c,d = st.columns(4)
    a.metric("Jumlah baris", f"{len(df):,}")
    b.metric("Jumlah kolom", len(df.columns))
    c.metric("Fitur", len(df.columns)-1)
    d.metric("Missing value", int(df.isna().sum().sum()))
    st.write("Dataset Cleveland berisi 13 fitur klinis dan satu target. Target asli bernilai 0–4; untuk klasifikasi biner, nilai 0 menjadi **Tidak ada penyakit**, sedangkan nilai 1–4 digabung menjadi **Ada penyakit**.")
    st.dataframe(df.head(10), use_container_width=True)
    st.download_button("Unduh data yang telah dibaca", df.to_csv(index=False).encode("utf-8"), "heart_disease_cleveland.csv", "text/csv")
    st.markdown("**Sumber:** UCI Machine Learning Repository – Heart Disease Dataset. [Buka sumber dataset](https://archive.ics.uci.edu/dataset/45/heart+disease).")

with pages[1]:
    st.subheader("Exploratory Data Analysis (EDA)")
    left,right = st.columns(2)
    with left:
        counts = df["target"].value_counts().reindex([0,1], fill_value=0).rename(index={0:"Tidak ada penyakit",1:"Ada penyakit"}).reset_index()
        counts.columns = ["Kelas", "Jumlah"]
        st.plotly_chart(px.bar(counts, x="Kelas", y="Jumlah", color="Kelas", title="Distribusi Target", text="Jumlah"), use_container_width=True)
    with right:
        st.plotly_chart(px.histogram(df, x="age", color="target", nbins=20, barmode="overlay", title="Distribusi Usia berdasarkan Target"), use_container_width=True)
    st.markdown("#### Statistik deskriptif")
    st.dataframe(df[NUMERIC].describe().T, use_container_width=True)
    st.markdown("#### Distribusi fitur numerik")
    feature = st.selectbox("Pilih fitur numerik", NUMERIC)
    st.plotly_chart(px.histogram(df, x=feature, color="target", marginal="box", title=f"Distribusi {feature}"), use_container_width=True)
    corr = df.corr(numeric_only=True)
    st.plotly_chart(px.imshow(corr, text_auto=".2f", aspect="auto", color_continuous_scale="RdBu_r", title="Correlation Matrix / Heatmap"), use_container_width=True)

with pages[2]:
    st.subheader("Analisis Kualitas Data")
    missing = df.isna().sum().rename("Jumlah Missing").to_frame()
    missing["Persentase"] = (missing["Jumlah Missing"] / len(df) * 100).round(2)
    st.markdown("#### Missing values")
    st.dataframe(missing, use_container_width=True)
    st.markdown("#### Data duplikat")
    st.metric("Jumlah baris duplikat", int(df.duplicated().sum()))
    st.markdown("#### Pemeriksaan outlier dengan IQR")
    out_rows=[]
    for col in NUMERIC:
        q1, q3 = df[col].quantile([.25,.75])
        iqr=q3-q1
        low, high=q1-1.5*iqr, q3+1.5*iqr
        out_rows.append({"Fitur":col,"Batas bawah":round(low,2),"Batas atas":round(high,2),"Jumlah outlier":int(((df[col]<low)|(df[col]>high)).sum())})
    st.dataframe(pd.DataFrame(out_rows), use_container_width=True)
    st.caption("Outlier tidak otomatis dihapus. Nilai ekstrem pada data klinis perlu ditinjau karena dapat memiliki arti medis.")

# Model training (shared by model metrics and prediction)
X = df.drop(columns="target")
y = df["target"]

with pages[3]:
    st.subheader("Pemodelan Klasifikasi dan Evaluasi Metrik")
    if y.nunique() < 2 or y.value_counts().min() < 2:
        st.error("Setiap kelas membutuhkan minimal dua data untuk train-test split stratified.")
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=int(random_state), stratify=y)
        numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
        categorical_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
        preprocess = ColumnTransformer([("num", numeric_pipe, NUMERIC), ("cat", categorical_pipe, CATEGORICAL)])
        models = {
            "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
            "Random Forest": RandomForestClassifier(n_estimators=300, random_state=int(random_state), class_weight="balanced"),
            "Decision Tree": DecisionTreeClassifier(random_state=int(random_state), class_weight="balanced"),
            "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
            "Support Vector Machine": SVC(probability=True, class_weight="balanced", random_state=int(random_state))
        }
        pipe = Pipeline([("preprocessing", preprocess), ("model", models[model_name])])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        prob = pipe.predict_proba(X_test)[:,1] if hasattr(pipe, "predict_proba") else None
        metrics = {"Accuracy":accuracy_score(y_test,pred),"Precision":precision_score(y_test,pred,zero_division=0),"Recall":recall_score(y_test,pred,zero_division=0),"F1-Score":f1_score(y_test,pred,zero_division=0)}
        if prob is not None:
            metrics["ROC-AUC"] = roc_auc_score(y_test,prob)
        cols=st.columns(len(metrics))
        for col,(name,val) in zip(cols,metrics.items()): col.metric(name,f"{val:.3f}")
        cm=confusion_matrix(y_test,pred,labels=[0,1])
        st.markdown("#### Confusion Matrix")
        st.plotly_chart(px.imshow(cm, text_auto=True, x=["Prediksi 0","Prediksi 1"], y=["Aktual 0","Aktual 1"], color_continuous_scale="Blues", title="Confusion Matrix"), use_container_width=True)
        st.markdown("#### Classification Report")
        report=classification_report(y_test,pred,target_names=["Tidak ada penyakit","Ada penyakit"],output_dict=True,zero_division=0)
        st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)
        if prob is not None:
            fpr,tpr,_=roc_curve(y_test,prob)
            st.plotly_chart(px.area(x=fpr,y=tpr,labels={"x":"False Positive Rate","y":"True Positive Rate"},title=f"ROC Curve (AUC = {metrics['ROC-AUC']:.3f})"), use_container_width=True)
        st.caption(f"Model: {model_name}. Pembagian data: {len(X_train)} data training dan {len(X_test)} data testing. Preprocessing dipasang dalam Pipeline agar imputasi, scaling, dan encoding dipelajari dari data training saja.")
        st.session_state["trained_pipeline"] = pipe
        st.session_state["model_name"] = model_name

with pages[4]:
    st.subheader("Simulasi Prediksi Data Pasien")
    st.warning("Simulasi akademik saja, bukan alat diagnosis atau rekomendasi pengobatan.")
    with st.form("prediction_form"):
        c1,c2,c3 = st.columns(3)
        age=c1.number_input("Usia (tahun)",18,100,54)
        sex=c2.selectbox("Jenis kelamin",[0,1],format_func=lambda x:"Perempuan (0)" if x==0 else "Laki-laki (1)")
        cp=c3.selectbox("Jenis nyeri dada (cp)",[1,2,3,4])
        trestbps=c1.number_input("Tekanan darah istirahat",80,250,130)
        chol=c2.number_input("Kolesterol serum",80,700,240)
        fbs=c3.selectbox("Gula darah puasa >120 mg/dl",[0,1])
        restecg=c1.selectbox("Hasil ECG istirahat",[0,1,2])
        thalach=c2.number_input("Denyut jantung maksimum",50,250,150)
        exang=c3.selectbox("Angina akibat olahraga",[0,1])
        oldpeak=c1.number_input("Oldpeak",0.0,10.0,1.0,0.1)
        slope=c2.selectbox("Slope",[1,2,3])
        ca=c3.selectbox("Jumlah pembuluh utama (ca)",[0,1,2,3])
        thal=c1.selectbox("Thal",[3,6,7])
        submitted=st.form_submit_button("Jalankan Prediksi")
    if submitted:
        input_df=pd.DataFrame([[age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal]],columns=COLUMNS[:-1])
        try:
            if "trained_pipeline" not in st.session_state or st.session_state.get("model_name") != model_name:
                st.info("Model sedang disiapkan menggunakan pengaturan saat ini. Buka tab Pemodelan & Metrik terlebih dahulu, lalu coba lagi.")
            else:
                result=int(st.session_state["trained_pipeline"].predict(input_df)[0])
                if result==1: st.error("Hasil model: kelas 1 — terindikasi pada kelas penyakit jantung dalam dataset.")
                else: st.success("Hasil model: kelas 0 — masuk kelas tanpa penyakit jantung dalam dataset.")
                st.caption("Interpretasi ini hanya keluaran model statistik pada dataset, bukan kesimpulan klinis untuk individu.")
        except Exception as e:
            st.error(f"Prediksi gagal: {e}")

st.divider()
st.caption("UAS Machine Learning • Heart Disease Cleveland • Krisna Irawan Saputra (241011400791)")
