import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay,
)

st.set_page_config(page_title="Naive Bayes Classifier", layout="wide")
st.title("Aplikasi Klasifikasi Naive Bayes")

sumber = st.sidebar.radio("Sumber data", ["Upload CSV", "Dataset Iris"])

if sumber == "Upload CSV":
    file = st.sidebar.file_uploader("Upload file CSV", type="csv")
    if file is None:
        st.info("Upload file CSV pada sidebar untuk memulai.")
        st.stop()
    df = pd.read_csv(file)
else:
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df["target"] = iris.target_names[df["target"]]

st.subheader("Data")
st.dataframe(df.head(20))
st.caption(f"{df.shape[0]} baris, {df.shape[1]} kolom")

target = st.sidebar.selectbox("Kolom target", df.columns, index=len(df.columns) - 1)
kandidat = [c for c in df.columns if c != target]
fitur = st.sidebar.multiselect("Kolom fitur", kandidat, default=kandidat)
nama_model = st.sidebar.selectbox("Model", ["GaussianNB", "MultinomialNB", "BernoulliNB"])
test_size = st.sidebar.slider("Proporsi data uji", 0.1, 0.5, 0.2, 0.05)
seed = st.sidebar.number_input("Random state", value=42, step=1)

if not fitur:
    st.warning("Pilih minimal satu fitur.")
    st.stop()

if st.sidebar.button("Latih Model"):
    data = df[fitur + [target]].dropna(subset=[target])
    X = data[fitur]
    y = data[target].astype(str)

    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in fitur if c not in num]

    transformers = []
    if num:
        transformers.append(
            ("num", Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", MinMaxScaler()),
            ]), num)
        )
    if cat:
        transformers.append(
            ("cat", Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), cat)
        )

    pilihan = {
        "GaussianNB": GaussianNB(),
        "MultinomialNB": MultinomialNB(),
        "BernoulliNB": BernoulliNB(binarize=0.5),
    }

    pipe = Pipeline([
        ("pre", ColumnTransformer(transformers)),
        ("clf", pilihan[nama_model]),
    ])

    stratify = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=int(seed), stratify=stratify
    )

    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)

    st.session_state["hasil"] = {
        "pipe": pipe,
        "X_train": X_train,
        "y_test": y_test,
        "pred": pred,
        "labels": list(pipe.classes_),
        "num": num,
        "cat": cat,
        "metrik": {
            "Akurasi": accuracy_score(y_test, pred),
            "Presisi": precision_score(y_test, pred, average="weighted", zero_division=0),
            "Recall": recall_score(y_test, pred, average="weighted", zero_division=0),
            "F1-score": f1_score(y_test, pred, average="weighted", zero_division=0),
        },
        "laporan": pd.DataFrame(
            classification_report(y_test, pred, output_dict=True, zero_division=0)
        ).T,
    }

if "hasil" in st.session_state:
    h = st.session_state["hasil"]

    st.subheader("Evaluasi Model")
    kolom = st.columns(4)
    for k, (nama, nilai) in zip(kolom, h["metrik"].items()):
        k.metric(nama, f"{nilai:.4f}")

    kiri, kanan = st.columns(2)
    with kiri:
        st.markdown("**Confusion Matrix**")
        fig, ax = plt.subplots()
        ConfusionMatrixDisplay.from_predictions(
            h["y_test"], h["pred"], labels=h["labels"], ax=ax, cmap="Blues"
        )
        st.pyplot(fig)
    with kanan:
        st.markdown("**Classification Report**")
        st.dataframe(h["laporan"].round(4))

    st.subheader("Prediksi Data Baru")
    with st.form("form_prediksi"):
        input_data = {}
        cols = st.columns(3)
        for i, c in enumerate(h["num"]):
            input_data[c] = cols[i % 3].number_input(
                c, value=float(h["X_train"][c].median())
            )
        for i, c in enumerate(h["cat"]):
            opsi = h["X_train"][c].dropna().unique().tolist()
            input_data[c] = cols[(len(h["num"]) + i) % 3].selectbox(c, opsi)
        kirim = st.form_submit_button("Prediksi")

    if kirim:
        baru = pd.DataFrame([input_data])[h["num"] + h["cat"]]
        hasil = h["pipe"].predict(baru)[0]
        proba = pd.DataFrame(
            h["pipe"].predict_proba(baru), columns=h["labels"], index=["Probabilitas"]
        )
        st.success(f"Hasil prediksi: {hasil}")
        st.dataframe(proba.round(4))
else:
    st.info("Atur parameter pada sidebar, lalu klik Latih Model.")
