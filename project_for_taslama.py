import os
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

st.set_page_config(
    page_title="SMS Spam AI",
    page_icon="🛡️",
    layout="centered"
)

if "last_text" not in st.session_state:
    st.session_state.last_text = ""
if "last_pred" not in st.session_state:
    st.session_state.last_pred = ""
if "spam_prob" not in st.session_state:
    st.session_state.spam_prob = 0.0
if "feedback_given" not in st.session_state:
    st.session_state.feedback_given = False
if "show_correction" not in st.session_state:
    st.session_state.show_correction = False

st.title("🛡️ Akylly SMS Spam Analiz Ulgamy")
st.write(
    "Bu programma maşyn öwrenişi (TF-IDF + Naive Bayes), risk şkalasyny we "
    "active learning ulgamyny öz içine alýan ulgamdyr."
)


@st.cache_resource
def load_data_and_train():
    df = pd.read_csv("tk_sms_spam_dataset.csv", encoding="utf-8-sig")

    feedback_file = "user_feedback.csv"
    if os.path.exists(feedback_file):
        df_feedback = pd.read_csv(feedback_file, encoding="utf-8-sig")
        if not df_feedback.empty:
            df = pd.concat([df, df_feedback], ignore_index=True)

    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(str).str.strip()
    df = df[df["label"].isin(["spam", "ham"])]

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("clf", MultinomialNB())
    ])
    model.fit(df["text"], df["label"])
    return model, df


try:
    model, main_df = load_data_and_train()
except FileNotFoundError:
    st.error("❌ 'tk_sms_spam_dataset.csv' faýly tapylmady! Ilki şol faýly ýerleşdiriň.")
    st.stop()


tab1, tab2 = st.tabs([
    "🔍 Birleýin barlag",
    "📂 Toparlaýyn barlag"
])


with tab1:
    st.subheader("SMS habary we risk derejesini barlamak")
    user_input = st.text_area(
        "SMS tekstini şu ýere ýazyň:",
        placeholder="Mysal üçin: Gutlaýarys, siz uly baýrak utduňyz...",
        key="main_input_box"
    )

    if st.button("Spam we Risk barlagy", type="primary"):
        if user_input.strip() == "":
            st.warning("Haýyş edýäris, ilki tekst giriziň.")
        else:
            proba = model.predict_proba([user_input])[0]
            classes = list(model.classes_)

            if "spam" in classes:
                spam_index = classes.index("spam")
                s_prob = proba[spam_index] * 100
            else:
                s_prob = 0.0

            prediction = "spam" if s_prob >= 50 else "ham"

            st.session_state.last_text = user_input
            st.session_state.last_pred = prediction
            st.session_state.spam_prob = s_prob
            st.session_state.feedback_given = False
            st.session_state.show_correction = False

    if st.session_state.last_text != "":
        st.divider()
        st.subheader("📊 Barlag netijesi")
        st.write(f"**Barlanan tekst:** `{st.session_state.last_text}`")

        risk_val = st.session_state.spam_prob
        st.write(f"**Spam ähtimallygy (Risk derejesi):** `{risk_val:.1f}%`")

        progress_val = int(min(max(risk_val, 0), 100))
        st.progress(progress_val)

        if risk_val > 70:
            st.error("🚨 **Howply Spam!** Bu habar uly ähtimallyk bilen galplyk ýa-da spam.")
        elif 30 <= risk_val <= 70:
            st.warning("⚠️ **Şübheli habar.** Seresap boluň, salgylara basmazdan ozal barlaň.")
        else:
            st.success("✅ **Arassa habar (Ham).** Hiç hili howp ýok.")

        if not st.session_state.feedback_given:
            st.write("### 🧠 Model bu netijede hakykytadanam dogrymy?")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("👍 Hawa, dogry"):
                    st.session_state.feedback_given = True
                    st.success("Minnetdar!")
                    st.rerun()
            with col2:
                if st.button("👎 Ýok, ýalňyş"):
                    st.session_state.show_correction = True

        if st.session_state.show_correction and not st.session_state.feedback_given:
            st.warning("Dogry görnüşini saýlaň:")
            correct_label = st.radio("Dogry wariant:", options=["spam", "ham"], key="correction_radio")
            if st.button("💾 Ýatda sakla we modeli täzele"):
                feedback_file = "user_feedback.csv"
                new_row = pd.DataFrame({"text": [st.session_state.last_text], "label": [correct_label]})
                if os.path.exists(feedback_file):
                    new_row.to_csv(feedback_file, mode='a', header=False, index=False, encoding="utf-8-sig")
                else:
                    new_row.to_csv(feedback_file, index=False, encoding="utf-8-sig")
                st.cache_resource.clear()
                st.success("🎉 Model täzeden türgenleşdirildi!")
                st.rerun()

with tab2:
    st.subheader("Toparlaýyn CSV barlagy")
    uploaded_file = st.file_uploader("CSV faýly saýlaň:", type=["csv"], key="batch_upload")

    if uploaded_file is not None:
        test_df = pd.read_csv(uploaded_file, encoding="utf-8-sig")
        if "text" in test_df.columns:
            test_df["text"] = test_df["text"].fillna("")
            probs = model.predict_proba(test_df["text"])
            spam_index = list(model.classes_).index("spam")
            spam_probs = [p[spam_index] * 100 for p in probs]

            test_df["spam_risk_%"] = [round(p, 1) for p in spam_probs]
            test_df["predicted_label"] = ["spam" if p >= 50 else "ham" for p in spam_probs]

            st.success("Faýl üstünlikli barlandy!")
            st.dataframe(test_df.head(10))

            csv_result = test_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="📥 Netijeleri ýükläp al",
                data=csv_result,
                file_name="spam_check_results.csv",
                mime="text/csv"
            )
        else:
            st.error("❌ Ýüklenen faýlda 'text' sütüni tapylmady!")

st.sidebar.header("ℹ️ Programma barada")
st.sidebar.info(
    "Bu programma **Active Learning** ulgamyny we "
    "**TF-IDF + Naive Bayes** algoritmini ulanýar."
)

feedback_file = "user_feedback.csv"
saved_count = 0
if os.path.exists(feedback_file):
    df_fb = pd.read_csv(feedback_file, encoding="utf-8-sig")
    saved_count = len(df_fb)

st.sidebar.metric(label="Ýatda saklanan düzetmeler", value=saved_count)
st.sidebar.write("### Tehnologiýalar:")
st.sidebar.code("Python\nStreamlit\nScikit-learn\nPandas")
