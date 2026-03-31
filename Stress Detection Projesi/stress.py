import streamlit as st
import joblib
import os

st.set_page_config(page_title="Stress Classifier", layout="centered")

st.title("Verilen Cümlenin Stress içerip içermediğini Tahmin Eden Model 😟")

# Model dosya yolunuzu kontrol edin; repo köküne koyun
MODEL_PATH = "clf_stress.pkl"   # eğer pipeline kaydettiyseniz

# ÖNCE pipeline varsa onu yüklemeye çalış
model = None
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    st.sidebar.success("Pipeline modeli yüklendi: " + MODEL_PATH)
else:
    # pipeline yoksa ayrı nesnelerle yükle
    if os.path.exists(CV_PATH) and os.path.exists(CLF_PATH):
        cv = joblib.load(CV_PATH)
        clf = joblib.load(CLF_PATH)
        st.sidebar.success("cv ve clf yüklendi.")
    else:
        st.error("Model dosyası bulunamadı. model_pipeline.joblib veya (cv.joblib ve clf_stress.joblib) ekleyin.")
        st.stop()

# Kullanıcıdan metin al
user_text = st.text_area("Tahmin için bir cümle girin:", height=150)

if st.button("Tahmin Et"):
    if not user_text or user_text.strip() == "":
        st.warning("Lütfen bir metin girin.")
    else:
        # Eğer pipeline yüklüyse doğrudan kullan
        try:
            if model is not None:
                pred = model.predict([user_text])
                # Eğer predict_proba varsa olasılık da göster
                proba = None
                if hasattr(model, "predict_proba"):
                    proba = model.predict_proba([user_text])[0]
            else:
                # ayrı cv ve clf
                X_user = cv.transform([user_text])
                pred = clf.predict(X_user)
                proba = None
                if hasattr(clf, "predict_proba"):
                    proba = clf.predict_proba(X_user)[0]

            st.write("Tahmin:", pred[0])
            if proba is not None:
                # sınıf isimlerini almak için
                classes = model.classes_ if model is not None else clf.classes_
                # yazdır
                probs = {str(classes[i]): float(proba[i]) for i in range(len(classes))}
                st.write("Olasılıklar:", probs)
        except Exception as e:
            st.error(f"Tahmin çalıştırılırken hata oluştu: {e}")