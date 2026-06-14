
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")

st.markdown("""
<style>
.main-header{background:linear-gradient(135deg,#667eea,#764ba2);padding:2rem;border-radius:12px;
  color:white;text-align:center;margin-bottom:1.5rem;}
.metric-card{background:white;border-radius:10px;padding:1.2rem;box-shadow:0 2px 12px rgba(0,0,0,.08);
  text-align:center;border-left:5px solid #667eea;}
.pass-card{background:linear-gradient(135deg,#d4edda,#c3e6cb);border:2px solid #28a745;
  border-radius:12px;padding:1.5rem;text-align:center;}
.fail-card{background:linear-gradient(135deg,#f8d7da,#f5c6cb);border:2px solid #dc3545;
  border-radius:12px;padding:1.5rem;text-align:center;}
.tip{background:#f8f9fa;border-radius:8px;padding:.8rem;margin:.4rem 0;border-left:4px solid #667eea;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def build_model():
    data = {
        "Attendance":     [95,90,85,80,88,92,78,70,65,60,55,50,72,68,83,91,76,58,87,94,62,48,89,74,66,93,81,57,84,71],
        "Study_Hours":    [4, 3, 2, 3, 4, 5, 2, 1, 1, 1, 2, 1, 2, 1, 3, 4, 2, 1, 3, 5, 1, 1, 4, 2, 1, 5, 3, 1, 3, 2],
        "Previous_Marks": [88,75,70,72,85,90,65,45,40,35,40,30,55,42,68,82,60,38,78,91,36,28,86,58,44,93,69,33,74,52],
        "Result": ["Pass","Pass","Pass","Pass","Pass","Pass","Pass","Fail","Fail","Fail",
                   "Fail","Fail","Fail","Fail","Pass","Pass","Pass","Fail","Pass","Pass",
                   "Fail","Fail","Pass","Pass","Fail","Pass","Pass","Fail","Pass","Fail"]
    }
    df  = pd.DataFrame(data)
    le  = LabelEncoder()
    y   = le.fit_transform(df["Result"])
    X   = df[["Attendance","Study_Hours","Previous_Marks"]]
    Xtr,Xte,ytr,yte = train_test_split(X, y, test_size=.25, random_state=42, stratify=y)
    m   = GaussianNB(); m.fit(Xtr, ytr)
    acc = accuracy_score(yte, m.predict(Xte))
    cv  = cross_val_score(m, X, y, cv=5)
    cm  = confusion_matrix(yte, m.predict(Xte))
    return m, le, df, acc, cv, cm, X, y

model, le, df, accuracy, cv_scores, conf_matrix, X_all, y_all = build_model()

def predict(att, hrs, marks):
    arr  = np.array([[att, hrs, marks]])
    enc  = model.predict(arr)[0]
    lbl  = le.inverse_transform([enc])[0]
    prob = model.predict_proba(arr)[0]
    return lbl, prob[enc]*100, prob

# Sidebar
with st.sidebar:
    st.markdown("## 🎓 Student Input")
    att   = st.slider("📅 Attendance (%)",  0, 100, 75)
    hrs   = st.slider("📚 Study Hours/Day", 0,  10,  3)
    marks = st.slider("📝 Previous Marks",  0, 100, 65)
    st.markdown("---")
    st.info("Uses **Gaussian Naive Bayes** to predict Pass/Fail.")

# Header
st.markdown("<div class='main-header'><h1>🎓 Student Performance Prediction</h1><p>Gaussian Naive Bayes · Academic Analytics</p></div>", unsafe_allow_html=True)

# Metrics row
for col, lbl, val in zip(st.columns(4),
    ["🎯 Test Accuracy","📊 CV Accuracy","📚 Dataset","🏷️ Classes"],
    [f"{accuracy*100:.1f}%", f"{cv_scores.mean()*100:.1f}%", "30 samples", "Pass/Fail"]):
    with col:
        st.markdown(f"<div class='metric-card'><div style='font-size:1.4rem;font-weight:700;color:#667eea'>{val}</div><div style='font-size:.85rem;color:#555'>{lbl}</div></div>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["🔮 Predict","📊 Data","📈 Model","📐 Theory"])

# ── TAB 1: PREDICT ──
with tab1:
    lbl, conf, proba = predict(att, hrs, marks)

    c1, c2 = st.columns(2, gap="large")

    with c1:
        st.markdown("#### 📋 Input Summary")

        for feat, val, thr, unit in [
            ("Attendance", att, 75, "%"),
            ("Study Hours", hrs, 2, " hr"),
            ("Previous Marks", marks, 60, "")
        ]:
            ok = val >= thr

            st.markdown(
                f"<div class='tip'>{'✅' if ok else '⚠️'} "
                f"<b>{feat}:</b> {val}{unit} — "
                f"{'Good' if ok else 'Needs improvement'}</div>",
                unsafe_allow_html=True
            )

            st.progress(val / (100 if unit in ["%", ""] else 10))

    with c2:
        card = "pass-card" if lbl == "Pass" else "fail-card"
        icon = "✅" if lbl == "Pass" else "❌"
        color = "#28a745" if lbl == "Pass" else "#dc3545"

        st.markdown(
            f"""
            <div class='{card}'>
                <div style='font-size:3rem'>{icon}</div>
                <div style='font-size:2rem;font-weight:800;color:{color}'>
                    {lbl.upper()}
                </div>
                <div style='font-size:1.1rem;color:#555'>
                    Confidence: <b>{conf:.1f}%</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown("<br>", unsafe_allow_html=True)

        fig, ax = plt.subplots(figsize=(5, 2))

        ax.barh(
            ["Fail", "Pass"],
            [proba[0] * 100, proba[1] * 100],
            color=["#dc3545", "#28a745"],
            edgecolor="white",
            height=0.5
        )

        for i, v in enumerate([proba[0] * 100, proba[1] * 100]):
            ax.text(v + 1, i, f"{v:.1f}%", va="center", fontweight="bold")

        ax.set_xlim(0, 115)
        ax.set_xlabel("Probability (%)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        fig.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("---")

    t1, t2, t3 = st.columns(3)

    for col, feat, val, thr in zip(
        [t1, t2, t3],
        ["Attendance", "Study Hours", "Prev. Marks"],
        [att, hrs, marks],
        [75, 2, 60]
    ):
        with col:
            status = "✅" if val >= thr else "⚠️"

            st.info(
                f"""
{status} **{feat}**
Value: {val}
"""
            )


# ── TAB 2: DATA ──
with tab2:
    c1,c2 = st.columns(2)
    with c1:
        st.markdown("#### Dataset")
        st.dataframe(df, use_container_width=True, height=320)
    with c2:
        st.markdown("#### Class Distribution")
        fig,ax=plt.subplots(figsize=(4,4))
        counts=df["Result"].value_counts()
        ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%", colors=["#28a745","#dc3545"], wedgeprops=dict(width=.5), startangle=90)
        st.pyplot(fig); plt.close()
    st.markdown("#### Feature Distributions")
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    clrs={"Pass":"#2ecc71","Fail":"#e74c3c"}
    for ax,feat in zip(axes,["Attendance","Study_Hours","Previous_Marks"]):
        for r,grp in df.groupby("Result"): ax.hist(grp[feat],label=r,alpha=.7,color=clrs[r],bins=8,edgecolor="white")
        ax.set_title(feat.replace("_"," "),fontweight="bold"); ax.legend()
    plt.tight_layout(); st.pyplot(fig); plt.close()
    st.markdown("#### Correlation Heatmap")
    d2=df.copy(); d2["Result_Enc"]=(df["Result"]=="Pass").astype(int)
    fig,ax=plt.subplots(figsize=(6,4))
    sns.heatmap(d2[["Attendance","Study_Hours","Previous_Marks","Result_Enc"]].corr(), annot=True, cmap="RdYlGn", fmt=".2f", ax=ax, vmin=-1, vmax=1)
    plt.tight_layout(); st.pyplot(fig); plt.close()

# ── TAB 3: MODEL ──
with tab3:
    c1,c2 = st.columns(2)
    with c1:
        st.markdown("#### Confusion Matrix")
        fig,ax=plt.subplots(figsize=(5,4))
        sns.heatmap(conf_matrix, annot=True, fmt="d", cmap="Blues", ax=ax, xticklabels=le.classes_, yticklabels=le.classes_, linewidths=2, linecolor="white", annot_kws={"size":16,"weight":"bold"})
        ax.set_xlabel("Predicted",fontweight="bold"); ax.set_ylabel("Actual",fontweight="bold")
        st.pyplot(fig); plt.close()
    with c2:
        st.markdown("#### Cross-Validation Scores")
        fig,ax=plt.subplots(figsize=(5,4))
        bar_c=["#28a745" if s>=.7 else "#dc3545" for s in cv_scores]
        ax.bar([f"Fold {i+1}" for i in range(5)], cv_scores*100, color=bar_c, edgecolor="white")
        ax.axhline(cv_scores.mean()*100, color="navy", linestyle="--", linewidth=2, label=f"Mean {cv_scores.mean()*100:.1f}%")
        for i,v in enumerate(cv_scores*100): ax.text(i,v+1.5,f"{v:.1f}%",ha="center",fontweight="bold")
        ax.set_ylim(0,120); ax.legend()
        st.pyplot(fig); plt.close()
    st.markdown("#### Classification Report")
    Xtr,Xte,ytr,yte = train_test_split(X_all, y_all, test_size=.25, random_state=42, stratify=y_all)
    rpt = classification_report(yte, model.predict(Xte), target_names=le.classes_, output_dict=True)
    st.dataframe(pd.DataFrame(rpt).T.style.format("{:.2f}").background_gradient(cmap="RdYlGn",axis=None), use_container_width=True)

# ── TAB 4: THEORY ──
with tab4:
    st.markdown("### 📐 Gaussian Naive Bayes")
    st.latex(r"P(Class|Features)=\frac{P(Features|Class)\times P(Class)}{P(Features)}")
    st.latex(r"P(x|class)=\frac{1}{\sqrt{2\pi\sigma^2}}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)")
    st.markdown("#### Learned Parameters")
    for i,cls in enumerate(le.classes_):
        st.markdown(f"**{'✅' if cls=='Pass' else '❌'} {cls}** — Prior: `{model.class_prior_[i]:.4f}`")
        st.dataframe(pd.DataFrame({"Feature":["Attendance","Study_Hours","Previous_Marks"],
            "Mean μ":[f"{model.theta_[i][j]:.2f}" for j in range(3)],
            "Std σ":[f"{np.sqrt(model.var_[i][j]):.2f}" for j in range(3)]}), hide_index=True, use_container_width=True)
    st.markdown("#### Workflow")
    for s,t,d in [("1️⃣","Collect Data","Student records with attendance, study hours, marks."),("2️⃣","Preprocess","Label encoding, train/test split."),("3️⃣","Train","Fit Gaussian Naive Bayes on training data."),("4️⃣","Evaluate","Accuracy, confusion matrix, cross-validation."),("5️⃣","Predict","Apply Bayes theorem to new student data.")]:
        with st.expander(f"{s} {t}"): st.write(d)

st.markdown("---")
st.markdown("<div style='text-align:center;color:#888;font-size:.85rem'>🎓 Student Performance Predictor · Gaussian Naive Bayes · Streamlit</div>", unsafe_allow_html=True)
