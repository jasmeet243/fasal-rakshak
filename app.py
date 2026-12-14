"""FasalRakshak - Streamlit app.   Run:  streamlit run app.py"""
import datetime as dt
import json
import html
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image, ImageOps

from fasalrakshak import knowledge as K
from fasalrakshak import tracker
from fasalrakshak.diagnose import URGENCY_TEXT, Diagnoser

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="FasalRakshak - फसल रक्षक", page_icon="🌿", layout="wide")


@st.cache_resource(show_spinner="Loading AI model...")
def get_diagnoser():
    return Diagnoser()


def load_image(f) -> np.ndarray:
    im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
    im.thumbnail((1024, 1024))
    return np.array(im)


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    lang = st.radio("Language / भाषा", ["English", "हिन्दी"], horizontal=True)
    HI = lang == "हिन्दी"
    T = lambda en, hi: hi if HI else en
    st.markdown("---")
    st.subheader(T("Today's weather (optional)", "आज का मौसम (वैकल्पिक)"))
    use_w = st.checkbox(T("Use weather to estimate spread risk", "फैलाव का जोखिम जानने के लिए मौसम जोड़ें"), value=True)
    temp = st.slider(T("Temperature (°C)", "तापमान (°C)"), 5, 45, 24, disabled=not use_w)
    hum = st.slider(T("Humidity (%)", "आर्द्रता (%)"), 20, 100, 85, disabled=not use_w)
    st.markdown("---")
    st.caption(T("An AI aid, not a replacement for your agriculture officer. Always read the pesticide label.",
                 "यह AI सहायक है, कृषि अधिकारी का विकल्प नहीं। दवा का लेबल हमेशा पढ़ें।"))

st.title("🌿 FasalRakshak - " + T("Crop Protector", "फसल रक्षक"))
st.caption(T("Photograph a leaf → find the disease, how bad it is, what the AI looked at, and what to do.",
             "पत्ती की फोटो लें → रोग, उसकी गंभीरता, AI ने कहाँ देखा और क्या करना है - सब जानें।"))

tab_d, tab_t, tab_m = st.tabs([T("🔍 Diagnose", "🔍 जांच"), T("📒 Plant diary", "📒 पौधा डायरी"), T("📊 Model report", "📊 मॉडल रिपोर्ट")])

# ------------------------------------------------------------------ diagnose
with tab_d:
    if not (ROOT / "weights" / "fasalrakshak.pt").exists():
        st.error("Model weights not found. Run `python train.py` first.")
        st.stop()
    dg = get_diagnoser()

    c_in, _ = st.columns([2, 1])
    with c_in:
        src = st.radio(T("Photo source", "फोटो का स्रोत"), [T("Upload", "अपलोड"), T("Camera", "कैमरा"), T("Sample leaves", "नमूना पत्तियां")], horizontal=True)
        img = None
        if src == T("Upload", "अपलोड"):
            f = st.file_uploader(T("Leaf photo", "पत्ती की फोटो"), type=["jpg", "jpeg", "png"])
            img = load_image(f) if f else None
        elif src == T("Camera", "कैमरा"):
            f = st.camera_input(T("Take a photo of one leaf", "एक पत्ती की फोटो लें"))
            img = load_image(f) if f else None
        else:
            samples = sorted((ROOT / "samples").glob("*.jpg"))
            if samples:
                pick = st.selectbox(T("Choose a sample", "नमूना चुनें"), samples, format_func=lambda p: p.stem.replace("_", " "))
                img = load_image(pick)
            else:
                st.info("No samples folder.")

    if img is not None:
        with st.spinner(T("Analysing...", "विश्लेषण हो रहा है...")):
            d = dg.diagnose(img, temp if use_w else None, hum if use_w else None)
        dis = d.disease
        crop = dis.crop_hi if HI else dis.crop_en
        name = dis.name_hi if HI else dis.name_en

        if d.verdict == "not_leaf":
            st.error("❌ " + T("This doesn't look like a leaf the model knows.", "यह उस पत्ती जैसी नहीं लगती जिसे मॉडल जानता है।"))
        elif d.verdict == "uncertain":
            st.warning("🤔 " + T("I am not sure about this one - best guess shown below.", "मुझे इस बारे में पक्का भरोसा नहीं है - नीचे मेरा अनुमान है।"))
        else:
            st.success("✅ " + T("Confident diagnosis", "भरोसेमंद निदान"))
        for en, hi in d.notes:
            st.info(hi if HI else en)

        c1, c2, c3 = st.columns(3)
        c1.image(cv2.resize(img, (224 * 2, 224 * 2)), caption=T("Your photo", "आपकी फोटो"), width="stretch")
        c2.image(cv2.resize(d.heatmap, (448, 448)), width="stretch",
                 caption=T(f"What the AI looked at (Grad-CAM) · {d.focus*100:.0f}% on leaf", f"AI ने कहाँ देखा (Grad-CAM) · {d.focus*100:.0f}% पत्ती पर"))
        c3.image(cv2.resize(d.severity.overlay, (448, 448)), width="stretch",
                 caption=T("Damaged area (red) · leaf outline (yellow)", "प्रभावित हिस्सा (लाल) · पत्ती की रेखा (पीली)"))

        if d.verdict == "not_leaf":
            st.caption(T("No diagnosis is shown because this is not a recognisable crop leaf.", "यह पहचानने योग्य फसल की पत्ती नहीं है, इसलिए कोई निदान नहीं दिखाया गया।"))
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(T("Crop", "फसल"), crop)
            m2.metric(T("Condition", "स्थिति"), name)
            m3.metric(T("Confidence", "विश्वास"), f"{d.confidence*100:.0f}%")
            if d.severity.reliable:
                m4.metric(T("Damage (area)", "नुकसान (क्षेत्र)"), f"{d.severity.percent:.1f}%", d.severity.band_hi if HI else d.severity.band_en, delta_color="off")
            else:
                m4.metric(T("Damage (area)", "नुकसान (क्षेत्र)"), T("n/a", "उपलब्ध नहीं"), T("plain background needed", "सादी पृष्ठभूमि चाहिए"), delta_color="off")

            u_en, u_hi = URGENCY_TEXT[d.urgency]
            if d.urgency == "now":
                st.error("⏱ " + T(u_en, u_hi))
            elif d.urgency in ("soon", "retake"):
                st.warning("⏱ " + T(u_en, u_hi))
            else:
                st.success("⏱ " + T(u_en, u_hi))
            if d.risk is not None:
                lvl = (K.RISK_LEVELS_HI if HI else K.RISK_LEVELS)[d.risk]
                st.markdown(f"**🌦 {T('Weather spread risk', 'मौसम के कारण फैलाव का जोखिम')}: {lvl}** "
                            f"({temp}°C, {hum}%)")

            if d.verdict == "uncertain":
                st.caption(T("Best guess only - the advice below applies IF this guess is right.", "यह केवल अनुमान है - नीचे की सलाह तभी लागू होगी जब यह अनुमान सही हो।"))
            st.markdown(f"**{T('About', 'जानकारी')}:** " + (dis.about_hi if HI else dis.about_en))
            if not dis.is_healthy:
                a, b, c = st.columns(3)
                with a:
                    st.markdown("#### 🌱 " + T("Organic / low-cost", "जैविक / कम खर्च"))
                    for s in (dis.organic_hi if HI else dis.organic_en): st.markdown("- " + s)
                with b:
                    st.markdown("#### 🧪 " + T("Chemical (ask KVK first)", "रासायनिक (पहले KVK से पूछें)"))
                    for s in (dis.chemical_hi if HI else dis.chemical_en): st.markdown("- " + s)
                with c:
                    st.markdown("#### 🛡 " + T("Prevention", "रोकथाम"))
                    for s in (dis.prevent_hi if HI else dis.prevent_en): st.markdown("- " + s)
            else:
                st.markdown("#### 🛡 " + T("Keep it healthy", "स्वस्थ बनाए रखें"))
                for s in (dis.prevent_hi if HI else dis.prevent_en): st.markdown("- " + s)

            with st.expander(T("Other possibilities (top 3)", "अन्य संभावनाएं (शीर्ष 3)")):
                df = pd.DataFrame({T("Class", "वर्ग"): [f"{K.get(k).crop_en} - {K.get(k).name_en}" for k, _ in d.top],
                                   T("Probability %", "संभावना %"): [round(p * 100, 1) for _, p in d.top]}).set_index(T("Class", "वर्ग"))
                st.bar_chart(df)
                st.caption(f"Mahalanobis {d.mahalanobis:.0f} (limit {d.ood_thr:.0f})")

            # voice read-out (browser speech synthesis; works offline for installed voices)
            dmg_hi = f"नुकसान {d.severity.percent:.0f} प्रतिशत। " if d.severity.reliable else ""
            dmg_en = f"Damage {d.severity.percent:.0f} percent. " if d.severity.reliable else ""
            speak = (f"{crop}, {name}. {dmg_hi}{u_hi}। " + " ".join(dis.organic_hi + dis.chemical_hi[:1])) if HI else \
                    (f"{crop}, {name}. {dmg_en}{u_en}. " + " ".join(dis.organic_en + dis.chemical_en[:1]))
            voice_html = f"""<button style="padding:8px 16px;border-radius:8px;border:1px solid #2e7d32;background:#e8f5e9;font-size:16px;cursor:pointer"
                onclick="var u=new SpeechSynthesisUtterance({json.dumps(speak)});u.lang='{'hi-IN' if HI else 'en-IN'}';speechSynthesis.cancel();speechSynthesis.speak(u);">
                🔊 {T('Read aloud', 'सुनें')}</button>"""        # text comes only from our own knowledge base, never from user input
            if hasattr(st, "iframe"):
                st.iframe(voice_html, height=60)
            else:                                            # older Streamlit
                components.html(voice_html, height=55)

            # save to diary
            st.markdown("---")
            st.markdown("#### 📒 " + T("Save to plant diary", "पौधा डायरी में सहेजें"))
            pl = tracker.plants()
            cc1, cc2, cc3 = st.columns([2, 2, 1])
            pname = cc1.text_input(T("Plant / plot name", "पौधे / खेत का नाम"), value=pl[0][1] if pl else "Tomato plot 1")
            if cc3.button(T("Save scan", "सहेजें"), disabled=(d.verdict == "not_leaf")):
                pid = tracker.add_plant(pname, dis.crop_en)
                tracker.add_scan(pid, d.key, d.confidence, None if not d.severity.reliable else (0.0 if dis.is_healthy and d.severity.percent <= 8 else d.severity.percent), d.verdict)
                st.success(T("Saved. See the Plant diary tab.", "सहेज लिया। 'पौधा डायरी' टैब देखें।"))

# ------------------------------------------------------------------ diary
with tab_t:
    st.subheader(T("Is the disease spreading?", "क्या रोग फैल रहा है?"))
    pl = tracker.plants()
    if not pl:
        st.info(T("No plants yet. Diagnose a leaf and press 'Save scan'.", "अभी कोई पौधा नहीं। किसी पत्ती की जांच करके 'सहेजें' दबाएं।"))
    else:
        sel = st.selectbox(T("Plant / plot", "पौधा / खेत"), pl, format_func=lambda r: f"{r[1]} ({r[2]})")
        rows = tracker.history(sel[0])
        tr = tracker.trend(rows)
        en, hi = tracker.TREND_TEXT[tr["status"]]
        {"spreading": st.error, "recovering": st.success, "stable": st.info, "need_more": st.info}[tr["status"]](hi if HI else en)
        if rows:
            df = pd.DataFrame([{T("Date", "तारीख"): r[0], T("Condition", "स्थिति"): K.get(r[1]).name_hi if HI else K.get(r[1]).name_en,
                                T("Damage %", "नुकसान %"): (round(r[3], 1) if r[3] is not None else None), T("Confidence %", "विश्वास %"): round(r[2] * 100)} for r in rows])
            st.line_chart(df.set_index(T("Date", "तारीख"))[T("Damage %", "नुकसान %")])
            st.dataframe(df, width="stretch", hide_index=True)
    with st.expander(T("Load demo data", "डेमो डेटा लोड करें")):
        if st.button(T("Create a demo plot with a spreading blight", "फैलते झुलसा रोग वाला डेमो खेत बनाएं")):
            pid = tracker.add_plant("Demo - tomato plot (late blight)", "Tomato")
            now = dt.datetime.now()
            for dd, sv in zip([8, 6, 4, 2, 0], [1.5, 4.0, 9.5, 17.0, 29.0]):
                tracker.add_scan(pid, "Tomato___Late_blight", 0.9, sv, "confident", now - dt.timedelta(days=dd))
            st.rerun()

# ------------------------------------------------------------------ report
with tab_m:
    mf = ROOT / "outputs" / "metrics.json"
    if not mf.exists():
        st.info("Run `python evaluate.py` to generate the report.")
    else:
        M = json.loads(mf.read_text())
        st.subheader(T("Lab photos vs field-style photos", "लैब फोटो बनाम खेत जैसी फोटो"))
        st.dataframe(pd.DataFrame(M["accuracy"]).T.round(4), width="stretch")
        a, b = st.columns(2)
        for col, f in ((a, "lab_vs_field.png"), (b, "confusion_matrix.png")):
            if (ROOT / "outputs" / f).exists(): col.image(str(ROOT / "outputs" / f), width="stretch")
        a, b = st.columns(2)
        for col, f in ((a, "ood_hist.png"), (b, "severity_box.png")):
            if (ROOT / "outputs" / f).exists(): col.image(str(ROOT / "outputs" / f), width="stretch")
        if (ROOT / "outputs" / "gallery.jpg").exists():
            st.image(str(ROOT / "outputs" / "gallery.jpg"), caption="photo | Grad-CAM | severity - lab (left) and field-simulated (right)", width="stretch")
        st.json(M["selective_prediction"], expanded=False)
