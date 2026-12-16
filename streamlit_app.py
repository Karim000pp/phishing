import os
from concurrent.futures import ThreadPoolExecutor

import streamlit as st

from app import predict_url, TRAIN_ACCURACY
from enrichment import get_virustotal_report, get_whois_info, get_dns_info
from holistic import compute_holistic


def get_api_key():
    try:
        return st.secrets["VIRUSTOTAL_API_KEY"]
    except Exception:
        return os.environ.get("VIRUSTOTAL_API_KEY", "")


st.set_page_config(page_title="PhishGuard", page_icon="🛡️")
st.title("🛡️ PhishGuard")
st.write("Check whether a URL looks legitimate or like phishing.")
if TRAIN_ACCURACY:
    st.caption(f"Random Forest · test accuracy {TRAIN_ACCURACY:.1%} · it can be wrong")

with st.form("scan"):
    url = st.text_input("URL", placeholder="https://example.com", max_chars=2048)
    deep = st.checkbox("Also check VirusTotal, WHOIS and DNS (slower)")
    submitted = st.form_submit_button("Scan")

if submitted:
    url = url.strip()
    if not url:
        st.warning("Please enter a URL.")
        st.stop()
    try:
        ml = predict_url(url)
    except Exception as exc:
        st.error(f"Could not analyze URL: {exc}")
        st.stop()

    label, score = ml["label"], ml["probability_phishing"]
    extra = None
    if deep:
        with st.spinner("Running external checks..."):
            domain = ml["domain"]
            key = get_api_key()
            with ThreadPoolExecutor(max_workers=3) as ex:
                vt = ex.submit(get_virustotal_report, url, key)
                who = ex.submit(get_whois_info, domain)
                dns = ex.submit(get_dns_info, domain)
                extra = {"virustotal": vt.result(), "whois": who.result(), "dns": dns.result()}
        signals = {s["label"]: s["risky"] for s in ml["signals"]}
        combined = compute_holistic(
            ml_proba_phish=ml["probability_phishing"] / 100,
            typosquat_suspected=signals["Looks like a brand lookalike (typosquat)"],
            vt_info=extra["virustotal"],
            whois_info=extra["whois"],
            dns_info=extra["dns"],
        )
        label, score = combined["label"], combined["score"]

    show = st.error if label == "phishing" else st.success
    show(f"Result: {label.upper()} · phishing score {score:.1f}%")
    st.progress(min(int(score), 100))

    st.subheader("URL signals")
    st.table([
        {"Signal": s["label"], "Value": s["value"], "Risk": "⚠️" if s["risky"] else "✅"}
        for s in ml["signals"]
    ])

    if extra:
        for name, data in extra.items():
            with st.expander(name.upper()):
                st.json(data)
