import streamlit as st
import requests
import os

BACKEND_URL = os.getenv("BACKEND_URL", "http://backend:8000")

st.set_page_config(
    page_title="ML Service",
    page_icon="🎄",
    layout="wide"
)

st.title("Happy New Year!")

with st.sidebar:
    st.header("Settings")
    
    model_type = st.radio(
        "Select Model:",
        ["PyTorch", "ONNX"],
        help="ONNX model is optimized for faster inference"
    )
    
    st.divider()
    
    if model_type == "ONNX":
        st.subheader("ONNX Model Info")
        try:
            response = requests.get(f"{BACKEND_URL}/onnx/metadata", timeout=5)
            if response.status_code == 200:
                metadata = response.json().get("metadata", {})
                st.write(f"**Experiment:** {metadata.get('experiment_name', 'N/A')}")
                st.write(f"**Date:** {metadata.get('model_save_date', 'N/A')}")
                st.write(f"**Commit:** `{metadata.get('commit_hash', 'N/A')[:8]}...`")
                st.write(f"**Architecture:** {metadata.get('model_architecture', 'N/A')}")
                
                with st.expander("Full Metadata"):
                    st.json(metadata)
            else:
                st.warning("Could not load metadata")
        except Exception as e:
            st.error(f"Error: {e}")
    
    st.divider()
    
    st.subheader("🩺 Model Health")
    if st.button("Check Health"):
        try:
            if model_type == "ONNX":
                health_response = requests.get(f"{BACKEND_URL}/onnx/health", timeout=5)
            else:
                health_response = requests.get(f"{BACKEND_URL}/", timeout=5)
            
            if health_response.status_code == 200:
                st.success("✅ Model is healthy")
            else:
                st.warning(f"⚠️ Status: {health_response.status_code}")
        except Exception as e:
            st.error(f"❌ Connection failed: {e}")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("☘️ Input")
    text_input = st.text_area(
        "Enter your text:",
        height=200,
        placeholder="Начни печатать..."
    )
    
    generate_button = st.button("🧞‍♂️ Generate", type="primary", use_container_width=True)

with col2:
    st.subheader("🍁 Output")
    output_placeholder = st.empty()

if generate_button:
    if text_input:
        with st.spinner(f"Generating with {model_type} model..."):
            try:
                if model_type == "ONNX":
                    endpoint = f"{BACKEND_URL}/onnx/predict"
                else:
                    endpoint = f"{BACKEND_URL}/forward"
                
                response = requests.post(
                    endpoint,
                    json={"text": text_input},
                    timeout=120
                )
                
                if response.status_code == 200:
                    result = response.json()
                    
                    with col2:
                        st.success(f"✅ Generated with {model_type} model!")
                        
                        st.markdown("**Generated Text:**")
                        st.info(result.get('generated_text', 'No output'))
                        
                        latency = result.get('latency_seconds', 0)
                        st.metric("Latency", f"{latency:.2f}s")
                        
                        with st.expander("📊 Full Response"):
                            st.json(result)
                else:
                    with col2:
                        st.error(f"Error: {response.status_code}")
                        st.code(response.text)
                        
            except requests.exceptions.Timeout:
                with col2:
                    st.error("⏱️ Request timed out. Model might be loading.")
            except Exception as e:
                with col2:
                    st.error(f"❌ Connection error: {e}")
    else:
        st.warning("⚠️ Please enter some text.")

st.divider()
st.caption(f"Connected to: `{BACKEND_URL}` | Model: **{model_type}**")
