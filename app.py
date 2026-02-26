import streamlit as st
import os
import json
import numpy as np
from dotenv import load_dotenv
from supabase import create_client, Client
from google import genai
from sklearn.cluster import KMeans
import time

# ==========================================
# 1. UI & SESSION SETUP
# ==========================================
st.set_page_config(page_title="Mosaic R&D Swarm", page_icon="🧬", layout="wide")

# Massive CSS Injection for Enterprise Look
st.markdown("""
    <style>
    /* Global Background */
    .stApp { background-color: #F8FAFC; }
    
    /* Hide Default Elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* Top Hero Header */
    .hero-header {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
        color: white;
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    
    /* Standard Cards */
    .css-1r6slb0, .css-12oz5g7 {
        background-color: white;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        border: 1px solid #E2E8F0;
    }
    
    /* Agent Output Boxes */
    .chemist-box {
        background-color: #ECFDF5;
        border-top: 4px solid #10B981;
        padding: 20px;
        border-radius: 8px;
        height: 100%;
    }
    .cfo-box {
        background-color: #FFFBEB;
        border-top: 4px solid #F59E0B;
        padding: 20px;
        border-radius: 8px;
        height: 100%;
    }
    
    /* Doctor Override Box */
    .doctor-box {
        border: 2px dashed #3B82F6;
        padding: 20px;
        border-radius: 8px;
        background-color: #EFF6FF;
        margin-top: 20px;
    }
    </style>
""", unsafe_allow_html=True)

if 'generated_products' not in st.session_state:
    st.session_state.generated_products = []

# ==========================================
# 2. AUTHENTICATION
# ==========================================
load_dotenv()
supabase: Client = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_KEY"))
ai_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL_NAME = "gemini-2.5-flash"

# ==========================================
# 3. CORE LOGIC (Strict Constraints)
# ==========================================
@st.cache_data
def fetch_and_cluster_data(n_clusters):
    response = supabase.table('reddit_posts').select("title, content, embedding").execute()
    data = response.data
    if not data: return None
        
    parsed_embeddings = [json.loads(item['embedding']) if isinstance(item['embedding'], str) else item['embedding'] for item in data]
    embeddings = np.array(parsed_embeddings)
    
    # Cap clusters if data is too small
    actual_clusters = min(n_clusters, len(data))
    kmeans = KMeans(n_clusters=actual_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(embeddings)
    
    grouped_text = {i: [] for i in range(actual_clusters)}
    for idx, label in enumerate(cluster_labels):
        grouped_text[label].append(f"Title: {data[idx]['title']}\nContent: {data[idx]['content'][:200]}")
    return grouped_text

def run_swarm_pipeline(cluster_texts):
    combined_input = "\n---\n".join(cluster_texts[:10])
    
    insight_prompt = f"""
    Act as a Mosaic Wellness PM. Analyze these consumer posts: {combined_input}
    Propose a PHYSICAL D2C product (e.g., gummy, serum). DO NOT propose software/apps.
    Format strictly as:
    PRODUCT NAME: [Name]
    FORMAT: [e.g. Topical Serum]
    TARGET CONSUMER: [Profile]
    UNMET NEED: [Describe gap]
    DATA CITATION: [Quote a specific complaint from the text]
    MARKET SIZE SCORE: [1-10 number only]
    COMPETITION INTENSITY: [1-10 number only]
    """
    insight = ai_client.models.generate_content(model=MODEL_NAME, contents=insight_prompt).text
    
    chemist_prompt = f"Lead Formulator. Base this on: {insight}\nProvide a clinically-backed 'Bill of Materials'. Physical ingredients only. Under 100 words."
    formula = ai_client.models.generate_content(model=MODEL_NAME, contents=chemist_prompt).text
    
    cfo_prompt = f"CFO. Product: {insight}\nFormula: {formula}\nCalculate estimated COGS (INR), Retail Price (65% margin), and pinpoint supply chain risk. Under 100 words."
    economics = ai_client.models.generate_content(model=MODEL_NAME, contents=cfo_prompt).text
    
    # Simple parser to grab scores for UI bars
    try:
        m_score = int([line for line in insight.split('\n') if 'MARKET SIZE SCORE' in line][0].split(':')[-1].strip())
        c_score = int([line for line in insight.split('\n') if 'COMPETITION INTENSITY' in line][0].split(':')[-1].strip())
    except:
        m_score, c_score = 7, 5 # Fallbacks
        
    return {"insight": insight, "formula": formula, "economics": economics, "raw_data": combined_input, "m_score": m_score, "c_score": c_score}

def recalculate_economics(new_formula):
    cfo_prompt = f"CFO. The Lead Medical Reviewer updated the formula to: {new_formula}\nRecalculate COGS (INR) and Retail Price (65% margin). Under 50 words."
    return ai_client.models.generate_content(model=MODEL_NAME, contents=cfo_prompt).text

# ==========================================
# 4. FRONT-END DASHBOARD
# ==========================================
st.markdown('<div class="hero-header"><h1>🧬 Mosaic Wellness: AI R&D Swarm</h1><p>Automated Market Research, Formulation, and Unit Economics Pipeline.</p></div>', unsafe_allow_html=True)

# --- CONTROL PANEL ---
with st.container():
    st.markdown("### 🎛️ Swarm Control Panel")
    col_slide, col_btn = st.columns([3, 1])
    with col_slide:
        concept_count = st.slider("Target Concept Generations", min_value=1, max_value=10, value=3)
    with col_btn:
        st.write("") # Spacing
        st.write("")
        run_btn = st.button("🚀 Initialize Pipeline", type="primary", use_container_width=True)

if run_btn:
    with st.spinner(f"Mining database and running multi-agent swarm for {concept_count} concepts..."):
        clusters = fetch_and_cluster_data(n_clusters=concept_count)
        if clusters:
            st.session_state.generated_products = []
            for i in range(len(clusters)):
                st.session_state.generated_products.append(run_swarm_pipeline(clusters[i]))
                
                # THE RATE LIMIT FIX: Pause for 10 seconds between concepts
                if i < len(clusters) - 1: # Don't sleep after the very last concept is generated
                    time.sleep(10)
                    
            st.success("Pipeline Execution Complete!")

# --- RESULTS DISPLAY ---
if st.session_state.generated_products:
    st.markdown("### 📊 Generated Product Portfolio")
    
    # Create Pill-shaped Tabs
    tabs = st.tabs([f"Concept {i+1}" for i in range(len(st.session_state.generated_products))])
    
    for i, tab in enumerate(tabs):
        with tab:
            prod = st.session_state.generated_products[i]
            
            # 1. THE BRIEF
            st.markdown("#### Product Brief & Positioning")
            st.info(prod['insight'])
            
            # Scores Grid
            score_col1, score_col2 = st.columns(2)
            with score_col1:
                st.markdown("**Market Size Potential**")
                st.progress(prod['m_score'] / 10)
            with score_col2:
                st.markdown("**Competition Intensity**")
                st.progress(prod['c_score'] / 10)
                
            # Raw Data Expander
            with st.expander("🔍 View Sourced Consumer Evidence (Reddit/Social Data)"):
                st.markdown(f"```text\n{prod['raw_data']}\n```")
            
            st.divider()
            
            # 2. THE SWARM OUTPUTS
            st.markdown("#### ⚙️ Swarm R&D Outputs")
            f_col, e_col = st.columns(2)
            
            with f_col:
                st.markdown('<div class="chemist-box"><b>👨‍🔬 Chemist Agent (Formulation)</b><br><br>' + prod['formula'].replace('\n', '<br>') + '</div>', unsafe_allow_html=True)
            
            with e_col:
                st.markdown('<div class="cfo-box"><b>👔 CFO Agent (Unit Economics)</b><br><br>' + prod['economics'].replace('\n', '<br>') + '</div>', unsafe_allow_html=True)
            
            # 3. HUMAN IN THE LOOP
            st.markdown('<div class="doctor-box">', unsafe_allow_html=True)
            st.markdown("#### 👨‍⚕️ Medical Reviewer Override (Human-in-the-Loop)")
            doctor_edit = st.text_area("Adjust formulation (e.g., 'Remove synthetic fragrance, substitute with Colloidal Oatmeal')", key=f"doc_{i}")
            
            if st.button("Recalculate Unit Economics", key=f"btn_{i}"):
                with st.spinner("CFO Agent is recalculating margins..."):
                    new_econ = recalculate_economics(doctor_edit)
                    st.session_state.generated_products[i]['economics'] = new_econ
                    st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)
