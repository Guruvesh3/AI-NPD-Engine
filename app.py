import streamlit as st
import os
import json
import numpy as np
from dotenv import load_dotenv
from supabase import create_client, Client
from google import genai
from sklearn.cluster import KMeans

# ==========================================
# 1. UI & SESSION SETUP
# ==========================================
st.set_page_config(page_title="Mosaic R&D Engine", page_icon="🔬", layout="wide")

# Custom CSS for a cleaner, professional dashboard look
st.markdown("""
    <style>
    .stApp { background-color: #F8F9FA; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { background-color: #FFFFFF; border-radius: 4px; border: 1px solid #E0E0E0; padding: 10px 20px; }
    .stTabs [aria-selected="true"] { background-color: #000000; color: white; }
    .metric-card { background-color: white; padding: 15px; border-radius: 8px; border-left: 5px solid #000000; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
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
# 3. CORE LOGIC (Upgraded Prompts)
# ==========================================
@st.cache_data
def fetch_and_cluster_data(n_clusters=3):
    response = supabase.table('reddit_posts').select("title, content, embedding").execute()
    data = response.data
    if not data: return None
        
    parsed_embeddings = [json.loads(item['embedding']) if isinstance(item['embedding'], str) else item['embedding'] for item in data]
    embeddings = np.array(parsed_embeddings)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(embeddings)
    
    grouped_text = {i: [] for i in range(n_clusters)}
    for idx, label in enumerate(cluster_labels):
        grouped_text[label].append(f"Title: {data[idx]['title']}\nContent: {data[idx]['content'][:200]}")
    return grouped_text

def run_swarm_pipeline(cluster_texts):
    combined_input = "\n---\n".join(cluster_texts[:10])
    
    # PHASE 1: INSIGHT & CITATION
    insight_prompt = f"""
    Act as a Mosaic Wellness PM. Analyze these consumer posts: {combined_input}
    Identify an unmet need and propose a PHYSICAL D2C product (e.g., gummy, serum, shampoo, tablet). DO NOT propose software.
    Format strictly as:
    PRODUCT NAME: [Name]
    FORMAT: [e.g. Topical Serum]
    TARGET CONSUMER: [Profile]
    UNMET NEED: [Describe gap]
    DATA CITATION: [Quote a specific complaint from the provided text]
    MARKET SIZE SCORE: [1-10]
    COMPETITION INTENSITY: [1-10]
    """
    insight = ai_client.models.generate_content(model=MODEL_NAME, contents=insight_prompt).text
    
    # PHASE 2: FORMULATION
    chemist_prompt = f"Lead Formulator. Base this on: {insight}\nProvide a clinically-backed 'Bill of Materials'. Physical ingredients only. Under 100 words."
    formula = ai_client.models.generate_content(model=MODEL_NAME, contents=chemist_prompt).text
    
    # PHASE 3: ECONOMICS
    cfo_prompt = f"CFO. Product: {insight}\nFormula: {formula}\nCalculate estimated COGS (INR), Retail Price (65% margin), and pinpoint the biggest supply chain risk. Under 100 words."
    economics = ai_client.models.generate_content(model=MODEL_NAME, contents=cfo_prompt).text
    
    return {"insight": insight, "formula": formula, "economics": economics, "raw_data": combined_input}

def recalculate_economics(new_formula):
    cfo_prompt = f"CFO. The Lead Medical Reviewer has updated the formula to: {new_formula}\nRecalculate estimated COGS (INR) and Retail Price to maintain a 65% margin. Under 50 words."
    return ai_client.models.generate_content(model=MODEL_NAME, contents=cfo_prompt).text

# ==========================================
# 4. FRONT-END DASHBOARD
# ==========================================
st.title("🔬 Mosaic Wellness: AI Product Inventor")
st.markdown("Automated Market Research, Formulation, and Unit Economics Pipeline.")
st.divider()

col1, col2 = st.columns([1, 3])
with col1:
    st.markdown("### Control Panel")
    concept_count = st.slider("Concepts to Generate", min_value=1, max_value=5, value=3)
    if st.button("🚀 Run AI Swarm", type="primary", use_container_width=True):
        with st.spinner(f"Mining database and generating {concept_count} product concepts..."):
            clusters = fetch_and_cluster_data(n_clusters=concept_count)
            if clusters:
                st.session_state.generated_products = []
                for i in range(concept_count):
                    product_data = run_swarm_pipeline(clusters[i])
                    st.session_state.generated_products.append(product_data)

with col2:
    if not st.session_state.generated_products:
        st.info("👈 Set your parameters and click 'Run AI Swarm' to begin the NPD process.")
    else:
        st.success(f"✅ Successfully generated {len(st.session_state.generated_products)} data-backed concepts.")
        
        # Create interactive tabs for each product
        tabs = st.tabs([f"Concept {i+1}" for i in range(len(st.session_state.generated_products))])
        
        for i, tab in enumerate(tabs):
            with tab:
                prod = st.session_state.generated_products[i]
                
                # Top metrics
                st.markdown("### Product Brief")
                st.info(prod['insight'])
                
                # Expandable raw data proof
                with st.expander("🔍 View Cited Raw Consumer Data"):
                    st.text(prod['raw_data'])
                
                st.divider()
                
                # Formulation & HITL
                st.markdown("### 👨‍🔬 R&D Formulation & Economics")
                f_col, e_col = st.columns(2)
                
                with f_col:
                    st.markdown("**Chemist's Draft (Bill of Materials):**")
                    st.write(prod['formula'])
                    
                    st.markdown("---")
                    st.markdown("**Human-in-the-Loop: Medical Override**")
                    doctor_edit = st.text_area("Adjust formula (e.g., 'Remove Biotin')", key=f"doc_{i}")
                    if st.button("Update Formula & Recalculate", key=f"btn_{i}"):
                        with st.spinner("CFO is recalculating margins..."):
                            new_econ = recalculate_economics(doctor_edit)
                            # Update the session state to reflect the new economics
                            st.session_state.generated_products[i]['economics'] = new_econ
                            st.rerun()

                with e_col:
                    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                    st.markdown("**CFO's Unit Economics:**")
                    st.write(prod['economics'])
                    st.markdown('</div>', unsafe_allow_html=True)