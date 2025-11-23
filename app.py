import streamlit as st
import pandas as pd
import os
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- Page config ----------------
st.set_page_config(page_title="IgniteX – Business Connecting Portal", page_icon="🚗", layout="wide")

# ---------------- Custom CSS ----------------
st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(rgba(0,0,0,0.85), rgba(0,0,0,0.85)),
                    url("https://i.postimg.cc/qv4brh7t/photo-1486406146926-c627a92ad1ab.jpg") no-repeat center center fixed;
        background-size: cover;
    }
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Montserrat', sans-serif;
        font-weight: 800;
        color: #FFFFFF; /* white headers */
    }
    p, div, label, input, textarea {
        font-family: 'Inter', sans-serif;
        color: #E0E0E0; /* light gray body text */
    }
    .card {
        background: rgba(20,20,20,0.9);
        border-radius: 12px;
        padding: 15px;
        margin: 10px 0;
        box-shadow: 0 0 8px #022D36;
    }
    .pill {
        display:inline-block;
        padding:6px 10px;
        background:#022D36;
        color:white;
        border-radius:999px;
        font-size:0.85rem;
        margin-right:8px;
    }
    </style>
    <link href="https://fonts.googleapis.com/css2?family=Montserrat:wght@700;800&family=Inter:wght@400;600&display=swap" rel="stylesheet">
""", unsafe_allow_html=True)

# ---------------- Logo ----------------
logo_url = "https://i.postimg.cc/Jz6xZTRd/Ignite-X.png"
st.markdown("<div style='text-align: center;'>", unsafe_allow_html=True)
st.image(logo_url, width=220)
st.markdown("</div>", unsafe_allow_html=True)

# ---------------- Storage paths ----------------
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

SSI_CSV = os.path.join(DATA_DIR, "ssi_profiles.csv")
LSI_CSV = os.path.join(DATA_DIR, "lsi_profiles.csv")
LISTINGS_CSV = os.path.join(DATA_DIR, "listings.csv")

# ---------------- Utils ----------------
def load_df(path, cols):
    if os.path.exists(path):
        df = pd.read_csv(path)
        for c in cols:
            if c not in df.columns:
                df[c] = ""
        return df[cols]
    else:
        df = pd.DataFrame(columns=cols)
        df.to_csv(path, index=False)
        return df

def save_df(path, df):
    df.to_csv(path, index=False)

def tfidf_match(query_series, corpus_df, corpus_text_cols, top_n=5):
    corpus_text = (corpus_df[corpus_text_cols]
                   .astype(str)
                   .apply(lambda r: " ".join(r), axis=1)
                   .str.lower())
    query_text = query_series.astype(str).apply(lambda r: " ".join(r), axis=1).str.lower()
    if len(corpus_text) == 0 or len(query_text) == 0:
        return pd.DataFrame()
    vect = TfidfVectorizer(stop_words="english")
    X_corpus = vect.fit_transform(corpus_text)
    X_query = vect.transform(query_text)
    sims = cosine_similarity(X_query, X_corpus)
    rows = []
    for qi, q in enumerate(query_series.index):
        scores = sims[qi]
        top_idx = scores.argsort()[::-1][:top_n]
        for idx in top_idx:
            rows.append({"query_index": q, "corpus_index": corpus_df.index[idx], "score": round(float(scores[idx]), 3)})
    return pd.DataFrame(rows)

def listing_card(row):
    price = f"₹ {row['Price']}" if str(row['Price']).strip() else "—"
    st.markdown(f"""
        <div class="card">
            <div class="pill">{row['Owner_Type']}</div>
            <div class="pill">{row['Category']}</div>
            <h3>{row['Title']}</h3>
            <p>Qty: <b>{row['Quantity']}</b> {row['Unit']} • Price: <b>{price}</b></p>
            <p>{row['Details']}</p>
            <p class="muted">Owner ID: {row['Owner_ID']} • Created: {row['Created_At']}</p>
        </div>
    """, unsafe_allow_html=True)

# ---------------- Load data ----------------
ssi_cols = ["SSI_ID", "Name", "Location", "Category", "Capacity", "Tags", "Description", "Contact"]
lsi_cols = ["LSI_ID", "Company", "Location", "Department", "Needs", "Tags", "Description", "Contact"]
listing_cols = ["Listing_ID", "Owner_Type", "Owner_ID", "Title", "Category", "Quantity", "Unit", "Price", "Tags", "Details", "Created_At"]

ssi_df = load_df(SSI_CSV, ssi_cols)
lsi_df = load_df(LSI_CSV, lsi_cols)
listings_df = load_df(LISTINGS_CSV, listing_cols)

# ---------------- Header Navigation ----------------
tabs = st.tabs(["🏠 Landing", "ℹ️ About Us", "👥 The Team", 
                "SSI Profile", "LSI Profile", "Listings", 
                "AI Matchmaking", "Search", "Export/Import"])

# ---------------- Pages ----------------
with tabs[0]:
    st.subheader("Welcome to IgniteX 🚀")
    st.write("Connecting small-scale automobile suppliers with large automobile industries using AI matchmaking.")
    if listings_df.empty:
        st.info("No listings yet. Add your first one!")
    else:
        for _, row in listings_df.sort_values("Created_At", ascending=False).head(5).iterrows():
            listing_card(row)

with tabs[1]:
    st.header("About Us")
    st.markdown("""
        <div class="card">
        <p>IgniteX is a business portal designed to bridge the gap between SSI suppliers and LSI industries in the automobile sector. 
        Our mission is to simplify collaboration, reduce acquisition costs, and accelerate innovation.</p>
        </div>
    """, unsafe_allow_html=True)

with tabs[2]:
    st.header("The Team")
    team_img = "https://i.postimg.cc/7hQH483k/woman-with-long-brown-hair-pink-shirt-90220-2940.avif"
    cols = st.columns(3)
    for i, name in enumerate(["Kaniska MT", "Teammate 2", "Teammate 3"]):
        with cols[i]:
            st.image(team_img, width=180)
            st.markdown(f"<h4 style='color:#FFFFFF;'>{name}</h4>", unsafe_allow_html=True)
            st.caption("IgniteX Team Member")

# Continue SSI, LSI, Listings, AI, Search, Export/Import tabs as in previous continuation...
with tabs[3]:  # SSI Profile
    st.header("Create / Update SSI Profile")
    with st.form("ssi_form"):
        ssi_id = st.text_input("SSI ID (unique)", placeholder="ssi-001")
        name = st.text_input("Business name")
        location = st.text_input("Location")
        category = st.text_input("Category")
        capacity = st.text_input("Capacity")
        tags = st.text_input("Tags")
        description = st.text_area("Description")
        contact = st.text_input("Contact")
        submit = st.form_submit_button("Save SSI profile")
        if submit:
            row = {"SSI_ID": ssi_id, "Name": name, "Location": location, "Category": category,
                   "Capacity": capacity, "Tags": tags, "Description": description, "Contact": contact}
            ssi_df = pd.concat([ssi_df, pd.DataFrame([row])], ignore_index=True)
            save_df(SSI_CSV, ssi_df)
            st.success(f"Saved SSI profile: {ssi_id}")
    st.dataframe(ssi_df, use_container_width=True)

with tabs[4]:  # LSI Profile
    st.header("Create / Update LSI Profile")
    with st.form("lsi_form"):
        lsi_id = st.text_input("LSI ID (unique)", placeholder="lsi-001")
        company = st.text_input("Company name")
        location = st.text_input("Location")
        dept = st.text_input("Department")
        needs = st.text_area("Needs")
        tags = st.text_input("Tags")
        description = st.text_area("Description")
        contact = st.text_input("Contact")
        submit = st.form_submit_button("Save LSI profile")
        if submit:
            row = {"LSI_ID": lsi_id, "Company": company, "Location": location, "Department": dept,
                   "Needs": needs, "Tags": tags, "Description": description, "Contact": contact}
            lsi_df = pd.concat([lsi_df, pd.DataFrame([row])], ignore_index=True)
            save_df(LSI_CSV, lsi_df)
            st.success(f"Saved LSI profile: {lsi_id}")
    st.dataframe(lsi_df, use_container_width=True)

with tabs[5]:  # Listings
    st.header("Add product/service listing")
    with st.form("listing_form"):
        owner_type = st.selectbox("Owner type", ["SSI", "LSI"])
        owner_id = st.text_input("Owner ID")
        title = st.text_input("Title")
        category = st.text_input("Category")
        qty = st.text_input("Quantity")
        unit = st.text_input("Unit")
        price = st.text_input("Price (optional)")
        tags = st.text_input("Tags")
        details = st.text_area("Details")
        submit = st.form_submit_button("Publish listing")
        if submit:
            listing_id = f"lst-{datetime.now().strftime('%Y%m%d%H%M%S')}"
            row = {
                "Listing_ID": listing_id, "Owner_Type": owner_type, "Owner_ID": owner_id,
                "Title": title, "Category": category, "Quantity": qty, "Unit": unit,
                "Price": price, "Tags": tags, "Details": details,
                "Created_At": datetime.now().isoformat(timespec="seconds")
            }
            listings_df = pd.concat([listings_df, pd.DataFrame([row])], ignore_index=True)
            save_df(LISTINGS_CSV, listings_df)
            st.success(f"Published listing: {listing_id}")

    st.markdown("#### Current listings")
    if listings_df.empty:
        st.info("No listings yet.")
    else:
        for _, row in listings_df.sort_values("Created_At", ascending=False).iterrows():
            listing_card(row)

with tabs[6]:  # AI Matchmaking
    st.header("AI Matchmaking – SSI ↔ LSI")
    if lsi_df.empty or ssi_df.empty:
        st.info("Create at least one LSI and one SSI profile.")
    else:
        q_series = lsi_df[["Needs", "Tags", "Description"]]
        matches = tfidf_match(q_series, ssi_df, ["Tags", "Description", "Category"], top_n=5)
        if matches.empty:
            st.info("No matches yet. Add more tags/descriptions.")
        else:
            rows = []
            for _, m in matches.iterrows():
                q = lsi_df.loc[m["query_index"]]
                c = ssi_df.loc[m["corpus_index"]]
                rows.append({
                    "LSI_ID": q["LSI_ID"], "Company": q["Company"],
                    "SSI_ID": c["SSI_ID"], "SSI_Name": c["Name"],
                    "Score": m["score"],
                    "SSI_Tags": c["Tags"], "SSI_Category": c["Category"], "SSI_Location": c["Location"]
                })
            rec_df = pd.DataFrame(rows).sort_values(["LSI_ID", "Score"], ascending=[True, False])
            st.dataframe(rec_df, use_container_width=True)

with tabs[7]:  # Search
    st.header("Search SSI, LSI, Listings")
    query = st.text_input("Search keywords", placeholder="e.g., fasteners, castings")
    if query:
        q = query.strip().lower()
        ssi_view = ssi_df[ssi_df.apply(lambda r: q in (" ".join(r.astype(str)).lower()), axis=1)]
        lsi_view = lsi_df[lsi_df.apply(lambda r: q in (" ".join(r.astype(str)).lower()), axis=1)]
        lst_view = listings_df[listings_df.apply(lambda r: q in (" ".join(r.astype(str)).lower()), axis=1)]

        st.markdown("#### SSI results")
        st.dataframe(ssi_view, use_container_width=True)

        st.markdown("#### LSI results")
        st.dataframe(lsi_view, use_container_width=True)

        st.markdown("#### Listing results")
        st.dataframe(lst_view, use_container_width=True)

with tabs[8]:  # Export / Import
    st.header("Export / Import Data")

    # Export buttons
    st.download_button("Download SSI profiles", ssi_df.to_csv(index=False), "ssi_profiles.csv")
    st.download_button("Download LSI profiles", lsi_df.to_csv(index=False), "lsi_profiles.csv")
    st.download_button("Download Listings", listings_df.to_csv(index=False), "listings.csv")

    # Import
    st.markdown("#### Import CSV files")
    ssi_file = st.file_uploader("Upload SSI CSV", type="csv")
    if ssi_file:
        ssi_df = pd.read_csv(ssi_file)
        save_df(SSI_CSV, ssi_df)
        st.success("SSI data imported.")

    lsi_file = st.file_uploader("Upload LSI CSV", type="csv")
    if lsi_file:
        lsi_df = pd.read_csv(lsi_file)
        save_df(LSI_CSV, lsi_df)
        st.success("LSI data imported.")

    lst_file = st.file_uploader("Upload Listings CSV", type="csv")
    if lst_file:
        listings_df = pd.read_csv(lst_file)
        save_df(LISTINGS_CSV, listings_df)
        st.success("Listings data imported.")
