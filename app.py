from asyncio import constants
from flask import Flask, render_template, request, redirect, url_for, session
import os
import re
import pymysql
import datetime

# Import classes from class diagram representation
from models import Products, questionnaire, Users, Riwayat


app = Flask(__name__)
app.secret_key = "glowme_skincare_recom_secret_key"

# Database configuration
DB_HOST = "localhost"
DB_USER = "root"
DB_PASSWORD = ""
DB_NAME = "glowme"

def get_db_connection():
    return pymysql.connect(
    host=DB_HOST,
    user=DB_USER,
    password=DB_PASSWORD,
    database=DB_NAME,
    cursorclass=pymysql.cursors.DictCursor,
    autocommit=True
)

# Define paths dynamically relative to the application file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "Google Collab", "dataset.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "Google Collab", "tfidf_vectorizer.pkl")
COSINE_SIM_PATH = os.path.join(BASE_DIR, "Google Collab", "cosine_similarity.pkl")
TFIDF_MATRIX_PATH = os.path.join(BASE_DIR, "Google Collab", "tfidf_matrix.pkl")


# Try loading the joblib models
df_dataset = None
tfidf_vectorizer = None
cosine_sim_matrix = None
tfidf_matrix = None

try:
    import joblib
    from sklearn.metrics.pairwise import cosine_similarity
    
    if os.path.exists(DATASET_PATH) and os.path.exists(VECTORIZER_PATH):
        df_dataset = joblib.load(DATASET_PATH)
        tfidf_vectorizer = joblib.load(VECTORIZER_PATH)
        if os.path.exists(COSINE_SIM_PATH):
            cosine_sim_matrix = joblib.load(COSINE_SIM_PATH)
        if os.path.exists(TFIDF_MATRIX_PATH):
            tfidf_matrix = joblib.load(TFIDF_MATRIX_PATH)

        print("Successfully loaded dataset and TF-IDF models from Google Collab!")
        print("Jumlah data:", len(df_dataset))
        print("Kolom dataset:", df_dataset.columns.tolist())
        if 'Nama Produk' in df_dataset.columns:
            print(df_dataset[['Nama Produk']].head(10))
    else:
        print("Model files not found! Checked paths:")
        print("Dataset:", DATASET_PATH)
        print("Vectorizer:", VECTORIZER_PATH)
except Exception as e:
    print("Error loading Google Collab models:", e)

# Helper function to clean prices from strings
def clean_price(price_val):
    try:
        if isinstance(price_val, (int, float)):
            return int(price_val)
        price_str = str(price_val).replace(".", "").replace(",", "").strip()
        nums = re.findall(r'\d+', price_str)
        if nums:
            if len(nums) >= 2:
                return (int(nums[0]) + int(nums[1])) // 2
            return int(nums[0])
    except:
        pass
    return 50000

# Fallback recommendation generator if files are missing
def get_fallback_recommendation(produk, skin, concern, budget):
    brand_prefix = ""
    if budget == "Terjangkau":
        brand_prefix = "Emina" if skin == "Normal" else "Wardah"
        if concern == "Jerawat":
            brand_prefix = "Acnes"
    elif budget == "Sedang":
        brand_prefix = "Somethinc" if skin == "Berminyak" else "Cosrx"
    else: # Premium
        brand_prefix = "Skintific" if concern == "Kulit Sensitif" else "La Roche-Posay"
        if concern == "Penuaan Dini":
            brand_prefix = "Sulwhasoo"

    if produk == "Serum" or produk == "Moisturizer":
        if concern == "Jerawat":
            return f"{brand_prefix} Salicylic Acid Acne Gel", "Salicylic Acid, Centella", "Membantu menenangkan kulit berjerawat dan mengurangi kemerahan."
        elif concern == "Kulit Kusam":
            return f"{brand_prefix} Brightening Glow Gel", "Niacinamide, Vitamin C", "Mencerahkan noda hitam dan meratakan warna kulit."
        else:
            return f"{brand_prefix} Barrier Soothing Gel", "Ceramides, Hyaluronic Acid", "Sangat lembut dan menjaga kelembaban kulit sensitif."
    elif produk == "Sunscreen":
        return f"{brand_prefix} Sunscreen SPF 50+", "UV Filters, Niacinamide", "Perlindungan UV maksimal untuk menutrisi kulit wajah."
    elif produk == "Toner":
        return f"{brand_prefix} Hydrating Toner", "Hyaluronic Acid, Centella", "Memberikan hidrasi cepat setelah mencuci wajah."
    else: # Facial Wash
        return f"{brand_prefix} Gentle Facial Wash", "Amino Acids, Glycerin", "Membersihkan kotoran secara mendalam tanpa rasa ketarik."

# Recommendation query engine (uses TF-IDF Cosine Similarity on Google Collab dataset)
def get_recommendation(produk, skin, concern, budget, target_product_name=None):
    global df_dataset, tfidf_vectorizer
    
    if df_dataset is None or tfidf_vectorizer is None:
        return get_fallback_recommendation(produk, skin, concern, budget)
        
    try:
        from sklearn.metrics.pairwise import cosine_similarity
        
        # If a specific recommended product is already stored/known, try matching it directly from dataset
        if target_product_name:
            target_norm = target_product_name.strip().lower()
            for idx, row in df_dataset.iterrows():
                clean_name = str(row['Nama Produk']).replace('\ufffd', '').strip()
                full_name = f"{row['Brand']} {row['Nama Produk']}"
                clean_full = f"{row['Brand']} {clean_name}"
                if (full_name.strip().lower() == target_norm or 
                    clean_full.strip().lower() == target_norm or 
                    row['Nama Produk'].strip().lower() in target_norm or 
                    clean_name.lower() in target_norm or 
                    target_norm in full_name.strip().lower() or 
                    target_norm in clean_full.strip().lower()):
                    ingredients = row["Kandungan Utama"]
                    price = clean_price(row["Harga"])
                    reason = f"Produk ini direkomendasikan karena mengandung {ingredients} yang cocok untuk tipe kulit {skin} dengan concern {concern}. Kisaran harga: Rp {price:,}."
                    return clean_full, ingredients, reason

        # 1. Map input variables to match dataset keywords and feature tokens
        cat_norm = "facewash" if produk.lower() in ["facial wash", "facewash", "cleanser"] else produk.lower()
        cat_token = f"category_{cat_norm}"
        
        skin_norm = skin.lower().strip() if skin else "normal"
        skin_token = f"skin_{skin_norm}"
        
        b_lower = str(budget).lower() if budget else ""
        if "bawah" in b_lower or "<" in b_lower or ("50.000" in b_lower and "100" not in b_lower):
            price_token = "price_low"
        elif "100.000 ke atas" in b_lower or ">" in b_lower or ("100" in b_lower and "50" not in b_lower):
            price_token = "price_high"
        else:
            price_token = "price_mid"
            
        c_lower = str(concern).lower() if concern else ""
        concern_tokens = []
        if "berjerawat" in c_lower or "minyak" in c_lower or "pori" in c_lower or "komedo" in c_lower:
            concern_tokens = [
                "concern_jerawat",
                "concern_jerawat_mengontrol_minyak",
                "concern_mengontrol_minyak",
                "concern_menenangkan_jerawat",
                "concern_mengatasi_jerawat_regenerasi_kulit",
                "concern_mengurangi_minyak_mengurangi_jerawat",
                "concern_melembabkan_mengontrol_minyak"
            ]
        elif "mengelupas" in c_lower or "kasar" in c_lower or "sisik" in c_lower or "kusam" in c_lower:
            concern_tokens = [
                "concern_melembabkan",
                "concern_melembabkan_mencerahkan",
                "concern_melembabkan_menenangkan",
                "concern_mencerahkan",
                "concern_mencerahkan_melembabkan"
            ]
        elif "skin barrier" in c_lower or "tidak ada masalah" in c_lower:
            concern_tokens = [
                "concern_skin_barrier",
                "concern_skin_barrier_melembabkan",
                "concern_memperkuat_skin_barrier",
                "concern_melembabkan_memperkuat_skin_barrier",
                "concern_melembabkan_menjaga_skin_barrier",
                "concern_melembabkan_skin_barrier",
                "concern_melembabkan",
                "concern_mencerahkan",
                "concern_mencerahkan_melembabkan"
            ]
        else:
            concern_tokens = [f"concern_{c_lower.replace(' ', '_')}"]
            
        # Build query tokens matching the Collab feature column structure
        tokens = [cat_token, skin_token, price_token] + concern_tokens
        query_string = " ".join(tokens)
        
        # 2. Filter dataset by requested category first to prevent cross-category recommendations
        df_filtered = df_dataset[df_dataset['Kategori'].str.lower() == cat_norm].copy()
        if df_filtered.empty:
            df_filtered = df_dataset.copy()
            
        # 3. Calculate similarity score
        features_col = 'feature' if 'feature' in df_filtered.columns else ('fitur' if 'fitur' in df_filtered.columns else 'features')
        
        query_vector = tfidf_vectorizer.transform([query_string])
        dataset_vectors = tfidf_vectorizer.transform(df_filtered[features_col])
        sims = cosine_similarity(query_vector, dataset_vectors).flatten()
        
        sorted_indices = sims.argsort()[::-1]
        
        # 4. Find best match matching price category and TF-IDF score
        best_match = None
        for idx in sorted_indices:
            row = df_filtered.iloc[idx]
            row_pcat = str(row.get('Price Category', '')).lower()
            if row_pcat == price_token:
                best_match = row
                break
                
        if best_match is None:
            best_match = df_filtered.iloc[sorted_indices[0]]
            
        clean_name = str(best_match['Nama Produk']).replace('\ufffd', '').strip()
        full_name = f"{best_match['Brand']} {clean_name}"
        ingredients = best_match["Kandungan Utama"]
        price = clean_price(best_match['Harga'])
        reason = f"Produk ini direkomendasikan karena mengandung {ingredients} yang cocok untuk tipe kulit {skin} dengan concern {concern}. Kisaran harga: Rp {price:,}."
        
        return full_name, ingredients, reason
    except Exception as e:
        print("Error during recommendation search:", e)
        simple_budget = "Sedang"
        if budget and "50" in str(budget) and "100" not in str(budget):
            simple_budget = "Terjangkau"
        elif budget and "100" in str(budget):
            simple_budget = "Premium"
        return get_fallback_recommendation(produk, skin, concern, simple_budget)

# Context processor to expose get_product_image globally in templates
@app.context_processor
def utility_processor():
    def get_product_image(full_name):
        if not full_name or not isinstance(full_name, str):
            return "default.png"
            
        static_images_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "images", "produk")
        
        # 1. Match with dataset
        if df_dataset is not None:
            for idx, row in df_dataset.iterrows():
                row_full_name = f"{row['Brand']} {row['Nama Produk']}"
                clean_name = str(row['Nama Produk']).replace('\ufffd', '').strip()
                clean_full = f"{row['Brand']} {clean_name}"
                
                if row_full_name.strip().lower() == full_name.strip().lower() or clean_full.strip().lower() == full_name.strip().lower():
                    filename = f"{clean_name}.jpg"
                    full_path = os.path.join(static_images_dir, filename)
                    if os.path.exists(full_path):
                        return filename
                        
                    # Fallback to normalized matching
                    try:
                        if os.path.exists(static_images_dir):
                            files = os.listdir(static_images_dir)
                            norm_name = "".join(c for c in clean_name if c.isalnum()).lower()
                            for f in files:
                                f_clean = f.replace('\ufffd', '')
                                f_norm = "".join(c for c in f_clean if c.isalnum()).lower().replace("jpg", "").replace("png", "").replace("jpeg", "")
                                if norm_name == f_norm or norm_name in f_norm or f_norm in norm_name:
                                    return f
                    except Exception as e:
                        print("Error resolving image filename:", e)

        # 2. Match with filenames directly in static/images/produk (handles fallback/old recommendation names)
        try:
            if os.path.exists(static_images_dir):
                files = os.listdir(static_images_dir)
                norm_full = "".join(c for c in full_name if c.isalnum()).lower()
                for f in files:
                    f_clean = f.replace('\ufffd', '')
                    f_norm = "".join(c for c in f_clean if c.isalnum()).lower().replace("jpg", "").replace("png", "").replace("jpeg", "")
                    if norm_full == f_norm or norm_full in f_norm or f_norm in norm_full:
                        return f
                    
                    # Word-based overlap matching (if at least 2 words match)
                    words_full = set(w for w in re.findall(r'\w+', full_name.lower()) if len(w) > 2)
                    words_file = set(w for w in re.findall(r'\w+', f.lower()) if len(w) > 2)
                    if len(words_full.intersection(words_file)) >= 2:
                        return f
        except Exception as e:
            print("Error resolving fallback filename:", e)
            
        return "default.png"
    return dict(get_product_image=get_product_image)

# ========================
# DASHBOARD
# ========================
@app.route("/")
def home():
    return render_template("index.html")

# ========================
# STEP 1
# ========================
@app.route("/kuesioner", methods=["GET", "POST"])
def kuesioner():
    if request.method == "POST":

        nama = request.form.get("nama")
        usia = int(request.form.get("usia"))
        produk = request.form.get("produk")

        conn = get_db_connection()
        cursor = conn.cursor()

        # Cek apakah user sudah pernah ada
        cursor.execute(
            "SELECT id FROM users WHERE nama=%s AND usia=%s",
            (nama, usia)
        )

        user = cursor.fetchone()

        if user:
            user_id = user["id"]
        else:
            cursor.execute(
                "INSERT INTO users (nama, usia) VALUES (%s, %s)",
                (nama, usia)
            )
            conn.commit()
            user_id = cursor.lastrowid

        cursor.close()
        conn.close()

        # Simpan ke session
        session["user_id"] = user_id

        session["kuesioner_data"] = {
            "nama": nama,
            "usia": usia,
            "produk": produk
        }

        return redirect(url_for("kuesioner2"))

    return render_template("kuesioner.html")
# ========================
# STEP 2
# ========================
@app.route("/kuesioner2", methods=["GET", "POST"])
def kuesioner2():
    if "kuesioner_data" not in session:
        return redirect(url_for("kuesioner"))
    if request.method == "POST":
        session["kuesioner_data"]["skin"] = request.form.get("skin")
        session.modified = True
        return redirect(url_for("kuesioner3"))
    return render_template("kuesioner2.html")

# ========================
# STEP 3
# ========================
@app.route("/kuesioner3", methods=["GET", "POST"])
def kuesioner3():
    if "kuesioner_data" not in session:
        return redirect(url_for("kuesioner"))
    if request.method == "POST":
        session["kuesioner_data"]["concern"] = request.form.get("concern")
        session.modified = True
        return redirect(url_for("kuesioner4"))
    return render_template("kuesioner3.html")

# ========================
# STEP 4
# ========================
@app.route("/kuesioner4", methods=["GET", "POST"])
def kuesioner4():
    if "kuesioner_data" not in session:
        return redirect(url_for("kuesioner"))
    if request.method == "POST":
        session["kuesioner_data"]["budget"] = request.form.get("budget")
        session.modified = True
        return redirect(url_for("kuesioner5"))
    return render_template("kuesioner4.html")

# ========================
# STEP 5 (REKOMENDASI)
# ========================
@app.route("/kuesioner5", methods=["GET", "POST"])
def kuesioner5():
    if "kuesioner_data" not in session or "budget" not in session["kuesioner_data"]:
        return redirect(url_for("kuesioner"))

    data = session["kuesioner_data"]
    rec_product, rec_ingredients, rec_reason = get_recommendation(
        data["produk"], data["skin"], data["concern"], data["budget"]
    )

    if request.method == "POST":
        # Save to MySQL Database
        try:
            conn = get_db_connection()
            cursor = conn.cursor()
            tanggal = datetime.datetime.now().strftime("%d %B %Y")
            # ==========================
            # Simpan ke questionnaire
            # ==========================
            cursor.execute(
            """
            INSERT INTO questionnaire
            (user_id, nama, usia, produk, skin, concern, budget)
            VALUES (%s,%s,%s,%s,%s,%s,%s)
            """,
            (
                session["user_id"],
                data["nama"],
                data["usia"],
                data["produk"],
                data["skin"],
                data["concern"],
                data["budget"]
            )
            )

            # ==========================
            # Simpan ke riwayat
            # ==========================
            cursor.execute(
            """
            INSERT INTO riwayat
            (user_id, nama, usia, produk, skin, concern, budget, rekomendasi, tanggal)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
            """,
            (
                session["user_id"],
                data["nama"],
                data["usia"],
                data["produk"],
                data["skin"],
                data["concern"],
                data["budget"],
                rec_product,
                tanggal
            )
            )
            conn.commit()
            conn.close()
        except Exception as e:
            print("Error saving to database:", e)
        
        session.pop("kuesioner_data", None)
        session.modified = True
        return redirect(url_for("riwayat"))

    return render_template(
        "kuesioner5.html",
        nama=data["nama"],
        usia=data["usia"],
        skin=data["skin"],
        produk=data["produk"],
        concern=data["concern"],
        budget=data["budget"],
        rec_product=rec_product,
        rec_ingredients=rec_ingredients,
        rec_reason=rec_reason
    )

# ========================
# RIWAYAT
# ========================
@app.route("/riwayat")
def riwayat():
    page = request.args.get('page', 1, type=int)
    if page < 1:
        page = 1
    per_page = 10
    offset = (page - 1) * per_page

    history = []
    total_pages = 1
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        
        # Hitung total data untuk pagination
        cursor.execute("SELECT COUNT(*) as count FROM riwayat")
        total_count = cursor.fetchone()['count']
        total_pages = (total_count + per_page - 1) // per_page if total_count > 0 else 1

        # Ambil data dengan LIMIT dan OFFSET
        cursor.execute(
            "SELECT nama, usia, produk, skin, concern, budget, rekomendasi FROM riwayat ORDER BY id DESC LIMIT %s OFFSET %s",
            (per_page, offset)
        )
        rows = cursor.fetchall()
        cursor.close()
        conn.close()
        
        for r in rows:
            history.append({
                "nama": r["nama"],
                "usia": r["usia"],
                "produk": r["produk"],
                "skin": r["skin"],
                "concern": r["concern"],
                "budget": r["budget"],
                "rekomendasi": r["rekomendasi"]
            })
    except Exception as e:
        print("Error fetching from database:", e)

    return render_template("riwayat.html", history=history, page=page, total_pages=total_pages)


# ========================
# PRINT RIWAYAT BY NAME
# ========================
@app.route("/cetak-riwayat/<nama>")
@app.route("/cetak-riwayat/<nama>/<int:usia>")
def cetak_riwayat(nama, usia=None):
    history = []
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        if usia is not None:
            cursor.execute(
                "SELECT nama, usia, produk, skin, concern, budget, rekomendasi, tanggal FROM riwayat WHERE nama=%s AND usia=%s ORDER BY id DESC",
                (nama, usia)
            )
        else:
            cursor.execute(
                "SELECT nama, usia, produk, skin, concern, budget, rekomendasi, tanggal FROM riwayat WHERE nama=%s ORDER BY id DESC",
                (nama,)
            )
        rows = cursor.fetchall()
        cursor.close()
        conn.close()
        
        for r in rows:
            # Reconstruct ingredients and reason using get_recommendation to populate the detailed printable cards
            rec_product, rec_ingredients, rec_reason = get_recommendation(
                r["produk"], r["skin"], r["concern"], r["budget"], target_product_name=r["rekomendasi"]
            )
            history.append({
                "nama": r["nama"],
                "usia": r["usia"],
                "produk": r["produk"],
                "skin": r["skin"],
                "concern": r["concern"],
                "budget": r["budget"],
                "rekomendasi": r["rekomendasi"] if r["rekomendasi"] else rec_product,
                "ingredients": rec_ingredients,
                "reason": rec_reason,
                "tanggal": r["tanggal"] if "tanggal" in r and r["tanggal"] else ""
            })
    except Exception as e:
        print("Error fetching print history from database:", e)

    if not history:
        return redirect(url_for("riwayat"))

    # Extract the user profile from the most recent result (first in list)
    user_info = {
        "nama": history[0]["nama"],
        "usia": history[0]["usia"]
    }

    # Format download date and current year on the backend side
    tanggal_unduh = datetime.datetime.now().strftime("%d %B %Y")
    tahun_sekarang = datetime.datetime.now().year

    return render_template(
        "cetak_riwayat.html", 
        user_info=user_info, 
        history=history, 
        tanggal_unduh=tanggal_unduh, 
        tahun_sekarang=tahun_sekarang
    )


# ========================
# NAVBAR PAGES
# ========================
@app.route("/tentang")
def tentang():
    return render_template("tentang.html")

@app.route("/cara-kerja")
def cara_kerja():
    return render_template("cara_kerja.html")

@app.route("/kontak")
def kontak():
    return render_template("kontak.html")

# Low Fidelity Prototype Route
from flask import send_from_directory
@app.route("/low-fidelity/<path:filename>")
def low_fidelity_static(filename):
    return send_from_directory(os.path.join(BASE_DIR, "low_fidelity"), filename)


if __name__ == "__main__":
    app.run(debug=True)