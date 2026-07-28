import random
import numpy as np
import pickle
import json
import os
import sqlite3
import re
import requests
import threading
from flask import Flask, render_template, request, redirect, url_for, session, jsonify
import nltk
from keras.models import load_model
from nltk.stem import WordNetLemmatizer
from werkzeug.security import generate_password_hash, check_password_hash
from bs4 import BeautifulSoup

# Initialize lemmatizer
lemmatizer = WordNetLemmatizer()

# Global variables for chatbot resources
model = None
intents = None
words = None
classes = None
is_training = False  # Track background training status

# Load trained model and resources
def load_resources():
    global model, intents, words, classes
    try:
        model = load_model("chatbots_model2.h5")
        intents = json.loads(open("intents.json").read())
        words = pickle.load(open("words2.pkl", "rb"))
        classes = pickle.load(open("classes2.pkl", "rb"))
        print("Resources loaded successfully.")
    except Exception as e:
        print(f"Error loading files: {e}")
        # We don't exit immediately in case we want to retrain via the app
        if not os.path.exists("intents.json"):
            exit(1)

load_resources()

# Initialize Flask app
app = Flask(__name__)
app.secret_key = "advanced_university_chatbot_secret_key_99"

# Helper functions for Database
def check_db_user(username, password):
    try:
        conn = sqlite3.connect("database.db")
        cursor = conn.cursor()
        cursor.execute("SELECT password FROM users WHERE username = ?", (username,))
        row = cursor.fetchone()
        conn.close()
        if row:
            return check_password_hash(row[0], password)
    except Exception as e:
        print(f"Database error: {e}")
    return False

def add_db_user(username, password):
    try:
        conn = sqlite3.connect("database.db")
        cursor = conn.cursor()
        hashed_password = generate_password_hash(password, method="pbkdf2:sha256")
        cursor.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, hashed_password))
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        return False
    except Exception as e:
        print(f"Database error: {e}")
        return False

UNIVERSITY_GLOSSARY = {
    "cse": "CSE stands for Computer Science and Engineering. It is an academic program that integrates fields of computer science and computer engineering.",
    "ece": "ECE stands for Electronics and Communication Engineering. It involves researching, designing, developing, and testing electronic equipment used in various systems.",
    "it": "IT stands for Information Technology. It refers to the use of computers, storage, networking, and other physical devices to manage data.",
    "me": "ME stands for Mechanical Engineering. It is the branch of engineering that deals with the design, construction, and use of machinery.",
    "ce": "CE typically stands for Civil Engineering or Computer Engineering, depending on the context.",
    "ee": "EE stands for Electrical Engineering. It is concerned with the study, design, and application of equipment, devices, and systems which use electricity, electronics, and electromagnetism.",
    "bca": "BCA stands for Bachelor of Computer Applications. It is a three-year undergraduate course in computer applications.",
    "mca": "MCA stands for Master of Computer Applications. It is a postgraduate course in computer applications.",
    "btech": "BTech stands for Bachelor of Technology. It is an undergraduate academic degree conferred after completion of a three or four-year program of studies.",
    "mtech": "MTech stands for Master of Technology. It is a postgraduate engineering degree program.",
    "mba": "MBA stands for Master of Business Administration. It is a postgraduate degree program focused on business administration and management.",
    "cgpa": "CGPA stands for Cumulative Grade Point Average. It is an educational grading system used to measure the overall academic performance of a student.",
    "gpa": "GPA stands for Grade Point Average. It is a number that indicates how high you scored in your courses on average.",
    "hod": "HOD stands for Head of Department. They are responsible for leading and managing their academic department.",
    "lms": "LMS stands for Learning Management System. It is a software application for the administration, documentation, tracking, reporting, automation, and delivery of educational courses.",
    "nlp": "NLP stands for Natural Language Processing. It is a subfield of computer science and artificial intelligence concerned with the interactions between computers and human languages.",
    "nltk": "NLTK stands for Natural Language Toolkit. It is a suite of libraries and programs for symbolic and statistical natural language processing for the English language written in Python."
}

def check_glossary(query):
    query_lower = query.lower()
    for acronym, definition in UNIVERSITY_GLOSSARY.items():
        pattern = r'\b' + re.escape(acronym) + r'\b'
        if re.search(pattern, query_lower):
            if acronym in ["it", "me", "ce"]:
                has_uppercase = acronym.upper() in query
                has_specific_indicator = any(ind in query_lower for ind in ["full form", "stands for", "definition of"])
                if not (has_uppercase or has_specific_indicator):
                    continue
            if any(indicator in query_lower for indicator in ["full form", "stands for", "mean", "what is", "define", "definition"]):
                return definition
    return None

def is_query_out_of_vocabulary(sentence, vocabulary):
    if not vocabulary:
        return True
    stopwords = {"what", "is", "the", "a", "an", "of", "for", "do", "you", "me", "about", 
                 "how", "when", "where", "are", "can", "please", "my", "your", "in", "on", 
                 "at", "to", "with", "from", "by", "about", "query", "question", "info", 
                 "information", "i", "need", "have", "tell", "show", "give", "get", "explain", "find", "search"}
    try:
        words_in_sentence = nltk.word_tokenize(sentence.lower())
        content_words = [lemmatizer.lemmatize(w) for w in words_in_sentence if w.isalnum() and w not in stopwords]
        if not content_words:
            return True
        for cw in content_words:
            if cw in vocabulary:
                return False
        return True
    except Exception as e:
        print(f"Error checking out of vocab: {e}")
        return True

# Custom Spell Corrector
def correct_spelling(sentence, vocabulary):
    if not vocabulary:
        return sentence
    try:
        # Tokenize sentence
        sentence_words = nltk.word_tokenize(sentence)
        corrected_words = []
        for word in sentence_words:
            # Skip all-uppercase words (acronyms like CSE, ECE, IT)
            if word.isupper() and len(word) >= 2:
                corrected_words.append(word)
                continue
                
            word_lower = word.lower()
            # If word is punctuation, number, short, or already in vocabulary, keep it
            if word_lower in vocabulary or not word.isalnum() or len(word) < 3:
                corrected_words.append(word)
                continue
            
            # Find closest word in vocabulary using Levenshtein distance
            best_match = None
            min_dist = 999
            for vocab_word in vocabulary:
                # Optimize: only check words with length difference <= 2
                if abs(len(vocab_word) - len(word_lower)) <= 2:
                    dist = nltk.edit_distance(word_lower, vocab_word)
                    if dist < min_dist:
                        min_dist = dist
                        best_match = vocab_word
            
            # Allow max 1 edit for words of length <= 4, and max 2 edits for longer words
            max_allowed = 1 if len(word_lower) <= 4 else 2
            
            # Correct if distance is small
            if min_dist <= max_allowed and best_match:
                corrected_words.append(best_match)
            else:
                corrected_words.append(word)
        return " ".join(corrected_words)
    except Exception as e:
        print(f"Error correcting spelling: {e}")
        return sentence

# Web Fallback Retriever (DuckDuckGo + Wikipedia)
def search_web(query):
    # 1. Try General Web Search via DuckDuckGo HTML first
    try:
        search_url = "https://html.duckduckgo.com/html/"
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"}
        r = requests.get(search_url, params={"q": query}, headers=headers, timeout=5)
        if r.status_code == 200:
            soup = BeautifulSoup(r.text, 'html.parser')
            snippets = soup.find_all('a', class_='result__snippet')
            if snippets:
                first_snippet = snippets[0].text.strip()
                if len(first_snippet) > 30:
                    return first_snippet
    except Exception as e:
        print(f"Error searching Web (DDG): {e}")

    # 2. Fallback to Wikipedia API if general web search fails
    try:
        search_url = "https://en.wikipedia.org/w/api.php"
        search_params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json"
        }
        headers = {"User-Agent": "UniversityChatbot/1.0 (contact: admin@university.edu)"}
        r = requests.get(search_url, params=search_params, headers=headers, timeout=5)
        if r.status_code == 200:
            data = r.json()
            search_results = data.get("query", {}).get("search", [])
            if search_results:
                first_result = search_results[0]
                title = first_result["title"]
                snippet = first_result["snippet"]
                clean_snippet = re.sub('<[^<]+?>', '', snippet)
                
                # Fetch intro extract
                intro_params = {
                    "action": "query",
                    "prop": "extracts",
                    "exintro": "",
                    "explaintext": "",
                    "titles": title,
                    "format": "json"
                }
                r2 = requests.get(search_url, params=intro_params, headers=headers, timeout=5)
                if r2.status_code == 200:
                    data2 = r2.json()
                    pages = data2.get("query", {}).get("pages", {})
                    for page_id, page_data in pages.items():
                        extract = page_data.get("extract", "")
                        if extract:
                            sentences = extract.split(". ")
                            summary = ". ".join(sentences[:3])
                            if len(summary) > 30:
                                return f"{summary}."
                
                return f"{clean_snippet}..."
    except Exception as e:
        print(f"Error searching Wikipedia: {e}")
    return None

# Background Retraining Task
def perform_retrain():
    global is_training
    is_training = True
    try:
        import subprocess
        print("Starting training process...")
        result = subprocess.run(["python", "train.py"], capture_output=True, text=True)
        if result.returncode == 0:
            print("Training finished successfully. Reloading resources...")
            load_resources()
        else:
            print(f"Training failed with error: {result.stderr}")
    except Exception as e:
        print(f"Exception during training execution: {e}")
    finally:
        is_training = False

# Routes for navigation
@app.route("/")
def home():
    return render_template("home.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if "username" in session:
        return redirect(url_for("chat"))
        
    error = None
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        
        if check_db_user(username, password):
            try:
                conn = sqlite3.connect("database.db")
                cursor = conn.cursor()
                cursor.execute("SELECT status FROM users WHERE username = ?", (username,))
                row = cursor.fetchone()
                conn.close()
                status = row[0] if row else "active"
            except Exception as e:
                print(f"Database error: {e}")
                status = "active"
                
            if status == "held":
                error = "your account is on hold pls contact admin"
            else:
                session["username"] = username
                session["last_intent"] = None  # Clear context on login
                return redirect(url_for("chat"))
        else:
            error = "Incorrect username or password."
            
    return render_template("login.html", error=error)

@app.route("/signup", methods=["GET", "POST"])
def signup():
    if "username" in session:
        return redirect(url_for("chat"))
        
    error = None
    success = None
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        confirm_password = request.form.get("confirm_password")
        
        if not username or not password:
            error = "All fields are required."
        elif password != confirm_password:
            error = "Passwords do not match."
        elif len(password) < 4:
            error = "Password must be at least 4 characters long."
        else:
            if add_db_user(username, password):
                success = "Registration successful! You can now log in."
            else:
                error = "Username already exists."
                
    return render_template("signup.html", error=error, success=success)

@app.route("/logout")
def logout():
    session.pop("username", None)
    session.pop("last_intent", None)
    return redirect(url_for("home"))

@app.route("/chat")
def chat():
    if "username" not in session:
        return redirect(url_for("login"))
    return render_template("chat.html", username=session["username"])

@app.route("/admin", methods=["GET", "POST"])
def admin_login():
    if session.get("username") == "admin":
        return redirect(url_for("admin_dashboard"))
        
    error = None
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")
        
        if username == "admin" and check_db_user(username, password):
            session["username"] = "admin"
            session["last_intent"] = None
            return redirect(url_for("admin_dashboard"))
        else:
            error = "Invalid admin credentials."
            
    return render_template("admin_login.html", error=error)

@app.route("/admin/dashboard")
def admin_dashboard():
    # Only allow the user 'admin' to view this dashboard
    if session.get("username") != "admin":
        return redirect(url_for("admin_login"))
        
    try:
        conn = sqlite3.connect("database.db")
        cursor = conn.cursor()
        
        # Self-healing: Clean legacy invalid/garbage test leads
        cursor.execute("DELETE FROM callback_requests WHERE name LIKE '%?%' OR name LIKE '%fee%' OR name LIKE '%apply%' OR phone LIKE '%apply%' OR email LIKE '%available%' OR email LIKE '%document%'")
        conn.commit()
        
        # Get all callback requests
        cursor.execute("SELECT name, phone, email, course, timestamp FROM callback_requests ORDER BY id DESC")
        requests = cursor.fetchall()
        
        # Get top desired course
        cursor.execute("SELECT course, COUNT(course) as cnt FROM callback_requests GROUP BY course ORDER BY cnt DESC LIMIT 1")
        top_course_row = cursor.fetchone()
        top_course = top_course_row[0] if top_course_row else "None"
        
        # Get latest request timestamp
        cursor.execute("SELECT timestamp FROM callback_requests ORDER BY id DESC LIMIT 1")
        latest_row = cursor.fetchone()
        latest_request = latest_row[0] if latest_row else None
        
        # Query course distribution counts for Chart.js
        cursor.execute("SELECT course, COUNT(*) FROM callback_requests GROUP BY course")
        course_counts = dict(cursor.fetchall())
        courses_labels = ["CSE", "ECE", "IT", "MCA", "MBA"]
        courses_data = [course_counts.get(c, 0) for c in courses_labels]
        
        # Query lead timeline count for past 7 days
        cursor.execute("SELECT DATE(timestamp) as day, COUNT(*) FROM callback_requests GROUP BY day ORDER BY day DESC LIMIT 7")
        timeline_rows = cursor.fetchall()
        timeline_rows.reverse()
        timeline_labels = [row[0] for row in timeline_rows]
        timeline_data = [row[1] for row in timeline_rows]
        
        # Get all registered users
        cursor.execute("SELECT id, username, status FROM users ORDER BY id ASC")
        users_rows = cursor.fetchall()
        users = [{"id": r[0], "username": r[1], "status": r[2] if r[2] else "active"} for r in users_rows]
        
        conn.close()
    except Exception as e:
        print(f"Error loading admin dashboard stats: {e}")
        requests = []
        top_course = "None"
        latest_request = None
        courses_labels = ["CSE", "ECE", "IT", "MCA", "MBA"]
        courses_data = [0, 0, 0, 0, 0]
        timeline_labels = []
        timeline_data = []
        users = []
        
    return render_template(
        "admin_dashboard.html", 
        requests=requests, 
        top_course=top_course, 
        latest_request=latest_request,
        courses_labels=courses_labels,
        courses_data=courses_data,
        timeline_labels=timeline_labels,
        timeline_data=timeline_data,
        users=users
    )

# API for Admin: List all registered users
@app.route("/api/admin/users", methods=["GET"])
def api_admin_list_users():
    if session.get("username") != "admin":
        return jsonify({"status": "error", "message": "Unauthorized"}), 401
    try:
        conn = sqlite3.connect("database.db")
        cursor = conn.cursor()
        cursor.execute("SELECT id, username, status FROM users ORDER BY id ASC")
        rows = cursor.fetchall()
        conn.close()
        users_list = [{"id": r[0], "username": r[1], "status": r[2] if r[2] else "active"} for r in rows]
        return jsonify({"status": "success", "users": users_list})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# API for Admin: Create user
@app.route("/api/admin/users/create", methods=["POST"])
def api_admin_create_user():
    if session.get("username") != "admin":
        return jsonify({"status": "error", "message": "Unauthorized"}), 401
    
    data = request.get_json() or {}
    username = data.get("username", "").strip()
    password = data.get("password", "").strip()
    
    if not username or not password:
        return jsonify({"status": "error", "message": "Username and password are required."}), 400
        
    try:
        conn = sqlite3.connect("database.db")
        cursor = conn.cursor()
        # Check if username already exists
        cursor.execute("SELECT id FROM users WHERE username = ?", (username,))
        if cursor.fetchone():
            conn.close()
            return jsonify({"status": "error", "message": "Username already exists."}), 400
            
        hashed_password = generate_password_hash(password, method="pbkdf2:sha256")
        cursor.execute("INSERT INTO users (username, password) VALUES (?, ?)", (username, hashed_password))
        conn.commit()
        conn.close()
        return jsonify({"status": "success", "message": "User created successfully."})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# API for Admin: Update user
@app.route("/api/admin/users/update", methods=["POST"])
def api_admin_update_user():
    if session.get("username") != "admin":
        return jsonify({"status": "error", "message": "Unauthorized"}), 401
        
    data = request.get_json() or {}
    user_id = data.get("id")
    new_username = data.get("username", "").strip()
    new_password = data.get("password", "").strip()
    
    if not user_id or not new_username:
        return jsonify({"status": "error", "message": "User ID and username are required."}), 400
        
    try:
        conn = sqlite3.connect("database.db")
        cursor = conn.cursor()
        
        # Check if username is taken by another user
        cursor.execute("SELECT id FROM users WHERE username = ? AND id != ?", (new_username, user_id))
        if cursor.fetchone():
            conn.close()
            return jsonify({"status": "error", "message": "Username is already taken by another user."}), 400
            
        if new_password:
            hashed_password = generate_password_hash(new_password, method="pbkdf2:sha256")
            cursor.execute("UPDATE users SET username = ?, password = ? WHERE id = ?", (new_username, hashed_password, user_id))
        else:
            cursor.execute("UPDATE users SET username = ? WHERE id = ?", (new_username, user_id))
            
        conn.commit()
        conn.close()
        return jsonify({"status": "success", "message": "User updated successfully."})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# API for Admin: Delete user
@app.route("/api/admin/users/delete", methods=["POST"])
def api_admin_delete_user():
    if session.get("username") != "admin":
        return jsonify({"status": "error", "message": "Unauthorized"}), 401
        
    data = request.get_json() or {}
    user_id = data.get("id")
    
    if not user_id:
        return jsonify({"status": "error", "message": "User ID is required."}), 400
        
    try:
        conn = sqlite3.connect("database.db")
        cursor = conn.cursor()
        
        # Get username to prevent deleting the current admin user
        cursor.execute("SELECT username FROM users WHERE id = ?", (user_id,))
        row = cursor.fetchone()
        if not row:
            conn.close()
            return jsonify({"status": "error", "message": "User not found."}), 404
            
        if row[0] == "admin":
            conn.close()
            return jsonify({"status": "error", "message": "Cannot delete default admin account."}), 400
            
        cursor.execute("DELETE FROM users WHERE id = ?", (user_id,))
        conn.commit()
        conn.close()
        return jsonify({"status": "success", "message": "User deleted successfully."})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# API for Admin: Toggle user hold status
@app.route("/api/admin/users/toggle_hold", methods=["POST"])
def api_admin_toggle_hold():
    if session.get("username") != "admin":
        return jsonify({"status": "error", "message": "Unauthorized"}), 401
        
    data = request.get_json() or {}
    user_id = data.get("id")
    
    if not user_id:
        return jsonify({"status": "error", "message": "User ID is required."}), 400
        
    try:
        conn = sqlite3.connect("database.db")
        cursor = conn.cursor()
        
        # Fetch current username and status
        cursor.execute("SELECT username, status FROM users WHERE id = ?", (user_id,))
        row = cursor.fetchone()
        if not row:
            conn.close()
            return jsonify({"status": "error", "message": "User not found."}), 404
            
        username, status = row
        if username == "admin":
            conn.close()
            return jsonify({"status": "error", "message": "Cannot hold the admin account."}), 400
            
        new_status = "active" if status == "held" else "held"
        cursor.execute("UPDATE users SET status = ? WHERE id = ?", (new_status, user_id))
        conn.commit()
        conn.close()
        return jsonify({"status": "success", "status_val": new_status, "message": f"User status updated to {new_status}."})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route("/about")
def about():
    return render_template("about.html")

# Retrain model trigger
@app.route("/retrain", methods=["POST"])
def retrain():
    global is_training
    if "username" not in session:
        return jsonify({"status": "error", "message": "Unauthorized"}), 401
    
    if is_training:
        return jsonify({"status": "running", "message": "Retraining is already in progress."})
        
    thread = threading.Thread(target=perform_retrain)
    thread.start()
    return jsonify({"status": "started", "message": "Retraining process started in background."})

# Retrain status check
@app.route("/retrain_status")
def retrain_status():
    return jsonify({"is_training": is_training})

def get_chatbot_reply(msg):
    try:
        # 1. Spelling Correction using trained vocabulary
        corrected_msg = correct_spelling(msg, words)
        print(f"Original msg: '{msg}', Corrected: '{corrected_msg}'")

        lower_msg = corrected_msg.lower().strip()

        # 1.5 State Machine for Callback Request Intake
        callback_state = session.get("callback_state")
        if callback_state:
            # Check for explicit cancellation
            if lower_msg in ["cancel", "stop", "exit", "abort"]:
                session["callback_state"] = None
                session["callback_data"] = None
                return "I have cancelled the callback request. What else can I help you with?"

            # Check if user is asking a question instead of answering the callback prompt
            is_unrelated_query = False
            if "?" in msg:
                is_unrelated_query = True
            else:
                test_ints = predict_class(corrected_msg, model)
                if test_ints:
                    pred_intent = test_ints[0]["intent"]
                    pred_prob = float(test_ints[0]["probability"])
                    if pred_intent in ["fees", "admissions", "hostel", "courses", "exam_schedule", "placements", "library", "sports", "contact"] and pred_prob >= 0.55:
                        is_unrelated_query = True
            
            if is_unrelated_query:
                # Cancel the callback state and allow the normal response system to handle the question
                session["callback_state"] = None
                session["callback_data"] = None
                callback_state = None  # Clear local variable so it falls through to standard handlers!
            else:
                if callback_state == "awaiting_confirm":
                    confirmation_phrases = ["yes", "sure", "ok", "okay", "yep", "yeah", "absolutely", "please", "pls", "do it", "arrange"]
                    negation_phrases = ["no", "nope", "never", "not now", "don't", "cancel", "stop"]
                    is_confirming = any(word in lower_msg for word in confirmation_phrases)
                    is_negating = any(word in lower_msg for word in negation_phrases)
                    
                    if is_confirming:
                        session["callback_state"] = "collecting_name"
                        session["callback_data"] = {}
                        return "Wonderful! Let's get that scheduled. To start, what is your full name?"
                    else:
                        session["callback_state"] = None
                        if is_negating:
                            return "No problem at all! If you ever want our expert to call you back, just say 'call me' anytime."
                
                elif callback_state == "collecting_name":
                    cleaned_name = msg.strip()
                    if any(char.isdigit() for char in cleaned_name) or len(cleaned_name) > 50 or "@" in cleaned_name or len(cleaned_name) < 2:
                        return "That doesn't look like a valid name. Please enter a valid name (using letters only, e.g. Alex Mercer), or type 'cancel' to exit."
                    
                    data = session.get("callback_data", {})
                    data["name"] = cleaned_name
                    session["callback_data"] = data
                    session["callback_state"] = "collecting_phone"
                    return f"Nice to meet you, {cleaned_name}! Could you please share your best contact number so our academic expert can reach you?"
                    
                elif callback_state == "collecting_phone":
                    cleaned_phone = msg.strip()
                    phone_pattern = r'^\+?[0-9\s\-]{7,15}$'
                    if not re.match(phone_pattern, cleaned_phone):
                        return "That doesn't look like a valid phone number. Please enter a valid phone number (e.g., 9876543210), or type 'cancel' to exit."
                    
                    data = session.get("callback_data", {})
                    data["phone"] = cleaned_phone
                    session["callback_data"] = data
                    session["callback_state"] = "collecting_email"
                    return "Thank you. And what is your email address?"
                    
                elif callback_state == "collecting_email":
                    cleaned_email = msg.strip()
                    email_pattern = r'^[\w\.-]+@[\w\.-]+\.\w+$'
                    if not re.match(email_pattern, cleaned_email):
                        return "That doesn't look like a valid email address. Please enter a valid email address (e.g., student@example.com), or type 'cancel' to exit."
                    
                    data = session.get("callback_data", {})
                    data["email"] = cleaned_email
                    session["callback_data"] = data
                    
                    if "course" in data and data["course"] != "your desired course":
                        course = data["course"]
                        name = data.get("name", "Student")
                        phone = data.get("phone", "")
                        email = data.get("email", "")
                        
                        try:
                            conn = sqlite3.connect("database.db")
                            cursor = conn.cursor()
                            cursor.execute(
                                "INSERT INTO callback_requests (username, name, phone, email, course) VALUES (?, ?, ?, ?, ?)",
                                (session.get("username"), name, phone, email, course)
                            )
                            conn.commit()
                            conn.close()
                        except Exception as db_err:
                            print(f"Database error writing callback: {db_err}")
                        
                        session["callback_state"] = None
                        session["callback_data"] = None
                        return f"Thank you, {name}! I have successfully arranged a callback for you. Our academic expert will contact you shortly at {phone} to discuss details for {course}. Have a wonderful day!"
                    else:
                        session["callback_state"] = "collecting_course"
                        return "Got it. Lastly, which course are you interested in (e.g., B.Tech CSE, MBA, MCA)?"
                    
                elif callback_state == "collecting_course":
                    cleaned_course = msg.strip()
                    if len(cleaned_course) > 30 or "?" in cleaned_course or len(cleaned_course) < 2:
                        return "Please specify a valid course name (e.g., B.Tech CSE, MBA, MCA), or type 'cancel' to exit."
                        
                    data = session.get("callback_data", {})
                    course = cleaned_course
                    name = data.get("name", "Student")
                    phone = data.get("phone", "")
                    email = data.get("email", "")
                    
                    try:
                        conn = sqlite3.connect("database.db")
                        cursor = conn.cursor()
                        cursor.execute(
                            "INSERT INTO callback_requests (username, name, phone, email, course) VALUES (?, ?, ?, ?, ?)",
                            (session.get("username"), name, phone, email, course)
                        )
                        conn.commit()
                        conn.close()
                    except Exception as db_err:
                        print(f"Database error writing callback: {db_err}")
                    
                    session["callback_state"] = None
                    session["callback_data"] = None
                    return f"Thank you, {name}! I have successfully arranged a callback for you. Our academic expert will contact you shortly at {phone} to discuss details for {course}. Have a wonderful day!"

        # 1.6 State Machine for Other College Search
        other_college_state = session.get("other_college_state")
        if other_college_state:
            if other_college_state == "collecting_college_name":
                college_name = msg.strip()
                session["other_college_data"] = {"college": college_name}
                session["other_college_state"] = "collecting_college_course"
                return f"Got it, {college_name} is a good institution to explore! And which specific course or program (e.g., B.Tech, MBA, MCA) are you looking to compare there?"
                
            elif other_college_state == "collecting_college_course":
                data = session.get("other_college_data", {})
                college = data.get("college", "that college")
                course = msg.strip()
                
                # Fetch details via web search
                search_query = f"{college} {course} fees structure tuition cost"
                search_result = search_web(search_query)
                
                session["other_college_state"] = None
                session["other_college_data"] = None
                
                if search_result:
                    response_text = f"Comparing options is very smart! Here is the latest info I found for {course} fees at {college}:\n\n\"{search_result}\"\n\nWould you like me to arrange a callback from our academic expert to discuss how our programs compare to {college}?"
                else:
                    response_text = f"I tried to search the web for {course} fees at {college}, but I couldn't retrieve specific details. However, comparing options is a great way to make your decision! Would you like me to arrange a callback from our academic expert to discuss how our university programs compare?"
                
                session["callback_state"] = "awaiting_confirm"
                return response_text

        # Check if they are asking about other colleges
        is_other_college = False
        other_college_keywords = ["other college", "another college", "different college", "other university", "another university", "different university", "other colleges", "another colleges", "different colleges", "other universities", "another universities", "different universities", "comparison", "compare college", "compare university"]
        if any(kw in lower_msg for kw in other_college_keywords):
            is_other_college = True
        else:
            college_indicators = ["college", "university", "institute", "iit", "nit", "mit", "bits", "vit", "lpu", "amity", "srm", "harvard", "stanford", "oxford", "yale", "cambridge"]
            has_indicator = any(ind in lower_msg for ind in college_indicators)
            fee_course_keywords = ["fee", "tuition", "cost", "course", "admission", "program", "placement", "salary"]
            has_fee_course = any(fk in lower_msg for fk in fee_course_keywords)
            if has_indicator and has_fee_course:
                is_other_college = True
                
        if is_other_college:
            colleges_list = ["stanford", "harvard", "mit", "oxford", "yale", "cambridge", "iit", "nit", "bits", "vit", "lpu", "amity", "srm", "delhi university", "du", "anna university", "mumbai university"]
            found_college = None
            for col in colleges_list:
                if col in lower_msg:
                    found_college = col.upper()
                    break
            
            if not found_college:
                words_list = lower_msg.split()
                for i, w in enumerate(words_list):
                    if w in ["university", "college", "institute"] and i > 0:
                        found_college = words_list[i-1].capitalize() + " " + w.capitalize()
                        break
            
            found_course = None
            for crs in ["b.tech", "btech", "m.tech", "mtech", "mba", "mca", "bca", "bsc", "ba", "b.sc", "b.a", "phd", "ph.d"]:
                if crs in lower_msg:
                    found_course = crs.upper()
                    break
            
            if found_college and found_course:
                # Fast direct search if both college and course are provided
                search_query = f"{found_college} {found_course} fees structure tuition cost"
                search_result = search_web(search_query)
                if search_result:
                    response_text = f"Comparing options is very smart! Here is the latest info I found for {found_course} fees at {found_college}:\n\n\"{search_result}\"\n\nWould you like me to arrange a callback from our academic expert to discuss how our programs compare to {found_college}?"
                else:
                    response_text = f"I tried to lookup {found_course} fees at {found_college}, but couldn't fetch details. However, comparing options is a great way to make your decision! Would you like me to arrange a callback from our academic expert to discuss how our programs compare?"
                session["callback_state"] = "awaiting_confirm"
                return response_text
            elif found_college:
                session["other_college_data"] = {"college": found_college}
                session["other_college_state"] = "collecting_college_course"
                return f"I'd love to help you search for information on {found_college}! Comparing options is a great approach. Which specific course or branch (e.g., B.Tech, MBA, MCA) are you looking to compare there?"
            else:
                session["other_college_state"] = "collecting_college_name"
                return "I'd love to help you explore and compare options! Comparing fees and courses across different colleges is a very smart way to plan your future. Which college or university would you like me to look up?"

        # Button trigger request callbacks
        if "request callback" in lower_msg or "callback for" in lower_msg:
            course_name = "your desired course"
            for course_key in ["cse", "ece", "it", "mca", "mba"]:
                if course_key in lower_msg:
                    course_name = course_key.upper()
            session["callback_state"] = "collecting_name"
            session["callback_data"] = {"course": course_name}
            return f"Wonderful! I will arrange a callback for {course_name}. To get started, what is your full name?"

        # Direct callback triggers
        if any(trigger in lower_msg for trigger in ["call back", "callback", "call me", "talk to human", "talk to agent", "expert call", "arrange call"]):
            session["callback_state"] = "awaiting_confirm"
            return "I would be happy to assist you! Would you like me to arrange a callback from our academic expert to guide you through the process for your desired course?"

        # 2. Context Check & Memory Resolution
        last_intent = session.get("last_intent")
        
        # Check for exact matches / dynamic context followups
        
        # Course-specific document queries
        if "document" in lower_msg or "require" in lower_msg or "paper" in lower_msg or "certificate" in lower_msg:
            if "cse" in lower_msg or "computer science" in lower_msg:
                session["last_intent"] = "docs_cse"
                return "DOCS_CSE"
            elif "ece" in lower_msg or "electronics" in lower_msg:
                session["last_intent"] = "docs_ece"
                return "DOCS_ECE"
            elif "it" in lower_msg or "information technology" in lower_msg:
                session["last_intent"] = "docs_it"
                return "DOCS_IT"
            elif "mca" in lower_msg or "computer applications" in lower_msg:
                session["last_intent"] = "docs_mca"
                return "DOCS_MCA"
            elif "mba" in lower_msg or "business" in lower_msg:
                session["last_intent"] = "docs_mba"
                return "DOCS_MBA"

        # Check if user is confirming or asking for documents after admissions
        confirmation_phrases = ["yes", "sure", "ok", "okay", "yep", "yeah", "absolutely", "please", "pls", "show", "tell me"]
        negation_phrases = ["no", "nope", "never", "not now", "don't"]
        
        is_confirming = any(word in lower_msg for word in confirmation_phrases)
        is_negating = any(word in lower_msg for word in negation_phrases)

        if last_intent == "admissions":
            if is_confirming or "document" in lower_msg or "require" in lower_msg or "paper" in lower_msg:
                session["last_intent"] = "admissions_docs"
                return "INTERACTIVE_DOCS"
            elif is_negating:
                session["last_intent"] = "greet"
                return "Alright, let me know if you need help with anything else!"
        
        # 3. Check local glossary dictionary (e.g. CSE, ECE, IT, etc.)
        glossary_res = check_glossary(corrected_msg)
        if glossary_res:
            session["last_intent"] = "glossary"
            return glossary_res

        # 4. Check if the query is out of vocabulary (OOV)
        if is_query_out_of_vocabulary(corrected_msg, words):
            fallback_res = search_web(corrected_msg)
            if fallback_res:
                res = fallback_res
            else:
                res = "I'm sorry, I don't have enough information on that. Could you please rephrase your query or ask something else?"
            session["last_intent"] = "fallback"
        else:
            # Standard classification logic
            if corrected_msg.lower().startswith('my name is') or corrected_msg.lower().startswith('hi my name is'):
                name = corrected_msg.split("is")[1].strip()
                ints = predict_class(corrected_msg, model)
                res1 = getResponse(ints, intents)
                res = res1.replace("{n}", name)
                if ints:
                    session["last_intent"] = ints[0]["intent"]
            else:
                ints = predict_class(corrected_msg, model)
                highest_prob = float(ints[0]["probability"]) if ints else 0.0
                
                # Confidence Threshold check (0.55)
                if highest_prob < 0.55:
                    fallback_res = search_web(corrected_msg)
                    if fallback_res:
                        res = fallback_res
                    else:
                        res = "I'm sorry, I don't have enough information on that. Could you please rephrase your query or ask something else?"
                    session["last_intent"] = "fallback"
                else:
                    res = getResponse(ints, intents)
                    session["last_intent"] = ints[0]["intent"]
                    
                    # If predicted intent is courses, return INTERACTIVE_COURSES
                    if ints[0]["intent"] == "courses":
                        return "INTERACTIVE_COURSES"
                    
                    # Check if predicted intent is admissions to prompt user for interactive docs
                    if ints[0]["intent"] == "admissions":
                        res += " Would you like to view the list of required documents for the admission process?"
                    elif ints[0]["intent"] == "fees":
                        res += "\n\nWould you like me to arrange a callback from our academic expert to guide you through the fee structure and admission process?"
                        session["callback_state"] = "awaiting_confirm"
                    elif ints[0]["intent"] == "callback":
                        session["callback_state"] = "awaiting_confirm"

    except Exception as e:
        import traceback
        traceback.print_exc()
        res = f"Error processing message: {e}"

    return res

# Chatbot response Route Wrapper with Database Logging, Sentiment Analysis, and Live Override
@app.route("/get", methods=["POST"])
def chatbot_response():
    msg = request.form.get("msg", "").strip()
    if not msg:
        return "Message is missing.", 400
    if "username" not in session:
        return "Please log in to continue.", 401
        
    username = session["username"]
    
    # Initialize session_id
    if "chat_session_id" not in session:
        session["chat_session_id"] = f"session_{random.randint(100000, 999999)}"
    session_id = session["chat_session_id"]
    
    # 1. Calculate Sentiment
    sentiment_score = 0.0
    try:
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        try:
            nltk.data.find('sentiment/vader_lexicon.zip')
        except LookupError:
            nltk.download('vader_lexicon', quiet=True)
        sia = SentimentIntensityAnalyzer()
        sentiment_score = sia.polarity_scores(msg)["compound"]
    except Exception:
        pos_words = ["good", "great", "nice", "awesome", "excellent", "love", "thanks", "thank", "helpful", "wonderful", "perfect", "yes", "ok", "okay"]
        neg_words = ["angry", "annoyed", "frustrated", "worst", "bad", "scam", "useless", "stupid", "waste", "terrible", "hate", "unhelpful", "poor", "slow", "broken", "no", "not"]
        words_list = re.findall(r'\w+', msg.lower())
        pos_count = sum(1 for w in words_list if w in pos_words)
        neg_count = sum(1 for w in words_list if w in neg_words)
        if pos_count or neg_count:
            sentiment_score = (pos_count - neg_count) / (pos_count + neg_count)
            
    # 2. Log user message
    try:
        conn = sqlite3.connect("database.db")
        cursor = conn.cursor()
        cursor.execute("INSERT INTO chat_messages (session_id, username, sender, message, sentiment) VALUES (?, ?, ?, ?, ?)",
                       (session_id, username, "user", msg, sentiment_score))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Error logging message: {e}")
        
    # 3. Check agent override
    try:
        conn = sqlite3.connect("database.db")
        cursor = conn.cursor()
        cursor.execute("SELECT agent_override FROM users WHERE username = ?", (username,))
        row = cursor.fetchone()
        agent_override = row[0] if row else 0
        conn.close()
    except Exception:
        agent_override = 0
        
    if agent_override == 1:
        return "AGENT_OVERRIDE"
        
    # 4. Generate bot reply
    bot_reply = get_chatbot_reply(msg)
    
    # 5. Log bot reply
    try:
        conn = sqlite3.connect("database.db")
        cursor = conn.cursor()
        cursor.execute("INSERT INTO chat_messages (session_id, username, sender, message, sentiment) VALUES (?, ?, ?, ?, ?)",
                       (session_id, username, "bot", bot_reply, 0.0))
        conn.commit()
        conn.close()
    except Exception as e:
        print(f"Error logging response: {e}")
        
    return bot_reply

# API for Student: Sync chat history and retrieve current agent_override state
@app.route("/api/chat/sync", methods=["GET"])
def api_chat_sync():
    if "username" not in session:
        return jsonify({"status": "error", "message": "Unauthorized"}), 401
        
    username = session["username"]
    session_id = session.get("chat_session_id")
    if not session_id:
        return jsonify({"status": "success", "messages": [], "agent_override": 0})
        
    try:
        conn = sqlite3.connect("database.db")
        cursor = conn.cursor()
        cursor.execute("SELECT agent_override FROM users WHERE username = ?", (username,))
        row = cursor.fetchone()
        agent_override = row[0] if row else 0
        
        cursor.execute("SELECT sender, message, timestamp FROM chat_messages WHERE session_id = ? ORDER BY id ASC", (session_id,))
        rows = cursor.fetchall()
        conn.close()
        
        messages = [{"sender": r[0], "message": r[1], "timestamp": r[2]} for r in rows]
        return jsonify({"status": "success", "messages": messages, "agent_override": agent_override})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# API for Admin: List all active user sessions with sentiment and override statuses
@app.route("/api/admin/chat/sessions", methods=["GET"])
def api_admin_chat_sessions():
    if session.get("username") != "admin":
        return jsonify({"status": "error", "message": "Unauthorized"}), 401
    try:
        conn = sqlite3.connect("database.db")
        cursor = conn.cursor()
        cursor.execute("""
            SELECT u.id, u.username, u.agent_override, 
                   (SELECT MAX(timestamp) FROM chat_messages WHERE username = u.username) as last_activity,
                   (SELECT AVG(sentiment) FROM chat_messages WHERE username = u.username AND sender = 'user') as avg_sentiment
            FROM users u
            WHERE u.username != 'admin'
            ORDER BY last_activity DESC
        """)
        rows = cursor.fetchall()
        conn.close()
        
        sessions_list = []
        for r in rows:
            if r[3]: # Only users with activity
                sessions_list.append({
                    "id": r[0],
                    "username": r[1],
                    "agent_override": r[2],
                    "last_activity": r[3],
                    "avg_sentiment": round(r[4], 2) if r[4] is not None else 0.0
                })
        return jsonify({"status": "success", "sessions": sessions_list})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# API for Admin: Get all messages for a specific user session
@app.route("/api/admin/chat/messages", methods=["GET"])
def api_admin_chat_messages():
    if session.get("username") != "admin":
        return jsonify({"status": "error", "message": "Unauthorized"}), 401
    target_user = request.args.get("username")
    if not target_user:
        return jsonify({"status": "error", "message": "Username is required."}), 400
    try:
        conn = sqlite3.connect("database.db")
        cursor = conn.cursor()
        cursor.execute("SELECT sender, message, timestamp FROM chat_messages WHERE username = ? ORDER BY id ASC", (target_user,))
        rows = cursor.fetchall()
        conn.close()
        messages = [{"sender": r[0], "message": r[1], "timestamp": r[2]} for r in rows]
        return jsonify({"status": "success", "messages": messages})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# API for Admin: Toggle handoff / bot-override mode for a user session
@app.route("/api/admin/chat/toggle_override", methods=["POST"])
def api_admin_chat_toggle_override():
    if session.get("username") != "admin":
        return jsonify({"status": "error", "message": "Unauthorized"}), 401
    data = request.get_json() or {}
    target_user = data.get("username")
    if not target_user:
        return jsonify({"status": "error", "message": "Username is required."}), 400
    try:
        conn = sqlite3.connect("database.db")
        cursor = conn.cursor()
        cursor.execute("SELECT agent_override FROM users WHERE username = ?", (target_user,))
        row = cursor.fetchone()
        if not row:
            conn.close()
            return jsonify({"status": "error", "message": "User not found."}), 404
        
        new_override = 1 if row[0] == 0 else 0
        cursor.execute("UPDATE users SET agent_override = ? WHERE username = ?", (new_override, target_user))
        
        # Add a system message notifying user
        sys_msg = "A support representative has joined the chat." if new_override == 1 else "The support representative has left the chat. Chatbot resumed."
        cursor.execute("SELECT session_id FROM chat_messages WHERE username = ? ORDER BY id DESC LIMIT 1", (target_user,))
        sess_row = cursor.fetchone()
        session_id = sess_row[0] if sess_row else "system"
        
        cursor.execute("INSERT INTO chat_messages (session_id, username, sender, message, sentiment) VALUES (?, ?, ?, ?, ?)",
                       (session_id, target_user, "bot", sys_msg, 0.0))
                       
        conn.commit()
        conn.close()
        return jsonify({"status": "success", "agent_override": new_override, "message": sys_msg})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# API for Admin: Send a manual agent message to the user session
@app.route("/api/admin/chat/send_message", methods=["POST"])
def api_admin_chat_send_message():
    if session.get("username") != "admin":
        return jsonify({"status": "error", "message": "Unauthorized"}), 401
    data = request.get_json() or {}
    target_user = data.get("username")
    message = data.get("message", "").strip()
    if not target_user or not message:
        return jsonify({"status": "error", "message": "Username and message are required."}), 400
    try:
        conn = sqlite3.connect("database.db")
        cursor = conn.cursor()
        
        # Find latest session_id for this user
        cursor.execute("SELECT session_id FROM chat_messages WHERE username = ? ORDER BY id DESC LIMIT 1", (target_user,))
        row = cursor.fetchone()
        session_id = row[0] if row else f"session_{random.randint(100000, 999999)}"
        
        cursor.execute("INSERT INTO chat_messages (session_id, username, sender, message, sentiment) VALUES (?, ?, ?, ?, ?)",
                       (session_id, target_user, "admin", message, 0.0))
        conn.commit()
        conn.close()
        return jsonify({"status": "success", "message": "Message sent."})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

# Helper functions for NLTK & Model Inference
def clean_up_sentence(sentence):
    sentence_words = nltk.word_tokenize(sentence)
    sentence_words = [lemmatizer.lemmatize(word.lower()) for word in sentence_words]
    return sentence_words

def bow(sentence, words, show_details=False):
    sentence_words = clean_up_sentence(sentence)
    bag = [0] * len(words)
    for s in sentence_words:
        for i, w in enumerate(words):
            if w == s:
                bag[i] = 1
                if show_details:
                    print(f"found in bag: {w}")
    return np.array(bag)

def predict_class(sentence, model):
    if model is None:
        return [{"intent": "fallback", "probability": "0"}]
    p = bow(sentence, words, show_details=False)
    if np.sum(p) == 0:
        return [{"intent": "fallback", "probability": "0.0"}]
    if len(p.shape) == 1:
        p = np.expand_dims(p, axis=0)
    res = model.predict(p)[0]
    ERROR_THRESHOLD = 0.25
    results = [[i, r] for i, r in enumerate(res) if r > ERROR_THRESHOLD]
    results.sort(key=lambda x: x[1], reverse=True)
    if not results:
        return [{"intent": "fallback", "probability": "0"}]
    return [{"intent": classes[r[0]], "probability": str(r[1])} for r in results]

def getResponse(ints, intents_json):
    if not ints or not intents_json:
        return "Sorry, I didn't understand that."
    tag = ints[0]["intent"]
    for intent in intents_json["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])
    return "Sorry, I didn't understand that."

if __name__ == "__main__":
    app.run(port=5006, debug=True)
