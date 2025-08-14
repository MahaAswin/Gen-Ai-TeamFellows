from flask import Flask, request, jsonify, render_template, session, redirect, url_for
from flask_cors import CORS
import pandas as pd
import os
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
from pathlib import Path
import json
from datetime import datetime, timedelta

# Load env variables
load_dotenv()
DATASET_PATH = "dataset.csv"

# Load datasets
print(" Loading datasets...")
df = pd.read_csv("dataset.csv")  # Drug interactions dataset
drugs_df = pd.read_csv("drugs.csv")  # Dosage information dataset
print(f" Loaded interaction dataset: {len(df)} rows")
print(f" Loaded dosage dataset: {len(drugs_df)} rows")

app = Flask(__name__)
app.title = "Drug Interaction Checker (IBM Granite)"
app.secret_key = os.getenv("SECRET_KEY", "your-secret-key-change-in-production")

# Add CORS support
CORS(app)

# Simple user storage (in production, use a database)
USERS_FILE = "users.json"

def load_users():
    """Load users from JSON file"""
    try:
        if os.path.exists(USERS_FILE):
            with open(USERS_FILE, 'r') as f:
                return json.load(f)
        return {}
    except:
        return {}

def save_users(users):
    """Save users to JSON file"""
    try:
        with open(USERS_FILE, 'w') as f:
            json.dump(users, f, indent=2)
    except Exception as e:
        print(f"Error saving users: {e}")

def is_authenticated():
    """Check if user is authenticated"""
    return 'user_id' in session

# Load Granite model locally
MODEL_PATH = "ibm-granite"
tokenizer = None
model = None

def load_model():
    """Load the IBM Granite model from local directory"""
    global tokenizer, model
    try:
        if Path(MODEL_PATH).exists() and any(Path(MODEL_PATH).iterdir()):
            print(f" Loading model from local directory: {MODEL_PATH}")
            tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_PATH,
                device_map="auto",         # or "cpu" if no GPU
                torch_dtype="auto",
                low_cpu_mem_usage=True,
                use_safetensors=True       # <-- IMPORTANT
            )
            # model.eval()  # Set model to evaluation mode
            print(" Model loaded successfully!")
            return True
        else:
            print(f"❌ Model directory not found: {MODEL_PATH}")
            print("💡 Please run 'python setup_model.py' to download the model")
            return False
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

# Frontend Routes
@app.route("/")
def home_page():
    """Serve the home page"""
    return render_template("home.html")

@app.route("/login")
def login_page():
    """Serve the login page"""
    if is_authenticated():
        return redirect(url_for("dashboard"))
    return render_template("login.html")

@app.route("/register")
def register_page():
    """Serve the register page"""
    if is_authenticated():
        return redirect(url_for("dashboard"))
    return render_template("register.html")

@app.route("/dashboard")
def dashboard():
    """Serve the dashboard page"""
    if not is_authenticated():
        return redirect(url_for("login_page"))
    return render_template("dashboard.html")

@app.route("/interaction")
def interaction_page():
    """Serve the drug interaction page"""
    return render_template("interaction.html")

@app.route("/dosage")
def dosage_page():
    """Serve the dosage checker page"""
    return render_template("dosage.html")

@app.route("/tests")
def tests_page():
    """Serve the health tests page"""
    return render_template("tests.html")

# Authentication API Routes
@app.route("/api/register", methods=["POST"])
def api_register():
    """Handle user registration"""
    try:
        data = request.get_json()
        username = data.get("username", "").strip()
        email = data.get("email", "").strip()
        password = data.get("password", "").strip()
        
        if not username or not email or not password:
            return jsonify({"error": "All fields are required"}), 400
        
        users = load_users()
        
        # Check if username already exists
        if username in users:
            return jsonify({"error": "Username already exists"}), 400
        
        # Create new user
        users[username] = {
            "email": email,
            "password": password,  # In production, hash the password
            "created_at": datetime.now().isoformat()
        }
        
        save_users(users)
        
        # Auto-login after registration
        session['user_id'] = username
        session['username'] = username
        
        return jsonify({"success": True, "message": "Registration successful"})
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/login", methods=["POST"])
def api_login():
    """Handle user login"""
    try:
        data = request.get_json()
        username = data.get("username", "").strip()
        password = data.get("password", "").strip()
        
        if not username or not password:
            return jsonify({"error": "Username and password are required"}), 400
        
        users = load_users()
        
        # Check credentials
        if username in users and users[username]["password"] == password:
            session['user_id'] = username
            session['username'] = username
            return jsonify({"success": True, "message": "Login successful"})
        else:
            return jsonify({"error": "Invalid username or password"}), 401
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/api/logout")
def api_logout():
    """Handle user logout"""
    session.clear()
    return jsonify({"success": True, "message": "Logout successful"})

@app.route("/api/user")
def api_user():
    """Get current user info"""
    if not is_authenticated():
        return jsonify({"error": "Not authenticated"}), 401
    
    users = load_users()
    user = users.get(session['username'])
    if user:
        return jsonify({
            "username": session['username'],
            "email": user["email"],
            "created_at": user["created_at"]
        })
    return jsonify({"error": "User not found"}), 404

# API Routes
@app.route("/api/")
def api_home():
    """API home endpoint"""
    model_status = "✅ Loaded" if model is not None else "❌ Not loaded"
    return jsonify({
        "message": "Welcome to the Drug Interaction Checker API",
        "model_status": model_status,
        "model_path": MODEL_PATH
    })

@app.route("/api/test")
def test_api():
    """Simple test endpoint to verify API is working"""
    return jsonify({
        "status": "success",
        "message": "API is working!",
        "timestamp": datetime.now().isoformat(),
        "model_loaded": model is not None,
        "tokenizer_loaded": tokenizer is not None,
        "interaction_dataset_loaded": len(df) > 0,
        "dosage_dataset_loaded": len(drugs_df) > 0,
        "interaction_records": len(df),
        "dosage_records": len(drugs_df)
    })

@app.route("/api/check")
def check_drug_interaction():
    """Check drug interaction API endpoint"""
    try:
        df = pd.read_csv("dataset.csv")
        # Get query parameters
        drug_a = request.args.get('drug_a')
        drug_b = request.args.get('drug_b')
        debug = request.args.get('debug', 'false').lower() == 'true'
        simple_mode = request.args.get('simple', 'false').lower() == 'true'
        
        print(f"🔍 API Call: drug_a={drug_a}, drug_b={drug_b}, simple_mode={simple_mode}")
        
        # Validate required parameters
        if not drug_a or not drug_b:
            print("❌ Missing parameters")
            return jsonify({"error": "Both drug_a and drug_b parameters are required"}), 400
        
        # Normalize inputs
        a = drug_a.strip().lower()
        b = drug_b.strip().lower()

        # Normalize dataset columns for case-insensitive matching
        df["drug1"] = df["drug1"].astype(str).str.strip().str.lower()
        df["drug2"] = df["drug2"].astype(str).str.strip().str.lower()

        print(f"🔍 Searching for: {a} and {b}")
        
        # CSV lookup (both orders)
        match = df[((df["drug1"] == a) & (df["drug2"] == b)) | ((df["drug1"] == b) & (df["drug2"] == a))]
        
        dataset_info = "No data found in dataset"
        if not match.empty:
            dataset_info = match.iloc[0]["Interaction"]
            print(f"✅ Found match: {dataset_info}")
        else:
            print("❌ No match found in dataset")

        # Simple mode or model unavailable
        if simple_mode or model is None or tokenizer is None:
            print("📋 Using simple mode - no AI generation")
            granite_output = f"Basic Analysis: {drug_a} and {drug_b} interaction information from our database. {dataset_info}"
        else:
            granite_output = "AI analysis unavailable"
            try:
                import threading
                import time
                
                result_container = {"output": None, "error": None, "completed": False}
                
                def generate_ai():
                    try:
                        prompt = (
                            f"You are a pharmacology assistant. "
                            f"Given the interaction info below, explain the clinical significance simply.\n\n"
                            f"Drug A: {drug_a}\n"
                            f"Drug B: {drug_b}\n"
                            f"Interaction: {dataset_info}\n"
                        )
                        
                        print(f"📝 Prompt prepared: {len(prompt)} characters")
                        
                        # Tokenize
                        print("🔄 Tokenizing input...")
                        inputs = tokenizer(prompt, return_tensors="pt")
                        print(f"✅ Tokenized: {inputs.input_ids.shape}")
                        
                        # Generate AI output
                        print("🔄 Generating AI response...")
                        with torch.no_grad():
                            outputs = model.generate(
                                **inputs, 
                                max_new_tokens=100,
                                do_sample=True,
                                temperature=0.7,
                                top_p=0.9,
                                pad_token_id=tokenizer.eos_token_id
                            )
                        
                        print(f"✅ Generated: {outputs.shape}")
                        result_container["output"] = tokenizer.decode(outputs[0], skip_special_tokens=True)
                        result_container["completed"] = True
                        print(f"✅ Decoded: {len(result_container['output'])} characters")
                        
                    except Exception as e:
                        result_container["error"] = str(e)
                        result_container["completed"] = True
                
                ai_thread = threading.Thread(target=generate_ai)
                ai_thread.daemon = True
                ai_thread.start()
                
                # Wait for completion or timeout
                timeout_seconds = 30
                start_time = time.time()
                
                while not result_container["completed"] and (time.time() - start_time) < timeout_seconds:
                    time.sleep(0.1)
                
                if result_container["completed"]:
                    if result_container["error"]:
                        print(f"❌ AI generation failed: {result_container['error']}")
                        granite_output = f"AI analysis failed: {result_container['error']}"
                    else:
                        granite_output = result_container["output"]
                else:
                    print("⏰ AI generation timed out, using fallback")
                    granite_output = f"AI analysis timed out. Based on the dataset, {drug_a} and {drug_b} interaction: {dataset_info}"
                    
            except Exception as model_error:
                print(f"❌ Model error: {str(model_error)}")
                granite_output = f"AI analysis unavailable due to error: {str(model_error)}"

        # Prepare API response
        result = {
            "drug1": drug_a,
            "drug2": drug_b,
            "dataset_result": dataset_info,
            "granite_analysis": granite_output
        }

        if debug:
            result["model_name"] = MODEL_PATH

        print(f"✅ Returning result: {len(str(result))} characters")
        return jsonify(result)
        
    except Exception as e:
        print(f"❌ General error: {str(e)}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/dosage")
def check_dosage():
    """Check dosage API endpoint"""
    try:
        # Get query parameters
        drug_name = request.args.get('drug_name')
        age_group = request.args.get('age_group')
        simple_mode = request.args.get('simple', 'false').lower() == 'true'
        
        print(f"💊 Dosage API Call: drug_name={drug_name}, age_group={age_group}, simple_mode={simple_mode}")
        
        # Validate required parameters
        if not drug_name or not age_group:
            print("❌ Missing parameters")
            return jsonify({"error": "Both drug_name and age_group parameters are required"}), 400
        
        # Search for drug in dosage dataset (case-insensitive, partial matches)
        drug_lower = drug_name.strip().lower()
        age_lower = age_group.strip().lower()
        
        print(f"🔍 Searching for drug: {drug_lower} with age group: {age_lower}")
        
        # Look for drug matches in the dosage dataset
        drug_matches = drugs_df[
            drugs_df["generic_name"].str.lower().str.contains(drug_lower, na=False)
        ]
        
        dataset_info = "No dosage data found for this drug"
        if not drug_matches.empty:
            print(f"✅ Found {len(drug_matches)} dosage records for {drug_name}")
            
            # Filter by age group if specified
            age_matches = drug_matches[
                drug_matches["age_group"].str.lower().str.contains(age_lower, na=False)
            ]
            
            if not age_matches.empty:
                # Get the specific age group match
                match = age_matches.iloc[0]
                dataset_info = f"""Drug: {match['generic_name']}
Age Group: {match['age_group']}
Dosage: {match['dosage']} {match['unit']}
Route: {match['route']}
Frequency: {match['frequency']}
Max Daily Dose: {match['max_daily_dose']}"""
                print(f"✅ Found age-specific dosage: {match['generic_name']} for {match['age_group']}")
            else:
                # Show all available age groups for this drug
                age_groups = drug_matches["age_group"].unique()
                dataset_info = f"""Drug: {drug_matches.iloc[0]['generic_name']}
Available age groups: {', '.join(age_groups)}
Please specify one of these age groups for specific dosage information."""
                print(f"✅ Found drug but no age match. Available ages: {age_groups}")
        else:
            print("❌ No drug match found in dosage dataset")

        # If simple mode or model not loaded, return basic info
        if simple_mode or model is None or tokenizer is None:
            print("📋 Using simple mode - no AI generation")
            ai_output = f"Basic Dosage Analysis: {drug_name} for {age_group} patients.\n\n{dataset_info}"
        else:
            # Try to generate AI response with timeout
            ai_output = "AI analysis unavailable"
            
            try:
                import threading
                import time
                
                # Create a thread-safe result container
                result_container = {"output": None, "error": None, "completed": False}
                
                def generate_ai():
                    try:
                        # Prepare prompt for Granite
                        prompt = (
                            f"You are a pharmacology assistant. "
                            f"Provide dosage recommendations for {drug_name} for {age_group} patients. "
                            f"Use this dosage data as context: {dataset_info}\n\n"
                            f"Please provide safe dosage guidelines and considerations for {age_group} patients."
                        )
                        
                        print(f"📝 Dosage prompt prepared: {len(prompt)} characters")
                        
                        # Tokenize and generate output
                        print("🔄 Tokenizing dosage input...")
                        inputs = tokenizer(prompt, return_tensors="pt")
                        print(f"✅ Tokenized: {inputs.input_ids.shape}")
                        
                        print("🔄 Generating AI dosage response...")
                        with torch.no_grad():
                            outputs = model.generate(
                                **inputs, 
                                max_new_tokens=150,  # Increased for dosage recommendations
                                do_sample=True,
                                temperature=0.7,
                                top_p=0.9,
                                pad_token_id=tokenizer.eos_token_id
                            )
                        
                        print(f"✅ Generated: {outputs.shape}")
                        result_container["output"] = tokenizer.decode(outputs[0], skip_special_tokens=True)
                        result_container["completed"] = True
                        print(f"✅ Decoded: {len(result_container['output'])} characters")
                        
                    except Exception as e:
                        result_container["error"] = str(e)
                        result_container["completed"] = True
                
                # Start AI generation in a separate thread
                ai_thread = threading.Thread(target=generate_ai)
                ai_thread.daemon = True
                ai_thread.start()
                
                # Wait for completion or timeout (30 seconds)
                timeout_seconds = 30
                start_time = time.time()
                
                while not result_container["completed"] and (time.time() - start_time) < timeout_seconds:
                    time.sleep(0.1)
                
                if result_container["completed"]:
                    if result_container["error"]:
                        print(f"❌ AI generation failed: {result_container['error']}")
                        ai_output = f"AI analysis failed: {result_container['error']}"
                    else:
                        ai_output = result_container["output"]
                else:
                    print("⏰ AI generation timed out, using fallback")
                    ai_output = f"AI analysis timed out. Basic dosage info: {drug_name} for {age_group} patients.\n\n{dataset_info}"
                    
            except Exception as model_error:
                print(f"❌ Model error: {str(model_error)}")
                ai_output = f"AI analysis unavailable due to error: {str(model_error)}"

        # Prepare response
        result = {
            "drug_name": drug_name,
            "age_group": age_group,
            "dataset_result": dataset_info,
            "ai_explanation": ai_output
        }

        print(f"✅ Returning dosage result: {len(str(result))} characters")
        return jsonify(result)
        
    except Exception as e:
        print(f"❌ General dosage error: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/health-test", methods=['POST'])
def add_health_test():
    """Add a new health test result"""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({"error": "No data provided"}), 400
        
        test_type = data.get('test_type')
        test_value = data.get('test_value')
        user_name = data.get('user_name')
        timestamp = data.get('timestamp', datetime.now().isoformat())
        
        if not all([test_type, test_value, user_name]):
            return jsonify({"error": "test_type, test_value, and user_name are required"}), 400
        
        # Load existing test data
        try:
            with open('health_tests.json', 'r') as f:
                tests = json.load(f)
        except FileNotFoundError:
            tests = []
        
        # Add new test
        new_test = {
            "id": len(tests) + 1,
            "test_type": test_type,
            "test_value": float(test_value),
            "user_name": user_name,
            "timestamp": timestamp
        }
        
        tests.append(new_test)
        
        # Save updated data
        with open('health_tests.json', 'w') as f:
            json.dump(tests, f, indent=2)
        
        return jsonify({
            "status": "success",
            "message": "Health test added successfully",
            "test_id": new_test["id"]
        })
        
    except Exception as e:
        print(f"❌ Health test error: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/health-tests")
def get_health_tests():
    """Get all health test results for a user"""
    try:
        user_name = request.args.get('user_name')
        
        if not user_name:
            return jsonify({"error": "user_name parameter is required"}), 400
        
        # Load test data
        try:
            with open('health_tests.json', 'r') as f:
                tests = json.load(f)
        except FileNotFoundError:
            tests = []
        
        # Filter by user
        user_tests = [test for test in tests if test['user_name'].lower() == user_name.lower()]
        
        # Group by test type for analysis
        test_types = {}
        for test in user_tests:
            test_type = test['test_type']
            if test_type not in test_types:
                test_types[test_type] = []
            test_types[test_type].append({
                'value': test['test_value'],
                'timestamp': test['timestamp']
            })
        
        # Calculate trends and comparisons with last test
        statistics = {}
        for test_type, values in test_types.items():
            # Sort by timestamp (newest first)
            values.sort(key=lambda x: x['timestamp'], reverse=True)
            
            if len(values) == 1:
                # Only one test
                statistics[test_type] = {
                    'count': 1,
                    'current_value': values[0]['value'],
                    'trend': 'First test',
                    'change': 'N/A',
                    'change_percent': 'N/A'
                }
            else:
                # Multiple tests - compare with previous
                current_value = values[0]['value']
                previous_value = values[1]['value']
                change = current_value - previous_value
                change_percent = (change / previous_value) * 100 if previous_value != 0 else 0
                
                if change > 0:
                    trend = 'increasing'
                elif change < 0:
                    trend = 'decreasing'
                else:
                    trend = 'stable'
                
                statistics[test_type] = {
                    'count': len(values),
                    'current_value': current_value,
                    'previous_value': previous_value,
                    'trend': trend,
                    'change': round(change, 2),
                    'change_percent': round(change_percent, 1),
                    'last_test_date': values[0]['timestamp'],
                    'previous_test_date': values[1]['timestamp']
                }
        
        return jsonify({
            "status": "success",
            "user_name": user_name,
            "total_tests": len(user_tests),
            "test_types": test_types,
            "statistics": statistics
        })
        
    except Exception as e:
        print(f"❌ Get health tests error: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/health")
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "dataset_loaded": len(df) > 0
    })

if __name__ == "__main__":
    print("🏥 Starting Drug Interaction Checker API (Flask)...")
    print(f"📁 Model path: {MODEL_PATH}")
    
    # Load model before starting server
    load_model()
    
    # Start Flask development server
    app.run(host="0.0.0.0", port=8000, debug=False)
