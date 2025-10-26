import pandas as pd
import google.generativeai as genai
from PIL import Image
import json
from ultralytics import YOLO
import os

# ============================================================================
# CONFIGURATION
# ============================================================================
GEMINI_API_KEY = os.environ.get('GEMINI_API_KEY', None)
if GEMINI_API_KEY:
    try:
        genai.configure(api_key=GEMINI_API_KEY)
    except Exception as e:
        print(f"Warning: Gemini configuration failed: {e}")

# ============================================================================
# YOLO MODEL LOADING - FIXED TO USE ONLY ALCOHOL MODEL
# ============================================================================
YOLO_MODEL = None

# CRITICAL: Search for alcohol-specific model ONLY (not best.pt!)
possible_paths = [
    os.environ.get('ALCOHOL_YOLO_PATH'),  # Environment variable first
    'E:\MLH - Copy\InventoryGate\alcohol.pt',                          # Current directory
    'models/alcohol.pt',                   # Models folder
    'alcohol_bottles.pt',                  # Alternative name
    r'E:\MLH - Copy\InventoryGate\alcohol.pt',                  # Your specific path
]

# Remove None values and search
for path in [p for p in possible_paths if p]:
    if os.path.exists(path):
        try:
            YOLO_MODEL = YOLO(path)
            print(f"✓ Alcohol YOLO model loaded from: {path}")
            break
        except Exception as e:
            print(f"Failed to load YOLO from {path}: {e}")

if YOLO_MODEL is None:
    print("⚠️ WARNING: No alcohol detection model found!")
    print("   Searched paths:")
    for path in [p for p in possible_paths if p]:
        print(f"   - {path} {'(exists)' if os.path.exists(path) else '(not found)'}")
    print("   YOLO detection will be skipped - use manual_product instead")

# Product name mapping - Maps informal YOLO class names to formal brand names
NAME_MAPPING = {
    'carti': 'Bacardi Superior Rum 1000ml',
    'Jacky': 'Jack Daniels Old No.7 1000ml',
    'JohnnieBlu': 'Johnnie Walker Blue Label 1000ml',
    'JohnnieRed': 'Johnnie Walker Red Label 750ml',
    'smir': 'Smirnoff Vodka 750ml',
    'absolut': 'Absolut Vodka 1000ml',
    'tanqueray': 'Tanqueray Gin 750ml',
    'hennessy': 'Hennessy Cognac 750ml',
    'grey_goose': 'Grey Goose Vodka 1000ml',
    'chivas': 'Chivas Regal 12 Year 750ml'
}

# Load Excel databases if present (kept for other functions, not used in bottle analysis)
df_flights = pd.DataFrame()
df_policies = pd.DataFrame()
POLICY_MAP = {}

try:
    if os.path.exists('E:\MLH - Copy\InventoryGate\FlightOnlyInfo.xlsx'):
        df_flights = pd.read_excel('E:\MLH - Copy\InventoryGate\FlightOnlyInfo.xlsx')
        print("✓ FlightOnlyInfo.xlsx loaded")
except Exception as e:
    print(f"⚠️ Could not load FlightOnlyInfo.xlsx: {e}")

try:
    if os.path.exists('E:\MLH - Copy\InventoryGate\ALCOHOLDB.xlsx'):
        df_policies = pd.read_excel('E:\MLH - Copy\InventoryGate\ALCOHOLDB.xlsx')
        FEATURES = ['Customer_Code', 'Service_Class', 'Product_Name', 'Origin', 'Destination']
        TARGET = 'SLA_Reuse_Policy'
        df_policies.drop_duplicates(inplace=True)
        POLICY_MAP = df_policies.set_index(FEATURES)[TARGET].to_dict()
        print(f"✓ ALCOHOLDB.xlsx loaded with {len(POLICY_MAP)} policies")
except Exception as e:
    print(f"⚠️ Could not load ALCOHOLDB.xlsx: {e}")

# Valid categories
VALID_CATEGORIES = {
    'Seal_Status': ['Sealed', 'Resealed', 'Opened'],
    'Cleanliness_Score': ['Excellent', 'Good', 'Fair', 'Poor'],
    'Label_Status': ['Intact', 'Slightly_Damaged', 'Heavily_Damaged'],
    'Bottle_Condition': ['Excellent', 'Acceptable', 'Poor']
}

# ============================================================================
# YOLO DETECTION
# ============================================================================
def detect_bottle_with_yolo(image_path):
    """Detects bottles using YOLO and maps to formal product names."""
    if YOLO_MODEL is None:
        return {'error': 'no_model', 'message': 'No alcohol detection model loaded. Please use manual_product selection.'}
    
    try:
        results = YOLO_MODEL.predict(image_path, verbose=False, conf=0.25)
        result = results[0]
    except FileNotFoundError:
        return {'error': 'file_not_found', 'message': f'Image not found: {image_path}'}
    except Exception as e:
        return {'error': 'prediction_failed', 'message': str(e)}

    original_class_names = result.names
    detected_bottles = []
    
    for box in result.boxes:
        class_id = int(box.cls[0].item())
        original_name = original_class_names[class_id]
        confidence = float(box.conf[0].item())
        
        # Map to formal product name if available
        product_name = NAME_MAPPING.get(original_name, original_name)
        
        # Extract bottle size from the mapped name
        bottle_size = 'Unknown'
        if '1000ml' in product_name:
            bottle_size = '1000ml'
        elif '750ml' in product_name:
            bottle_size = '750ml'
        
        detected_bottles.append({
            'product_name': product_name,
            'bottle_size': bottle_size,
            'confidence': confidence,
            'original_class': original_name
        })
    
    if not detected_bottles:
        return {'error': 'no_detection', 'message': 'No bottles detected in image. Please try a clearer photo or use manual selection.'}
    
    # Return highest confidence detection
    best_detection = max(detected_bottles, key=lambda x: x['confidence'])
    return {
        'best_match': best_detection,
        'all_detections': detected_bottles,
        'detection_count': len(detected_bottles)
    }

# ============================================================================
# FLIGHT INFO LOOKUP (kept for compatibility, not used in new flow)
# ============================================================================
def get_flight_info(flight_num):
    """Get flight details from flights.csv or FlightOnlyInfo.xlsx."""
    try:
        flight_num = str(flight_num).strip().upper()
        flights_csv_path = 'flights.csv'
        
        if os.path.exists(flights_csv_path):
            flights_df = pd.read_csv(flights_csv_path)
            flight_row = flights_df[flights_df['flight_id'].str.upper() == flight_num]
            
            if not flight_row.empty:
                route_parts = flight_row.iloc[0]['route'].split(' - ')
                menu_id = flight_row.iloc[0]['assigned_menu_id']
                
                service_class_map = {
                    'MENU-STD': 'Standard',
                    'MENU-01': 'Business',
                    'MENU-02': 'Premium Economy',
                    'MENU-03': 'First Class'
                }
                
                return {
                    'Customer_Code': flight_num.split('-')[0] if '-' in flight_num else flight_num[:3],
                    'Service_Class': service_class_map.get(menu_id, 'Standard'),
                    'Origin': route_parts[0].split(' (')[0],
                    'Destination': route_parts[1].split(' (')[0],
                    'policy': 'Standard Return Policy'
                }
        
        if not df_flights.empty:
            if 'Inbound_Flight' not in df_flights.columns:
                possible = [c for c in df_flights.columns if 'flight' in c.lower()]
                if not possible:
                    return None
                col = possible[0]
            else:
                col = 'Inbound_Flight'
            
            flight_data = df_flights[
                df_flights[col].astype(str).str.strip().str.upper() == flight_num
            ]
            
            if not flight_data.empty:
                record = flight_data.iloc[0]
                return {
                    'Customer_Code': record.get('Customer_Code', ''),
                    'Service_Class': record.get('Service_Class', ''),
                    'Origin': record.get('Origin', ''),
                    'Destination': record.get('Destination', ''),
                    'policy': 'Standard Return Policy'
                }
        
        if flight_num.startswith('SQ'):
            return {
                'Customer_Code': 'SQ',
                'Service_Class': 'Business',
                'Origin': 'Singapore',
                'Destination': 'International',
                'policy': 'Standard Return Policy'
            }
            
        return None
        
    except Exception as e:
        print(f"Flight lookup error: {str(e)}")
        return None

# ============================================================================
# POLICY LOOKUP (kept for compatibility, not used in new flow)
# ============================================================================
def get_reuse_policy(customer_code, service_class, product_name, origin, destination):
    """Get the SLA reuse policy for given parameters."""
    key = (customer_code, service_class, product_name, origin, destination)
    return POLICY_MAP.get(key, 'NO_POLICY_FOUND')

# ============================================================================
# GEMINI VISION ANALYSIS
# ============================================================================
def analyze_bottle_with_gemini(image_path):
    """Uses Gemini Vision to analyze bottle condition."""
    if not GEMINI_API_KEY:
        return {
            "Seal_Status": "Sealed",
            "Cleanliness_Score": "Good",
            "Label_Status": "Intact",
            "Bottle_Condition": "Excellent",
            "Fill_Level": 90,
            "Fill_Confidence": 50,
            "confidence": 50,
            "notes": "Gemini not configured - defaulting to good condition. Manual verification recommended."
        }
    
    try:
        model = genai.GenerativeModel('gemini-2.0-flash-exp')
        img = Image.open(image_path)
        
        prompt = """
        Analyze this alcohol bottle image and provide a JSON response with EXACTLY these fields:
        
        1. "Seal_Status": Must be one of ["Sealed", "Resealed", "Opened"]
        2. "Cleanliness_Score": Must be one of ["Excellent", "Good", "Fair", "Poor"]
        3. "Label_Status": Must be one of ["Intact", "Slightly_Damaged", "Heavily_Damaged"]
        4. "Bottle_Condition": Must be one of ["Excellent", "Acceptable", "Poor"]
        5. "Fill_Level": A number between 0-100 representing the percentage full
        6. "Fill_Confidence": Your confidence level (0-100) in the fill level assessment
        7. "confidence": Your confidence level 0-100 for overall analysis
        8. "notes": Brief explanation including fill level observations
        
        Return ONLY valid JSON.
        Example: {
            "Seal_Status": "Sealed",
            "Cleanliness_Score": "Good",
            "Label_Status": "Intact", 
            "Bottle_Condition": "Excellent",
            "Fill_Level": 75,
            "Fill_Confidence": 90,
            "confidence": 85,
            "notes": "Bottle appears 75% full based on visible liquid line"
        }
        """
        
        response = model.generate_content([prompt, img])
        response_text = response.text.strip()
        
        # Clean response
        if response_text.startswith("```json"):
            response_text = response_text.replace("```json", "").replace("```", "").strip()
        elif response_text.startswith("```"):
            response_text = response_text.replace("```", "").strip()
        
        analysis = json.loads(response_text)
        
        # Validate categories
        for field, valid_values in VALID_CATEGORIES.items():
            if field in analysis and analysis[field] not in valid_values:
                if field == 'Seal_Status':
                    analysis[field] = 'Sealed'
                elif field in ['Cleanliness_Score', 'Bottle_Condition']:
                    analysis[field] = 'Good'
                elif field == 'Label_Status':
                    analysis[field] = 'Intact'
        
        return analysis
        
    except Exception as e:
        return {
            "Seal_Status": "Sealed",
            "Cleanliness_Score": "Good",
            "Label_Status": "Intact",
            "Bottle_Condition": "Excellent",
            "Fill_Level": 90,
            "Fill_Confidence": 50,
            "confidence": 50,
            "notes": f"Analysis failed: {str(e)}. Defaulting to good condition."
        }

# ============================================================================
# WEIGHT VERIFICATION - SIMPLIFIED FOR FILL LEVEL ONLY
# ============================================================================
def verify_fill_level_by_weight(product_name, measured_weight, bottle_size, gemini_analysis=None):
    """
    Checks bottle fill level based on weight or Gemini visual analysis.
    
    Rules:
    - >= 85% full: Goes straight to another flight
    - >= 40% but < 85%: Gets paired with another half-bottle
    - < 40%: Discarded
    
    Falls back to Gemini analysis if no weight provided.
    """
    fill_percentage = None
    source = "unknown"
    
    # Try to get fill percentage from weight if provided
    if measured_weight is not None:
        try:
            measured = float(measured_weight)
            # Calculate fill percentage from weight
            # Typical bottle weights:
            # 1000ml bottle: empty ~500g, full ~1500g (liquid = 1000g)
            # 750ml bottle: empty ~400g, full ~1150g (liquid = 750g)
            
            if '750' in str(bottle_size):
                empty_weight = 400
                full_weight = 1150
            else:  # Default to 1000ml
                empty_weight = 500
                full_weight = 1500
            
            liquid_weight = measured - empty_weight
            max_liquid_weight = full_weight - empty_weight
            fill_percentage = min(100, max(0, (liquid_weight / max_liquid_weight) * 100))
            source = "weight"
            
        except (ValueError, TypeError):
            fill_percentage = None
    
    # Fall back to Gemini analysis if no valid weight measurement
    if fill_percentage is None and gemini_analysis:
        try:
            fill_percentage = float(gemini_analysis.get('Fill_Level', 90))
            fill_confidence = float(gemini_analysis.get('Fill_Confidence', 50))
            
            if fill_confidence < 30:  # Very low confidence
                return {
                    "fill_level_status": "Manual Check Required",
                    "fill_percentage": fill_percentage,
                    "action": "MANUAL_REVIEW",
                    "message": f"Low confidence in visual fill assessment ({fill_confidence}%). Please verify manually or provide weight measurement.",
                    "source": "visual_low_confidence"
                }
            
            source = "visual"
            
        except (ValueError, TypeError):
            # If both weight and Gemini fail, default to good condition
            return {
                "fill_level_status": "Unable to Determine",
                "fill_percentage": 90,
                "action": "REUSE",
                "message": "Could not determine fill level accurately. Defaulting to acceptable - manual verification recommended.",
                "source": "default"
            }
    
    # If we still don't have a fill percentage, default to good condition
    if fill_percentage is None:
        return {
            "fill_level_status": "Unable to Determine",
            "fill_percentage": 90,
            "action": "REUSE",
            "message": "Could not determine fill level. Defaulting to acceptable - manual verification recommended.",
            "source": "default"
        }
    
    # Apply fill level rules
    fill_percentage = round(fill_percentage, 1)
    
    if fill_percentage >= 85:
        return {
            "fill_level_status": "Full Bottle",
            "fill_percentage": fill_percentage,
            "action": "REUSE",
            "message": f"Bottle is {fill_percentage}% full - ready for next flight",
            "source": source
        }
    elif fill_percentage >= 40:
        return {
            "fill_level_status": "Needs Pairing",
            "fill_percentage": fill_percentage,
            "action": "PAIR",
            "message": f"Bottle is {fill_percentage}% full - pair with another partial bottle for next flight",
            "source": source
        }
    else:
        return {
            "fill_level_status": "Below Minimum",
            "fill_percentage": fill_percentage,
            "action": "DISCARD",
            "message": f"Bottle is only {fill_percentage}% full - discard (below 40% minimum)",
            "source": source
        }

# ============================================================================
# SIMPLIFIED DECISION ENGINE
# ============================================================================
def evaluate_bottle_action(weight_check):
    """
    Determines final action based solely on fill level.
    No policy lookups, no airline-specific rules.
    """
    if not weight_check:
        return {
            'action': 'MANUAL_REVIEW',
            'reason': 'Unable to determine bottle fill level',
            'next_steps': 'Manual inspection required',
            'reorder': False
        }
    
    action = weight_check.get('action', 'MANUAL_REVIEW')
    fill_percent = weight_check.get('fill_percentage', 0)
    source = weight_check.get('source', 'unknown')
    
    # Map actions to detailed responses
    if action == 'REUSE':
        return {
            'action': 'REUSE',
            'reason': f'Bottle is {fill_percent}% full (>= 85%) - ready for reuse',
            'next_steps': 'Load onto next flight of the same airline',
            'reorder': False,
            'fill_level': fill_percent,
            'measurement_source': source
        }
    
    elif action == 'PAIR':
        return {
            'action': 'PAIR_WITH_ANOTHER',
            'reason': f'Bottle is {fill_percent}% full (40-84%) - requires pairing',
            'next_steps': 'Pair with another partial bottle (40-84% full) for next flight',
            'reorder': False,
            'fill_level': fill_percent,
            'measurement_source': source
        }
    
    elif action == 'DISCARD':
        return {
            'action': 'DISCARD',
            'reason': f'Bottle is only {fill_percent}% full (< 40%) - below minimum',
            'next_steps': 'Dispose contents safely, recycle bottle',
            'reorder': True,
            'reorder_reason': f'Insufficient fill level ({fill_percent}%)',
            'fill_level': fill_percent,
            'measurement_source': source
        }
    
    else:  # MANUAL_REVIEW
        return {
            'action': 'MANUAL_REVIEW',
            'reason': weight_check.get('message', 'Manual review required'),
            'next_steps': 'Supervisor inspection needed - unclear fill level',
            'reorder': False,
            'fill_level': fill_percent,
            'measurement_source': source
        }

# ============================================================================
# MAIN PROCESSING FUNCTION (SIMPLIFIED)
# ============================================================================
def process_bottle(image_path, flight_number=None, measured_weight=None, manual_product=None):
    """
    Complete bottle processing focusing on fill level analysis only.
    
    Args:
        image_path: Path to bottle image
        flight_number: Optional flight number (for tracking only, not used in decision)
        measured_weight: Optional weight in grams (preferred method)
        manual_product: Optional manual product override (skips YOLO)
    
    Returns:
        dict with complete evaluation results
    """
    print("\n" + "="*70)
    print("🍾 BOTTLE FILL LEVEL EVALUATION")
    print("="*70)
    
    # 1. Detection
    if manual_product:
        print(f"\n[1/4] Using manual product: {manual_product}")
        product_name = manual_product
        bottle_size = '1000ml' if '1000' in manual_product else ('750ml' if '750' in manual_product else 'Unknown')
        yolo_results = None
        yolo_confidence = None
    else:
        print(f"\n[1/4] Detecting bottle with YOLO...")
        yolo_results = detect_bottle_with_yolo(image_path)
        
        if not yolo_results or isinstance(yolo_results, dict) and yolo_results.get('error'):
            error_msg = yolo_results.get('message', 'Detection failed') if yolo_results else 'No model loaded'
            return {'success': False, 'error': f'YOLO detection failed: {error_msg}. Please select product manually.'}
        
        product_name = yolo_results['best_match']['product_name']
        bottle_size = yolo_results['best_match']['bottle_size']
        yolo_confidence = yolo_results['best_match']['confidence']
        print(f"✅ Detected: {product_name} ({bottle_size}) - {yolo_confidence:.2%}")
    
    # 2. Gemini analysis (for visual fill level if no weight)
    print(f"\n[2/4] Analyzing bottle with Gemini...")
    bottle_condition = analyze_bottle_with_gemini(image_path)
    print(f"✅ Visual Analysis Complete")
    print(f"   Fill Level (visual): {bottle_condition['Fill_Level']}%")
    print(f"   Confidence: {bottle_condition['Fill_Confidence']}%")
    
    # 3. Weight/Fill check
    print(f"\n[3/4] Determining fill level...")
    weight_check = verify_fill_level_by_weight(product_name, measured_weight, bottle_size, bottle_condition)
    
    if weight_check:
        print(f"✅ Fill Level: {weight_check['fill_level_status']} ({weight_check['fill_percentage']}%)")
        print(f"   Source: {weight_check['source']}")
    else:
        print("⚠️ Could not determine fill level")
    
    # 4. Decision (based solely on fill level)
    print(f"\n[4/4] Making decision...")
    decision = evaluate_bottle_action(weight_check)
    
    print("\n" + "="*70)
    print(f"🎯 FINAL DECISION: {decision['action']}")
    print("="*70)
    print(f"Reason: {decision['reason']}")
    print(f"Next: {decision['next_steps']}")
    if decision.get('reorder'):
        print(f"📦 REORDER: {decision.get('reorder_reason')}")
    print("="*70 + "\n")
    
    # Prepare flight info (for tracking only)
    flight_info = {
        'Flight_Number': flight_number if flight_number else 'N/A',
        'Note': 'Airline and route not used in decision - fill level only'
    }
    
    return {
        'success': True,
        'yolo_detection': yolo_results,
        'yolo_confidence': yolo_confidence,
        'flight_info': flight_info,
        'product_name': product_name,
        'bottle_size': bottle_size,
        'bottle_condition': bottle_condition,
        'weight_check': weight_check,
        'policy': 'Fill Level Based: >= 85% reuse, >= 40% pair, < 40% discard',
        'decision': decision
    }

# ============================================================================
# WEB WRAPPER
# ============================================================================
def process_bottle_web(image_path, flight_number=None, measured_weight=None, manual_product=None, flight_lookup_func=None):
    """
    Web-compatible version - identical to process_bottle for simplicity.
    """
    return process_bottle(image_path, flight_number, measured_weight, manual_product)