import base64
import os
import random
import traceback
from certifi import contents
from flask import Flask, render_template, request, redirect, url_for, session, g, jsonify
import cv2
from werkzeug.datastructures import FileStorage
import numpy as np
from PIL import Image
from io import BytesIO
import json
from datetime import datetime
from ultralytics import YOLO
from google import genai
from werkzeug.utils import secure_filename
from elevenlabs.client import ElevenLabs
from elevenlabs import save
from dotenv import load_dotenv
import uuid # Genera IDs únicos para archivos
import time # Para el cache-buster en audio
import pandas as pd

from alcoholcody import process_bottle, process_bottle_web # Para cargar datos desde CSV

# Cargar variables de entorno
load_dotenv() 

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-super-secret-key-for-gateinventory'
app.config['UPLOAD_FOLDER'] = 'uploads' 
STATIC_DIR = os.path.join(app.root_path, 'static') 
AUDIO_DIR = os.path.join(STATIC_DIR, 'audio')
PROCESSED_IMAGES_DIR = os.path.join(STATIC_DIR, 'processed_images')

# Crea las carpetas si no existen
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(PROCESSED_IMAGES_DIR, exist_ok=True)

# --- 1. Inicialización de ElevenLabs y YOLO ---
# EN app.py

# --- NUEVAS IMPORTACIONES ---

# ---------------------------

# --- CONFIGURACIÓN DE GEMINI (Asegúrate de que la API key esté en tu .env como GEMINI_API_KEY) ---
try:
    # El cliente busca automáticamente la clave GEMINI_API_KEY en las variables de entorno
    gemini_client = genai.Client()
    GEMINI_MODEL = "gemini-2.5-flash"
    print("Cliente de Gemini inicializado para el chat.")
except Exception as e:
    print(f"Error al inicializar Gemini Client: {e}. El asistente de IA no funcionará.")
    gemini_client = None

# El resto de tu código de Flask continúa...
try:
    # Inicializa ElevenLabs directamente con la API key
    elevenlabs_client = ElevenLabs(api_key=os.getenv('ELEVENLABS_API_KEY'))
    print("Cliente de ElevenLabs inicializado correctamente.")
except Exception as e:
    print(f"Error al inicializar ElevenLabs: {e}. El audio no funcionará.")
    
# Carga del Modelo YOLO
try:
    model_path = r"InventoryGate/best.pt"
    model = YOLO(model_path) 
    print(f"Modelo YOLO cargado exitosamente desde: {model_path}")
except Exception as e:
    print(f"ERROR AL CARGAR EL MODELO: {e}. La detección fallará.")
    model = None

# --- 2. Carga de Datos CSV (Módulos simulados) ---
@app.route('/analyze-bottle', methods=['GET', 'POST'])
def analyze_bottle():
    """Alcohol bottle analysis endpoint."""
    if request.method == 'POST':
        # Get form data
        flight_number = request.form.get('flight_number', '').strip()
        weight = request.form.get('weight', '').strip()
        manual_product = request.form.get('manual_product') or None

        # Handle image: either uploaded file or captured base64
        uploaded_file = request.files.get('image')
        captured_base64 = request.form.get('image')

        save_path = None

        if uploaded_file and uploaded_file.filename != '':
            # Standard file upload
            filename = secure_filename(uploaded_file.filename)
            save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            uploaded_file.save(save_path)

        elif captured_base64 and captured_base64.startswith('data:image'):
            # Base64 image from camera
            try:
                img_data = captured_base64.split(',')[1]
                image = Image.open(BytesIO(base64.b64decode(img_data)))
                filename = f"camera_capture_{int(time.time())}.jpg"
                save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                image.save(save_path)
            except Exception as e:
                return render_template('analyze_bottle.html', error=f"Failed to process captured image: {e}")

        else:
            return render_template('analyze_bottle.html', error='Please provide an image (upload or capture).')

        # Convert weight
        try:
            measured_weight = float(weight) if weight else None
        except ValueError:
            measured_weight = None

        # Flight lookup helper
        def flight_lookup(flight_num):
            if not flight_num:
                return None
            key = str(flight_num).strip().upper()
            for fid, fdata in FLIGHTS_DB.items():
                if str(fid).strip().upper() == key:
                    return {
                        'Customer_Code': fdata.get('Customer_Code', ''),
                        'Service_Class': fdata.get('Service_Class', ''),
                        'Origin': fdata.get('Origin', ''),
                        'Destination': fdata.get('Destination', ''),
                        'policy': fdata.get('policy', 'NO_POLICY_FOUND')
                    }
            return None

        # Process bottle internally
        try:
            result = process_bottle(save_path, flight_number, measured_weight, manual_product)
        except Exception as e:
            result = {'success': False, 'error': str(e)}

        # Fallback to web wrapper if internal fails
        if not result.get('success'):
            result = process_bottle_web(
                save_path,
                flight_number,
                measured_weight,
                manual_product,
                flight_lookup_func=flight_lookup
            )

        return render_template('analysis_result.html', result=result)

    # GET request
    return render_template('analyze_bottle.html')
# Nota: Deberás crear un archivo products.csv con columnas: product_id, name, img_url
def load_flights_db(csv_path="InventoryGate/flights.csv"):   
    """Carga la información de vuelos y el menú asignado desde flights.csv."""
    flights_db = {}
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            # Convertir flight_id a string y asegurar que assigned_menu_id sea string si no es None/NaN
            flight_id = str(row['flight_id'])
            assigned_menu_id = str(row['assigned_menu_id']) if pd.notna(row['assigned_menu_id']) else None
            
            flights_db[flight_id] = {
                'route': row['route'],
                'time': row['time'],
                'assigned_menu_id': assigned_menu_id
            }
    return flights_db

def load_menus_db(csv_path="InventoryGate/menus.csv"):
    """Carga la estructura de menús (items y cantidades) desde menus.csv."""
    menus_db = {}
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        
        for menu_id, group in df.groupby('menu_id'):
            # Convertir menu_id a string
            menu_id = str(menu_id)
            
            # El nombre del menú se toma de la primera fila del grupo
            menu_name = group['menu_name'].iloc[0] 
            
            # Los items y cantidades se almacenan como un diccionario {product_id: quantity}
            items = group.set_index('product_id')['quantity'].to_dict()
            
            # Convertir product_ids a strings también
            items = {str(k): v for k, v in items.items()}
            
            menus_db[menu_id] = {
                'name': menu_name,
                'items': items
            }
    
    # Debug - Imprimir menús cargados
    print("Debug - Menus loaded:", menus_db)
    return menus_db
def load_products_db(csv_path="InventoryGate/products.csv"):
    """Carga la información de productos desde products.csv."""
    products_db = {}
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            # Convertir product_id a string
            product_id = str(row['product_id'])
            
            # Verificar si la URL de la imagen es válida
            img_url = row.get('img_url', '')
            if not img_url or 'example.com' in img_url:
                img_url = '/static/gateGroupLogo.png'
                
            products_db[product_id] = {
                'name': row['name'],
                'img_url': img_url
            }
    return products_db
# Add these functions to your app.py (after load_products_db)
FLIGHTS_DB = load_flights_db()
MENUS_DB = load_menus_db()
PRODUCTS_DB = load_products_db()
def load_inventory(csv_path="InventoryGate/inventory.csv"):
    """Carga el inventario actual desde inventory.csv."""
    inventory = {}
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            inventory[row['product_id']] = {
                'stock': int(row['stock']),
                'min_stock': int(row.get('min_stock', 5))  # Stock mínimo por defecto: 5
            }
    else:
        # Si no existe, crea un inventario inicial con stock 0
        for product_id in PRODUCTS_DB.keys():
            inventory[product_id] = {'stock': 0, 'min_stock': 5}
        save_inventory(inventory)
    return inventory

def save_inventory(inventory, csv_path="InventoryGate/inventory.csv"):
    """Guarda el inventario en inventory.csv."""
    data = []
    for product_id, info in inventory.items():
        data.append({
            'product_id': product_id,
            'stock': info['stock'],
            'min_stock': info['min_stock']
        })
    df = pd.DataFrame(data)
    df.to_csv(csv_path, index=False)

# Add this after loading PRODUCTS_DB (around line 90)
INVENTORY = load_inventory()

# Update the products route
@app.route('/products')
def products():
    product_list = []
    for product_id, product_data in PRODUCTS_DB.items():
        inventory_info = INVENTORY.get(product_id, {'stock': 0, 'min_stock': 5})
        product_list.append({
            'id': product_id,
            'name': product_data['name'],
            'img_url': product_data['img_url'],
            'stock': inventory_info['stock'],
            'min_stock': inventory_info['min_stock'],
            'is_low_stock': inventory_info['stock'] <= inventory_info['min_stock']
        })
    
    # Ordenar: bajo stock primero, luego por ID
    product_list.sort(key=lambda x: (not x['is_low_stock'], x['id']))
    
    current_list_items = session.get('checklist_items', {}) 
    return render_template('products.html', products=product_list, current_list_items=current_list_items)

# New routes for inventory management
@app.route('/inventory/update', methods=['POST'])
def update_inventory():
    """Actualiza la cantidad de stock de un producto."""
    product_id = request.form.get('product_id')
    action = request.form.get('action')  # 'increase' o 'decrease'
    amount = int(request.form.get('amount', 1))
    
    if product_id in INVENTORY:
        if action == 'increase':
            INVENTORY[product_id]['stock'] += amount
        elif action == 'decrease':
            INVENTORY[product_id]['stock'] = max(0, INVENTORY[product_id]['stock'] - amount)
        elif action == 'set':
            INVENTORY[product_id]['stock'] = amount
        
        save_inventory(INVENTORY)
    
    return redirect(url_for('products'))

@app.route('/inventory/set-min', methods=['POST'])
def set_min_stock():
    """Establece el stock mínimo de un producto."""
    product_id = request.form.get('product_id')
    min_stock = int(request.form.get('min_stock', 5))
    
    if product_id in INVENTORY:
        INVENTORY[product_id]['min_stock'] = min_stock
        save_inventory(INVENTORY)
    
    return redirect(url_for('products'))

# --- 3. Funciones Auxiliares ---

@app.context_processor
def inject_global_vars():
    """Inyecta variables globales (conteo de carrito y DB) en todas las plantillas."""
    checklist_items = session.get('checklist_items', {})
    total_count = sum(checklist_items.values())
    
    return dict(
        cart_total_count=total_count,
        PRODUCTS_DB=PRODUCTS_DB
    )
def load_post_inventory(csv_path="InventoryGate/post_inventory.csv"):
    """Carga el inventario post-vuelo desde CSV."""
    post_inventory = {}
    if os.path.exists(csv_path):
        try:
            df = pd.read_csv(csv_path)
            if not df.empty:  # Verifica si hay datos
                for _, row in df.iterrows():
                    key = f"{row['flight_id']}_{row['product_id']}"
                    post_inventory[key] = {
                        'flight_id': row['flight_id'],
                        'product_id': row['product_id'],
                        'quantity_actual': int(row['quantity_actual']),
                        'validated_at': row['validated_at'],
                        'notes': row.get('notes', ''),
                        'unloaded': row.get('unloaded', False)  # Nuevo campo para seguimiento de descarga
                    }
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            # Si el archivo está vacío o mal formateado, crea uno nuevo con las columnas correctas
            df = pd.DataFrame(columns=['flight_id', 'product_id', 'quantity_actual', 'validated_at', 'notes', 'unloaded'])
            df.to_csv(csv_path, index=False)
    else:
        # Si el archivo no existe, créalo con las columnas correctas
        df = pd.DataFrame(columns=['flight_id', 'product_id', 'quantity_actual', 'validated_at', 'notes', 'unloaded'])
        df.to_csv(csv_path, index=False)
    
    return post_inventory

def save_post_inventory(post_inventory, csv_path="InventoryGate/post_inventory.csv"):
    """Guarda el inventario post-vuelo en CSV."""
    data = []
    for key, info in post_inventory.items():
        # Si es un registro de "ready for unload", omitirlo del CSV de inventario
        if 'ready_for_unload' in info:
            continue
            
        # Solo procesar registros de inventario válidos
        if all(k in info for k in ['flight_id', 'product_id', 'quantity_actual', 'validated_at']):
            data.append({
                'flight_id': info['flight_id'],
                'product_id': info['product_id'],
                'quantity_actual': info['quantity_actual'],
                'validated_at': info['validated_at'],
                'notes': info.get('notes', ''),
                'unloaded': info.get('unloaded', False)
            })
    
    # Si hay datos para guardar, crear el DataFrame y guardarlo
    if data:
        df = pd.DataFrame(data)
        df.to_csv(csv_path, index=False)
    else:
        # Si no hay datos, crear un CSV vacío con las columnas correctas
        df = pd.DataFrame(columns=['flight_id', 'product_id', 'quantity_actual', 'validated_at', 'notes', 'unloaded'])
        df.to_csv(csv_path, index=False)

POST_INVENTORY = load_post_inventory()

# --- Admin Routes ---

@app.route('/admin')
def admin():
    """Panel de administración principal."""
    # Calcular estadísticas
    total_flights = len(FLIGHTS_DB)
    total_products = len(PRODUCTS_DB)
    total_menus = len(MENUS_DB)
    low_stock_count = sum(1 for p in INVENTORY.values() if p['stock'] <= p['min_stock'])
    
    # Vuelos recientes con validación
    flights_with_validation = []
    for flight_id, flight_data in FLIGHTS_DB.items():
        menu_id = flight_data.get('assigned_menu_id')
        if menu_id and menu_id in MENUS_DB:
            menu_items = MENUS_DB[menu_id]['items']
            
            # Verificar si tiene registro post-vuelo
            validated_items = 0
            total_items = len(menu_items)
            missing_items = []
            surplus_items = []
            
            for product_id, expected_qty in menu_items.items():
                key = f"{flight_id}_{product_id}"
                if key in POST_INVENTORY:
                    validated_items += 1
                    actual_qty = POST_INVENTORY[key]['quantity_actual']
                    
                    if actual_qty < expected_qty:
                        if product_id in PRODUCTS_DB:
                            missing_items.append({
                                'name': PRODUCTS_DB[product_id]['name'],
                                'expected': expected_qty,
                                'actual': actual_qty
                            })
                    elif actual_qty > expected_qty:
                        if product_id in PRODUCTS_DB:
                            surplus_items.append({
                                'name': PRODUCTS_DB[product_id]['name'],
                                'expected': expected_qty,
                                'actual': actual_qty
                            })
            
            status = 'pending'
            if validated_items == total_items:
                if missing_items or surplus_items:
                    status = 'issues'
                else:
                    status = 'validated'
            elif validated_items > 0:
                status = 'partial'
            
            flights_with_validation.append({
                'id': flight_id,
                'route': flight_data['route'],
                'time': flight_data['time'],
                'menu_name': MENUS_DB[menu_id]['name'],
                'status': status,
                'validated_items': validated_items,
                'total_items': total_items,
                'missing_items': missing_items,
                'surplus_items': surplus_items
            })
    
    # Ordenar por estado (pendientes primero)
    status_order = {'pending': 0, 'partial': 1, 'issues': 2, 'validated': 3}
    flights_with_validation.sort(key=lambda x: status_order[x['status']])
    
    return render_template('admin.html',
                         total_flights=total_flights,
                         total_products=total_products,
                         total_menus=total_menus,
                         low_stock_count=low_stock_count,
                         flights=flights_with_validation[:10])  # Últimos 10 vuelos

@app.route('/admin/validate-flight/<flight_id>')
def validate_flight(flight_id):
    """Página de validación post-vuelo."""
    if flight_id not in FLIGHTS_DB:
        return redirect(url_for('admin'))
    
    flight_data = FLIGHTS_DB[flight_id]
    menu_id = flight_data.get('assigned_menu_id')
    
    if not menu_id or menu_id not in MENUS_DB:
        return redirect(url_for('admin'))
    
    menu = MENUS_DB[menu_id]
    
    # Preparar lista de items con datos actuales
    items = []
    for product_id, expected_qty in menu['items'].items():
        if product_id in PRODUCTS_DB:
            key = f"{flight_id}_{product_id}"
            post_data = POST_INVENTORY.get(key, {})
            
            items.append({
                'product_id': product_id,
                'name': PRODUCTS_DB[product_id]['name'],
                'img_url': PRODUCTS_DB[product_id]['img_url'],
                'expected': expected_qty,
                'actual': post_data.get('quantity_actual', None),
                'notes': post_data.get('notes', ''),
                'validated': key in POST_INVENTORY
            })
    
    return render_template('validate_flight.html',
                         flight_id=flight_id,
                         flight=flight_data,
                         menu_name=menu['name'],
                         items=items)

@app.route('/admin/save-validation/<flight_id>', methods=['POST'])
def save_validation(flight_id):
    """Guarda los resultados de la validación post-vuelo."""
    if flight_id not in FLIGHTS_DB:
        return redirect(url_for('admin'))
    
    flight_data = FLIGHTS_DB[flight_id]
    menu_id = flight_data.get('assigned_menu_id')
    
    if not menu_id or menu_id not in MENUS_DB:
        return redirect(url_for('admin'))
    
    menu = MENUS_DB[menu_id]
    validated_at = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    # Guardar cada item validado
    for product_id in menu['items'].keys():
        quantity_key = f'quantity_{product_id}'
        notes_key = f'notes_{product_id}'
        
        if quantity_key in request.form:
            try:
                quantity_actual = int(request.form[quantity_key])
                notes = request.form.get(notes_key, '')
                
                key = f"{flight_id}_{product_id}"
                POST_INVENTORY[key] = {
                    'flight_id': flight_id,
                    'product_id': product_id,
                    'quantity_actual': quantity_actual,
                    'validated_at': validated_at,
                    'notes': notes
                }
            except ValueError:
                continue
    
    save_post_inventory(POST_INVENTORY)
    return redirect(url_for('admin'))

@app.route('/admin/export-report')
def export_report():
    """Exporta un reporte completo de inventarios."""
    report_data = []
    
    for flight_id, flight_data in FLIGHTS_DB.items():
        menu_id = flight_data.get('assigned_menu_id')
        if menu_id and menu_id in MENUS_DB:
            menu = MENUS_DB[menu_id]
            
            for product_id, expected_qty in menu['items'].items():
                if product_id in PRODUCTS_DB:
                    key = f"{flight_id}_{product_id}"
                    post_data = POST_INVENTORY.get(key, {})
                    
                    report_data.append({
                        'flight_id': flight_id,
                        'route': flight_data['route'],
                        'time': flight_data['time'],
                        'menu': menu['name'],
                        'product_id': product_id,
                        'product_name': PRODUCTS_DB[product_id]['name'],
                        'quantity_expected': expected_qty,
                        'quantity_actual': post_data.get('quantity_actual', 'No validado'),
                        'difference': post_data.get('quantity_actual', 0) - expected_qty if key in POST_INVENTORY else 'N/A',
                        'validated_at': post_data.get('validated_at', 'No validado'),
                        'notes': post_data.get('notes', '')
                    })
    
    df = pd.DataFrame(report_data)
    
    # Guardar en la carpeta static para descarga
    report_path = os.path.join(STATIC_DIR, 'inventory_report.csv')
    df.to_csv(report_path, index=False)
    
    return redirect(url_for('static', filename='inventory_report.csv'))
# EN app.py

# EN app.py

# Asegúrate de que el cliente Gemini y las bases de datos estén definidos globalmente

@app.route('/gemini/chat', methods=['POST'])
def gemini_chat():
    # Asume que gemini_client, GEMINI_MODEL, PRODUCTS_DB, MENUS_DB están definidos

    if gemini_client is None:
        return jsonify({"error": "El servicio de IA no está disponible. Revisa el log de inicio."}), 503
        
    try:
        # Intenta obtener el JSON de la solicitud POST
        data = request.get_json(force=True)
    except Exception:
        return jsonify({"error": "Solicitud mal formada (Content-Type: application/json requerido)."}), 400
        
    prompt = data.get('prompt')
    history = data.get('history', [])

    if not prompt:
        return jsonify({"error": "No se proporcionó ningún mensaje."}), 400

    # 1. CONSTRUCCIÓN DEL CONTEXTO ESTÁTICO (Menús)
    menu_info_list = []
    for menu_id, menu_data in MENUS_DB.items():
        items_list = [
            f"{qty}x {PRODUCTS_DB.get(pid, {}).get('name', 'N/D')} (ID: {pid})"
            for pid, qty in menu_data['items'].items()
        ]
        menu_info_list.append(f"Menú {menu_id} ({menu_data['name']}): Items: {', '.join(items_list)}")

    menu_context = "\n".join(menu_info_list)

    # Instrucción de Rol del Agente
    system_prompt = f"""
Eres un asistente experto en logística de catering llamado Gate Assistant para la aplicación GateInventory.
Tu objetivo es ayudar al usuario con tareas de inventario, resolución de problemas y optimización.
Tu tono debe ser conciso, profesional y orientado a soluciones. Puedes buscar informacion de internet o inferir info si es necesario.

INFORMACIÓN INTERNA DE MENÚS Y COMPOSICIÓN:
{menu_context}
"""
    
    # 2. CONSTRUCCIÓN DE LA LLAMADA Y DEFINICIÓN DE HERRAMIENTAS
    
    # Añadir el mensaje actual del usuario al historial
    contents = history 
    contents.append({"role": "user", "parts": [{"text": prompt}]})
    
    # Definir la herramienta de stock
    tools = [
        get_current_inventory_status # La función que revisa el stock
    ]

    try:
        # 3. PRIMERA LLAMADA: Determinar si se necesita una herramienta
        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=contents,
            config={
                "system_instruction": system_prompt,
                "temperature": 0.3,
                "tools": tools
            }
        )
        
        # --- Lógica de la Respuesta ---
        model_response_text = response.text

        # 4. MANEJO DEL FUNCTION CALLING
        if response.function_calls:
            print("Agente solicitó ejecutar una función: get_current_inventory_status")
            
            function_call = response.function_calls[0]
            function_name = function_call.name
            
            if function_name == "get_current_inventory_status":
                function_result = get_current_inventory_status()
                
                # 5. SEGUNDA LLAMADA: Enviar el resultado de la función de vuelta a Gemini
                
                # 5a. Añadir la llamada a función (para el contexto)
                contents.append({
                    "role": "function",
                    "parts": [
                        {"functionResponse": {"name": function_name, "response": function_result}}
                    ]
                })
                
                # 5b. Llamar de nuevo para obtener la respuesta final basada en el resultado
                second_response = gemini_client.models.generate_content(
                    model=GEMINI_MODEL,
                    contents=contents
                )
                
                # Actualizar el texto de la respuesta con la respuesta final de la segunda llamada
                model_response_text = second_response.text

        # 6. ACTUALIZAR HISTORIAL PARA EL CLIENTE (CORRECCIÓN DE SERIALIZACIÓN)

        # Añadir la respuesta final de texto del modelo al historial
        contents.append({"role": "model", "parts": [{"text": model_response_text}]})
        
        # 7. Devolver la respuesta al frontend
        return jsonify({
            "response": model_response_text,
            "new_history": contents # Contiene solo diccionarios JSON serializables
        })

    except Exception as e:
        print(f"Error CRÍTICO al llamar a la API de Gemini: {e}")
        return jsonify({
            "error": "Fallo al generar la respuesta de la IA. Revisa el log del servidor."
        }), 500
def get_current_inventory_status():
    """
    Obtiene el stock actual de todos los productos y los reporta como una lista.
    El propósito es permitir que el agente de IA tome decisiones basadas en el stock real.
    """
    inventory_report = []
    
    # Asume que INVENTORY y PRODUCTS_DB son accesibles globalmente
    for product_id, stock_info in INVENTORY.items():
        name = PRODUCTS_DB.get(product_id, {}).get('name', 'Producto Desconocido')
        
        inventory_report.append({
            "product_name": name,
            "product_id": product_id,
            "current_stock": stock_info['stock'],
            "min_stock_level": stock_info['min_stock']
        })
        
    # Devolver el informe como un JSON serializable (lista de diccionarios)
    return inventory_report
@app.route('/unload-flights')
def unload_flights():
    """Muestra la lista de vuelos listos para descarga."""
    flights_to_unload = []
    
    for flight_id, flight_data in FLIGHTS_DB.items():
        menu_id = flight_data.get('assigned_menu_id')
        if menu_id and menu_id in MENUS_DB:
            # Verificar si el vuelo está marcado como listo para descarga
            ready_key = f"flight_{flight_id}_ready"
            if ready_key in POST_INVENTORY and POST_INVENTORY[ready_key].get('ready_for_unload', False):
                # Verificar estado de descarga
                menu_items = MENUS_DB[menu_id]['items']
                is_completed = True
                
                for product_id in menu_items.keys():
                    key = f"{flight_id}_{product_id}"
                    if key in POST_INVENTORY and POST_INVENTORY[key].get('unloaded', False) is False:
                        is_completed = False
                        break
                
                # Añadir el vuelo a la lista si está listo para descarga
                flights_to_unload.append({
                    'id': flight_id,
                    'route': flight_data['route'],
                    'time': flight_data['time'],
                    'menu_name': MENUS_DB[menu_id]['name'],
                    'status': 'completed' if is_completed else 'pending'
                })
    
    return render_template('unload_flights.html', flights=flights_to_unload)

  

@app.route('/unload/<flight_id>', methods=['GET', 'POST'])
def start_unload(flight_id):
    """Inicia o continúa el proceso de descarga de un vuelo."""
    if flight_id not in FLIGHTS_DB:
        return redirect(url_for('unload_flights'))
    
    flight_data = FLIGHTS_DB[flight_id]
    menu_id = flight_data.get('assigned_menu_id')
    
    if not menu_id or menu_id not in MENUS_DB:
        return redirect(url_for('unload_flights'))
    
    # Preparar lista de items para descargar
    menu = MENUS_DB[menu_id]
    unload_items = []
    for product_id, quantity in menu['items'].items():
        if product_id in PRODUCTS_DB:
            key = f"{flight_id}_{product_id}"
            unload_items.append({
                'id': product_id,
                'name': PRODUCTS_DB[product_id]['name'],
                'quantity': quantity,
                'unloaded': POST_INVENTORY.get(key, {}).get('unloaded', False)
            })
    
    # Filtrar items pendientes y completados
    pending_items = [item for item in unload_items if not item['unloaded']]
    unloaded_items = [item for item in unload_items if item['unloaded']]
    
    # Si no hay items pendientes, redirigir a la lista de vuelos
    if not pending_items:
        return redirect(url_for('unload_flights'))
    
    current_item = pending_items[0]
    # Añadir la URL de la imagen del producto
    if current_item['id'] in PRODUCTS_DB:
        current_item['img_url'] = PRODUCTS_DB[current_item['id']].get('img_url', '/static/gateGroupLogo.png')
    
    item_index = len(unloaded_items)
    total_items = len(unload_items)
    
    if request.method == 'POST':
        try:
            if 'image' not in request.files:
                return redirect(request.url)
            
            uploaded_image = request.files['image']
            if uploaded_image.filename == '':
                return redirect(request.url)
            
            # Procesar la imagen para verificar la descarga
            present, missing, overstock_items, processed_image_url = scan_image_for_items(uploaded_image, [current_item])
            
            if present:
                # Marcar el item como descargado
                key = f"{flight_id}_{current_item['id']}"
                if key in POST_INVENTORY:
                    POST_INVENTORY[key]['unloaded'] = True
                    save_post_inventory(POST_INVENTORY)
                
                # Actualizar el inventario
                if current_item['id'] in INVENTORY:
                    INVENTORY[current_item['id']]['stock'] += current_item['quantity']
                    save_inventory(INVENTORY)
                
                # Redirigir para continuar con el siguiente item
                return redirect(url_for('start_unload', flight_id=flight_id))
            
            # Si no se encontró el item, mostrar error
            return render_template(
                'unload_flight.html',
                flight=flight_data,
                current_item=current_item,
                processed_image_url=processed_image_url,
                message="No se encontró el item correctamente. Por favor, reintenta.",
                item_index=item_index,
                total_items=total_items,
                unloaded_items=unloaded_items,
                pending_items=pending_items
            )
            
        except Exception as e:
            print(f"Error durante la descarga: {e}")
            return redirect(url_for('start_unload', flight_id=flight_id))
    
    # Generar audio para instrucción
    instruction_audio_url = generate_audio_for_item(
        current_item['name'],
        current_item['id'],
        current_item['quantity']
    )
    
    return render_template(
        'unload_flight.html',
        flight=flight_data,
        current_item=current_item,
        audio_url=instruction_audio_url,
        processed_image_url=None,
        message=None,
        item_index=item_index,
        total_items=total_items,
        unloaded_items=unloaded_items,
        pending_items=pending_items
    )

@app.route('/admin/stock-report')
def stock_report():
    """Reporte de stock actual."""
    stock_data = []
    
    for product_id, product_info in PRODUCTS_DB.items():
        inventory_info = INVENTORY.get(product_id, {'stock': 0, 'min_stock': 5})
        
        stock_data.append({
            'product_id': product_id,
            'name': product_info['name'],
            'current_stock': inventory_info['stock'],
            'min_stock': inventory_info['min_stock'],
            'status': 'Bajo' if inventory_info['stock'] <= inventory_info['min_stock'] else 'OK'
        })
    
    return render_template('stock_report.html', stock_data=stock_data)

def generate_audio_for_item(item_name, item_id, quantity, overstock=None):
    """Genera audio de instrucción y advertencia de sobrantes."""
    if not elevenlabs_client:
        return None
    
    # Mensaje base
    text_to_speak = f"Ve a recoger {quantity} {item_name} en el pasillo {item_id}."
    
    # Si hay sobrantes, añadir advertencia simplificada
    if overstock and isinstance(overstock, dict) and any(qty > 0 for qty in overstock.values()):
        # Crear un identificador único para la situación de sobrantes
        overstock_str = "_".join(f"{item}-{qty}" for item, qty in sorted(overstock.items()) if qty > 0)
        # Mensaje de voz simplificado
        text_to_speak += " ¡Atención! Hay elementos de más, favor de regresarlos."
        # Usar un nombre de archivo único que incluya información de sobrantes
        audio_filename = f"{item_id.replace('-', '')}_{quantity}_over_{overstock_str}.mp3"
    else:
        # Nombre de archivo normal para caso sin sobrantes
        audio_filename = f"{item_id.replace('-', '')}_{quantity}.mp3"
    
    audio_save_path = os.path.join(AUDIO_DIR, audio_filename)
    
    # Siempre generar nuevo audio si hay sobrantes para asegurar mensaje actualizado
    if not os.path.exists(audio_save_path) or (overstock and isinstance(overstock, dict) and any(qty > 0 for qty in overstock.values())):
        try:
            print(f"Generando audio para mensaje: {text_to_speak}")
            audio_data = elevenlabs_client.text_to_speech.convert(
                text=text_to_speak,
                voice_id="JBFqnCBsd6RMkjVDRZzb",
                model_id="eleven_multilingual_v2",
                output_format="mp3_44100_128"
            )
            save(audio_data, audio_save_path)
            print(f"Audio guardado en: {audio_save_path}")
        except Exception as e:
            print(f"Error al generar audio: {e}")
            return None
    audio_save_path = os.path.join(AUDIO_DIR, audio_filename)
    
    if not os.path.exists(audio_save_path):
        try:
            audio_data = elevenlabs_client.text_to_speech.convert(
                text=text_to_speak,
                voice_id="JBFqnCBsd6RMkjVDRZzb",
                model_id="eleven_multilingual_v2",
                output_format="mp3_44100_128"
            )
            save(audio_data, audio_save_path)
        except Exception as e:
            return None
    
    cache_buster = f"?v={int(time.time())}"
    return url_for('static', filename=f'audio/{audio_filename}') + cache_buster

# EN app.py

# EN app.py

# EN app.py

# --- FUNCIÓN DE ESCANEO Y CONTRASTE (MODIFICADA PARA CONTEXTO COMPLETO) ---
# Replace the ENTIRE scan_image_for_items function in your app.py with this:

# Replace the ENTIRE scan_image_for_items function in your app.py with this:

# Replace the ENTIRE scan_image_for_items function in your app.py with this:

# Replace the ENTIRE scan_image_for_items function in your app.py with this:

def scan_image_for_items(uploaded_image, current_checklist_item, full_required_items, already_collected_items=None):
    """
    Escanea la imagen, contrasta con el item actual, y verifica sobrantes.
    IGNORA COMPLETAMENTE items que ya fueron recolectados anteriormente.
    Solo reporta como sobrante items que NO están en la checklist.

    Args:
        uploaded_image: El objeto FileStorage de la imagen.
        current_checklist_item: El diccionario del item actual a verificar (ej: {'id': 'G-01', ...}).
        full_required_items: Un diccionario {product_name: total_quantity} de TODOS los items
                                en la checklist original.
        already_collected_items: Un diccionario {product_name: quantity} de items ya recolectados.
    """
    if model is None:
        print("Error: Modelo YOLO no disponible")
        return False, [current_checklist_item], {}, None
    
    # Inicializar already_collected_items si no se proporciona
    if already_collected_items is None:
        already_collected_items = {}

    # --- A. Leer y preparar la imagen ---
    img_original = None
    img_with_detections = None
    img_for_detection = None
    processed_image_url = None

    try:
        filestr = uploaded_image.read()
        npimg = np.frombuffer(filestr, np.uint8)
        img_original = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
        if img_original is None: 
            raise ValueError("No se pudo decodificar la imagen")
        img_with_detections = img_original.copy()
        img_for_detection = img_original.copy()
        height, width = img_for_detection.shape[:2]
        print(f"Dimensiones originales: {width}x{height}")

    except Exception as e:
        print(f"Error al leer/preparar la imagen: {str(e)}")
        return False, [current_checklist_item], {}, None

    # --- B. Detección y Conteo ---
    class_counts = {}
    try:
        results = model(img_for_detection, conf=0.1)
        DEFAULT_CONF = 0.3
        CANELITA_CONF = 0.35

        scale_x = img_with_detections.shape[1] / img_for_detection.shape[1]
        scale_y = img_with_detections.shape[0] / img_for_detection.shape[0]

        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1_det, y1_det, x2_det, y2_det = map(int, box.xyxy[0])
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                cls_name = model.names[cls_id]

                # Lógica de Filtro
                passes_filter = (cls_name == "canelita" and conf >= CANELITA_CONF) or \
                                (cls_name != "canelita" and conf >= DEFAULT_CONF)
                
                # Dibujo
                x1, y1 = int(x1_det * scale_x), int(y1_det * scale_y)
                x2, y2 = int(x2_det * scale_x), int(y2_det * scale_y)
                color = (0, 255, 0) if passes_filter else (0, 0, 255)
                cv2.rectangle(img_with_detections, (x1, y1), (x2, y2), color, 2)
                
                label = f"{cls_name} {conf:.2f}"
                if not passes_filter: 
                    label += " (Bajo conf.)"
                (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(img_with_detections, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
                cv2.putText(img_with_detections, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                # Conteo
                if passes_filter:
                    cls_name_lower = cls_name.lower()
                    class_counts[cls_name_lower] = class_counts.get(cls_name_lower, 0) + 1

    except Exception as e:
        print(f"Error durante la detección/dibujo: {str(e)}")
        traceback.print_exc()
        return False, [current_checklist_item], {}, None

    # --- C. Contraste y Cálculo de Sobrantes (IGNORA ITEMS YA RECOLECTADOS) ---
    present_items = []
    missing_items = []
    overstock_items = {}

    # 1. Verificar el item actual
    current_required_name = current_checklist_item['name'].lower()
    current_required_qty = current_checklist_item['quantity']
    current_detected_qty = class_counts.get(current_required_name, 0)

    is_current_item_present = current_detected_qty >= current_required_qty

    if is_current_item_present:
        present_items.append(current_checklist_item)
    elif current_detected_qty > 0:
        present_items.append({**current_checklist_item, 'quantity': current_detected_qty})
        missing_items.append({**current_checklist_item, 'quantity': current_required_qty - current_detected_qty})
    else:
        missing_items.append(current_checklist_item)

    # 2. Calcular sobrantes - SOLO items que NO están en la checklist EN ABSOLUTO
    #    IGNORAMOS completamente cualquier item que ya fue recolectado
    print(f"\n{'='*60}")
    print(f"ANÁLISIS DE SOBRANTES (Ignorando items ya recolectados)")
    print(f"{'='*60}")
    
    for detected_name, detected_qty in class_counts.items():
        print(f"\n🔍 Detectado: {detected_name} (cantidad: {detected_qty})")
        
        # ¿Este item ya fue recolectado antes? → IGNORAR COMPLETAMENTE
        if detected_name in already_collected_items and already_collected_items[detected_name] > 0:
            print(f"   ℹ️ IGNORADO: Ya fue recolectado en paso anterior ({already_collected_items[detected_name]} unidades)")
            print(f"      → No se considera para validación de sobrantes")
            continue
        
        # ¿Este item está en la checklist?
        if detected_name not in full_required_items:
            # NO está en la checklist = ES SOBRANTE
            overstock_items[detected_name] = detected_qty
            print(f"   ❌ SOBRANTE: Este item NO está en la checklist")
            continue
        
        # Está en la checklist y NO ha sido recolectado aún
        total_required = full_required_items[detected_name]
        print(f"   📋 Item válido en checklist (requiere: {total_required})")
        
        # Solo verificamos si excede lo requerido PARA ESTE ITEM ESPECÍFICO
        # (sin contar lo ya recolectado, porque eso ya lo ignoramos arriba)
        if detected_name == current_required_name:
            # Es el item actual, ya lo verificamos arriba
            print(f"   ✅ Es el item actual - validación principal aplicada")
        else:
            # Es un item futuro de la checklist que apareció temprano
            if detected_qty > total_required:
                excess = detected_qty - total_required
                overstock_items[detected_name] = excess
                print(f"   ⚠️ EXCESO: Detectado {detected_qty}, solo se requieren {total_required} (exceso: {excess})")
            else:
                print(f"   ℹ️ Item futuro detectado anticipadamente (OK, dentro del límite)")

    print(f"\n{'='*60}")
    print(f"RESULTADO FINAL:")
    print(f"  ✓ Item actual ({current_required_name}) presente: {is_current_item_present}")
    print(f"  ✓ Items REALMENTE sobrantes: {overstock_items if overstock_items else 'Ninguno'}")
    print(f"{'='*60}\n")

    # --- D. Guardar la imagen ---
    try:
        footer_height = 80
        footer = np.ones((footer_height, img_with_detections.shape[1], 3), dtype=np.uint8) * 255
        detected_summary = f"Detectados: {sum(class_counts.values())}"
        still_needed = sum(full_required_items.values()) - sum(already_collected_items.values())
        required_summary = f"Aun faltan: {still_needed}"
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        cv2.putText(footer, detected_summary, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        cv2.putText(footer, required_summary, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        ts_x_pos = max(10, footer.shape[1] - 280)
        cv2.putText(footer, timestamp, (ts_x_pos, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        
        final_image = np.vstack([img_with_detections, footer])
        processed_filename = f"scan_{uuid.uuid4().hex}.jpg"
        processed_image_path = os.path.join(PROCESSED_IMAGES_DIR, processed_filename)
        save_success = cv2.imwrite(processed_image_path, final_image)
        
        if not save_success: 
            raise Exception("cv2.imwrite falló")
            
        processed_image_url = url_for('static', filename=f'processed_images/{processed_filename}')

    except Exception as e:
        print(f"Error al guardar la imagen procesada: {str(e)}")
        return is_current_item_present, missing_items, overstock_items, None

    return is_current_item_present, missing_items, overstock_items, processed_image_url
@app.route('/')
def index():
    return render_template('index.html', is_home=True) 


@app.route('/list/add', methods=['POST'])
def add_to_list():
    product_id = request.form.get('product_id')
    current_list = session.get('checklist_items', {}) 
    if product_id in PRODUCTS_DB:
        current_list[product_id] = current_list.get(product_id, 0) + 1
        session['checklist_items'] = current_list
    return redirect(url_for('products'))

@app.route('/list/clear')
def clear_list():
    session.pop('checklist_items', None)
    session.pop('processed_image_history', None)
    return redirect(url_for('index'))

@app.route('/checklist')
def checklist():
    checklist_data = session.get('checklist_items', {}) 
    checklist_items = []
    
    # Pre-generación de audio y construcción de lista
    for item_id, quantity in checklist_data.items():
        if item_id in PRODUCTS_DB:
            item_data = {
                "id": item_id, 
                "name": PRODUCTS_DB[item_id]['name'],
                "quantity": quantity
            }
            checklist_items.append(item_data)
            generate_audio_for_item(item_data['name'], item_data['id'], item_data['quantity'])
            
    session['current_checklist_full'] = checklist_items
    session['processed_image_history'] = [] 
    return render_template('checklist.html', checklist_items=checklist_items)

# EN app.py

@app.route('/pick/<int:item_index>', methods=['GET', 'POST'])
def pick_item(item_index):
    # Obtiene la lista completa de items de la sesión
    checklist = session.get('current_checklist_full', [])
    
    if item_index >= len(checklist):
        return redirect(url_for('results'))

    current_item = checklist[item_index]
    
    # Añadir img_url a current_item
    if current_item['id'] in PRODUCTS_DB:
        current_item['img_url'] = PRODUCTS_DB[current_item['id']].get('img_url', '/static/gateGroupLogo.png')

    # --- Lógica POST ---
    if request.method == 'POST':
        try:
            # --- Decodificación de Base64 ---
            uploaded_file_data = request.form.get('image')
            if not uploaded_file_data or not uploaded_file_data.startswith('data:image'):
                return redirect(request.url)
            try:
                base64_data = uploaded_file_data.split(',')[1]
                image_bytes = base64.b64decode(base64_data)
                uploaded_image = FileStorage(stream=BytesIO(image_bytes), filename='capture.jpg', content_type='image/jpeg')
            except Exception as e:
                print(f"Error crítico al decodificar Base64: {e}")
                return redirect(request.url)

            print(f"\n{'='*50}")
            print(f"PROCESANDO ITEM {item_index + 1}: {current_item['name']}")
            print(f"{'='*50}")

            # --- Preparar datos para el escaneo ---
            # 1. Diccionario de TODOS los items requeridos (usando nombres en lowercase)
            full_required_dict = {}
            for item in checklist:
                item_name_lower = item['name'].lower()
                full_required_dict[item_name_lower] = full_required_dict.get(item_name_lower, 0) + item['quantity']
            
            # 2. Diccionario de items ya recolectados (todos los anteriores al actual)
            already_collected_dict = {}
            for i in range(item_index):
                prev_item = checklist[i]
                item_name_lower = prev_item['name'].lower()
                already_collected_dict[item_name_lower] = already_collected_dict.get(item_name_lower, 0) + prev_item['quantity']
            
            print(f"Total requerido en checklist: {full_required_dict}")
            print(f"Ya recolectado hasta ahora: {already_collected_dict}")

            # 3. Llamar a la función de escaneo con el nuevo parámetro
            is_present, missing_info, overstock_items, processed_image_url = scan_image_for_items(
                uploaded_image,
                current_item,
                full_required_dict,
                already_collected_dict
            )

            # --- Guarda el historial ---
            processed_history = session.get('processed_image_history', [])
            processed_history.append({
                'item_name': current_item['name'],
                'item_id': current_item['id'],
                'status': 'success' if is_present and not overstock_items else 'failed',
                'image_url': processed_image_url,
                'overstock': overstock_items
            })
            session['processed_image_history'] = processed_history

            # --- Lógica de Flujo ---
            has_real_overstock = overstock_items and any(qty > 0 for qty in overstock_items.values())

            if is_present and not has_real_overstock:
                # ÉXITO TOTAL: Item presente y sin sobrantes
                print("✅ Item verificado correctamente. Avanzando...")
                return redirect(url_for('pick_item', item_index=item_index + 1))

            elif is_present and has_real_overstock:
                # FALLO PARCIAL: Item presente pero hay sobrantes
                print(f"⚠️ Items sobrantes detectados: {overstock_items}")
                overstock_msg_parts = [f"{qty} {item}" for item, qty in overstock_items.items() if qty > 0]
                warning_message = "ERROR: Item correcto, pero hay items de MÁS que no deberían estar: " + ", ".join(overstock_msg_parts)
                instruction_audio_url = generate_audio_for_item(current_item['name'], current_item['id'], current_item['quantity'])
                return render_template('pick_item.html', 
                                     item=current_item, 
                                     item_index=item_index, 
                                     audio_url=instruction_audio_url, 
                                     processed_image_url=processed_image_url, 
                                     message=warning_message, 
                                     total_items=len(checklist))

            else:
                # FALLO: Item no encontrado
                print("❌ Item requerido no encontrado")
                instruction_audio_url = generate_audio_for_item(current_item['name'], current_item['id'], current_item['quantity'])
                return render_template('pick_item.html', 
                                     item=current_item, 
                                     item_index=item_index, 
                                     audio_url=instruction_audio_url, 
                                     processed_image_url=processed_image_url, 
                                     message="No se encontró el item requerido. Por favor, reintenta.", 
                                     total_items=len(checklist))

        except Exception as e:
            print(f"❌ ERROR CRÍTICO EN /pick: {e}")
            traceback.print_exc()
            return redirect(url_for('pick_item', item_index=item_index))

    # --- Lógica GET ---
    print(f"Cargando página para item {item_index + 1}: {current_item['name']}")
    instruction_audio_url = generate_audio_for_item(current_item['name'], current_item['id'], current_item['quantity'])
    return render_template('pick_item.html', 
                         item=current_item, 
                         item_index=item_index, 
                         audio_url=instruction_audio_url, 
                         processed_image_url=None, 
                         message=None, 
                         total_items=len(checklist))
@app.route('/flights')
def flights():
    """Muestra la lista de vuelos disponibles."""
    flights_list = []
    for flight_id, flight_data in FLIGHTS_DB.items():
        flight_info = {
            'id': flight_id,
            'route': flight_data['route'],
            'time': flight_data['time'],
            'assigned_menu_id': flight_data.get('assigned_menu_id')
        }
        
        # Añadir información del menú si está asignado
        menu_id = flight_data.get('assigned_menu_id')
        if menu_id and menu_id in MENUS_DB:
            menu_data = MENUS_DB[menu_id]
            flight_info['menu_name'] = menu_data['name']
            flight_info['menu_items_count'] = len(menu_data['items'])
        
        flights_list.append(flight_info)
    
    print("Debug - Flights List:", flights_list)  # Para debugging
    return render_template('flights.html', flights=flights_list, menus=MENUS_DB)
@app.route('/flight/assign', methods=['POST'])
def assign_flight_menu():
    """
    Recibe el flight_id y menu_id, inicializa la checklist y redirige.
    """
    flight_id = request.form.get('flight_id')
    menu_id = request.form.get('menu_id')
    
    # 1. Validación de datos
    if not flight_id or not menu_id or menu_id not in MENUS_DB:
        print("Error: Vuelo o menú inválido.")
        return redirect(url_for('flights'))
    
    # Actualizar el menú asignado en FLIGHTS_DB
    flight_id = str(flight_id)  # Asegurarnos que sea string
    if flight_id in FLIGHTS_DB:
        FLIGHTS_DB[flight_id]['assigned_menu_id'] = menu_id
        # Guardar los cambios en el archivo CSV
        df = pd.DataFrame([
            {
                'flight_id': fid,
                'route': data['route'],
                'time': data['time'],
                'assigned_menu_id': data['assigned_menu_id']
            }
            for fid, data in FLIGHTS_DB.items()
        ])
        df.to_csv("flights.csv", index=False)
        print(f"Menú {menu_id} asignado al vuelo {flight_id}")
    else:
        print(f"Error: Vuelo {flight_id} no encontrado en FLIGHTS_DB")
        return redirect(url_for('flights'))

    # Guardar el flight_id en la sesión
    session['current_flight_id'] = flight_id

    menu_data_raw = MENUS_DB[menu_id]['items']
    
    # 2. Inicializa la lista de la sesión con los items y cantidades
    # Esta es la lista que se usa para el conteo decreciente
    session['checklist_items'] = menu_data_raw 
    
    # 3. Pre-genera la lista completa para el asistente (con nombres, para la vista)
    checklist_items = []
    for item_id, quantity in menu_data_raw.items():
        if item_id in PRODUCTS_DB:
            item_data = {
                "id": item_id, 
                "name": PRODUCTS_DB[item_id]['name'],
                "quantity": quantity
            }
            checklist_items.append(item_data)
            # Pre-generar audio si es necesario
            # generate_audio_for_item(item_data['name'], item_data['id'], item_data['quantity'])

    session['current_checklist_full'] = checklist_items
    session['processed_image_history'] = [] 
    
    # 4. Redirige a la página de la checklist para iniciar la recolección
    return redirect(url_for('checklist'))
@app.route('/results')
def results():
    processed_image_history = session.get('processed_image_history', [])
    flight_id = session.get('current_flight_id')
    
    # Lógica de Resumen
    checklist = session.get('current_checklist_full', [])
    present_items = []
    missing_items = []
    skipped_items = session.get('skipped_items', [])
    items_encontrados = [entry['item_name'] for entry in processed_image_history if entry['status'] == 'success']
    
    for item in checklist:
        if item['name'] in items_encontrados and item['id'] not in skipped_items:
            present_items.append(item)
        else:
            missing_items.append(item)

    session['results'] = {
        'present': present_items,
        'missing': missing_items,
        'skipped': skipped_items
    }
    results_data = session.get('results')
    
    if not results_data and not processed_image_history:
        return redirect(url_for('index'))
    
    # Marcar automáticamente el vuelo como listo para descarga
    if flight_id and flight_id in FLIGHTS_DB:
        key = f"flight_{flight_id}_ready"
        POST_INVENTORY[key] = {
            'flight_id': flight_id,
            'ready_for_unload': True,
            'marked_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        save_post_inventory(POST_INVENTORY)
        
    return render_template(
        'results.html', 
        results=results_data,
        image_history=processed_image_history
    )

@app.route('/mark-flight-ready', methods=['POST'])
def mark_flight_ready():
    """Marca un vuelo como listo para descarga."""
    flight_id = request.form.get('flight_id')
    if not flight_id:
        # Si no viene en el form, intentar obtenerlo de la sesión
        flight_id = session.get('current_flight_id')

    if flight_id and flight_id in FLIGHTS_DB:
        print(f"Marcando vuelo {flight_id} como listo para descarga")
        # Marcar el vuelo como listo para descarga
        key = f"flight_{flight_id}_ready"
        POST_INVENTORY[key] = {
            'flight_id': flight_id,
            'ready_for_unload': True,
            'marked_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        save_post_inventory(POST_INVENTORY)
        return redirect(url_for('unload_flights'))  # Redirigir a la lista de descargas
    else:
        print(f"Error: No se pudo marcar el vuelo para descarga. flight_id: {flight_id}")
    return redirect(url_for('results'))

if __name__ == '__main__':
    app.run(debug=True, host="0.0.0.0")