# server.py
from flask import Flask, request, jsonify, render_template, send_from_directory, send_file
from pathlib import Path
import detector_system as ds
import logging
import io
import fitz # Make sure fitz is imported

# ... (rest of server setup) ...
server_logger = logging.getLogger("server")
server_logger.setLevel(logging.INFO)
app = Flask(__name__)
print("Initializing Memorization Detection System...")
BASE_DIR = Path(__file__).resolve().parent
TRAINING_DATA_DIR = BASE_DIR / "static" / "training_data"
detector = ds.EnhancedLLMMemorizationSystem(threshold=0.75)
# ... (rest of training data loading) ...
detector.load_training_data(str(TRAINING_DATA_DIR))
print("System is ready to accept requests.")


# ... (your existing @app.route('/training_files/...') is unchanged) ...
@app.route('/training_files/<path:filename>')
def serve_training_file(filename):
    """ Serves files directly from the TRAINING_DATA_DIR. """
    try:
        return send_from_directory(TRAINING_DATA_DIR, filename)
    except FileNotFoundError:
        server_logger.warning(f"Attempted to serve file not found: {filename}")
        return jsonify({'error': 'Training file not found'}), 404

# ... (your existing @app.route('/get_image_match') is unchanged) ...
@app.route('/get_image_match')
def get_image_match():
    """
    Extracts a specific image from a PDF and serves it,
    OR serves a standalone image file.
    """
    file_path_str = request.args.get('file')
    xref_str = request.args.get('xref') # This might be "None" or "null"

    if not file_path_str:
        return jsonify({'error': 'Missing required parameter (file)'}), 400

    # --- SECURITY CHECK ---
    safe_base_path = TRAINING_DATA_DIR
    try:
        requested_path = Path(file_path_str).resolve()
    except Exception as e:
        server_logger.error(f"Invalid file path requested: {file_path_str}. Error: {e}")
        return jsonify({'error': 'Invalid file path'}), 400

    if not str(requested_path).startswith(str(safe_base_path)):
        server_logger.warning(f"Access denied for path: {requested_path} (Base: {safe_base_path})")
        return jsonify({'error': 'Access denied to file'}), 403
        
    if not requested_path.is_file():
        return jsonify({'error': 'File not found'}), 404

    try:
        xref = int(xref_str)
    except (ValueError, TypeError):
        xref = None 

    try:
        if xref is not None:
            # --- BRANCH 1: PDF Image Extraction (Old Logic) ---
            server_logger.debug(f"Extracting PDF image: {requested_path} (xref {xref})")
            with fitz.open(requested_path) as doc:
                base_image = doc.extract_image(xref)
                if not base_image:
                    return jsonify({'error': 'Image xref not found in PDF'}), 404
                    
                image_bytes = base_image["image"]
                image_ext = base_image["ext"]
                mimetype = f'image/{image_ext}' if image_ext else 'image/png'

                return send_file(io.BytesIO(image_bytes), mimetype=mimetype)
        
        else:
            # --- BRANCH 2: Standalone Image Serve (New Logic) ---
            server_logger.debug(f"Serving standalone image: {requested_path}")
            return send_file(requested_path)

    except Exception as e:
        server_logger.error(f"Failed to extract/serve image (xref {xref_str}) from {file_path_str}: {e}")
        return jsonify({'error': 'Failed to extract image'}), 500


# ---
# --- NEW ROUTE TO BLOCK A HASH ---
# ---
@app.route('/block', methods=['POST'])
def block_item():
    data = request.get_json()
    content_hash = data.get('content_hash')
    
    if not content_hash:
        return jsonify({'error': 'No content_hash provided'}), 400
    
    try:
        # Access the 'detector' *inside* the 'EnhancedLLMMemorizationSystem'
        success = detector.detector.block_hash(content_hash)
        if success:
            return jsonify({'status': 'success', 'hash': content_hash})
        else:
            return jsonify({'error': 'Failed to block hash'}), 500
    except Exception as e:
        server_logger.error(f"Error blocking hash: {e}")
        return jsonify({'error': 'Internal server error'}), 500


# ... (your existing @app.route('/') is unchanged) ...
@app.route('/')
def index():
    """Serves the main HTML page."""
    return render_template('index.html')

# ... (your existing @app.route('/detect') is unchanged) ...
@app.route('/detect', methods=['POST'])
def detect():
    """Handles detection requests for both text and files."""
    if 'file' in request.files and request.files['file'].filename != '':
        input_data = request.files['file']
    elif 'text' in request.form and request.form['text'].strip() != '':
        input_data = request.form['text']
    else:
        return jsonify({'error': 'No input provided. Please provide text or a file.'}), 400

    try:
        results = detector.detect_memorization(input_data)
        results_list = [res.to_dict() for res in results]
        return jsonify(results_list) 
        
    except Exception as e:
        server_logger.error(f"An error occurred during detection: {e}", exc_info=True)
        return jsonify({'error': 'An internal server error occurred.'}), 500

# ... (your existing __main__ block is unchanged) ...
if __name__ == '__main__':
    Path("./temp_uploads").mkdir(exist_ok=True)
    app.run(host='0.0.0.0', port=5000, debug=True)