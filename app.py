from flask import Flask, request, jsonify
from flask_cors import CORS
import replicate
import os

app = Flask(__name__)
CORS(app)

def create_prompt (before_code, after_code):
    prompt = f"""
    Anda adalah seorang expert software engineer yang bertugas menulis pesan commit yang jelas dan deskriptif.
    Analisis perbedaan antara "KODE SEBELUM" dan "KODE SESUDAH" di bawah ini.
    Hasilkan hanya satu baris pesan commit yang mengikuti standar Conventional Commits tanpa penjelasan tambahan.

    {before_code}

    {after_code}
    """
 
    return prompt

def create_review_prompt(user_code):
    prompt = f"""
    Anda adalah seorang Principal Engineer di Google yang sedang melakukan code review.
    Berikan masukan yang membangun dalam bentuk poin-poin (gunakan Markdown) terhadap kode di bawah ini.
    Fokus pada: clean code, potensi bug, dan saran perbaikan best practice.

    {user_code}
    ---
    """
    return prompt

def create_story_prompt(before_code, after_code):
    prompt = f"""
    Anda adalah seorang tech writer. Jelaskan perubahan dari kode sebelum ke kode sesudah dalam bentuk narasi singkat (2-3 kalimat).
    Gunakan bahasa yang mudah dipahami seolah-olah untuk dokumentasi internal.

    {before_code}
    
    {after_code}
    ---
    """
    return prompt

@app.route ('/generate-commit', methods=['POST'])
def handle_generate_commit():
    data = request.get_json()

    print(f"Data yang diterima dari frontend: {data}")

    if not data:
        return jsonify({'error': 'Request body harus dalam format JSON'}), 400

    before_code = data.get('before_code')
    after_code = data.get('after_code')

    if not before_code and not after_code:
        return jsonify({'error': 'Kode tidak boleh kosong'}), 400

    prompt_for_ai = create_prompt(before_code, after_code)

    try:
        output_iterator = replicate.run(
            "ibm-granite/granite-3.3-8b-instruct",
            input = {
                "prompt" : prompt_for_ai,
                "max_tokens" : 512,
                "temperature": 0.6,
                "top_p": 0.9,
            }
        )
        
        commit_message = "".join(output_iterator)

    except Exception as e:
        print(f"Error calling Replicate API: {e}")
        commit_message = "Gagal menghubungi AI. Pastikan API token sudah di-set"

    return jsonify({'commit_message': commit_message.strip()})

@app.route('/review-code', methods =['POST'])
def handle_review_code():
    data = request.get_json()
    user_code = data.get('code')
    if not user_code:
        return jsonify({'error': 'kode tidak boleh kosong'}), 400
    
    prompt_for_ai = create_review_prompt(user_code)
    try:
        output_iterator = replicate.run(
            "ibm-granite/granite-3.3-8b-instruct",
            input = {
                "prompt" : prompt_for_ai,
                "max_tokens" : 512,
                "temperature": 0.6,
                "top_p": 0.9,
            }
            )
        result_text = "".join(output_iterator)

    except Exception as e:
        return jsonify({'error': str(e)}), 500
    return jsonify({'result': result_text.strip()})

@app.route('/generate-story', methods=['POST'])
def handle_generate_story():
    data = request.get_json()
    before_code = data.get('before_code')
    after_code = data.get('after_code')
    if not before_code or not after_code:
        return jsonify({'error': 'Kedua kode harus diisi'}), 400

    prompt_for_ai = create_story_prompt(before_code, after_code)
    try:
        output_iterator = replicate.run(
            "ibm-granite/granite-3.3-8b-instruct",
            input={"prompt": prompt_for_ai, "max_tokens": 1024}
        )
        result_text = "".join(output_iterator)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

    return jsonify({'result': result_text.strip()})

if __name__ == '__main__':
    if not os.getenv("REPLICATE_API_TOKEN"):
        print("Error: REPLICATE_API_TOKEN environment variable not set.")
    else:
        app.run(port=5000, debug=True)

    