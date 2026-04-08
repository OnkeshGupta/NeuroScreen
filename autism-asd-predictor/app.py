from flask import Flask, request, jsonify
from flask_cors import CORS
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'model'))
from predict import predict, METADATA, AQ_QUESTIONS, ETHNICITIES, COUNTRIES, RELATIONS

app = Flask(__name__)
CORS(app)


@app.route('/', methods=['GET'])
def index():
    return jsonify({'service': 'ASD Screening API', 'version': '1.0.0'})


@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


@app.route('/api/metadata', methods=['GET'])
def metadata():
    return jsonify({
        'model_info':   METADATA,
        'form_options': {'ethnicities': ETHNICITIES,
                         'countries':   COUNTRIES,
                         'relations':   RELATIONS},
        'aq_questions': AQ_QUESTIONS,
    })


@app.route('/api/predict', methods=['POST'])
def predict_endpoint():
    data = request.get_json(force=True)
    if not data:
        return jsonify({'error': 'No JSON body'}), 400
    required = [f'A{i}_Score' for i in range(1, 11)] + [
        'age', 'gender', 'ethnicity', 'jundice',
        'austim', 'contry_of_res', 'used_app_before', 'relation']
    missing = [f for f in required if f not in data]
    if missing:
        return jsonify({'error': f'Missing fields: {missing}'}), 422
    for i in range(1, 11):
        data[f'A{i}_Score'] = int(data[f'A{i}_Score'])
    data['age'] = int(data['age'])
    try:
        return jsonify(predict(data))
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print('ASD API running at http://localhost:5000')
    app.run(debug=True, port=5000)