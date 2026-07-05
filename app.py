from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
import os
import warnings

app = Flask(__name__)

feature_translations = {
    'age': 'Usia',
    'gender': 'Jenis Kelamin',
    'bmi': 'Indeks Massa Tubuh',
    'blood_pressure': 'Tekanan Darah',
    'systolic_blood_pressure': 'Tekanan Darah Sistolik',
    'diastolic_blood_pressure': 'Tekanan Darah Diastolik',
    'fasting_glucose_level': 'Gula Darah Puasa',
    'insulin_level': 'Tingkat Insulin',
    'HbA1c_level': 'Tingkat HbA1c',
    'cholesterol_level': 'Tingkat Kolesterol',
    'triglycerides_level': 'Tingkat Trigliserida',
    'physical_activity_level': 'Tingkat Aktivitas Fisik',
    'daily_calorie_intake': 'Asupan Kalori Harian',
    'sugar_intake_grams_per_day': 'Asupan Gula per Hari (gram)',
    'sleep_hours': 'Jam Tidur Harian',
    'stress_level': 'Tingkat Stres',
    'family_history_diabetes': 'Riwayat Diabetes Keluarga',
    'waist_circumference_cm': 'Lingkar Pinggang (cm)',
    'smoking_status': 'Status Merokok',
    'alcohol_consumption': 'Konsumsi Alkohol',
    'salt_intake': 'Asupan Garam',
    'family_history_hypertension': 'Riwayat Hipertensi Keluarga',
    'heart_rate': 'Detak Jantung',
    # Hypertension model features
    'Age': 'Usia',
    'Salt_Intake': 'Asupan Garam',
    'Stress_Score': 'Skor Stres',
    'Sleep_Duration': 'Durasi Tidur',
    'BMI': 'Indeks Massa Tubuh',
    'BP_History_Normal': 'Riwayat TD Normal',
    'BP_History_Prehypertension': 'Riwayat TD Prahipertensi',
    'Medication_Beta Blocker': 'Obat Beta Blocker',
    'Medication_Diuretic': 'Obat Diuretik',
    'Medication_Other': 'Obat Lainnya',
    'Family_History_Hypertension_Yes': 'Riwayat Hipertensi Keluarga',
    'Exercise_Level_Low': 'Olahraga Tingkat Rendah',
    'Exercise_Level_Moderate': 'Olahraga Tingkat Sedang',
    'Smoking_Status_Smoker': 'Status Perokok Aktif',
}

feature_descriptions = {
    'age': 'Usia Anda saat ini dalam hitungan tahun.',
    'gender': 'Jenis kelamin biologis Anda.',
    'bmi': 'Body Mass Index (Berat badan dalam kg dibagi kuadrat tinggi badan dalam meter).',
    'blood_pressure': 'Tekanan darah secara umum (Sistolik/Diastolik).',
    'systolic_blood_pressure': 'Angka pertama tekanan darah (saat jantung memompa darah).',
    'diastolic_blood_pressure': 'Angka kedua tekanan darah (saat jantung beristirahat).',
    'fasting_glucose_level': 'Kadar gula darah setelah berpuasa ±8 jam. Menunjukkan baseline gula darah.',
    'insulin_level': 'Kadar hormon insulin. Tingkat tinggi bisa menandakan resistensi insulin.',
    'HbA1c_level': 'Rata-rata gula darah selama 2-3 bulan terakhir.',
    'cholesterol_level': 'Total lemak kolesterol di dalam darah.',
    'triglycerides_level': 'Jenis lemak dalam darah dari kalori ekstra yang belum terbakar.',
    'physical_activity_level': 'Tingkat aktivitas fisik dan olahraga yang rutin dilakukan.',
    'daily_calorie_intake': 'Estimasi total kalori harian dari makanan dan minuman.',
    'sugar_intake_grams_per_day': 'Estimasi jumlah gula (dalam gram) yang dikonsumsi per hari.',
    'sleep_hours': 'Rata-rata lama waktu tidur per malam.',
    'stress_level': 'Tingkat tekanan emosional/psikologis (skala 1–10).<br><ul style="margin-top:4px; padding-left:16px; margin-bottom:0;"><li><strong>1–3 (Rendah):</strong> Perasaan tenang, terkendali, dan rileks.</li><li><strong>4–6 (Sedang):</strong> Stres aktivitas sehari-hari (pekerjaan/tugas) namun masih bisa dikelola.</li><li><strong>7–10 (Tinggi):</strong> Stres berat, cemas berlebih, atau <i>burnout</i>. Fase ini memicu hormon kortisol & adrenalin yang bisa menyempitkan pembuluh darah secara kronis.</li></ul>',
    'family_history_diabetes': 'Apakah ada orang tua atau saudara kandung yang memiliki diabetes?',
    'waist_circumference_cm': 'Ukuran lingkar pinggang. Penumpukan lemak perut berkaitan dengan risiko diabetes.',
    'smoking_status': 'Kebiasaan merokok Anda.',
    'alcohol_consumption': 'Kebiasaan mengonsumsi alkohol secara rutin.',
    'salt_intake': 'Tingkat konsumsi makanan asin atau bersodium tinggi.',
    'family_history_hypertension': 'Apakah ada orang tua atau saudara kandung yang memiliki darah tinggi?',
    'heart_rate': 'Jumlah detak jantung per menit (bpm) saat istirahat.',
    # Hypertension model features
    'Age': 'Usia Anda saat ini dalam hitungan tahun.',
    'Salt_Intake': 'Estimasi jumlah asupan garam harian Anda dalam gram.<br><ul style="margin-top:4px; padding-left:16px; margin-bottom:0;"><li><strong>0–5g (Rendah):</strong> Aman & ideal sesuai standar WHO (kurang dari 1 sendok teh).</li><li><strong>6–10g (Sedang):</strong> Berlebih dan berisiko menengah. Sering terjadi akibat banyak makan makanan olahan atau <i>fast food</i>.</li><li><strong>11–15g (Sangat Tinggi):</strong> Berisiko fatal. Asupan natrium setinggi ini memicu retensi cairan hebat, menambah volume darah secara drastis yang memaksa jantung bekerja keras, langsung melonjakan tekanan darah (Hipertensi).</li></ul>',
    'Stress_Score': 'Skor tekanan psikologis harian (skala 1–10).<br><ul style="margin-top:4px; padding-left:16px; margin-bottom:0;"><li><strong>1–3 (Rendah):</strong> Perasaan tenang, terkendali, dan rileks.</li><li><strong>4–6 (Sedang):</strong> Stres rutinitas normal yang kadang menumpuk tapi masih bisa dikelola.</li><li><strong>7–10 (Tinggi):</strong> Cemas, tertekan hebat, atau <i>burnout</i>. Secara medis, memicu lonjakan kortisol dan detak jantung yang dapat merusak dinding pembuluh darah.</li></ul>',
    'Sleep_Duration': 'Rata-rata jam tidur per malam.',
    'BMI': 'Body Mass Index — Berat badan (kg) dibagi kuadrat tinggi badan (m).',
    'BP_History': 'Riwayat rekam medis tekanan darah Anda sebelumnya.<br><ul style="margin-top:4px; padding-left:16px; margin-bottom:0;"><li><strong>Normal:</strong> Di bawah 120/80 mmHg.</li><li><strong>Prahipertensi:</strong> Mulai naik, antara 120-139 / 80-89 mmHg.</li><li><strong>Hipertensi:</strong> 140/90 mmHg atau lebih.</li></ul>',
    'Medication': 'Obat yang sedang Anda konsumsi.<br><ul style="margin-top:4px; padding-left:16px; margin-bottom:0;"><li><strong>Beta Blocker:</strong> Obat untuk menurunkan detak jantung dan tekanan darah.</li><li><strong>Diuretik:</strong> Obat pembuang kelebihan garam/cairan (pil air).</li><li><strong>Obat Lainnya:</strong> Obat tekanan darah jenis lain (ACE inhibitor, dll).</li></ul>',
    'Family_History_Hypertension': 'Apakah ada anggota keluarga sedarah (orang tua/saudara) yang memiliki riwayat darah tinggi?',
    'Exercise_Level': 'Tingkat olahraga atau aktivitas fisik Anda.',
    'Smoking_Status': 'Apakah Anda saat ini merokok secara aktif?',
}

feature_placeholders = {
    'age':                        'Contoh: 35',
    'Age':                        'Contoh: 35',
    'bmi':                        'Contoh: 22.5',
    'BMI':                        'Contoh: 22.5',
    'BP_History':                 'Riwayat Tekanan Darah',
    'Medication':                 'Pengobatan',
    'Family_History_Hypertension': 'Riwayat Hipertensi Keluarga',
    'Exercise_Level':             'Tingkat Olahraga',
    'Smoking_Status':             'Status Merokok',
    'blood_pressure':             'Contoh: 120',
    'fasting_glucose_level':      'Contoh: 95',
    'insulin_level':              'Contoh: 10',
    'HbA1c_level':                'Contoh: 5.5',
    'cholesterol_level':          'Contoh: 180',
    'triglycerides_level':        'Contoh: 120',
    'daily_calorie_intake':       'Contoh: 2000',
    'sugar_intake_grams_per_day': 'Contoh: 30',
    'waist_circumference_cm':     'Contoh: 80',
    'heart_rate':                 'Contoh: 75',
    'Salt_Intake':                'Contoh: 8.5',
    'Stress_Score':               'Contoh: 4',
    'Sleep_Duration':             'Contoh: 7',
    'systolic_blood_pressure':    'Contoh: 115',
    'diastolic_blood_pressure':   'Contoh: 75',
}

def parse_input_value(val_str):
    v = val_str.strip().lower()
    if v in ['female', 'perempuan', 'wanita']: return 0.0
    if v in ['male', 'laki-laki', 'pria']: return 1.0
    if v in ['yes', 'ya', 'true', 'ada']: return 1.0
    if v in ['no', 'tidak', 'false', 'tidak ada']: return 0.0
    
    # Activity Level / General Ordinal mapping
    if v in ['low', 'rendah']: return 1.0
    if v in ['moderate', 'sedang']: return 2.0
    if v in ['high', 'tinggi']: return 0.0
    
    return float(val_str)

# Load Models and Features
def load_pickle_file(filepath):
    if os.path.exists(filepath):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return joblib.load(filepath)
    return None

def get_hypertension_analysis(form_data):
    insights = []
    bmi = parse_input_value(form_data.get('BMI', '0'))
    salt = parse_input_value(form_data.get('Salt_Intake', '0'))
    stress = parse_input_value(form_data.get('Stress_Score', '0'))
    bp_history = form_data.get('BP_History', 'Normal')
    fam = form_data.get('Family_History_Hypertension', 'No')
    smoke = form_data.get('Smoking_Status', 'Non-Smoker')
    
    if bmi >= 25.0:
        insights.append(f"<b>BMI {bmi} (Kelebihan Berat Badan):</b> Memaksa jantung bekerja lebih keras memompa darah, meningkatkan tekanan pada dinding pembuluh darah secara drastis.")
    if salt > 5.0:
        insights.append(f"<b>Asupan Garam {salt}g (Tinggi):</b> Melebihi batas aman WHO (5g/hari). Natrium menahan cairan dalam tubuh sehingga volume dan tekanan darah meningkat.")
    if stress >= 7.0:
        insights.append(f"<b>Skor Stres {stress} (Tinggi):</b> Stres kronis memicu pelepasan hormon kortisol & adrenalin yang secara konstan menyempitkan pembuluh darah Anda.")
    if bp_history in ['Prehypertension', 'Hypertension']:
        insights.append(f"<b>Riwayat Tekanan Darah ({bp_history}):</b> Anda memiliki rekam medis tekanan darah di atas normal, menjadikan Anda sangat rentan terkena lonjakan tekanan darah (kambuh).")
    if fam == 'Yes':
        insights.append(f"<b>Faktor Genetik:</b> Risiko Anda secara alami berlipat ganda karena keluarga inti memiliki riwayat darah tinggi.")
    if smoke == 'Smoker':
        insights.append(f"<b>Perokok Aktif:</b> Zat nikotin merusak dinding pembuluh darah dan mempercepat penumpukan plak, penyempitan ini memicu hipertensi berat.")
        
    if not insights:
        insights.append("Kondisi metrik klinis Anda terpantau cukup baik. Namun interaksi antar metrik skala kecil tetap bisa memicu risiko ringan. Jaga pola hidup sehat.")
        
    return insights

def get_diabetes_analysis(form_data):
    insights = []
    bmi = parse_input_value(form_data.get('bmi', form_data.get('BMI', '0')))
    glucose = parse_input_value(form_data.get('fasting_glucose_level', '0'))
    hba1c = parse_input_value(form_data.get('HbA1c_level', '0'))
    sugar = parse_input_value(form_data.get('sugar_intake_grams_per_day', '0'))
    fam_val = form_data.get('family_history_diabetes')
    fam = parse_input_value(fam_val) if fam_val is not None else 0.0
    
    if bmi >= 25.0:
        insights.append(f"<b>BMI {bmi} (Kelebihan Berat Badan):</b> Lemak viseral/perut yang berlebih sering memblokir sel-sel tubuh sehingga gagal merespons insulin (Resistensi Insulin).")
    if glucose > 100.0:
        insights.append(f"<b>Gula Darah Puasa {glucose} mg/dL (Tinggi):</b> Angka di atas 100 menandakan pradiabetes; pankreas Anda mulai kesulitan memproses glukosa.")
    if hba1c >= 5.7:
        insights.append(f"<b>HbA1c {hba1c}% (Tinggi):</b> Rata-rata gula darah Anda dalam 3 bulan terakhir berada pada level peringatan pradiabetes/diabetes.")
    if sugar > 50.0:
        insights.append(f"<b>Asupan Gula {sugar}g (Tinggi):</b> Melebihi ambang batas wajar harian. Gula berlebih memaksa pankreas memproduksi insulin terus-menerus hingga kelelahan.")
    if fam == 1.0:
        insights.append(f"<b>Faktor Genetik:</b> Mutasi DNA bawaan meningkatkan kemungkinan Anda mengalami disfungsi insulin dibandingkan orang tanpa riwayat keluarga.")
        
    if not insights:
        insights.append("Secara individual, metrik Anda aman. Namun AI mendeteksi korelasi minor antar faktor. Tetap pertahankan rutinitas olahraga dan pola makan sehat.")
        
    return insights

model_diabetes = load_pickle_file('models/model_diabetes.pkl')
fitur_diabetes = load_pickle_file('models/fitur_diabetes.pkl')

model_hypertension = load_pickle_file('models/model_hypertension.pkl')
fitur_hypertension = load_pickle_file('models/fitur_hypertension.pkl')

ui_features_hypertension = [
    {'id': 'Age', 'label': 'Age', 'type': 'number', 'min': 0, 'max': 120},
    {'id': 'Salt_Intake', 'label': 'Salt Intake (Gram)', 'type': 'number', 'min': 0, 'max': 15},
    {'id': 'Stress_Score', 'label': 'Stress Score', 'type': 'number', 'min': 1, 'max': 10},
    {'id': 'Sleep_Duration', 'label': 'Sleep Duration (Hours)', 'type': 'number', 'min': 0, 'max': 24},
    {'id': 'BMI', 'label': 'BMI', 'type': 'number', 'min': 10, 'max': 60},
    {'id': 'BP_History', 'label': 'Blood Pressure History', 'type': 'select', 'options': [('Normal', 'Normal'), ('Prehypertension', 'Prahipertensi (Prehypertension)'), ('Hypertension', 'Hipertensi')]},
    {'id': 'Medication', 'label': 'Medication', 'type': 'select', 'options': [('None', 'Tidak Ada (None)'), ('Beta Blocker', 'Beta Blocker'), ('Diuretic', 'Diuretik (Diuretic)'), ('Other', 'Obat Lainnya (Other)')]},
    {'id': 'Family_History_Hypertension', 'label': 'Family History Hypertension', 'type': 'select', 'options': [('No', 'Tidak'), ('Yes', 'Ya')]},
    {'id': 'Exercise_Level', 'label': 'Exercise Level', 'type': 'select', 'options': [('High', 'Tinggi / Rutin (High)'), ('Moderate', 'Sedang (Moderate)'), ('Low', 'Rendah (Low)')]},
    {'id': 'Smoking_Status', 'label': 'Smoking Status', 'type': 'select', 'options': [('Non-Smoker', 'Bukan Perokok (Non-Smoker)'), ('Smoker', 'Perokok (Smoker)')]}
]

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/diabetes')
def diabetes_form():
    return render_template('diabetes.html', features=fitur_diabetes, translations=feature_translations, descriptions=feature_descriptions, placeholders=feature_placeholders)

@app.route('/hypertension')
def hypertension_form():
    return render_template('hypertension.html', ui_features=ui_features_hypertension, translations=feature_translations, descriptions=feature_descriptions, placeholders=feature_placeholders)

@app.route('/predict/diabetes', methods=['POST'])
def predict_diabetes():
    if not model_diabetes or not fitur_diabetes:
        return jsonify({"error": "Model not loaded properly"}), 500
    
    try:
        input_data = []
        for feature in fitur_diabetes:
            value = request.form.get(feature)
            if value is None or value == '':
                 return jsonify({"error": f"Missing feature: {feature}"}), 400
            input_data.append(parse_input_value(value))
        
        # Predict
        input_array = np.array(input_data).reshape(1, -1)
        prediction = model_diabetes.predict(input_array)[0]
        
        if prediction == 0:
            result_text = "Tinggi (High Risk)"
            probability = model_diabetes.predict_proba(input_array)[0][0]
        elif prediction == 1:
            result_text = "Rendah (Low Risk)"
            probability = model_diabetes.predict_proba(input_array)[0][1]
        elif prediction == 2:
            result_text = "Sedang (Medium Risk)"
            probability = model_diabetes.predict_proba(input_array)[0][2]
        else:
            result_text = "Tidak Diketahui"
            probability = 0.0
        
        # Generate Insights
        insights = get_diabetes_analysis(request.form)

        return render_template('diabetes_result.html',
                               result=result_text,
                               probability=f"{probability*100:.2f}%",
                               features=fitur_diabetes,
                               form_data=request.form,
                               translations=feature_translations,
                               descriptions=feature_descriptions,
                               placeholders=feature_placeholders,
                               insights=insights)
    except Exception as e:
         return jsonify({"error": str(e)}), 400

@app.route('/predict/hypertension', methods=['POST'])
def predict_hypertension():
    if not model_hypertension or fitur_hypertension is None:
        return jsonify({"error": "Model not loaded properly"}), 500
    
    try:
        # Get grouped categorical variables from form
        bp_history = request.form.get('BP_History', 'Normal')
        medication = request.form.get('Medication', 'None')
        fam_history = request.form.get('Family_History_Hypertension', 'No')
        exercise = request.form.get('Exercise_Level', 'Moderate')
        smoking = request.form.get('Smoking_Status', 'Non-Smoker')

        # Create mapping to one-hot encoded features
        feature_values = {
            'Age': parse_input_value(request.form.get('Age', '0')),
            'Salt_Intake': parse_input_value(request.form.get('Salt_Intake', '0')),
            'Stress_Score': parse_input_value(request.form.get('Stress_Score', '0')),
            'Sleep_Duration': parse_input_value(request.form.get('Sleep_Duration', '0')),
            'BMI': parse_input_value(request.form.get('BMI', '0')),
            
            'BP_History_Normal': 1.0 if bp_history == 'Normal' else 0.0,
            'BP_History_Prehypertension': 1.0 if bp_history == 'Prehypertension' else 0.0,
            
            'Medication_Beta Blocker': 1.0 if medication == 'Beta Blocker' else 0.0,
            'Medication_Diuretic': 1.0 if medication == 'Diuretic' else 0.0,
            'Medication_Other': 1.0 if medication == 'Other' else 0.0,
            
            'Family_History_Hypertension_Yes': 1.0 if fam_history == 'Yes' else 0.0,
            
            'Exercise_Level_Low': 1.0 if exercise == 'Low' else 0.0,
            'Exercise_Level_Moderate': 1.0 if exercise == 'Moderate' else 0.0,
            
            'Smoking_Status_Smoker': 1.0 if smoking == 'Smoker' else 0.0,
        }
        
        # Build the final array matching the expected pickle columns exactly
        input_data = []
        for feature in fitur_hypertension:
            # Handle possible missing features robustly just in case
            val = feature_values.get(feature, 0.0)
            input_data.append(val)
        
        # Predict
        input_array = np.array(input_data).reshape(1, -1)
        prediction = model_hypertension.predict(input_array)[0]
        
        # Asumsikan kelas 0 dan 1 (High Risk / Low Risk)
        if prediction == 1:
            result_text = "Hipertensi (High Risk)"
            try:
                probability = model_hypertension.predict_proba(input_array)[0][1]
            except:
                probability = 1.0
        else:
            result_text = "Normal (Low Risk)"
            try:
                probability = model_hypertension.predict_proba(input_array)[0][0]
            except:
                probability = 1.0
        
        # Re-construct form_data for display purposes so user sees their selections
        display_form_data = request.form.to_dict()
        
        # Generate Insights
        insights = get_hypertension_analysis(display_form_data)
                
        return render_template('hypertension_result.html',
                               result=result_text,
                               probability=f"{probability*100:.2f}%",
                               ui_features=ui_features_hypertension,
                               form_data=display_form_data,
                               translations=feature_translations,
                               descriptions=feature_descriptions,
                               insights=insights)
    except Exception as e:
         return jsonify({"error": str(e)}), 400

@app.route('/diabetes/reload', methods=['POST'])
def diabetes_reload():
    """Render halaman form diabetes dengan data lama terisi (dari tombol Prediksi Ulang)."""
    return render_template('diabetes.html',
                           features=fitur_diabetes,
                           form_data=request.form,
                           translations=feature_translations,
                           descriptions=feature_descriptions,
                           placeholders=feature_placeholders)

@app.route('/hypertension/reload', methods=['POST'])
def hypertension_reload():
    """Render halaman form hypertension dengan data lama terisi (dari tombol Prediksi Ulang)."""
    return render_template('hypertension.html',
                           ui_features=ui_features_hypertension,
                           form_data=request.form,
                           translations=feature_translations,
                           descriptions=feature_descriptions,
                           placeholders=feature_placeholders)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
