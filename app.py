import os
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# =========================================================
# KONFIGURASI HALAMAN
# =========================================================
st.set_page_config(
    page_title="Student Performance Dashboard",
    page_icon="🎓",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data.csv"
MODEL_PATH = BASE_DIR / "model" / "student_status_model.joblib"

TARGET = "Status"

# Harus sama dengan daftar fitur kategorikal pada notebook training
CATEGORICAL_FEATURES = [
    "Marital_status", "Application_mode", "Application_order", "Course",
    "Daytime_evening_attendance", "Previous_qualification", "Nacionality",
    "Mothers_qualification", "Fathers_qualification", "Mothers_occupation",
    "Fathers_occupation", "Displaced", "Educational_special_needs",
    "Debtor", "Tuition_fees_up_to_date", "Gender", "Scholarship_holder",
    "International"
]

STATUS_ORDER = ["Dropout", "Enrolled", "Graduate"]

# Pemetaan kode numerik ke nama kategori berdasarkan dokumentasi dataset UCI.
# Nilai asli (kode angka) tetap dikirim ke model; hanya tampilan form yang diubah.
CATEGORY_LABELS = {
    "Marital_status": {
        1: "Single", 2: "Married", 3: "Widower",
        4: "Divorced", 5: "Facto union", 6: "Legally separated"
    },
    "Application_mode": {
        1: "1st phase - general contingent",
        2: "Ordinance No. 612/93",
        5: "1st phase - special contingent (Azores Island)",
        7: "Holders of other higher courses",
        10: "Ordinance No. 854-B/99",
        15: "International student (bachelor)",
        16: "1st phase - special contingent (Madeira Island)",
        17: "2nd phase - general contingent",
        18: "3rd phase - general contingent",
        26: "Ordinance No. 533-A/99, item b2 (Different Plan)",
        27: "Ordinance No. 533-A/99, item b3 (Other Institution)",
        39: "Over 23 years old",
        42: "Transfer",
        43: "Change of course",
        44: "Technological specialization diploma holders",
        51: "Change of institution/course",
        53: "Short cycle diploma holders",
        57: "Change of institution/course (International)"
    },
    "Application_order": {
        0: "Pilihan pertama",
        1: "Pilihan kedua",
        2: "Pilihan ketiga",
        3: "Pilihan keempat",
        4: "Pilihan kelima",
        5: "Pilihan keenam",
        6: "Pilihan ketujuh",
        9: "Pilihan terakhir"
    },
    "Course": {
        33: "Biofuel Production Technologies",
        171: "Animation and Multimedia Design",
        8014: "Social Service (evening attendance)",
        9003: "Agronomy",
        9070: "Communication Design",
        9085: "Veterinary Nursing",
        9119: "Informatics Engineering",
        9130: "Equinculture",
        9147: "Management",
        9238: "Social Service",
        9254: "Tourism",
        9500: "Nursing",
        9556: "Oral Hygiene",
        9670: "Advertising and Marketing Management",
        9773: "Journalism and Communication",
        9853: "Basic Education",
        9991: "Management (evening attendance)"
    },
    "Daytime_evening_attendance": {
        1: "Daytime", 0: "Evening"
    },
    "Previous_qualification": {
        1: "Secondary education",
        2: "Higher education - bachelor's degree",
        3: "Higher education - degree",
        4: "Higher education - master's",
        5: "Higher education - doctorate",
        6: "Frequency of higher education",
        9: "12th year of schooling - not completed",
        10: "11th year of schooling - not completed",
        12: "Other - 11th year of schooling",
        14: "10th year of schooling",
        15: "10th year of schooling - not completed",
        19: "Basic education 3rd cycle (9th/10th/11th year) or equivalent",
        38: "Basic education 2nd cycle (6th/7th/8th year) or equivalent",
        39: "Technological specialization course",
        40: "Higher education - degree (1st cycle)",
        42: "Professional higher technical course",
        43: "Higher education - master (2nd cycle)"
    },
    "Nacionality": {
        1: "Portuguese", 2: "German", 6: "Spanish", 11: "Italian",
        13: "Dutch", 14: "English", 17: "Lithuanian", 21: "Angolan",
        22: "Cape Verdean", 24: "Guinean", 25: "Mozambican",
        26: "Santomean", 32: "Turkish", 41: "Brazilian",
        62: "Romanian", 100: "Moldova (Republic of)", 101: "Mexican",
        103: "Ukrainian", 105: "Russian", 108: "Cuban", 109: "Colombian"
    },
    "Mothers_qualification": {
        1: "Secondary Education - 12th Year or equivalent",
        2: "Higher Education - Bachelor's Degree",
        3: "Higher Education - Degree",
        4: "Higher Education - Master's",
        5: "Higher Education - Doctorate",
        6: "Frequency of Higher Education",
        9: "12th Year of Schooling - Not Completed",
        10: "11th Year of Schooling - Not Completed",
        11: "7th Year (Old)",
        12: "Other - 11th Year of Schooling",
        14: "10th Year of Schooling",
        18: "General commerce course",
        19: "Basic Education 3rd Cycle or equivalent",
        22: "Technical-professional course",
        26: "7th year of schooling",
        27: "2nd cycle of the general high school course",
        29: "9th Year of Schooling - Not Completed",
        30: "8th year of schooling",
        34: "Unknown",
        35: "Can't read or write",
        36: "Can read without having a 4th year of schooling",
        37: "Basic education 1st cycle (4th/5th year) or equivalent",
        38: "Basic Education 2nd Cycle (6th/7th/8th Year) or equivalent",
        39: "Technological specialization course",
        40: "Higher education - degree (1st cycle)",
        41: "Specialized higher studies course",
        42: "Professional higher technical course",
        43: "Higher Education - Master (2nd cycle)",
        44: "Higher Education - Doctorate (3rd cycle)"
    },
    "Fathers_qualification": {
        1: "Secondary Education - 12th Year or equivalent",
        2: "Higher Education - Bachelor's Degree",
        3: "Higher Education - Degree",
        4: "Higher Education - Master's",
        5: "Higher Education - Doctorate",
        6: "Frequency of Higher Education",
        9: "12th Year of Schooling - Not Completed",
        10: "11th Year of Schooling - Not Completed",
        11: "7th Year (Old)",
        12: "Other - 11th Year of Schooling",
        13: "2nd year complementary high school course",
        14: "10th Year of Schooling",
        18: "General commerce course",
        19: "Basic Education 3rd Cycle or equivalent",
        20: "Complementary High School Course",
        22: "Technical-professional course",
        25: "Complementary High School Course - not concluded",
        26: "7th year of schooling",
        27: "2nd cycle of the general high school course",
        29: "9th Year of Schooling - Not Completed",
        30: "8th year of schooling",
        31: "General Course of Administration and Commerce",
        33: "Supplementary Accounting and Administration",
        34: "Unknown",
        35: "Can't read or write",
        36: "Can read without having a 4th year of schooling",
        37: "Basic education 1st cycle (4th/5th year) or equivalent",
        38: "Basic Education 2nd Cycle (6th/7th/8th Year) or equivalent",
        39: "Technological specialization course",
        40: "Higher education - degree (1st cycle)",
        41: "Specialized higher studies course",
        42: "Professional higher technical course",
        43: "Higher Education - Master (2nd cycle)",
        44: "Higher Education - Doctorate (3rd cycle)"
    },
    "Mothers_occupation": {
        0: "Student",
        1: "Legislative/executive power representatives, directors and managers",
        2: "Specialists in intellectual and scientific activities",
        3: "Intermediate level technicians and professions",
        4: "Administrative staff",
        5: "Personal services, security workers and sellers",
        6: "Farmers and skilled workers in agriculture, fisheries and forestry",
        7: "Skilled workers in industry, construction and crafts",
        8: "Installation and machine operators and assembly workers",
        9: "Unskilled workers",
        10: "Armed forces professions",
        90: "Other situation",
        99: "Not specified",
        122: "Health professionals",
        123: "Teachers",
        125: "ICT specialists",
        131: "Intermediate science and engineering technicians",
        132: "Intermediate health technicians and professionals",
        134: "Intermediate legal, social, sports and cultural technicians",
        141: "Office workers, secretaries and data processing operators",
        143: "Data, accounting, statistical and financial services operators",
        144: "Other administrative support staff",
        151: "Personal service workers",
        152: "Sellers",
        153: "Personal care workers",
        171: "Skilled construction workers (except electricians)",
        173: "Printing, precision instrument, jewellery and craft workers",
        175: "Food processing, woodworking, clothing and other industry workers",
        191: "Cleaning workers",
        192: "Unskilled agricultural, animal production, fisheries and forestry workers",
        193: "Unskilled extractive, construction, manufacturing and transport workers",
        194: "Meal preparation assistants"
    },
    "Fathers_occupation": {
        0: "Student",
        1: "Legislative/executive power representatives, directors and managers",
        2: "Specialists in intellectual and scientific activities",
        3: "Intermediate level technicians and professions",
        4: "Administrative staff",
        5: "Personal services, security workers and sellers",
        6: "Farmers and skilled workers in agriculture, fisheries and forestry",
        7: "Skilled workers in industry, construction and crafts",
        8: "Installation and machine operators and assembly workers",
        9: "Unskilled workers",
        10: "Armed forces professions",
        90: "Other situation",
        99: "Not specified",
        101: "Armed Forces Officers",
        102: "Armed Forces Sergeants",
        103: "Other Armed Forces personnel",
        112: "Directors of administrative and commercial services",
        114: "Hotel, catering, trade and other services directors",
        121: "Physical sciences, mathematics and engineering specialists",
        122: "Health professionals",
        123: "Teachers",
        124: "Finance, accounting and administrative organization specialists",
        131: "Intermediate science and engineering technicians",
        132: "Intermediate health technicians and professionals",
        134: "Intermediate legal, social, sports and cultural technicians",
        135: "ICT technicians",
        141: "Office workers, secretaries and data processing operators",
        143: "Data, accounting, statistical and financial services operators",
        144: "Other administrative support staff",
        151: "Personal service workers",
        152: "Sellers",
        153: "Personal care workers",
        154: "Protection and security services personnel",
        161: "Market-oriented farmers and skilled agricultural workers",
        163: "Subsistence farmers, livestock keepers, fishers, hunters and gatherers",
        171: "Skilled construction workers (except electricians)",
        172: "Skilled workers in metallurgy and metalworking",
        174: "Skilled workers in electricity and electronics",
        175: "Food processing, woodworking, clothing and other industry workers",
        181: "Fixed plant and machine operators",
        182: "Assembly workers",
        183: "Vehicle drivers and mobile equipment operators",
        192: "Unskilled agricultural, animal production, fisheries and forestry workers",
        193: "Unskilled extractive, construction, manufacturing and transport workers",
        194: "Meal preparation assistants",
        195: "Street vendors and street service providers"
    },
    "Displaced": {0: "No", 1: "Yes"},
    "Educational_special_needs": {0: "No", 1: "Yes"},
    "Debtor": {0: "No", 1: "Yes"},
    "Tuition_fees_up_to_date": {0: "No", 1: "Yes"},
    "Gender": {0: "Female", 1: "Male"},
    "Scholarship_holder": {0: "No", 1: "Yes"},
    "International": {0: "No", 1: "Yes"}
}


def category_display(feature, value):
    """Tampilkan label kategori, tetapi pertahankan kode asli untuk model."""
    mapping = CATEGORY_LABELS.get(feature, {})
    return mapping.get(value, f"Kode {value}")


# =========================================================
# MEMUAT DATA DAN MODEL
# =========================================================
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, sep=";")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("🎓 Student Performance Dashboard")
st.caption(
    "Dashboard analisis status akademik mahasiswa Jaya Jaya Institut "
    "dan prediksi berbasis model machine learning."
)

# Validasi file
if not DATA_PATH.exists():
    st.error("File data.csv tidak ditemukan. Letakkan data.csv satu folder dengan app.py.")
    st.stop()

try:
    df = load_data()
except Exception as error:
    st.error(f"Dataset gagal dibaca: {error}")
    st.stop()

if TARGET not in df.columns:
    st.error("Kolom target 'Status' tidak ditemukan pada dataset.")
    st.stop()

# Sidebar
st.sidebar.title("Navigasi")
page = st.sidebar.radio(
    "Pilih halaman",
    ["Dashboard", "Prediksi Status Mahasiswa", "Tentang Model"]
)

# =========================================================
# HALAMAN 1: DASHBOARD
# =========================================================
if page == "Dashboard":
    st.header("Ringkasan Data Mahasiswa")
    st.write(
        "Halaman ini menampilkan gambaran umum dataset, distribusi status "
        "mahasiswa, dan ringkasan performa akademik berdasarkan status."
    )

    total_students = len(df)
    total_features = df.shape[1] - 1
    dropout_count = int((df[TARGET] == "Dropout").sum())
    dropout_rate = (dropout_count / total_students * 100) if total_students else 0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Mahasiswa", f"{total_students:,}")
    col2.metric("Jumlah Fitur", total_features)
    col3.metric("Mahasiswa Dropout", f"{dropout_count:,}")
    col4.metric("Persentase Dropout", f"{dropout_rate:.2f}%")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Distribusi Status Mahasiswa")
        status_counts = (
            df[TARGET]
            .value_counts()
            .reindex(STATUS_ORDER, fill_value=0)
            .rename_axis("Status")
            .reset_index(name="Jumlah")
        )
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(data=status_counts, x="Status", y="Jumlah", ax=ax)
        ax.set_xlabel("Status Mahasiswa")
        ax.set_ylabel("Jumlah")
        ax.set_title("Jumlah Mahasiswa berdasarkan Status")
        st.pyplot(fig)
        plt.close(fig)

        status_counts["Persentase (%)"] = (
            status_counts["Jumlah"] / total_students * 100
        ).round(2)
        st.dataframe(status_counts, use_container_width=True, hide_index=True)

    with right:
        st.subheader("Proporsi Status Mahasiswa")
        fig, ax = plt.subplots(figsize=(7, 4))
        values = status_counts["Jumlah"]
        labels = status_counts["Status"]
        ax.pie(values, labels=labels, autopct="%1.1f%%", startangle=90)
        ax.set_title("Persentase Status Mahasiswa")
        st.pyplot(fig)
        plt.close(fig)

    st.divider()
    st.subheader("Perbandingan Performa Akademik")
    academic_columns = [
        "Curricular_units_1st_sem_approved",
        "Curricular_units_2nd_sem_approved",
        "Curricular_units_1st_sem_grade",
        "Curricular_units_2nd_sem_grade"
    ]
    available_academic_columns = [c for c in academic_columns if c in df.columns]

    if available_academic_columns:
        academic_summary = (
            df.groupby(TARGET)[available_academic_columns]
            .mean()
            .reindex(STATUS_ORDER)
            .round(2)
        )
        st.dataframe(academic_summary, use_container_width=True)

        selected_metric = st.selectbox(
            "Pilih indikator akademik",
            available_academic_columns,
            format_func=lambda x: x.replace("_", " ")
        )
        chart_data = (
            df.groupby(TARGET)[selected_metric]
            .mean()
            .reindex(STATUS_ORDER)
            .reset_index()
        )
        fig, ax = plt.subplots(figsize=(9, 4))
        sns.barplot(data=chart_data, x=TARGET, y=selected_metric, ax=ax)
        ax.set_title(f"Rata-rata {selected_metric.replace('_', ' ')} berdasarkan Status")
        ax.set_xlabel("Status")
        ax.set_ylabel("Rata-rata")
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Pratinjau Dataset")
    st.dataframe(df.head(10), use_container_width=True)

    st.info(
        "Catatan: grafik menggambarkan pola pada dataset. Hubungan antarvariabel "
        "tidak otomatis menunjukkan hubungan sebab-akibat."
    )


# =========================================================
# HALAMAN 2: PREDIKSI STATUS MAHASISWA
# =========================================================
elif page == "Prediksi Status Mahasiswa":
    st.header("Prediksi Status Akademik Mahasiswa")
    st.write(
        "Masukkan data mahasiswa pada formulir berikut. Model akan memprediksi "
        "status biner: Dropout atau Graduate."
    )

    if not MODEL_PATH.exists():
        st.error(
            "File model belum ditemukan. Jalankan seluruh notebook training terlebih "
            "dahulu agar file model/student_status_model.joblib terbentuk."
        )
        st.stop()

    try:
        model = load_model()
    except Exception as error:
        st.error(f"Model gagal dimuat: {error}")
        st.stop()

    # Validasi model agar aplikasi tidak menggunakan model lama 3 kelas.
    model_classes = list(getattr(model, "classes_", []))
    valid_numeric_classes = set(model_classes) == {0, 1}
    valid_text_classes = set(map(str, model_classes)) == {"Dropout", "Graduate"}

    if not (valid_numeric_classes or valid_text_classes):
        st.error(
            "Model yang dimuat bukan model klasifikasi biner Dropout/Graduate. "
            f"Kelas yang ditemukan: {model_classes}. "
            "Latih ulang model dengan target Dropout=1 dan Graduate=0, "
            "simpan ulang student_status_model.joblib, lalu commit file model terbaru."
        )
        st.stop()

    feature_columns = [c for c in df.columns if c != TARGET]

    st.warning(
        "Model pada proyek ini menggunakan fitur yang mencakup informasi semester "
        "pertama dan kedua. Karena itu, prediksi ini bukan prediksi saat mahasiswa "
        "baru mendaftar."
    )

    with st.form("prediction_form"):
        st.subheader("Data Mahasiswa")
        st.caption(
            "Kolom kategori ditampilkan sebagai pilihan. Kolom numerik dapat diisi "
            "dengan nilai sesuai data mahasiswa."
        )

        form_columns = st.columns(3)
        input_data = {}

        for index, feature in enumerate(feature_columns):
            container = form_columns[index % 3]

            with container:
                if feature in CATEGORICAL_FEATURES:
                    options = sorted(
                        df[feature].dropna().unique().tolist(),
                        key=lambda value: str(value)
                    )
                    if not options:
                        options = [0]
                    mode_values = df[feature].mode(dropna=True)
                    default_value = mode_values.iloc[0] if not mode_values.empty else options[0]
                    try:
                        default_index = options.index(default_value)
                    except ValueError:
                        default_index = 0

                    input_data[feature] = st.selectbox(
                        feature.replace("_", " "),
                        options=options,
                        index=default_index,
                        format_func=lambda value, col=feature: category_display(col, value),
                        key=f"input_{feature}"
                    )
                else:
                    series = pd.to_numeric(df[feature], errors="coerce")
                    median_value = float(series.median()) if series.notna().any() else 0.0
                    min_value = float(series.min()) if series.notna().any() else 0.0
                    max_value = float(series.max()) if series.notna().any() else 100.0

                    if pd.api.types.is_integer_dtype(df[feature]) or (
                        series.dropna().size > 0
                        and np.all(np.isclose(series.dropna() % 1, 0))
                    ):
                        input_data[feature] = st.number_input(
                            feature.replace("_", " "),
                            min_value=int(np.floor(min_value)),
                            max_value=int(np.ceil(max_value)),
                            value=int(round(median_value)),
                            step=1,
                            key=f"input_{feature}"
                        )
                    else:
                        input_data[feature] = st.number_input(
                            feature.replace("_", " "),
                            min_value=float(min_value),
                            max_value=float(max_value),
                            value=float(median_value),
                            step=0.1,
                            key=f"input_{feature}"
                        )

        submitted = st.form_submit_button(
            "Prediksi Status Mahasiswa",
            use_container_width=True,
            type="primary"
        )

    if submitted:
        input_df = pd.DataFrame([input_data], columns=feature_columns)

        try:
            raw_prediction = model.predict(input_df)[0]

            # Mendukung dua bentuk label biner yang mungkin dipakai saat training:
            # integer (1=Dropout, 0=Graduate) atau string.
            if raw_prediction in (0, 1):
                prediction = int(raw_prediction)
            elif str(raw_prediction) == "Dropout":
                prediction = 1
            elif str(raw_prediction) == "Graduate":
                prediction = 0
            else:
                raise ValueError(
                    f"Label prediksi tidak dikenali: {raw_prediction!r}. "
                    "Model harus hanya menghasilkan Dropout atau Graduate."
                )

            status_label = {1: "Dropout", 0: "Graduate"}
            predicted_status = status_label[prediction]

            st.divider()
            st.subheader("Hasil Prediksi")

            if prediction == 1:
                st.error(f"Prediksi status: **{predicted_status}**")
                st.write(
                    "Mahasiswa terindikasi berpotensi mengalami dropout. "
                    "Institusi disarankan melakukan pemeriksaan lebih lanjut "
                    "dan memberikan pendampingan yang sesuai."
                )
            else:
                st.success(f"Prediksi status: **{predicted_status}**")
                st.write(
                    "Mahasiswa diprediksi memiliki status akhir Graduate "
                    "berdasarkan pola yang dipelajari model."
                )

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_df)[0]
                class_labels = []
                for label in model.classes_:
                    if label in (0, 1):
                        class_labels.append(status_label[int(label)])
                    elif str(label) in ("Dropout", "Graduate"):
                        class_labels.append(str(label))
                    else:
                        raise ValueError(
                            f"Kelas probabilitas tidak dikenali: {label!r}"
                        )

                probability_df = pd.DataFrame({
                    "Status": class_labels,
                    "Probabilitas (%)": probabilities * 100
                }).sort_values("Probabilitas (%)", ascending=False)

                st.subheader("Probabilitas Prediksi")
                st.dataframe(
                    probability_df.style.format({"Probabilitas (%)": "{:.2f}%"}),
                    use_container_width=True,
                    hide_index=True
                )
                st.bar_chart(
                    probability_df.set_index("Status")["Probabilitas (%)"]
                )
            else:
                st.info(
                    "Model ini tidak menyediakan predict_proba, sehingga "
                    "probabilitas kelas tidak dapat ditampilkan."
                )

            st.caption(
                "Hasil prediksi merupakan estimasi model dan bukan keputusan final. "
                "Lakukan verifikasi dengan kondisi mahasiswa yang sebenarnya."
            )

        except Exception as error:
            st.error(f"Prediksi gagal dilakukan: {error}")


# =========================================================
# HALAMAN 3: TENTANG MODEL
# =========================================================
else:
    st.header("Tentang Model Machine Learning")

    st.markdown(
        """
        Model dikembangkan melalui tahapan berikut:

        1. **Data Understanding** — memahami struktur dataset, distribusi status,
           dan pola awal performa akademik.
        2. **Preprocessing** — memisahkan fitur dan target, melakukan imputasi,
           One-Hot Encoding untuk fitur kategori, serta standardisasi fitur numerik.
        3. **Modeling** — membandingkan Logistic Regression, Random Forest,
           dan Extra Trees menggunakan Stratified 5-Fold Cross-Validation.
        4. **Evaluation** — mengevaluasi model terpilih menggunakan data uji,
           accuracy, balanced accuracy, macro F1, classification report,
           dan confusion matrix.
        """
    )

    st.subheader("Target Prediksi")
    st.write("Target menggunakan klasifikasi biner:")
    st.write("- `1` = Dropout")
    st.write("- `0` = Graduate")
    st.write(
        "Data berstatus Enrolled dipisahkan dan tidak digunakan dalam "
        "pelatihan model. Model hanya memprediksi Dropout atau Graduate."
    )

    st.subheader("Catatan Penggunaan")
    st.warning(
        "Sistem ini merupakan alat bantu analisis. Prediksi tidak membuktikan "
        "penyebab mahasiswa dropout dan tidak boleh digunakan sebagai satu-satunya "
        "dasar pengambilan keputusan."
    )

    st.caption(
        "Pastikan model yang digunakan berasal dari notebook training dengan "
        "struktur fitur dan preprocessing yang sama."
    )
