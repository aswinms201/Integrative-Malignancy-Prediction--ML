
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle


# df =pd.read_csv('F:/Machine_learning Project/cancer_cell_classification.csv')
df =pd.read_csv('F:/CancerCell_classification_project_ML/cancer_cell_classification_filtered_noisy.csv')

print(df.shape)
print(df.duplicated().sum())
print(df.columns)



print(df.head())

print(df.tail())

print(df.isna().sum())

print(df['diagnosis_code'].value_counts())


print(df['dna_ploidy'].unique())
df.drop(columns=["diagnosis"],inplace=True)

diagnosis_code_val = df["diagnosis_code"].value_counts()

plt.bar(diagnosis_code_val.index , diagnosis_code_val.values)
plt.xticks([0,1])
plt.xlabel('diagnosis code')
plt.ylabel('data counts')
plt.title("diagnosis analysis")

x=df.iloc[:,:-1]
y=df.iloc[:,-1:]

print(x.shape)

print(x.columns)

print(y.columns)



from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.20,random_state=3)

print(x_train.shape)

from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import make_column_transformer

one_enc = make_column_transformer(
    (OneHotEncoder(handle_unknown="ignore"), ["dna_ploidy"]),
    # (StandardScaler(),)


    remainder="passthrough"
)

x_train = one_enc.fit_transform(x_train)
x_test = one_enc.transform(x_test)

# clump_thickness            0
# uniformity_cell_size       0
# uniformity_cell_shape      0
# marginal_adhesion          0
# single_epithelial_size     0
# bare_nuclei                0
# bland_chromatin            0
# normal_nucleoli            0
# mitoses                    0
# nucleus_radius_um          0
# nucleus_area_um2           0
# nucleus_perimeter_um       0
# nuclear_texture            0
# nuclear_smoothness         0
# nuclear_compactness        0
# nuclear_concavity          0
# nuclear_symmetry           0
# fractal_dimension          0
# ki67_proliferation_pct     0
# er_status                  0
# pr_status                  0
# her2_status                0
# p53_expression_pct         0
# dna_ploidy                 0
# dna_index                  0
# mitotic_count_per_10hpf    0
# diagnosis                  0
# diagnosis_code

from sklearn.ensemble import RandomForestClassifier

model=RandomForestClassifier()
model.fit(x_train,y_train)

ypred=model.predict(x_test)

from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, recall_score,precision_score, f1_score, accuracy_score

ac=accuracy_score(y_test,ypred)
re_s = recall_score(y_test,ypred)
pres_s=precision_score(y_test,ypred)
f_s=f1_score(y_test,ypred)

print(ac ,"accuracy score")
print(re_s,"recall_score")
print(pres_s,"precision_score")
print(f_s,"f1_score")




cm=confusion_matrix(y_test,ypred)
print(cm)
cmd=ConfusionMatrixDisplay(cm)
cmd.plot()

report = classification_report(y_test,ypred)

print(report)



# Save the column transformer and the model
with open('column_transformer.pkl', 'wb') as f:
    pickle.dump(one_enc, f)

with open('cancer_model.pkl', 'wb') as f:
    pickle.dump(model, f)

# Set page configurations
st.set_page_config(
    page_title="Cancer Cell Classification",
    page_icon="🔬",
    layout="wide"
)

# Load the saved model and transformer
@st.cache_resource
def load_models():
    with open('column_transformer.pkl', 'rb') as f:
        transformer = pickle.load(f)
    with open('cancer_model.pkl', 'rb') as f:
        model = pickle.load(f)
    return transformer, model

try:
    one_enc, model = load_models()
except FileNotFoundError:
    st.error("Model files not found! Please ensure 'column_transformer.pkl' and 'cancer_model.pkl' are in the same directory.")
    st.stop()

st.title("🔬 Cancer Cell Classification Interface")
st.write("Input the cytological and genetic features below to predict if the sample is **Benign** or **Malignant**.")

st.markdown("---")

# Organized layout for 26 features
# Sidebar: Categorical & High-Level Clinical Status
st.sidebar.header("🧬 Genomic & Hormone Status")
dna_ploidy = st.sidebar.selectbox("DNA Ploidy Status", ["Diploid", "Aneuploid"])
dna_index = st.sidebar.number_input("DNA Index", min_value=0.0, max_value=5.0, value=1.0, step=0.01)
er_status = st.sidebar.selectbox("ER Status (Estrogen Receptor)", [0, 1], help="0 = Negative, 1 = Positive")
pr_status = st.sidebar.selectbox("PR Status (Progesterone Receptor)", [0, 1], help="0 = Negative, 1 = Positive")
her2_status = st.sidebar.selectbox("HER2 Status", [0, 1], help="0 = Negative, 1 = Positive")
ki67_proliferation_pct = st.sidebar.slider("Ki67 Proliferation (%)", 0.0, 100.0, 10.0, 0.1)
p53_expression_pct = st.sidebar.slider("p53 Expression (%)", 0.0, 100.0, 5.0, 0.1)

# Main Screen: Cytological scoring and measurements
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("🧫 Standard Uniformity Scores")
    clump_thickness = st.slider("Clump Thickness", 1, 10, 5)
    uniformity_cell_size = st.slider("Uniformity of Cell Size", 1, 10, 1)
    uniformity_cell_shape = st.slider("Uniformity of Cell Shape", 1, 10, 1)
    marginal_adhesion = st.slider("Marginal Adhesion", 1, 10, 1)
    single_epithelial_size = st.slider("Single Epithelial Cell Size", 1, 10, 2)

with col2:
    st.subheader("🔬 Nuclear Characteristics")
    bare_nuclei = st.slider("Bare Nuclei", 1, 10, 1)
    bland_chromatin = st.slider("Bland Chromatin", 1, 10, 2)
    normal_nucleoli = st.slider("Normal Nucleoli", 1, 10, 1)
    mitoses = st.slider("Mitoses Score", 1, 10, 1)
    mitotic_count_per_10hpf = st.number_input("Mitotic Count per 10 HPF", min_value=0, max_value=100, value=1)

with col3:
    st.subheader("📐 Nuclear Metrics & Texture")
    nucleus_radius_um = st.number_input("Nucleus Radius (µm)", min_value=0.0, value=10.0, step=0.1)
    nucleus_area_um2 = st.number_input("Nucleus Area (µm²)", min_value=0.0, value=300.0, step=1.0)
    nucleus_perimeter_um = st.number_input("Nucleus Perimeter (µm)", min_value=0.0, value=70.0, step=0.1)
    nuclear_texture = st.number_input("Nuclear Texture", min_value=0.0, value=15.0, step=0.1)
    nuclear_smoothness = st.number_input("Nuclear Smoothness", min_value=0.0, value=0.1, step=0.01)
    nuclear_compactness = st.number_input("Nuclear Compactness", min_value=0.0, value=0.1, step=0.01)
    nuclear_concavity = st.number_input("Nuclear Concavity", min_value=0.0, value=0.1, step=0.01)
    nuclear_symmetry = st.number_input("Nuclear Symmetry", min_value=0.0, value=0.2, step=0.01)
    fractal_dimension = st.number_input("Fractal Dimension", min_value=0.0, value=0.05, step=0.001)

st.markdown("---")

# Prediction logic
if st.button("🔮 Classify Cell Sample", type="primary", use_container_width=True):

    # 1. Map input variables to match original dataframe columns exactly (excluding sample_id and diagnosis)
    input_data = {
        'clump_thickness': clump_thickness,
        'uniformity_cell_size': uniformity_cell_size,
        'uniformity_cell_shape': uniformity_cell_shape,
        'marginal_adhesion': marginal_adhesion,
        'single_epithelial_size': single_epithelial_size,
        'bare_nuclei': bare_nuclei,
        'bland_chromatin': bland_chromatin,
        'normal_nucleoli': normal_nucleoli,
        'mitoses': mitoses,
        'nucleus_radius_um': nucleus_radius_um,
        'nucleus_area_um2': nucleus_area_um2,
        'nucleus_perimeter_um': nucleus_perimeter_um,
        'nuclear_texture': nuclear_texture,
        'nuclear_smoothness': nuclear_smoothness,
        'nuclear_compactness': nuclear_compactness,
        'nuclear_concavity': nuclear_concavity,
        'nuclear_symmetry': nuclear_symmetry,
        'fractal_dimension': fractal_dimension,
        'ki67_proliferation_pct': ki67_proliferation_pct,
        'er_status': er_status,
        'pr_status': pr_status,
        'her2_status': her2_status,
        'p53_expression_pct': p53_expression_pct,
        'dna_ploidy': dna_ploidy,
        'dna_index': dna_index,
        'mitotic_count_per_10hpf': mitotic_count_per_10hpf
    }

    # Convert to DataFrame
    input_df = pd.DataFrame([input_data])

    # 2. Transform the input data using the loaded OneHotEncoder column transformer
    transformed_x = one_enc.transform(input_df)

    # 3. Predict class and probabilities
    prediction = model.predict(transformed_x)[0]
    probabilities = model.predict_proba(transformed_x)[0]

    # Display Results Display Card
    st.subheader("📊 Classification Result")

    if prediction == 1:
        st.error(f"⚠️ **Malignant** (Confidence: {probabilities[1]*100:.1f}%)")
        st.markdown("""
        **Recommendation:** This sample shows high-risk features characteristic of malignancy.
        Further histopathological correlation and clinical review are strongly advised.
        """)
    else:
        st.success(f"✅ **Benign** (Confidence: {probabilities[0]*100:.1f}%)")
        st.markdown("""
        **Observation:** The morphological and genomic profiles match typical benign cell structures.
        """)

