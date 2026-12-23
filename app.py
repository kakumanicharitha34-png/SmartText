
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="SmartText - Similarity Checker",
    page_icon="📄",
    layout="wide"
)

# --------------------------------------------------
# 2. CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
h1 {
    color: #243b64;
}
h2, h3 {
    color: #345b8c;
}
.stButton button {
    background-color: #345b8c;
    color: white;
    border-radius: 8px;
    width: 100%;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# 3. APPLICATION HEADER
# --------------------------------------------------

st.title("📄 SmartText")
st.subheader("Text Similarity Checker Using Vector Space Models")

st.write(
    "An NLP application that compares documents "
    "using TF-IDF vectorization and Cosine Similarity."
)

st.divider()

# --------------------------------------------------
# 4. TEXT PREPROCESSING
# --------------------------------------------------

def preprocess_text(text):

    text = text.lower()

    # Remove special characters and numbers
    text = re.sub(r'[^a-z\s]', ' ', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text


# --------------------------------------------------
# 5. SIDEBAR
# --------------------------------------------------

st.sidebar.title("⚙️ Project Information")

st.sidebar.write("**Project:** SmartText")
st.sidebar.write("**Domain:** Data Science and NLP")
st.sidebar.write("**Technique:** Vector Space Model")

st.sidebar.divider()

st.sidebar.info(
    "Upload documents or enter text manually "
    "to calculate their similarity."
)

# --------------------------------------------------
# 6. DOCUMENT INPUT
# --------------------------------------------------

st.header("1. Document Input")

input_method = st.radio(
    "Choose input method:",
    ["Upload TXT Files", "Enter Text Manually"],
    horizontal=True
)

documents = []
document_names = []

if input_method == "Upload TXT Files":

    uploaded_files = st.file_uploader(
        "Upload at least two text documents",
        type=["txt"],
        accept_multiple_files=True
    )

    if uploaded_files:

        for file in uploaded_files:

            content = file.getvalue().decode(
                "utf-8",
                errors="replace"
            )

            if content.strip():

                documents.append(content)
                document_names.append(file.name)

else:

    for i in range(1, 6):

        content = st.text_area(
            f"Document {i}",
            height=100,
            key=f"document_{i}"
        )

        if content.strip():

            documents.append(content)
            document_names.append(f"Document {i}")


# --------------------------------------------------
# 7. ANALYSIS BUTTON
# --------------------------------------------------

analyze = st.button(
    "🔍 Analyze Documents",
    type="primary"
)

if analyze:

    if len(documents) < 2:

        st.error("Please provide at least two documents.")

    else:

        try:

            # ------------------------------------------
            # 8. PREPROCESS DOCUMENTS
            # ------------------------------------------

            cleaned_documents = [
                preprocess_text(doc)
                for doc in documents
            ]

            if any(not doc for doc in cleaned_documents):
                st.error(
                    "One or more documents contain no usable text."
                )
                st.stop()

            st.success(
                f"{len(documents)} documents loaded successfully!"
            )

            st.divider()

            # ------------------------------------------
            # 9. TF-IDF VECTORIZATION
            # ------------------------------------------

            st.header("2. TF-IDF Vectorization")

            vectorizer = TfidfVectorizer(
                stop_words="english"
            )

            tfidf_matrix = vectorizer.fit_transform(
                cleaned_documents
            )

            feature_names = vectorizer.get_feature_names_out()

            st.write(
                "TF-IDF converts text documents into "
                "numerical vectors."
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Documents",
                len(documents)
            )

            col2.metric(
                "Vocabulary Features",
                len(feature_names)
            )

            col3.metric(
                "Vector Dimensions",
                tfidf_matrix.shape[1]
            )

            # ------------------------------------------
            # 10. DISPLAY TF-IDF VECTORS
            # ------------------------------------------

            st.subheader("Numerical Vector Representation")

            vector_df = pd.DataFrame(
                tfidf_matrix.toarray(),
                index=document_names,
                columns=feature_names
            )

            st.dataframe(
                vector_df.round(4),
                use_container_width=True
            )

            st.divider()

            # ------------------------------------------
            # 11. COSINE SIMILARITY
            # ------------------------------------------

            st.header("3. Cosine Similarity Calculation")

            similarity_matrix = cosine_similarity(
                tfidf_matrix
            )

            similarity_percentage = similarity_matrix * 100

            similarity_df = pd.DataFrame(
                similarity_percentage,
                index=document_names,
                columns=document_names
            )

            st.write(
                "Cosine similarity measures the similarity "
                "between two document vectors."
            )

            st.dataframe(
                similarity_df.round(2).style.format("{:.2f}%"),
                use_container_width=True
            )

            # ------------------------------------------
            # 12. SIMILARITY HEATMAP
            # ------------------------------------------

            st.subheader("Similarity Heatmap")

            fig, ax = plt.subplots(figsize=(9, 5))

            image = ax.imshow(
                similarity_percentage,
                cmap="Blues",
                vmin=0,
                vmax=100
            )

            ax.set_xticks(range(len(document_names)))
            ax.set_yticks(range(len(document_names)))

            ax.set_xticklabels(
                document_names,
                rotation=45,
                ha="right"
            )

            ax.set_yticklabels(document_names)

            ax.set_title("Document Similarity Matrix")

            for i in range(len(documents)):
                for j in range(len(documents)):

                    ax.text(
                        j,
                        i,
                        f"{similarity_percentage[i, j]:.1f}%",
                        ha="center",
                        va="center"
                    )

            fig.colorbar(
                image,
                ax=ax,
                label="Similarity Percentage"
            )

            plt.tight_layout()

            st.pyplot(fig)

            plt.close(fig)

            st.divider()

            # ------------------------------------------
            # 13. DOCUMENT RANKING
            # ------------------------------------------

            st.header("4. Document Similarity Ranking")

            comparisons = []

            for i in range(len(documents)):

                for j in range(i + 1, len(documents)):

                    score = similarity_percentage[i, j]

                    comparisons.append({
                        "Document 1": document_names[i],
                        "Document 2": document_names[j],
                        "Similarity (%)": round(float(score), 2)
                    })

            ranking_df = pd.DataFrame(comparisons)

            ranking_df = ranking_df.sort_values(
                by="Similarity (%)",
                ascending=False
            ).reset_index(drop=True)

            st.dataframe(
                ranking_df,
                use_container_width=True
            )

            # ------------------------------------------
            # 14. MOST SIMILAR DOCUMENTS
            # ------------------------------------------

            st.header("5. Most Similar Documents")

            best_pair = ranking_df.iloc[0]

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "First Document",
                best_pair["Document 1"]
            )

            col2.metric(
                "Second Document",
                best_pair["Document 2"]
            )

            col3.metric(
                "Similarity Score",
                f"{best_pair['Similarity (%)']:.2f}%"
            )

            # ------------------------------------------
            # 15. LINEAR ALGEBRA ANALYSIS
            # ------------------------------------------

            st.divider()

            st.header("6. Linear Algebra Analysis")

            dense_matrix = tfidf_matrix.toarray()

            matrix_rank = np.linalg.matrix_rank(
                dense_matrix
            )

            feature_dimension = dense_matrix.shape[1]

            document_span_dimension = matrix_rank

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Feature Space Dimension",
                feature_dimension
            )

            col2.metric(
                "Matrix Rank",
                matrix_rank
            )

            col3.metric(
                "Document Span Dimension",
                document_span_dimension
            )

            st.write("**Mathematical Interpretation:**")

            st.write(
                "- Vector Space: Each document is represented "
                "as a TF-IDF vector."
            )

            st.write(
                "- Linear Independence: Matrix rank indicates "
                "the number of linearly independent document rows."
            )

            st.write(
                "- Linear Span: Document vectors generate "
                "a subspace of the feature space."
            )

            st.write(
                "- Basis: A maximal linearly independent "
                "subset of document vectors forms a basis "
                "for their span."
            )

            st.write(
                "- Dimension: The rank gives the dimension "
                "of the subspace spanned by the documents."
            )

            # ------------------------------------------
            # 16. SELECT DOCUMENT VECTOR
            # ------------------------------------------

            st.divider()

            st.header("7. Individual Document Analysis")

            selected_document = st.selectbox(
                "Select a document:",
                document_names
            )

            selected_index = document_names.index(
                selected_document
            )

            selected_vector = dense_matrix[selected_index]

            nonzero_indices = np.where(
                selected_vector > 0
            )[0]

            individual_df = pd.DataFrame({
                "Word": feature_names[nonzero_indices],
                "TF-IDF Weight": selected_vector[nonzero_indices]
            })

            individual_df = individual_df.sort_values(
                by="TF-IDF Weight",
                ascending=False
            )

            st.write("Important words in the selected document:")

            st.dataframe(
                individual_df.round(4),
                use_container_width=True
            )

            # ------------------------------------------
            # 17. DOWNLOAD REPORT
            # ------------------------------------------

            st.divider()

            st.header("8. Download Results")

            csv_data = ranking_df.to_csv(
                index=False
            )

            st.download_button(
                label="⬇️ Download Similarity Report",
                data=csv_data,
                file_name="SmartText_Similarity_Report.csv",
                mime="text/csv"
            )

            st.success(
                "Analysis completed successfully!"
            )

        except ValueError as error:

            st.error(
                f"Unable to process documents: {error}"
            )

# --------------------------------------------------
# 18. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "SmartText | Text Similarity Checker Using Vector Space Models"
)

st.caption(
    "Developed using Python, Streamlit, NumPy, Pandas and Scikit-learn."
)
