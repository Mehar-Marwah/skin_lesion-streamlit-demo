# HAM10000 Skin Lesion Classification

Deploy this folder to Streamlit Community Cloud from a GitHub repository.
Select `streamlit_demo/app_full.py` as the entry point and Python 3.12 in Advanced settings.
Include both .keras files and keep the streamlit_demo folder intact.

The first launch downloads the ISIC 2018 Task 3 training archives and checks that all 10,015 images match the labels. A host restart may require downloading them again. The app browses and classifies gallery images, and classifies uploaded JPG and PNG photos with both MobileNetV2 models.

Educational research demo. Predictions are not for clinical use.

Dataset: Tschandl, Rosendahl and Kittler (2018), [HAM10000](https://doi.org/10.1038/sdata.2018.161), distributed by [ISIC](https://challenge.isic-archive.com/data/#2018) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
