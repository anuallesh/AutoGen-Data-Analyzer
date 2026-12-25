FROM python:3.11-slim
RUN pip install --no-cache-dir pandas matplotlib openpyxl

RUN pip install --no-cache-dir scikit-learn
