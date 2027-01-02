FROM python:3.11-slim
RUN pip install --no-cache-dir \
    numpy==2.4.6 \
    pandas==3.1.2 \
    scipy==1.17.1 \
    matplotlib==3.11.2 \
    openpyxl==3.1.5 \
    scikit-learn==1.9.1

# AI-written code runs as a normal user, not as root
RUN useradd --create-home --uid 1000 runner
USER runner
