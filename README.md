# AutoGen Data Analyzer

Ask questions about a CSV, Excel or PDF file in plain English. AI agents write Python code, run it safely inside Docker, and explain the result.

## Features
- Upload CSV, Excel (.xlsx) or PDF files (PDFs must contain tables with borders)
- Ask questions in natural language
- Automatic data cleaning with a cleaning report
- Interactive charts (Plotly): hover, zoom, and edit type, title, colour and labels
- Interactive histograms and box plots with value, group, log scale and bin controls
- Key findings and a downloadable Word report
- 12-month sales forecast (needs a date column and at least 24 months of data)
- Generated code and its output are visible in the app
- AI-written code runs inside a Docker container

## How it works
| Agent | Job | Uses Gemini |
|---|---|---|
| DataLoader | Reads the CSV, Excel or PDF file | No |
| DataCleaner | Runs fixed cleaning rules (`clean.py`) | No |
| FeatureEngineer | Adds year, month, quarter and weekday columns from dates (`features.py`) | No |
| DataAnalyzer | Answers general questions with pandas code | Yes |
| Predictor | Forecasts sales and predicts numbers (`forecast.py`, `predict.py`) | Yes |
| Visualizer | Draws charts | Yes |
| ReportGenerator | Writes up to 3 key findings | Yes |

CodeExecutor runs all Python code inside Docker.

```
Upload -> DataLoader -> DataCleaner -> FeatureEngineer
       -> DataAnalyzer, Predictor or Visualizer <-> CodeExecutor
       -> ReportGenerator -> App and Word report
```

Keywords in the question choose one of DataAnalyzer, Predictor or Visualizer. That agent and CodeExecutor take turns using AutoGen `RoundRobinGroupChat`.

## Forecasting
The agent runs `forecast.py`, which uses linear regression with a time trend and month features. It is tested on the last 12 months of data.

| Method (Superstore data) | Mean absolute error |
|---|---|
| Linear regression | 10,839.52 |
| Same month last year | 15,444.18 |

The model's error is about 30% lower than this simple baseline, based on one test year.

## Tech stack
Python, AutoGen, Google Gemini API, Docker, Streamlit, pandas, Matplotlib, Plotly, scikit-learn

## Setup (Windows)
You need Python and Docker Desktop.

```
python -m venv venv
venv\Scripts\activate
pip install autogen-agentchat "autogen-ext[openai,docker]" streamlit pandas openpyxl python-dotenv matplotlib plotly python-docx scikit-learn pdfplumber
docker build -t data-analyzer .
```

Create a `.env` file with your Gemini API key. Use the same variable name that the code reads:

```
GEMINI_API_KEY=your_key_here
```

## Run
Start Docker Desktop, then:

```
streamlit run app.py
```

## Example questions
- Which category has the highest total sales?
- Show a pie chart of total sales by category
- Forecast sales for the next 12 months
- Show a scatter plot of salary against years of experience
- Show a histogram of sales
- Predict the salary for 12 years of experience
- What is the highest salary, and how many years of experience does that person have?

## Screenshots
![Pie chart of sales by category]
<img width="1740" height="550" alt="pie_chart" src="https://github.com/user-attachments/assets/50c47b1d-ddd2-4480-8a6c-cbeaa078dd17" />

![Answer from an uploaded salary file]
<img width="1740" height="785" alt="salary_answer" src="https://github.com/user-attachments/assets/fdb26151-dd99-4793-a08a-c75cefd33ea5" />

![12-month sales forecast]

<img width="1740" height="500" alt="forecast" src="https://github.com/user-attachments/assets/7de4957d-1a80-481f-865c-aa8f4c6b7eb4" />

## Limitations
- PDF support reads only tables with borders. Scanned pages and plain text are not supported.
- If a PDF has several different tables, only the largest one is analyzed.
- AI-generated answers can be wrong, so check important results.
- Predictions use linear regression only and are less reliable outside the range of the data.

## Future work
- Support for scanned PDFs and tables without borders
- More prediction models besides linear regression
- Moving to Microsoft Agent Framework, since AutoGen is in maintenance mode
