FROM python:3.11-slim

EXPOSE 5012
WORKDIR /app

COPY requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt

COPY web/ ./web/
COPY DATA/ ./DATA/
COPY ergr_revised/ERGR_consolidated_revised/code/followup/granules.py ./ergr_revised/ERGR_consolidated_revised/code/followup/granules.py
COPY ergr_revised/ERGR_consolidated_revised/code/followup/interactive.py ./ergr_revised/ERGR_consolidated_revised/code/followup/interactive.py

ENV PYTHONUNBUFFERED=1
CMD ["uvicorn", "web.server:app", "--host", "0.0.0.0", "--port", "5012"]
