# ==================== BASE IMAGE ====================

FROM python:3.12-slim


# ==================== ENVIRONMENT ====================

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1


# ==================== WORKING DIRECTORY ====================

WORKDIR /app


# ==================== DEPENDENCIES ====================

COPY requirements.txt .

RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir -r requirements.txt


# ==================== PROJECT FILES ====================

COPY src/ ./src/

COPY artifacts/ ./artifacts/

COPY data/ ./data/


# ==================== PORT ====================

EXPOSE 8000


# ==================== START APPLICATION ====================

CMD ["python", "-m", "uvicorn", "src.api:app", \
     "--host", "0.0.0.0", "--port", "8000"]