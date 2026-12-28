FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY fine_print fine_print
COPY data data
RUN useradd --create-home app && chown -R app /app
USER app
EXPOSE 7860
CMD ["uvicorn", "fine_print.api:app", "--host", "0.0.0.0", "--port", "7860"]
