FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY batteryvalue ./batteryvalue
ENTRYPOINT ["python", "-m", "batteryvalue.run"]
CMD ["--source", "synthetic", "--out", "/app/results"]
