FROM python:3.12-slim
WORKDIR /srv
RUN pip install --no-cache-dir torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --create-home web
USER web
EXPOSE 7860
CMD ["python", "app/server.py", "--host", "0.0.0.0", "--port", "7860"]
