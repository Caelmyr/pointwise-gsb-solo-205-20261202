FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 SNOWSECTION_DATA=/data OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /opt/snowsection
COPY requirements.lock .
COPY .wheelhouse /opt/wheels
RUN if find /opt/wheels -name '*.whl' | grep -q .; then \
        pip install --no-index --find-links=/opt/wheels -r requirements.lock; \
    else pip install --no-cache-dir -r requirements.lock; fi
COPY snowsection ./snowsection
COPY static ./static
RUN mkdir -p /data
EXPOSE 8080
HEALTHCHECK --interval=4s --timeout=3s --start-period=4s CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2)"]
CMD ["python","-m","snowsection.web"]
