FROM python:3.12-slim-bookworm

WORKDIR /opt/deepfilter
RUN python -m pip install --no-cache-dir \
    fastapi==0.115.12 python-multipart==0.0.20 uvicorn==0.34.3 \
    numpy==1.26.4 soundfile==0.13.1

# The upstream x86-64 CPU executable includes the DeepFilterNet3 model.
ADD --checksum=sha256:70775e251eee44c0f2451a1e833326cf8bcbbe304d3e7cd12851e6fce72ef7da \
    https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-x86_64-unknown-linux-musl \
    /usr/local/bin/deep-filter
RUN chmod 755 /usr/local/bin/deep-filter && deep-filter --version

COPY --chmod=644 service.py ./
USER nobody
EXPOSE 7880
CMD ["python", "-m", "uvicorn", "service:app", "--host", "127.0.0.1", "--port", "7880"]
