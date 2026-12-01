FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY vgt ./vgt
COPY examples ./examples

RUN pip install --no-cache-dir .

ENTRYPOINT ["vgt"]
CMD ["doctor"]
