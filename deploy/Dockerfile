FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml ./
COPY inferbench ./inferbench
RUN pip install --no-cache-dir .
RUN useradd -m bench && mkdir /results && chown bench:bench /results
USER bench
ENTRYPOINT ["inferbench"]
CMD ["run", "--output", "/results/mock.json"]
