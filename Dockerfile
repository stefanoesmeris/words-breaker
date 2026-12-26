# ---- Stage 1: build the Rust binary ----
FROM rust:1-bookworm AS build
WORKDIR /src
COPY src-rust/ .
RUN cargo build --release

# ---- Stage 2: runtime (python stdlib only) ----
FROM python:3.12-slim-bookworm
WORKDIR /app
COPY --from=build /src/target/release/words-breaker /usr/local/bin/words-breaker
COPY app/ /app/
ENV WORDS_BREAKER_BIN=/usr/local/bin/words-breaker \
    WORDS_BREAKER_WORKDIR=/data \
    PORT=3737
RUN mkdir -p /data
EXPOSE 3737
CMD ["python3", "-I", "server.py"]
