FROM docker.xuanyuan.run/library/bitnami/pytorch

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8009 \
    DEVICE=auto \
    AGENT=mcts \
    MCTS_SIMS=128 \
    C_PUCT=1.5 \
    CHECKPOINT=/app/models/gomoku_az_15x15_5.pt \
    LOSS_GAMES_DIR=/app/data/loss_games

RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

COPY gomoku_alphazero.py /app/gomoku_alphazero.py
COPY web_app.py /app/web_app.py
COPY web /app/web
COPY run_web_9x9_5.sh /app/run_web_9x9_5.sh

EXPOSE 8009

CMD ["sh", "-c", "python /app/web_app.py --checkpoint \"$CHECKPOINT\" --host 0.0.0.0 --port \"$PORT\" --device \"$DEVICE\" --agent \"$AGENT\" --mcts-sims \"$MCTS_SIMS\" --c-puct \"$C_PUCT\""]
