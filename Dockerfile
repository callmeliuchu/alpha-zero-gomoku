FROM docker.xuanyuan.run/bitnami/pytorch:latest

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8009 \
    DEVICE=cuda \
    AGENT=mcts \
    MCTS_SIMS=32 \
    C_PUCT=1.5 \
    CHECKPOINT=/app/gomoku_az_15x15_5.pt \
    STRONG_CHECKPOINT=/app/models/gomoku_az_15x15_5_from_9x9_edge_phase3_last.pt \
    LOSS_GAMES_DIR=/app/data/loss_games


COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

COPY gomoku_alphazero.py /app/gomoku_alphazero.py
COPY access_utils.py /app/access_utils.py
COPY web_app.py /app/web_app.py
COPY skill.md /app/skill.md
COPY skill2.md /app/skill2.md
COPY web /app/web
COPY models /app/models
COPY run_web_9x9_5.sh /app/run_web_9x9_5.sh

EXPOSE 8009

CMD ["sh", "-c", "python /app/web_app.py --checkpoint \"$CHECKPOINT\" --strong-checkpoint \"$STRONG_CHECKPOINT\" --host 0.0.0.0 --port \"$PORT\" --device \"$DEVICE\" --agent \"$AGENT\" --mcts-sims \"$MCTS_SIMS\" --c-puct \"$C_PUCT\""]
