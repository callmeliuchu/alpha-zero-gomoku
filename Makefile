.PHONY: build up run down stop restart logs ps shell test clean help

IMAGE_NAME ?= alpha-zero-gomoku
IMAGE_TAG ?= latest
PORT ?= 8009
COMPOSE_FILE ?= docker-compose.yml

build:
	docker compose -f $(COMPOSE_FILE) build

up:
	mkdir -p docker-data
	mkdir -p models
	docker compose -f $(COMPOSE_FILE) up -d

run: up

down:
	docker compose -f $(COMPOSE_FILE) down

stop: down

restart:
	docker compose -f $(COMPOSE_FILE) restart

logs:
	docker compose -f $(COMPOSE_FILE) logs -f gomoku

ps:
	docker compose -f $(COMPOSE_FILE) ps

shell:
	docker compose -f $(COMPOSE_FILE) exec gomoku sh

test:
	python -m pytest tests/ -v

clean:
	docker compose -f $(COMPOSE_FILE) down --remove-orphans --volumes

help:
	@echo "Gomoku Agent Arena - Make commands"
	@echo ""
	@echo "  build      Build Docker image"
	@echo "  up         Start container in background (port $(PORT))"
	@echo "  run        Alias of 'up'"
	@echo "  down       Stop and remove container"
	@echo "  stop       Alias of 'down'"
	@echo "  restart    Restart running container"
	@echo "  logs       Tail service logs"
	@echo "  ps         Show service status"
	@echo "  shell      Open shell in running container"
	@echo "  test       Run tests"
	@echo "  clean      Stop and remove container and named volumes"
	@echo ""
	@echo "  Variables:"
	@echo "    IMAGE_NAME=$(IMAGE_NAME)"
	@echo "    IMAGE_TAG=$(IMAGE_TAG)"
	@echo "    PORT=$(PORT)"
	@echo "    COMPOSE_FILE=$(COMPOSE_FILE)"
