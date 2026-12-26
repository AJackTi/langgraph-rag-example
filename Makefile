PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest

.PHONY: setup lock test ingest graph eval demo chat

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install --require-hashes -r requirements.lock
	.venv/bin/pip install --no-deps -e .

# Refresh requirements.lock after changing dependencies in pyproject.toml (needs uv)
lock:
	uv pip compile pyproject.toml --extra dev --universal --python-version 3.11 --generate-hashes --upgrade -o requirements.lock

test:
	$(PYTEST) -v

ingest:
	$(PYTHON) -m langgraph_rag ingest

graph:
	$(PYTHON) -m langgraph_rag graph

eval:
	$(PYTHON) -m langgraph_rag eval-scenarios

chat:
	$(PYTHON) -m langgraph_rag chat --thread demo-1 --trace

demo: ingest graph
	@echo ""
	@echo "--- 1) Direct Greeting (Adaptive Routing skips retrieval) ---"
	$(PYTHON) -m langgraph_rag ask "Xin chào, bạn có thể giúp gì cho tôi?" --trace
	@echo ""
	@echo "--- 2) CRAG Query-Rewrite Recovery (vague disk-full query) ---"
	$(PYTHON) -m langgraph_rag ask "web báo hết chỗ ghi đọc thôi, ổ đầy quá phải làm sao?" --trace
	@echo ""
	@echo "--- 3) Self-RAG Hallucination Catch & Repair ---"
	$(PYTHON) -m langgraph_rag ask "Lỗi NDB-1042 xử lý thế nào?" --simulate-hallucination --trace
	@echo ""
	@echo "--- 4) Out-of-Scope Fail-Closed Refusal ---"
	$(PYTHON) -m langgraph_rag ask "NovaDB có hỗ trợ chạy máy chủ dưới đáy đại dương không?" --trace
	@echo ""
	@echo "--- 5) Evaluate All 6 Agentic RAG Trajectories ---"
	$(PYTHON) -m langgraph_rag eval-scenarios
