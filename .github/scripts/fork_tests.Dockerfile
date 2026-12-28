# Build with files from the default branch only. No PR input or private data in layers.
FROM python:3.11-bookworm@sha256:59ce5371bb6eb927616f5882ac7a38a9230df547ef128c25f2e52327c2639fc6
ENV PIP_NO_CACHE_DIR=1
COPY requirements.txt pyproject.toml /opt/
RUN python - <<'PY'
import tomllib

with open("/opt/pyproject.toml", "rb") as source:
    config = tomllib.load(source)
build = config["build-system"]["requires"]
tests = config["project"]["optional-dependencies"]["test"]
with open("/opt/test.txt", "w") as requirements:
    print(*build, *tests, sep="\n", file=requirements)
PY
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision \
    && python -m pip install -r /opt/requirements.txt -r /opt/test.txt

ENV HOME=/tmp/home PATH="/tmp/home/.local/bin:${PATH}" PIP_NO_INDEX=1 MPLBACKEND=Agg PYTHON_SKIP_TKINTER=1 \
    CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
COPY .github/scripts/run_fork_tests.sh /opt/
USER 1000:1000
ENTRYPOINT ["bash", "/opt/run_fork_tests.sh"]
