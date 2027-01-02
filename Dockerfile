ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim-trixie AS base

FROM base AS tools
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && curl -fsSL -o /etc/apt/keyrings/llvm.asc https://apt.llvm.org/llvm-snapshot.gpg.key \
    && . /etc/os-release \
    && echo "deb [signed-by=/etc/apt/keyrings/llvm.asc] https://apt.llvm.org/$VERSION_CODENAME/ llvm-toolchain-$VERSION_CODENAME-22 main" \
        > /etc/apt/sources.list.d/llvm.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        clang-22 gcc libc6-dev libubsan1 llvm-22 mlir-22-tools \
    && rm -rf /var/lib/apt/lists/*
ENV PATH="/usr/lib/llvm-22/bin:${PATH}"

FROM base AS build
WORKDIR /src
COPY pyproject.toml .
RUN python -m venv /venv \
    && python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb')); \
print(*p['build-system']['requires'], *p['project']['dependencies'], *p['project']['optional-dependencies']['dev'], sep='\\n')" > /requirements.txt \
    && /venv/bin/pip install --no-cache-dir -r /requirements.txt \
    && cp -r "$(/venv/bin/python -c 'from llvm_irbridge import reader; print(reader.BUILD.parent)')" /native
COPY README.md LICENSE ./
COPY deity_informant_emitc deity_informant_emitc
COPY tests tests
RUN /venv/bin/python -m build --no-isolation --outdir /dist \
    && /venv/bin/pip install --no-deps --force-reinstall /dist/*.whl

FROM tools AS reader
RUN apt-get update && apt-get install -y --no-install-recommends g++ libmlir-22-dev llvm-22-dev \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /native /native
RUN LLVM_CONFIG=llvm-config-22 sh /native/build-reader.sh /irbridge-read

FROM base AS bare
WORKDIR /src
COPY --from=build /dist /dist
COPY pyproject.toml tools/bare_imports.py ./
RUN pip install --no-cache-dir /dist/*.whl && pip check && python bare_imports.py > /bare.txt

FROM tools AS test
ENV PATH="/venv/bin:${PATH}" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
COPY --from=build /venv /venv
COPY --from=build /dist /dist
COPY --from=bare /bare.txt /bare.txt
COPY --from=reader /irbridge-read /usr/local/bin/
WORKDIR /src
COPY pyproject.toml .
COPY deity_informant_emitc deity_informant_emitc
COPY tests tests
COPY tools tools
WORKDIR /checks
COPY pyproject.toml .
COPY tests tests
CMD ["pytest", "tests/", "-n", "auto", "--dist=worksteal", "--cov=deity_informant_emitc", "--cov-fail-under=86"]
