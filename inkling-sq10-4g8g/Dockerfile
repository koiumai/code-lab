# Pin the environment used for the experiments; model weights are mounted at runtime.
FROM runpod/pytorch:2.1.0-cu1281-torch280-ubuntu2404
ARG ENGINE_URL=https://github.com/Niko1221/Strata/releases/download/v0.2.25/strata-inkling-0.1.73-linux-x86_64-cuda-cuda12.tar.gz
ARG ENGINE_SHA256=3253833b3302480619dea38feefcd236f2cfe2b1bbb3edbae242330b59e1df93
RUN mkdir -p /opt/inkling && curl -fL --retry 3 "${ENGINE_URL}" -o /tmp/inkling.tar.gz \
 && echo "${ENGINE_SHA256}  /tmp/inkling.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/inkling.tar.gz -C /opt/inkling && rm /tmp/inkling.tar.gz
COPY entrypoint.sh /opt/inkling/entrypoint.sh
COPY measure.py /opt/inkling/measure.py
RUN chmod 755 /opt/inkling/entrypoint.sh
ENV MODEL_PATH=/models/Inkling-2-Mini-SQ-10.strata \
    PROFILE=balanced MODE=bench MAX_CONTEXT=32768 KV=fp8 CHUNK=128 \
    CPU_THREADS=12 VRAM_TARGET_MIB=4096 PROMPT_LEN=64 GEN=128
WORKDIR /opt/inkling
ENTRYPOINT ["/opt/inkling/entrypoint.sh"]
