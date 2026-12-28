# DPA4C on MTT S5000 - v9af fallback optimization payload layer.
# Build context: repository root (e.g. `docker build -f image/Dockerfile .`).
#
# Incremental layer ONLY on the official locked t4-r4 baseline image:
#   - payload lands exclusively under /opt/dpa-opt/;
#   - COPY-only: zero RUN, zero package installs, zero network access;
#   - zero ENV: every optimization switch stays at image defaults;
#   - no ENTRYPOINT / CMD / USER / SHELL / WORKDIR changes;
#   - official pristine run_train_base.sh and official starter md.sh are NOT copied.
# At v9af runtime, submission/bundle `train/run_train.sh` prefers bundle-local
# `train/opt/run_train_opt.sh` + `train/f6/`; this /opt/dpa-opt payload is a fallback.

FROM registry.dp.tech/dptech/dp/native/prod-4666715/4591218/dpa4-s5000-baseline:t4-r4-20261208

COPY train/run_train.sh /opt/dpa-opt/train/run_train.sh
COPY train/opt/run_train_opt.sh /opt/dpa-opt/train/run_train_opt.sh
COPY train/recipes/ /opt/dpa-opt/train/recipes/
COPY train/f6/ /opt/dpa-opt/train/f6/
