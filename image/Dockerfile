# DPA4C on MTT S5000 - v9af fallback optimization payload layer.
# Build context: repository root (e.g. `docker build -f image/Dockerfile .`).
#
# Incremental layer ONLY on the official locked t4-r4 baseline image:
#   - payload lands exclusively under /opt/dpa-opt/;
#   - COPY-only: zero RUN, zero package installs, zero network access;
#   - zero ENV: every optimization switch stays at image defaults;
#   - no ENTRYPOINT / CMD / USER / SHELL / WORKDIR changes;
#   - official pristine run_train_base.sh and official starter md.sh are NOT copied.
# Layout mirrors bundle train/ under /opt/dpa-opt/train/ so script formulas resolve:
#   - run_train.sh looks for ${_entry_dir}/opt/run_train_opt.sh
#     -> /opt/dpa-opt/train/opt/run_train_opt.sh;
#   - run_train_opt.sh uses F6_BUNDLE="$SCRIPT_DIR/../f6"
#     -> /opt/dpa-opt/train/opt/../f6 = /opt/dpa-opt/train/f6 (matches train/f6/ COPY);
#   - LICENSE-MIT is shipped alongside MIT / starter-derived scripts for attribution.

FROM registry.dp.tech/dptech/dp/native/prod-4666715/4591218/dpa4-s5000-baseline:t4-r4-20261208

COPY train/run_train.sh /opt/dpa-opt/train/run_train.sh
COPY train/opt/run_train_opt.sh /opt/dpa-opt/train/opt/run_train_opt.sh
COPY train/recipes/ /opt/dpa-opt/train/recipes/
COPY train/f6/ /opt/dpa-opt/train/f6/
COPY LICENSE-MIT /opt/dpa-opt/LICENSE-MIT
