# Image Layer and Submitted Container Provenance

This directory documents the container image used for the v9af submission (attempt `173827`) and provides a clean, self-contained fallback payload Dockerfile (`image/Dockerfile`) adapted to this repository.

## 1. Bundle-first execution vs. image fallback

At v9af runtime, the bundle `train/` tree is authoritative:

- `train/run_train.sh` (the official entry script with our delegation prelude) checks `_entry_dir/opt/run_train_opt.sh` first. When that file exists and `DPA_OPT_TRAIN_DIR` is unset and `DPA_OPT_DELEGATED != 1`, it exports `DPA_TRAIN_F6=1` (only when truly unset), `DPA_OPT_TRAIN_DIR=<bundle>/train/opt`, and `DPA_OPT_DELEGATED=1`, then execs the **bundle-local** `train/opt/run_train_opt.sh`.
- Only when bundle-local `train/opt/run_train_opt.sh` is absent does `run_train.sh` look at `DPA_OPT_TRAIN_DIR` (or default `/opt/dpa-opt/train`) as a fallback wrapper location.

`image/Dockerfile` therefore lands our payload **only** under `/opt/dpa-opt/` as a fallback layer, **mirroring the bundle `train/` relative layout** so both entry and wrapper path formulas resolve identically to a real bundle:

| Repository source (build context) | Image destination |
|---|---|
| `train/run_train.sh` | `/opt/dpa-opt/train/run_train.sh` |
| `train/opt/run_train_opt.sh` | `/opt/dpa-opt/train/opt/run_train_opt.sh` |
| `train/recipes/` | `/opt/dpa-opt/train/recipes/` |
| `train/f6/` | `/opt/dpa-opt/train/f6/` |
| `LICENSE-MIT` | `/opt/dpa-opt/LICENSE-MIT` |

It intentionally:

- uses `FROM` on the official locked baseline `registry.dp.tech/dptech/dp/native/prod-4666715/4591218/dpa4-s5000-baseline:t4-r4-20261208` and nothing else (official `task.md` pins this `t4-r4-20261208` tag; we keep the official specified tag rather than inventing a digest pin);
- uses `COPY` only (zero `RUN`, zero package installation, zero network fetch, zero `ENV`, zero `ENTRYPOINT`/`CMD`/`USER`/`WORKDIR`/`SHELL` changes);
- copies only self-contained paths that exist in this repository and are not excluded by `.dockerignore` (`LICENSE-MIT` is allowed through `.dockerignore` so MIT license text ships with the MIT/starter-derived scripts);
- does **not** copy official pristine `run_train_base.sh` or official starter `md.sh` (both are excluded from redistribution and blocked by `check_image_redlines.py`).

Why this layout is path-exact (verified from script lines, also enforced by `scripts/check_image_redlines.py` and unit tests):

1. **Entry handoff (`train/run_train.sh` lines 69–89):** when `/opt/dpa-opt/train/run_train.sh` runs with `DPA_OPT_TRAIN_DIR` unset, `_entry_dir` is `/opt/dpa-opt/train` and line 70 finds `${_entry_dir}/opt/run_train_opt.sh` = `/opt/dpa-opt/train/opt/run_train_opt.sh`. It exports `DPA_OPT_TRAIN_DIR=/opt/dpa-opt/train/opt` and `DPA_OPT_DELEGATED=1` and execs that wrapper. For an external bundle whose own `run_train.sh` lacks bundle-local `opt/`, set `DPA_OPT_TRAIN_DIR=/opt/dpa-opt/train/opt` explicitly (line 77 checks `"${_opt_train_dir}/run_train_opt.sh"`, so the variable must point to `/opt/dpa-opt/train/opt`, **not** bare `/opt/dpa-opt/train`).
2. **Payload lookup (`train/opt/run_train_opt.sh` line 115):** wrapper `SCRIPT_DIR` is `/opt/dpa-opt/train/opt` and `F6_BUNDLE="$SCRIPT_DIR/../f6"` normalizes to `/opt/dpa-opt/train/f6` — exactly where `COPY train/f6/ /opt/dpa-opt/train/f6/` puts `f6_inject.py`, the other 15 `.py` modules, bucket plans, `f6-plans/`, and `autotune_seed/` (recipes are likewise under `/opt/dpa-opt/train/recipes/`).
3. **`BASE_SCRIPT` lookup (`run_train_opt.sh` lines 36–49) and SHA pin (lines 56–61):** since wrapper `SCRIPT_DIR` is `/opt/dpa-opt/train/opt` and `_OPT_TRAIN_DIR` (`DPA_OPT_TRAIN_DIR`) is `/opt/dpa-opt/train/opt`, the base script candidates are, in order:
   - `${DPA_OPT_TRAIN_DIR:-/opt/dpa-opt/train}/run_train_base.sh` only when `DPA_OPT_DELEGATED == "1"` **and that file exists** (i.e. `/opt/dpa-opt/train/opt/run_train_base.sh`);
   - otherwise `${DPA_TRAIN_BASE_SCRIPT}` if non-empty (set `export DPA_TRAIN_BASE_SCRIPT=/path/to/official/run_train_base.sh` inside the container);
   - otherwise fallback candidates `$SCRIPT_DIR/run_train_base.sh` (`/opt/dpa-opt/train/opt/run_train_base.sh`) and `$SCRIPT_DIR/../run_train_base.sh` (`/opt/dpa-opt/train/run_train_base.sh`).
   Any chosen file must still hash to `0ac0cefbe442f1dba475756d74a614f14b19be4dc301776bef4b1594753b474c`, or the wrapper exits `2`. The image never contains a baked-in `run_train_base.sh`.

Static check (stdlib only, runs on any CPU):

```bash
python3 scripts/check_image_redlines.py image/Dockerfile
```

To build locally with a Docker daemon against the official base image (requires access to `registry.dp.tech`):

```bash
docker build -f image/Dockerfile -t dpa4-s5000-v9af-payload:local .
```

## 2. Submitted image `dpa4-s5000-opt:v8` (historical build facts)

The v9af submission (`attempt 173827`, bundle storage tag `v9af-20261221`) referenced container image tag `dpa4-s5000-opt:v8` without rebuilding the image for v9af (v9af changed bundle `train/` files only):

| Field | Value |
|---|---|
| Image tag | `dpa4-s5000-opt:v8` (platform image id `216818`) |
| `image.ref` (registry tag ref) | `registry.dp.tech/dptech/dp/native/prod-4864231/4784063/dpa4-s5000-opt:v8` |
| Full `imageRef` (tag@digest) | `registry.dp.tech/dptech/dp/native/prod-4864231/4784063/dpa4-s5000-opt:v8@sha256:96a03ba14906b211b3366a69ce5606be56d217dda7c8af7e8d7408fd5e9e49b7` |
| OCI digest | `sha256:96a03ba14906b211b3366a69ce5606be56d217dda7c8af7e8d7408fd5e9e49b7` |
| Official baseline `FROM` | `registry.dp.tech/dptech/dp/native/prod-4666715/4591218/dpa4-s5000-baseline:t4-r4-20261208` |
| Build date | `2026-12-16` (`createTime` `2026-12-16T08:21:57+08:00`) |
| Build method | `bohr image build --mode remote` (remote builder Dockerfile cap requires the COPY-less embedded-payload variant `Dockerfile.remote`) |
| Local `Dockerfile.remote` SHA-256 | `8e18ad821e151ff86e65accef2058b432f83f4cb2e892eac8c64e2a3ef4a614a` (63872 bytes, 10 payload markers) |
| Server-side Dockerfile SHA-256 | `35718a6ec93843beef81badbc82d0e7c4ce61d35dc94147a2b2915722a87fffa` (63871 bytes, identical except trailing newline; instructions: `FROM` + `RUN` decode only) |

The remote build used `Dockerfile.remote` (a v7-era COPY-less Dockerfile whose `RUN` lines only base64/zlib-decode embedded files into `/opt/dpa-opt/`). That Dockerfile is **not** shipped here, because its payload list is a pre-v9 historical snapshot (see §4) and its decode-`RUN` pattern is forbidden by this repository's `image/Dockerfile` redline policy. `image/Dockerfile` in this repository is a clean `COPY`-based fallback recipe for the v9af `train/` payload, **not** a byte-identical rebuilder of `opt:v8`. Reproducing v9af does not require rebuilding any image: mount/unpack this repository's `train/` bundle inside the official image environment and run `bash train/run_train.sh ...`.

## 3. Where `/opt/dpa4-delivery/f6/overlay.tar.gz` comes from (verified)

`run_train_opt.sh` extracts `/opt/dpa4-delivery/f6/overlay.tar.gz` into `/dev/shm/f6` at runtime (`tar -xzf ... -C /dev/shm/f6`, `/opt` untouched) and overlays our `train/f6/` adaptations and bucket plans on top.

Read-only verification in the project archive (`runs/analysis/official-community-deepdive/speedup-evolution.md`, `runs/analysis/official-ecosystem-clues/report.md`, and pod forensic exports from pods launched directly on official baseline `t4-r4-20261208`) shows that **`/opt/dpa4-delivery` is the official F6 delivery payload already baked into the official locked `t4-r4-20261208` baseline image itself** — it is present on baseline-image pods before any `opt:v8` layer is added. Neither `opt:v8` (which only wrote under `/opt/dpa-opt/`) nor our `image/Dockerfile` creates `/opt/dpa4-delivery`.

Attested properties of the official F6 overlay tarball on that baseline image:

- Path: `/opt/dpa4-delivery/f6/overlay.tar.gz`
- SHA-256: `8ecbaf9b5be9a1ff0f1b02c68a51f5e0ec5c90849b21b532129c7d55195842ca` (365,462 bytes)
- Contents: 126 files (`+ 2` directories); `archives.json` nine-manifest pins 125 file hashes; core modules `production_runtime.py`, `production_builder.py`, `g1_bucket.py`, `capture_lease.py`, `cold_admission.py`, etc. are official organizer code.

Consequently:

- Modules such as `production_runtime.py`, `capture_lease.py`, `map_plan.py`, `frozen_maps.py`, `execution_contract.py`, and `input_pool.py` come from the **official organizer delivery inside the official image**, not from our self-authored code. They are **not** redistributed in this repository (nor is `run_train_base.sh`).
- `run_train_opt.sh` fails closed with exit code `2` if `/opt/dpa4-delivery/f6/overlay.tar.gz` is missing, and validates official module presence and SHA/anchor pins during derivation.
- Readers without Bohrium / official contest image access cannot run S5000 training locally; see root `README.md` for CPU-only verification commands that anyone can run.

## 4. Historical `opt:v8` image payload inventory (archive record only)

The table below lists the exact 10 payload markers embedded in the historical `opt:v8` `Dockerfile.remote` (`# payload: <source> -> <dest> sha256:<sha256>`), recorded for build provenance only:

| # | Historical build-context source (v7/v8 era, NOT this repo's file set) | Image destination | SHA-256 recorded in v8 build |
|---|---|---|---|
| 1 | `speed/train/run_train_opt.sh` | `/opt/dpa-opt/train/run_train_opt.sh` | `01e1c2290903d5cb0e28b5c51a13f58911a8b9d9f604cac0fc7df3bd102e0ee6` |
| 2 | `speed/train/run_train_base.sh` (official pristine copy) | `/opt/dpa-opt/train/run_train_base.sh` | `0ac0cefbe442f1dba475756d74a614f14b19be4dc301776bef4b1594753b474c` |
| 3 | `tools/dpa/train_opt/__init__.py` (legacy, not shipped) | `/opt/dpa-opt/train_opt/__init__.py` | `537f233391d2f893b9ff0a4283683d7d1c356ff3f9e082f3194cc26503bc6a13` |
| 4 | `tools/dpa/train_opt/fused_adam.py` (legacy, not shipped) | `/opt/dpa-opt/train_opt/fused_adam.py` | `1168332f8d1cfc13bd0374d46d49ea842e6212bac51e5c76dc1edb2e0f0adb9b` |
| 5 | `tools/dpa/train_opt/graph_step.py` (legacy, not shipped) | `/opt/dpa-opt/train_opt/graph_step.py` | `bd04281a290ed9aeffdc16830bb5bdcb05a02c31638638476087a125b6d1e14b` |
| 6 | `tools/dpa/train_opt/prefetch.py` (legacy, not shipped) | `/opt/dpa-opt/train_opt/prefetch.py` | `b64b26de04444f9e7847d8feb2c38a4e68634ef18bf9b3dc2fb448ade4414028` |
| 7 | `tools/dpa/train_opt/sync_elim_patch.py` (legacy, not shipped) | `/opt/dpa-opt/train_opt/sync_elim_patch.py` | `b07761b810734c53871129a818b102a200a50179097b8569db767c8e07ae1571` |
| 8 | `tools/dpa/train_opt/trainer_ext.py` (legacy, not shipped) | `/opt/dpa-opt/train_opt/trainer_ext.py` | `08b148c138bcec48918682fdf988bc854126a95d9881859b9d5e9ab9063237a8` |
| 9 | `speed/smoke/train_ab.py` (smoke script, not shipped) | `/opt/dpa-opt/smoke/train_ab.py` | `0b3564c6ed0023fbfc1730f132bcf8aa80e89fd88f8132cb38cce6824b53fbfd` |
| 10 | `tools/dpa/telemetry.py` (legacy telemetry, not shipped) | `/opt/dpa-opt/telemetry.py` | `9b8d8aef0056b7969e623396d6778ef9ad77b90396545da84f3f574c3cbe481e` |

**Why rows 3–8 are not in this repository:** they belong to the pre-F6 `train_opt` (`fixed_build` / `fused_adam` / `sync_elim`) route from mid-December. v9af's `run_train_opt.sh` explicitly refuses combining `DPA_TRAIN_FIXED_BUILD` or `DPA_TRAIN_SYNC_ELIM` with F6 capture (exit code `3`), and v9af executes its bundle-local `train/opt/run_train_opt.sh` + `train/f6/` from the submission/bundle payload, shadowing the older image wrapper. Row 2 is official organizer starter material and is intentionally not redistributed (supplied by the user at runtime). None of these historical paths is needed for v9af bundle-first execution.
