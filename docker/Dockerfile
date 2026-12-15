# Isaac Lab release-v2 image for the Volcengine pipeline: one build step, no build args required.
#
# This is the file the deployment pipeline builds. It is the v1 `docker/Dockerfile` brought forward to
# Isaac Lab v3.0.0: the Volcengine-specific parts (domestic package mirrors, oniond, tini as PID 1) are
# unchanged, and the parts that used to install Isaac Lab itself are gone, because BASE_IMAGE already
# carries Isaac Sim 6.2 and the locked dependency set.
#
#     docker build -f docker/Dockerfile -t <name>:<tag> .
#
# BASE_IMAGE defaults to the copy of NVIDIA's published Isaac Lab v3.0.0 image (nvcr.io/nvidia/isaac-lab:3.0.0)
# in the Volcengine registry, the v3.0.0 counterpart of v1's `physicalai/isaaclab:2.3.2`. It carries Isaac Sim 6.2
# and the `uv.lock` dependency set in /opt/isaaclab-venv, so this file needs nothing built first.
#
# The copy has the same content and image config as the official image; only the layering differs. The official
# image keeps all of /isaac-sim in one 9.8 GiB layer, and the pipeline's push step cannot handle a layer above
# 8 GiB, so any image built on it fails to push there. `docker/relayer_base_image.py` produced the copy: it splits
# that one layer into eight, verifies every file against the original, and pushes the result. Rerun it when the
# base version changes.
#
# The copy pulls anonymously. To build on the official image instead (a local `docker push` has no layer size
# limit):
#
#     docker build -f docker/Dockerfile --build-arg BASE_IMAGE=nvcr.io/nvidia/isaac-lab:3.0.0 -t <name>:<tag> .
#
# Off the Volcengine network neither the package mirrors nor the oniond repository resolves, and the base
# image above is unreachable. NO_MIRROR=1 skips every step that depends on them and builds against the
# upstream sources; pair it with the official base image:
#
#     docker build -f docker/Dockerfile --build-arg NO_MIRROR=1 \
#         --build-arg BASE_IMAGE=nvcr.io/nvidia/isaac-lab:3.0.0 -t <name>:<tag> .
#
# TORCH_CUDA selects the torch build. cu130 (the default) is the build of uv.lock and needs an NVIDIA driver
# of the 580 series or newer, which is what this image is supported on. cu128 is the same torch version built
# against CUDA 12.8, kept for hosts on an older driver; it is not covered by the release note.
ARG BASE_IMAGE=iaas-us-cn-beijing.cr.volces.com/physicalai/isaac-lab-base:3.0.0
FROM ${BASE_IMAGE}

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
USER root

# Package sources. The mirrors below live on the Volcengine network and are unreachable from a
# public runner, so every mirror-dependent step is gated on this flag. Build with
# --build-arg NO_MIRROR=1 to go straight to the upstream sources instead.
#
# Default is mirror mode: this image is built for, and deployed on, Volcengine.
ARG NO_MIRROR
ENV NO_MIRROR=${NO_MIRROR}

# Isaac Sim 6.2 moved its base to Ubuntu 24.04 (noble); v1's was 22.04 (jammy). Both source
# layouts are handled because the format changed in 24.04: deb822 (.sources) from 24.04 on, the
# one-line sources.list before it. Whichever this image happens to carry gets rewritten; the
# other branch is a no-op.
RUN if [ "$NO_MIRROR" != "1" ]; then \
        if [ -f /etc/apt/sources.list.d/ubuntu.sources ]; then \
            sed -i \
                -e 's@//.*archive.ubuntu.com@//mirrors.ivolces.com@g' \
                -e 's@//security.ubuntu.com@//mirrors.ivolces.com@g' \
                -e 's@//ports.ubuntu.com@//mirrors.ivolces.com@g' \
                /etc/apt/sources.list.d/ubuntu.sources; \
        fi; \
        if [ -f /etc/apt/sources.list ]; then \
            sed -i \
                -e 's@//.*archive.ubuntu.com@//mirrors.ivolces.com@g' \
                -e 's@//security.ubuntu.com@//mirrors.ivolces.com@g' \
                -e 's@//ports.ubuntu.com@//mirrors.ivolces.com@g' \
                /etc/apt/sources.list; \
        fi; \
    fi

# PyPI stays on Aliyun rather than Volcengine: the Volcengine PyPI mirror only carries upstream
# PyPI projects, and packages published outside it resolve to 404 there.
#
# Set as ENV, not just a config file, so it survives into the running container -- anyone who
# installs a package inside the pod gets the mirror too. v2 drives installs through `uv`, which
# reads UV_DEFAULT_INDEX; PIP_* is kept for a plain `pip` someone runs by hand.
ENV PIP_INDEX_URL=${NO_MIRROR:+"https://pypi.org/simple/"}
ENV PIP_INDEX_URL=${PIP_INDEX_URL:-"https://mirrors.aliyun.com/pypi/simple"}
ENV PIP_TRUSTED_HOST=${NO_MIRROR:+"pypi.org"}
ENV PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST:-"mirrors.aliyun.com"}
ENV UV_DEFAULT_INDEX=${PIP_INDEX_URL}

# Hugging Face downloads (datasets, pretrained checkpoints) through the domestic mirror.
ENV HF_ENDPOINT=${NO_MIRROR:+"https://huggingface.co"}
ENV HF_ENDPOINT=${HF_ENDPOINT:-"https://hf-mirror.com"}

# Written to pip.conf as well, so the mirror keeps applying if someone clears the variables at
# runtime. Written directly rather than via `pip config set` so this layer does not depend on
# where the interpreter lives in the base image.
RUN mkdir -p /root/.config/pip && \
    printf '[global]\nindex-url = %s\ntrusted-host = %s\n' \
        "${PIP_INDEX_URL}" "${PIP_TRUSTED_HOST}" > /root/.config/pip/pip.conf

# tini becomes PID 1 (see ENTRYPOINT at the end of this file). curl and gnupg are needed to
# add the repository below. patch is what sac_port/apply.sh runs; the base image gets it only
# as a transitive dependency of build-essential, so name it here rather than rely on that.
RUN apt-get update && apt-get install -y --no-install-recommends \
        tini curl gnupg ca-certificates patch && \
    apt -y autoremove && apt clean autoclean && \
    rm -rf /var/lib/apt/lists/*

# oniond (onion-ai-data), the Volcengine data acceleration daemon, from the internal
# extra-tools repository. That repository resolves only on the Volcengine network, so this is
# gated the same way as the mirrors -- a NO_MIRROR=1 build simply omits oniond.
#
# The suite comes from the image's own codename rather than a literal: v1 pinned `jammy`, which
# this image is not. extra-tools carries onion-ai-data for both jammy and noble.
RUN if [ "$NO_MIRROR" != "1" ]; then \
        . /etc/os-release && \
        curl -fsSL https://mirrors.ivolces.com/extra-tools/ubuntu/GPG-KEY-system \
            | gpg --dearmor -o /etc/apt/trusted.gpg.d/volc-extra-tools.gpg && \
        echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/trusted.gpg.d/volc-extra-tools.gpg] http://mirrors.ivolces.com/extra-tools/ubuntu ${VERSION_CODENAME} main" \
            > /etc/apt/sources.list.d/volctools.list && \
        apt-get update && apt-get install -y onion-ai-data && \
        apt clean autoclean && rm -rf /var/lib/apt/lists/*; \
    fi

# ---------------------------------------------------------------------------------------------
# From here on nothing is Volcengine-specific: the branch sources, the torch variant, the SAC port,
# the packages the base image leaves out, and the entry point.
# ---------------------------------------------------------------------------------------------

ARG TORCH_CUDA=cu130
ARG TORCH_VERSION=2.11.0
ARG TORCHVISION_VERSION=0.26.0
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl

ENV ISAACLAB_PATH=/workspace/isaaclab
ENV VIRTUAL_ENV=/opt/isaaclab-venv

# The sources of this branch, replacing the base image's copy. The venv installed them editable,
# so the packages under source/ are picked up in place.
COPY --chown=isaaclab:isaaclab . ${ISAACLAB_PATH}/

# The cu128 variant swaps torch and torchvision only, for hosts on the 535 / 550 driver series
# where the locked cu130 build reports the driver as too old. Their CUDA 12 runtime packages are
# installed alongside; every other package keeps its locked version (torch and torchvision are
# pinned through the constraints file, so the resolver cannot move them or pull a different
# build in).
RUN if [ "${TORCH_CUDA}" != "cu130" ]; then \
        printf 'torch==%s+%s\ntorchvision==%s+%s\n' \
            "${TORCH_VERSION}" "${TORCH_CUDA}" "${TORCHVISION_VERSION}" "${TORCH_CUDA}" > /tmp/torch-constraints.txt && \
        uv pip install --python ${VIRTUAL_ENV}/bin/python --no-cache \
            --extra-index-url "${TORCH_INDEX_URL}/${TORCH_CUDA}" \
            --index-strategy unsafe-best-match -c /tmp/torch-constraints.txt \
            "torch==${TORCH_VERSION}+${TORCH_CUDA}" "torchvision==${TORCHVISION_VERSION}+${TORCH_CUDA}" && \
        rm /tmp/torch-constraints.txt; \
    fi

# SAC and FlashSAC for the locked rsl-rl-lib (sac_port/README.md).
RUN PATH=${VIRTUAL_ENV}/bin:${PATH} bash ${ISAACLAB_PATH}/sac_port/apply.sh

# Packages the base image leaves out:
#   - the `video` extra: `train.py` / `play.py --video` need MoviePy and its ffmpeg backend
#     (versions of uv.lock);
#   - tyro, imported by the SuperMimic runner (scripts/supermimic_official); not in uv.lock,
#     version as tested.
RUN uv pip install --python ${VIRTUAL_ENV}/bin/python --no-cache \
        "moviepy==1.0.3" "imageio-ffmpeg==0.6.0" "proglog==0.1.12" "tyro==1.0.6"

# HeteroPulse, the transport between the env server and the learner of remote_env/ (both run in this image).
# It is not on PyPI: the wheel is vendored in remote_env/wheels, with the commit it was built from noted there.
# numpy, its only dependency, is already in the venv.
RUN uv pip install --python ${VIRTUAL_ENV}/bin/python --no-cache --no-deps ${ISAACLAB_PATH}/remote_env/wheels/heteropulse-*.whl

# Fail the build if the variant does not carry the torch build it was asked for, the port did not
# apply, or video recording, the SuperMimic dependencies or the remote_env transport are unavailable.
RUN ${VIRTUAL_ENV}/bin/python -c "import torch, rsl_rl.runners as r, rsl_rl.algorithms as a, moviepy.editor, tyro, tensordict, mujoco, heteropulse; \
assert torch.__version__ == '${TORCH_VERSION}+${TORCH_CUDA}', torch.__version__; \
r.OffPolicyRunner, a.SAC, a.FlashSAC; print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'heteropulse', heteropulse.__version__)"

# The render entrypoint of docker/charts: it starts Isaac Sim as a WebRTC-streamed workstation in
# the foreground, and the chart names it in `args:` for mode=render. Baked into the image rather
# than mounted, so a deployment carries no copy of it. Training mode never runs it and uses
# `sleep infinity` instead; a 3.0 training run shows its view with `--viz viser`, which needs
# nothing from this file.
#
# Installed as root, before the USER switch below, because /usr/local/bin is not writable by the
# isaaclab user.
COPY docker/start-workstation.sh /usr/local/bin/start-workstation.sh
RUN chmod +x /usr/local/bin/start-workstation.sh

USER isaaclab
WORKDIR ${ISAACLAB_PATH}

# tini as PID 1, replacing the base image's `/isaac-sim/runheadless.sh` entrypoint: a deployment of
# this image runs training commands, not an Isaac Sim service, and a pod that inherited
# runheadless.sh had to override the entrypoint to stay up.
#
# Isaac Sim spawns child processes and re-parents them on exit; without an init
# that calls wait(), those pile up as zombies, and a bare process as PID 1 also ignores SIGTERM
# by default, so the container would only ever stop by the runtime's kill timeout.
#
# NOTE for Kubernetes: a pod-level `command:` REPLACES this ENTRYPOINT and drops tini with it.
# Put the process in `args:` instead and leave `command:` unset, so the container ends up
# running `tini -- <args>`.
ENTRYPOINT ["tini", "--"]
CMD ["/bin/bash"]
