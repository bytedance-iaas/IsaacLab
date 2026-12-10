# Vendored wheels

HeteroPulse is the transport between the env server and the learner of `remote_env/`. It is not published on PyPI, so
the wheel is kept here and installed by `docker/Dockerfile` and `docker/Dockerfile.v2` into the image's venv. A learner
outside the image (an Ascend NPU host, say) installs it the same way:

    pip install remote_env/wheels/heteropulse-0.2.0-py3-none-any.whl

| wheel | source | built with |
|---|---|---|
| `heteropulse-0.2.0-py3-none-any.whl` | [bytedance-iaas/HeteroPulse](https://github.com/bytedance-iaas/HeteroPulse) commit `e7342eb` (branch `feat/resident-sessions-token`) | `pip wheel --no-deps -w remote_env/wheels <checkout>` |

Its only dependency is numpy, which the image already carries; torch tensors are sent when torch is installed.
