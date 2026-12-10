# Vendored wheels

HeteroPulse is the transport between the env server and the learner of `remote_env/`. It is not published on PyPI, and
the build network cannot clone from GitHub, so the wheel of a tagged release travels with this repository instead of
being installed from its tag. `docker/Dockerfile` and `docker/Dockerfile.v2` install it into the image's venv. A learner
outside the image (an Ascend NPU host, say) installs it the same way:

    pip install remote_env/wheels/heteropulse-0.2.0-py3-none-any.whl

| wheel | source | built with |
|---|---|---|
| `heteropulse-0.2.0-py3-none-any.whl` | [bytedance-iaas/HeteroPulse](https://github.com/bytedance-iaas/HeteroPulse) tag [`v0.2.0`](https://github.com/bytedance-iaas/HeteroPulse/tree/v0.2.0) | `git -C <checkout> checkout v0.2.0 && pip wheel --no-deps -w remote_env/wheels <checkout>` |

Its only dependency is numpy, which the image already carries; torch tensors are sent when torch is installed.

To move to a later HeteroPulse, check out its tag, rebuild the wheel the same way, delete the old one and update the
table above. The two Dockerfiles and `QUICKSTART.md` install `heteropulse-*.whl` by glob, so they need no change.
