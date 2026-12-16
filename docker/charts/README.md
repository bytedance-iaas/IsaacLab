# isaaclab chart

Helm packaging of the Isaac Lab image, which serves two different jobs. One value picks which:

| `mode` | What it is | What it renders |
|---|---|---|
| `train` | Isaac Lab training. Nothing exposed — exec in and launch a run. | StatefulSet, headless Service, PVC |
| `render` | An Isaac Sim workstation streamed over WebRTC: build scenes, simulate, watch it render. | The above, plus a load balancer, RBAC and an init container |

A training run can show itself in a browser with **`--viz viser`** on the training command — see
[Watching a training run](#watching-a-training-run---viz-viser). It needs nothing from this chart:
the run is its own web server and you reach it with `kubectl port-forward`.

Both get a GPU, a persistent disk and a large `/dev/shm`. Training idles on `sleep infinity`;
rendering starts Isaac Sim itself, in the foreground, so its log is the container log.

The load balancer is Volcengine-specific. `mode=train` renders none of it, and installs on any
cluster once `persistence.storageClass` names a class that cluster has.

## Install

**Training**, on its own. Nothing else is needed, even to watch a run in a browser:

```bash
helm install isaaclab-train ./docker/charts -n isaaclab --create-namespace \
  --set image.tag=<tag> --set persistence.storageClass=<block-storage-class>
```

**Watching a training run** takes no extra values and no extra release — add `--viz viser` to the
training command inside the pod and forward port 8080. See
[Watching a training run](#watching-a-training-run---viz-viser).

**An Isaac Sim workstation**, streamed over WebRTC on a CLB of its own:

```bash
helm install isaaclab-render ./docker/charts -n isaaclab --create-namespace \
  --set image.tag=<tag> --set persistence.storageClass=<block-storage-class> \
  --set mode=render --set streaming.loadBalancer.addressType=PUBLIC
```

`image.tag` is required: the chart tracks no image version, so an empty tag fails at render time
rather than deploying something broken. `persistence.storageClass` defaults to `ebs-ssd`, a
Volcengine class name, so set it to a ReadWriteOnce class from your own cluster. A class that does
not exist there fails late: the claim never binds and the pod sits in Pending.

Train mode needs no further decision: nothing is published for it and there is no second release
to install beside it. Any Secret named in `envFromSecrets` (TOS credentials, say) must exist
*before* the install — this chart creates none — but none is required.

## Hardware

**The chart does not check this.** There is no hardware validation in the templates and no
`hardware:` values block — getting the node pool right is a deployment decision, and a list of
instance types maintained inside a chart goes stale without anyone noticing. What follows is the
requirement; put machines that meet it in the pool, and pin them with `nodeSelector`.

The two modes do **not** accept the same machines. Training needs compute. Rendering additionally
needs a GPU with a **display engine** and the **NVENC encoder** the WebRTC stream feeds off.

> ⚠️ On a GPU without them, **Isaac Sim starts, the log looks healthy, and the stream stays
> black.** There is no error to find — this is the single most expensive way to get the node wrong,
> which is why it is the first thing to check when a render release produces no picture.

| Mode | Needs | Verified |
|---|---|---|
| `render` | display engine + NVENC | `ecs.gna3c.7xlarge` (L20), end to end |
| `train` | compute only — any GPU node | — |

There used to be an exception here — v1's `train.py --stream` rendered a camera view and encoded
it, so a `mode=train` release whose runs used it needed render-capable hardware anyway. `--viz
viser` removes it: the browser draws the scene from geometry and poses, the container opens no
graphics device, and `train` means compute only without qualification.

Pin it either way:

```yaml
nodeSelector: { node.kubernetes.io/instance-type: ecs.gna3c.7xlarge }   # any node of this type
nodeSelector: { kubernetes.io/hostname: 192.168.3.32 }                  # this exact node
```

Prefer the instance type unless you specifically need one machine — a hostname pin survives
neither the node being replaced nor the cluster being rebuilt.

> ⚠️ Worth pinning once a PVC exists regardless: `ebs-*` volumes are **zonal**, so a pod
> rescheduled into another zone can never attach the disk it already has.

## Why rendering needs a public address

Worth understanding before touching the streaming values, because getting it wrong fails as a
black screen rather than an error.

Isaac Sim streams over WebRTC. Signalling (TCP 49100) only exchanges an SDP; the video travels over
**UDP**. The server has to advertise a **reachable** address inside that SDP as an ICE candidate,
and on its own it only knows the address its socket is bound to — a private pod IP. A client handed
such a candidate can never connect: signalling succeeds, the logs look fine, and ICE sits in
`checking` forever.

No proxy solves this:

- **An API gateway cannot.** Advertising an address is an application-level act, and a transparent
  proxy has no business rewriting the SDP body. (The thing that does that is a media gateway/SBC.)
  An HTTP gateway additionally cannot carry the UDP media at all.
- **STUN/TURN cannot**, because Isaac Sim exposes no settings for them.
- **NVIDIA does not avoid it either.** Their own Kubernetes streaming stack takes the same shape —
  a load balancer per stream, TCP signalling plus UDP media — and merely automates the address.

So the chart supplies the address: the load balancer has a stable VIP, an init container reads that
VIP from the Kubernetes API, and the entrypoint hands it to Isaac Sim. **Nobody has to know an IP
at deploy time**, and because the VIP belongs to the Service rather than the pod, it survives pod
replacement and upgrades.

Set `streaming.publicEndpoint` to skip the lookup — and the RBAC with it — when clients reach the
pod through something the cluster knows nothing about, such as a DNAT rule.

## Exposure and hardening

**Isaac Sim's WebRTC endpoint authenticates nobody.** There is no setting for it anywhere in the
livestream extension — the design assumes a trusted network. Anyone who can reach the signalling
port can drive that session: build scenes, run the simulation, watch it. There is no password step
to fail, so a leaked address is full access.

That makes network reachability the only access control there is, which is why
`streaming.loadBalancer.addressType` defaults to **`PRIVATE`**.

What each path exposes:

| Path | Exposed | Authenticated |
|---|---|---|
| `mode=train` | nothing | — |
| `mode=train` + `--viz viser` | still nothing: 8080 is open **inside the pod** and published by no Service | **no**, so keep it that way — `kubectl port-forward` is what gates it, and that is RBAC |
| `mode=render` | signalling 49100/TCP, media 47998/UDP | **no** |
| `mode=render` + `exposeNvcfPort` | the above, plus 8011/TCP | **no**, and far worse — see below |

### Port 8011 is off, and should stay off

`streaming.exposeNvcfPort` defaults to `false`. That port serves the `omni.services.livestream.nvcf`
extension's HTTP API: **15 unauthenticated endpoints**, confirmed by fetching `/openapi.json` from
the VIP with no credentials. Among them:

```
POST /convert/asset/process     import_path / output_path / archive_path
POST /convert/cad/process       import_path / output_path / config_path
POST /v1/streaming/endsession
GET  /metrics
```

`import_path` is documented as "Full path to source asset" and `output_path` is an arbitrary
output path. The container runs as **root**. None of the routes declare an auth dependency. So
publishing this port is not "someone can watch your scene" — it is arbitrary-path file access and
the ability to end sessions at will.

It is off because the streaming client does not appear to need it: Isaac Lab's own
`--livestream 1` sets only `port=49100` and never mentions 8011, which is the NVCF platform's
orchestration API rather than part of the client protocol. **That is inference, not proof.** If a
client stops connecting after upgrading, set `streaming.exposeNvcfPort=true` — and say so, because
it means the inference was wrong and this default needs revisiting.

### If you need PUBLIC

The chart cannot restrict access — a `LoadBalancer` Service has no allowlist to render. Do it at
the network layer, and do it *before* the address is handed out:

1. **Restrict by source address.** Put an ACL on the CLB, or a security group rule on its backends,
   allowing only the offices, VPN egress addresses or bastion hosts that should reach it. This is
   the only control that actually stands between the internet and the session.
2. **Publish the narrowest port set.** Leave `exposeNvcfPort=false`. Signalling and media are
   enough for a client to connect.
3. **Treat the address as a credential**, since in effect it is the only one. Do not put it in
   tickets, chat or dashboards that outlive the deployment.
4. **Take it down when it is not in use.** A workstation left running over a weekend is an
   unauthenticated session on the internet for two days. `helm uninstall`, or scale the
   StatefulSet to zero.

The safer shape, when it fits, is `PRIVATE` plus a bastion or VPN: the same access, but reaching
it requires an account somewhere that *does* authenticate.

> ⚠️ Anything deployed from the hand-written manifests this chart replaces was public. Installing
> the chart over it lands on `PRIVATE`, which re-provisions the CLB — **the address changes**. Set
> `streaming.loadBalancer.addressType=PUBLIC` explicitly to keep a public one, ideally along with
> the ACL that should have been there.

## Load balancer — two ways

### A. Provision a new CLB

```yaml
streaming:
  loadBalancer:
    create: true
    addressType: PUBLIC
```

Created with the release, address assigned in 10–30s, and the init container waits for it.

> ⚠️ **`helm uninstall` deletes it, and the address goes too.** A reinstall comes back on a
> different one. Once anybody has that address, switch to B.

### Bandwidth — the default cannot carry video

**The platform default is 1 Mbps.** A stream on that link connects, completes ICE, and then
delivers a slideshow or stalls outright — which reads as a broken stream rather than a capped
link, so it costs an afternoon to diagnose.

`streaming.loadBalancer.bandwidthMbps` defaults to **10**, a working floor for a single 1080p
session. Raise it for higher resolution, a higher frame rate, or concurrent viewers.

```yaml
streaming:
  loadBalancer:
    bandwidthMbps: 10
    eipBillingType: ""     # empty = platform default; by-bandwidth and by-traffic differ a lot in cost
```

**Confirmed working**: a release requesting 10 came out as 10 Mbps on the EIP in the console.

Only applies when the chart **creates** the CLB. Binding to an existing one inherits whatever
bandwidth that CLB already has.

### B. Bind to an existing CLB

```yaml
streaming:
  loadBalancer:
    create: false
    existingId: clb-13g25lmrk0um83n6nu4lgus8l
```

The release binds to that instance instead of creating one, so the address outlives the release.

> ⚠️ Binding to a CLB the **CCM itself created** leaves this Service at `<pending>` forever — the
> data path works, but the CCM will not adopt a load balancer it made, so it never reports the
> address and the render pod's init container would wait for one that is never coming. For the
> render stream, unlike the viewer, that is fatal: it needs the address to advertise in the SDP.
> **Use a console-created CLB here**, or let the release provision its own. See
> [How many CLBs](#how-many-clbs-a-deployment-needs).

> ⚠️ Do not point two releases at one CLB **on the same ports** — the second one's listeners
> collide with the first. Sharing is only safe when the port sets are distinct, and that collision
> is also invisible from Kubernetes.

## Watching a training run (`--viz viser`)

Add `--viz viser` to the training command inside the pod:

```bash
kubectl exec -it <release>-0 -n <namespace> -- bash
python scripts/reinforcement_learning/train.py --rl_library rsl_rl \
  --task Isaac-Velocity-Flat-G1 --num_envs 64 --viz viser
```

The run prints a banner and serves a page on **port 8080** inside the pod:

```
╭─────── viser (listening *:8080) ───────╮
│       ╷                                │
│   URL │ http://localhost:8080          │
│       ╵                                │
```

Nothing publishes that port. Forward it:

```bash
kubectl port-forward pod/<release>-0 8080:8080 -n <namespace>
```

and open `http://localhost:8080`. The printed URL says `localhost` because that is viser's
`display_address` default; it is cosmetic, and correct through the forward. The server itself binds
`0.0.0.0`, so the forward reaches it without any further setting.

The page shows the scene plus Isaac Lab's own panel — pause rendering, pause simulation, reset
episode, live plots, visualization markers.

### The browser draws the scene, which is why this chart has nothing to configure

v1 rendered frames in the container, **encoded them to video**, and pushed the stream to a LiveKit
server for a separate viewer page to play. `--viz viser` sends **robot geometry once and a pose per
frame**, and the browser renders it with WebGL.

Everything the old path needed follows from that one difference, and everything it needed is gone:

| | v1 (`--stream`) | 3.0 (`--viz viser`) |
|---|---|---|
| In the container | render + NVENC encode | serialize poses |
| Off the pod | WebRTC publish to LiveKit | the pod's own HTTP/WebSocket server |
| Extra infrastructure | a LiveKit release + its CLB, and the `isaaclab-viewer` image + its CLB | none |
| Chart values | `stream.url`, `stream.existingSecret`, `stream.room`, all of `viewer.*` | none |
| Credentials | LiveKit API key/secret, plus the page's Basic auth | none |
| Node | render-capable GPU | any GPU node |
| Reached by | a public address | `kubectl port-forward` |

The direction reversed, too. A v1 training pod **connected out** and accepted nothing, which is why
one LiveKit entry point could serve a hundred runs. A 3.0 run **listens**, so each run has its own
port and there is no shared relay — but the port needs no address of its own, because
`port-forward` is already a path into the pod.

### It has no authentication, and this chart will not publish it

viser has no credential of any kind. Anyone who reaches 8080 can watch the run **and use the
panel** — pausing simulation on somebody's training is not a read-only act.

So the chart deliberately offers no Service and no load balancer for it. `kubectl port-forward` is
not a workaround here, it is the access control: forwarding a port into a namespace is already
governed by the cluster's RBAC, so whoever can do it is already trusted with the pod. Putting 8080
on a CLB would hand out that control surface to the network instead, and no chart setting could
take it back afterwards.

If a page has to be reachable without `kubectl`, put an authenticating proxy in front of it and
keep 8080 off the load balancer.

### A connected browser halves throughput

Measured on one H20, `Isaac-Velocity-Flat-G1`, 256 environments, seed 42:

| | Iteration time |
|---|---|
| no visualizer | 0.45 s |
| `--viz viser`, nobody connected | 0.50 s |
| `--viz viser`, browser connected and rendering | 0.92 s |

Starting the viewer costs about 11%; a connected browser costs **roughly half the throughput**,
because every frame is serialized and pushed. Look, then close the tab. Do not leave a page open on
a long run, and do not size a training release's throughput with one open.

### One port per pod

Two runs started by hand in the same pod cannot both have 8080. The port is a field on the
visualizer config (`ViserVisualizerCfg.port`, default 8080) rather than a CLI flag, so a second
concurrent run in one pod means overriding that config — or, more simply, a second release.

LiveKit rooms used to make this free; nothing replaces that, and for one run per pod nothing has to.

## How many CLBs a deployment needs

**One, and only for `mode=render`.** A train release needs none: nothing is published for it, and
the browser view is reached by `port-forward`.

This used to be three — the render stream, LiveKit, and the viewer page — with the viewer binding
to LiveKit's instance to bring it down to two. Removing the LiveKit path removes both of those,
and with them the awkward part: a Service bound to a CLB the CCM itself created never gets
adopted, so it sat at `EXTERNAL-IP <pending>` forever while working fine. Nothing in this chart
binds an existing CLB by default any more.

`streaming.loadBalancer.create: false` with `existingId` is still there for the render stream, to
keep an address somebody has bookmarked or to share one instance across releases. The same caveat
applies if that instance came from the CCM rather than from the console or API.

> ⚠️ Two render releases both defaulting to 49100/47998 collide on a shared CLB — on the load
> balancer, not in Kubernetes, so nothing warns you. Ports are chosen per release
> (`streaming.signallingPort`, `streaming.mediaPort`).

> ⚠️ **Size a shared CLB's bandwidth for the sum.** One instance carrying signalling and every
> subscriber's media caps all of them at once, and a capped link reads as a broken stream rather
> than a capped link. 10 Mbps is a floor for a **single** 1080p session. Set it where the CLB is
> made: a release binding to an existing instance sends no bandwidth annotation.

## Finding these values in your cluster

Everything the chart asks for that is specific to your environment, and where it comes from. Run
these in the namespace you are installing into.

> ⚠️ These commands are written out but were **not executed against a live cluster** while this
> was written. Check the output looks like the example before pasting it into a values file.

### Storage — `persistence.storageClass`

```bash
kubectl get storageclass
```

Pick one that supports `ReadWriteOnce` block storage; on Volcengine that is an `ebs-*` class, and
the default `ebs-ssd` is the general-purpose one. What the chart will not accept is an empty value:
to Kubernetes an empty `storageClassName` means "disable dynamic provisioning", so the claim would
silently never bind, and the templates fail instead.

> ⚠️ `ebs-*` volumes are **zonal**. A pod rescheduled into another zone can never attach the disk
> it already has, which is a reason to pin `nodeSelector` once a PVC exists.

### Nodes and GPUs — `nodeSelector`, `resources`

Which nodes exist, and what type they are:

```bash
kubectl get nodes -L node.kubernetes.io/instance-type
```

How much is actually **free** on one — this is the number that matters, not the node's capacity:

```bash
kubectl describe node <node-name>
```

Read the `Allocatable` block for the ceiling and `Allocated resources` for what is already
claimed. Set `resources.requests` from the difference, and keep `limits.memory` **under**
`Allocatable` — a limit above it lets one pod drive the whole node into memory pressure instead of
being OOM-killed alone.

Pin a node either way:

```yaml
nodeSelector: { node.kubernetes.io/instance-type: <type> }   # any node of this type
nodeSelector: { kubernetes.io/hostname: <node-name> }        # this exact node
```

> ⚠️ `nvidia.com/gpu` requests and limits must be **equal**; it is non-compressible and the API
> server rejects the pod otherwise.

### The subnet for a new CLB — `streaming.loadBalancer.subnetId`

Render mode only, and only when provisioning. It must be in **this cluster's** VPC — a subnet from
elsewhere is the usual reason a CLB never gets an address and the init container waits it out.

The easiest source is a Service that already has a working CLB, since its annotation is known-good
for this cluster:

```bash
kubectl get svc -A -o yaml | grep -B2 'volcengine-loadbalancer-subnet-id'
```

Otherwise take it from the VPC console, matching the cluster's VPC.

### An existing CLB for the render stream — `streaming.loadBalancer.existingId`

The CCM writes the CLB's id onto the Service as a label. Read it from the stream Service of a
release that provisioned one, **before uninstalling that release** — the id goes with it:

```bash
kubectl get svc <release>-stream -n <namespace> --show-labels
```

### Checking the Secrets exist before installing

This chart requires no Secret of its own. Anything listed in `envFromSecrets` is mounted
`optional: true`, so a missing one does not hold the pod — the variables are simply absent, and
whatever needed them fails later inside the run. Check them before installing if a run depends on
them:

```bash
kubectl get secret <name> -n <namespace>
```

To see which **keys** a Secret holds, without printing the values:

```bash
kubectl describe secret <name> -n <namespace>
```

A Secret that exists with the wrong key name is the failure worth ruling out: the variable is
missing exactly as if the Secret were.

## Defaults worth knowing

| Value | Default | Notes |
|---|---|---|
| `mode` | `train` | `render` adds the load balancer, RBAC and the init container |
| `image.repository` | `ai-containers-cn-beijing.cr.volces.com/physicalai/isaaclab` | The registry this chart is published alongside; `image.tag` has no default and is required |
| `persistence.storageClass` | `ebs-ssd` | Volcengine class name; any class must support ReadWriteOnce |
| `persistence.size` | `500Gi` | Block storage, mounted at `persistence.mountPath` |
| `persistence.mountPath` | `/data` | Never `/workspace/isaaclab` — a volume there hides the install |
| `persistence.fsGroup` | `1000` | The image's own uid/gid; without it `/data` is read-only to the pod |
| `dshmSize` | `16Gi` | `/dev/shm`; the 64Mi container default causes "Bus error" |
| `resources` | 8C/64Gi → 32C/256Gi, 1 GPU | One GPU suits a render workstation and a training smoke run |
| `nodeSelector` | `{}` | No node pin; the GPU request is what schedules the pod |
| `streaming.loadBalancer.addressType` | `PRIVATE` | Render mode has no authentication of its own |
| `streaming.exposeNvcfPort` | `false` | Port 8011 serves 15 unauthenticated endpoints |

`dshmSize` is memory-backed and counts against `resources.limits.memory`, so keep it well under
that. The two modes need different hardware, which the chart does not check — see
[Hardware](#hardware).

- **Ports map 1:1** (`port == targetPort`). Isaac Sim writes the port numbers into the SDP next to
  the public address, so a rewritten port makes the advertised endpoint wrong. This is also why
  `publicEndpointPort` never has to be set.
- **The UDP media port is pinned** (`fixedHostPort`) so the CLB exposes one port instead of the
  whole 47998–48020 range Isaac Sim would otherwise pick from at session setup.
- **`externalTrafficPolicy` stays `Cluster`.** Measured on Volcengine CLB: a single five-tuple
  lands consistently on one backend node, so the source address ICE sees does not move mid-session.
  The cost is SNAT — Isaac Sim sees a node's internal IP, not the real client. `Local` removes the
  SNAT and a hop but changes how health checks pick backends; the default is what has been proven.
- **The PVC is reused, not replaced.** The claim is a `volumeClaimTemplate` named
  `data-<release>-0`, bound if it already exists, so a reinstall keeps its contents and
  `helm uninstall` deliberately leaves the disk behind.
- **`args`, never `command`.** The image entrypoint is `tini`; a pod-level `command:` would replace
  it and leave nothing reaping what Isaac Sim re-parents.

## Things that will bite you

**Mounting the volume over the Isaac Lab install.** `/workspace/isaaclab` holds Isaac Lab *and* the
`_isaac_sim` symlink to the Isaac Sim runtime, in the image. A volume mounted there hides both and
nothing starts. The chart rejects this outright — keep `persistence.mountPath` on a path the image
does not populate, e.g. `/data`.

**Expecting the UDP port to be listening.** Isaac Sim binds the media port lazily, at session setup
— it is absent from `/proc/net/udp` until a client actually connects. That is not a fault. To check
it once connected (the image has no `netstat`, `ss` or `lsof`):

```bash
kubectl exec <release>-0 -- sh -c 'grep -i ":BB7E " /proc/net/udp'   # BB7E = 47998
```

**A black screen with healthy logs.** Two usual causes, in order: the advertised address does not
actually reach the pod (`kubectl exec <release>-0 -- cat /shared/public_ip`), or the browser —
Chrome and Safari have a known issue with Isaac Sim in a container, so try the native streaming
client or Firefox before suspecting the network.

**The init container waiting forever.** If its log says it cannot read the Service, that is RBAC.
Otherwise the CLB never got an address — `kubectl describe svc <release>-stream`, and a
`subnetId` outside this cluster's VPC is the usual cause.

**Renaming a release.** The PVC name derives from it, so a rename strands the old disk and starts
on an empty one.

**`nvidia.com/gpu` requests and limits must be equal.** It is non-compressible; the API server
rejects the pod otherwise.

