<img src="docs/open_mmlab.png" align="right" width="30%">

OpenPCDet – PandaSet + API (Docker fork)

This repository is a fork of xfbs/docker-openpcdet, which itself packages the original OpenPCDet with Docker. This fork adds PandaSet training & evaluation, a REST inference API, TensorBoard logging improvements, and several developer-quality-of-life updates.

If you’re looking for the original upstream docs, see 📝 Upstream README.

What’s in this fork?

✅ PandaSet: training and evaluation ready out-of-the-box (tools/cfgs/pandaset_models).

✅ Evaluation by distance bins (Car / Pedestrian / Cyclist) following PandaSet’s Table-V style.

✅ REST Inference API (FastAPI) with parity tests vs tools/test.py.

✅ TensorBoard logging paths & how-to (single-GPU friendly).

✅ Repro parity tests (frame-level IoU matching; we hit 1.00 match ratio @ IoU 0.99 on our test case).

✅ Cleaner Docker flow (CUDA/PT/SpConv versions pinned; run/train/log without host-side headaches).

🧪 Work-in-progress: optional integration with Xtreme1 (serve predictions to external tools).

Quickstart
1) Build & run (Docker)

```bash
# Build (adjust CUDA/PT versions in Dockerfile if needed)
docker build -t openpcdet-pandaset .

# Run with your dataset mounted (example paths)
docker run --gpus all --rm -it \
  -p 7007:7007 \                # tensorboard or your API port
  -v /data/PandaSet:/datasets/PandaSet \
  -v $PWD/output:/workspace/OpenPCDet/output \
  openpcdet-pandaset bash
```

2) Prepare PandaSet (once)

Follow PandaSet preparation from the upstream docs (we keep format compatibility). Ensure your config points to the mounted path:

# tools/cfgs/dataset_configs/pandaset_dataset.yaml
DATA_PATH: /datasets/PandaSet

3) Train (example: PointPillars)
cd /workspace/OpenPCDet
python tools/train.py \
  --cfg_file tools/cfgs/pandaset_models/pointpillar.yaml \
  --extra_tag pointpillars_0.1vox_tst3 \
  --batch_size 4

4) TensorBoard
# inside the container
tensorboard \
  --logdir output/cfgs/pandaset_models/pointpillar/pointpillars_0.1vox_tst3/tensorboard \
  --port 7007 --bind_all


Open: http://localhost:7007

If you see “No dashboards are active”, double-check the --logdir matches your output/.../tensorboard folder for the run you trained.

Evaluation (PandaSet + distance bins)

We extend the PandaSet evaluation to report 3D AP by distance ranges for Car, Pedestrian, and Cyclist.
Implementation hooks live around:

tools/cfgs/pandaset_models/* (configs)

pcdet/datasets/pandaset/* (loader)

pcdet/utils/eval_utils/* (metrics; distance bin logic)

tools/eval_utils/eval.py (entry points)

Run eval using the exact config & checkpoint from training:

python tools/test.py \
  --cfg_file tools/cfgs/pandaset_models/pointpillar.yaml \
  --ckpt output/cfgs/pandaset_models/pointpillar/pointpillars_0.1vox_tst3/ckpt/checkpoint_epoch_80.pth \
  --eval_all

REST Inference API

We provide a lightweight FastAPI server to run single-frame LiDAR inference and return detections in JSON.

Start the server
<img src="docs/open_mmlab.png" align="right" width="30%">

# OpenPCDet – PandaSet + API (Docker fork)

This repository is a fork of `xfbs/docker-openpcdet`, which packages the original OpenPCDet with Docker. This fork adds PandaSet training & evaluation, a REST inference API, TensorBoard logging improvements, and several developer quality-of-life updates.

If you’re looking for the original upstream docs, see the Upstream README in `docs/upstream/README.md`.

## What’s in this fork?

- ✅ PandaSet: training and evaluation ready out-of-the-box (`tools/cfgs/pandaset_models`).
- ✅ Evaluation by distance bins (Car / Pedestrian / Cyclist) following PandaSet’s Table-V style.
- ✅ REST Inference API (FastAPI) with parity tests vs `tools/test.py`.
- ✅ TensorBoard logging paths & how-to (single-GPU friendly).
- ✅ Repro parity tests (frame-level IoU matching; we hit 1.00 match ratio @ IoU 0.99 on our test case).
- ✅ Cleaner Docker flow (CUDA/PyTorch/spconv versions pinned; run/train/log without host-side headaches).
- 🧪 Work-in-progress: optional integration with Xtreme1 (serve predictions to external tools).

## Quickstart

1) Build & run (Docker)

```bash
# Build (adjust CUDA/PT versions in Dockerfile if needed)
docker build -t openpcdet-pandaset .

# Run with your dataset mounted (example paths)
docker run --gpus all --rm -it \
  -p 7007:7007 \                # tensorboard or your API port
  -v /data/PandaSet:/datasets/PandaSet \
  -v $PWD/output:/workspace/OpenPCDet/output \
  openpcdet-pandaset bash
```

2) Prepare PandaSet (once)

Follow PandaSet preparation from the upstream docs (we keep format compatibility). Ensure your config points to the mounted path:

```yaml
# tools/cfgs/dataset_configs/pandaset_dataset.yaml
DATA_PATH: /datasets/PandaSet
```

3) Train (example: PointPillars)

```bash
cd /workspace/OpenPCDet
python tools/train.py \
  --cfg_file tools/cfgs/pandaset_models/pointpillar.yaml \
  --extra_tag pointpillars_0.1vox_tst3 \
  --batch_size 4
```

4) TensorBoard

```bash
# inside the container
tensorboard \
  --logdir output/cfgs/pandaset_models/pointpillar/pointpillars_0.1vox_tst3/tensorboard \
  --port 7007 --bind_all
```

Open: http://localhost:7007

If you see “No dashboards are active”, double-check the `--logdir` matches your `output/.../tensorboard` folder for the run you trained.

## Evaluation (PandaSet + distance bins)

We extend the PandaSet evaluation to report 3D AP by distance ranges for Car, Pedestrian, and Cyclist. Implementation hooks live around:

- `tools/cfgs/pandaset_models/*` (configs)
- `pcdet/datasets/pandaset/*` (loader)
- `pcdet/utils/eval_utils/*` (metrics; distance bin logic)
- `tools/eval_utils/eval.py` (entry points)

Run eval using the exact config & checkpoint from training:

```bash
python tools/test.py \
  --cfg_file tools/cfgs/pandaset_models/pointpillar.yaml \
  --ckpt output/cfgs/pandaset_models/pointpillar/pointpillars_0.1vox_tst3/ckpt/checkpoint_epoch_80.pth \
  --eval_all
```

## REST Inference API

We provide a lightweight FastAPI server to run single-frame LiDAR inference and return detections in JSON.

Start the server:

```bash
# from repo root or tools/api/
uvicorn api.app:app --host 0.0.0.0 --port 7007
```

The server loads your chosen model at startup (see `api/config.py` for model/config/ckpt defaults).

### Endpoints (minimal)

- `POST /v1/infer/upload?format=bin_floats` – upload raw points (x,y,z,i …) as binary floats.
- `POST /v1/infer/pandaset` – run on a PandaSet sample by {sequence, frame}.
- `GET /v1/healthz` – liveness.

Example: upload & infer

```bash
curl -X POST "http://localhost:7007/v1/infer/upload?format=bin_floats&score_thresh=0.2" \
     --data-binary @frame_000123.bin
```

## Notes

`score_thresh` is applied server-side by default (was previously in a wrapper). You can move it client-side if you prefer to keep the server unbiased.

Responses include per-class counts and scores to make client post-processing easy.

## Parity tests (API vs test.py)

We include a tiny harness that runs the same frame through:

- `tools/test.py` (baseline)
- the API

then matches boxes at a strict IoU (default 0.99). On our reference case:

```
match_ratio = 1.00 @ IoU 0.99
baseline_n = 78; api_n = 78; matched = 78; missed = 0; extra = 0
```

Run:

```bash
tests/api.sh eval-parity-pandaset | jq
```

Use this to guard refactors and Docker updates.

## Demo helpers

We ship a slightly extended demo that can:

- load PandaSet frames using the dataset root
- keep additional columns (time/device) for debugging
- normalize intensity (optional)

Snippet:

```python
pts = load_points_pandaset(
    sequence=args.pandaset_seq,
    frame=int(args.pandaset_frame),
    root=dataset_cfg.DATA_PATH,
    device=-2,                       # filter option; -2 = no filter
    cols=("x","y","z","i","t","d"),
    return_xyzi_only=False
).astype(np.float32, copy=False)

_normalize_intensity(pts, args.intensity_scale)
```

## Recommended project layout (in this fork)
```
OpenPCDet/
├─ tools/
│  ├─ cfgs/pandaset_models/...
│  ├─ train.py / test.py
│  └─ eval_utils/...
├─ pcdet/
│  ├─ datasets/pandaset/...
│  ├─ models/...
│  └─ utils/eval_utils/...
├─ api/                 # FastAPI app (this fork)
│  ├─ app.py
│  ├─ config.py
│  └─ ...
└─ tests/
   ├─ api.sh
   └─ data/index.json   # helper mapping for quick PandaSet access
```

## Version matrix

We pin a stable trio (examples):

- CUDA: 12.x
- PyTorch: 2.1.x
- spconv: v2.1.21

Adjust the Dockerfile if your driver/toolchain differs.

## Roadmap

- Optional Xtreme1 integration (push predictions via URLs/IDs).
- More dataset presets (nuScenes/Waymo dockerized runs).
- Multi-class, per-distance PR curves in TensorBoard.
- Exporters (KITTI-style, COCO-style) from API.

## License

Code here follows the original OpenPCDet Apache-2.0 license. Please also respect third-party dataset licenses (e.g., PandaSet, Waymo).

## Acknowledgements

- Original: OpenPCDet
- Docker base: xfbs/docker-openpcdet

We keep an updated copy of the upstream README and docs under:

- `docs/upstream/README.md`
- `docs/upstream/*` (changelogs, dataset guides, model zoo)

This fork’s README (the file you’re reading) focuses on what’s different so users can be productive immediately.

## Citation

If you use OpenPCDet in research, please cite:

```bib
@misc{openpcdet2020,
  title = {OpenPCDet: An Open-source Toolbox for 3D Object Detection from Point Clouds},
  author = {OpenPCDet Development Team},
  howpublished = {\url{https://github.com/open-mmlab/OpenPCDet}},
  year = {2020}
}
```


