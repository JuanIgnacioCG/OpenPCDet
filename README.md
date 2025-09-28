<img src="docs/open_mmlab.png" align="right" width="30%">

<img src="docs/open_mmlab.png" align="right" width="30%">
OpenPCDet – PandaSet + API (Docker fork)

This repository is a fork of xfbs/docker-openpcdet
, which itself packages the original OpenPCDet
 with Docker.
Our fork adds PandaSet training & evaluation, a REST inference API, TensorBoard logging improvements, and several developer-quality-of-life updates.

If you’re looking for the original upstream docs, see 📝 Upstream README
.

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
# Build (adjust CUDA/PT versions in Dockerfile if needed)
docker build -t openpcdet-pandaset .

# Run with your dataset mounted (example paths)
docker run --gpus all --rm -it \
  -p 7007:7007 \                # tensorboard or your API port
  -v /data/PandaSet:/datasets/PandaSet \
  -v $PWD/output:/workspace/OpenPCDet/output \
  openpcdet-pandaset bash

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
# from repo root or tools/api/
uvicorn api.app:app --host 0.0.0.0 --port 7007


The server loads your chosen model at startup (see api/config.py for model/config/ckpt defaults).

Endpoints (minimal)

POST /v1/infer/upload?format=bin_floats – upload raw points (x,y,z,i …) as binary floats.

POST /v1/infer/pandaset – run on a PandaSet sample by {sequence, frame}.

GET /v1/healthz – liveness.

Example: upload & infer
curl -X POST "http://localhost:7007/v1/infer/upload?format=bin_floats&score_thresh=0.2" \
     --data-binary @frame_000123.bin


Notes

score_thresh is applied server-side by default (was previously in a wrapper). You can move it client-side if you prefer to keep the server unbiased.

Responses include per-class counts and scores to make client post-processing easy.

Parity tests (API vs test.py)

We include a tiny harness that runs the same frame through:

tools/test.py (baseline), and

the API,

then matches boxes at a strict IoU (default 0.99). On our reference case:

match_ratio = 1.00 @ IoU 0.99
baseline_n = 78; api_n = 78; matched = 78; missed = 0; extra = 0


Run:

tests/api.sh eval-parity-pandaset | jq


Use this to guard refactors and Docker updates.

Demo helpers

We ship a slightly extended demo that can:

load PandaSet frames using the dataset root,

keep additional columns (time/device) for debugging,

normalize intensity (optional).

Snippet:

pts = load_points_pandaset(
    sequence=args.pandaset_seq,
    frame=int(args.pandaset_frame),
    root=dataset_cfg.DATA_PATH,
    device=-2,                       # filter option; -2 = no filter
    cols=("x","y","z","i","t","d"),
    return_xyzi_only=False
).astype(np.float32, copy=False)

_normalize_intensity(pts, args.intensity_scale)

Recommended project layout (in this fork)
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

Version matrix

We pin a stable trio (examples):

CUDA: 12.x

PyTorch: 2.1.x

spconv: v2.1.21

Adjust the Dockerfile if your driver/toolchain differs.

Roadmap

 Optional Xtreme1 integration (push predictions via URLs/IDs).

 More dataset presets (nuScenes/Waymo dockerized runs).

 Multi-class, per-distance PR curves in TensorBoard.

 Exporters (KITTI-style, COCO-style) from API.

License

Code here follows the original OpenPCDet Apache-2.0 license.
Please also respect third-party dataset licenses (e.g., PandaSet, Waymo).

Acknowledgements

Original: OpenPCDet

Docker base: xfbs/docker-openpcdet

📎 Upstream README

We keep an updated copy of the upstream README and docs under:

docs/upstream/README.md

docs/upstream/* (changelogs, dataset guides, model zoo)

This fork’s README (the file you’re reading) focuses on what’s different so users can be productive immediately.

Citation

If you use OpenPCDet in research, please cite:

@misc{openpcdet2020,
  title = {OpenPCDet: An Open-source Toolbox for 3D Object Detection from Point Clouds},
  author = {OpenPCDet Development Team},
  howpublished = {\url{https://github.com/open-mmlab/OpenPCDet}},
  year = {2020}
}


We could not provide the above pretrained models due to [Waymo Dataset License Agreement](https://waymo.com/open/terms/), 
but you could easily achieve similar performance by training with the default configs.

### NuScenes 3D Object Detection Baselines
All models are trained with 8 GPUs and are available for download. For training BEVFusion, please refer to the [guideline](docs/guidelines_of_approaches/bevfusion.md).

|                                                                                                    |   mATE |  mASE  |  mAOE  | mAVE  | mAAE  |  mAP  |  NDS   |                                              download                                              | 
|----------------------------------------------------------------------------------------------------|-------:|:------:|:------:|:-----:|:-----:|:-----:|:------:|:--------------------------------------------------------------------------------------------------:|
| [PointPillar-MultiHead](tools/cfgs/nuscenes_models/cbgs_pp_multihead.yaml)                         | 33.87	 | 26.00  | 32.07	 | 28.74 | 20.15 | 44.63 | 58.23	 |  [model-23M](https://drive.google.com/file/d/1p-501mTWsq0G9RzroTWSXreIMyTUUpBM/view?usp=sharing)   | 
| [SECOND-MultiHead (CBGS)](tools/cfgs/nuscenes_models/cbgs_second_multihead.yaml)                   |  31.15 | 	25.51 | 	26.64 | 26.26 | 20.46 | 50.59 | 62.29  |  [model-35M](https://drive.google.com/file/d/1bNzcOnE3u9iooBFMk2xK7HqhdeQ_nwTq/view?usp=sharing)   |
| [CenterPoint-PointPillar](tools/cfgs/nuscenes_models/cbgs_dyn_pp_centerpoint.yaml)                 |  31.13 | 	26.04 | 	42.92 | 23.90 | 19.14 | 50.03 | 60.70  |  [model-23M](https://drive.google.com/file/d/1UvGm6mROMyJzeSRu7OD1leU_YWoAZG7v/view?usp=sharing)   |
| [CenterPoint (voxel_size=0.1)](tools/cfgs/nuscenes_models/cbgs_voxel01_res3d_centerpoint.yaml)     |  30.11 | 	25.55 | 	38.28 | 21.94 | 18.87 | 56.03 | 64.54  |  [model-34M](https://drive.google.com/file/d/1Cz-J1c3dw7JAWc25KRG1XQj8yCaOlexQ/view?usp=sharing)   |
| [CenterPoint (voxel_size=0.075)](tools/cfgs/nuscenes_models/cbgs_voxel0075_res3d_centerpoint.yaml) |  28.80 | 	25.43 | 	37.27 | 21.55 | 18.24 | 59.22 | 66.48  |  [model-34M](https://drive.google.com/file/d/1XOHAWm1MPkCKr1gqmc3TWi5AYZgPsgxU/view?usp=sharing)   |
| [VoxelNeXt (voxel_size=0.075)](tools/cfgs/nuscenes_models/cbgs_voxel0075_voxelnext.yaml)   |  30.11 | 	25.23 | 	40.57 | 21.69 | 18.56 | 60.53 | 66.65  | [model-31M](https://drive.google.com/file/d/1IV7e7G9X-61KXSjMGtQo579pzDNbhwvf/view?usp=share_link) |
| [TransFusion-L*](tools/cfgs/nuscenes_models/transfusion_lidar.yaml)   |  27.96 | 	25.37 | 	29.35 | 27.31 | 18.55 | 64.58 | 69.43  | [model-32M](https://drive.google.com/file/d/1cuZ2qdDnxSwTCsiXWwbqCGF-uoazTXbz/view?usp=share_link) |
| [BEVFusion](tools/cfgs/nuscenes_models/bevfusion.yaml)   |  28.03 | 	25.43 | 	30.19 | 26.76 | 18.48 | 67.75 | 70.98  | [model-157M](https://drive.google.com/file/d/1X50b-8immqlqD8VPAUkSKI0Ls-4k37g9/view?usp=share_link) |

*: Use the fade strategy, which disables data augmentations in the last several epochs during training.

### ONCE 3D Object Detection Baselines
All models are trained with 8 GPUs.

|                                                        | Vehicle | Pedestrian | Cyclist | mAP    |
| ------------------------------------------------------ | :-----: | :--------: | :-----: | :----: |
| [PointRCNN](tools/cfgs/once_models/pointrcnn.yaml)     | 52.09   | 4.28       | 29.84   | 28.74  |
| [PointPillar](tools/cfgs/once_models/pointpillar.yaml) | 68.57   | 17.63      | 46.81   | 44.34  |
| [SECOND](tools/cfgs/once_models/second.yaml)           | 71.19   | 26.44      | 58.04   | 51.89  |
| [PV-RCNN](tools/cfgs/once_models/pv_rcnn.yaml)         | 77.77   | 23.50      | 59.37   | 53.55  |
| [CenterPoint](tools/cfgs/once_models/centerpoint.yaml) | 78.02   | 49.74      | 67.22   | 64.99  |

### Argoverse2 3D Object Detection Baselines
All models are trained with 4 GPUs.

|                                                         | mAP  |                                              download                                              | 
|---------------------------------------------------------|:----:|:--------------------------------------------------------------------------------------------------:|
| [VoxelNeXt](tools/cfgs/argo2_models/cbgs_voxel01_voxelnext.yaml)        | 30.5 | [model-32M](https://drive.google.com/file/d/1YP2UOz-yO-cWfYQkIqILEu6bodvCBVrR/view?usp=share_link) |

### Other datasets
Welcome to support other datasets by submitting pull request. 

## Installation

Please refer to [INSTALL.md](docs/INSTALL.md) for the installation of `OpenPCDet`.


## Quick Demo
Please refer to [DEMO.md](docs/DEMO.md) for a quick demo to test with a pretrained model and 
visualize the predicted results on your custom data or the original KITTI data.

## Getting Started

Please refer to [GETTING_STARTED.md](docs/GETTING_STARTED.md) to learn more usage about this project.


## License

`OpenPCDet` is released under the [Apache 2.0 license](LICENSE).

## Acknowledgement
`OpenPCDet` is an open source project for LiDAR-based 3D scene perception that supports multiple
LiDAR-based perception models as shown above. Some parts of `PCDet` are learned from the official released codes of the above supported methods. 
We would like to thank for their proposed methods and the official implementation.   

We hope that this repo could serve as a strong and flexible codebase to benefit the research community by speeding up the process of reimplementing previous works and/or developing new methods.


## Citation 
If you find this project useful in your research, please consider cite:


```
@misc{openpcdet2020,
    title={OpenPCDet: An Open-source Toolbox for 3D Object Detection from Point Clouds},
    author={OpenPCDet Development Team},
    howpublished = {\url{https://github.com/open-mmlab/OpenPCDet}},
    year={2020}
}
```

## Contribution
Welcome to be a member of the OpenPCDet development team by contributing to this repo, and feel free to contact us for any potential contributions. 


