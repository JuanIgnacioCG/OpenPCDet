"""
    Dataset from Pandaset (Hesai)
"""

import pickle
import os
try:
    import pandas as pd
    import pandaset as ps
except:
    pass 
import numpy as np
import re

from ..dataset import DatasetTemplate
from ...ops.roiaware_pool3d import roiaware_pool3d_utils
from pcdet.ops.iou3d_nms.iou3d_nms_utils import boxes_iou3d_gpu



import gzip
import torch


def pose_dict_to_numpy(pose):
    """
        Conert pandaset pose dict to a numpy vector in order to pass it through the network
    """
    pose_np = [pose["position"]["x"],
               pose["position"]["y"],
               pose["position"]["z"],
               pose["heading"]["w"],
               pose["heading"]["x"],
               pose["heading"]["y"],
               pose["heading"]["z"]]

    return pose_np


def pose_numpy_to_dict(pose):
    """
        Conert pandaset pose dict to a numpy vector in order to pass it through the network
    """
    pose_dict = {'position':
                    {'x': pose[0],
                     'y': pose[1],
                     'z': pose[2]},
                 'heading':
                    {'w': pose[3],
                     'x': pose[4],
                     'y': pose[5],
                     'z': pose[6]}}

    return pose_dict


class PandasetDataset(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None):
        """
        Args:
            root_path:
            dataset_cfg:
            class_names:
            training:
            logger:
        """
        super().__init__(
            dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=logger
        )
        if root_path is None:
            root_path = self.dataset_cfg.DATA_PATH
        self.dataset = ps.DataSet(os.path.join(root_path, 'dataset'))
        self.split = self.dataset_cfg.DATA_SPLIT[self.mode]
        self.pandaset_infos = []
        self.include_pandaset_infos(self.mode)


    def include_pandaset_infos(self, mode):
        if self.logger is not None:
            self.logger.info('Loading PandaSet dataset')
        pandaset_infos = []

        for info_path in self.dataset_cfg.INFO_PATH[mode]:
            info_path = os.path.join(self.root_path, info_path)
            if not os.path.exists(info_path):
                continue
            with open(info_path, 'rb') as f:
                infos = pickle.load(f)
                pandaset_infos.extend(infos)

        self.pandaset_infos.extend(pandaset_infos)

        if self.logger is not None:
            self.logger.info('Total samples for PandaSet dataset ({}): {}'.format(self.mode, len(pandaset_infos)))


    def set_split(self, split):
        self.sequences = self.dataset_cfg.SEQUENCES[split]
        self.split = split


    def __len__(self):
        return len(self.pandaset_infos)


    def __getitem__(self, index):
        """
        To support a custom dataset, implement this function to load the raw data (and labels), then transform them to
        the unified normative coordinate (x pointing forward, z pointing upwards) and call the function self.prepare_data() to process the data and send them
        to the model.

        Args:
            index:

        Returns:

        """
        info = self.pandaset_infos[index]
        seq_idx = info['sequence']

        pose = self._get_pose(info)
        points = self._get_lidar_points(info, pose)
        boxes, labels, zrot_world_to_ego = self._get_annotations(info, pose)
        pose_np = pose_dict_to_numpy(pose)

        input_dict = {'points': points,
                      'gt_boxes': boxes,
                      'gt_names': labels,
                      'sequence': int(seq_idx),
                      'frame_idx': info['frame_idx'],
                      'zrot_world_to_ego': zrot_world_to_ego,
                      'pose': pose_dict_to_numpy(pose)
                     }
        # seq_idx is converted to int because strings can't be passed to
        # the gpu in pytorch
        # zrot_world_to_ego is propagated in order to be able to transform the
        # predicted yaws back to world coordinates

        data_dict = self.prepare_data(data_dict=input_dict)

        return data_dict


    def _get_pose(self, info):
        seq_idx = info['sequence']
        # get pose for world to ego frame transformation
        if self.dataset[seq_idx].lidar.poses is None:
            self.dataset[seq_idx].lidar._load_poses()

        pose = self.dataset[seq_idx].lidar.poses[info['frame_idx']]

        return pose


    def _get_lidar_points(self, info, pose):
        """
        Get lidar in the unified normative coordinate system for a given frame
        The intensity is normalized to fit [0-1] range (pandaset intensity is in [0-255] range)
        """
        # get lidar points
        lidar_frame = pd.read_pickle(info['lidar_path'])
        # get points for the required lidar(s) only
        device = self.dataset_cfg.get('LIDAR_DEVICE', 0)
        if device != -1:
            lidar_frame = lidar_frame[lidar_frame.d == device]
        world_points = lidar_frame.to_numpy()
        # There seems to be issues with the automatic deletion of pandas datasets sometimes
        del lidar_frame

        points_loc = world_points[:, :3]
        points_int = world_points[:, 3]

        # nromalize intensity
        points_int = points_int / 255

        ego_points = ps.geometry.lidar_points_to_ego(points_loc, pose)
        # Pandaset ego coordinates are:
        # - x pointing to the right
        # - y pointing to the front
        # - z pointing up
        # Normative coordinates are:
        # - x pointing foreward
        # - y pointings to the left
        # - z pointing to the top
        # So a transformation is required to the match the normative coordinates
        ego_points = ego_points[:, [1, 0, 2]] # switch x and y
        ego_points[:, 1] = - ego_points[:, 1] # revert y axis

        return np.append(ego_points, np.expand_dims(points_int, axis=1), axis=1).astype(np.float32)


    def _get_annotations(self,info, pose):
        """
        Get box informations in the unified normative coordinate system for a given frame
        """

        # get boxes
        cuboids = pd.read_pickle(info["cuboids_path"])
        device = self.dataset_cfg.get('LIDAR_DEVICE', 0)
        if device != -1:
            # keep cuboids that are seen by a given device
            cuboids = cuboids[cuboids["cuboids.sensor_id"] != 1 - device]

        xs = cuboids['position.x'].to_numpy()
        ys = cuboids['position.y'].to_numpy()
        zs = cuboids['position.z'].to_numpy()
        dxs = cuboids['dimensions.x'].to_numpy()
        dys = cuboids['dimensions.y'].to_numpy()
        dzs = cuboids['dimensions.z'].to_numpy()
        yaws = cuboids['yaw'].to_numpy()
        labels = cuboids['label'].to_numpy()

        del cuboids  # There seem to be issues with the automatic deletion of pandas datasets sometimes

        labels = np.array([self.dataset_cfg.TRAINING_CATEGORIES.get(lab, lab)
                           for lab in labels] )

        # Compute the center points coordinates in ego coordinates
        centers = np.vstack([xs, ys, zs]).T
        ego_centers = ps.geometry.lidar_points_to_ego(centers, pose)

        # Compute the yaw in ego coordinates
        # The following implementation supposes that the pitch of the car is
        # negligible compared to its yaw, in order to be able to express the
        # bbox coordinates in the ego coordinate system with an {axis aligned
        # box + yaw} only representation
        yaxis_points_from_pose = ps.geometry.lidar_points_to_ego(np.array([[0, 0, 0], [0, 1., 0]]), pose)
        yaxis_from_pose = yaxis_points_from_pose[1, :] - yaxis_points_from_pose[0, :]

        if yaxis_from_pose[-1] >= 10**-1:
            if self.logger is not None:
                self.logger.warning("The car's pitch is supposed to be negligible " +
                                    "sin(pitch) is >= 10**-1 ({})".format(yaxis_from_pose[-1]))

        # rotation angle in rads of the y axis around thz z axis
        zrot_world_to_ego = np.arctan2(-yaxis_from_pose[0], yaxis_from_pose[1])
        ego_yaws = yaws + zrot_world_to_ego

        # Pandaset ego coordinates are:
        # - x pointing to the right
        # - y pointing to the front
        # - z pointing up
        # Normative coordinates are:
        # - x pointing foreward
        # - y pointings to the left
        # - z pointing to the top
        # So a transformation is required to the match the normative coordinates
        ego_xs = ego_centers[:, 1]
        ego_ys = -ego_centers[:, 0]
        ego_zs = ego_centers[:, 2]
        ego_dxs = dys
        ego_dys = dxs  # stays >= 0
        ego_dzs = dzs

        ego_boxes = np.vstack([ego_xs, ego_ys, ego_zs, ego_dxs, ego_dys, ego_dzs, ego_yaws]).T

        return ego_boxes.astype(np.float32), labels, zrot_world_to_ego


    @staticmethod
    def generate_prediction_dicts(batch_dict, pred_dicts, class_names, output_path=None):
        """
        To support a custom dataset, implement this function to receive the predicted results from the model, and then
        transform the unified normative coordinate to your required coordinate, and optionally save them to disk.

        Args:
            batch_dict: dict of original data from the dataloader
            pred_dicts: dict of predicted results from the model
                pred_boxes: (N, 7), Tensor
                pred_scores: (N), Tensor
                pred_labels: (N), Tensor
            class_names:
            output_path: if it is not None, save the results to this path
        Returns:

        """

        def generate_single_sample_dataframe(batch_index, box_dict, zrot_world_to_ego, pose):
            pred_boxes = box_dict["pred_boxes"].cpu().numpy()
            pred_scores = box_dict["pred_scores"].cpu().numpy()
            pred_labels = box_dict["pred_labels"].cpu().numpy()
            zrot = zrot_world_to_ego.cpu().numpy()
            pose_dict = pose_numpy_to_dict(pose.cpu().numpy())

            xs = pred_boxes[:, 0]
            ys = pred_boxes[:, 1]
            zs = pred_boxes[:, 2]
            dxs = pred_boxes[:, 3]
            dys = pred_boxes[:, 4]
            dzs = pred_boxes[:, 5]
            yaws = pred_boxes[:, 6]
            names = np.array(class_names)[pred_labels - 1]  # Predicted labels start on 1

            # convert from normative coordinates to pandaset ego coordinates
            ego_xs = - ys
            ego_ys = xs
            ego_zs = zs
            ego_dxs = dys
            ego_dys = dxs
            ego_dzs = dzs
            ego_yaws = yaws

            # convert from pandaset ego coordinates to world coordinates
            # for the moment, an simplified estimation of the ego yaw is computed in __getitem__
            # which sets ego_yaw = world_yaw + zrot_world_to_ego
            world_yaws = ego_yaws - zrot

            ego_centers = np.vstack([ego_xs, ego_ys, ego_zs]).T
            world_centers = ps.geometry.ego_to_lidar_points(ego_centers, pose_dict)
            world_xs = world_centers[:, 0]
            world_ys = world_centers[:, 1]
            world_zs = world_centers[:, 2]
            # dx, dy, dz remain unchanged as the bbox orientation is handled by
            # the yaw information

            data_dict = {'position.x': world_xs,
                         'position.y': world_ys,
                         'position.z': world_zs,
                         'dimensions.x': ego_dxs,
                         'dimensions.y': ego_dys,
                         'dimensions.z': ego_dzs,
                         'yaw': world_yaws % (2 * np.pi),
                         'label': names,
                         'score': pred_scores
            }

            return pd.DataFrame(data_dict)


        annos = []
        for index, box_dict in enumerate(pred_dicts):
            frame_idx = batch_dict['frame_idx'][index]
            seq_idx = batch_dict['sequence'][index]
            zrot = batch_dict['zrot_world_to_ego'][index]
            pose = batch_dict['pose'][index]

            single_pred_df = generate_single_sample_dataframe(index, box_dict, zrot, pose)


            single_pred_dict = {'preds' : single_pred_df,
                                # 'name 'ensures testing the number of detections in a compatible format as kitti
                                'name' : single_pred_df['label'].tolist(),
                                'frame_idx': frame_idx,
                                'sequence': str(seq_idx).zfill(3)}
            # seq_idx was converted to int in self.__getitem__` because strings
            # can't be passed to the gpu in pytorch.
            # To convert it back to a string, we assume that the sequence is
            # provided in pandaset format with 3 digits

            if output_path is not None:
                frame_id = str(int(frame_idx)).zfill(2)
                seq_id = str(int(seq_idx)).zfill(3)
                cur_det_file = os.path.join(output_path, seq_id, 'predictions',
                                            'cuboids', ("{}.pkl.gz".format(frame_id)))
                os.makedirs(os.path.dirname(cur_det_file), exist_ok=True)
                single_pred_df.to_pickle(cur_det_file)

            annos.append(single_pred_dict)

        return annos


    def get_infos(self):
        """
        Generate the dataset infos dict for each sample of the dataset.
        For each sample, this dict contains:
            - the sequence index
            - the frame index
            - the path to the lidar data
            - the path to the bounding box annotations
        """
        infos = []
        for seq in self.sequences:
            s = self.dataset[seq]
            s.load_lidar()
            print('Loading sequence %s' % seq)
            if len(s.lidar.data) > 100:
                raise ValueError("The implementation for this dataset assumes that each sequence is " +
                                 "no longer than 100 frames. The current sequence has {}".format(len(s.lidar.data)))
            info = [{'sequence': seq,
                     'frame_idx': ii,
                     'lidar_path': os.path.join(self.root_path, 'dataset', seq, 'lidar', ("{:02d}.pkl.gz".format(ii))),
                     'cuboids_path': os.path.join(self.root_path, 'dataset', seq,
                                                  'annotations', 'cuboids', ("{:02d}.pkl.gz".format(ii)))
                    } for ii in range(len(s.lidar.data))]
            infos.extend(info)
            del self.dataset._sequences[seq]

        return infos


    def create_groundtruth_database(self, info_path=None, used_classes=None, split='train'):
        database_save_path = os.path.join(self.root_path,
                'gt_database' if split == 'train' else 'gt_database_{}'.format(split))
        db_info_save_path = os.path.join(self.root_path,
                'pandaset_dbinfos_{}.pkl'.format(split))

        os.makedirs(database_save_path, exist_ok=True)
        all_db_infos = {}

        with open(info_path, 'rb') as f:
            infos = pickle.load(f)

        for k in range(len(infos)):
            print('gt_database sample: %d/%d' % (k + 1, len(infos)))
            info = infos[k]
            sample_idx = info['frame_idx']
            pose = self._get_pose(info)
            points = self._get_lidar_points(info, pose)
            gt_boxes, names, _ = self._get_annotations(info, pose)

            num_obj = gt_boxes.shape[0]

            point_indices = roiaware_pool3d_utils.points_in_boxes_cpu(
                torch.from_numpy(points[:, 0:3]), torch.from_numpy(gt_boxes)
            ).numpy()  # (nboxes, npoints)

            for i in range(num_obj):
                tmp_name = names[i].replace("/", "").replace(" ", "")
                filename = '%s_%s_%d.bin' % (sample_idx, tmp_name, i)
                filepath = os.path.join(database_save_path, filename)
                gt_points = points[point_indices[i] > 0]
                gt_points[:, :3] -= gt_boxes[i, :3]
                with open(filepath, 'wb') as f:
                    gt_points.tofile(f)

                if (used_classes is None) or names[i] in used_classes:
                    db_path = os.path.relpath(filepath, self.root_path)  # gt_database/xxxxx.bin
                    db_info = {'name': names[i], 'path': db_path, 'gt_idx': i,
                               'box3d_lidar': gt_boxes[i], 'num_points_in_gt': gt_points.shape[0],
                               'difficulty': -1}
                    if names[i] in all_db_infos:
                        all_db_infos[names[i]].append(db_info)
                    else:
                        all_db_infos[names[i]] = [db_info]
        for k, v in all_db_infos.items():
            print('Database %s: %d' % (k, len(v)))

        with open(db_info_save_path, 'wb') as f:
            pickle.dump(all_db_infos, f)


    def evaluation(self, det_annos, class_names, **kwargs):
        if kwargs.get('eval_range', False):
            gt_annos = []
            for dt in det_annos:
                seq = dt.get('sequence')
                frame = dt.get('frame_idx')
                info = self._find_info_by_seq_frame(seq, frame)
                if info is None:
                    raise ValueError(f"[ERROR] Could not find info for seq={seq}, frame={frame}")
                gt_annos.append(self._load_gt_anno_from_info(info))
            return self.eval_by_distance_range(gt_annos, det_annos, class_names)
        raise NotImplementedError("Standard evaluation not implemented")
    
    def _flatten_dt(self, dt):
        """
        Turn a detection dict with a 'preds' DataFrame into flat arrays.
        Returns dict with keys: name (np.array[str]), boxes_lidar (N,7), score (N,)
        """
        preds = dt.get('preds', None)
        if preds is None or len(preds) == 0:
            return {
                'name': np.array([], dtype='<U1'),
                'boxes_lidar': np.zeros((0, 7), dtype=np.float32),
                'score': np.zeros((0,), dtype=np.float32),
                'frame_idx': dt.get('frame_idx'),
                'sequence': dt.get('sequence'),
            }
        req = ['position.x','position.y','position.z',
            'dimensions.x','dimensions.y','dimensions.z','yaw',
            'label','score']
        miss = [c for c in req if c not in preds.columns]
        if miss:
            raise KeyError(f"[DT FLATTEN] Missing columns in preds DataFrame: {miss}")
        boxes = preds[['position.x','position.y','position.z',
                    'dimensions.x','dimensions.y','dimensions.z','yaw']].to_numpy(dtype=np.float32)
        return {
            'name': preds['label'].to_numpy(),
            'boxes_lidar': boxes,
            'score': preds['score'].to_numpy(dtype=np.float32),
            'frame_idx': dt.get('frame_idx'),
            'sequence': dt.get('sequence'),
        }
        
    def _find_info_by_seq_frame(self, seq, frame):
        self._ensure_info_index()
        seq, frame = self._normalize_seq_frame(seq, frame)
        return self._info_index.get((seq, frame), None)
    
    def _ensure_info_index(self):
        """
        Builds a quick lookup from (sequence, frame_idx) to info dict.
        Only done once.
        """
        if hasattr(self, '_info_index') and self._info_index:
            return  # Already built

        self._info_index = {}
        for info in self.pandaset_infos:
            seq, frame = self._seq_frame_from_info(info)
            self._info_index[(seq, frame)] = info
    
    def _seq_frame_from_info(self, info):
        # Prefer parsing from lidar_path: ".../dataset/057/lidar/00.pkl.gz"
        p = str(info.get('lidar_path', ''))
        m = re.search(r'/dataset/(\d{3})/lidar/(\d+)\.', p)
        if m:
            seq = int(m.group(1))
            frame = int(m.group(2))
            return seq, frame
        # Fallback to stored fields:
        seq = info.get('sequence')
        frm = info.get('frame_idx', -1)
        # normalize common variants
        seq = int(seq) if isinstance(seq, (str, np.integer)) else int(seq)
        frm = int(frm)
        return seq, frm

    def _normalize_seq_frame(self, seq, frame):
        def sanitize(val):
            if isinstance(val, torch.Tensor):
                return int(val.detach().cpu().item())
            if hasattr(val, 'item'):
                return int(val.item())
            if isinstance(val, str):
                # Handle string like "tensor(45., device='cuda:0')"
                m = re.match(r'tensor\(([\d.]+)', val)
                if m:
                    return int(float(m.group(1)))
                return int(val)  # fallback if it's just "45"
            return int(val)

        return sanitize(seq), sanitize(frame)
    
    def _load_gt_anno_from_info(self, info):
        with gzip.open(info['cuboids_path'], 'rb') as f:
            df = pickle.load(f)

        if not isinstance(df, pd.DataFrame):
            raise ValueError(f"Expected DataFrame for GT cuboids, got {type(df)}")

        boxes = df[[
            "position.x", "position.y", "position.z",
            "dimensions.x", "dimensions.y", "dimensions.z",
            "yaw"
        ]].to_numpy()

        annos = {
            'name': df['label'].to_numpy(),
            'boxes_lidar': boxes
        }
        return annos

    def _load_gt_for_dt(self, dt):
        frame_idx = dt.get('frame_idx')
        if frame_idx is None:
            print("[WARNING] Missing 'frame_idx' in detection annotation")
            return None

        info = self._info_by_frame_idx.get(frame_idx)
        if info is None:
            print(f"[WARNING] No GT info found for frame {frame_idx}")
            return None

        try:
            with gzip.open(info['cuboids_path'], 'rb') as f:
                df = pickle.load(f)
            if not isinstance(df, pd.DataFrame):
                raise ValueError("GT data is not a DataFrame")

            return {
                'name': df['label'].to_numpy(),
                'boxes_lidar': df[[
                    "position.x", "position.y", "position.z",
                    "dimensions.x", "dimensions.y", "dimensions.z", "yaw"
                ]].to_numpy()
            }

        except Exception as e:
            print(f"[ERROR] Failed to load GT for frame {frame_idx}: {e}")
            return None
        

    def add_kitti_fields_from_boxes(self, boxes_dict, key='boxes_lidar'):
        boxes = boxes_dict.get(key)
        if boxes is not None and len(boxes) > 0:
            boxes = np.asarray(boxes)
            boxes_dict['location'] = boxes[:, :3]
            boxes_dict['dimensions'] = boxes[:, 3:6]
            boxes_dict['rotation_y'] = boxes[:, 6]
        else:
            boxes_dict['location'] = np.zeros((0, 3))
            boxes_dict['dimensions'] = np.zeros((0, 3))
            boxes_dict['rotation_y'] = np.zeros((0,))   

    def eval_by_distance_range(self, gt_annos, det_annos, class_names):
        """
        11-point AP (VOC-2007 style) per distance bin using boxes_iou3d_gpu.
        Distance bins per paper: 0–50, 50–70, 70–100, 100–150, 150–200m.
        IoU thresholds: Car=0.7, Pedestrian=0.5, Bicycle=0.5.
        Returns (result_str, result_dict) like OpenPCDet expects.
        """
        # Bins & IoU per class (match your class names)
        distance_bins = [(0,50),(50,70),(70,100),(100,150),(150,200)]
        iou_thr_map = {'Car':0.7, 'Pedestrian':0.5, 'Bicycle':0.5}

        # Sanity
        if len(gt_annos) != len(det_annos):
            raise ValueError(f"[EVAL] gt_annos({len(gt_annos)}) != det_annos({len(det_annos)})")

        # Normalize class names to strings
        class_names = [str(c) for c in class_names]
        results = {cls:{} for cls in class_names}

        # Build per-frame GT cache once (already aligned by evaluation())
        # gt_cache[idx] = {'names': np.array(str), 'boxes': (G,7)}
        gt_cache = []
        for gt in gt_annos:
            gt_cache.append({
                'names': np.array(gt.get('name', [])),
                'boxes': np.asarray(gt.get('boxes_lidar', np.zeros((0,7), dtype=np.float32)), dtype=np.float32)
            })

        # Build per-frame DT flattened once
        dt_cache = []
        for dt in det_annos:
            dt_cache.append(self._flatten_dt(dt))

        def ap_11_from_matches(tp_flags, scores, n_gt):
            """
            tp_flags: list/np.array of 0/1 in detection-score descending order
            scores:   same length as tp_flags
            n_gt:     number of GTs in the bin (for this class)
            Returns AP_11, precision curve, recall curve.
            """
            tp_flags = np.asarray(tp_flags, dtype=np.int32)
            scores   = np.asarray(scores, dtype=np.float32)

            if n_gt == 0:
                return 0.0, np.array([]), np.array([])

            if scores.size == 0:
                return 0.0, np.array([]), np.array([])

            order = np.argsort(-scores)
            tp = tp_flags[order]
            fp = 1 - tp
            cum_tp = np.cumsum(tp)
            cum_fp = np.cumsum(fp)
            precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
            recall    = cum_tp / float(n_gt)

            # 11-point interpolated AP
            ap = 0.0
            for r in np.linspace(0,1,11):
                if np.any(recall >= r):
                    ap += np.max(precision[recall >= r])
            ap /= 11.0
            return float(ap), precision, recall

        # Main loop: per class, per distance bin
        for cls in class_names:
            iou_thr = iou_thr_map.get(cls, 0.5)

            for (dmin, dmax) in distance_bins:
                # Accumulators across all frames in this bin
                all_scores = []
                all_tpflags = []
                total_gt_bin = 0

                # Prepare per-frame GT matched flags later as needed (dict of arrays)
                # We keep them per-frame to prevent double matching.
                gt_matched_per_frame = {}

                # First pass: count GTs in this class & distance bin
                for fidx, gt in enumerate(gt_cache):
                    names = gt['names']
                    boxes = gt['boxes']
                    if boxes.size == 0:
                        continue
                    cls_mask = (names == cls)
                    boxes_c = boxes[cls_mask]
                    if boxes_c.size == 0:
                        continue
                    dist = np.linalg.norm(boxes_c[:, :3], axis=1)
                    rng_mask = (dist >= dmin) & (dist < dmax)
                    boxes_c = boxes_c[rng_mask]
                    total_gt_bin += int(boxes_c.shape[0])
                    if boxes_c.shape[0] > 0:
                        gt_matched_per_frame[fidx] = np.zeros(boxes_c.shape[0], dtype=bool)
                    else:
                        gt_matched_per_frame[fidx] = np.zeros((0,), dtype=bool)

                # Second pass: gather all detections in the bin, then greedy-match by score
                # To greedy match over *all* frames consistently, we first collect per-frame DT,
                # then do a global sort by score and match within each frame.
                det_list = []  # list of tuples (score, fidx, dt_box)
                for fidx, (gt, dt) in enumerate(zip(gt_cache, dt_cache)):
                    dt_names = dt['name']
                    dt_boxes = dt['boxes_lidar']
                    dt_scores = dt['score']

                    if dt_boxes.shape[0] != len(dt_names):
                        print(f"[DEBUG][EVAL] name/box mismatch at frame {fidx}: names={len(dt_names)}, boxes={dt_boxes.shape}")
                        # keep going; we'll index safely

                    # Filter DT by class
                    cls_mask = (dt_names == cls)
                    dt_boxes = dt_boxes[cls_mask]
                    dt_scores = dt_scores[cls_mask]

                    if dt_boxes.size == 0:
                        continue

                    # Distance filter
                    dist = np.linalg.norm(dt_boxes[:, :3], axis=1)
                    rng_mask = (dist >= dmin) & (dist < dmax)
                    dt_boxes = dt_boxes[rng_mask]
                    dt_scores = dt_scores[rng_mask]

                    for b, s in zip(dt_boxes, dt_scores):
                        det_list.append((float(s), fidx, b.astype(np.float32)))

                # Sort detections globally by descending score
                det_list.sort(key=lambda t: -t[0])

                # For each detection, compute IoU vs GTs in same frame & bin and assign TP/FP
                # We need the GT boxes for that frame filtered by class and distance bin again.
                per_frame_gt_boxes = {}

                def get_frame_gt_boxes(fidx):
                    if fidx in per_frame_gt_boxes:
                        return per_frame_gt_boxes[fidx]
                    # Build filtered GT boxes for this (frame, class, bin)
                    names = gt_cache[fidx]['names']
                    boxes = gt_cache[fidx]['boxes']
                    cls_mask = (names == cls)
                    boxes_c = boxes[cls_mask]
                    if boxes_c.size > 0:
                        dist = np.linalg.norm(boxes_c[:, :3], axis=1)
                        rng_mask = (dist >= dmin) & (dist < dmax)
                        boxes_c = boxes_c[rng_mask]
                    else:
                        boxes_c = np.zeros((0,7), dtype=np.float32)
                    per_frame_gt_boxes[fidx] = boxes_c.astype(np.float32)
                    return per_frame_gt_boxes[fidx]

                for score, fidx, dt_box in det_list:
                    gt_boxes_f = get_frame_gt_boxes(fidx)
                    matched_flags = gt_matched_per_frame.get(fidx, np.zeros((0,), dtype=bool))

                    if gt_boxes_f.shape[0] == 0:
                        # no GT in this frame & bin -> FP
                        all_scores.append(score)
                        all_tpflags.append(0)
                        continue

                    # Compute IoUs to all GTs in this frame & bin
                    dt_t = torch.from_numpy(dt_box.reshape(1,7)).float().cuda()
                    gt_t = torch.from_numpy(gt_boxes_f).float().cuda()
                    ious = boxes_iou3d_gpu(dt_t, gt_t).cpu().numpy().reshape(-1)

                    # find best gt
                    max_idx = int(ious.argmax()) if ious.size > 0 else -1
                    max_iou = float(ious[max_idx]) if ious.size > 0 else 0.0

                    if (max_iou >= iou_thr) and (not matched_flags[max_idx]):
                        all_scores.append(score)
                        all_tpflags.append(1)
                        matched_flags[max_idx] = True
                    else:
                        all_scores.append(score)
                        all_tpflags.append(0)
                    gt_matched_per_frame[fidx] = matched_flags  # write back

                # Compute 11-point AP for this class & bin
                ap11, prec, rec = ap_11_from_matches(all_tpflags, all_scores, total_gt_bin)
                results[cls][f"{dmin}-{dmax}m"] = {
                    'AP11': ap11,
                    'nGT': int(total_gt_bin),
                    'nDT': int(len(all_tpflags))
                }

        # Pretty print (matches your logger style) with aligned columns
        label_w = max(len(f"{a}-{b}m") for a, b in distance_bins)  # e.g., 9 for "150-200m"
        lines = ["\nEvaluation by Distance Range (11-point AP):"]
        for cls in class_names:
            lines.append(f"\n========== Class {cls} ==========")
            for (dmin, dmax) in distance_bins:
                key = f"{dmin}-{dmax}m"
                r = results[cls].get(key, {'AP11': 0.0, 'nGT': 0, 'nDT': 0})
                # Align label left, and pad GT/DT to width 4 for neat columns
                lines.append(f"{key:<{label_w}}  AP11={r['AP11']:.3f}  GT={r['nGT']:<4} DT={r['nDT']:<4}")
        result_str = "\n".join(lines)
        return result_str, results
    
    
    def _parse_eval_result(self, result_str, metrics=('3d',), use_R40=False):
        """
        Parse KITTI evaluation string and extract selected AP values.

        Args:
            result_str (str): Output string from get_official_eval_result().
            metrics (tuple): Metrics to extract. Options: '3d', 'bev', 'bbox'.
            use_R40 (bool): If True, extracts AP_R40 instead of standard AP.

        Returns:
            dict: {
                '<metric>': [(easy, moderate, hard), ...]  # one tuple per class/distance bin
            }
        """
        import re

        output = {}
        for metric in metrics:
            metric_key = f"{metric}_R40" if use_R40 else metric
            pattern = rf"^{metric_key}\s+AP:(\d\.\d+),\s+(\d\.\d+),\s+(\d\.\d+)"
            matches = re.findall(pattern, result_str, re.MULTILINE)

            if not matches:
                print(f"[WARNING] No matches found for metric: {metric_key}")
                output[metric_key] = []
            else:
                output[metric_key] = [
                    (float(easy), float(mod), float(hard)) for easy, mod, hard in matches
                ]

        return output


def create_pandaset_infos(dataset_cfg, class_names, data_path, save_path):
    """
    Create dataset_infos files in order not to have it in a preprocessed pickle
    file with the info for each sample
    See PandasetDataset.get_infos for further details.
    """
    dataset = PandasetDataset(dataset_cfg=dataset_cfg, class_names=class_names, root_path=data_path, training=False)
    for split in ["train", "val", "test"]:
        print("---------------- Start to generate {} data infos ---------------".format(split))
        dataset.set_split(split)
        infos = dataset.get_infos()
        file_path = os.path.join(save_path, 'pandaset_infos_{}.pkl'.format(split))
        with open(file_path, 'wb') as f:
            pickle.dump(infos, f)
        print("Pandaset info {} file is saved to {}".format(split, file_path))

    print('------------Start create groundtruth database for data augmentation-----------')
    dataset = PandasetDataset(dataset_cfg=dataset_cfg, class_names=class_names, root_path=data_path, training=False)
    dataset.set_split("train")
    dataset.create_groundtruth_database(
        os.path.join(save_path, 'pandaset_infos_train.pkl'),
        split="train"
    )
    print('---------------Data preparation Done---------------')


if __name__ == '__main__':
    import sys
    import yaml
    from pathlib import Path
    from easydict import EasyDict
    ####################################
    ## USE the script in tools intestead of this one ###
    ####################################

    # Hardcoded paths (adjust if needed)
    cfg_file = '/workspace/OpenPCDet/tools/cfgs/dataset_configs/pandaset_dataset.yaml'
    data_path = '/workspace/Datasets/pandaset'
    save_path = '/workspace/OpenPCDet/Datasets/pandasetInfos/'

    # Load config and run info generation
    with open(cfg_file, 'r') as f:
        dataset_cfg = EasyDict(yaml.sa/fe_load(f))

    create_pandaset_infos(
        dataset_cfg=dataset_cfg,
        class_names=['Car', 'Pedestrian', 'Cyclist'],  # consistent with your classes
        data_path=data_path,
        save_path=save_path
    )

    # if sys.argv.__len__() > 1 and sys.argv[1] == 'create_pandaset_infos':
    #     import yaml
    #     from pathlib import Path
    #     from easydict import EasyDict
    #     dataset_cfg = EasyDict(yaml.safe_load(open(sys.argv[2])))
    #     ROOT_DIR = (Path(__file__).resolve().parent / '../../../').resolve()
    #     create_pandaset_infos(
    #         dataset_cfg=dataset_cfg,
    #         class_names=['Car', 'Pedestrian', 'Cyclist'],
    #         data_path=ROOT_DIR / 'data' / 'pandaset',
    #         save_path=ROOT_DIR / 'data' / 'pandaset'
    #     )




