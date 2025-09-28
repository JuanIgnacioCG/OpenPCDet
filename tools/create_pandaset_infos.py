import yaml
from pathlib import Path
from easydict import EasyDict
from pcdet.datasets.pandaset.pandaset_dataset import create_pandaset_infos

if __name__ == '__main__':
    cfg_file = '/workspace/OpenPCDet/tools/cfgs/dataset_configs/pandaset_dataset.yaml'
    data_path = '/workspace/Datasets/pandaset'
    save_path = '/workspace/Datasets/pandaset/infos/'

    with open(cfg_file, 'r') as f:
        dataset_cfg = EasyDict(yaml.safe_load(f))

    create_pandaset_infos(
        dataset_cfg=dataset_cfg,
        class_names=['Car', 'Pedestrian', 'Cyclist'],
        data_path=data_path,
        save_path=save_path
    )
    print('Pandaset infos created successfully!')