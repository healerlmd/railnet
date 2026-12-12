import copy
import pickle
import os
import numpy as np
from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils
from pcdet.utils import box_utils, common_utils
from pcdet.datasets.dataset import DatasetTemplate
from PIL import Image
from pyquaternion import Quaternion
from collections import defaultdict
import torch
import json
"""
# CustomDataset_Mutimodal 文件说明

## 文件概述
[custom_dataset_mutimodal.py](file://e:\激光雷达\Openpcdet-rail-master\Openpcdet-rail-master\pcdet\datasets\custom\custom_dataset_mutimodal.py) 是一个自定义的多模态数据集类，继承自 [DatasetTemplate](file:///ai601/lxh/second_spconv_1.8.1/second-pcDet/pcdet/datasets/dataset.py#L15-L244)，专门用于处理激光雷达与相机融合的3D目标检测任务。

## 主要功能

### 1. 核心功能
- **多模态数据加载**：支持同时加载激光雷达点云数据和相机图像数据
- **内外参矩阵处理**：处理激光雷达到相机、相机到图像的坐标变换矩阵
- **图像预处理**：实现图像缩放、裁剪等预处理操作
- **标签管理**：处理3D边界框标注数据

### 2. 关键方法说明

#### 初始化相关
- [__init__](file:///e:/激光雷达/Openpcdet-rail-master/Openpcdet-rail-master/pcdet/datasets/custom/custom_dataset_mutimodal.py#L22-L42)：初始化数据集，设置数据分割、相机配置等参数
- [include_data](file:///e:/激光雷达/Openpcdet-rail-master/Openpcdet-rail-master/pcdet/datasets/custom/custom_dataset_mutimodal.py#L44-L56)：加载指定模式的数据信息
- [set_split](file:///e:/激光雷达/Openpcdet-rail-master/Openpcdet-rail-master/pcdet/datasets/custom/custom_dataset_mutimodal.py#L150-L160)：设置数据集分割方式

#### 数据处理相关
- [get_lidar](file:///e:/激光雷达/Openpcdet-rail-master/Openpcdet-rail-master/pcdet/datasets/custom/custom_dataset_mutimodal.py#L140-L147)：获取激光雷达点云数据
- [get_label](file:///e:/激光雷达/Openpcdet-rail-master/Openpcdet-rail-master/pcdet/datasets/custom/custom_dataset_mutimodal.py#L126-L140)：获取标签文件中的标注信息
- [load_one_camera_info](file:///e:/激光雷达/Openpcdet-rail-master/Openpcdet-rail-master/pcdet/datasets/custom/custom_dataset_mutimodal.py#L86-L124)：加载单个摄像头的内外参矩阵和图像数据
- [crop_image](file:///e:/激光雷达/Openpcdet-rail-master/Openpcdet-rail-master/pcdet/datasets/custom/custom_dataset_mutimodal.py#L58-L84)：对输入图像进行裁剪和缩放处理

#### 数据准备相关
- [__getitem__](file:///e:/激光雷达/Openpcdet-rail-master/Openpcdet-rail-master/pcdet/datasets/custom/custom_dataset_mutimodal.py#L162-L183)：获取指定索引的数据样本
- [prepare_data](file:///e:/激光雷达/Openpcdet-rail-master/Openpcdet-rail-master/pcdet/datasets/custom/custom_dataset_mutimodal.py#L184-L227)：准备和预处理数据，包括数据增强、特征编码等
- [collate_batch](file:///e:/激光雷达/Openpcdet-rail-master/Openpcdet-rail-master/pcdet/datasets/custom/custom_dataset_mutimodal.py#L229-L313)：将批次数据整理成批处理格式

#### 评估相关
- [evaluation](file:///e:/激光雷达/Openpcdet-rail-master/Openpcdet-rail-master/pcdet/datasets/custom/custom_dataset_mutimodal.py#L315-L344)：评估检测结果
- [create_groundtruth_database](file:///e:/激光雷达/Openpcdet-rail-master/Openpcdet-rail-master/pcdet/datasets/custom/custom_dataset_mutimodal.py#L380-L418)：创建Ground Truth数据库用于数据增强

### 3. 数据格式支持
- **点云数据**：以 `.npy` 格式存储
- **图像数据**：以 `.jpg` 格式存储
- **标签数据**：以文本文件格式存储，每行包含边界框信息和类别ID
- **相机参数**：以JSON格式存储内外参矩阵

### 4. 多模态融合特性
- 支持激光雷达到相机的坐标变换 ([lidar2camera](file:///e:/激光雷达/Openpcdet-rail-master/Openpcdet-rail-master/pcdet/datasets/custom/custom_dataset_mutimodal.py#L92-L93))
- 支持激光雷达到图像的投影变换 ([lidar2image](file:///e:/激光雷达/Openpcdet-rail-master/Openpcdet-rail-master/pcdet/datasets/custom/custom_dataset_mutimodal.py#L102-L103))
- 支持相机到激光雷达的逆变换 ([camera2lidar](file:///e:/激光雷达/Openpcdet-rail-master/Openpcdet-rail-master/pcdet/datasets/custom/custom_dataset_mutimodal.py#L110-L119))

### 5. 配置参数
- [CAMERA_CONFIG](file:///e:/激光雷达/Openpcdet-rail-master/Openpcdet-rail-master/pcdet/datasets/custom/custom_dataset_mutimodal.py#L37-L38)：控制是否使用相机数据
- [DATA_SPLIT](file:///e:/激光雷达/Openpcdet-rail-master/Openpcdet-rail-master/pcdet/datasets/custom/custom_dataset_mutimodal.py#L27-L27)：定义数据分割方式
- [INFO_PATH](file:///e:/激光雷达/Openpcdet-rail-master/Openpcdet-rail-master/pcdet/datasets/custom/custom_dataset_mutimodal.py#L50-L50)：指定数据信息文件路径
- [MAP_CLASS_TO_KITTI](file:///e:/激光雷达/Openpcdet-rail-master/Openpcdet-rail-master/pcdet/datasets/custom/custom_dataset_mutimodal.py#L43-L43)：类别映射到KITTI格式

### 6. 辅助函数
- [create_custom_infos](file:///e:/激光雷达/Openpcdet-rail-master/Openpcdet-rail-master/pcdet/datasets/custom/custom_dataset_mutimodal.py#L422-L455)：创建自定义数据集信息文件
- [read_matrices_from_json](file:///e:/激光雷达/Openpcdet-rail-master/Openpcdet-rail-master/pcdet/datasets/custom/custom_dataset_mutimodal.py#L71-L79)：从JSON文件读取相机内外参矩阵
- [create_label_file_with_name_and_box](file:///e:/激光雷达/Openpcdet-rail-master/Openpcdet-rail-master/pcdet/datasets/custom/custom_dataset_mutimodal.py#L400-L418)：根据类别名称和边界框创建标签文件

## 应用场景
此数据集类特别适用于需要融合激光雷达和相机数据的3D目标检测任务，能够有效处理多模态传感器数据，并为深度学习模型提供标准化的输入格式。
"""
class CustomDataset_Mutimodal(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None):
        """
        初始化自定义多模态数据集
        
        Args:
            dataset_cfg: 数据集配置对象
            class_names: 类别名称列表
            training: 是否为训练模式
            root_path: 数据集根路径
            logger: 日志记录器
        """
        super().__init__(
            dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=logger
        )
        self.split = self.dataset_cfg.DATA_SPLIT[self.mode]

        split_dir = os.path.join(self.root_path, 'ImageSets', (self.split + '.txt'))
        self.sample_id_list = [x.strip() for x in open(split_dir).readlines()] if os.path.exists(split_dir) else None

        self.custom_infos = []
        self.camera_config = self.dataset_cfg.get('CAMERA_CONFIG', None)#加入相机的配置.
        if self.camera_config is not None:
            self.use_camera = self.camera_config.get('USE_CAMERA', True)
            self.camera_image_config = self.camera_config.IMAGE
        else:
            self.use_camera = False
        self.include_data(self.mode)
        self.map_class_to_kitti = self.dataset_cfg.MAP_CLASS_TO_KITTI

    def include_data(self, mode):
        """
        加载指定模式的数据信息
        
        Args:
            mode: 数据加载模式（如训练、验证等）
        """
        self.logger.info('Loading Custom dataset.')
        custom_infos = []

        for info_path in self.dataset_cfg.INFO_PATH[mode]:
            info_path = os.path.join(self.root_path , info_path)
            if not os.path.exists(info_path):
                continue
            with open(info_path, 'rb') as f:
                infos = pickle.load(f)
                custom_infos.extend(infos)

        self.custom_infos.extend(custom_infos)
        self.logger.info('Total samples for CUSTOM dataset: %d' % (len(custom_infos)))

    def crop_image(self, input_dict):
        """
        对输入图像进行裁剪和缩放处理
        
        Args:
            input_dict: 包含图像和其他相关信息的字典
            
        Returns:
            处理后的input_dict，包含裁剪后的图像和处理信息
        """
        W, H = input_dict['ori_shape']
        imgs = input_dict['camera_imgs']
        img_process_infos = []
        crop_images = []

        for img in imgs:
            if self.training == True:
                fH, fW = self.camera_image_config.FINAL_DIM
                resize_lim = self.camera_image_config.RESIZE_LIM_TRAIN
                resize = np.random.uniform(*resize_lim)
                resize_dims = (int(W * resize), int(H * resize))
                newW, newH = resize_dims
                crop_h = newH - fH
                crop_w = int(np.random.uniform(0, max(0, newW - fW)))
                crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)
            else:
                fH, fW = self.camera_image_config.FINAL_DIM
                resize_lim = self.camera_image_config.RESIZE_LIM_TEST
                resize = np.mean(resize_lim)
                resize_dims = (int(W * resize), int(H * resize))
                newW, newH = resize_dims
                crop_h = newH - fH
                crop_w = int(max(0, newW - fW) / 2)
                crop = (crop_w, crop_h, crop_w + fW, crop_h + fH)

            # reisze and crop image
            img = img.resize(resize_dims)
            img = img.crop(crop)
            crop_images.append(img)
            #img.save("/ai601/1.jpg")
            img_process_infos.append([resize, crop, False, 0])

        input_dict['img_process_infos'] = img_process_infos
        input_dict['camera_imgs'] = crop_images
        return input_dict

    def read_matrices_from_json(self,file_path):
        """
        从JSON文件中读取外参和内参矩阵
        
        Args:
            file_path: JSON文件路径
            
        Returns:
            extrinsic: 4x4外参矩阵
            intrinsic: 3x3内参矩阵
        """
        with open(file_path, 'r') as f:
            data = json.load(f)
        extrinsic = np.array(data['extrinsic']).reshape(4, 4)
        intrinsic = np.array(data['intrinsic']).reshape(3, 3)
        return extrinsic, intrinsic

    def load_one_camera_info(self, input_dict, info):
        """
        加载单个摄像头的信息，包括内外参矩阵和图像
        
        Args:
            input_dict: 输入字典，用于存储摄像头相关信息
            info: 包含图像路径等信息的字典
            
        Returns:
            更新后的input_dict，包含摄像头相关参数和图像
        """
        input_dict["lidar2camera"] = []
        input_dict["lidar2image"] = []
        input_dict["camera2ego"] = []
        input_dict["camera_intrinsics"] = []
        input_dict["camera2lidar"] = []


        image_path = info["image"]["image_path"]
        matrix_path = image_path.replace('.jpg','.json')
        matrix_path = matrix_path.replace('camera', 'calibs')
        extrinsic,intrinsic = self.read_matrices_from_json(matrix_path) #4×4,3×3

        #lidar to cam
        lidar2camera = extrinsic
        input_dict["lidar2camera"].append(lidar2camera)

        #相机的内参
        camera_intrinsics = np.eye(4).astype(np.float32)
        camera_intrinsics[:3, :3] = intrinsic
        input_dict["camera_intrinsics"].append(camera_intrinsics)

        #lidar to img
        lidar2image = camera_intrinsics @ extrinsic
        input_dict["lidar2image"].append(lidar2image)




        #cam to lidar
        R_CL = extrinsic[:3,:3]
        t_CL = extrinsic[:3,3]
        R_LC = np.linalg.inv(R_CL)
        t_LC = -np.dot(R_LC, t_CL)
        T_LC = np.zeros((4, 4))
        T_LC[:3, :3] = R_LC
        T_LC[:3, 3] = t_LC
        T_LC[3, 3] = 1
        input_dict["camera2lidar"].append(T_LC)
        input_dict["camera2ego"].append(T_LC)



        # read image
        sigle_image = Image.open(image_path)
        images = [sigle_image]
        input_dict["camera_imgs"]=images
        input_dict['ori_shape']=sigle_image.size

        # resize and crop image
        input_dict = self.crop_image(input_dict)

        return input_dict
    
    def get_label(self, idx):
        """
        根据索引获取标签文件中的标注信息
        
        Args:
            idx: 文件索引
            
        Returns:
            gt_boxes: GT框信息数组
            gt_names: GT类别名称数组
        """
        label_file = os.path.join(self.root_path,'labels',('%s.txt' % idx))
        assert os.path.exists(label_file)

        with open(label_file, 'r') as f:
            lines = f.readlines()


        # [N, 8]: (x y z dx dy dz heading_angle category_id)
        gt_boxes = []
        gt_names = []
        for line in lines:
            line_list = line.strip().split(' ')
            gt_boxes.append(line_list[:-1])
            gt_names.append(line_list[-1])
        t1,t2 = np.array(gt_boxes, dtype=np.float32), np.array(gt_names)
        # print(t1.ndim)
        # if t1.ndim==1:
        #     print("erro*******",label_file)
        return t1,t2

    def get_lidar(self, idx):
        """
        根据索引获取激光雷达点云数据
        
        Args:
            idx: 文件索引
            
        Returns:
            point_features: 点云特征数组
        """
        lidar_file = os.path.join(self.root_path,'points',('%s.npy' % idx))
        assert os.path.exists(lidar_file)
        point_features = np.load(lidar_file)
        return point_features

    def set_split(self, split):
        """
        设置数据集分割方式
        
        Args:
            split: 分割类型（如train, val等）
        """
        super().__init__(
            dataset_cfg=self.dataset_cfg, class_names=self.class_names, training=self.training,
            root_path=self.root_path, logger=self.logger
        )
        self.split = split

        split_dir = os.path.join(self.root_path,'ImageSets',(self.split + '.txt'))
        self.sample_id_list = [x.strip() for x in open(split_dir).readlines()] if os.path.exists(split_dir) else None

    def __len__(self):
        if self._merge_all_iters_to_one_epoch:
            return len(self.sample_id_list) * self.total_epochs

        return len(self.custom_infos)

    def __getitem__(self, index):
        """
        获取指定索引的数据样本
        
        Args:
            index: 数据样本索引
            
        Returns:
            data_dict: 包含处理后数据的字典
        """
        if self._merge_all_iters_to_one_epoch:
            index = index % len(self.custom_infos)

        info = copy.deepcopy(self.custom_infos[index])
        sample_idx = info['point_cloud']['lidar_idx']
        points = self.get_lidar(sample_idx)

        input_dict = {
            'frame_id': self.sample_id_list[index],
            'points': points,
            'Custom':True
        }

        if 'annos' in info:
            annos = info['annos']
            annos = common_utils.drop_info_with_name(annos, name='DontCare')
            gt_names = annos['name']
            gt_boxes_lidar = annos['gt_boxes_lidar']
            input_dict.update({
                'gt_names': gt_names,
                'gt_boxes': gt_boxes_lidar
            })


        if self.use_camera:
            input_dict = self.load_one_camera_info(input_dict,info)
        data_dict = self.prepare_data(data_dict=input_dict)#转换为tensor形式.

        return data_dict

    def prepare_data(self, data_dict):
        """
        准备和预处理数据
        
        Args:
            data_dict: 包含原始数据的字典，可能包含以下键：
                points: 可选，点云数据 (N, 3 + C_in)
                gt_boxes: 可选，GT框 (N, 7 + C) [x, y, z, dx, dy, dz, heading, ...]
                gt_names: 可选，GT类别名称 (N)，字符串类型
                ...

        Returns:
            data_dict: 预处理后的数据字典，包含以下键：
                frame_id: 字符串
                points: (N, 3 + C_in)
                gt_boxes: 可选，(N, 7 + C) [x, y, z, dx, dy, dz, heading, ...]
                gt_names: 可选，(N)，字符串类型
                use_lead_xyz: 布尔值
                voxels: 可选 (num_voxels, max_points_per_voxel, 3 + C)
                voxel_coords: 可选 (num_voxels, 3)
                voxel_num_points: 可选 (num_voxels)
                ...
        """
        if self.training:
            assert 'gt_boxes' in data_dict, 'gt_boxes should be provided for training'
            gt_boxes_mask = np.array([n in self.class_names for n in data_dict['gt_names']], dtype=np.bool_)

            if 'calib' in data_dict:
                calib = data_dict['calib']
            data_dict = self.data_augmentor.forward(
                data_dict={
                    **data_dict,
                    'gt_boxes_mask': gt_boxes_mask
                }
            )
            if 'calib' in data_dict:
                data_dict['calib'] = calib
        data_dict = self.set_lidar_aug_matrix(data_dict)
        if data_dict.get('gt_boxes', None) is not None:
            selected = common_utils.keep_arrays_by_name(data_dict['gt_names'], self.class_names)
            data_dict['gt_boxes'] = data_dict['gt_boxes'][selected]
            data_dict['gt_names'] = data_dict['gt_names'][selected]
            gt_classes = np.array([self.class_names.index(n) + 1 for n in data_dict['gt_names']], dtype=np.int32)
            gt_boxes = np.concatenate((data_dict['gt_boxes'], gt_classes.reshape(-1, 1).astype(np.float32)), axis=1)
            data_dict['gt_boxes'] = gt_boxes

            if data_dict.get('gt_boxes2d', None) is not None:
                data_dict['gt_boxes2d'] = data_dict['gt_boxes2d'][selected]

        if data_dict.get('points', None) is not None:
            data_dict = self.point_feature_encoder.forward(data_dict)

        data_dict = self.data_processor.forward(
            data_dict=data_dict
        )

        if self.training and len(data_dict['gt_boxes']) == 0:
            new_index = np.random.randint(self.__len__())
            return self.__getitem__(new_index)

        data_dict.pop('gt_names', None)

        return data_dict

    @staticmethod
    def collate_batch(batch_list, _unused=False):
        """
        将批次数据整理成批处理格式
        
        Args:
            batch_list: 批次数据列表
            _unused: 未使用的参数
            
        Returns:
            ret: 整理后的批次数据字典
        """
        data_dict = defaultdict(list)
        for cur_sample in batch_list:
            for key, val in cur_sample.items():
                data_dict[key].append(val)
        batch_size = len(batch_list)
        ret = {}
        batch_size_ratio = 1

        for key, val in data_dict.items():
            try:
                if key in ['voxels', 'voxel_num_points']:
                    if isinstance(val[0], list):
                        batch_size_ratio = len(val[0])
                        val = [i for item in val for i in item]
                    ret[key] = np.concatenate(val, axis=0)
                elif key in ['points', 'voxel_coords']:
                    coors = []
                    if isinstance(val[0], list):
                        val = [i for item in val for i in item]
                    for i, coor in enumerate(val):
                        coor_pad = np.pad(coor, ((0, 0), (1, 0)), mode='constant', constant_values=i)
                        coors.append(coor_pad)
                    ret[key] = np.concatenate(coors, axis=0)
                elif key in ['gt_boxes']:
                    max_gt = max([len(x) for x in val])
                    batch_gt_boxes3d = np.zeros((batch_size, max_gt, val[0].shape[-1]), dtype=np.float32)
                    for k in range(batch_size):
                        batch_gt_boxes3d[k, :val[k].__len__(), :] = val[k]
                    ret[key] = batch_gt_boxes3d

                elif key in ['roi_boxes']:
                    max_gt = max([x.shape[1] for x in val])
                    batch_gt_boxes3d = np.zeros((batch_size, val[0].shape[0], max_gt, val[0].shape[-1]),
                                                dtype=np.float32)
                    for k in range(batch_size):
                        batch_gt_boxes3d[k, :, :val[k].shape[1], :] = val[k]
                    ret[key] = batch_gt_boxes3d

                elif key in ['roi_scores', 'roi_labels']:
                    max_gt = max([x.shape[1] for x in val])
                    batch_gt_boxes3d = np.zeros((batch_size, val[0].shape[0], max_gt), dtype=np.float32)
                    for k in range(batch_size):
                        batch_gt_boxes3d[k, :, :val[k].shape[1]] = val[k]
                    ret[key] = batch_gt_boxes3d

                elif key in ['gt_boxes2d']:
                    max_boxes = 0
                    max_boxes = max([len(x) for x in val])
                    batch_boxes2d = np.zeros((batch_size, max_boxes, val[0].shape[-1]), dtype=np.float32)
                    for k in range(batch_size):
                        if val[k].size > 0:
                            batch_boxes2d[k, :val[k].__len____, :] = val[k]
                    ret[key] = batch_boxes2d
                elif key in ["images", "depth_maps"]:
                    # Get largest image size (H, W)
                    max_h = 0
                    max_w = 0
                    for image in val:
                        max_h = max(max_h, image.shape[0])
                        max_w = max(max_w, image.shape[1])

                    # Change size of images
                    images = []
                    for image in val:
                        pad_h = common_utils.get_pad_params(desired_size=max_h, cur_size=image.shape[0])
                        pad_w = common_utils.get_pad_params(desired_size=max_w, cur_size=image.shape[1])
                        pad_width = (pad_h, pad_w)
                        pad_value = 0

                        if key == "images":
                            pad_width = (pad_h, pad_w, (0, 0))
                        elif key == "depth_maps":
                            pad_width = (pad_h, pad_w)

                        image_pad = np.pad(image,
                                           pad_width=pad_width,
                                           mode='constant',
                                           constant_values=pad_value)

                        images.append(image_pad)
                    ret[key] = np.stack(images, axis=0)
                elif key in ['calib']:
                    ret[key] = val
                elif key in ["points_2d"]:
                    max_len = max([len(_val) for _val in val])
                    pad_value = 0
                    points = []
                    for _points in val:
                        pad_width = ((0, max_len - len(_points)), (0, 0))
                        points_pad = np.pad(_points,
                                            pad_width=pad_width,
                                            mode='constant',
                                            constant_values=pad_value)
                        points.append(points_pad)
                    ret[key] = np.stack(points, axis=0)
                elif key in ['camera_imgs']:
                    ret[key] = torch.stack([torch.stack(imgs, dim=0) for imgs in val], dim=0)
                elif key in ['img_process_infos']:
                    ret[key] = val
                else:
                    ret[key] = np.stack(val, axis=0)
            except:
                print(val)
                print('Error in collate_batch: key=%s' % key)
                raise TypeError

        ret['batch_size'] = batch_size * batch_size_ratio
        return ret

    def evaluation(self, det_annos, class_names, **kwargs):
        """
        评估检测结果
        
        Args:
            det_annos: 检测结果标注
            class_names: 类别名称列表
            **kwargs: 其他参数
            
        Returns:
            ap_result_str: AP结果字符串
            ap_dict: AP结果字典
        """
        if 'annos' not in self.custom_infos[0].keys():
            return 'No ground-truth boxes for evaluation', {}

        def kitti_eval(eval_det_annos, eval_gt_annos, map_name_to_kitti):
            from ..kitti.kitti_object_eval_python import eval as kitti_eval
            from ..kitti import kitti_utils
            print(map_name_to_kitti)
            kitti_utils.transform_annotations_to_kitti_format(eval_det_annos, map_name_to_kitti=map_name_to_kitti)
            kitti_utils.transform_annotations_to_kitti_format(
                eval_gt_annos, map_name_to_kitti=map_name_to_kitti,
                info_with_fakelidar=self.dataset_cfg.get('INFO_WITH_FAKELIDAR', False)
            )
            kitti_class_names = [map_name_to_kitti[x] for x in class_names]
            ap_result_str, ap_dict = kitti_eval.get_official_eval_result(
                gt_annos=eval_gt_annos, dt_annos=eval_det_annos, current_classes=kitti_class_names
            )
            return ap_result_str, ap_dict

        eval_det_annos = copy.deepcopy(det_annos)
        eval_gt_annos = [copy.deepcopy(info['annos']) for info in self.custom_infos]

        if kwargs['eval_metric'] == 'kitti':
            ap_result_str, ap_dict = kitti_eval(eval_det_annos, eval_gt_annos, self.map_class_to_kitti)
        else:
            raise NotImplementedError

        return ap_result_str, ap_dict

    def get_infos(self, class_names, num_workers=4, has_label=True, sample_id_list=None, num_features=4,data_root=None):
        """
        获取数据集信息
        
        Args:
            class_names: 类别名称列表
            num_workers: 工作进程数
            has_label: 是否包含标签
            sample_id_list: 样本ID列表
            num_features: 特征数量
            data_root: 数据根目录
            
        Returns:
            list: 数据集信息列表
        """
        import concurrent.futures as futures

        def process_single_scene(sample_idx):
            info = {}
            lidar_path = os.path.join(data_root,"points",sample_idx+'.npy')
            pc_info = {'num_features': num_features, 'lidar_idx': sample_idx, 'lidar_path':lidar_path}
            info['point_cloud'] = pc_info

            img_path = os.path.join(data_root,"camera/cam1",sample_idx+'.jpg')
            w,h = Image.open(img_path).size
            img_info = {"image_path":img_path,"image_size_h_w":[h,w]}
            info['image'] = img_info
            if has_label:
                annotations = {}
                gt_boxes_lidar, name = self.get_label(sample_idx)
                annotations['name'] = name


                annotations['gt_boxes_lidar'] = gt_boxes_lidar[:, :7]

                info['annos'] = annotations

            return info

        sample_id_list = sample_id_list if sample_id_list is not None else self.sample_id_list
        # create a thread pool to improve the velocity
        with futures.ThreadPoolExecutor(num_workers) as executor:
            infos = executor.map(process_single_scene, sample_id_list)
        return list(infos)

    def create_groundtruth_database(self, info_path=None, used_classes=None, split='train'):
        """
        创建Ground Truth数据库用于数据增强
        
        Args:
            info_path: 信息文件路径
            used_classes: 使用的类别列表
            split: 数据分割类型
        """
        import torch

        database_save_path = Path(self.root_path) / ('gt_database' if split == 'train' else ('gt_database_%s' % split))
        db_info_save_path = Path(self.root_path) / ('custom_dbinfos_%s.pkl' % split)

        database_save_path.mkdir(parents=True, exist_ok=True)
        all_db_infos = {}

        with open(info_path, 'rb') as f:
            infos = pickle.load(f)

        for k in range(len(infos)):
            print('gt_database sample: %d/%d' % (k + 1, len(infos)))
            info = infos[k]
            sample_idx = info['point_cloud']['lidar_idx']
            points = self.get_lidar(sample_idx)
            annos = info['annos']
            names = annos['name']
            gt_boxes = annos['gt_boxes_lidar']

            num_obj = gt_boxes.shape[0]
            point_indices = roiaware_pool3d_utils.points_in_boxes_cpu(
                torch.from_numpy(points[:, 0:3]), torch.from_numpy(gt_boxes)
            ).numpy()  # (nboxes, npoints)

            for i in range(num_obj):
                filename = '%s_%s_%d.bin' % (sample_idx, names[i], i)
                filepath = database_save_path / filename
                gt_points = points[point_indices[i] > 0]

                gt_points[:, :3] -= gt_boxes[i, :3]
                with open(filepath, 'w') as f:
                    gt_points.tofile(f)

                if (used_classes is None) or names[i] in used_classes:
                    db_path = str(filepath.relative_to(self.root_path))  # gt_database/xxxxx.bin
                    db_info = {'name': names[i], 'path': db_path, 'gt_idx': i,
                               'box3d_lidar': gt_boxes[i], 'num_points_in_gt': gt_points.shape[0]}
                    if names[i] in all_db_infos:
                        all_db_infos[names[i]].append(db_info)
                    else:
                        all_db_infos[names[i]] = [db_info]

        # Output the num of all classes in database
        for k, v in all_db_infos.items():
            print('Database %s: %d' % (k, len(v)))

        with open(db_info_save_path, 'wb') as f:
            pickle.dump(all_db_infos, f)

    @staticmethod
    def create_label_file_with_name_and_box(class_names, gt_names, gt_boxes, save_label_path):
        """
        根据类别名称和边界框创建标签文件
        
        Args:
            class_names: 类别名称列表
            gt_names: GT类别名称数组
            gt_boxes: GT框信息数组
            save_label_path: 保存标签文件的路径
        """
        with open(save_label_path, 'w') as f:
            for idx in range(gt_boxes.shape[0]):
                boxes = gt_boxes[idx]
                name = gt_names[idx]
                if name not in class_names:
                    continue
                line = "{x} {y} {z} {l} {w} {h} {angle} {name}\n".format(
                    x=boxes[0], y=boxes[1], z=(boxes[2]), l=boxes[3],
                    w=boxes[4], h=boxes[5], angle=boxes[6], name=name
                )
                f.write(line)


def create_custom_infos(dataset_cfg, class_names, data_path, save_path, workers=4):
    """
    创建自定义数据集信息文件
    
    Args:
        dataset_cfg: 数据集配置
        class_names: 类别名称列表
        data_path: 数据路径
        save_path: 保存路径
        workers: 工作进程数
    """

    dataset = CustomDataset_Mutimodal(
        dataset_cfg=dataset_cfg, class_names=class_names, root_path=data_path,
        training=False, logger=common_utils.create_logger()
    )
    train_split, val_split = 'train', 'val'
    num_features = len(dataset_cfg.POINT_FEATURE_ENCODING.src_feature_list)

    train_filename = os.path.join(save_path,('custom_infos_%s.pkl' % train_split))
    val_filename = os.path.join(save_path,('custom_infos_%s.pkl' % val_split))
    print('------------------------Start to generate data infos------------------------')

    dataset.set_split(train_split)  # 获取txt的id
    custom_infos_train = dataset.get_infos(
        class_names, num_workers=workers, has_label=True, num_features=num_features,data_root = data_path
    )

    with open(train_filename, 'wb') as f:
        pickle.dump(custom_infos_train, f)
    print('Custom info train file is saved to %s' % train_filename)

    dataset.set_split(val_split)
    custom_infos_val = dataset.get_infos(
        class_names=class_names, num_workers=workers, has_label=True, num_features=num_features,data_root = data_path
    )
    with open(val_filename, 'wb') as f:
        pickle.dump(custom_infos_val, f)
    print('Custom info train file is saved to %s' % val_filename)

    print('------------------------Start create groundtruth database for data augmentation------------------------')
    dataset.set_split(train_split)
    dataset.create_groundtruth_database(train_filename, split=train_split)
    print('------------------------Data preparation done------------------------')


if __name__ == '__main__':
    import sys
    import yaml
    from pathlib import Path
    from easydict import EasyDict

    dataset_cfg = EasyDict(yaml.safe_load(open('/home/G9120130136/userdata/czc/OpenPCDet-master/tools/cfgs_mutimodal/dataset_cfgs/mutimodel.yaml')))
    ROOT_DIR = '/home/G9120130136/userdata/czc/OpenPCDet-master'
    create_custom_infos(
            dataset_cfg=dataset_cfg,
            class_names=['Bus', 'Car', 'Van','Pedestrian','Truck','Unknown'],
            data_path=os.path.join(ROOT_DIR,'data','RMM24'),
            save_path=os.path.join(ROOT_DIR,'data','RMM24'),
            workers=4
        )
        # class_names,仅eval时可用.