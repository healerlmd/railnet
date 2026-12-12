import torch

from .vfe_template import VFETemplate


class MeanVFE(VFETemplate):
    """
    MeanVFE类用于计算体素特征的均值，继承自VFETemplate。
    
    Args:
        model_cfg: 模型配置参数。
        num_point_features: 每个点的特征维度。
        **kwargs: 其他可选参数。
    """
    def __init__(self, model_cfg, num_point_features, **kwargs):
        super().__init__(model_cfg=model_cfg)
        self.num_point_features = num_point_features #4

    def get_output_feature_dim(self):
        """
        获取输出特征的维度。
        
        Returns:
            int: 输出特征的维度，等于num_point_features。
        """
        return self.num_point_features

    def forward(self, batch_dict, **kwargs):
        """
        前向传播函数，计算每个体素内点的均值特征。
        
        Args:
            batch_dict (dict): 包含体素数据的字典，必须包含以下键：
                - voxels: (num_voxels, max_points_per_voxel, C)，体素内的点特征。
                - voxel_num_points: (num_voxels)，每个体素中的点数量。
            **kwargs: 其他可选参数。
        
        Returns:
            dict: 更新后的batch_dict，包含以下键：
                - voxel_features: (num_voxels, C)，每个体素的均值特征。
        """
        # 提取体素特征和每个体素中的点数量
        voxel_features, voxel_num_points = batch_dict['voxels'], batch_dict['voxel_num_points']
        
        # 计算每个体素内所有点的特征总和
        points_mean = voxel_features[:, :, :].sum(dim=1, keepdim=False)
        
        # 计算归一化因子，确保分母不为零
        normalizer = torch.clamp_min(voxel_num_points.view(-1, 1), min=1.0).type_as(voxel_features)
        
        # 对每个体素的特征进行归一化，得到均值特征
        points_mean = points_mean / normalizer
        
        # 将计算得到的均值特征存入batch_dict
        batch_dict['voxel_features'] = points_mean.contiguous()

        return batch_dict