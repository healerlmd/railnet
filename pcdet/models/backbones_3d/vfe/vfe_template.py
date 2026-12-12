import torch.nn as nn


class VFETemplate(nn.Module):
    """
    VFE（Voxel Feature Encoder）模板类，用于定义体素特征编码器的基本结构。
    
    该类继承自PyTorch的nn.Module，提供了一个通用的接口供子类实现具体的体素特征提取逻辑。
    子类需要实现get_output_feature_dim和forward方法以完成具体功能。
    
    Attributes:
        model_cfg (dict): 模型配置参数，通常包含网络结构相关的信息。
    """

    def __init__(self, model_cfg, **kwargs):
        """
        初始化VFETemplate实例。
        
        Args:
            model_cfg (dict): 模型配置参数。
            **kwargs: 其他可选参数，供子类使用。
        """
        super().__init__()
        self.model_cfg = model_cfg

    def get_output_feature_dim(self):
        """
        获取输出特征的维度。
        
        该方法需要由子类实现，返回当前VFE模块输出特征的通道数。
        
        Raises:
            NotImplementedError: 如果子类未实现该方法，则抛出异常。
        """
        raise NotImplementedError

    def forward(self, **kwargs):
        """
        前向传播函数，处理输入数据并生成体素特征。
        
        该方法需要由子类实现，根据输入数据计算体素特征。
        
        Args:
            **kwargs: 输入参数，具体内容由子类定义。
            
        Returns:
            dict: 包含以下键值的字典：
                - vfe_features (Tensor): 形状为(num_voxels, C)的张量，
                  表示每个体素的特征，其中C为特征维度。
                  
        Raises:
            NotImplementedError: 如果子类未实现该方法，则抛出异常。
        """
        raise NotImplementedError