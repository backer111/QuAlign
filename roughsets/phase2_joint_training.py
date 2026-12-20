"""Required runtime helpers extracted verbatim from the frozen source; see evidence manifest."""
import argparse

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='GraIL-ART第二阶段: 联合多任务训练')
    
    # 数据集参数
    parser.add_argument('--dataset', type=str, default='FB237_v1', 
                       help='数据集名称: FB237_v1, FB237_v2, FB237_v3, FB237_v4')
    parser.add_argument('--train_file', type=str, default='train', 
                       help='训练数据文件名')
    parser.add_argument('--valid_file', type=str, default='valid', 
                       help='验证数据文件名')
    parser.add_argument('--test_file', type=str, default='test', 
                       help='测试数据文件名')
    parser.add_argument('--rule_file', type=str, default=None, 
                       help='规则文件路径')
    parser.add_argument('--embedding_file', type=str, default=None, 
                       help='规则嵌入文件路径')
    
    # 子图生成参数
    parser.add_argument('--hop', type=int, default=2, help='子图的最大跳数')
    parser.add_argument('--enclosing_sub_graph', action='store_true', help='是否使用封闭子图')
    parser.add_argument('--add_traspose_rels', action='store_true', help='是否添加反向关系')
    parser.add_argument('--num_neg_samples_per_link', type=int, default=1, 
                       help='每个链接的负样本数量')
    parser.add_argument('--max_links', type=int, default=1000000,
                       help='设置训练链接的最大数量（以适应内存）')
    parser.add_argument('--constrained_neg_prob', type=float, default=0.0,
                       help='约束负采样的概率')
    parser.add_argument('--max_nodes_per_hop', type=int, default=None,
                       help='每跳最大节点数（通过子采样限制）')
    parser.add_argument('--num_workers', type=int, default=8,
                       help='数据加载的进程数')
    
    # 路径参数
    parser.add_argument('--main_dir', type=str, default='./', help='项目主目录')
    parser.add_argument('--output_dir', type=str, default='roughsets/output', help='输出目录')
    parser.add_argument('--model_dir', type=str, default='saved_models', help='模型保存目录')
    parser.add_argument('--experiment_name', type=str, default='joint_training', help='实验名称')
    parser.add_argument('--load_model', action='store_true', help='是否加载已有模型')
    
    # 训练参数
    parser.add_argument('--num_epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=16, help='批处理大小')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--optimizer', type=str, default='Adam', help='优化器')
    parser.add_argument('--early_stop', type=int, default=10, help='早停轮数')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout比例')
    parser.add_argument('--eval_every', type=int, default=3, help='每隔多少轮评估模型')
    parser.add_argument('--eval_every_iter', type=int, default=455, help='每隔多少迭代评估模型')
    parser.add_argument('--save_every', type=int, default=10, help='每隔多少轮保存模型检查点')
    parser.add_argument('--clip', type=int, default=1000, help='最大梯度范数')
    parser.add_argument('--l2', type=float, default=5e-4, help='GNN权重的正则化常数')
    parser.add_argument('--margin', type=float, default=10, help='max-margin损失中正例和负例之间的边界')
    
    # GNN模型参数
    parser.add_argument('--num_gcn_layers', type=int, default=3, help='GCN层数')
    parser.add_argument('--gnn_agg_type', type=str, default='sum', choices=['sum', 'mlp', 'gru'], help='GNN聚合类型')
    parser.add_argument('--use_edge_features', action='store_true', help='是否使用边特征')
    parser.add_argument('--rel_emb_dim', type=int, default=32, help='关系嵌入大小')
    parser.add_argument('--attn_rel_emb_dim', type=int, default=32, help='注意力机制的关系嵌入大小')
    parser.add_argument('--emb_dim', type=int, default=32, help='实体嵌入大小')
    parser.add_argument('--num_bases', type=int, default=4, help='GCN权重的基函数数量')
    parser.add_argument('--edge_dropout', type=float, default=0.5, help='子图边的dropout率')
    parser.add_argument('--add_ht_emb', type=bool, default=True, help='是否将头/尾嵌入与池化的图表示连接起来')
    parser.add_argument('--has_attn', type=bool, default=True, help='模型中是否有注意力机制')
    
    # KGE参数
    parser.add_argument('--use_kge_embeddings', action='store_true', help='是否使用知识图谱嵌入')
    parser.add_argument('--kge_model', type=str, default='TransE', help='KGE模型类型')
    
    # 设备参数
    parser.add_argument('--disable_cuda', action='store_true', help='禁用CUDA')
    parser.add_argument('--gpu', type=int, default=0, help='使用的GPU编号')
    
    # 规则Agent参数
    parser.add_argument('--rule_dropout', type=float, default=0.1,
                       help='规则dropout概率')
    parser.add_argument('--transformer_layers', type=int, default=2,
                       help='Transformer层数')
    parser.add_argument('--transformer_heads', type=int, default=4,
                       help='Transformer头数')
    parser.add_argument('--hidden_dim', type=int, default=64,
                       help='Agent隐藏层维度')
    
    # 损失权重参数
    parser.add_argument('--aux_loss_weight', type=float, default=0.3,
                       help='辅助规则预测损失的权重')
    parser.add_argument('--reg_loss_weight', type=float, default=0.01,
                       help='Agent正则化损失的权重')
    
    # ID映射参数
    parser.add_argument('--use_saved_mappings', type=bool, default=True,
                       help='是否使用保存的ID映射')
    
    # 🆕 粗糙集增强训练参数 (可选)
    parser.add_argument('--enable_rough_features', action='store_true',
                       help='启用粗糙集结构特征增强训练')
    parser.add_argument('--rough_feature_config', type=str, default=None,
                       help='粗糙集特征配置文件路径(JSON格式)')
    
    return parser.parse_args()
