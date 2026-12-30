from plyfile import PlyData, PlyElement
import numpy as np

# 输入输出路径
input_path = '/path/to/ParkingWorld/REAP/qiyu_data/mech80_3dgs/3dgs/point_cloud/point_cloud.ply'
output_path = '/path/to/ParkingWorld/REAP/qiyu_data/mech80_3dgs/3dgs/point_cloud/point_cloud.ply'

# 读取 PLY 文件
plydata = PlyData.read(input_path)
vertex_data = plydata['vertex'].data
dtype = vertex_data.dtype

# 将 structured array 转为普通 array 方便操作
data_np = np.array(vertex_data)

# === 1. 翻转 Y 和 Z 坐标 ===
data_np['y'] *= -1
data_np['z'] *= -1

# === 2. 更新旋转矩阵 ===
# 获取 6D 表达形式（通常是 rot_0 到 rot_5）
rot_fields = ['rot_0', 'rot_1', 'rot_2', 'rot_3']
R6 = np.stack([data_np[f] for f in rot_fields], axis=1)

# 6D → 3x3 矩阵转换函数
def rot6d_to_matrix(r6):
    a1 = r6[:, 0:3]
    a2 = r6[:, 3:6]
    b1 = a1 / np.linalg.norm(a1, axis=1, keepdims=True)
    b2 = a2 - np.sum(b1 * a2, axis=1, keepdims=True) * b1
    b2 = b2 / np.linalg.norm(b2, axis=1, keepdims=True)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1)  # shape: [N, 3, 3]

# 旋转矩阵反射处理
R = rot6d_to_matrix(R6)  # [N, 3, 3]

R = R6


M = np.diag([1, -1, -1])  # 反转 Y 和 Z
R_reflected = M @ R  # shape: [N, 3, 3]

# 转回 6D 表达（取前两列）
rot6_new = R_reflected[:, :, 0:2].reshape(-1, 6)

# 更新字段
for i, f in enumerate(rot_fields):
    data_np[f] = rot6_new[:, i]

# === 3. 写回新的 PLY 文件 ===
new_vertex_element = PlyElement.describe(data_np, 'vertex')
PlyData([new_vertex_element], text=plydata.text).write(output_path)

print(f'✔ 已保存新文件: {output_path}')
