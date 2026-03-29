# show_pcd_header.py
def read_pcd_header(pcd_path, max_bytes=8192):
    with open(pcd_path, 'rb') as f:
        data = f.read(max_bytes)
    # 找到 "DATA" 行起始位置（如 b'\nDATA ascii' 或 b'\nDATA binary')
    idx = data.find(b'\nDATA')
    if idx == -1:
        # 未找到，尝试按行分割并打印前20行（兜底）
        try:
            text = data.decode('utf-8', errors='ignore')
            lines = text.splitlines()
            print('=== header lines (fallback) ===')
            for i, L in enumerate(lines[:40]):
                print(i+1, L)
            return
        except:
            print('无法读取 header（文件可能非常小或非标准）')
            return
    header = data[:idx].decode('utf-8', errors='ignore')
    print('=== pcd header ===')
    print(header)
    # 解析 FIELDS 行
    for L in header.splitlines():
        if L.startswith('FIELDS') or L.startswith('fields'):
            print('FIELDS line:', L)
            break

if __name__ == '__main__':
    pcd_path = r'E:\nuscenes\raw\samples\RADAR_FRONT\n015-2018-07-18-11-07-57+0800__RADAR_FRONT__1531883530440378.pcd'  # 替换成上一步打印出的 pcd 路径
    read_pcd_header(pcd_path)