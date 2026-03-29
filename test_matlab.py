import matlab
import matlab.engine

# 启动 MATLAB
print("正在启动 MATLAB 引擎...")
eng = matlab.engine.start_matlab()

# 测试计算
result = eng.sqrt(matlab.double([4, 9, 16]))
print("计算结果：", result)

# 关闭
eng.quit()
print("✅ 连接成功！MATLAB 引擎工作正常！")