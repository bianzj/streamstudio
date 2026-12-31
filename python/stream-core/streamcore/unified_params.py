"""2026-12-08 参数统一：StreamStudio Python 侧共用的缺省值（单一定义）。

用户规则：同一个变量在各模块、各语言里必须用同一个参数值。数值来自统一参数表
（docs/param-audit/canonical.md），与 models/engine/resources/stream/classes.json、
引擎 C++ 回退值和 stream-jax settings/defaults.toml 一致。改这里的值前先改统一表。

Planck 常数的单一定义在 streamcore.radiometry（C1_UM、C2_UM_K，CODATA 2018）。
"""

# Stefan–Boltzmann 常数（CODATA 2018；与 stream-jax defaults.toml common.const.stefan_boltzmann、引擎 physical_constants.h 同值）
STEFAN_BOLTZMANN = 5.670374419e-8

# 叶片宽带热红外发射率回退值：1 − reflTir − transTir，回退 reflTir 0.025、transTir 0（classes.json）
LEAF_EMISSIVITY = 0.975
# 土壤干端发射率（classes.json）
SOIL_EMISSIVITY = 0.955
# 热点参数：知道地类时用地类值；不知道地类时回退 0.2
HOTSPOT = 0.2
# LS4T 混合像元发射率的多次散射因子
SCATTERING_FACTOR = 0.05
# LST 当亮温使用时的代表波长 µm
LST_WAVELENGTH_UM = 10.5
# 大气 CO2 ppm（classes.json atmosphere.co2）
ATMOSPHERE_CO2_PPM = 380.0
# 地表温度产品有效域 K（LST / LSCT / 同化 / 分裂窗 QA）
PRODUCT_TEMPERATURE_RANGE_K = (200.0, 380.0)
# 组分温度输入合理性检查 K
COMPONENT_INPUT_RANGE_K = (150.0, 400.0)
# 土壤体积含水量有效输入为 [0, 1] m³/m³；以下是像元计算限幅，不用于识别单位。
SOIL_MOISTURE_RANGE = (0.05, 0.55)
