# LS4T 同步模块：接口与实现说明

这里按源码顺序记录 [同步清单](../python/sync-manifests/ls4t.json) 中的 **103 个 Python 模块、36 个类和 527 个具名函数**，含内部函数与方法。源码由 [同步工具](../tools/sync-ls4t.py) 重写导入并生成，检查时逐字节比较。说明独立放在这里，避免下一次同步把注释覆盖。链接指向当前仓库中的定义，不指向外部源仓库。

## 阅读顺序

| 模块 | 文件数 | 主要职责 |
|---|---:|---|
| [stream-apps](#stream-apps) | 2 | 干旱指数 |
| [stream-core](#stream-core) | 11 | 产品、文件与驱动 |
| [stream-fusion](#stream-fusion) | 4 | 多源融合与合成 |
| [stream-inv](#stream-inv) | 15 | 地表和组分温度反演 |
| [stream-normal](#stream-normal) | 14 | 时空与观测归一化 |
| [stream-sensors](#stream-sensors) | 57 | 卫星观测处理 |

### 最容易混淆的三处

- **温度单位**：[现代辐射接口](../python/stream-core/streamcore/radiometry.py) 显式使用 K；[旧冠层接口](../python/stream-inv/streaminv/rt/physicsF.py#L15) 将低于 100 的值当作摄氏度，且可能改写输入数组。
- **角度核**：[VinLiDense 与 VinLiSparse](../python/stream-normal/streamnormal/kernel.py#L335) 的首项实际是 Vin，不是旧说明中所写的 Ross。下表按函数体标注。
- **数据层级**：拼接观测后反演，与逐景反演后拼接产品是两个入口。两者的运算顺序不同，不应直接视为数值等价。

本表以当前实现为准，不代表全部目标与历史清单的摘要一致。版本更新时应同时核对定义位置、参数和行为。

## stream-apps

### [`__init__.py`](../python/stream-apps/streamapps/__init__.py)

应用产品包入口。

### [`tvdi.py`](../python/stream-apps/streamapps/tvdi.py)

以温度和植被指数计算干旱指数 TVDI。

| 定义 | 行为与约束 |
|---|---|
| [`tvdi`](../python/stream-apps/streamapps/tvdi.py#L25) | 以干湿边间距归一化温度；有效结果截到 [0, 1]，干边不高于湿边时返回 NaN。 |
| [`tvdi_years`](../python/stream-apps/streamapps/tvdi.py#L43) | 按年份手工计算 TVDI，不调用其他 L4 应用。 |


## stream-core

### [`data.py`](../python/stream-core/streamcore/data.py)

组织温度产品的 NPZ 存储结构。

| 定义 | 行为与约束 |
|---|---|
| [`write_product`](../python/stream-core/streamcore/data.py#L16) | 先校验产品，再用同目录临时文件替换目标，失败时清理临时文件。 |
| [`read_product`](../python/stream-core/streamcore/data.py#L39) | 禁用 pickle，复制所需数组并校验重建后的温度产品。 |

### [`dates.py`](../python/stream-core/streamcore/dates.py)

在日期和年积日间转换，供 SLSTR 案例使用。

| 定义 | 行为与约束 |
|---|---|
| [`date2DOY`](../python/stream-core/streamcore/dates.py#L10) | 由日期求年积日。 |
| [`doy2date`](../python/stream-core/streamcore/dates.py#L50) | 由年份和年积日恢复日历日期。 |

### [`files.py`](../python/stream-core/streamcore/files.py)

案例批处理的路径检索、数组读写和解压工具。

| 定义 | 行为与约束 |
|---|---|
| [`read_npz_payload`](../python/stream-core/streamcore/files.py#L12) | 将归档内的数组复制到内存，返回值不依赖已关闭的文件。 |
| [`write_npz_atomic`](../python/stream-core/streamcore/files.py#L17) | 在目标目录写压缩归档，成功后一次替换原文件。 |
| [`search_dir`](../python/stream-core/streamcore/files.py#L48) | 按标识列表筛选目录；即使只有一个标识也用列表传入。 |
| [`search_file_rej`](../python/stream-core/streamcore/files.py#L82) | 按多个必含标识与单个排除标识筛选文件。 |
| [`search_dir_rej`](../python/stream-core/streamcore/files.py#L121) | 按多个必含标识与单个排除标识筛选目录。 |
| [`read_txt_array`](../python/stream-core/streamcore/files.py#L160) | 跳过指定行数后按给定列数把文本解析为数组。 |
| [`read_image_gdal`](../python/stream-core/streamcore/files.py#L181) | 使用 GDAL 读取栅格，按调用选项整理数组。 |
| [`read_image_dataset_gdal`](../python/stream-core/streamcore/files.py#L200) | 读取影像时同时返回 GDAL 数据集，以保留空间参考等信息。 |
| [`getDatafromNc`](../python/stream-core/streamcore/files.py#L219) | 从指定的 NetCDF 文件提取命名变量。 |
| [`write_image_gdal`](../python/stream-core/streamcore/files.py#L242) | 通过 GDAL 将输入数组写为 TIFF 栅格。 |
| [`read_h5py_item`](../python/stream-core/streamcore/files.py#L278) | 打开 HDF5 并读取指定名称的数据集。 |
| [`mkdir_if_not_exist`](../python/stream-core/streamcore/files.py#L288) | 仅在目录不存在时创建它。 |
| [`unzip_file`](../python/stream-core/streamcore/files.py#L309) | 将 ZIP 中的文件解压至给定位置。 |
| [`search_file`](../python/stream-core/streamcore/files.py#L324) | 按标识列表匹配文件，单个标识同样按列表传入。 |
| [`read_txt_str`](../python/stream-core/streamcore/files.py#L360) | 按指定解析规则将文本拆分为行和列。 |
| [`read_image_Nc`](../python/stream-core/streamcore/files.py#L390) | 读取 NetCDF 顶层变量；ifscale 为零时关闭自动掩膜与缩放。 |
| [`write_h5py_item`](../python/stream-core/streamcore/files.py#L405) | 写入单个 HDF5 数据集；允许覆盖时先删除同名数据集。 |
| [`write_h5py_file`](../python/stream-core/streamcore/files.py#L425) | 按名称、数组和数据类型列表批量写入 HDF5，压缩选项只用于非标量数据。 |
| [`read_h5py_items`](../python/stream-core/streamcore/files.py#L453) | 按给定名称列表批量读取 HDF5 数据集。 |
| [`un_gz`](../python/stream-core/streamcore/files.py#L475) | 解压单个 GZip 文件。 |

### [`metrics.py`](../python/stream-core/streamcore/metrics.py)

AATSR 的配对观测偏差、均方根误差与相关性。

| 定义 | 行为与约束 |
|---|---|
| [`cal_rmse_r2`](../python/stream-core/streamcore/metrics.py#L11) | 仅统计绝对差小于阈值的样本；第三项是相关矩阵第二行逐项平方，并非标量。 |

### [`parameters.py`](../python/stream-core/streamcore/parameters.py)

检查案例执行参数。

| 定义 | 行为与约束 |
|---|---|
| [`require_parameters`](../python/stream-core/streamcore/parameters.py#L4) | 检查案例运行时必须显式传入的参数，缺失时列出参数名。 |

### [`product.py`](../python/stream-core/streamcore/product.py)

定义产品级别、UTC 时段、网格、质量和不确定度契约。

| 定义 | 行为与约束 |
|---|---|
| [`ProductLevel`](../python/stream-core/streamcore/product.py#L12) | 以稳定字符串标识从观测到应用的处理阶段。 |
| [`ProductMetadata`](../python/stream-core/streamcore/product.py#L21) | 描述产品的来源、处理版本、空间网格与覆盖时段。 |
| [`ProductMetadata.__post_init__`](../python/stream-core/streamcore/product.py#L36) | 校验必需标识及 UTC 时间顺序；L3N 还须声明归一化配置。 |
| [`ProductMetadata.to_dict`](../python/stream-core/streamcore/product.py#L50) | 将枚举和来源元组转换为 JSON 兼容的字符串和列表。 |
| [`ProductMetadata.from_dict`](../python/stream-core/streamcore/product.py#L56) | 从副本恢复产品级别枚举与来源元组，不修改调用方字典。 |
| [`TemperatureProduct`](../python/stream-core/streamcore/product.py#L64) | 把同一网格的变量、质量标志与不确定度绑定到产品元数据。 |
| [`TemperatureProduct.validate`](../python/stream-core/streamcore/product.py#L71) | 核对变量与质量层尺寸，并拒绝非正的有限不确定度。 |
| [`product_filename`](../python/stream-core/streamcore/product.py#L97) | 按时间、传感器、网格和版本生成产品名，不决定目录布局。 |
| [`product_filename.stamp`](../python/stream-core/streamcore/product.py#L100) | 将 ISO 时间压缩为文件名中的秒级时间戳。 |
| [`product_filename.slug`](../python/stream-core/streamcore/product.py#L104) | 统一转大写，将不适合标识符的连续字符折成连字符。 |

### [`quality.py`](../python/stream-core/streamcore/quality.py)

各级产品共用的 16 位质量掩膜。

| 定义 | 行为与约束 |
|---|---|
| [`QualityFlag`](../python/stream-core/streamcore/quality.py#L10) | 各位可叠加表示不同质量问题；零表示没有标记。 |
| [`new_flags`](../python/stream-core/streamcore/quality.py#L34) | 按产品形状创建初始全良好的 16 位质量层。 |
| [`set_flag`](../python/stream-core/streamcore/quality.py#L38) | 原地追加掩膜选中的标志位，保留已有质量信息。 |
| [`usable`](../python/stream-core/streamcore/quality.py#L42) | 只有未命中任何拒绝位的像元才可用。 |

### [`radiometry.py`](../python/stream-core/streamcore/radiometry.py)

温度单位解码与普朗克正逆变换。

| 定义 | 行为与约束 |
|---|---|
| [`planck_radiance`](../python/stream-core/streamcore/radiometry.py#L17) | 由微米波长和开尔文温度计算黑体谱辐亮度；非正温度置 NaN。 |
| [`inverse_planck`](../python/stream-core/streamcore/radiometry.py#L29) | 按给定微米波长从谱辐亮度反算亮温（K），非正辐亮度置 NaN。 |
| [`decode_temperature`](../python/stream-core/streamcore/radiometry.py#L41) | 按存储单位解码为 K；这是单位转换，不是 L3N 归一化。 |
| [`planck`](../python/stream-core/streamcore/radiometry.py#L81) | 以给定波长将温度按普朗克关系转换为辐亮度。 |
| [`inv_planck`](../python/stream-core/streamcore/radiometry.py#L104) | 用逆普朗克关系从辐亮度求对应波长的亮温。 |

### [`raster.py`](../python/stream-core/streamcore/raster.py)

GeoTIFF 命名波段读写、坐标参考和 VRT 辅助工具。

| 定义 | 行为与约束 |
|---|---|
| [`_gdal`](../python/stream-core/streamcore/raster.py#L13) | 延迟导入 GDAL 并启用异常，避免纯数组路径依赖栅格库。 |
| [`metadata`](../python/stream-core/streamcore/raster.py#L22) | 分别写入协议标识和按键排序的 JSON 元数据。 |
| [`write_raster`](../python/stream-core/streamcore/raster.py#L29) | 以命名波段写 GeoTIFF，完成后再替换目标文件。 |
| [`read_raster`](../python/stream-core/streamcore/raster.py#L93) | 按波段名还原字段数组，并单独返回数据集元数据。 |
| [`write_temperature_product`](../python/stream-core/streamcore/raster.py#L116) | 校验温度产品后将变量写成 GeoTIFF 命名波段。 |
| [`read_temperature_product`](../python/stream-core/streamcore/raster.py#L149) | 从命名波段和元数据还原温度产品。 |
| [`getSRSPair`](../python/stream-core/streamcore/raster.py#L192) | 获得给定数据的投影参考系和地理参考系。 |
| [`writevrt_nadir`](../python/stream-core/streamcore/raster.py#L204) | 采用近天底视场的固定尺寸参数 1500、1200 生成定位 VRT。 |
| [`writevrt_obliq`](../python/stream-core/streamcore/raster.py#L209) | 采用斜视视场的固定尺寸参数 900、1200 生成定位 VRT。 |
| [`write_vrt`](../python/stream-core/streamcore/raster.py#L214) | 为 GDAL 虚拟栅格写出数据源与定位信息。 |

### [`stream_era5.py`](../python/stream-core/streamcore/stream_era5.py)

将 ERA5 月度 NetCDF 按天转换为 STREAM 驱动。

| 定义 | 行为与约束 |
|---|---|
| [`forcing_day`](../python/stream-core/streamcore/stream_era5.py#L29) | 以年份和三位年积日组织逐日驱动目录。 |
| [`_variable`](../python/stream-core/streamcore/stream_era5.py#L33) | 提取指定气象变量，掩膜值填 NaN 后转为单精度。 |
| [`_orient`](../python/stream-core/streamcore/stream_era5.py#L42) | 将 0–360° 网格沿末轴平移半圈；已按 −180–180° 排列则不动。 |
| [`_write_h5`](../python/stream-core/streamcore/stream_era5.py#L52) | 按统一经度顺序将单精度数组写入压缩的 HDF5 data 数据集。 |
| [`_validate_month`](../python/stream-core/streamcore/stream_era5.py#L59) | 核对瞬时量与累计量的月内时次和网格，返回高、宽。 |
| [`_write_day`](../python/stream-core/streamcore/stream_era5.py#L85) | 在暂存目录中组装当日驱动，完成后改名发布；不覆盖已有日期。 |
| [`extract_month`](../python/stream-core/streamcore/stream_era5.py#L116) | 读取整月 NetCDF，兼容瞬时量和累计量分文件存储。 |
| [`check_day`](../python/stream-core/streamcore/stream_era5.py#L140) | 仅检查指定日驱动是否缺失或损坏，返回异常文件名，不修改输出。 |

### [`stream_exchange.py`](../python/stream-core/streamcore/stream_exchange.py)

为 STREAM 导出四组分温度分析及依赖。

| 定义 | 行为与约束 |
|---|---|
| [`export_component_map_for_stream`](../python/stream-core/streamcore/stream_exchange.py#L10) | 只导出真实四组分分析，不用二、三组分结果伪造缺失分量。 |
| [`export_component_map_for_stream.write`](../python/stream-core/streamcore/stream_exchange.py#L39) | 沿用参考网格的变换和投影，按顺序写入多个带说明的波段。 |


## stream-fusion

### [`composite/__init__.py`](../python/stream-fusion/streamfusion/composite/__init__.py)

时间合成算法包入口。

### [`composite/monthly_paired.py`](../python/stream-fusion/streamfusion/composite/monthly_paired.py)

逐月配对合成 LST 与二组分温度。

| 定义 | 行为与约束 |
|---|---|
| [`collect_month`](../python/stream-fusion/streamfusion/composite/monthly_paired.py#L38) | 配对同一月内可同时参与合成的 LST 与 LSCT2 文件。 |
| [`monthly_paired`](../python/stream-fusion/streamfusion/composite/monthly_paired.py#L58) | 仅对 LST、土壤温度和植被温度都有效的日拼图样本计算月均值。 |
| [`write_monthly_paired`](../python/stream-fusion/streamfusion/composite/monthly_paired.py#L116) | 按年份、年月、标签和视角命名，并写出月配对栅格。 |

### [`composite/temporal.py`](../python/stream-fusion/streamfusion/composite/temporal.py)

将时间序列合成为 L3C 产品。

| 定义 | 行为与约束 |
|---|---|
| [`CompositeResult`](../python/stream-fusion/streamfusion/composite/temporal.py#L26) | 合成温度与不确定度均以 K 表示，同时保留逐像元质量位和观测次数。 |
| [`temporal_composite`](../python/stream-fusion/streamfusion/composite/temporal.py#L34) | 沿首轴时间维将一组 L3N 场合成为一个 L3C 产品。 |
| [`composite_years`](../python/stream-fusion/streamfusion/composite/temporal.py#L64) | 对已由调用方按年分组的 NPZ 序列执行时间合成。 |

### [`fusion.py`](../python/stream-fusion/streamfusion/fusion.py)

融合归一化配置相容的多传感器 L3N 温度场。

| 定义 | 行为与约束 |
|---|---|
| [`NormalizedField`](../python/stream-fusion/streamfusion/fusion.py#L26) | 表示某一传感器已按指定配置归一化的温度场。 |
| [`FusionResult`](../python/stream-fusion/streamfusion/fusion.py#L37) | 返回融合温度、不确定度、质量、参与数量和共同的归一化配置。 |
| [`fuse_l3n`](../python/stream-fusion/streamfusion/fusion.py#L46) | 同一传感器只接收一个场；核对配置和形状后按创新阈值与最少传感器数筛选。 |
| [`fusion_years`](../python/stream-fusion/streamfusion/fusion.py#L110) | 按相同年份和相对文件名融合多个已归一化传感器目录。 |


## stream-inv

### [`calibration.py`](../python/stream-inv/streaminv/calibration.py)

旧版分裂窗系数转换与业务系数存取。

| 定义 | 行为与约束 |
|---|---|
| [`legacy_split_window_model`](../python/stream-inv/streaminv/calibration.py#L16) | 将视天顶角优先排列的旧 AATSR 或 SLSTR 文本系数表转为统一模型。 |
| [`save_split_window_model`](../python/stream-inv/streaminv/calibration.py#L42) | 将标定网格、系数和模型信息写至临时文件，完成后替换目标。 |
| [`load_split_window_model`](../python/stream-inv/streaminv/calibration.py#L74) | 从禁用 pickle 的 NPZ 归档载入带版本的业务系数。 |

### [`component_map.py`](../python/stream-inv/streaminv/component_map.py)

有界组分温度最大后验估计与协方差诊断。

| 定义 | 行为与约束 |
|---|---|
| [`ComponentMapResult`](../python/stream-inv/streaminv/component_map.py#L17) | 保留组分温度、后验协方差和输入来源，供判断反演可信度。 |
| [`_cholesky`](../python/stream-inv/streaminv/component_map.py#L38) | 只分解有限、对称且正定的协方差矩阵，不对病态输入静默加扰动。 |
| [`_source_ids`](../python/stream-inv/streaminv/component_map.py#L48) | 校验来源标识序列并去重，避免把一个字符串拆成单字符来源。 |
| [`retrieve_components_map`](../python/stream-inv/streaminv/component_map.py#L57) | 沿前导空间维逐点求解温度域最大后验估计。 |
| [`retrieve_components_map.residual`](../python/stream-inv/streaminv/component_map.py#L139) | 拼接白化后的观测辐亮度残差与温度先验残差。 |
| [`retrieve_components_map.jacobian`](../python/stream-inv/streaminv/component_map.py#L143) | 按普朗克曲线斜率将观测设计矩阵转为温度导数，再附加先验项。 |

### [`fitting.py`](../python/stream-inv/streaminv/fitting.py)

AATSR 案例线性回归辅助函数。

| 定义 | 行为与约束 |
|---|---|
| [`fitting_unknown_linear_ls`](../python/stream-inv/streaminv/fitting.py#L12) | 根据多列自变量与目标样本求解线性回归系数。 |
| [`fitting_unknown_linear_sklearn`](../python/stream-inv/streaminv/fitting.py#L23) | 用 scikit-learn 线性回归估计输入变量系数。 |

### [`lsct.py`](../python/stream-inv/streaminv/lsct.py)

按多角度辐亮度反演组分温度。

| 定义 | 行为与约束 |
|---|---|
| [`ComponentRetrievalResult`](../python/stream-inv/streaminv/lsct.py#L18) | 同时保留各组分的温度、辐亮度和求解质量信息。 |
| [`retrieve_components`](../python/stream-inv/streaminv/lsct.py#L27) | 逐像元求解组分辐亮度与观测之间的加权线性系统。 |
| [`retrieve_components_window`](../python/stream-inv/streaminv/lsct.py#L116) | 当视角少于待求组分时，联合窗口内观测约束反演。 |
| [`sample_hom_Emis`](../python/stream-inv/streaminv/lsct.py#L202) | 调用均匀冠层模型求发射率权重；会原地翻转相对方位角等于 180° 的视天顶角符号。 |
| [`sample_hom_Emis2`](../python/stream-inv/streaminv/lsct.py#L215) | 兼容旧入口，实际也调用 Hom.run_emis，并执行相同的角度符号变换。 |
| [`cal_rad_from_lst`](../python/stream-inv/streaminv/lsct.py#L228) | 根据温度与有效发射率计算辐亮度。 |
| [`cal_fvc_from_lai`](../python/stream-inv/streaminv/lsct.py#L248) | 按观测方向与叶面积指数估计植被覆盖度，并限制在 [0, 1]。 |
| [`cal_effective_emissivity_hom`](../python/stream-inv/streaminv/lsct.py#L258) | 计算均匀冠层多角度有效发射率，支持单点和区域输入。 |
| [`cal_rad_from_lst_fvc`](../python/stream-inv/streaminv/lsct.py#L341) | 使用外部植被覆盖度代替 LAI 推算的覆盖度，再由温度求辐亮度。 |
| [`cal_psoil_hom`](../python/stream-inv/streaminv/lsct.py#L359) | 估算均匀冠层中光照土壤面积占全部土壤的比例。 |
| [`constraint_func_Nangle_2component`](../python/stream-inv/streaminv/lsct.py#L378) | 为土壤和植被组分生成温差限制。 |
| [`constraint_func_Nangle_3component`](../python/stream-inv/streaminv/lsct.py#L403) | 分别约束阳土与阴土、阴土与植被的温差。 |
| [`set_weights`](../python/stream-inv/streaminv/lsct.py#L433) | 按到窗口中心的欧氏距离给权，中心为 1，向外按双二次函数衰减。 |
| [`set_x0_bnds_Nangle_Mcomponent`](../python/stream-inv/streaminv/lsct.py#L447) | 从观测温度构造日间多组分求解初值及边界。 |
| [`set_x0_bnds_Nangle_Mcomponent_night`](../python/stream-inv/streaminv/lsct.py#L476) | 为夜间多组分求解构造初值与边界。 |
| [`fitting_Nangle_Mcomponent_point`](../python/stream-inv/streaminv/lsct.py#L505) | 利用多角度权重和辐亮度求解单点组分，默认使用岭回归。 |
| [`fitting_Nangle_Mcomponent_window_quadratic`](../python/stream-inv/streaminv/lsct.py#L529) | 在局部窗口建立二次空间分布模型，联合有效样本估计组分。 |

### [`lsct_window.py`](../python/stream-inv/streaminv/lsct_window.py)

在局部窗口内联合反演二或三组分温度。

| 定义 | 行为与约束 |
|---|---|
| [`planck`](../python/stream-inv/streaminv/lsct_window.py#L16) | 以给定波长将温度按普朗克关系转换为辐亮度。 |
| [`inv_planck`](../python/stream-inv/streaminv/lsct_window.py#L35) | 用逆普朗克关系从辐亮度求对应波长的亮温。 |
| [`constraint_func_Nangle_2component`](../python/stream-inv/streaminv/lsct_window.py#L49) | 为土壤和植被组分生成温差限制。 |
| [`constraint_func_Nangle_3component`](../python/stream-inv/streaminv/lsct_window.py#L74) | 分别约束阳土与阴土、阴土与植被的温差。 |
| [`set_weights`](../python/stream-inv/streaminv/lsct_window.py#L104) | 按窗口中心距离构建双二次权重，中心样本权重为 1。 |
| [`set_x0_bnds_Nangle_Mcomponent`](../python/stream-inv/streaminv/lsct_window.py#L118) | 从观测温度构造多组分求解初值及边界。 |
| [`fitting_unknown_nonlinear_min`](../python/stream-inv/streaminv/lsct_window.py#L145) | 非线性反演/回归，基于minimize函数，能给初值，也能给边界条件。 |
| [`fitting_Nangle_Mcomponent_window`](../python/stream-inv/streaminv/lsct_window.py#L177) | 结合窗口权重与多角度观测求解局部组分辐亮度。 |
| [`fitting_Nangle_Mcomponent_window.objective_func`](../python/stream-inv/streaminv/lsct_window.py#L217) | 返回各观测权重乘辐亮度残差平方后的总和。 |
| [`inv_lsct2_window`](../python/stream-inv/streaminv/lsct_window.py#L233) | 在观测数足够且窗口完整的位置求二组分辐亮度，再反算温度。 |
| [`inv_lsct3_window`](../python/stream-inv/streaminv/lsct_window.py#L264) | 在完整滑窗内估计三组分辐亮度，并按给定波长还原为温度。 |

### [`lst.py`](../python/stream-inv/streaminv/lst.py)

广义分裂窗反演及其共享双通道输入。

| 定义 | 行为与约束 |
|---|---|
| [`SplitWindowResult`](../python/stream-inv/streaminv/lst.py#L18) | 将逐像元开尔文温度与对应的质量位一同返回。 |
| [`SplitWindowModel`](../python/stream-inv/streaminv/lst.py#L24) | 以视天顶角节点和水汽区间索引广义分裂窗系数。 |
| [`SplitWindowModel.__post_init__`](../python/stream-inv/streaminv/lst.py#L31) | 要求角度与水汽节点有限且严格递增，每个角度和水汽区间对应八个系数。 |
| [`SplitWindowModel.retrieve`](../python/stream-inv/streaminv/lst.py#L47) | 广播双通道亮温、发射率、水汽和观测角，反演地表温度并记录异常像元。 |
| [`vegetation_fraction_from_lai`](../python/stream-inv/streaminv/lst.py#L129) | 将叶面积指数转换为指定观测方向的植被覆盖比例。 |
| [`effective_emissivity`](../python/stream-inv/streaminv/lst.py#L147) | 计算分裂窗所需的土壤与植被混合像元发射率。 |
| [`DualChannelObservation`](../python/stream-inv/streaminv/lst.py#L175) | 共享的双通道亮温、几何与反演辅助量输入契约。 |
| [`retrieve_dual_channel_lst`](../python/stream-inv/streaminv/lst.py#L191) | 仅执行共享分裂窗物理计算，不负责文件遍历。 |

### [`rt/__init__.py`](../python/stream-inv/streaminv/rt/__init__.py)

均匀冠层热红外辐射传输包入口。

### [`rt/emissivity.py`](../python/stream-inv/streaminv/rt/emissivity.py)

组分直达和解析多次散射发射率。

| 定义 | 行为与约束 |
|---|---|
| [`emissivity_direct`](../python/stream-inv/streaminv/rt/emissivity.py#L6) | 将组分占比乘以发射率，返回各组分贡献与沿首轴的合计。 |
| [`emissivity_scatter_analytical`](../python/stream-inv/streaminv/rt/emissivity.py#L15) | 把解析多次散射贡献分配到阳叶、阴叶两项，两项土壤权重补零。 |

### [`rt/gap.py`](../python/stream-inv/streaminv/rt/gap.py)

均匀冠层方向与半球间隙概率。

| 定义 | 行为与约束 |
|---|---|
| [`gap_probability_hom_analytical`](../python/stream-inv/streaminv/rt/gap.py#L10) | 计算均质场景的透过率。 |
| [`gap_probability_hom_hemisphere_analytical`](../python/stream-inv/streaminv/rt/gap.py#L23) | 均质场景的半球平均透过率，一种参数化估算方案。 |

### [`rt/hom.py`](../python/stream-inv/streaminv/rt/hom.py)

均匀冠层四组分场景的方向辐射。

| 定义 | 行为与约束 |
|---|---|
| [`component_emissivities`](../python/stream-inv/streaminv/rt/hom.py#L18) | 以首轴排列四项系数，顺序为阳土、阴土、阳叶、阴叶。 |
| [`Hom`](../python/stream-inv/streaminv/rt/hom.py#L36) | 以阳照和阴影下的土壤、叶片为四个辐射源，描述均匀冠层的方向辐射。 |
| [`Hom.set_structure`](../python/stream-inv/streaminv/rt/hom.py#L63) | 设置叶面积指数和热点参数，供后续几何权重计算。 |
| [`Hom.set_thermal`](../python/stream-inv/streaminv/rt/hom.py#L67) | 分别保存四个组分温度为数组，暂不混合。 |
| [`Hom.set_optical`](../python/stream-inv/streaminv/rt/hom.py#L73) | 设置代表波长以及土壤、叶片发射率。 |
| [`Hom.set_angle`](../python/stream-inv/streaminv/rt/hom.py#L79) | 将观测和太阳角度广播到同一形状，并记录角度组合总数。 |
| [`Hom.run_emis`](../python/stream-inv/streaminv/rt/hom.py#L85) | 仅计算方向组分发射率权重，不使用温度场。 |
| [`Hom.run`](../python/stream-inv/streaminv/rt/hom.py#L90) | 先将四路温度转为辐亮度再加权；仅当 ifradiance 为 1 时直接返回辐亮度。 |

### [`rt/hotspot.py`](../python/stream-inv/streaminv/rt/hotspot.py)

双向热点几何及阳照份额。

| 定义 | 行为与约束 |
|---|---|
| [`_angular_separation_squared`](../python/stream-inv/streaminv/rt/hotspot.py#L10) | 以非负形式计算热点模型所需的切平面角距平方。 |
| [`hotspot_layer`](../python/stream-inv/streaminv/rt/hotspot.py#L18) | 热点函数，用于土壤热点计算。 |
| [`hotspot_analytical`](../python/stream-inv/streaminv/rt/hotspot.py#L58) | 多层植被热点的累计策略，假设为上下两层，上层可视假设全部被光照，下层可视认为层间独立。 |
| [`hotspot_vegetation_volume`](../python/stream-inv/streaminv/rt/hotspot.py#L153) | 计算均匀冠层阳照叶片的体积项，支持逐像元广播。 |

### [`rt/physicsF.py`](../python/stream-inv/streaminv/rt/physicsF.py)

兼容旧温度输入约定的普朗克正逆变换。

| 定义 | 行为与约束 |
|---|---|
| [`planck`](../python/stream-inv/streaminv/rt/physicsF.py#L15) | 旧接口将低于 100 的温度视作摄氏度；传入数组时会原地换算后再求辐亮度。 |
| [`inv_planck`](../python/stream-inv/streaminv/rt/physicsF.py#L30) | 按正向公式相同的辐亮度尺度与微米波长反算开尔文温度。 |

### [`rt/proportion.py`](../python/stream-inv/streaminv/rt/proportion.py)

有界的阳照、阴影土壤与叶片份额。

| 定义 | 行为与约束 |
|---|---|
| [`proportion_bidirectional_hom_one`](../python/stream-inv/streaminv/rt/proportion.py#L7) | 用间隙率与热点概率拆出阳土、阴土、阳叶、阴叶，阳照份额不超过各自总量。 |

### [`rt/radiance.py`](../python/stream-inv/streaminv/rt/radiance.py)

沿组分轴加权合成辐亮度。

| 定义 | 行为与约束 |
|---|---|
| [`radiance_direct`](../python/stream-inv/streaminv/rt/radiance.py#L5) | 广播权重和辐亮度，仅沿首轴的组分维求和，保留像元形状。 |
| [`radiance_scatter`](../python/stream-inv/streaminv/rt/radiance.py#L17) | 散射贡献已编码在系数中，沿用直达项的组分加权规则。 |

### [`rt/scatter.py`](../python/stream-inv/streaminv/rt/scatter.py)

区分阳照和阴影的解析多次散射项。

| 定义 | 行为与约束 |
|---|---|
| [`multiple_scattering_analytical_sunlit`](../python/stream-inv/streaminv/rt/scatter.py#L6) | 参数化的方案计算多次散射,区分光照和阴影。 |


## stream-normal

### [`__init__.py`](../python/stream-normal/streamnormal/__init__.py)

按物理用途划分的 L3N 归一化接口。

### [`_fit.py`](../python/stream-normal/streamnormal/_fit.py)

检查秩和自由度的加权最小二乘。

| 定义 | 行为与约束 |
|---|---|
| [`fit_linear`](../python/stream-normal/streamnormal/_fit.py#L7) | 只有加权设计矩阵可辨识、且有剩余自由度时才返回线性拟合。 |

### [`_validation.py`](../python/stream-normal/streamnormal/_validation.py)

数组与栅格共用的质量位校验。

| 定义 | 行为与约束 |
|---|---|
| [`quality_flags`](../python/stream-normal/streamnormal/_validation.py#L7) | 在类型转换前检查质量位，避免缺失、小数和越界值被误判为良好。 |

### [`angle.py`](../python/stream-normal/streamnormal/angle.py)

方向温度校正与配对系数拟合。

| 定义 | 行为与约束 |
|---|---|
| [`angular_basis`](../python/stream-normal/streamnormal/angle.py#L28) | 将三种角度广播后构造方向基，末轴为各基函数，无效角度对应 NaN。 |
| [`normalize_directional`](../python/stream-normal/streamnormal/angle.py#L48) | 用标定核将观测温度调整到指定参考几何。 |
| [`DirectionalFit`](../python/stream-normal/streamnormal/angle.py#L84) | 汇集方向模型系数、拟合均方根误差与训练样本数。 |
| [`fit_directional_coefficients`](../python/stream-normal/streamnormal/angle.py#L91) | 使用同一时刻配对的观测和参考值标定三项方向核。 |
| [`angle_normalize_years`](../python/stream-normal/streamnormal/angle.py#L119) | 按年份手工执行角度归一化，不调用时间或空间归一化。 |

### [`annual.py`](../python/stream-normal/streamnormal/annual.py)

用一阶或二阶谐波拟合年温度周期。

| 定义 | 行为与约束 |
|---|---|
| [`annual_phase`](../python/stream-normal/streamnormal/annual.py#L21) | 将日期或从 1 开始的年积日映射到 [0, 1)，无效日期记为 NaN。 |
| [`_annual_design`](../python/stream-normal/streamnormal/annual.py#L66) | 以常数列开头，按谐波阶次依次加入余弦列和正弦列。 |
| [`ATCFit`](../python/stream-normal/streamnormal/annual.py#L73) | 保存年周期谐波系数和拟合诊断，支持按日期预测。 |
| [`ATCFit.mean_k`](../python/stream-normal/streamnormal/annual.py#L81) | 设计矩阵首列恒为 1，对应系数即年周期基线温度。 |
| [`ATCFit.amplitudes_k`](../python/stream-normal/streamnormal/annual.py#L85) | 成对合成每阶余弦和正弦系数，得到非负温度振幅。 |
| [`ATCFit.peak_days`](../python/stream-normal/streamnormal/annual.py#L89) | 给出各阶谐波自己的首次峰值日期，不代表合成曲线的峰值。 |
| [`ATCFit.predict`](../python/stream-normal/streamnormal/annual.py#L100) | 将日期或年积日映射到周期相位，再用拟合的谐波系数求温度。 |
| [`ATCFit.normalize`](../python/stream-normal/streamnormal/annual.py#L104) | 调整季节背景并保留观测距平，原缺测值仍为 NaN。 |
| [`fit_annual_cycle`](../python/stream-normal/streamnormal/annual.py#L115) | 对单点或单像元、太阳时和几何可比的样本拟合年周期。 |

### [`downscale.py`](../python/stream-normal/streamnormal/downscale.py)

利用辅助变量细化温度并保持粗网格均值。

| 定义 | 行为与约束 |
|---|---|
| [`DownscaleResult`](../python/stream-normal/streamnormal/downscale.py#L17) | 细网格温度和质量层之外，还保留粗网格覆盖率、残差与训练诊断。 |
| [`tsharp_cover_fraction`](../python/stream-normal/streamnormal/downscale.py#L29) | 用 1 − (1 − NDVI)^0.625 估算植被覆盖度。 |
| [`downscale_temperature`](../python/stream-normal/streamnormal/downscale.py#L43) | 以粗网格内预测变量均值拟合，在细网格预测后恢复原粗网格均值。 |
| [`downscale_temperature.sum_blocks`](../python/stream-normal/streamnormal/downscale.py#L93) | 将前两维拆成粗网格和块内索引，只对块内两个轴求和。 |
| [`downscale_temperature.expand`](../python/stream-normal/streamnormal/downscale.py#L96) | 在行列方向分别重复粗网格值，使其覆盖所属的细像元。 |
| [`downscale_tsharp`](../python/stream-normal/streamnormal/downscale.py#L144) | 以植被覆盖度作为预测量，返回截距和每单位覆盖度对应的温度斜率。 |

### [`kernel.py`](../python/stream-normal/streamnormal/kernel.py)

历史角度核、日温曲线及各自拟合目标。

| 定义 | 行为与约束 |
|---|---|
| [`kernel_Vin`](../python/stream-normal/streamnormal/kernel.py#L12) | 从视天顶角计算 Vinnikov 发射率方向核。 |
| [`kernel_LiDense`](../python/stream-normal/streamnormal/kernel.py#L22) | 由太阳天顶角、观测天顶角和相对方位角计算 Li 密集几何核。 |
| [`kernel_LiSparse`](../python/stream-normal/streamnormal/kernel.py#L63) | 根据观测与照明几何计算 Li 稀疏几何核。 |
| [`kernel_Solar`](../python/stream-normal/streamnormal/kernel.py#L105) | 由太阳和观测几何计算 Vinnikov 太阳方向项。 |
| [`kernel_RLf`](../python/stream-normal/streamnormal/kernel.py#L129) | 在切平面上计算太阳方向与观测方向的距离，作为热点衰减输入。 |
| [`kernel_LSF_analytical`](../python/stream-normal/streamnormal/kernel.py#L144) | 用视天顶角余弦的二次多项式近似 LSF 核。 |
| [`kernel_LSF`](../python/stream-normal/streamnormal/kernel.py#L156) | 用简化的 Hapke 形式和指数项表达上下层差异。 |
| [`kernel_TLSF`](../python/stream-normal/streamnormal/kernel.py#L169) | 计算可调 w 的简化 LSF，缺省 w 为 0.10。 |
| [`kernel_VLSF`](../python/stream-normal/streamnormal/kernel.py#L182) | 与 TLSF 使用同式，但缺省 w 为 0.15。 |
| [`kernel_Thapke`](../python/stream-normal/streamnormal/kernel.py#L195) | 将视角余弦按 K 缩放后代入含 w 的 Hapke 近似。 |
| [`kernel_RossThick`](../python/stream-normal/streamnormal/kernel.py#L209) | 计算厚冠层体散射核；会原地折转大于 180° 的相对方位角。 |
| [`kernel_RossThin`](../python/stream-normal/streamnormal/kernel.py#L233) | 用薄冠层版本的 Ross 几何表达式计算体散射核。 |
| [`kernel_LSFLiDense`](../python/stream-normal/streamnormal/kernel.py#L257) | 组合 LSF 方向核、LiDense 和常数列。 |
| [`kernel_LSFLiDenseRossThick`](../python/stream-normal/streamnormal/kernel.py#L272) | 组合 LSF、LiDense、RossThick 和常数列，注意返回顺序与拟合系数顺序不同。 |
| [`kernel_LSFLiSparse`](../python/stream-normal/streamnormal/kernel.py#L288) | 组合 LSF 方向核、LiSparse 和常数列。 |
| [`kernel_RossThickLiSparse`](../python/stream-normal/streamnormal/kernel.py#L303) | 返回厚冠层体散射、稀疏几何光学和各向同性三项。 |
| [`kernel_RossThickLiDense`](../python/stream-normal/streamnormal/kernel.py#L319) | 返回厚冠层体散射、密集几何光学和各向同性三项。 |
| [`kernel_VinLiDense`](../python/stream-normal/streamnormal/kernel.py#L335) | 首项实际调用 Vin 而不是 Ross，后接 LiDense 与常数列。 |
| [`kernel_VinLiSparse`](../python/stream-normal/streamnormal/kernel.py#L351) | 首项实际调用 Vin 而不是 Ross，后接 LiSparse 与常数列。 |
| [`kernel_LSFRL`](../python/stream-normal/streamnormal/kernel.py#L367) | 按常数项、LSF 核、热点角距的顺序返回三列。 |
| [`kernel_VinSolar`](../python/stream-normal/streamnormal/kernel.py#L382) | 组合 Vinnikov 观测方向项、太阳项和各向同性项。 |
| [`cost_kernel_VolR`](../python/stream-normal/streamnormal/kernel.py#L397) | 以体散射、指数热点和常数项拟合观测，返回残差平方和。 |
| [`cost_kernel_VolRB`](../python/stream-normal/streamnormal/kernel.py#L409) | 热点项减去参考几何下的指数值，再与体散射及截距共同拟合。 |
| [`cost_kernel_VolRL`](../python/stream-normal/streamnormal/kernel.py#L421) | 将热点差对参考幅度归一化，联合估计两项权重、截距与衰减率。 |
| [`cost_kernel_RL`](../python/stream-normal/streamnormal/kernel.py#L433) | 省略体散射项，仅拟合归一化热点、截距和衰减率。 |
| [`cost_kernel_RL_dif`](../python/stream-normal/streamnormal/kernel.py#L444) | 对差分观测拟合无截距的归一化热点项。 |
| [`cost_kernel_VolRL_ab`](../python/stream-normal/streamnormal/kernel.py#L454) | 固定衰减率 k，拟合体散射、归一化热点和常数项三个系数。 |
| [`cost_kernel_VolR_ab`](../python/stream-normal/streamnormal/kernel.py#L465) | 固定 k，拟合体散射、未归一化指数热点和截距；不使用 fn。 |
| [`cost_kernel_VolR_ab_k`](../python/stream-normal/streamnormal/kernel.py#L476) | 固定 a、b、c，仅评估指数热点衰减率 k 的平方损失。 |
| [`cost_kernel_VolRL_ab_k`](../python/stream-normal/streamnormal/kernel.py#L486) | 保持线性系数不变，只调整归一化热点的衰减率。 |
| [`cost_kernel_VolRLEB`](../python/stream-normal/streamnormal/kernel.py#L496) | 分别用 ref 和 refplus 缩放体散射、归一化热点项，并拟合截距。 |
| [`cost_kernel_VolRLEB_dif`](../python/stream-normal/streamnormal/kernel.py#L508) | 对差分量拟合两个参考量加权的核，不加截距。 |
| [`cost_kernel_RLEB_dif`](../python/stream-normal/streamnormal/kernel.py#L519) | 仅保留 refplus 缩放的归一化热点，拟合幅度和衰减率。 |
| [`cost_kernel_VolRLEB_dif_ab`](../python/stream-normal/streamnormal/kernel.py#L529) | 固定 k，求两个参考量缩放的核对差分观测的平方损失。 |
| [`cost_kernel_VolRLEB_dif_ab_k`](../python/stream-normal/streamnormal/kernel.py#L539) | 固定核权重，按给定参考量评估归一化热点的衰减率。 |
| [`cost_kernel_VolREB_dif`](../python/stream-normal/streamnormal/kernel.py#L548) | 使用未经参考几何校正的指数热点，两个核各乘对应的参考量。 |
| [`cost_kernel_VolR_dif`](../python/stream-normal/streamnormal/kernel.py#L559) | 以体散射和两个几何位置的指数差拟合观测差，不带常数项。 |
| [`cost_kernel_VolREBB_dif`](../python/stream-normal/streamnormal/kernel.py#L570) | 对体散射与指数差分别施加参考量缩放，不除以参考幅度。 |
| [`cost_kernel_VolREB_dif_ab`](../python/stream-normal/streamnormal/kernel.py#L581) | 外部提供 k，只拟合体散射和单个指数热点的加权幅度。 |
| [`cost_kernel_VolREB_dif_ab_k`](../python/stream-normal/streamnormal/kernel.py#L591) | 固定两个幅度，优化未归一化指数热点的 k。 |
| [`cost_kernel_VolRLE_dif`](../python/stream-normal/streamnormal/kernel.py#L600) | 用温度交叉项和辐射加权的归一化指数差拟合第一视角减第二视角的温差。 |
| [`cost_kernel_VolVRLE_dif`](../python/stream-normal/streamnormal/kernel.py#L611) | 在归一化热点差之外，以 ref 缩放两个视角的温度交叉项。 |
| [`cost_kernel_VolRLELSF_dif`](../python/stream-normal/streamnormal/kernel.py#L622) | 在体散射与归一化热点差之外，加入按 ref 缩放的 LSF 交叉项。 |
| [`cost_kernel_VolRE_dif`](../python/stream-normal/streamnormal/kernel.py#L634) | 直接使用两视角指数差，不用 fn 做参考归一化。 |
| [`cost_kernel_VolRE_dif_ab`](../python/stream-normal/streamnormal/kernel.py#L645) | 把衰减率固定为 1，只拟合交叉项和指数差的两个权重。 |
| [`cost_kernel_VolRE_dif_ab_k`](../python/stream-normal/streamnormal/kernel.py#L656) | 由调用方提供 k，优化变量仅为两个线性权重。 |
| [`cost_kernel_VolRLE_dif_ab`](../python/stream-normal/streamnormal/kernel.py#L666) | 衰减率固定为 1，用归一化指数差拟合辐射贡献。 |
| [`cost_kernel_VolRLE_dif_ab_k`](../python/stream-normal/streamnormal/kernel.py#L677) | 按给定 k 计算归一化热点差，对两个线性权重返回平方损失。 |
| [`cost_kernel_VolRE_dif_k`](../python/stream-normal/streamnormal/kernel.py#L688) | 两项权重给定，仅以 k 控制两视角的未归一化指数差。 |
| [`cost_kernel_RossR_dif_k`](../python/stream-normal/streamnormal/kernel.py#L697) | 按第二视角减第一视角的顺序计算 Ross 核差和热点差，拟合 k。 |
| [`cost_kernel_RossRL_dif_k`](../python/stream-normal/streamnormal/kernel.py#L706) | 对 Ross 核差叠加参考幅度归一化的热点差；温差方向为第二减第一。 |
| [`cost_kernel_VolRLE_dif_k`](../python/stream-normal/streamnormal/kernel.py#L715) | 线性系数给定，以两视角温差约束归一化热点衰减率。 |
| [`cost_kernel_VolVRE_dif`](../python/stream-normal/streamnormal/kernel.py#L724) | 分别用 ref 和 rad 缩放温度交叉项与未归一化热点差。 |
| [`cost_kernel_Vin`](../python/stream-normal/streamnormal/kernel.py#L735) | 仅用一个系数将 Vin 温度交叉项拟合到观测温差。 |
| [`cost_kernel_VinV`](../python/stream-normal/streamnormal/kernel.py#L743) | 在单参数 Vin 温度交叉项上乘参考量 ref。 |
| [`cost_kernel_RLE_dif`](../python/stream-normal/streamnormal/kernel.py#L751) | 给定体散射权重，拟合归一化热点差的权重与衰减率。 |
| [`cost_kernel_RLEB2_dif`](../python/stream-normal/streamnormal/kernel.py#L761) | 给定两项权重，仅优化辐射加权、参考归一化的热点衰减率。 |
| [`cost_kernel_RE_dif`](../python/stream-normal/streamnormal/kernel.py#L771) | 固定体散射系数，对未归一化热点差使用绝对残差和而非平方损失。 |
| [`cost_DTC`](../python/stream-normal/streamnormal/kernel.py#L781) | 计算余弦日变化温度与实测温度之间的拟合代价。 |
| [`cost_KDTC_RVT`](../python/stream-normal/streamnormal/kernel.py#L799) | 固定日出与峰值时刻，拟合 vi、bf 加权的两条余弦日变化曲线。 |
| [`cost_KDTC_DVT`](../python/stream-normal/streamnormal/kernel.py#L816) | 在两条加权日变化曲线外加入各向同性项，并联合拟合时间参数。 |
| [`cost_RPV`](../python/stream-normal/streamnormal/kernel.py#L838) | 计算 RPV 对观测的平方损失；会原地调整输入的相对方位角。 |
| [`fitting_kernel_R_min`](../python/stream-normal/streamnormal/kernel.py#L872) | 非线性反演/回归，基于minimize函数，能给初值，也能给边界条件。 |
| [`fitting_kernel_RL_min`](../python/stream-normal/streamnormal/kernel.py#L891) | 非线性反演/回归，基于minimize函数，能给初值，也能给边界条件。 |
| [`model_Vin`](../python/stream-normal/streamnormal/kernel.py#L910) | 将 Vin 角度核作为相对于输入基准值的乘性修正。 |
| [`model_VinLiDense`](../python/stream-normal/streamnormal/kernel.py#L918) | 组合 Vin 与 LiDense 核；此实现从第四个系数读取常数项。 |
| [`model_VinSolar`](../python/stream-normal/streamnormal/kernel.py#L927) | 按 Vin、太阳几何和各向同性三项线性合成预测值。 |
| [`model_VinLiSparse`](../python/stream-normal/streamnormal/kernel.py#L936) | 加权求和 Vin、LiSparse 几何及常数项。 |
| [`model_LSFLiDense`](../python/stream-normal/streamnormal/kernel.py#L945) | 以 LSF 表示观测角效应，以 LiDense 表示几何项，另加常数。 |
| [`model_LSFLiDenseRossThick`](../python/stream-normal/streamnormal/kernel.py#L954) | 第四个系数控制 RossThick 体散射，第三个仍控制常数项。 |
| [`model_LSFLiSparse`](../python/stream-normal/streamnormal/kernel.py#L964) | 将 LSF、LiSparse 和各向同性三项按传入系数线性合成。 |
| [`model_LSFR`](../python/stream-normal/streamnormal/kernel.py#L973) | 由第四个系数控制热点指数衰减，与 LSF 和常数项叠加。 |
| [`model_RossThickR`](../python/stream-normal/streamnormal/kernel.py#L987) | 将 RossThick 体散射与指数热点、各向同性背景相加。 |
| [`model_RossThickLiSparse`](../python/stream-normal/streamnormal/kernel.py#L1001) | 使用 RossThick 体散射和 LiSparse 几何核进行三项线性预测。 |
| [`model_RossThickLiDense`](../python/stream-normal/streamnormal/kernel.py#L1010) | 使用 RossThick 体散射和 LiDense 几何核进行三项线性预测。 |
| [`model_VinR`](../python/stream-normal/streamnormal/kernel.py#L1019) | 以 Vin 核叠加指数热点和常数项，指数衰减率取第四个系数。 |
| [`model_RPV`](../python/stream-normal/streamnormal/kernel.py#L1033) | 按 RPV 模型相乘各角度因子；传入的相对方位角可能被原地修改。 |
| [`cost_DTCRL`](../python/stream-normal/streamnormal/kernel.py#L1062) | 对叠加归一化热点项的日变化曲线计算残差平方和。 |
| [`model_DTCRL`](../python/stream-normal/streamnormal/kernel.py#L1079) | 将归一化热点修正叠加到余弦日变化曲线。 |
| [`model_DTC`](../python/stream-normal/streamnormal/kernel.py#L1095) | 根据基线、振幅、峰值和日出时刻计算余弦日变化，不含角度修正。 |
| [`cost_DTCLSFRL`](../python/stream-normal/streamnormal/kernel.py#L1107) | 对日变化、LSF 和热点联合模型计算平方损失，并附加微弱的参数平方惩罚。 |
| [`model_DTCLSFRL`](../python/stream-normal/streamnormal/kernel.py#L1123) | 返回余弦日变化与 LSF、归一化热点两项角度修正之和。 |

### [`kernels.py`](../python/stream-normal/streamnormal/kernels.py)

可组合的角度核与带界形状参数拟合。

| 定义 | 行为与约束 |
|---|---|
| [`available_kernels`](../python/stream-normal/streamnormal/kernels.py#L58) | 返回可独立修改和序列化的核注册信息副本。 |
| [`KernelTerm`](../python/stream-normal/streamnormal/kernels.py#L64) | 用注册名与只读形状参数描述一个角度核项。 |
| [`KernelTerm.__post_init__`](../python/stream-normal/streamnormal/kernels.py#L69) | 核对注册名和参数有效性，再将参数副本冻结为只读映射。 |
| [`evaluate_kernel`](../python/stream-normal/streamnormal/kernels.py#L85) | 不修改输入角度，在各角度数组的广播形状上计算一个核项。 |
| [`KernelModel`](../python/stream-normal/streamnormal/kernels.py#L113) | 必须显式给定核项顺序，系数顺序与之逐项对应。 |
| [`KernelModel.__post_init__`](../python/stream-normal/streamnormal/kernels.py#L118) | 将名称转换成核项，要求列表非空且每个核名唯一。 |
| [`KernelModel.design_matrix`](../python/stream-normal/streamnormal/kernels.py#L126) | 按模型中的核项顺序求值，在末轴堆叠为设计矩阵。 |
| [`KernelModel.to_dict`](../python/stream-normal/streamnormal/kernels.py#L129) | 将核名和形状参数展开为可序列化配置，保持项次不变。 |
| [`KernelModel.from_dict`](../python/stream-normal/streamnormal/kernels.py#L132) | 按配置顺序重建核项，复用构造时的合法性检查。 |
| [`kernel_model`](../python/stream-normal/streamnormal/kernels.py#L137) | 只从已登记的预设构建模型，避免错误拼写静默回退。 |
| [`KernelFit`](../python/stream-normal/streamnormal/kernels.py#L143) | 关联已拟合的核模型、线性系数和误差诊断。 |
| [`KernelFit.predict`](../python/stream-normal/streamnormal/kernels.py#L153) | 将给定观测几何的设计矩阵乘以拟合系数。 |
| [`KernelFit.normalize`](../python/stream-normal/streamnormal/kernels.py#L156) | 在调整观测几何时保留残差；默认只切换到天底视角，不改变太阳角。 |
| [`_replace_parameters`](../python/stream-normal/streamnormal/kernels.py#L166) | 以候选形状参数构造新模型，不修改原模型的项和参数。 |
| [`fit_kernel_model`](../python/stream-normal/streamnormal/kernels.py#L172) | 对同一位置和状态下的多角度样本拟合，不将不同时间和像元混为一组。 |
| [`fit_kernel_model.objective`](../python/stream-normal/streamnormal/kernels.py#L217) | 每组候选参数重新拟合线性项，以误差平方评分，失败按无穷大处理。 |

### [`profile.py`](../python/stream-normal/streamnormal/profile.py)

约束参考几何、时刻、网格和单位的归一化配置。

| 定义 | 行为与约束 |
|---|---|
| [`NormalizationProfile`](../python/stream-normal/streamnormal/profile.py#L8) | 声明产品之间可比较所需的统一参考条件。 |
| [`NormalizationProfile.__post_init__`](../python/stream-normal/streamnormal/profile.py#L22) | 要求元数据完整且单位为 K，检查参考天顶角与地方太阳时范围。 |
| [`NormalizationProfile.profile_id`](../python/stream-normal/streamnormal/profile.py#L32) | 把配置按固定键序编码，取摘要前十位与名称和版本组成标识。 |
| [`NormalizationProfile.assert_compatible`](../python/stream-normal/streamnormal/profile.py#L38) | 拒绝归一化标识不同的产品，避免混用不同参考条件。 |

### [`raster.py`](../python/stream-normal/streamnormal/raster.py)

独立执行 GeoTIFF 角度、时间归一化与降尺度。

| 定义 | 行为与约束 |
|---|---|
| [`_band_number`](../python/stream-normal/streamnormal/raster.py#L16) | 将波段名或从 1 起算的编号解析为 GDAL 波段号；无法唯一选取时拒绝读取。 |
| [`_read`](../python/stream-normal/streamnormal/raster.py#L29) | 读取指定波段，并保留网格信息和原始栅格元数据。 |
| [`_same_grid`](../python/stream-normal/streamnormal/raster.py#L52) | 比较尺寸、变换与坐标系，不在归一化过程中隐式重投影。 |
| [`_field`](../python/stream-normal/streamnormal/raster.py#L77) | 解析辅助栅格或将标量填充到参考网格。 |
| [`_protect`](../python/stream-normal/streamnormal/raster.py#L89) | 拒绝把输出写到任一辅助栅格的源路径。 |
| [`_prepare`](../python/stream-normal/streamnormal/raster.py#L95) | 检查输入输出路径，并整理待处理温度、质量、网格和来源信息。 |
| [`_save`](../python/stream-normal/streamnormal/raster.py#L120) | 将本次操作追加到处理历史，以开尔文单位保存归一化结果。 |
| [`angle_normalize_raster`](../python/stream-normal/streamnormal/raster.py#L133) | 按外部提供的核系数将栅格温度调整到明确的参考几何。 |
| [`time_normalize_raster`](../python/stream-normal/streamnormal/raster.py#L162) | 使用提供的日变化参数，将栅格温度调整至统一地方太阳时。 |
| [`downscale_raster`](../python/stream-normal/streamnormal/raster.py#L182) | 输出网格由首个预测量决定，TsHARP 路径要求一个 NDVI 波段。 |

### [`sensor.py`](../python/stream-normal/streamnormal/sensor.py)

传感器间线性校准与不确定度传播。

| 定义 | 行为与约束 |
|---|---|
| [`SensorHarmonization`](../python/stream-normal/streamnormal/sensor.py#L25) | 保存源传感器到参考传感器的线性标定关系及其误差。 |
| [`SensorHarmonization.apply`](../python/stream-normal/streamnormal/sensor.py#L33) | 温度按斜率和截距校正，测量误差与标定误差按方差合并。 |
| [`sensor_normalize_years`](../python/stream-normal/streamnormal/sensor.py#L46) | 按年份手工执行传感器间标定。 |

### [`space.py`](../python/stream-normal/streamnormal/space.py)

按空间索引聚合温度与质量位。

| 定义 | 行为与约束 |
|---|---|
| [`_aggregate_flags`](../python/stream-normal/streamnormal/space.py#L21) | 按有效掩膜和目标格点索引汇集质量位，结果恢复为目标网格形状。 |
| [`aggregate_to_grid`](../python/stream-normal/streamnormal/space.py#L51) | 按目标索引聚合不规则和重复观测，不静默忽略越界索引。 |
| [`space_normalize_years`](../python/stream-normal/streamnormal/space.py#L90) | 按年份把温度和不确定度聚合到目标网格。 |

### [`time.py`](../python/stream-normal/streamnormal/time.py)

基于日变化模型统一地方太阳时。

| 定义 | 行为与约束 |
|---|---|
| [`diurnal_anomaly`](../python/stream-normal/streamnormal/time.py#L24) | 用振幅与峰值时刻构造 24 小时余弦温度距平。 |
| [`normalize_local_solar_time`](../python/stream-normal/streamnormal/time.py#L40) | 给原温度加参考距平、减观测距平，超出有效温度范围时置 NaN。 |
| [`DiurnalFit`](../python/stream-normal/streamnormal/time.py#L60) | 保存日变化均值、振幅、峰值时刻和拟合诊断。 |
| [`fit_diurnal_cycle`](../python/stream-normal/streamnormal/time.py#L69) | 对同站点、同一天、几何归一后的观测拟合 24 小时谐波。 |
| [`time_normalize_years`](../python/stream-normal/streamnormal/time.py#L99) | 按年份手工执行地方太阳时归一化。 |

### [`workbench.py`](../python/stream-normal/streamnormal/workbench.py)

工作台已有地表温度观测的角度归一化。

| 定义 | 行为与约束 |
|---|---|
| [`_number`](../python/stream-normal/streamnormal/workbench.py#L15) | 将字段转换为有限数值并检查允许区间，错误信息带字段名。 |
| [`_kernel`](../python/stream-normal/streamnormal/workbench.py#L25) | 将以度表示的观测天顶角转换为正割减一的角度核。 |
| [`normalize_observations`](../python/stream-normal/streamnormal/workbench.py#L29) | 校验工作台观测列表，使用拟合或外部给定的系数进行参考角度校正。 |


## stream-sensors

### [`aatsr/__init__.py`](../python/stream-sensors/streamsensors/aatsr/__init__.py)

AATSR 数据处理包入口。

### [`aatsr/aatsr_data.py`](../python/stream-sensors/streamsensors/aatsr/aatsr_data.py)

AATSR 观测数据结构及辅助量读写。

| 定义 | 行为与约束 |
|---|---|
| [`AatsrDataProduct`](../python/stream-sensors/streamsensors/aatsr/aatsr_data.py#L51) | 将单个近天底或前视观测的双热通道、定位和可选反演辅助量绑定到同一场景。 |
| [`AatsrDataProduct.shape`](../python/stream-sensors/streamsensors/aatsr/aatsr_data.py#L70) | 以 11 μm 亮温数组为热红外网格的形状基准。 |
| [`AatsrDataProduct.has_lst_auxiliary`](../python/stream-sensors/streamsensors/aatsr/aatsr_data.py#L74) | 仅检查必需辅助量是否齐全，不代替网格与数值校验。 |
| [`AatsrDataProduct.validate`](../python/stream-sensors/streamsensors/aatsr/aatsr_data.py#L78) | 检查视角和热通道网格的一致性，按调用要求验证反演辅助量。 |
| [`_atomic_npz`](../python/stream-sensors/streamsensors/aatsr/aatsr_data.py#L97) | 在目标目录暂存 NPZ，完成后替换目标并清理临时文件。 |
| [`_coverage_from_name`](../python/stream-sensors/streamsensors/aatsr/aatsr_data.py#L108) | 从文件名取首个 UTC 时间戳，同时作为起止时间；无匹配时均返回空值。 |
| [`unzip_gzip`](../python/stream-sensors/streamsensors/aatsr/aatsr_data.py#L117) | 解压一个 AATSR gzip 文件。 |
| [`read_native_product`](../python/stream-sensors/streamsensors/aatsr/aatsr_data.py#L130) | 使用 ESA EPR 读取一个 AATSR N1 产品。 |
| [`add_lst_auxiliary`](../python/stream-sensors/streamsensors/aatsr/aatsr_data.py#L172) | 合并外部辅助字段，再按分裂窗反演的完整输入要求校验。 |
| [`write_data_product`](../python/stream-sensors/streamsensors/aatsr/aatsr_data.py#L186) | 通过校验后将观测字段和场景元数据一并写入 NPZ。 |
| [`read_data_product`](../python/stream-sensors/streamsensors/aatsr/aatsr_data.py#L210) | 禁用 pickle 读取归档，恢复可选字段并核对产品结构。 |
| [`aatsr_unzip`](../python/stream-sensors/streamsensors/aatsr/aatsr_data.py#L233) | 按案例的日期和覆盖策略批量解压 GZip，后续提取单独执行。 |
| [`aatsr_extract`](../python/stream-sensors/streamsensors/aatsr/aatsr_data.py#L269) | 按指定视角读取解压后的观测，写出标准化双通道产品。 |

### [`aatsr/aatsr_lst.py`](../python/stream-sensors/streamsensors/aatsr/aatsr_lst.py)

AATSR 分裂窗温度反演及单景、批量入口。

| 定义 | 行为与约束 |
|---|---|
| [`retrieve_aatsr_lst`](../python/stream-sensors/streamsensors/aatsr/aatsr_lst.py#L37) | 校验反演辅助量后构造双通道观测，以指定标定表执行分裂窗反演。 |
| [`produce_aatsr_lst`](../python/stream-sensors/streamsensors/aatsr/aatsr_lst.py#L57) | 读取单个观测文件，按需补充辅助量后写出地表温度产品。 |
| [`aatsr_lst`](../python/stream-sensors/streamsensors/aatsr/aatsr_lst.py#L111) | 按案例目录批处理输入场景，将系数表与辅助文件传给单景处理链。 |

### [`aatsr/aatsr_project.py`](../python/stream-sensors/streamsensors/aatsr/aatsr_project.py)

AATSR 将场景观测对齐到目标网格。

| 定义 | 行为与约束 |
|---|---|
| [`project_aatsr_product`](../python/stream-sensors/streamsensors/aatsr/aatsr_project.py#L22) | 将单景观测分块投影到指定网格，按云比例阈值确定目标云掩膜。 |
| [`aatsr_project`](../python/stream-sensors/streamsensors/aatsr/aatsr_project.py#L43) | 按案例的目录和时段调度逐景投影，写出对齐后的观测。 |

### [`aatsr/aatsr_region.py`](../python/stream-sensors/streamsensors/aatsr/aatsr_region.py)

AATSR 支持先裁剪观测或先反演再裁剪结果。

| 定义 | 行为与约束 |
|---|---|
| [`_resolve_inputs`](../python/stream-sensors/streamsensors/aatsr/aatsr_region.py#L30) | 将目录、文件或路径列表展开为现存的输入集合，无可用 NPZ 时拒绝执行。 |
| [`aatsr_data_region`](../python/stream-sensors/streamsensors/aatsr/aatsr_region.py#L42) | 在反演前拼接或裁剪已解码观测，建立统一研究区输入。 |
| [`aatsr_result_region`](../python/stream-sensors/streamsensors/aatsr/aatsr_region.py#L65) | 在逐景反演后拼接或裁剪温度产品，建立研究区结果。 |

### [`ahi/__init__.py`](../python/stream-sensors/streamsensors/ahi/__init__.py)

AHI 数据处理包入口。

### [`ahi/ahi_data.py`](../python/stream-sensors/streamsensors/ahi/ahi_data.py)

AHI 观测数据结构及辅助量读写。

| 定义 | 行为与约束 |
|---|---|
| [`AhiDataProduct`](../python/stream-sensors/streamsensors/ahi/ahi_data.py#L25) | 将 AHI 14、15 通道绑定到共享的双热红外数据契约。 |
| [`read_native_product`](../python/stream-sensors/streamsensors/ahi/ahi_data.py#L30) | 从已解码数组提取 bt14_k 和 bt15_k，不在此处解析原始卫星格式。 |
| [`write_data_product`](../python/stream-sensors/streamsensors/ahi/ahi_data.py#L34) | 按 AHI 规范校验并写出包含场景元数据的双通道产品。 |
| [`read_data_product`](../python/stream-sensors/streamsensors/ahi/ahi_data.py#L38) | 加载标准产品，并以 AHI 专用类型恢复通道和辅助量。 |
| [`add_lst_auxiliary`](../python/stream-sensors/streamsensors/ahi/ahi_data.py#L42) | 合并地表温度反演所需的辅助字段，返回校验后的观测。 |

### [`ahi/ahi_extract.py`](../python/stream-sensors/streamsensors/ahi/ahi_extract.py)

AHI 提取观测字段并按日期写出。

| 定义 | 行为与约束 |
|---|---|
| [`ahi_extract`](../python/stream-sensors/streamsensors/ahi/ahi_extract.py#L7) | 按年月日筛选预处理观测，使用本传感器通道定义生成标准产品并遵循覆盖选项。 |

### [`ahi/ahi_lst.py`](../python/stream-sensors/streamsensors/ahi/ahi_lst.py)

AHI 分裂窗温度反演及单景、批量入口。

| 定义 | 行为与约束 |
|---|---|
| [`retrieve_ahi_lst`](../python/stream-sensors/streamsensors/ahi/ahi_lst.py#L7) | 对内存中的双通道产品调用共享分裂窗算法，不写文件。 |
| [`produce_ahi_lst`](../python/stream-sensors/streamsensors/ahi/ahi_lst.py#L11) | 处理单个输入文件，写出带算法版本与不确定度信息的温度产品。 |
| [`ahi_lst`](../python/stream-sensors/streamsensors/ahi/ahi_lst.py#L26) | 按日期批量运行单景反演，已有结果是否覆盖由调用方控制。 |

### [`ahi/ahi_merge.py`](../python/stream-sensors/streamsensors/ahi/ahi_merge.py)

AHI 将同组场景拼接为观测产品。

| 定义 | 行为与约束 |
|---|---|
| [`ahi_merge`](../python/stream-sensors/streamsensors/ahi/ahi_merge.py#L7) | 以第一热通道为主字段拼接观测，指定边界时在写出前裁剪。 |

### [`ahi/ahi_project.py`](../python/stream-sensors/streamsensors/ahi/ahi_project.py)

AHI 将场景观测对齐到目标网格。

| 定义 | 行为与约束 |
|---|---|
| [`project_ahi_product`](../python/stream-sensors/streamsensors/ahi/ahi_project.py#L9) | 单景投影要求显式指定目标网格；默认每块十万点，云比例阈值为零。 |
| [`ahi_project`](../python/stream-sensors/streamsensors/ahi/ahi_project.py#L24) | 将日期范围、目标网格和云判据交给共享投影流程，批量写出产品。 |

### [`ahi/ahi_region.py`](../python/stream-sensors/streamsensors/ahi/ahi_region.py)

AHI 支持先裁剪观测或先反演再裁剪结果。

| 定义 | 行为与约束 |
|---|---|
| [`ahi_data_region`](../python/stream-sensors/streamsensors/ahi/ahi_region.py#L7) | 在温度反演之前拼接双通道观测，并按指定范围裁剪。 |
| [`ahi_result_region`](../python/stream-sensors/streamsensors/ahi/ahi_region.py#L11) | 在温度反演之后拼接结果产品，按区域输出温度及质量信息。 |

### [`aster/__init__.py`](../python/stream-sensors/streamsensors/aster/__init__.py)

ASTER 数据处理包入口。

### [`aster/aster_data.py`](../python/stream-sensors/streamsensors/aster/aster_data.py)

ASTER 观测数据结构及辅助量读写。

| 定义 | 行为与约束 |
|---|---|
| [`AsterDataProduct`](../python/stream-sensors/streamsensors/aster/aster_data.py#L25) | 将 ASTER 13、14 通道绑定到共享的双热红外数据契约。 |
| [`read_native_product`](../python/stream-sensors/streamsensors/aster/aster_data.py#L30) | 从预处理数组读取 bt13_k 和 bt14_k，不直接解析原始 HDF。 |
| [`write_data_product`](../python/stream-sensors/streamsensors/aster/aster_data.py#L34) | 按 ASTER 规范校验并写出包含场景元数据的双通道产品。 |
| [`read_data_product`](../python/stream-sensors/streamsensors/aster/aster_data.py#L38) | 按 ASTER 规范恢复标准数据产品和可选辅助量。 |
| [`add_lst_auxiliary`](../python/stream-sensors/streamsensors/aster/aster_data.py#L42) | 合并地表温度反演所需的辅助字段，返回校验后的观测。 |

### [`aster/aster_extract.py`](../python/stream-sensors/streamsensors/aster/aster_extract.py)

ASTER 提取观测字段并按日期写出。

| 定义 | 行为与约束 |
|---|---|
| [`aster_extract`](../python/stream-sensors/streamsensors/aster/aster_extract.py#L7) | 按年月日筛选预处理观测，使用本传感器通道定义生成标准产品并遵循覆盖选项。 |

### [`aster/aster_lst.py`](../python/stream-sensors/streamsensors/aster/aster_lst.py)

ASTER 分裂窗温度反演及单景、批量入口。

| 定义 | 行为与约束 |
|---|---|
| [`retrieve_aster_lst`](../python/stream-sensors/streamsensors/aster/aster_lst.py#L7) | 对内存中的双通道产品调用共享分裂窗算法，不写文件。 |
| [`produce_aster_lst`](../python/stream-sensors/streamsensors/aster/aster_lst.py#L11) | 处理单个输入文件，写出带算法版本与不确定度信息的温度产品。 |
| [`aster_lst`](../python/stream-sensors/streamsensors/aster/aster_lst.py#L26) | 按日期批量运行单景反演，已有结果是否覆盖由调用方控制。 |

### [`aster/aster_merge.py`](../python/stream-sensors/streamsensors/aster/aster_merge.py)

ASTER 将同组场景拼接为观测产品。

| 定义 | 行为与约束 |
|---|---|
| [`aster_merge`](../python/stream-sensors/streamsensors/aster/aster_merge.py#L7) | 以第一热通道为主字段拼接观测，指定边界时在写出前裁剪。 |

### [`aster/aster_project.py`](../python/stream-sensors/streamsensors/aster/aster_project.py)

ASTER 将场景观测对齐到目标网格。

| 定义 | 行为与约束 |
|---|---|
| [`project_aster_product`](../python/stream-sensors/streamsensors/aster/aster_project.py#L9) | 单景投影要求显式指定目标网格；默认每块十万点，云比例阈值为零。 |
| [`aster_project`](../python/stream-sensors/streamsensors/aster/aster_project.py#L24) | 将日期范围、目标网格和云判据交给共享投影流程，批量写出产品。 |

### [`aster/aster_region.py`](../python/stream-sensors/streamsensors/aster/aster_region.py)

ASTER 支持先裁剪观测或先反演再裁剪结果。

| 定义 | 行为与约束 |
|---|---|
| [`aster_data_region`](../python/stream-sensors/streamsensors/aster/aster_region.py#L7) | 在温度反演之前拼接双通道观测，并按指定范围裁剪。 |
| [`aster_result_region`](../python/stream-sensors/streamsensors/aster/aster_region.py#L11) | 在温度反演之后拼接结果产品，按区域输出温度及质量信息。 |

### [`dual_thermal.py`](../python/stream-sensors/streamsensors/dual_thermal.py)

四种双热通道传感器共用的解码、重投影、拼接与分裂窗流程。

| 定义 | 行为与约束 |
|---|---|
| [`DualThermalSensorSpec`](../python/stream-sensors/streamsensors/dual_thermal.py#L47) | 声明传感器名称、两路热通道及字段别名等共享元信息。 |
| [`DualThermalSensorSpec.__post_init__`](../python/stream-sensors/streamsensors/dual_thermal.py#L58) | 要求通道标识和预处理字段别名各有两组，顺序与分裂窗输入一致。 |
| [`DualThermalDataProduct`](../python/stream-sensors/streamsensors/dual_thermal.py#L63) | AHI、ASTER、MODIS 和 VIIRS 共用的解码后观测结构。 |
| [`DualThermalDataProduct.shape`](../python/stream-sensors/streamsensors/dual_thermal.py#L85) | 以第一热通道的亮温数组确定产品网格形状。 |
| [`DualThermalDataProduct.has_lst_auxiliary`](../python/stream-sensors/streamsensors/dual_thermal.py#L89) | 检查反演所需的所有辅助字段是否均已赋值。 |
| [`DualThermalDataProduct.validate`](../python/stream-sensors/streamsensors/dual_thermal.py#L93) | 对照传感器标识和参考亮温网格校验必需及可选字段。 |
| [`_metadata`](../python/stream-sensors/streamsensors/dual_thermal.py#L126) | 解码归档中的 JSON 元数据，缺失或损坏时指明来源路径。 |
| [`_first`](../python/stream-sensors/streamsensors/dual_thermal.py#L137) | 按别名优先级查找首个存在的字段，全部缺失时报出候选名。 |
| [`read_prepared_product`](../python/stream-sensors/streamsensors/dual_thermal.py#L144) | 按传感器字段约定将已准备好的数组转换成 LS4T-DATA 观测对象。 |
| [`write_data_product`](../python/stream-sensors/streamsensors/dual_thermal.py#L196) | 先核对产品与传感器规范，再将通道、定位和来源元数据一并保存。 |
| [`read_data_product`](../python/stream-sensors/streamsensors/dual_thermal.py#L256) | 按文件类型读取字段，重建目标传感器的专用产品并校验。 |
| [`add_lst_auxiliary`](../python/stream-sensors/streamsensors/dual_thermal.py#L293) | 装入外部反演辅助量，合并后按完整的 LST 输入要求校验。 |
| [`_day`](../python/stream-sensors/streamsensors/dual_thermal.py#L315) | 按案例日目录模板展开年份、月份和日期。 |
| [`extract_sensor_products`](../python/stream-sensors/streamsensors/dual_thermal.py#L319) | 批量转换已解码的原生数组；原始任务文件读取仍由各案例负责。 |
| [`project_sensor_products`](../python/stream-sensors/streamsensors/dual_thermal.py#L360) | 遍历日期和场景，按目标网格、分块大小及云阈值投影并写出。 |
| [`resolve_paths`](../python/stream-sensors/streamsensors/dual_thermal.py#L414) | 将文件、目录或显式列表统一解析成可用路径集合，拒绝空输入。 |
| [`combine_data_products`](../python/stream-sensors/streamsensors/dual_thermal.py#L428) | 按首通道亮温选择拼接样本，给出边界时再裁剪合并结果。 |
| [`merge_sensor_data`](../python/stream-sensors/streamsensors/dual_thermal.py#L444) | 校验输入输出位置，将拼接后的观测按传感器数据协议写出。 |
| [`merge_sensor_results`](../python/stream-sensors/streamsensors/dual_thermal.py#L459) | 直接合并反演后的产品并写出温度结果，无需重新读取原始亮温。 |
| [`retrieve_sensor_lst`](../python/stream-sensors/streamsensors/dual_thermal.py#L476) | 用传感器规范与系数表组装双通道观测并调用分裂窗模型。 |
| [`produce_sensor_lst`](../python/stream-sensors/streamsensors/dual_thermal.py#L502) | 将单景观测和辅助数据转换为带来源和不确定度的地表温度产品。 |
| [`retrieve_sensor_years`](../python/stream-sensors/streamsensors/dual_thermal.py#L559) | 按指定年月日调度单景反演，并遵循既有输出的覆盖策略。 |

### [`modis/__init__.py`](../python/stream-sensors/streamsensors/modis/__init__.py)

MODIS 数据处理包入口。

### [`modis/modis_data.py`](../python/stream-sensors/streamsensors/modis/modis_data.py)

MODIS 观测数据结构及辅助量读写。

| 定义 | 行为与约束 |
|---|---|
| [`ModisDataProduct`](../python/stream-sensors/streamsensors/modis/modis_data.py#L25) | 将 MODIS 31、32 通道绑定到共享的双热红外数据契约。 |
| [`read_native_product`](../python/stream-sensors/streamsensors/modis/modis_data.py#L30) | 从已解码数据提取 bt31_k 和 bt32_k，不直接解析原始 HDF。 |
| [`write_data_product`](../python/stream-sensors/streamsensors/modis/modis_data.py#L34) | 按 MODIS 规范校验并写出包含场景元数据的双通道产品。 |
| [`read_data_product`](../python/stream-sensors/streamsensors/modis/modis_data.py#L38) | 按 MODIS 规范恢复标准数据产品和可选辅助量。 |
| [`add_lst_auxiliary`](../python/stream-sensors/streamsensors/modis/modis_data.py#L42) | 合并地表温度反演所需的辅助字段，返回校验后的观测。 |

### [`modis/modis_extract.py`](../python/stream-sensors/streamsensors/modis/modis_extract.py)

MODIS 提取观测字段并按日期写出。

| 定义 | 行为与约束 |
|---|---|
| [`modis_extract`](../python/stream-sensors/streamsensors/modis/modis_extract.py#L7) | 按年月日筛选预处理观测，使用本传感器通道定义生成标准产品并遵循覆盖选项。 |

### [`modis/modis_lst.py`](../python/stream-sensors/streamsensors/modis/modis_lst.py)

MODIS 分裂窗温度反演及单景、批量入口。

| 定义 | 行为与约束 |
|---|---|
| [`retrieve_modis_lst`](../python/stream-sensors/streamsensors/modis/modis_lst.py#L11) | 对内存中的双通道产品调用共享分裂窗算法，不写文件。 |
| [`produce_modis_lst`](../python/stream-sensors/streamsensors/modis/modis_lst.py#L15) | 处理单个输入文件，写出带算法版本与不确定度信息的温度产品。 |
| [`modis_lst`](../python/stream-sensors/streamsensors/modis/modis_lst.py#L37) | 按日期批量运行单景反演，已有结果是否覆盖由调用方控制。 |

### [`modis/modis_merge.py`](../python/stream-sensors/streamsensors/modis/modis_merge.py)

MODIS 将同组场景拼接为观测产品。

| 定义 | 行为与约束 |
|---|---|
| [`modis_merge`](../python/stream-sensors/streamsensors/modis/modis_merge.py#L7) | 仅合并显式指定的一组场景，不自行推断采集时段。 |

### [`modis/modis_project.py`](../python/stream-sensors/streamsensors/modis/modis_project.py)

MODIS 将场景观测对齐到目标网格。

| 定义 | 行为与约束 |
|---|---|
| [`project_modis_product`](../python/stream-sensors/streamsensors/modis/modis_project.py#L9) | 单景投影要求显式指定目标网格；默认每块十万点，云比例阈值为零。 |
| [`modis_project`](../python/stream-sensors/streamsensors/modis/modis_project.py#L24) | 将日期范围、目标网格和云判据交给共享投影流程，批量写出产品。 |

### [`modis/modis_region.py`](../python/stream-sensors/streamsensors/modis/modis_region.py)

MODIS 支持先裁剪观测或先反演再裁剪结果。

| 定义 | 行为与约束 |
|---|---|
| [`modis_data_region`](../python/stream-sensors/streamsensors/modis/modis_region.py#L7) | 在温度反演之前拼接双通道观测，并按指定范围裁剪。 |
| [`modis_result_region`](../python/stream-sensors/streamsensors/modis/modis_region.py#L11) | 在温度反演之后拼接结果产品，按区域输出温度及质量信息。 |

### [`msg/__init__.py`](../python/stream-sensors/streamsensors/msg/__init__.py)

MSG 数据处理包入口。

### [`msg/msg_data.py`](../python/stream-sensors/streamsensors/msg/msg_data.py)

MSG 观测数据结构及辅助量读写。

| 定义 | 行为与约束 |
|---|---|
| [`MsgDataProduct`](../python/stream-sensors/streamsensors/msg/msg_data.py#L61) | 将 MSG 双热通道、几何和可选辅助量组织成带时段标识的观测场景。 |
| [`MsgDataProduct.shape`](../python/stream-sensors/streamsensors/msg/msg_data.py#L79) | 以第 8 通道亮温的形状作为其他字段的空间基准。 |
| [`MsgDataProduct.has_lst_auxiliary`](../python/stream-sensors/streamsensors/msg/msg_data.py#L83) | 确认反演辅助字段齐全，具体尺寸由校验步骤检查。 |
| [`MsgDataProduct.validate`](../python/stream-sensors/streamsensors/msg/msg_data.py#L87) | 要求二维热通道网格，并检查各观测和辅助数组是否与之匹配。 |
| [`_time_from_name`](../python/stream-sensors/streamsensors/msg/msg_data.py#L104) | 取文件名最后一组 12–14 位数字，右侧补零后解析为 UTC 时刻。 |
| [`CloudMaskFallbackWarning`](../python/stream-sensors/streamsensors/msg/msg_data.py#L123) | 没有逐时次云掩膜，云掩膜由亮温阈值粗判（StreamStudio 有意修改 ls4t-fix-5-msg-cloud）。 |
| [`read_slot_cloud_mask`](../python/stream-sensors/streamsensors/msg/msg_data.py#L129) | 按 EUMETSAT CLM 编码读取逐时次云掩膜，云（2）和未处理（3）均按云标记。 |
| [`read_native_product`](../python/stream-sensors/streamsensors/msg/msg_data.py#L147) | 使用 Satpy 读取一个 SEVIRI native 文件。cloud_mask_file：可选的逐时次云掩膜（见 read_slot_cloud_mask）。 |
| [`add_lst_auxiliary`](../python/stream-sensors/streamsensors/msg/msg_data.py#L197) | 将辅助栅格字段并入观测，并校验完整的反演输入。 |
| [`write_auxiliary_product`](../python/stream-sensors/streamsensors/msg/msg_data.py#L213) | 拒绝缺少必需字段的辅助产品，按波段写出并记录字段清单。 |
| [`write_data_product`](../python/stream-sensors/streamsensors/msg/msg_data.py#L224) | 将校验后的观测写为带时间元数据和可选空间参考的栅格。 |
| [`read_data_product`](../python/stream-sensors/streamsensors/msg/msg_data.py#L260) | 解码栅格和文件元数据，重建 MSG 场景并核对字段尺寸。 |
| [`msg_extract`](../python/stream-sensors/streamsensors/msg/msg_data.py#L289) | 按案例目录和静态辅助文件批量解码原始 MSG 观测。 |

### [`msg/msg_lst.py`](../python/stream-sensors/streamsensors/msg/msg_lst.py)

MSG 分裂窗温度反演及单景、批量入口。

| 定义 | 行为与约束 |
|---|---|
| [`retrieve_msg_lst`](../python/stream-sensors/streamsensors/msg/msg_lst.py#L35) | 以第 8、9 通道亮温及地表发射率等辅助信息构建分裂窗反演输入。 |
| [`produce_msg_lst`](../python/stream-sensors/streamsensors/msg/msg_lst.py#L55) | 生成单景地表温度产品，写出时沿用输入影像的空间参考。 |
| [`msg_lst`](../python/stream-sensors/streamsensors/msg/msg_lst.py#L107) | 按案例时段逐景处理 MSG 数据，向单景反演传递系数表和辅助文件。 |

### [`msg/msg_project.py`](../python/stream-sensors/streamsensors/msg/msg_project.py)

MSG 将场景观测对齐到目标网格。

| 定义 | 行为与约束 |
|---|---|
| [`project_msg_product`](../python/stream-sensors/streamsensors/msg/msg_project.py#L22) | 按目标网格、分块大小和云比例阈值投影单景 MSG 观测。 |
| [`msg_project`](../python/stream-sensors/streamsensors/msg/msg_project.py#L43) | 批量重投影观测，输出产品使用目标网格文件的空间参考。 |

### [`msg/msg_region.py`](../python/stream-sensors/streamsensors/msg/msg_region.py)

MSG 支持先裁剪观测或先反演再裁剪结果。

| 定义 | 行为与约束 |
|---|---|
| [`_resolve_inputs`](../python/stream-sensors/streamsensors/msg/msg_region.py#L29) | 递归展开目录或保留显式文件列表的顺序，过滤不存在的路径，空结果报错。 |
| [`msg_data_region`](../python/stream-sensors/streamsensors/msg/msg_region.py#L41) | 在反演前拼接或裁剪已解码观测，建立统一研究区输入。 |
| [`msg_result_region`](../python/stream-sensors/streamsensors/msg/msg_region.py#L64) | 在逐景反演后拼接或裁剪温度产品，建立研究区结果。 |

### [`slstr/__init__.py`](../python/stream-sensors/streamsensors/slstr/__init__.py)

SLSTR 数据处理包入口。

### [`slstr/slstr_data.py`](../python/stream-sensors/streamsensors/slstr/slstr_data.py)

SLSTR 原生条带提取、重建、辅助量与产品读写。

| 定义 | 行为与约束 |
|---|---|
| [`SlstrExtractedProduct`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L54) | 一个视角上尚未进行控制点重建的原生数组。 |
| [`SlstrExtractedProduct.validate`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L69) | 检查近天底或斜视标识及原生字段的维数，避免混入不支持的视场。 |
| [`SlstrDataProduct`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L86) | 将解码后的热通道、几何和可选辅助量绑定为单视角观测。 |
| [`SlstrDataProduct.shape`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L108) | 以第 8 通道亮温数组作为重建后网格的形状基准。 |
| [`SlstrDataProduct.has_lst_auxiliary`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L112) | 检查地表温度反演所需辅助量是否完整，不替代数值校验。 |
| [`SlstrDataProduct.validate`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L116) | 检查视角、字段尺寸和辅助量约束，包括水汽值不得为负。 |
| [`_safe_archive_target`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L157) | 验证压缩包成员名及解析后的目标路径，阻止文件写到解压根目录之外。 |
| [`unpack_archive`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L172) | 将一个压缩包解到新目录，不覆盖已有目录。 |
| [`_read_netcdf`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L200) | 按需加载 NetCDF 库并将指定变量还原为数组。 |
| [`_resize_nearest`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L222) | 以最近邻行列下标调整数组尺寸，原尺寸吻合时无需重采样。 |
| [`_utc_timestamp`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L233) | 把产品名中的紧凑时间戳格式化为带 Z 后缀的 UTC 时间。 |
| [`_coverage_from_name`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L238) | 从文件名解析观测覆盖期的起止时刻。 |
| [`extract_native_product`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L245) | 提取原生数组，不在此阶段统一各字段的网格。 |
| [`_crop_tie_grid_for_view`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L293) | 按近天底和斜视各自的列边界截取控制点网格。 |
| [`reconstruct_product`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L312) | 将经纬度、云掩膜与控制点几何对齐到热通道网格。 |
| [`read_native_product`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L334) | 单景兼容入口，将批处理中的提取与重建串起来。 |
| [`add_lst_auxiliary`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L340) | 追加同网格的发射率、叶面积指数和整层水汽数据。 |
| [`_gdal`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L353) | 推迟到栅格读写时才加载 GDAL，并使其以异常报告失败。 |
| [`_write_tiff`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L364) | 先写临时 GeoTIFF，再替换目标文件；失败时清理临时文件。 |
| [`_read_tiff`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L427) | 将命名波段读回字段字典，同时返回文件元数据。 |
| [`_metadata`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L454) | 用独立标识声明协议版本，其他属性以稳定键序编码为 JSON。 |
| [`write_auxiliary_product`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L461) | 将六个辅助字段写为 GeoTIFF 命名波段。 |
| [`read_auxiliary_product`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L474) | 从 GeoTIFF 的具名波段恢复反演辅助量。 |
| [`write_lsct_input`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L505) | 将多维组分温度反演输入按维度索引拆为命名波段。 |
| [`read_lsct_input`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L555) | 从命名波段恢复多维组分温度反演输入。 |
| [`read_lsct_input.stack`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L566) | 根据字段名前缀和索引后缀重建空间维之后的多维数组，缺任一层即报错。 |
| [`write_extracted_product`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L588) | 在单视角目录中将原生字段分别保存为 GeoTIFF。 |
| [`read_extracted_product`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L613) | 从一个视角目录恢复提取阶段的各个独立字段。 |
| [`write_data_product`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L663) | 将重建后的观测写成命名波段栅格。 |
| [`read_data_product`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L704) | 读取并校验 SLSTR-DATA 栅格。 |
| [`write_lst_product`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L740) | 将单视角地表温度产品保存为命名波段栅格。 |
| [`read_lst_product`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L768) | 读取 SLSTR 的 L2LST 温度产品。 |
| [`describe_data_product`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L801) | 为命令行检查生成数据产品状态摘要。 |
| [`slstr_unzip`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L817) | 保留旧入口，把参数转交给独立解包模块。 |
| [`slstr_extract`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L831) | 保留旧入口，把参数转交给独立原生场提取模块。 |
| [`slstr_reconstruct`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L845) | 保留旧入口，把参数转交给控制点重建模块。 |
| [`slstr_project`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L858) | 保留旧入口，把参数转交给目标网格投影模块。 |
| [`slstr_merge`](../python/stream-sensors/streamsensors/slstr/slstr_data.py#L882) | 保留旧入口，把参数转交给日拼接模块。 |

### [`slstr/slstr_extract.py`](../python/stream-sensors/streamsensors/slstr/slstr_extract.py)

SLSTR 提取观测字段并按日期写出。

| 定义 | 行为与约束 |
|---|---|
| [`_year_directory`](../python/stream-sensors/streamsensors/slstr/slstr_extract.py#L19) | 按整数年份展开目录模板，并支持用户主目录缩写。 |
| [`slstr_extract`](../python/stream-sensors/streamsensors/slstr/slstr_extract.py#L23) | 读取 SEN3 并保存各视场原生数组，不进行网格重建。 |

### [`slstr/slstr_grid.py`](../python/stream-sensors/streamsensors/slstr/slstr_grid.py)

SLSTR 1 km 网格常量及视角裁剪范围。

### [`slstr/slstr_lsct2_batch.py`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_batch.py)

编译执行 5 × 5 窗口二组分反演，保持整景质量诊断。

| 定义 | 行为与约束 |
|---|---|
| [`_radiance`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_batch.py#L30) | 使用已合并波长因子的普朗克常数，将开尔文温度换为辐亮度。 |
| [`_temperature`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_batch.py#L35) | 对正辐亮度使用逆普朗克公式，非正输入返回 NaN。 |
| [`_slope`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_batch.py#L40) | 在温度两侧各偏移 0.01 K，用中心差分近似辐亮度斜率。 |
| [`_inverse`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_batch.py#L45) | 按对称二阶矩阵的三个独立元素返回逆矩阵，调用方须保证非奇异。 |
| [`_add`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_batch.py#L51) | 原地累加两列权重的 Gram 矩阵、右端项及观测平方和。 |
| [`_window_fit`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_batch.py#L62) | 由窗口统计量求两组分最小二乘解；近秩亏时仅估算残差，不强行求逆。 |
| [`_accepted`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_batch.py#L79) | 依次检查温度范围、等效残差和组分标准差，返回首个拒绝原因。 |
| [`_boundary_score`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_batch.py#L92) | 给定植被温度和边界温差，以辐亮度偏差的精度加权二次型评分。 |
| [`_bounded_center`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_batch.py#L99) | 在有效的温差边界上最小化与内部解相同的辐亮度 MAP 目标。 |
| [`_solve`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_batch.py#L124) | 按中心像元批量计算三个版本的估计、状态、残差和边界诊断。 |
| [`fit_swath`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_batch.py#L225) | 使用编译计算核，保留原整景产品和质量标志协议。 |

### [`slstr/slstr_lsct2_scene.py`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py)

按景准备双视角数据并调度多个二组分反演版本。

| 定义 | 行为与约束 |
|---|---|
| [`has_classified_empty_marker`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L74) | 仅复用与当前反演方式和云掩膜模式相同的空景标记。 |
| [`doy4`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L91) | 按既有文件命名规则将年积日映射为 4 × floor(DOY / 4) + 1。 |
| [`lai_file`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L95) | 按配置的根目录顺序查找四日 LAI 文件，兼容大小写前缀。 |
| [`coverage_scenes`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L105) | 从案例覆盖清单筛选指定年份的场景名。 |
| [`discover`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L114) | 按天整理已有 LST 但尚缺二组分温度产品的场景。 |
| [`load_state`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L160) | 仅从全球辅助栅格中装载当前案例所需的窗口。 |
| [`load_state.read_window`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L170) | 读取指定栅格窗口，并转换为调用方要求的数组类型。 |
| [`_init_worker`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L202) | 重置工作进程本地状态，登记输入目录与本批采用的反演版本。 |
| [`index_map`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L216) | 按行、列顺序返回经纬度所在的底图格点索引。 |
| [`_read_band`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L223) | 读取指定波段，将文件声明的无效值转换为 NaN。 |
| [`read_cloud`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L235) | 读取原生晴空掩膜，无法取得时明确报告不可用。 |
| [`scene_window`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L248) | 优先使用给定的辅助窗口，否则从两个原生视角推断范围。 |
| [`_surface_fields`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L290) | 在单个视角的观测位置采样 LAI、地类和发射率。 |
| [`_view_radiance`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L312) | 计算一个原生视场的表观辐亮度和土壤、叶片权重。 |
| [`_write_scene_result`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L330) | 将逐景结果写入临时文件，发布成功或失败后均清理暂存路径。 |
| [`lsct2_scene`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L365) | 只运行一个版本，场景准备与多版本入口一致。 |
| [`lsct2_scene_versions`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L375) | 复用配对条带，分别写出被选版本的反演产品。 |
| [`lsct2_scene_versions.write`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L388) | 写出反演产品并汇总质量统计，区分常规写出与云数据降级。 |
| [`_prepare_scene`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L427) | 统一准备各方法共用的双视角辐亮度、原生索引与辅助字段。 |
| [`version_output_root`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L494) | 根据反演版本选择独立的产品目录。 |
| [`process_day`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L499) | 兼容只要求一个算法版本的逐日调用方。 |
| [`process_day_versions`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L507) | 每日 LAI 只读一次，各场景仅运行仍待处理的版本。 |
| [`_new_day_stats`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L562) | 为单日任务清零场景计数和降级清单，避免跨日混用。 |
| [`_record_scene`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L567) | 逐版本登记本次结果，保留已有成功栅格。 |
| [`batch_cli`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L604) | 从命令行配置场景批处理，按选项输出运行报告。 |
| [`_append_day`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_scene.py#L803) | 向每个版本的独立报告追加当日统计。 |

### [`slstr/slstr_lsct2_v2_0.py`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_0.py)

2.0：联合窗口内的有效观测估计土壤与植被温度。

| 定义 | 行为与约束 |
|---|---|
| [`WindowResult`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_0.py#L24) | 记录一个目标像元的解、质量状态和窗口辐射残差。 |
| [`FitQualityLimits`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_0.py#L34) | 为原生像元定义重采样前可选的质量筛选门槛。 |
| [`FitQualityLimits.__post_init__`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_0.py#L41) | 要求所有质量门槛均为正的有限数。 |
| [`FitQualityLimits.status`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_0.py#L45) | 用中心普朗克斜率换算等效温度残差，结合组分误差给出接受或拒绝原因。 |
| [`planck_slope`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_0.py#L58) | 在指定反演波长求局部普朗克斜率，单位为辐亮度每 K。 |
| [`temperatures_from_radiance`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_0.py#L63) | 将两组分的正辐射转换成温度，单位 K。 |
| [`temperatures_in_range`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_0.py#L70) | 对两个组分使用共同的有效掩膜。 |
| [`fit_swath`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_0.py#L78) | 按当前双视角配对方式求 2.0，中心观测参与窗口拟合。 |
| [`fit_swath.solve`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_0.py#L83) | 只取有效双视角观测组装两列最小二乘问题，样本不足立即返回状态。 |
| [`run_windows`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_0.py#L116) | 遍历完整窗口并汇总质控。无效像元与条带边缘输出 0。 |
| [`run_window_methods`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_0.py#L124) | 一次遍历中心像元，为每个方法分别保留温度和质控计数。 |
| [`_WindowOutput`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_0.py#L138) | 为单个方法累积有效像元、残差和求解状态。 |
| [`_WindowOutput.__init__`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_0.py#L141) | 预分配组分温度、质量样本与接受掩膜，用于汇总窗口解。 |
| [`_WindowOutput.record`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_0.py#L153) | 逐窗口累计状态，只有被接受的解才标记为有效输出。 |
| [`_WindowOutput.result`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_0.py#L165) | 整理温度场和窗口质量统计，分别返回产品与诊断。 |
| [`_WindowOutput.result.summarize`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_0.py#L166) | 汇总样本量、均值和第 95 百分位，空样本单独处理。 |

### [`slstr/slstr_lsct2_v2_1.py`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_1.py)

2.1：留出中心，用邻域先验和中心观测更新。

| 定义 | 行为与约束 |
|---|---|
| [`window_observations`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_1.py#L20) | 提取独立邻域辐射行。中心原生近天底观测及其重复映射在此留出。 |
| [`center_map`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_1.py#L41) | 在辐射空间更新中心解并返回后验协方差，两条中心观测各计一次。 |
| [`free_temperature`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_1.py#L56) | 2.1 直接采用自由中心解。2.2 在同一位置使用带边界目标。 |
| [`fit_swath`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_1.py#L61) | 按选定的终解方式运行两阶段反演。 |
| [`fit_swath_variants`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_1.py#L68) | 窗口和中心 MAP 各求一次，再独立完成各版本的终解与质控。 |
| [`fit_swath_variants.solve`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_1.py#L72) | 留出中心后用邻域构造先验，再交给各版本的中心求解器复用同一窗口信息。 |
| [`_finalize`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_1.py#L116) | 对一个方法独立验收，保留另一个方法仍有效的结果。 |

### [`slstr/slstr_lsct2_v2_2.py`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_2.py)

2.2：在中心后验求解阶段增加温差硬边界。

| 定义 | 行为与约束 |
|---|---|
| [`fit_swath`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_2.py#L22) | 复用与 2.1 相同的窗口和中心观测，以硬边界完成中心求解。 |
| [`record_bound_qa`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_2.py#L31) | 记录中心硬边界和数值裕度。 |
| [`bounded_temperature`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_2.py#L37) | 只在自由解越界时重求，两组分共同承担辐射残差。 |
| [`bounded_temperature.objective`](../python/stream-sensors/streamsensors/slstr/slstr_lsct2_v2_2.py#L48) | 同步返回缩放的 MAP 损失及温度梯度，避免优化器数值差分。 |

### [`slstr/slstr_lst.py`](../python/stream-sensors/streamsensors/slstr/slstr_lst.py)

SLSTR 分裂窗温度反演及单景、批量入口。

| 定义 | 行为与约束 |
|---|---|
| [`import_legacy_coefficients`](../python/stream-sensors/streamsensors/slstr/slstr_lst.py#L42) | 把旧版 15 列标定表转换为带版本的模型。 |
| [`retrieve_slstr_lst`](../python/stream-sensors/streamsensors/slstr/slstr_lst.py#L60) | 对辅助信息完整的 SLSTR-DATA 观测运行分裂窗模型。 |
| [`produce_slstr_lst`](../python/stream-sensors/streamsensors/slstr/slstr_lst.py#L83) | 处理并写出单个通过校验的 L2LST 地表温度产品。 |
| [`slstr_lst`](../python/stream-sensors/streamsensors/slstr/slstr_lst.py#L144) | 按年份处理重建后的 SLSTR-DATA 文件。 |

### [`slstr/slstr_merge.py`](../python/stream-sensors/streamsensors/slstr/slstr_merge.py)

SLSTR 将同组场景拼接为观测产品。

| 定义 | 行为与约束 |
|---|---|
| [`_year_directory`](../python/stream-sensors/streamsensors/slstr/slstr_merge.py#L19) | 按整数年份展开目录模板，并支持用户主目录缩写。 |
| [`_merge_products`](../python/stream-sensors/streamsensors/slstr/slstr_merge.py#L23) | 拒绝空场景列表，以第 8 通道亮温为主字段拼接各景观测。 |
| [`slstr_merge`](../python/stream-sensors/streamsensors/slstr/slstr_merge.py#L29) | 按日期和视角分组，将已投影场景拼接到同一网格。 |

### [`slstr/slstr_project.py`](../python/stream-sensors/streamsensors/slstr/slstr_project.py)

SLSTR 将场景观测对齐到目标网格。

| 定义 | 行为与约束 |
|---|---|
| [`_year_directory`](../python/stream-sensors/streamsensors/slstr/slstr_project.py#L24) | 按整数年份展开目录模板，并支持用户主目录缩写。 |
| [`_target_grid_indices`](../python/stream-sensors/streamsensors/slstr/slstr_project.py#L28) | 将有效源经纬度映射为目标行列号。 |
| [`_project_field`](../python/stream-sensors/streamsensors/slstr/slstr_project.py#L78) | 排除越界和非有限样本，按目标行列聚合后仅返回数值层。 |
| [`project_product`](../python/stream-sensors/streamsensors/slstr/slstr_project.py#L90) | 将单个重建后的观测产品投影到目标栅格。 |
| [`slstr_project`](../python/stream-sensors/streamsensors/slstr/slstr_project.py#L131) | 批量把重建后的观测对齐到指定网格。 |

### [`slstr/slstr_reconstruct.py`](../python/stream-sensors/streamsensors/slstr/slstr_reconstruct.py)

把控制点坐标、角度和云掩膜对齐到热通道。

| 定义 | 行为与约束 |
|---|---|
| [`_year_directory`](../python/stream-sensors/streamsensors/slstr/slstr_reconstruct.py#L18) | 按整数年份展开目录模板，并支持用户主目录缩写。 |
| [`slstr_reconstruct`](../python/stream-sensors/streamsensors/slstr/slstr_reconstruct.py#L22) | 将提取后的控制点场对齐至各产品的热通道网格。 |

### [`slstr/slstr_region.py`](../python/stream-sensors/streamsensors/slstr/slstr_region.py)

SLSTR 支持先裁剪观测或先反演再裁剪结果。

| 定义 | 行为与约束 |
|---|---|
| [`_resolve_inputs`](../python/stream-sensors/streamsensors/slstr/slstr_region.py#L32) | 递归展开目录或保留显式文件列表的顺序，过滤不存在的路径，空结果报错。 |
| [`slstr_data_region`](../python/stream-sensors/streamsensors/slstr/slstr_region.py#L44) | 在反演前拼接或裁剪已解码观测，建立统一研究区输入。 |
| [`slstr_result_region`](../python/stream-sensors/streamsensors/slstr/slstr_region.py#L67) | 在逐景反演后拼接或裁剪温度产品，建立研究区结果。 |

### [`slstr/slstr_scene_skip.py`](../python/stream-sensors/streamsensors/slstr/slstr_scene_skip.py)

按覆盖审查清单跳过指定场景中不可用的视角。

| 定义 | 行为与约束 |
|---|---|
| [`load_scene_skip`](../python/stream-sensors/streamsensors/slstr/slstr_scene_skip.py#L19) | 从覆盖检查记录读取各场景不可用的视角集合。 |
| [`is_useless`](../python/stream-sensors/streamsensors/slstr/slstr_scene_skip.py#L42) | 仅当本阶段所需的每个视角均不可用时才跳过该场景。 |

### [`slstr/slstr_unzip.py`](../python/stream-sensors/streamsensors/slstr/slstr_unzip.py)

按年执行 SLSTR 压缩包解包。

| 定义 | 行为与约束 |
|---|---|
| [`_year_directory`](../python/stream-sensors/streamsensors/slstr/slstr_unzip.py#L24) | 按整数年份展开目录模板，并支持用户主目录缩写。 |
| [`slstr_unzip`](../python/stream-sensors/streamsensors/slstr/slstr_unzip.py#L28) | 在选定的年度目录中批量解压 SLSTR 归档。 |

### [`slstr/swath.py`](../python/stream-sensors/streamsensors/slstr/swath.py)

SLSTR 条带坐标与观测角解码及双视角匹配。

| 定义 | 行为与约束 |
|---|---|
| [`decode_swath_coordinate`](../python/stream-sensors/streamsensors/slstr/swath.py#L12) | 同时支持有符号百分之一度编码和历史无符号负坐标偏移格式。 |
| [`read_swath_coordinates`](../python/stream-sensors/streamsensors/slstr/swath.py#L25) | 读取以度表示的像元经纬度，无效位置记为 NaN。 |
| [`read_swath_angle`](../python/stream-sensors/streamsensors/slstr/swath.py#L47) | 将浮点或旧版百分之一度 TIFF 中的角度统一解码为度。 |
| [`_unit_vectors`](../python/stream-sensors/streamsensors/slstr/swath.py#L87) | 将度制经纬度转换为单位球面三维坐标，避免经度跨界影响邻近判断。 |
| [`nadir_to_oblique`](../python/stream-sensors/streamsensors/slstr/swath.py#L93) | 为每个斜视像元寻找距离上限内最近的近天底观测。 |
| [`nadir_to_oblique.valid_coordinates`](../python/stream-sensors/streamsensors/slstr/swath.py#L108) | 同时检查纬度绝对值不超过 90°、经度绝对值不超过 180°。 |

### [`spatial.py`](../python/stream-sensors/streamsensors/spatial.py)

跨传感器共用的区域、投影、拼接和质量筛选。

| 定义 | 行为与约束 |
|---|---|
| [`bounds_mask`](../python/stream-sensors/streamsensors/spatial.py#L24) | 按西、南、东、北的经纬度边界顺序生成区域掩膜。 |
| [`study_area_window`](../python/stream-sensors/streamsensors/spatial.py#L50) | 同时返回最小外接窗口和精确的界内掩膜。 |
| [`_array_fields`](../python/stream-sensors/streamsensors/spatial.py#L62) | 枚举数据类中的数组字段，保留字段名以便同步处理各观测层。 |
| [`crop_observation`](../python/stream-sensors/streamsensors/spatial.py#L72) | 用经纬度范围裁剪 AATSR、SLSTR 或 MSG 观测。 |
| [`_pick`](../python/stream-sensors/streamsensors/spatial.py#L93) | 沿首轴按各像元独立选定的场景索引提取值。 |
| [`_first_finite`](../python/stream-sensors/streamsensors/spatial.py#L97) | 按输入顺序逐像元取首个有限样本，全部缺失时保留 NaN。 |
| [`mosaic_observations`](../python/stream-sensors/streamsensors/spatial.py#L105) | 拼接同网格场景，重叠处优先选用晴空且观测角小的像元。 |
| [`target_grid_indices`](../python/stream-sensors/streamsensors/spatial.py#L178) | 依据 GDAL 栅格的坐标参考和空间变换，将经纬度换算为行列号。 |
| [`_project_field`](../python/stream-sensors/streamsensors/spatial.py#L235) | 按目标格点分组累加有效样本并求均值，无样本格点保持 NaN。 |
| [`project_observation`](../python/stream-sensors/streamsensors/spatial.py#L253) | 对解码产品中与参考网格同形的数组统一投影。 |
| [`crop_temperature_product`](../python/stream-sensors/streamsensors/spatial.py#L293) | 裁剪含经纬度变量的 LST 或 LSCT 结果。 |
| [`mosaic_temperature_products`](../python/stream-sensors/streamsensors/spatial.py#L325) | 同网格温度产品重叠时逐像元选择质量较好的有效结果。 |
| [`resize_data`](../python/stream-sensors/streamsensors/spatial.py#L452) | 用 OpenCV 对输入数组执行指定方式的空间重采样。 |
| [`geo2lonlat`](../python/stream-sensors/streamsensors/spatial.py#L468) | 将投影坐标转为经纬度坐标（具体的投影坐标系由给定数据确定）。 |
| [`lonlat2geo`](../python/stream-sensors/streamsensors/spatial.py#L486) | 将纬度、经度参数重排为经度、纬度点对，再按数据集参考系转换投影坐标。 |
| [`geo2imagexy`](../python/stream-sensors/streamsensors/spatial.py#L507) | 根据GDAL的六 参数模型将给定的投影或地理坐标转为影像图上坐标（行列号）。 |
| [`imagexy2geo`](../python/stream-sensors/streamsensors/spatial.py#L521) | 根据GDAL的六参数模型将影像图上坐标（行列号）转为投影坐标或地理坐标（根据具体数据的坐标系统转换）。 |
| [`loc2map`](../python/stream-sensors/streamsensors/spatial.py#L535) | 将地理位置映射到栅格的行列索引。 |

### [`viirs/__init__.py`](../python/stream-sensors/streamsensors/viirs/__init__.py)

VIIRS 数据处理包入口。

### [`viirs/viirs_data.py`](../python/stream-sensors/streamsensors/viirs/viirs_data.py)

VIIRS 观测数据结构及辅助量读写。

| 定义 | 行为与约束 |
|---|---|
| [`ViirsDataProduct`](../python/stream-sensors/streamsensors/viirs/viirs_data.py#L25) | 将 VIIRS M15、M16 通道绑定到共享的双热红外数据契约。 |
| [`read_native_product`](../python/stream-sensors/streamsensors/viirs/viirs_data.py#L30) | 按 M15、M16 顺序读取预处理亮温，兼容带和不带 m 的字段别名。 |
| [`write_data_product`](../python/stream-sensors/streamsensors/viirs/viirs_data.py#L34) | 按 VIIRS 规范校验并写出包含场景元数据的双通道产品。 |
| [`read_data_product`](../python/stream-sensors/streamsensors/viirs/viirs_data.py#L38) | 按 VIIRS 规范恢复标准数据产品和可选辅助量。 |
| [`add_lst_auxiliary`](../python/stream-sensors/streamsensors/viirs/viirs_data.py#L42) | 合并地表温度反演所需的辅助字段，返回校验后的观测。 |

### [`viirs/viirs_extract.py`](../python/stream-sensors/streamsensors/viirs/viirs_extract.py)

VIIRS 提取观测字段并按日期写出。

| 定义 | 行为与约束 |
|---|---|
| [`viirs_extract`](../python/stream-sensors/streamsensors/viirs/viirs_extract.py#L7) | 按年月日筛选预处理观测，使用本传感器通道定义生成标准产品并遵循覆盖选项。 |

### [`viirs/viirs_lst.py`](../python/stream-sensors/streamsensors/viirs/viirs_lst.py)

VIIRS 分裂窗温度反演及单景、批量入口。

| 定义 | 行为与约束 |
|---|---|
| [`retrieve_viirs_lst`](../python/stream-sensors/streamsensors/viirs/viirs_lst.py#L7) | 对内存中的双通道产品调用共享分裂窗算法，不写文件。 |
| [`produce_viirs_lst`](../python/stream-sensors/streamsensors/viirs/viirs_lst.py#L11) | 处理单个输入文件，写出带算法版本与不确定度信息的温度产品。 |
| [`viirs_lst`](../python/stream-sensors/streamsensors/viirs/viirs_lst.py#L26) | 按日期批量运行单景反演，已有结果是否覆盖由调用方控制。 |

### [`viirs/viirs_merge.py`](../python/stream-sensors/streamsensors/viirs/viirs_merge.py)

VIIRS 将同组场景拼接为观测产品。

| 定义 | 行为与约束 |
|---|---|
| [`viirs_merge`](../python/stream-sensors/streamsensors/viirs/viirs_merge.py#L7) | 以第一热通道为主字段拼接观测，指定边界时在写出前裁剪。 |

### [`viirs/viirs_project.py`](../python/stream-sensors/streamsensors/viirs/viirs_project.py)

VIIRS 将场景观测对齐到目标网格。

| 定义 | 行为与约束 |
|---|---|
| [`project_viirs_product`](../python/stream-sensors/streamsensors/viirs/viirs_project.py#L9) | 单景投影要求显式指定目标网格；默认每块十万点，云比例阈值为零。 |
| [`viirs_project`](../python/stream-sensors/streamsensors/viirs/viirs_project.py#L24) | 将日期范围、目标网格和云判据交给共享投影流程，批量写出产品。 |

### [`viirs/viirs_region.py`](../python/stream-sensors/streamsensors/viirs/viirs_region.py)

VIIRS 支持先裁剪观测或先反演再裁剪结果。

| 定义 | 行为与约束 |
|---|---|
| [`viirs_data_region`](../python/stream-sensors/streamsensors/viirs/viirs_region.py#L7) | 在温度反演之前拼接双通道观测，并按指定范围裁剪。 |
| [`viirs_result_region`](../python/stream-sensors/streamsensors/viirs/viirs_region.py#L11) | 在温度反演之后拼接结果产品，按区域输出温度及质量信息。 |
