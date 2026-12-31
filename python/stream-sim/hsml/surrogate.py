"""StreamSim 神经代理：把引擎模拟的“参数 → 类别均值观测向量”映射学成一个可微的小 MLP 集成。

结构：y = A·u + MLP(u)（线性旁路 + SiLU MLP，输出已按训练集标准化）。线性旁路让少量样本下的
一阶响应更稳；SiLU 处处可微，反演的雅可比不会出现 ReLU 的折点。K 个成员用不同初始化与自助重采样，
成员间离散度是认知不确定度的粗略指标（不是校准过的预测区间，真实误差以独立测试集为准）。

用途与边界：
- 允许：大规模参数扫描、反演的梯度与初值、不确定度传播、预览；
- 不允许：替代引擎给出最终产品。反演结果必须回到引擎复核（inversion.refine_with_engine）。
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn

from . import params as P


def load_jsonl(path: str | Path, include_unconverged: bool = False) -> dict:
    """include_unconverged：保留整次运行未全部收敛的样本。日循环里下午少数节点在 60 次（引擎上限 100 次）
    耦合迭代内不收敛，原因是个别面元在 2 W m-2 阈值附近振荡；实测 60 与 100 次的类别均值差 < 5e-5 K、
    < 5e-4 W m-2，所以这类样本对类别均值观测是可用的。"""
    with Path(path).open(encoding="utf-8-sig") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError(f"{path}: 没有样本")
    parameter_names = list(rows[0]["theta"])
    P.set_space_for(parameter_names)
    smc_index = parameter_names.index("bsm_smc") if "bsm_smc" in parameter_names else None
    legacy_count = 0
    names = rows[0]["names"]
    seen = set()
    for row in rows:
        index = row["id"]
        if type(index) is not int or index < 0 or index in seen:
            raise ValueError(f"{path}: 无效或重复的样本 id {index}")
        if row["names"] != names or len(row["y"]) != len(names):
            raise ValueError(f"{path}: 样本 {index} 输出 names 或数量不一致")
        if list(row["theta"]) != parameter_names or len(row["u"]) != len(parameter_names):
            raise ValueError(f"{path}: 样本 {index} 参数顺序或数量不一致")
        if smc_index is not None:
            unit = row.get("soilMoistureUnit")
            if unit not in ("m3/m3", "%"):
                raise ValueError(f"{path}: 样本 {index} 缺少明确的 soilMoistureUnit，不能推断 bsm_smc 单位")
            value = float(row["theta"]["bsm_smc"]) / (100.0 if unit == "%" else 1.0)
            legacy_count += int(unit == "%")
            # 只使用归一化 u 训练；物理量校验避免旧样本被错误标注单位。
            u = float(row["u"][smc_index])
            if not 0.0 <= u <= 1.0 or not np.isclose(value, P.BY_NAME["bsm_smc"].from_unit(u)):
                raise ValueError(f"{path}: 样本 {index} 的 bsm_smc 与归一化坐标不一致")
        seen.add(index)
    if legacy_count:
        warnings.warn(f"{path}: 已将 {legacy_count} 条旧样本的 bsm_smc 从 % 转为 m3/m3 校验", stacklevel=2)
    if not include_unconverged:
        rows = [r for r in rows if r.get("converged", True)]   # 未收敛点不进训练/测试
    if not rows:
        raise ValueError(f"{path}: 没有可用的收敛样本")
    rows.sort(key=lambda r: r["id"])
    return {
        "u": np.array([r["u"] for r in rows], dtype=np.float64),
        "y": np.array([r["y"] for r in rows], dtype=np.float64),
        "names": names,
        "param_names": parameter_names,
        "ids": [r["id"] for r in rows],
    }


# 将完整缓存内容写入同目录临时文件后再替换目标。
def _publish_cache_file(path: Path, data: bytes) -> None:
    stream = NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


# 保存交叉验证残差，同时记录观测字段顺序、权重和残差文件摘要。
def save_cv_residuals(directory: Path, names: list[str], residuals: np.ndarray) -> None:
    stream = BytesIO()
    np.save(stream, residuals, allow_pickle=False)
    data = stream.getvalue()
    metadata = {
        "names": names,
        "weights_sha256": sha256((directory / "surrogate.pt").read_bytes()).hexdigest(),
        "residuals_sha256": sha256(data).hexdigest(),
    }
    _publish_cache_file(directory / "cv_residuals.npy", data)
    _publish_cache_file(directory / "cv_residuals.json", json.dumps(metadata).encode("utf-8"))


# 仅复用字段、权重摘要、数据摘要、形状和有限性均匹配的残差缓存。
def load_cv_residuals(directory: Path, names: list[str]) -> np.ndarray | None:
    try:
        metadata = json.loads((directory / "cv_residuals.json").read_text(encoding="utf-8"))
        data = (directory / "cv_residuals.npy").read_bytes()
        weights_sha256 = sha256((directory / "surrogate.pt").read_bytes()).hexdigest()
        if metadata != {"names": names, "weights_sha256": weights_sha256,
                        "residuals_sha256": sha256(data).hexdigest()}:
            return None
        result = np.load(BytesIO(data), allow_pickle=False)
    except (FileNotFoundError, ValueError, EOFError):
        return None
    if result.ndim != 2 or result.shape[1] != len(names) or not np.isfinite(result).all():
        return None
    return result


# 用线性直连支路和非线性多层感知机共同预测标准化观测。
class Net(nn.Module):
    # 按给定深度和宽度构造非线性支路，另建无偏置的输入到输出直连层。
    def __init__(self, d_in: int, d_out: int, width: int = 96, depth: int = 3):
        super().__init__()
        layers: list[nn.Module] = []
        d = d_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        layers.append(nn.Linear(d, d_out))
        self.mlp = nn.Sequential(*layers)
        self.skip = nn.Linear(d_in, d_out, bias=False)

    # 把单位区间映射到以零为中心的坐标，再将两条支路的输出相加。
    def forward(self, u):                       # u ∈ [0,1]^d
        z = 2.0 * u - 1.0
        return self.skip(z) + self.mlp(z)


@dataclass
class Surrogate:
    """K 个成员 + 输出标准化。predict 返回物理单位。"""
    nets: list[Net]
    y_mean: torch.Tensor
    y_std: torch.Tensor
    names: list[str]
    param_names: list[str]

    # 按首轴堆叠各成员的标准化预测，保留样本与观测维。
    def standardized(self, u: torch.Tensor) -> torch.Tensor:
        return torch.stack([n(u) for n in self.nets], dim=0)           # (K, ..., m)

    def mean_fn(self, u: torch.Tensor) -> torch.Tensor:
        """集成均值，物理单位，对 u 可微。"""
        return self.standardized(u).mean(0) * self.y_std + self.y_mean

    # 关闭梯度跟踪，返回原始观测尺度上的集成均值和标准差。
    def predict(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            s = self.standardized(torch.as_tensor(np.atleast_2d(u), dtype=self.y_mean.dtype))
            mean = s.mean(0) * self.y_std + self.y_mean
            std = s.std(0, unbiased=False) * self.y_std
        return mean.numpy(), std.numpy()

    # 同步转换所有成员和输出标准化统计量的数据类型，返回当前实例。
    def to(self, dtype):
        self.nets = [n.to(dtype) for n in self.nets]
        self.y_mean, self.y_std = self.y_mean.to(dtype), self.y_std.to(dtype)
        return self

    # -- 保存/读取 ----------------------------------------------------------------------------
    # 分别保存代理集成权重和元数据，使加载端能够恢复模型及字段顺序。
    def save(self, directory: str | Path, metrics: dict | None = None, extra: dict | None = None) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save({"states": [n.state_dict() for n in self.nets], "y_mean": self.y_mean, "y_std": self.y_std,
                    "shape": [self.nets[0].skip.in_features, self.nets[0].skip.out_features,
                              self.nets[0].mlp[0].out_features, (len(self.nets[0].mlp) - 1) // 2]},
                   directory / "surrogate.pt")
        meta = {"names": self.names, "param_names": self.param_names,
                "params": [{"name": p.name, "lo": p.lo, "hi": p.hi, "log": p.log, "unit": p.unit, "role": p.role}
                           for p in P.PARAMS if p.name in self.param_names],
                "members": len(self.nets), "metrics": metrics or {}, **(extra or {})}
        (directory / "surrogate.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    # 按保存的权重和元数据重建代理集成及输入输出字段顺序。
    @staticmethod
    def load(directory: str | Path) -> "Surrogate":
        directory = Path(directory)
        blob = torch.load(directory / "surrogate.pt", map_location="cpu", weights_only=False)
        d_in, d_out, width, depth = blob["shape"]
        nets = []
        for state in blob["states"]:
            net = Net(d_in, d_out, width, depth)
            net.load_state_dict(state)
            net.eval()
            nets.append(net)
        meta = P.moisture_metadata(json.loads((directory / "surrogate.json").read_text(encoding="utf-8")))
        P.set_space_for(meta["param_names"])
        return Surrogate(nets, blob["y_mean"], blob["y_std"], meta["names"], meta["param_names"])


def train(u: np.ndarray, y: np.ndarray, names: list[str], members: int = 5, epochs: int = 6000,
          lr: float = 5e-3, weight_decay: float = 1e-4, width: int = 96, depth: int = 3, seed: int = 0,
          bootstrap: bool = True, verbose: bool = True) -> Surrogate:
    """全批量 Adam + 余弦退火。样本只有几百个，一个成员在 CPU 上几十秒。"""
    torch.set_num_threads(4)
    ut = torch.as_tensor(u, dtype=torch.float32)
    y_mean = torch.as_tensor(y.mean(0), dtype=torch.float32)
    y_std = torch.as_tensor(np.maximum(y.std(0), 1e-6), dtype=torch.float32)
    yt = (torch.as_tensor(y, dtype=torch.float32) - y_mean) / y_std
    nets = []
    n = ut.shape[0]
    for k in range(members):
        g = torch.Generator().manual_seed(seed * 1000 + k)
        torch.manual_seed(seed * 1000 + k)
        idx = torch.randint(0, n, (n,), generator=g) if bootstrap and k > 0 else torch.arange(n)
        net = Net(ut.shape[1], yt.shape[1], width, depth)
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 1e-3)
        for ep in range(epochs):
            opt.zero_grad(set_to_none=True)
            loss = torch.mean((net(ut[idx]) - yt[idx]) ** 2)
            loss.backward()
            opt.step()
            sched.step()
        net.eval()
        nets.append(net)
        if verbose:
            with torch.no_grad():
                print(f"  成员 {k + 1}/{members}：训练集标准化 MSE {torch.mean((net(ut) - yt) ** 2).item():.3e}", flush=True)
    return Surrogate(nets, y_mean, y_std, names, list(P.NAMES))


def evaluate(model: Surrogate, u: np.ndarray, y: np.ndarray) -> dict:
    """独立测试集上的误差，物理单位。目标：温度 0.1 K，通量 0.25 W m-2（类别均值口径）。"""
    mean, spread = model.predict(u)
    err = mean - y
    names = model.names
    is_temp = np.array([n.endswith((".T", ".Tsun", ".Tsh")) for n in names])
    target = np.where(is_temp, 0.1, 0.25)
    rmse = np.sqrt((err ** 2).mean(0))
    return {
        "n_test": int(len(u)),
        "rmse": {n: float(v) for n, v in zip(names, rmse)},
        "max_abs": {n: float(v) for n, v in zip(names, np.abs(err).max(0))},
        "ensemble_spread_mean": {n: float(v) for n, v in zip(names, spread.mean(0))},
        "target": {n: float(v) for n, v in zip(names, target)},
        "within_target_fraction": {n: float((np.abs(err[:, i]) <= target[i]).mean()) for i, n in enumerate(names)},
        "summary": {
            "rmse_temperature_median_K": float(np.median(rmse[is_temp])),
            "rmse_temperature_max_K": float(rmse[is_temp].max()),
            "rmse_flux_median_W_m2": float(np.median(rmse[~is_temp])),
            "rmse_flux_max_W_m2": float(rmse[~is_temp].max()),
        },
    }


def cross_validated_residuals(u: np.ndarray, y: np.ndarray, names: list[str], folds: int = 5, members: int = 3,
                              seed: int = 0, **train_kwargs) -> np.ndarray:
    """K 折交叉验证的样本外残差（预测 − 引擎），形状同 y。只用训练集，不碰测试集。

    用它估计代理误差的协方差（反演似然里的模型误差项）。每折用 members 个成员的小集成，
    比最终 5 成员模型略差，所以估计偏保守。"""
    n = len(u)
    order = np.random.default_rng(seed).permutation(n)
    residuals = np.zeros_like(y)
    for k, hold in enumerate(np.array_split(order, folds)):
        keep = np.setdiff1d(np.arange(n), hold)
        m = train(u[keep], y[keep], names, members=members, seed=seed + 17 * (k + 1), verbose=False, **train_kwargs)
        residuals[hold] = m.predict(u[hold])[0] - y[hold]
    return residuals


def model_error_covariance(residuals: np.ndarray, shrink: bool = True) -> np.ndarray:
    """代理误差协方差 E[r rᵀ]（不减均值：系统偏差也算误差）。

    shrink=True 时把相关矩阵向单位阵收缩（Schäfer & Strimmer 2005 的解析强度）：样本数少于或接近输出
    维数时（日循环 576 维、百余样本）样本协方差秩亏且噪声大，收缩后仍正定、对角（各输出方差）不变；
    样本充足时强度自动趋近 0。"""
    n, m = residuals.shape
    second = residuals.T @ residuals / n
    if not shrink or n < 3:
        return second
    sd = np.sqrt(np.maximum(np.diag(second), 1e-30))
    x = residuals / sd                                     # 按 RMS 标准化（与不减均值的口径一致）
    corr = x.T @ x / n
    # Var(r_ij) 的无偏估计：w_kij = x_ki x_kj，Var = n/(n-1)^3 Σ_k (w_kij − w̄_ij)²
    sum_w2 = (x ** 2).T @ (x ** 2)
    var_r = n / (n - 1) ** 3 * (sum_w2 - n * corr ** 2)
    off = ~np.eye(m, dtype=bool)
    denom = float((corr[off] ** 2).sum())
    lam = 1.0 if denom <= 0 else float(np.clip(var_r[off].sum() / denom, 0.0, 1.0))
    shrunk = corr * (1.0 - lam)
    np.fill_diagonal(shrunk, 1.0)
    model_error_covariance.last_shrinkage = lam            # 供报告读取
    return shrunk * np.outer(sd, sd)


model_error_covariance.last_shrinkage = float("nan")


def export_onnx(model: Surrogate, path: str | Path, check_u: np.ndarray | None = None) -> float:
    """导出 ONNX：输入 u (N, d) float32；输出 mean、std（集成均值与成员标准差，物理单位）。
    返回与 PyTorch 的最大绝对差（用 onnxruntime 复核）。"""

    # 把集成与反标准化组合为可导出的单个网络模块。
    class Wrapper(nn.Module):
        # 注册所有成员网络，并把训练均值和标准差设为非训练缓冲区。
        def __init__(self, m: Surrogate):
            super().__init__()
            self.nets = nn.ModuleList(m.nets)
            self.register_buffer("y_mean", m.y_mean)
            self.register_buffer("y_std", m.y_std)

        # 同时返回物理尺度的均值和标准差，开方前加微小正数以稳定零方差。
        def forward(self, u):
            s = torch.stack([n(u) for n in self.nets], dim=0)
            mean = s.mean(0)
            var = ((s - mean) ** 2).mean(0)
            return mean * self.y_std + self.y_mean, torch.sqrt(var + 1e-12) * self.y_std

    wrapper = Wrapper(model).eval()
    d = len(model.param_names)
    dummy = torch.zeros(2, d, dtype=torch.float32)
    torch.onnx.export(wrapper, (dummy,), str(path), input_names=["u"], output_names=["mean", "std"],
                      dynamic_axes={"u": {0: "n"}, "mean": {0: "n"}, "std": {0: "n"}}, opset_version=17, dynamo=False)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    probe = (check_u if check_u is not None else np.random.default_rng(0).random((16, d))).astype(np.float32)
    o_mean, o_std = sess.run(["mean", "std"], {"u": probe})
    with torch.no_grad():
        t_mean, t_std = wrapper(torch.as_tensor(probe))
    return float(max(np.abs(o_mean - t_mean.numpy()).max(), np.abs(o_std - t_std.numpy()).max()))
