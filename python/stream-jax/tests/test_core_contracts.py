# 检查三引擎设置的加载、缓存、阻尼和物理量契约。
import pytest

from streamjax.core.settings import ENGINES, SettingsError, check, default_settings, load
from streamjax.core.variables import variables


# 核查分层配置优先级及错误类型的拒绝行为。
def test_settings_layer_precedence_and_type_errors(tmp_path):
    user = tmp_path / "user.toml"
    user.write_text("[common.const]\ncp_air = 1010\n[hs.const]\ncp_air = 1015\n[fe.const]\ncp_air = 1020\n",
                    encoding="utf-8")
    assert load("fe", user).const.cp_air == 1020
    assert load("ve", user).const.cp_air == 1015
    assert load("st", user).const.cp_air == 1010
    overrides = {"const.cp_air": 1040}
    settings = load("fe", user, overrides=overrides)
    assert settings["const.cp_air"] == 1040
    assert settings.origin("const.cp_air") == "overrides"
    with pytest.raises(SettingsError) as error:
        load("fe", overrides={"const.cp_air": False, "const.unregistered": 1})
    assert "default is number" in str(error.value)
    assert "unknown key 'const.unregistered'" in str(error.value)
    assert check() == []


# 修改取回的列表不能破坏缓存设置。
def test_cached_settings_cannot_be_mutated_through_list_values():
    key = "control.damping_other"
    settings = default_settings("ve")
    expected = settings.schedule(key, 0)
    inputs = [settings[key], settings.control.damping_other, settings.get(key),
              settings.flat()[key], settings.section("control")["damping_other"]]
    try:
        for value in inputs:
            value[0][1] = -1
            assert default_settings("ve").schedule(key, 0) == expected
    finally:
        default_settings.cache_clear()

    override = [[8, .7], [float("inf"), .3]]
    custom = load("ve", overrides={key: override})
    override[0][1] = -1
    assert custom.schedule(key, 0) == .7
    assert custom.schedule(key, 8) == .3


# 非法阻尼序列应在加载时被拒绝。
@pytest.mark.parametrize("schedule", [[], [[8, "invalid"], [float("inf"), .3]],
                                       [[8, .7], [4, .3], [float("inf"), .2]],
                                       [[8, .7], [float("-inf"), .3]]])
def test_invalid_damping_schedule_is_rejected_at_load(schedule):
    key = "control.damping_other"
    with pytest.raises(SettingsError, match=key):
        load("ve", overrides={key: schedule})


# 检查有限尾值覆盖和默认阻尼序列的合法性。
def test_damping_schedule_allows_finite_override_tail_and_checks_defaults(tmp_path):
    key = "control.damping_leaf"
    custom = load("fe", overrides={key: [[2, .7], [5, .3]]})
    assert [custom.schedule(key, i) for i in (0, 2, 5)] == [.7, .3, .3]

    defaults = tmp_path / "defaults.toml"
    defaults.write_text('[meta]\ncategories = ["control"]\n'
                        '[fe.control]\ndamping_leaf = [["wrong", 0.5]]\n', encoding="utf-8")
    assert any(key in problem for problem in check(defaults))
    with pytest.raises(SettingsError, match=key):
        load("fe", defaults=defaults)


# 确认各引擎别名指向带单位的规范量且映射不可改写。
def test_engine_aliases_reference_canonical_quantities_with_units():
    canonical = variables()
    for engine in ENGINES:
        aliases = default_settings(engine).section("names")
        assert aliases.keys() <= canonical.keys(), (engine, sorted(aliases.keys() - canonical.keys()))
        assert all(aliases.values())
    assert canonical["t_hist"].unit == "K"
    assert canonical["es_leaf"].unit == "hPa"
    assert canonical["dg_dt"].unit == "W m-2 K-1"
    assert canonical["vcmax25"].unit == "µmol m-2 s-1"
    with pytest.raises(TypeError):
        canonical["t"] = canonical["ea"]
