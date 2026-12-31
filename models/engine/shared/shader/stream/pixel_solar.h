// ==========================================================================
// 文件：pixel_solar.h
// 功能：NREL SPA 的站心部分（按像元：时角、视差、站心赤纬 / 时角、高度角、大气折射、天顶角与方位角）——GLSL / C++ 单源核
//   （2026-12-12，像元引擎完整 GPU 版本，方案步 6：SPA 拆成“按时刻”（CPU，儒略日与地心赤经赤纬须 double）+“按像元站心”）。
//   C++ 端由 physics/pixel_kernels.h 在 pxd 里包含，shared/imaging/physics/spa.cpp 的 spa_calculate 调用它（与原式逐位相同，
//   tests/stream/pixel_kernel_check 的 spa.* 指纹守住）；GLSL 端由能量平衡的前置核包含（float）。
//   各函数与 spa.cpp 同名函数逐句对应（Reda & Andreas 2004/2008）。
// ==========================================================================
#ifndef PIXEL_SOLAR_H
#define PIXEL_SOLAR_H

#ifndef __cplusplus
#ifndef PX_DATAN
#define PX_DATAN(x) atan(x)
#endif
#ifndef PX_DASIN
#define PX_DASIN(x) asin(x)
#endif
#ifndef PX_DATAN2
#define PX_DATAN2(y, x) atan(y, x)
#endif
#ifndef PX_DFLOOR
#define PX_DFLOOR(x) floor(x)
#endif
#endif

#define PXSUN_PI 3.1415926535897932384626433832795028841971
#define PXSUN_RADIUS 0.26667

// 一个时刻的地心量（spa.cpp calculate_geocentric_sun_right_ascension_and_declination 的结果，CPU 按时刻算一次）：
// 视恒星时 nu、地心赤经 alpha、赤纬 delta（度）、日地距离 r（AU）。
struct PxSunGeo {
    PX_D nu;
    PX_D alpha;
    PX_D delta;
    PX_D r;
};

// 站心各中间量（spa_data 的同名字段）。
struct PxSunTopo {
    PX_D h;
    PX_D xi;
    PX_D delAlpha;
    PX_D deltaPrime;
    PX_D alphaPrime;
    PX_D hPrime;
    PX_D e0;
    PX_D delE;
    PX_D e;
    PX_D zenith;
    PX_D azimuth180;
    PX_D azimuth;
};

// 将弧度转换为太阳位置产品使用的角度。
PX_FN PX_D pxsun_rad2deg(PX_D radians) { return (PX_D(180.0) / PX_D(PXSUN_PI)) * radians; }
// 将度数转换成站心三角运算所需的弧度。
PX_FN PX_D pxsun_deg2rad(PX_D degrees) { return (PX_D(PXSUN_PI) / PX_D(180.0)) * degrees; }

// 按 360° 周期归约方位角，负角度折返至同一周内。
PX_FN PX_D pxsun_limitDegrees(PX_D degrees)
{
    PX_D limited;
    degrees /= PX_D(360.0);
    limited = PX_D(360.0) * (degrees - PX_DFLOOR(degrees));
    if (limited < PX_D(0.0)) limited += PX_D(360.0);
    return limited;
}

// 站心计算（spa_calculate 的第 3–4 步）。elevation 为海拔（m），pressure（hPa）、temperature（°C）为折射用的气象。
PX_FN PxSunTopo pxsun_topocentric(PX_IN(PxSunGeo) g, PX_D latitude, PX_D longitude, PX_D elevation, PX_D pressure, PX_D temperature,
                                  PX_D atmosRefract)
{
    PxSunTopo t;
    // observer_hour_angle、sun_equatorial_horizontal_parallax
    t.h = pxsun_limitDegrees(g.nu + longitude - g.alpha);
    t.xi = PX_D(8.794) / (PX_D(3600.0) * g.r);
    // sun_right_ascension_parallax_and_topocentric_dec
    {
        PX_D latRad = pxsun_deg2rad(latitude);
        PX_D xiRad = pxsun_deg2rad(t.xi);
        PX_D hRad = pxsun_deg2rad(t.h);
        PX_D deltaRad = pxsun_deg2rad(g.delta);
        PX_D u = PX_DATAN(PX_D(0.99664719) * PX_DTAN(latRad));
        PX_D y = PX_D(0.99664719) * PX_DSIN(u) + elevation * PX_DSIN(latRad) / PX_D(6378140.0);
        PX_D x = PX_DCOS(u) + elevation * PX_DCOS(latRad) / PX_D(6378140.0);
        PX_D deltaAlphaRad = PX_DATAN2(-x * PX_DSIN(xiRad) * PX_DSIN(hRad), PX_DCOS(deltaRad) - x * PX_DSIN(xiRad) * PX_DCOS(hRad));
        t.deltaPrime = pxsun_rad2deg(PX_DATAN2((PX_DSIN(deltaRad) - y * PX_DSIN(xiRad)) * PX_DCOS(deltaAlphaRad),
                                               PX_DCOS(deltaRad) - x * PX_DSIN(xiRad) * PX_DCOS(hRad)));
        t.delAlpha = pxsun_rad2deg(deltaAlphaRad);
    }
    // topocentric_sun_right_ascension、topocentric_local_hour_angle
    t.alphaPrime = g.alpha + t.delAlpha;
    t.hPrime = t.h - t.delAlpha;
    // topocentric_elevation_angle
    {
        PX_D latRad = pxsun_deg2rad(latitude);
        PX_D deltaPrimeRad = pxsun_deg2rad(t.deltaPrime);
        t.e0 = pxsun_rad2deg(PX_DASIN(PX_DSIN(latRad) * PX_DSIN(deltaPrimeRad) + PX_DCOS(latRad) * PX_DCOS(deltaPrimeRad) * PX_DCOS(pxsun_deg2rad(t.hPrime))));
    }
    // atmospheric_refraction_correction
    t.delE = PX_D(0.0);
    if (t.e0 >= -PX_D(1.0) * (PX_D(PXSUN_RADIUS) + atmosRefract))
        t.delE = (pressure / PX_D(1010.0)) * (PX_D(283.0) / (PX_D(273.0) + temperature)) * PX_D(1.02) /
                 (PX_D(60.0) * PX_DTAN(pxsun_deg2rad(t.e0 + PX_D(10.3) / (t.e0 + PX_D(5.11)))));
    // topocentric_elevation_angle_corrected、topocentric_zenith_angle
    t.e = t.e0 + t.delE;
    t.zenith = PX_D(90.0) - t.e;
    // topocentric_azimuth_angle_neg180_180、topocentric_azimuth_angle_zero_360
    {
        PX_D hPrimeRad = pxsun_deg2rad(t.hPrime);
        PX_D latRad = pxsun_deg2rad(latitude);
        t.azimuth180 = pxsun_rad2deg(PX_DATAN2(PX_DSIN(hPrimeRad), PX_DCOS(hPrimeRad) * PX_DSIN(latRad) - PX_DTAN(pxsun_deg2rad(t.deltaPrime)) * PX_DCOS(latRad)));
    }
    t.azimuth = t.azimuth180 + PX_D(180.0);
    return t;
}

#endif
