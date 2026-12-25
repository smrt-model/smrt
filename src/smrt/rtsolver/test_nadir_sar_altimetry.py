import numpy as np
import pytest

import smrt
from smrt import make_interface, make_model, make_snowpack
from smrt.core.terrain import TerrainInfo
from smrt.inputs import altimeter_list
from smrt.rtsolver.delay_doppler_model.landy19 import Landy19


@pytest.fixture
def reduced_cryosat2():  # reduce sensor to accelerate the computation.
    sensor = altimeter_list.cryosat2(force_circular_antenna=True)
    sensor.ngate = 8
    sensor.nominal_gate = 3
    sensor.ndoppler = 8
    return sensor


@pytest.fixture
def onelayer_snowpack():
    GO = make_interface("geometrical_optics_backscatter", roughness_rms=0.005, corr_length=0.10)

    sp = make_snowpack(
        thickness=[1], microstructure_model="exponential", density=300, corr_length=200e-6, temperature=273, surface=GO
    )
    sp.terrain_info = TerrainInfo(sigma_surface=0.2)
    return sp


def make_altim_model(delay_doppler_model, **kwargs):
    return make_model(
        "iba", "nadir_sar_altimetry", rtsolver_options=dict(delay_doppler_model=delay_doppler_model, **kwargs)
    )


def test_dinardo18(reduced_cryosat2, onelayer_snowpack):
    m = make_altim_model("dinardo18")

    m.run(reduced_cryosat2, onelayer_snowpack)


def test_ray15(reduced_cryosat2, onelayer_snowpack):
    m = make_altim_model("ray15", oversampling_time=1, oversampling_doppler=1)

    m.run(reduced_cryosat2, onelayer_snowpack)


def test_buchhaupt18(reduced_cryosat2, onelayer_snowpack):
    m = make_altim_model("buchhaupt18", oversampling_time=1, oversampling_doppler=4)  # oversampling_doppler must be >=4

    m.run(reduced_cryosat2, onelayer_snowpack)


def test_halimi14(reduced_cryosat2, onelayer_snowpack):
    m = make_altim_model("halimi14", oversampling_time=1, oversampling_doppler=1)

    m.run(reduced_cryosat2, onelayer_snowpack)


def test_wingham04(reduced_cryosat2, onelayer_snowpack):
    m = make_altim_model("wingham04", oversampling_time=1, oversampling_doppler=1)

    m.run(reduced_cryosat2, onelayer_snowpack)


def test_wingham18(reduced_cryosat2, onelayer_snowpack):
    m = make_altim_model("wingham18", oversampling_time=1, oversampling_doppler=1)

    m.run(reduced_cryosat2, onelayer_snowpack)


def test_landy19(reduced_cryosat2, onelayer_snowpack):
    pytest.importorskip("finufft")

    # fixed seed for reproducibility; the run must be sequential, otherwise the DEM is drawn in a worker process
    smrt.core.terrain.random_generator = np.random.default_rng(0)

    m = make_altim_model(
        "landy19", oversampling_time=1, oversampling_doppler=1, delay_doppler_model_options=dict(grid_space=500)
    )
    res = m.run(reduced_cryosat2, onelayer_snowpack, parallel_computation=False)
    print(res.waveform())
    np.testing.assert_allclose(
        res.waveform(),
        np.array(
            [
                3.618427e-21,
                2.329779e-20,
                3.513094e-20,
                2.492338e-20,
                2.325462e-20,
                1.639289e-20,
                4.500541e-22,
                2.551174e-22,
            ]
        ),
        rtol=1e-6,
    )


def test_boy17(reduced_cryosat2, onelayer_snowpack):
    m = make_altim_model(
        "boy17", oversampling_time=1, oversampling_doppler=1, delay_doppler_model_options=dict(grid_space=300)
    )

    m.run(reduced_cryosat2, onelayer_snowpack)


def test_landy19_local_slope_flat_dem(reduced_cryosat2, onelayer_snowpack):
    pytest.importorskip("finufft")
    onelayer_snowpack.terrain_info = TerrainInfo(sigma_surface=0)  # flat DEM

    def run(use_local_slope):
        m = make_altim_model(
            "landy19",
            oversampling_time=1,
            oversampling_doppler=1,
            delay_doppler_model_options=dict(grid_space=500, use_local_slope=use_local_slope),
        )
        return m.run(reduced_cryosat2, onelayer_snowpack, parallel_computation=False).delay_doppler_map()

    ddm_slope = run(True)
    ddm_noslope = run(False)

    np.testing.assert_allclose(ddm_slope.values, ddm_noslope.values, rtol=1e-6)


def test_landy19_sigma0func_vs_constant_sigma0(reduced_cryosat2, onelayer_snowpack):
    pytest.importorskip("finufft")

    class Landy19ConstantSigma0Func(Landy19):
        # sigma0func branch, with sigma0 functions frozen to their nadir value
        def delay_doppler_map_with_sigma0func(self, terrain_info, sigma0=1):
            sigma0 = [float(s(np.array([1.0]))[0]) if callable(s) else s for s in sigma0]
            return super().delay_doppler_map_with_sigma0func(terrain_info=terrain_info, sigma0=sigma0)

    class Landy19NoSigma0Func(Landy19):
        # hide the sigma0func method to force the constant-sigma0 branch of the solver
        def __getattribute__(self, name):
            if name == "delay_doppler_map_with_sigma0func":
                raise AttributeError(name)
            return super().__getattribute__(name)

        def delay_doppler_map(self, terrain_info):
            return Landy19.delay_doppler_map_with_sigma0func(self, terrain_info=terrain_info, sigma0=1)

    def run(ddm_class):
        m = make_altim_model(
            ddm_class,
            oversampling_time=1,
            oversampling_doppler=1,
            delay_doppler_model_options=dict(grid_space=500),
        )
        smrt.core.terrain.random_generator = np.random.default_rng(0)  # same DEM for both runs
        return m.run(reduced_cryosat2, onelayer_snowpack, parallel_computation=False).delay_doppler_map()

    res_cst = run(Landy19ConstantSigma0Func).values
    res_nosigma0 = run(Landy19NoSigma0Func).values

    assert np.any(res_cst > 0)
    np.testing.assert_allclose(res_cst, res_nosigma0, rtol=1e-6)


def test_geometrical_optics_with_mean_square_slope(reduced_cryosat2, onelayer_snowpack):
    # roughness_rms is None when the interface is only defined by mean_square_slope
    m = make_altim_model("dinardo18")

    def run(**kwargs):
        onelayer_snowpack.interfaces[0] = make_interface("geometrical_optics", **kwargs)
        return m.run(reduced_cryosat2, onelayer_snowpack).waveform()

    waveform = run(mean_square_slope=0.02)
    assert np.sum(waveform) > 0

    # same slope, and rough enough for the coherent echo to vanish
    np.testing.assert_allclose(waveform, run(roughness_rms=0.05, corr_length=0.5))
