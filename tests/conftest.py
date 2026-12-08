"""
Pytest configuration for so3lr tests.

Adds a --full option that also runs the tests marked @pytest.mark.slow, which
are skipped by default.

Adds a --shard i/n option that splits a run into duration-balanced slices, used
by CI to keep any single job well under the runner's practical wall-clock and
memory ceiling.
"""
import logging

import jax
import pytest

# Measured wall-clock seconds, used to (a) order slow tests first and (b) balance
# --shard slices. They only need to be roughly right, since both consumers care
# about relative size.
#
# This table needs to be manually maintained by developers as new tests are added
# and timings are collected. A test that is missing here is assumed to cost
# DEFAULT_TEST_DURATION, which is deliberately non-zero so unknown tests still
# get spread across shards instead of piling into shard 1.
KNOWN_SLOW_TEST_DURATIONS = {
    # tests/test_integration.py
    'tests/test_integration.py::test_integration_case[kspace_electrostatics_p3m]': 41.0,
    'tests/test_integration.py::test_integration_case[restart_ensemble_change]': 38.0,
    'tests/test_integration.py::test_integration_case[restart_checkpoint]': 34.0,
    'tests/test_integration.py::test_integration_case[npt_ensemble]': 24.0,
    'tests/test_integration.py::test_integration_case[initial_velocities]': 24.0,
    'tests/test_integration.py::test_integration_case[cylinder_restraint_nvt]': 21.0,
    'tests/test_integration.py::test_integration_case[nvt_langevin]': 20.0,
    'tests/test_integration.py::test_integration_case[observables]': 15.0,
    'tests/test_integration.py::test_integration_case[nve_ensemble]': 13.0,
    'tests/test_integration.py::TestSO3LRCLIOptions::test_nvt_with_relax': 26.0,
    'tests/test_integration.py::TestSO3LRCLISubcommands::test_opt_subcommand': 14.0,
    # other suites
    # CLI subprocess runs: the shared `so3lr nvt` runs land on whichever test
    # asks for them first.
    'tests/test_charge_embed_override.py::TestChargeEmbedOverrideCLI::test_settings_yaml_route': 63.0,
    'tests/test_charge_embed_override.py::TestChargeEmbedOverrideCLI::test_command_line_flag_changes_the_run': 1.0,
    'tests/test_charge_embed_override.py::TestChargeEmbedOverrideCLI::test_command_line_flag_matches_settings_yaml': 1.0,
    'tests/test_cli_train.py::test_cli_train_forces_and_energy_with_lse_shifts': 54.0,
    'tests/test_cli_train.py::test_cli_train_water_pbc_with_long_range': 50.0,
    'tests/test_cli_finetune.py::test_cli_finetune[last_layer]': 19.0,
    'tests/mlff_tests/test_fit.py::test_fit_two_stage_loss': 16.0,
    'tests/mlff_tests/test_fit.py::test_fit_reduce_lr_on_plateau': 15.0,
    'tests/mlff_tests/test_fit.py::test_fit_with_ema': 15.0,
    'tests/mlff_tests/test_data_loader_ase.py::test_data_load_with_pbc[True]': 11.0,
    'tests/test_glp_cell_list_overflow.py::test_overfilled_cell_is_reallocated': 21.0,
}

# Cost assumed for a test with no entry above.
DEFAULT_TEST_DURATION = 30.0


def _test_duration(item):
    return KNOWN_SLOW_TEST_DURATIONS.get(item.nodeid, DEFAULT_TEST_DURATION)


def _parse_shard(value):
    """Parse an ``i/n`` shard spec into a validated ``(index, count)`` pair."""
    try:
        index_str, count_str = value.split('/')
        index, count = int(index_str), int(count_str)
    except ValueError:
        raise pytest.UsageError(
            f"--shard expects 'i/n' (e.g. '2/3'), got {value!r}"
        )
    if count < 1 or not 1 <= index <= count:
        raise pytest.UsageError(
            f"--shard index must be within 1..n, got {value!r}"
        )
    return index, count


def _shard_items(items, index, count):
    """Split items into ``count`` duration-balanced bins; return bin ``index``.

    Greedy longest-processing-time bin packing: repeatedly place the most
    expensive remaining test into the lightest bin. For a workload dominated by
    a few long tests -- which this suite is -- that lands within a few percent
    of optimal, and unlike splitting by name it needs no maintenance when a
    test case is added.

    Ties break on nodeid so every shard sees the identical partition; sharding
    on inconsistent orderings would silently drop or duplicate tests.
    """
    ordered = sorted(items, key=lambda i: (-_test_duration(i), i.nodeid))
    bins = [[] for _ in range(count)]
    loads = [0.0] * count
    for item in ordered:
        lightest = loads.index(min(loads))
        bins[lightest].append(item)
        loads[lightest] += _test_duration(item)
    return bins[index - 1]


def pytest_addoption(parser):
    """Add custom command line options."""
    parser.addoption(
        "--full",
        action="store_true",
        default=False,
        help="Run full test suite (comprehensive numerical checks)"
    )
    parser.addoption(
        "--shard",
        action="store",
        default=None,
        metavar="i/n",
        help="Run only duration-balanced slice i of n (e.g. --shard 2/3)"
    )


def pytest_configure(config):
    """Configure pytest with custom markers and full-precision matmul.

    The numerical tests (symmetry, batching, PME-vs-direct, gradients) assert
    tight tolerances that hold in exact arithmetic. On GPU, JAX's default f32
    matmul uses reduced-precision tensor-core passes (bf16/TF32-style) that break
    those tolerances, so they pass on CPU (true f32) but fail on GPU. Force full
    f32 matmul for the test session so results are backend-independent. Production
    keeps the fast `default` precision via the matmul_precision setting.
    """
    jax.config.update("jax_default_matmul_precision", "highest")
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselected by default, use --full to run)"
    )
    config.addinivalue_line(
        "markers", "cpu_arch: marks architecture-specific Flash CPU C++ kernel tests (run on x86_64, ARM64, and macOS)"
    )
    config.addinivalue_line(
        "markers", "pysages: marks tests requiring the optional pysages extra (run in the pysages CI lane)"
    )


def pytest_collection_modifyitems(config, items):
    """Modify test collection:
    - Unless --full: skip @pytest.mark.slow
    - Order the modules holding known long-running tests first, each module kept
      together in file order, so module- and class-scoped fixtures are built once
    - With --shard i/n: keep only this shard's duration-balanced slice
    """
    if not config.getoption("--full"):
        skip_slow = pytest.mark.skip(reason="Slow test (use --full to run)")
        for item in items:
            if "slow" in item.keywords:
                item.add_marker(skip_slow)

        # Sorting single tests by duration would split a class or module, and pytest
        # then tears down its class/module fixtures and builds them again.
        def module(item):
            return item.nodeid.split('::', 1)[0]
        weight = {}
        for item in items:
            weight[module(item)] = max(weight.get(module(item), 0.0), _test_duration(item))
        position = {id(item): i for i, item in enumerate(items)}
        items.sort(key=lambda item: (-weight[module(item)], position[id(item)]))

    shard = config.getoption("--shard")
    if shard is not None:
        index, count = _parse_shard(shard)
        selected = _shard_items(items, index, count)
        keep = {id(item) for item in selected}
        deselected = [item for item in items if id(item) not in keep]
        if deselected:
            config.hook.pytest_deselected(items=deselected)
        # _shard_items packs by duration; run the shard in the order above so a
        # module's tests stay together.
        order = {id(item): i for i, item in enumerate(items)}
        items[:] = sorted(selected, key=lambda item: order[id(item)])


@pytest.fixture(autouse=True)
def _no_update_check_by_default(monkeypatch):
    # Tests never contact GitHub.
    monkeypatch.setenv('SO3LR_NO_UPDATE_CHECK', '1')


@pytest.fixture(autouse=True)
def _restore_so3lr_logger():
    """Give every test the "SO3LR" logger it found.

    The CLI's setup_logger() (so3lr/cli/so3lr_md.py) swaps in its own handlers
    and sets propagate=False, and in-process CliRunner tests leave that behind.
    pytest attaches its capture handler to every logger that is non-propagating
    when a test phase starts, as well as to root, so a later test that turns
    propagate back on sees each record in caplog twice.
    """
    logger, root = logging.getLogger("SO3LR"), logging.getLogger()
    # pytest's own capture handlers also sit on root and remove themselves: neither
    # snapshot nor close them.
    handlers = [h for h in logger.handlers if h not in root.handlers]
    level, propagate = logger.level, logger.propagate
    yield
    for handler in logger.handlers:
        if handler not in handlers and handler not in root.handlers:
            handler.close()
    logger.handlers[:] = handlers
    logger.setLevel(level)
    logger.propagate = propagate


@pytest.fixture(scope="module")
def x64():
    """float64 for the requesting module. Without x64, a calculator asked for
    dtype=np.float64 raises. The flag is global to the
    process, so it is restored afterwards."""
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", old)


@pytest.fixture
def full_test(request):
    """Fixture that returns True if --full flag is set."""
    return request.config.getoption("--full")
